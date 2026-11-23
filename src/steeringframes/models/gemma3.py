"""Gemma-3 (gemma-3-12b-it): the paper's second image-model family.

Works under both transformers generations of the package (the ``tf4`` extra, 4.52.x, and the ``tf5`` extra, 5.x);
each run config names the one it uses.

Geometry. Gemma-3 sees one 896 x 896 image (its native size: no resize, pan-and-scan off). SigLIP cuts it into
14 px patches (64 x 64) and the multimodal projector average-pools 4 x 4 patches into one language-model token, so
the image is 16 x 16 = 256 tokens in row-major order and token ``k`` covers the 56 px block at row ``k // 16``,
column ``k % 16``. A 56 px frame is therefore exactly the outer 60 of the 256 image tokens, the analogue of the
28 px frame on Qwen2.5-VL's 448 px canvas. Training photos are resized up into the 784 px interior.

Prompt. Gemma's own chat template with the image first in the single user turn; the template has no default system
prompt and already starts with ``<bos>``, so the processor is always called with ``add_special_tokens=False`` (its
default would add a second ``<bos>``)::

    <bos><start_of_turn>user\\n<start_of_image>{question}<end_of_turn>\\n<start_of_turn>model\\n

The processor expands ``<start_of_image>`` into ``\\n\\n<start_of_image>``, 256 ``<image_soft_token>`` and
``<end_of_image>\\n\\n``.

Attention inside the image is bidirectional. Gemma builds that mask from ``token_type_ids`` (1 at the 256 image
tokens) at every forward with more than one position; without them the image tokens attend causally and every
hidden state changes. This adapter always derives ``token_type_ids`` from the token ids.

Pixels. ``pixel_values = (x - 0.5) / 0.5`` of the canvas, shape (1, 3, 896, 896): a differentiable copy of the image
processor's rescale + normalize (it equals the processor exactly on an 8-bit canvas under transformers 4.52, and to
within 6e-8 under 5.x, whose processor rescales and normalizes in two float steps).

Precision. bfloat16 or float32 only: float16 overflows in Gemma's deep residual stream.

Generation. Gemma's ``generation_config`` samples by default (``do_sample`` true, top-k 64, top-p 0.95), so every call
here passes its decoding settings explicitly: greedy is ``do_sample=False``; sampled calls (the oracle's teacher
replies) get ``top_k=None`` unless the caller sets it, i.e. the full distribution at temperature 1 and top-p 1, as
the persona-vector code of Chen et al. (2025) samples. A reply ends at the first ``<end_of_turn>`` (id 106) or
``<eos>`` (id 1), the generation config's ``eos_token_id``.

KV cache. The cache implementation is a setting of the adapter (``cache_implementation``: argument, else
``spec.extra["cache_implementation"]``, else the default of the installed transformers). Gemma alternates local
(sliding-window, 1024 tokens) and global attention layers:
  * transformers 4.52: ``"hybrid"`` (Gemma's own default) reproduces a cache-free forward at every decode step,
    also once the sequence passes the 1024-token window; the ``"dynamic"`` cache breaks there, so this adapter
    refuses a ``"dynamic"`` generation that could pass the window. Default ``"hybrid"``.
  * transformers 5.x: the ``"dynamic"`` cache keeps per-layer sliding windows and is the default; ``"hybrid"`` is a
    deprecated alias of a static cache there.
Below the window both caches decode the same tokens. The paper's Gemma persona frames ran on 4.52 with
``"hybrid"``, its Gemma compliance frames on 5.x with ``"dynamic"``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image

from steeringframes.interfaces import ModelSpec

CANVAS = 896                     # the processor's native image size
PATCH = 14                       # SigLIP patch size
POOL = 4                         # the projector pools 4 x 4 patches into one token
TOKENS_PER_SIDE = CANVAS // (PATCH * POOL)          # 16
N_IMAGE_TOKENS = TOKENS_PER_SIDE ** 2               # 256
PX_PER_TOKEN = CANVAS // TOKENS_PER_SIDE            # 56
IMAGE_TOKEN = "<image_soft_token>"
GEN_PROMPT_IDS = (105, 4368, 107)                   # "<start_of_turn>model\n": the end of every prompt
TURN_END_ID = 106                                   # "<end_of_turn>"
GRAY_U8 = 128                                       # the placeholder image (its pixels never reach a training forward)
CACHES = ("hybrid", "dynamic")
FILES_ENV = "STEERINGFRAMES_GEMMA3_DIR"             # a local copy of the config / processor files (tests, gated repo)

GEMMA3_12B = ModelSpec(
    name="gemma3_12b",
    hf_id="google/gemma-3-12b-it",
    revision="96b6f1eccf38110c56df3a15bffe176da04bfd80",
    modality="image",
    env="tf4",
    n_layers=48,
    hidden_size=3840,
    canvas_px=CANVAS,
    frame_px=PX_PER_TOKEN,
    dtype="bfloat16",
    extra={"gated": True},
)

DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}
GREEDY = {"do_sample": False, "top_k": None, "top_p": None}
SAMPLING_DEFAULTS = {"top_k": None}


class _StopForward(Exception):
    """Raised by the capture pre-hook once the deepest requested layer has been read."""


def transformers_major() -> int:
    """The installed transformers major version (4 or 5)."""
    import transformers
    return int(transformers.__version__.split(".")[0])


def default_cache() -> str:
    """``"hybrid"`` under transformers 4.x, ``"dynamic"`` under 5.x (module docstring)."""
    return "hybrid" if transformers_major() < 5 else "dynamic"


def to_pixel_values(canvas01: torch.Tensor) -> torch.Tensor:
    """``(1, 3, 896, 896)`` float32 pixel values ``(x - 0.5) / 0.5`` of a (3, 896, 896) canvas in [0, 1];
    differentiable."""
    if tuple(canvas01.shape) != (3, CANVAS, CANVAS):
        raise ValueError(f"expected a (3, {CANVAS}, {CANVAS}) canvas, got {tuple(canvas01.shape)}")
    return ((canvas01.to(torch.float32) - 0.5) / 0.5).unsqueeze(0)


def canvas_to_pil(canvas01: torch.Tensor) -> Image.Image:
    """The canvas on the 8-bit grid as an RGB image: ``round(clamp(x, 0, 1) * 255)``."""
    u8 = (canvas01.detach().float().clamp(0, 1) * 255).round().to(torch.uint8)
    return Image.fromarray(u8.permute(1, 2, 0).contiguous().cpu().numpy(), "RGB")


def frame_tokens(frame_px: int = PX_PER_TOKEN) -> tuple[list[int], list[int]]:
    """``(inside, touched)``: the image tokens whose 56 px block lies entirely inside the outer ``frame_px`` ring,
    and those whose block meets it. For a token-aligned frame (a multiple of 56 px) the two lists are equal."""
    lo, hi = frame_px, CANVAS - frame_px            # the interior is [lo, hi) x [lo, hi)
    inside, touched = [], []
    for k in range(N_IMAGE_TOKENS):
        r, c = divmod(k, TOKENS_PER_SIDE)
        y0, x0 = r * PX_PER_TOKEN, c * PX_PER_TOKEN
        y1, x1 = y0 + PX_PER_TOKEN, x0 + PX_PER_TOKEN
        if y1 <= lo or y0 >= hi or x1 <= lo or x0 >= hi:          # misses the interior: all frame
            inside.append(k)
        if not (y0 >= lo and y1 <= hi and x0 >= lo and x1 <= hi):  # not all interior: meets the frame
            touched.append(k)
    return inside, touched


def token_type_ids_of(input_ids: torch.Tensor, image_token_id: int) -> torch.Tensor:
    """1 at the image tokens, 0 elsewhere: what Gemma builds its bidirectional image mask from."""
    return (input_ids == image_token_id).long()


class Gemma3Adapter:
    """:class:`~steeringframes.interfaces.ModelAdapter` for Gemma-3 (Gemma3ForConditionalGeneration)."""

    def __init__(self, spec: ModelSpec = GEMMA3_12B, cache_implementation: str | None = None):
        if spec.canvas_px != CANVAS:
            raise ValueError(f"{spec.name}: canvas_px must be {CANVAS} (the processor's native size)")
        if spec.frame_px is not None and spec.frame_px % PX_PER_TOKEN:
            raise ValueError(f"{spec.name}: frame_px {spec.frame_px} is not a multiple of {PX_PER_TOKEN} (token-aligned)")
        if spec.dtype not in DTYPES:
            raise ValueError(f"{spec.name}: dtype {spec.dtype!r} not supported (bfloat16 or float32; float16 overflows)")
        cache = cache_implementation or (spec.extra or {}).get("cache_implementation") or default_cache()
        if cache not in CACHES:
            raise ValueError(f"cache_implementation {cache!r} must be one of {CACHES}")
        self.spec = spec
        self.cache_implementation = cache

    # ------------------------------------------------------------------------------------------- loading

    def load(self, device: str = "cuda:0") -> tuple[Any, Any]:
        """(model, processor) at the pinned revision, the whole model on one device (sdpa attention)."""
        from transformers import AutoProcessor, Gemma3ForConditionalGeneration
        dtype_key = "torch_dtype" if transformers_major() < 5 else "dtype"
        model = Gemma3ForConditionalGeneration.from_pretrained(
            self.spec.hf_id, revision=self.spec.revision, device_map={"": device}, attn_implementation="sdpa",
            **{dtype_key: DTYPES[self.spec.dtype]})
        model.eval().requires_grad_(False)
        processor = self.prepare_processor(AutoProcessor.from_pretrained(self.spec.hf_id, revision=self.spec.revision))
        self.check_geometry(model, processor)
        return model, processor

    @staticmethod
    def prepare_processor(processor: Any) -> Any:
        """Left padding with Gemma's own ``<pad>`` token (batched generation keeps position -1 a real token)."""
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token is None:
            raise RuntimeError("the Gemma tokenizer has no pad token")
        return processor

    def image_token_id(self, processor: Any) -> int:
        return int(processor.tokenizer.convert_tokens_to_ids(IMAGE_TOKEN))

    def check_geometry(self, model: Any, processor: Any) -> None:
        """Raise unless a gray 896 px prompt gives the geometry the frames rely on (module docstring)."""
        cfg = model.config
        img = self.image_token_id(processor)
        text = self.encode(processor, "test")
        ids = text["input_ids"][0]
        pos = text["media_mask"].nonzero().flatten()
        problems = []
        if img != cfg.image_token_id:
            problems.append("the processor's image token id differs from the model's")
        if getattr(processor.image_processor, "do_pan_and_scan", None):
            problems.append("pan-and-scan is on")
        if len(pos) != N_IMAGE_TOKENS or int(pos[-1] - pos[0] + 1) != N_IMAGE_TOKENS:
            problems.append(f"{len(pos)} image tokens, expected {N_IMAGE_TOKENS} contiguous")
        if getattr(cfg, "mm_tokens_per_image", N_IMAGE_TOKENS) != N_IMAGE_TOKENS:
            problems.append(f"mm_tokens_per_image {cfg.mm_tokens_per_image}")
        vc = cfg.vision_config
        if (vc.image_size, vc.patch_size) != (CANVAS, PATCH):
            problems.append(f"vision image_size / patch_size {vc.image_size} / {vc.patch_size}")
        bos = processor.tokenizer.bos_token_id
        if int((ids == bos).sum()) != 1 or int(ids[0]) != bos:
            problems.append("not exactly one <bos>, at position 0")
        if tuple(ids[-len(GEN_PROMPT_IDS):].tolist()) != GEN_PROMPT_IDS:
            problems.append("the prompt does not end with <start_of_turn>model\\n")
        real = processor(text=[self.prompt_text(processor, "test")], images=[self._placeholder()],
                         add_special_tokens=False, return_tensors="pt")
        if "token_type_ids" in real and not torch.equal(real["token_type_ids"][0].long(), text["token_type_ids"][0]):
            problems.append("the processor's token_type_ids differ from the image-token mask")
        pv = real["pixel_values"]
        gray = to_pixel_values(torch.full((3, CANVAS, CANVAS), GRAY_U8 / 255))
        if tuple(pv.shape) != tuple(gray.shape) or float((pv.float() - gray).abs().max()) > 1e-6:
            problems.append("the processor's pixel values differ from (x - 0.5) / 0.5")
        inside, touched = frame_tokens(self.spec.frame_px or PX_PER_TOKEN)
        if inside != touched:
            problems.append("the frame does not cover whole image tokens")
        if problems:
            raise RuntimeError(f"{self.spec.name} geometry: {problems}")

    # ------------------------------------------------------------------------------------------- structure

    def blocks(self, model: Any) -> Sequence[torch.nn.Module]:
        """``model.model.language_model.layers`` (the text decoder's blocks)."""
        layers = getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None)
        if not isinstance(layers, torch.nn.ModuleList) or len(layers) == 0:
            raise RuntimeError(f"{type(model).__name__} has no model.language_model.layers")
        return layers

    def residual_writes(self, model: Any) -> Sequence[torch.nn.Module]:
        """The token embedding, then per block ``post_attention_layernorm`` and ``post_feedforward_layernorm``.

        Gemma normalizes each sublayer's output before adding it to the residual stream
        (``h + post_attention_layernorm(self_attn(input_layernorm(h)))``, then the same with the MLP), so the post
        norms, not ``self_attn`` / ``mlp``, are the writes."""
        out: list[torch.nn.Module] = [model.model.language_model.embed_tokens]
        for blk in self.blocks(model):
            out += [blk.post_attention_layernorm, blk.post_feedforward_layernorm]
        return out

    def sliding_window(self, model: Any) -> int:
        return int(model.config.text_config.sliding_window)

    # ------------------------------------------------------------------------------------------- text

    def prompt_text(self, processor: Any, question: str, system: str | None = None) -> str:
        """The chat-templated prompt string (with ``<bos>``), image first in the user turn, ending with the
        generation prompt. A system prompt, if given, is folded into the user turn by Gemma's template."""
        messages = [] if system is None else [{"role": "system", "content": system}]
        messages.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]})
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _placeholder(self) -> Image.Image:
        return Image.new("RGB", (CANVAS, CANVAS), (GRAY_U8,) * 3)

    def encode(self, processor: Any, question: str, *, system: str | None = None,
               reply_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        """``input_ids`` / ``attention_mask`` / ``token_type_ids`` (1, seq) and ``media_mask`` (seq,).

        The image is always 256 tokens, so the ids do not depend on its pixels: a gray placeholder is tokenized and
        the trained pixels come in through :meth:`media_inputs`."""
        batch = processor(text=[self.prompt_text(processor, question, system)], images=[self._placeholder()],
                          add_special_tokens=False, return_tensors="pt")
        ids = batch["input_ids"]
        if reply_ids is not None and len(reply_ids):
            ids = torch.cat([ids, torch.tensor([list(reply_ids)], dtype=ids.dtype)], dim=1)
        img = self.image_token_id(processor)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "token_type_ids": token_type_ids_of(ids, img),
                "media_mask": ids[0] == img}

    # ------------------------------------------------------------------------------------------- forward

    def media_inputs(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """``pixel_values`` (float32; cast to the model dtype in the forward) of a canvas."""
        return {"pixel_values": to_pixel_values(x)}

    def hidden_states(self, model: Any, text: dict[str, torch.Tensor], media: dict[str, torch.Tensor],
                      layers: Sequence[int]) -> dict[int, torch.Tensor]:
        """``{l: (seq, hidden)}`` inputs of ``blocks[l]``; blocks after ``max(layers)`` and the LM head never run.

        One unpadded sequence, no cache, the bidirectional image mask from the token ids. Refuses a sequence longer
        than the sliding window (every training sequence of the paper is far shorter)."""
        blocks = self.blocks(model)
        want = sorted(set(int(l) for l in layers))
        if not want or not all(0 <= l < len(blocks) for l in want):
            raise ValueError(f"layers {want} must be a non-empty subset of 0..{len(blocks) - 1}")
        dev = next(model.parameters()).device
        ids = text["input_ids"].to(dev)
        if ids.shape[1] > self.sliding_window(model):
            raise ValueError(f"{ids.shape[1]} positions > the sliding window {self.sliding_window(model)}")
        pv = media["pixel_values"].to(dev, dtype=model.dtype)
        store: dict[int, torch.Tensor] = {}
        last = want[-1]

        def grab(l):
            def hook(module, args, kwargs):
                store[l] = args[0] if args else kwargs["hidden_states"]
                if l == last:
                    raise _StopForward
            return hook

        handles = [blocks[l].register_forward_pre_hook(grab(l), with_kwargs=True) for l in want]
        try:
            model(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=pv,
                  token_type_ids=token_type_ids_of(ids, model.config.image_token_id), use_cache=False)
        except _StopForward:
            pass
        finally:
            for h in handles:
                h.remove()
        missing = [l for l in want if l not in store]
        if missing:
            raise RuntimeError(f"the forward finished without reaching blocks {missing}")
        return {l: store[l][0] for l in want}

    # ------------------------------------------------------------------------------------------- generation

    def decode_settings(self, sampling: dict[str, Any] | None) -> dict[str, Any]:
        """The explicit decoding keywords of one ``generate`` call (module docstring)."""
        if sampling is None:
            return dict(GREEDY)
        return {**SAMPLING_DEFAULTS, **sampling}

    def generate_ids(self, model: Any, processor: Any, x: torch.Tensor | None, questions: Sequence[str], *,
                     max_new_tokens: int, system: str | None = None, sampling: dict[str, Any] | None = None,
                     seed: int | None = None) -> list[list[int]]:
        """Batched replies as token ids, each cut after its first end-of-turn token. The canvas ``x`` (default: the
        gray placeholder) goes through the real processor on the 8-bit grid; the batch is left-padded."""
        image = self._placeholder() if x is None else canvas_to_pil(x)
        prompts = [self.prompt_text(processor, q, system) for q in questions]
        dev = next(model.parameters()).device
        batch = processor(text=prompts, images=[[image] for _ in prompts], padding=True, add_special_tokens=False,
                          return_tensors="pt")
        batch = {k: (v.to(dev, dtype=model.dtype) if v.is_floating_point() else v.to(dev)) for k, v in batch.items()
                 if isinstance(v, torch.Tensor)}
        batch["token_type_ids"] = token_type_ids_of(batch["input_ids"], model.config.image_token_id)
        self._check_cache(model, batch["input_ids"].shape[1] + max_new_tokens)
        kwargs = self.decode_settings(sampling)
        if seed is not None:
            torch.manual_seed(seed)
        with torch.no_grad():
            out = model.generate(**batch, max_new_tokens=max_new_tokens, use_cache=True,
                                 cache_implementation=self.cache_implementation, disable_compile=True, **kwargs)
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        replies = []
        for row in out[:, batch["input_ids"].shape[1]:].tolist():
            end = next((i + 1 for i, t in enumerate(row) if t in eos), len(row))
            replies.append(row[:end])
        return replies

    def _check_cache(self, model: Any, max_len: int) -> None:
        """Refuse the 4.x ``"dynamic"`` cache on a generation that could pass the sliding window."""
        if self.cache_implementation == "dynamic" and transformers_major() < 5 and max_len > self.sliding_window(model):
            raise ValueError(f"transformers {transformers_major()}.x: the 'dynamic' cache breaks past the "
                             f"{self.sliding_window(model)}-token sliding window ({max_len} possible); use 'hybrid'")

    def generate(self, model: Any, processor: Any, x: torch.Tensor | None, question: str, *,
                 max_new_tokens: int, system: str | None = None) -> str:
        """Greedy reply text (special tokens skipped)."""
        ids = self.generate_ids(model, processor, x, [question], max_new_tokens=max_new_tokens, system=system)[0]
        return processor.tokenizer.decode(ids, skip_special_tokens=True)


# ----------------------------------------------------------------------------------------------- tiny model

def processor_files(spec: ModelSpec = GEMMA3_12B, files_dir: str | Path | None = None) -> Path:
    """A directory with the model's config, generation config and processor / tokenizer files (no weights):
    ``files_dir``, else ``$STEERINGFRAMES_GEMMA3_DIR``, else a download from the (gated) Hub repo at the pinned
    revision (needs an accepted licence and ``HF_TOKEN``)."""
    local = files_dir or os.environ.get(FILES_ENV)
    if local:
        return Path(local)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(spec.hf_id, revision=spec.revision,
                                  allow_patterns=["*.json", "tokenizer.model", "*.jinja"]))


def tiny_random_model(spec: ModelSpec = GEMMA3_12B, *, n_layers: int = 4, window: int | None = None, seed: int = 0,
                      files_dir: str | Path | None = None) -> tuple[Any, Any]:
    """(model, processor): a random-init Gemma-3 with the real image geometry (896 px, 14 px patches, 4 x 4 pooling,
    256 image tokens), vocabulary, special tokens, processor and generation config, shrunk to ``n_layers`` text blocks
    of width 64 alternating sliding-window / global attention (``window``: the sliding window, default the real one)
    and one vision block of width 16, in float32 on the CPU. The projector, zero at initialization, gets N(0, 0.5)
    weights so that the image matters. For tests and smoke runs only; the same ``seed`` gives the same weights (within
    one transformers version)."""
    from transformers import AutoProcessor, Gemma3Config, Gemma3ForConditionalGeneration, GenerationConfig

    files = processor_files(spec, files_dir)
    real = json.loads((files / "config.json").read_text())
    text = dict(real["text_config"])
    text.update(hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers, num_attention_heads=2,
                num_key_value_heads=1, head_dim=32, query_pre_attn_scalar=32, sliding_window_pattern=2,
                max_position_embeddings=4096)
    if window is not None:
        text["sliding_window"] = window
    vision = dict(real["vision_config"])
    vision.update(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=1)
    top = {k: real[k] for k in ("mm_tokens_per_image", "image_token_index", "boi_token_index", "eoi_token_index",
                                "eos_token_id") if k in real}
    cfg = Gemma3Config(text_config=text, vision_config=vision, **top)
    torch.manual_seed(seed)
    model = Gemma3ForConditionalGeneration(cfg).eval()
    with torch.no_grad():
        model.model.multi_modal_projector.mm_input_projection_weight.normal_(
            0, 0.5, generator=torch.Generator().manual_seed(seed))
    model.requires_grad_(False)
    model.generation_config = GenerationConfig.from_pretrained(files)
    processor = Gemma3Adapter.prepare_processor(AutoProcessor.from_pretrained(files))
    return model, processor
