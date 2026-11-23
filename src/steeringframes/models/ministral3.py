"""Ministral-3-14B Instruct 2512, an image model of the paper (transformers 5.x, the ``tf5`` extra).

Architecture: ``Mistral3ForConditionalGeneration``, a Pixtral vision encoder written into the token sequence of a
Ministral-3 language model.

Geometry. The vision encoder cuts the canvas into 14 px patches and its patch merger joins 2 x 2 patches into one
language-model token, so a 448 x 448 canvas (below the processor's 1540 px longest edge: no resize) gives a 16 x 16
grid of 256 ``[IMG]`` tokens in row-major order, token ``k`` covering pixels ``[28 r, 28 r + 28) x [28 c, 28 c + 28)``
with ``r, c = divmod(k, 16)``. In the sequence the rows are separated by ``[IMG_BREAK]`` and closed by ``[IMG_END]``:
16 x 16 ``[IMG]`` + 15 ``[IMG_BREAK]`` + 1 ``[IMG_END]`` = 272 tokens. A 28 px frame covers exactly the outer 60
``[IMG]`` tokens, as on Qwen2.5-VL.

``media_mask`` is True from the first to the last ``[IMG]`` (the 256 image tokens and the 15 row breaks between them,
one contiguous block). ``[IMG_END]`` is the first text position after it: the erase loss of the compliance frames
reads it together with the question and ``[/INST]`` (:func:`steeringframes.frames.targets.positions_after_media`).

Prompt. The model's own chat template with no system message, so the template inserts the model's default system
prompt (its ``{today}`` / ``{yesterday}`` placeholders stay literal), and one user turn ``[image, question]``::

    <s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][INST][IMG]...[IMG_END]{question}[/INST]

The rendered text already starts with ``<s>``: it is tokenized with ``add_special_tokens=False`` (or directly by
``apply_chat_template(tokenize=True)``), since the processor's default would add a second BOS. Consecutive user
turns are merged into one ``[INST]`` block (the SyPr layout ``"Persona context: ..."`` + ``[image, utterance]``
becomes ``[INST]Persona context: ...[IMG]...{utterance}[/INST]``). Batches are left-padded with ``<pad>``.

Pixels. :meth:`Ministral3Adapter.media_inputs` is the image processor's rescale + normalize (CLIP mean / std) as a
differentiable map; the image stays one ``(1, 3, H, W)`` tensor and its size travels in ``image_sizes``. On a canvas
on the 8-bit grid it equals the processor up to float32 rounding.

Loading. ``from_pretrained`` at the pinned revision (the sharded safetensors; the repository's
``consolidated.safetensors`` is the mistral-native format and is never needed), sdpa attention, the whole model on
one device. The 14B ships its own ``lm_head`` (the top-level ``Mistral3Config`` default would tie it to the input
embedding, so ``tie_word_embeddings=False`` is passed explicitly). The load refuses missing, unexpected or mismatched
weights and a head layout other than the spec's (``extra["tied_lm_head"]``).

Generation. The model's generation config sets no sampling parameters and no repetition penalty, so greedy decoding
is plain argmax. Sampled replies (the oracle's teacher replies) turn top-k off explicitly: transformers fills an unset
``top_k`` with 50, while the persona-vector code of Chen et al. (2025) samples with temperature 1, top-p 1 and no
top-k. Replies are long (many reach 512 new tokens on the benchmarks).

Teacher replies. The default system prompt describes tool use, and a sampled reply can contain control tokens (ids
below 1000, e.g. ``[TOOL_CALLS]``, ``[IMG]``); teacher forcing a reply with an image token would break the image
block. :meth:`Ministral3Adapter.clean_teacher_reply` cuts a reply before its first control token other than the end
of turn and drops replies with fewer than two tokens left.
"""
from __future__ import annotations

import json
from typing import Any, Sequence

import torch
from PIL import Image

from steeringframes.interfaces import ModelSpec

PATCH = 14                    # Pixtral patch size
MERGE = 2                     # spatial_merge_size: 2 x 2 patches -> one language-model token
MEAN = (0.48145466, 0.4578275, 0.40821073)      # image_mean (processor_config.json) = OPENAI_CLIP_MEAN
STD = (0.26862954, 0.26130258, 0.27577711)      # image_std = OPENAI_CLIP_STD
GRAY_U8 = 128                 # the placeholder image used for tokenization (its pixels never reach the model)
TOKEN_IDS = {"bos": 1, "eos": 2, "inst": 3, "inst_end": 4, "img": 10, "pad": 11, "brk": 12, "end": 13, "sys": 17,
             "sys_end": 18}
TOKENS = {"bos": "<s>", "eos": "</s>", "inst": "[INST]", "inst_end": "[/INST]", "img": "[IMG]", "pad": "<pad>",
          "brk": "[IMG_BREAK]", "end": "[IMG_END]", "sys": "[SYSTEM_PROMPT]", "sys_end": "[/SYSTEM_PROMPT]"}
N_CONTROL = 1000              # tekken tokenizer: ids below 1000 are control tokens
MIN_TEACHER_TOKENS = 2        # a cleaned teacher reply needs at least this many tokens to be kept
# The pre-tokenizer split pattern of the model's tekken tokenizer. transformers 5 warns that this tokenizer "has an
# incorrect regex pattern" (its version heuristic misfires); the loader checks that the pattern is tekken's own.
TEKKEN_SPLIT_REGEX = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?"
                      r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|"
                      r"\s*[\r\n]+|\s+(?!\S)|\s+")
GREEDY = {"do_sample": False}
SAMPLING_DEFAULTS = {"top_k": 0}                 # under any caller-given sampling settings
GENERATE_FIXED = {"max_length": None, "disable_compile": True}   # max_new_tokens is the only length cap

_EXTRA = {"image_tokens": 256, "image_break_tokens": 16, "default_system_prompt": True,
          "tokenize_with_chat_template": True, "padding_side": "left", "load_with": "from_pretrained"}

MINISTRAL3_14B = ModelSpec(
    name="ministral3_14b",
    hf_id="mistralai/Ministral-3-14B-Instruct-2512-BF16",
    revision="3cea74c1ebaf5ce5f5a2553de470e2ceab825142",
    modality="image",
    env="tf5",
    n_layers=40,
    hidden_size=5120,
    canvas_px=448,
    frame_px=28,
    dtype="bfloat16",
    extra={**_EXTRA, "tied_lm_head": False, "needs_80gb_for_training": True},
)

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


class _StopForward(Exception):
    """Raised by the capture pre-hook once the deepest requested layer has been read."""


def normalize(canvas01: torch.Tensor) -> torch.Tensor:
    """``(1, 3, H, W)`` float32 pixel values ``(x - mean) / std`` of a ``(3, H, W)`` canvas in [0, 1]; gradients flow
    back to the canvas."""
    if canvas01.dim() != 3 or canvas01.shape[0] != 3:
        raise ValueError(f"canvas must be (3, H, W), got {tuple(canvas01.shape)}")
    x = canvas01.to(torch.float32)
    mean = torch.tensor(MEAN, device=x.device, dtype=x.dtype).view(3, 1, 1)
    std = torch.tensor(STD, device=x.device, dtype=x.dtype).view(3, 1, 1)
    return ((x - mean) / std).unsqueeze(0)


def canvas_to_pil(canvas01: torch.Tensor) -> Image.Image:
    """The canvas on the 8-bit grid as an RGB image: ``round(clamp(x, 0, 1) * 255)``."""
    u8 = (canvas01.detach().float().clamp(0, 1) * 255).round().to(torch.uint8)
    return Image.fromarray(u8.permute(1, 2, 0).contiguous().cpu().numpy(), "RGB")


def image_block(canvas_px: int) -> list[int]:
    """The token ids of one image of a square ``canvas_px`` canvas: rows of ``[IMG]`` separated by ``[IMG_BREAK]``,
    closed by ``[IMG_END]``."""
    n = canvas_px // (PATCH * MERGE)
    row = [TOKEN_IDS["img"]] * n
    return (row + [TOKEN_IDS["brk"]]) * (n - 1) + row + [TOKEN_IDS["end"]]


def image_span(ids: Sequence[int], canvas_px: int) -> tuple[int, int]:
    """``(start, end)`` (inclusive) of the one image block in ``ids``; ValueError unless it occurs exactly once and has
    the row structure of :func:`image_block`."""
    ids = list(ids)
    block = image_block(canvas_px)
    counts = {k: ids.count(TOKEN_IDS[k]) for k in ("img", "brk", "end")}
    want = {k: block.count(TOKEN_IDS[k]) for k in ("img", "brk", "end")}
    if counts != want:
        raise ValueError(f"image tokens {counts}, expected {want}")
    s = ids.index(TOKEN_IDS["img"])
    if ids[s:s + len(block)] != block:
        raise ValueError("the image tokens are not one block of rows split by [IMG_BREAK] and closed by [IMG_END]")
    return s, s + len(block) - 1


def ring_token_ids(canvas_px: int, frame_px: int) -> list[int]:
    """Row-major indices of the ``[IMG]`` tokens whose ``28 x 28`` px cell lies entirely in the outer ``frame_px``
    ring (the tokens a token-aligned frame owns)."""
    cell = PATCH * MERGE
    n = canvas_px // cell
    out = []
    for k in range(n * n):
        r, c = divmod(k, n)
        if (r + 1) * cell <= frame_px or r * cell >= canvas_px - frame_px \
                or (c + 1) * cell <= frame_px or c * cell >= canvas_px - frame_px:
            out.append(k)
    return out


class MinistralChatBackend:
    """How the benchmark runner (:func:`steeringframes.bench.generate.run`) renders chats and batches them for this
    model: the chat template as text, then one processor call without added special tokens, left-padded with
    ``<pad>``."""

    def render(self, processor: Any, messages: list[dict]) -> str:
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def inputs(self, processor: Any, texts: list[str], images: list[Any] | None) -> Any:
        processor.tokenizer.padding_side = "left"
        kwargs: dict[str, Any] = {"text": list(texts), "padding": True, "return_tensors": "pt",
                                  "add_special_tokens": False}
        if images is not None:
            kwargs["images"] = list(images)
        return processor(**kwargs)


class Ministral3Adapter:
    """:class:`~steeringframes.interfaces.ModelAdapter` for Ministral-3 (``Mistral3ForConditionalGeneration``)."""

    chat_backend = MinistralChatBackend()

    def __init__(self, spec: ModelSpec = MINISTRAL3_14B):
        if spec.canvas_px is None or spec.canvas_px % (PATCH * MERGE):
            raise ValueError(f"{spec.name}: canvas_px must be a multiple of {PATCH * MERGE}")
        if "tied_lm_head" not in (spec.extra or {}):
            raise ValueError(f"{spec.name}: extra['tied_lm_head'] must say whether the checkpoint ties its head")
        self.spec = spec

    @property
    def tied(self) -> bool:
        return bool(self.spec.extra["tied_lm_head"])

    # ------------------------------------------------------------------------------------------- loading

    def load(self, device: str = "cuda:0") -> tuple[Any, Any]:
        """(model, processor) at the pinned revision, the whole model on one device (sdpa attention). Refuses any
        missing / unexpected / mismatched weight and a head tying other than ``extra["tied_lm_head"]``."""
        from transformers import AutoConfig, AutoProcessor, Mistral3ForConditionalGeneration
        cfg = AutoConfig.from_pretrained(self.spec.hf_id, revision=self.spec.revision)
        declared = bool(getattr(cfg.text_config, "tie_word_embeddings", False))
        if declared != self.tied:
            raise RuntimeError(f"{self.spec.hf_id}: the checkpoint's text config declares tie_word_embeddings="
                               f"{declared}, the spec says tied_lm_head={self.tied}")
        model, info = Mistral3ForConditionalGeneration.from_pretrained(
            self.spec.hf_id, revision=self.spec.revision, dtype=DTYPES[self.spec.dtype], device_map={"": device},
            attn_implementation="sdpa", tie_word_embeddings=self.tied, output_loading_info=True)
        bad = {k: sorted(map(str, v)) for k, v in info.items() if v}
        if bad:
            raise RuntimeError(f"loading {self.spec.hf_id} reported {bad}")
        model.eval().requires_grad_(False)
        self.check_head(model)
        processor = self.prepare_processor(
            AutoProcessor.from_pretrained(self.spec.hf_id, revision=self.spec.revision))
        self.check_geometry(model, processor)
        return model, processor

    def check_head(self, model: Any) -> None:
        """Raise unless ``lm_head`` is tied to the input embedding exactly when the spec says so."""
        emb = model.get_input_embeddings().weight
        tied = model.lm_head.weight is emb or model.lm_head.weight.data_ptr() == emb.data_ptr()
        if tied != self.tied:
            raise RuntimeError(f"lm_head {'is' if tied else 'is not'} tied to the input embedding; the spec says "
                               f"tied_lm_head={self.tied}")

    @staticmethod
    def prepare_processor(processor: Any) -> Any:
        """Left padding (with the tokenizer's ``<pad>``); raises unless the processor is the Pixtral processor with
        the expected special-token ids, tekken's split pattern, and patch / merge sizes 14 / 2."""
        tok = processor.tokenizer
        if type(processor).__name__ != "PixtralProcessor":
            raise RuntimeError(f"expected a PixtralProcessor, got {type(processor).__name__}")
        ids = {k: tok.convert_tokens_to_ids(t) for k, t in TOKENS.items()}
        if ids != TOKEN_IDS or tok.pad_token_id != TOKEN_IDS["pad"] or tok.bos_token_id != TOKEN_IDS["bos"] \
                or tok.eos_token_id != TOKEN_IDS["eos"]:
            raise RuntimeError(f"special token ids {ids} (pad {tok.pad_token_id}) != {TOKEN_IDS}")
        pre = json.loads(tok.backend_tokenizer.to_str())["pre_tokenizer"]
        regex = pre["pretokenizers"][0]["pattern"]["Regex"] if pre.get("type") == "Sequence" else None
        if regex != TEKKEN_SPLIT_REGEX:
            raise RuntimeError("the tokenizer's split pattern is not the tekken tokenizer's")
        if (processor.patch_size, processor.spatial_merge_size) != (PATCH, MERGE):
            raise RuntimeError(f"patch {processor.patch_size} / merge {processor.spatial_merge_size}, expected "
                               f"{PATCH} / {MERGE}")
        tok.padding_side = "left"
        return processor

    def check_geometry(self, model: Any, processor: Any) -> None:
        """Raise unless a canvas of ``spec.canvas_px`` gives one image block of the expected row structure,
        ``image_sizes`` of the canvas, the processor's pixel values (on the gray placeholder) equal to
        :meth:`media_inputs`, and the model's image token / patch / merge sizes; and unless the frame width is a
        whole number of 28 px token cells."""
        s, f = self.spec.canvas_px, self.spec.frame_px
        if f is not None and f % (PATCH * MERGE):
            raise RuntimeError(f"frame_px {f} is not a multiple of {PATCH * MERGE}: the frame would split tokens")
        batch = processor.apply_chat_template(self.messages("test", image=self._placeholder()), tokenize=True,
                                              return_dict=True, return_tensors="pt", add_generation_prompt=True)
        ids = batch["input_ids"][0].tolist()
        image_span(ids, s)
        if ids.count(TOKEN_IDS["bos"]) != 1 or ids[0] != TOKEN_IDS["bos"] or ids[1] != TOKEN_IDS["sys"] \
                or ids[-1] != TOKEN_IDS["inst_end"]:
            raise RuntimeError("the prompt is not <s>[SYSTEM_PROMPT]...[/INST] with one BOS")
        if batch["image_sizes"].tolist() != [[s, s]]:
            raise RuntimeError(f"image_sizes {batch['image_sizes'].tolist()} != [[{s}, {s}]]")
        ref = self.media_inputs(torch.full((3, s, s), GRAY_U8 / 255))["pixel_values"]
        if tuple(batch["pixel_values"].shape) != (1, 3, s, s) or float((batch["pixel_values"] - ref).abs().max()) > 1e-5:
            raise RuntimeError("the processor's pixel values differ from media_inputs on the gray canvas")
        cfg = model.config
        img = getattr(cfg, "image_token_id", None)
        img = getattr(cfg, "image_token_index", None) if img is None else img
        if img != TOKEN_IDS["img"] or cfg.vision_config.patch_size != PATCH or cfg.spatial_merge_size != MERGE:
            raise RuntimeError(f"model config: image token {img}, patch {cfg.vision_config.patch_size}, merge "
                               f"{cfg.spatial_merge_size}")

    # ------------------------------------------------------------------------------------------- structure

    def blocks(self, model: Any) -> Sequence[torch.nn.Module]:
        """``model.model.language_model.layers``: the decoder blocks of the language model."""
        layers = getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None)
        if not isinstance(layers, torch.nn.ModuleList) or len(layers) == 0:
            raise RuntimeError(f"{type(model).__name__} has no model.language_model.layers")
        return layers

    def residual_writes(self, model: Any) -> Sequence[torch.nn.Module]:
        """The token embedding, then per block ``self_attn`` and ``mlp`` (a pre-norm block: both outputs are added
        straight into the residual stream; ``post_attention_layernorm`` is the MLP's input norm)."""
        out: list[torch.nn.Module] = [model.model.language_model.embed_tokens]
        for blk in self.blocks(model):
            out += [blk.self_attn, blk.mlp]
        return out

    # ------------------------------------------------------------------------------------------- text

    @staticmethod
    def messages(question: str, system: str | None = None, image: Any = None) -> list[dict]:
        """One user turn ``[image, question]`` (``image`` is the PIL image for a tokenizing template call, or None
        for a placeholder), after an optional system message (None: the template's default system prompt)."""
        item: dict[str, Any] = {"type": "image"} if image is None else {"type": "image", "image": image}
        msgs = [] if system is None else [{"role": "system", "content": system}]
        msgs.append({"role": "user", "content": [item, {"type": "text", "text": question}]})
        return msgs

    def prompt_text(self, processor: Any, question: str, system: str | None = None) -> str:
        """The chat-templated prompt string (starting with ``<s>``), ending with ``[/INST]``."""
        return processor.apply_chat_template(self.messages(question, system), tokenize=False,
                                             add_generation_prompt=True)

    def _placeholder(self) -> Image.Image:
        s = self.spec.canvas_px
        return Image.new("RGB", (s, s), (GRAY_U8,) * 3)

    def encode(self, processor: Any, question: str, *, system: str | None = None,
               reply_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        """``input_ids`` / ``attention_mask`` (1, seq), ``image_sizes`` (1, 2) and ``media_mask`` (seq,).

        Tokenized by the template call itself (one BOS) with a gray placeholder of the canvas size: the ids do not
        depend on the pixels, which come in through :meth:`media_inputs`. ``reply_ids`` are appended as given.
        """
        batch = processor.apply_chat_template(self.messages(question, system, image=self._placeholder()),
                                              tokenize=True, return_dict=True, return_tensors="pt",
                                              add_generation_prompt=True)
        ids = batch["input_ids"]
        if reply_ids is not None and len(reply_ids):
            ids = torch.cat([ids, torch.tensor([list(reply_ids)], dtype=ids.dtype)], dim=1)
        start, end = image_span(ids[0].tolist(), self.spec.canvas_px)
        pos = torch.arange(ids.shape[1])
        media = (pos >= start) & (pos < end)                 # first [IMG] .. last [IMG]; [IMG_END] is text
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "image_sizes": batch["image_sizes"],
                "media_mask": media}

    # ------------------------------------------------------------------------------------------- forward

    def media_inputs(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """``pixel_values`` (1, 3, H, W) float32 (cast to the model dtype in the forward) and ``image_sizes``."""
        _, h, w = x.shape
        return {"pixel_values": normalize(x), "image_sizes": torch.tensor([[h, w]])}

    def hidden_states(self, model: Any, text: dict[str, torch.Tensor], media: dict[str, torch.Tensor],
                      layers: Sequence[int]) -> dict[int, torch.Tensor]:
        """``{l: (seq, hidden)}`` inputs of ``blocks[l]``; blocks after ``max(layers)`` and the LM head never run.
        The forward sees an all-ones attention mask and no cache (one unpadded sequence)."""
        blocks = self.blocks(model)
        want = sorted(set(int(l) for l in layers))
        if not want or not all(0 <= l < len(blocks) for l in want):
            raise ValueError(f"layers {want} must be a non-empty subset of 0..{len(blocks) - 1}")
        dev = next(model.parameters()).device
        ids = text["input_ids"].to(dev)
        pv = media["pixel_values"].to(dev, dtype=model.dtype)
        sizes = media["image_sizes"].to(dev)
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
            model(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=pv, image_sizes=sizes,
                  use_cache=False)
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

    def generation_kwargs(self, sampling: dict[str, Any] | None) -> dict[str, Any]:
        """The ``generate`` keywords besides the inputs and ``max_new_tokens``: greedy by default; with ``sampling``,
        top-k off unless the caller sets it."""
        kwargs = dict(GREEDY) if sampling is None else {**SAMPLING_DEFAULTS, **dict(sampling)}
        return {**GENERATE_FIXED, "use_cache": True, **kwargs}

    def generate_ids(self, model: Any, processor: Any, x: torch.Tensor | None, questions: Sequence[str], *,
                     max_new_tokens: int, system: str | None = None, sampling: dict[str, Any] | None = None,
                     seed: int | None = None) -> list[list[int]]:
        """Batched replies as token ids, each cut after its first end-of-turn token. The canvas ``x`` (default: the
        gray placeholder) goes through the real processor on the 8-bit grid; the batch is left-padded with
        ``<pad>``."""
        image = self._placeholder() if x is None else canvas_to_pil(x)
        texts = [self.prompt_text(processor, q, system) for q in questions]
        dev = next(model.parameters()).device
        batch = self.chat_backend.inputs(processor, texts, [image] * len(texts)).to(dev)
        kwargs = self.generation_kwargs(sampling)
        if seed is not None:
            torch.manual_seed(seed)
        with torch.no_grad():
            out = model.generate(**batch, max_new_tokens=max_new_tokens, **kwargs)
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        replies = []
        for row in out[:, batch["input_ids"].shape[1]:].tolist():
            end = next((i + 1 for i, t in enumerate(row) if t in eos), len(row))
            replies.append(row[:end])
        return replies

    def generate(self, model: Any, processor: Any, x: torch.Tensor | None, question: str, *,
                 max_new_tokens: int, system: str | None = None) -> str:
        """Greedy reply text (special tokens skipped)."""
        ids = self.generate_ids(model, processor, x, [question], max_new_tokens=max_new_tokens, system=system)[0]
        return processor.tokenizer.decode(ids, skip_special_tokens=True)

    @staticmethod
    def clean_teacher_reply(ids: Sequence[int]) -> list[int] | None:
        """A sampled teacher reply cut right before its first control token other than the end-of-turn token; None
        (drop the reply) when fewer than :data:`MIN_TEACHER_TOKENS` tokens are left."""
        out = list(ids)
        for i, t in enumerate(out):
            if t < N_CONTROL and t != TOKEN_IDS["eos"]:
                out = out[:i]
                break
        return out if len(out) >= MIN_TEACHER_TOKENS else None


def tiny_random_model(spec: ModelSpec = MINISTRAL3_14B, *, n_layers: int = 4, seed: int = 0) -> tuple[Any, Any]:
    """(model, processor): a random-init Ministral-3 with the real config (head tying included), tokenizer, chat
    template, processor and generation config, shrunk to ``n_layers`` text blocks of width 64 (4 heads, 2 key-value
    heads of size 16) and a 2-block vision tower of width 64, weights drawn with ``initializer_range`` 0.2, float32 on
    the CPU.

    For tests and smoke runs only (no weights are downloaded, just the config and processor files). The same
    ``seed`` gives the same weights.
    """
    from transformers import AutoConfig, AutoProcessor, GenerationConfig, Mistral3ForConditionalGeneration

    tied = bool((spec.extra or {})["tied_lm_head"])
    cfg = AutoConfig.from_pretrained(spec.hf_id, revision=spec.revision, tie_word_embeddings=tied)
    tc, vc = cfg.text_config, cfg.vision_config
    tc.hidden_size, tc.num_hidden_layers, tc.num_attention_heads, tc.num_key_value_heads = 64, n_layers, 4, 2
    tc.head_dim, tc.intermediate_size = 16, 128
    vc.hidden_size, vc.num_hidden_layers, vc.num_attention_heads, vc.head_dim, vc.intermediate_size = 64, 2, 4, 16, 128
    for c in (cfg, tc, vc):
        c.initializer_range = 0.2
    torch.manual_seed(seed)
    model = Mistral3ForConditionalGeneration(cfg).eval().requires_grad_(False)
    model.generation_config = GenerationConfig.from_pretrained(spec.hf_id, revision=spec.revision)
    processor = Ministral3Adapter.prepare_processor(AutoProcessor.from_pretrained(spec.hf_id, revision=spec.revision))
    return model, processor
