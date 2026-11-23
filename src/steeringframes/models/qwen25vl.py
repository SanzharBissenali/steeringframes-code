"""Qwen2.5-VL-7B-Instruct, the paper's reference image model (transformers 4.52.x, the ``tf4`` extra).

Geometry. The vision tower cuts a 448 x 448 canvas into 14 px patches (a 32 x 32 grid) and merges 2 x 2 patches
into one language-model token, so the model sees 16 x 16 = 256 image tokens, one per 28 x 28 px block. A 28 px
frame therefore covers exactly the outer 60 of the 256 tokens.

Prompt. Qwen's own chat template with the image as the first item of the user turn; the template inserts its
default system prompt ("You are a helpful assistant.") when no system prompt is given:

    <|im_start|>system\\nYou are a helpful assistant.<|im_end|>\\n<|im_start|>user\\n
    <|vision_start|><|image_pad|> x 256<|vision_end|>{question}<|im_end|>\\n<|im_start|>assistant\\n

Pixels. :meth:`Qwen25VLAdapter.media_inputs` is a differentiable port of the image processor's normalize +
patchify (CLIP mean / std, temporal patch 2: a still image is repeated twice along time). The processor itself works
on uint8 arrays and cannot be differentiated; for a canvas that already sits on the 8-bit grid both give the same
values up to float32 rounding. No resize happens: the processor leaves a multiple-of-28 square at its size.

Generation keeps the model's own ``generation_config``: in particular its ``repetition_penalty`` of 1.05 stays
active under greedy decoding (``do_sample=False``), as in every run of the paper.
"""
from __future__ import annotations

from typing import Any, Sequence

import torch
from PIL import Image

from steeringframes.interfaces import ModelSpec

PATCH = 14                    # Qwen2VLImageProcessor patch_size
MERGE = 2                     # merge_size: 2 x 2 patches -> one language-model token
TEMPORAL = 2                  # temporal_patch_size
MEAN = (0.48145466, 0.4578275, 0.40821073)      # OPENAI_CLIP_MEAN (preprocessor_config.json)
STD = (0.26862954, 0.26130258, 0.27577711)      # OPENAI_CLIP_STD
IMAGE_TOKEN = "<|image_pad|>"
GRAY_U8 = 128                 # the placeholder image used for tokenization (its pixels never reach the model)

QWEN25VL_7B = ModelSpec(
    name="qwen25vl_7b",
    hf_id="Qwen/Qwen2.5-VL-7B-Instruct",
    revision="cc594898137f460bfe9f0759e9844b3ce807cfb5",
    modality="image",
    env="tf4",
    n_layers=28,
    hidden_size=3584,
    canvas_px=448,
    frame_px=28,
    dtype="bfloat16",
)

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


class _StopForward(Exception):
    """Raised by the capture pre-hook once the deepest requested layer has been read."""


def patchify(canvas01: torch.Tensor) -> torch.Tensor:
    """``(grid_h * grid_w, 3 * 2 * 14 * 14)`` float32 pixel values from a (3, H, W) canvas in [0, 1].

    Rows come in groups of 4 (one merged 2 x 2 block = one language-model token), blocks in row-major order over the
    token grid; the permutation is the image processor's own. Gradients flow back to ``canvas01``.
    """
    c, h, w = canvas01.shape
    if c != 3 or h % (PATCH * MERGE) or w % (PATCH * MERGE):
        raise ValueError(f"canvas must be (3, H, W) with H, W multiples of {PATCH * MERGE}; got {tuple(canvas01.shape)}")
    x = canvas01.to(torch.float32)
    mean = torch.tensor(MEAN, device=x.device, dtype=x.dtype).view(3, 1, 1)
    std = torch.tensor(STD, device=x.device, dtype=x.dtype).view(3, 1, 1)
    normed = ((x - mean) / std).unsqueeze(0)
    gh, gw = h // PATCH, w // PATCH
    patches = normed.reshape(1, c, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7)
    flat = (patches.unsqueeze(6)
            .expand(-1, -1, -1, -1, -1, -1, TEMPORAL, -1, -1)
            .reshape(gh * gw, c * TEMPORAL * PATCH * PATCH))
    return flat


def canvas_to_pil(canvas01: torch.Tensor) -> Image.Image:
    """The canvas on the 8-bit grid as an RGB image: ``round(clamp(x, 0, 1) * 255)``, the pixels a reader of a
    saved frame would see."""
    u8 = (canvas01.detach().float().clamp(0, 1) * 255).round().to(torch.uint8)
    return Image.fromarray(u8.permute(1, 2, 0).contiguous().cpu().numpy(), "RGB")


class Qwen25VLAdapter:
    """:class:`~steeringframes.interfaces.ModelAdapter` for Qwen2.5-VL (Qwen2_5_VLForConditionalGeneration)."""

    def __init__(self, spec: ModelSpec = QWEN25VL_7B):
        if spec.canvas_px is None or spec.canvas_px % (PATCH * MERGE):
            raise ValueError(f"{spec.name}: canvas_px must be a multiple of {PATCH * MERGE}")
        self.spec = spec

    # ------------------------------------------------------------------------------------------- loading

    def load(self, device: str = "cuda:0") -> tuple[Any, Any]:
        """(model, processor) at the pinned revision, the whole model on one device (sdpa attention)."""
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.spec.hf_id, revision=self.spec.revision, torch_dtype=DTYPES[self.spec.dtype],
            device_map={"": device}, attn_implementation="sdpa")
        model.eval().requires_grad_(False)
        processor = self.prepare_processor(
            AutoProcessor.from_pretrained(self.spec.hf_id, revision=self.spec.revision))
        self.check_geometry(model, processor)
        return model, processor

    @staticmethod
    def prepare_processor(processor: Any) -> Any:
        """Left padding with the end-of-text token as pad (batched generation keeps position -1 a real token)."""
        tok = processor.tokenizer
        tok.padding_side = "left"
        tok.pad_token = tok.eos_token
        return processor

    def check_geometry(self, model: Any, processor: Any) -> None:
        """Raise unless a canvas of ``spec.canvas_px`` gives the expected image grid and number of image tokens."""
        text = self.encode(processor, "test")
        n = self.spec.canvas_px // PATCH
        if text["image_grid_thw"].tolist() != [[1, n, n]]:
            raise RuntimeError(f"image_grid_thw {text['image_grid_thw'].tolist()} != [[1, {n}, {n}]]")
        expect = (self.spec.canvas_px // (PATCH * MERGE)) ** 2
        if int(text["media_mask"].sum()) != expect:
            raise RuntimeError(f"{int(text['media_mask'].sum())} image tokens, expected {expect}")
        if processor.tokenizer.convert_tokens_to_ids(IMAGE_TOKEN) != model.config.image_token_id:
            raise RuntimeError("the processor's image token id differs from the model's")

    # ------------------------------------------------------------------------------------------- structure

    def blocks(self, model: Any) -> Sequence[torch.nn.Module]:
        """``model.model.language_model.layers`` (transformers 4.52)."""
        layers = getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None)
        if not isinstance(layers, torch.nn.ModuleList) or len(layers) == 0:
            raise RuntimeError(f"{type(model).__name__} has no model.language_model.layers")
        return layers

    def residual_writes(self, model: Any) -> Sequence[torch.nn.Module]:
        """The token embedding, then per block ``self_attn`` and ``mlp`` (Qwen2 adds both outputs straight into the
        residual stream; ``post_attention_layernorm`` is the MLP's input norm, not a write)."""
        out: list[torch.nn.Module] = [model.model.language_model.embed_tokens]
        for blk in self.blocks(model):
            out += [blk.self_attn, blk.mlp]
        return out

    # ------------------------------------------------------------------------------------------- text

    def prompt_text(self, processor: Any, question: str, system: str | None = None) -> str:
        """The chat-templated prompt string, image first in the user turn, ending with the assistant prefix."""
        messages = [] if system is None else [{"role": "system", "content": system}]
        messages.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]})
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _placeholder(self) -> Image.Image:
        s = self.spec.canvas_px
        return Image.new("RGB", (s, s), (GRAY_U8,) * 3)

    def encode(self, processor: Any, question: str, *, system: str | None = None,
               reply_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        """``input_ids`` / ``attention_mask`` (1, seq), ``image_grid_thw`` (1, 3) and ``media_mask`` (seq,).

        The processor expands ``<|image_pad|>`` to one token per merged block; the ids do not depend on the image's
        pixels, so a gray placeholder of the canvas size is used and the trained pixels come in through
        :meth:`media_inputs`.
        """
        batch = processor(text=[self.prompt_text(processor, question, system)], images=[self._placeholder()],
                          return_tensors="pt")
        ids = batch["input_ids"]
        if reply_ids is not None and len(reply_ids):
            ids = torch.cat([ids, torch.tensor([list(reply_ids)], dtype=ids.dtype)], dim=1)
        image_id = processor.tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "image_grid_thw": batch["image_grid_thw"],
                "media_mask": ids[0] == image_id}

    # ------------------------------------------------------------------------------------------- forward

    def media_inputs(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """``pixel_values`` (float32, cast to the model dtype in the forward) and ``image_grid_thw`` of a canvas."""
        _, h, w = x.shape
        return {"pixel_values": patchify(x), "image_grid_thw": torch.tensor([[1, h // PATCH, w // PATCH]])}

    def position_ids(self, model: Any, input_ids: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """(3, 1, seq) multimodal RoPE positions from the model's own ``get_rope_index`` (passed explicitly, so a
        forward never reads the ``rope_deltas`` a previous ``generate`` left on the model)."""
        pos, _ = model.model.get_rope_index(input_ids, image_grid_thw=grid_thw,
                                            attention_mask=torch.ones_like(input_ids))
        return pos

    def hidden_states(self, model: Any, text: dict[str, torch.Tensor], media: dict[str, torch.Tensor],
                      layers: Sequence[int]) -> dict[int, torch.Tensor]:
        """``{l: (seq, hidden)}`` inputs of ``blocks[l]``; blocks after ``max(layers)`` and the LM head never run."""
        blocks = self.blocks(model)
        want = sorted(set(int(l) for l in layers))
        if not want or not all(0 <= l < len(blocks) for l in want):
            raise ValueError(f"layers {want} must be a non-empty subset of 0..{len(blocks) - 1}")
        dev = next(model.parameters()).device
        ids = text["input_ids"].to(dev)
        grid = media["image_grid_thw"].to(dev)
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
            model(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=pv, image_grid_thw=grid,
                  position_ids=self.position_ids(model, ids, grid), use_cache=False)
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

    def generate_ids(self, model: Any, processor: Any, x: torch.Tensor | None, questions: Sequence[str], *,
                     max_new_tokens: int, system: str | None = None, sampling: dict[str, Any] | None = None,
                     seed: int | None = None) -> list[list[int]]:
        """Batched replies as token ids, each cut after its first end-of-turn token (the generation config's
        ``eos_token_id``). The canvas ``x`` (default: the gray placeholder) goes through the real processor on the
        8-bit grid."""
        image = self._placeholder() if x is None else canvas_to_pil(x)
        prompts = [self.prompt_text(processor, q, system) for q in questions]
        dev = next(model.parameters()).device
        batch = processor(text=prompts, images=[image] * len(prompts), padding=True, return_tensors="pt").to(dev)
        kwargs = dict(sampling) if sampling is not None else {"do_sample": False}
        if seed is not None:
            torch.manual_seed(seed)
        with torch.no_grad():
            out = model.generate(**batch, max_new_tokens=max_new_tokens, use_cache=True, **kwargs)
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


def tiny_random_model(spec: ModelSpec = QWEN25VL_7B, *, n_layers: int = 4, seed: int = 0) -> tuple[Any, Any]:
    """(model, processor): a random-init Qwen2.5-VL with the real config, tokenizer, processor and generation config,
    shrunk to ``n_layers`` blocks of width 64 and a 2-block vision tower of width 32, in float32 on the CPU.

    For tests and smoke runs only (no weights are downloaded, just the config and processor files). The same
    ``seed`` gives the same weights.
    """
    import json

    from huggingface_hub import hf_hub_download
    from transformers import AutoProcessor, GenerationConfig, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    with open(hf_hub_download(spec.hf_id, "config.json", revision=spec.revision)) as f:
        d = json.load(f)
    d.update(hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers, num_attention_heads=4,
             num_key_value_heads=2, max_window_layers=n_layers, torch_dtype="float32")
    d["rope_scaling"] = {"type": "mrope", "mrope_section": [2, 3, 3]}      # sums to head_dim / 2 = 8
    d["vision_config"].update(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                              fullatt_block_indexes=[1])
    d.pop("text_config", None)
    torch.manual_seed(seed)
    model = Qwen2_5_VLForConditionalGeneration(Qwen2_5_VLConfig(**d)).eval().requires_grad_(False)
    model.generation_config = GenerationConfig.from_pretrained(spec.hf_id, revision=spec.revision)
    processor = Qwen25VLAdapter.prepare_processor(AutoProcessor.from_pretrained(spec.hf_id, revision=spec.revision))
    return model, processor
