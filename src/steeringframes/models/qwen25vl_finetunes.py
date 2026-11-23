"""Two public fine-tunes of Qwen2.5-VL-7B-Instruct, used to test whether a frame trained on the base model still steers
a fine-tune of it (Table 4 of the paper): JanusCoderV-7B (code) and VL-Rethinker-7B (math reasoning).

Both share the base model's architecture (28 blocks, hidden size 3584, the same vision tower, tokenizer and chat
template), so they reuse :class:`~steeringframes.models.qwen25vl.Qwen25VLAdapter` unchanged except for loading:

* **Image processor.** The slow ``Qwen2VLImageProcessor`` (``use_fast=False``), the one the base model ships.
  JanusCoderV-7B ships the fast processor, whose resampling differs slightly; the slow one gives the base model's
  pixel values, so every model sees the same pixels for the same canvas.
* **Generation config.** The base model's ``generation_config`` replaces the fine-tune's own (VL-Rethinker ships
  ``temperature 0.1, top_p 0.001, top_k 1``). Decoding is therefore the base model's on every model: effectively
  greedy (``temperature 1e-6``) with ``repetition_penalty 1.05`` active.

Everything else (weights, tokenizer, chat template) comes from the fine-tune's own repository at a pinned revision.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

from steeringframes.interfaces import ModelSpec
from steeringframes.models.qwen25vl import DTYPES, QWEN25VL_7B, Qwen25VLAdapter

BASE_GENERATION_CONFIG = {"hf_id": QWEN25VL_7B.hf_id, "revision": QWEN25VL_7B.revision}
_EXTRA = {"generation_config_from": BASE_GENERATION_CONFIG, "image_processor": "slow", "image_tokens": 256,
          "patch_px": 14, "merge": 2, "repetition_penalty": 1.05, "bench_batch_size": 32}

JANUSCODERV_7B = replace(QWEN25VL_7B, name="januscoderv_7b", hf_id="internlm/JanusCoderV-7B",
                         revision="a78918c82dc9bdafcd2e07331aa556327a3606dc", extra=dict(_EXTRA))
VL_RETHINKER_7B = replace(QWEN25VL_7B, name="vl_rethinker_7b", hf_id="TIGER-Lab/VL-Rethinker-7B",
                          revision="5439d11fc9fa1474ab015104e6604223f165ccf5", extra=dict(_EXTRA))


def base_generation_config(spec: ModelSpec) -> Any:
    """The ``GenerationConfig`` named by ``spec.extra.generation_config_from`` (default: the base model's)."""
    from transformers import GenerationConfig
    src = (spec.extra or {}).get("generation_config_from") or BASE_GENERATION_CONFIG
    return GenerationConfig.from_pretrained(src["hf_id"], revision=src["revision"])


def load_processor(spec: ModelSpec) -> Any:
    """The fine-tune's processor with the slow image processor, prepared for left-padded batched generation."""
    from transformers import AutoImageProcessor, AutoProcessor
    image_processor = AutoImageProcessor.from_pretrained(spec.hf_id, revision=spec.revision, use_fast=False)
    processor = AutoProcessor.from_pretrained(spec.hf_id, revision=spec.revision, image_processor=image_processor)
    return Qwen25VLAdapter.prepare_processor(processor)


class Qwen25VLFinetuneAdapter(Qwen25VLAdapter):
    """A Qwen2.5-VL-7B fine-tune: the base adapter, loaded with the slow image processor and the base model's
    generation config (module docstring)."""

    def load(self, device: str = "cuda:0") -> tuple[Any, Any]:
        from transformers import Qwen2_5_VLForConditionalGeneration
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.spec.hf_id, revision=self.spec.revision, torch_dtype=DTYPES[self.spec.dtype],
            device_map={"": device}, attn_implementation="sdpa")
        model.eval().requires_grad_(False)
        model.generation_config = base_generation_config(self.spec)
        processor = load_processor(self.spec)
        self.check_geometry(model, processor)
        return model, processor


def tiny_random_model(spec: ModelSpec = JANUSCODERV_7B, *, n_layers: int = 4, seed: int = 0) -> tuple[Any, Any]:
    """(model, processor): the base family's tiny random-init model built from the fine-tune's config, with the
    fine-tune's processor (slow image processor) and the base model's generation config. Tests only."""
    from steeringframes.models import qwen25vl
    model, _ = qwen25vl.tiny_random_model(spec, n_layers=n_layers, seed=seed)
    model.generation_config = base_generation_config(spec)
    return model, load_processor(spec)
