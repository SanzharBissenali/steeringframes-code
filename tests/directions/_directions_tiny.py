"""Tiny random-init Qwen2.5-VL for the direction tests: the real config, tokenizer, processor and generation config of
Qwen2.5-VL-7B-Instruct (files from the Hub cache, no weights), shrunk to 4 blocks of width 64, float32, CPU."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

VL_ID, VL_REV = "Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5"
N_LAYERS = 4
GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "directions"


def tiny_vl_config(n_layers: int = N_LAYERS) -> dict:
    from huggingface_hub import hf_hub_download
    with open(hf_hub_download(VL_ID, "config.json", revision=VL_REV)) as f:
        d = json.load(f)
    d.update(hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers, num_attention_heads=4,
             num_key_value_heads=2, max_window_layers=n_layers, torch_dtype="float32")
    d["rope_scaling"] = {"type": "mrope", "mrope_section": [2, 3, 3]}
    d["vision_config"].update(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                              fullatt_block_indexes=[1])
    d.pop("text_config", None)
    return d


def tiny_vl(n_layers: int = N_LAYERS, seed: int = 0):
    """(model, processor) with the model's real generation config; the processor keeps its default (right) padding."""
    from transformers import AutoProcessor, GenerationConfig, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    d = tiny_vl_config(n_layers)
    torch.manual_seed(seed)
    model = Qwen2_5_VLForConditionalGeneration(Qwen2_5_VLConfig(**d)).eval().requires_grad_(False)
    model.generation_config = GenerationConfig.from_pretrained(VL_ID, revision=VL_REV)
    return model, AutoProcessor.from_pretrained(VL_ID, revision=VL_REV)


def fingerprint(model) -> dict:
    h = hashlib.sha1()
    total = 0.0
    for name, p in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(p.detach().float().contiguous().numpy().tobytes())
        total += float(p.double().sum())
    return {"sha1": h.hexdigest(), "sum": total}


def fake_judge(text: str) -> bool:
    """A deterministic stand-in for a refusal judge: a function of the exact reply bytes."""
    return sum(text.encode()) % 3 == 0


def load_golden(name: str):
    """A fixture recorded from the reference implementation (numbers only)."""
    path = GOLDEN / name
    if path.suffix == ".pt":
        return torch.load(path, map_location="cpu", weights_only=False)
    return json.loads(path.read_text())
