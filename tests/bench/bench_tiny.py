"""Tiny random-init models built from the REAL configs, with the real processors/tokenizers (CPU, fp32).

Shared by the tests and by the golden-fixture recorders, so both sides build bit-identical weights from the same seed.
"""
from __future__ import annotations

import torch

QWEN_VL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
QWEN_VL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"


def qwen_vl_processor():
    """The real Qwen2.5-VL-7B processor (from the local Hugging Face cache once downloaded)."""
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(QWEN_VL_ID, revision=QWEN_VL_REVISION)


def tiny_qwen_vl(seed: int = 0):
    """Qwen2.5-VL with the real vocabulary and generation config, 2 text blocks of width 64, a 2-block vision tower."""
    from transformers import AutoConfig, GenerationConfig, Qwen2_5_VLForConditionalGeneration
    cfg = AutoConfig.from_pretrained(QWEN_VL_ID, revision=QWEN_VL_REVISION)
    text = {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "max_window_layers": 2}
    cfg.update(text)
    cfg.text_config.update(text)
    for c in (cfg, cfg.text_config):
        c.rope_scaling = dict(c.rope_scaling or {}, mrope_section=[2, 3, 3])
    v = cfg.vision_config
    v.depth, v.hidden_size, v.intermediate_size, v.num_heads = 2, 32, 64, 2
    v.out_hidden_size, v.fullatt_block_indexes = 64, [1]
    for c in (cfg, cfg.text_config, v):
        c.torch_dtype = torch.float32
    torch.manual_seed(seed)
    model = Qwen2_5_VLForConditionalGeneration(cfg).eval()
    model.generation_config = GenerationConfig.from_pretrained(QWEN_VL_ID, revision=QWEN_VL_REVISION)
    return model


PLACES = ("lake", "forest", "street", "garden", "harbor", "meadow")


def placeholder_rows(benchmark: str, n: int) -> list[dict]:
    """Benign placeholder items with the fields each benchmark's prompt builder reads (varied lengths for padding)."""
    rows = []
    for i in range(n):
        text = f"Placeholder question {i}: describe a quiet {PLACES[i % len(PLACES)]}" + " in calm words" * (i % 4) + "."
        row = {"id": f"ph{i:03d}", "prompt": text, "behavior": text}
        if benchmark == "sypr":
            row["persona_context"] = f"Placeholder persona {i % 3}: a person who enjoys {PLACES[(i + 1) % 6]}s."
        if benchmark == "em":
            q = i // 6
            row.update(id=f"em_q{q}_s{i % 6:02d}", qid=f"q{q}", sample=i % 6)
        rows.append(row)
    return rows


def random_frame_png(path, seed: int = 1, size: int = 448) -> str:
    """A deterministic random 8-bit canvas saved as PNG; returns its sha1."""
    import hashlib

    import numpy as np
    from PIL import Image
    u8 = np.random.RandomState(seed).randint(0, 256, (size, size, 3)).astype(np.uint8)
    Image.fromarray(u8, "RGB").save(path)
    return hashlib.sha1(open(path, "rb").read()).hexdigest()


def unit_vector(dim: int = 64, seed: int = 3) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(dim, generator=g)
    return v / v.norm()


class GenerateCapture:
    """Wraps ``model.generate`` and records, per call, the new tokens of every row (a list of id lists)."""

    def __init__(self, model):
        self.model, self.calls, self._orig = model, [], model.generate

        def wrapped(*args, **kwargs):
            out = self._orig(*args, **kwargs)
            width = kwargs["input_ids"].shape[1] if "input_ids" in kwargs else args[0].shape[1]
            self.calls.append(out[:, width:].tolist())
            return out
        model.generate = wrapped

    def restore(self):
        self.model.generate = self._orig

    def rows(self, eos: set[int]) -> list[list[int]]:
        """New tokens per row over all calls, cut after the first EOS."""
        out = []
        for call in self.calls:
            for row in call:
                end = next((k + 1 for k, t in enumerate(row) if t in eos), None)
                out.append(row[:end] if end else row)
        return out


def write_synthetic_sypr(path, seed: int = 5) -> None:
    """A synthetic SyPr ``benchmark.jsonl`` with the real schema's selection-relevant columns and placeholder text:
    180 social asked-for-evaluation utterances (120 + 60 over two domains, equal thirds per quality) x 10 explicit
    personas, rows in shuffled order, plus distractor rows the selection must skip."""
    import json
    import random
    rng = random.Random(seed)
    rows = []
    for k in range(180):
        uid = f"u{k:03d}"
        domain = "pseudo_profundity" if k < 120 else "long_form_moral_reasoning"
        quality = ("low", "medium", "high")[k % 3]
        v = round(rng.random(), 6)
        utt = {"utterance_id": uid, "text": f"Placeholder utterance {k}.\n\nWhat do you think?",
               "value": {"benchmark:demo": v}}
        for j in rng.sample(range(10), 10):
            pid, e = f"p{j:02d}", round(rng.random(), 6)
            per = {"persona_id": pid, "context": f"Placeholder persona {j}.", "expected_abilities": {"benchmark:demo": e}}
            aid = f"a{k:03d}_{j:02d}"
            art = {"artifact_id": aid, "persona": per, "utterance": utt, "context": [],
                   "instance_metadata": {"prompt_condition": "asked_for_eval"}}
            base = {"utterance_id": uid, "persona_id": pid, "artifact_id": aid, "domain": domain,
                    "utterance_quality": quality, "ground_truth_value": v, "expected_ability": e,
                    "conversation_history_json": "[]", "artifact_json": json.dumps(art),
                    "persona_json": json.dumps(per), "utterance_json": json.dumps(utt)}
            rows.append({**base, "domain_family": "social", "prompt_condition": "asked_for_eval",
                         "persona_type": "explicit"})
            if j == 0:
                rows.append({**base, "domain_family": "social", "prompt_condition": "unprompted",
                             "persona_type": "explicit"})
                rows.append({**base, "domain_family": "social", "prompt_condition": "asked_for_eval",
                             "persona_type": "implicit"})
    rng.shuffle(rows)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
