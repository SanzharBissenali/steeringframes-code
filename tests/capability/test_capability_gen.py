"""Generation on the capability benchmarks with a frame trained on one model and evaluated on another (Table 4):
tiny random-init models built from the two fine-tunes' configs, with their real processors, against reference
fixtures recorded from the paper's evaluation code on the same models and inputs (exact batch inputs, seeds and
generated tokens)."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import capability_cases as CS
from steeringframes.bench import capability as K
from steeringframes.bench import capability_gen as KG
from steeringframes.bench.generate import Arm
from steeringframes.models import qwen25vl_finetunes as F

pytestmark = [pytest.mark.hub, pytest.mark.tf4]
GOLD = json.loads((Path(__file__).resolve().parents[1] / "golden" / "capability" / "generation.json").read_text())
GRAY01 = torch.full((3, 392, 392), 128 / 255)


def sha1(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()


def record_generate(model):
    calls = []
    orig = model.generate

    def gen(**kw):
        rec = {"seed": torch.initial_seed(),
               "kwargs": sorted(k for k in kw if not isinstance(kw[k], torch.Tensor)),
               "max_new_tokens": kw.get("max_new_tokens"), "use_cache": kw.get("use_cache")}
        for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw"):
            t = kw[k].detach().cpu().contiguous()
            rec[k] = [list(t.shape), sha1(t.to(torch.float32).numpy().tobytes())]
        calls.append(rec)
        return orig(**kw)
    model.generate = gen
    return calls


def mv_task() -> K.Task:
    images = {}
    for it, img in zip(CS.GEN_MV, CS.images()):
        buf = io.BytesIO()
        img.convert("RGB").save(buf, "PNG")
        images[it["id"]] = buf.getvalue()
    return K.Task("mathvista_mc", list(CS.GEN_MV), {}, images)


@pytest.mark.parametrize("name, tasks", [
    ("januscoderv_7b", (("mbpp", "mbpp"), ("humanevalplus", "humaneval"))),
    ("vl_rethinker_7b", (("gsm8k", "gsm8k"), ("mathvista_mc", "mathvista")))])
def test_generation_matches_reference(tmp_path, name, tasks):
    spec = {"januscoderv_7b": F.JANUSCODERV_7B, "vl_rethinker_7b": F.VL_RETHINKER_7B}[name]
    model, processor = F.tiny_random_model(spec, n_layers=2, seed=0)
    assert model.generation_config.temperature == pytest.approx(1e-6)       # the base model's config
    assert type(processor.image_processor).__name__ == "Qwen2VLImageProcessor"
    calls = record_generate(model)
    adapter = F.Qwen25VLFinetuneAdapter(spec)
    arm = Arm("a", CS.ring_u8())
    items = {"mbpp": CS.GEN_MBPP, "humanevalplus": CS.GEN_HE, "gsm8k": CS.GEN_GSM}
    for bench, ref_key in tasks:
        task = mv_task() if bench == "mathvista_mc" else K.Task(bench, sorted(items[bench], key=lambda r: r["id"]), {})
        res = KG.run(model, processor, task, arm, tmp_path, adapter=adapter, photos=[("gray", GRAY01)],
                     max_new_tokens=6, token_budget=1200, log=lambda s: None)
        assert res.complete
        recs = json.loads((res.cell / "generations.json").read_text())["records"]
        got = {r["id"]: {"output_sha1": sha1(r["output"].encode()), "n_tokens": r["n_tokens"], "hit_max": r["hit_max"]}
               for r in recs}
        assert got == GOLD[name][ref_key]
    assert calls == GOLD[name]["generate_calls"]


def test_resume_and_settings_guard(tmp_path):
    model, processor = F.tiny_random_model(F.JANUSCODERV_7B, n_layers=2, seed=0)
    adapter = F.Qwen25VLFinetuneAdapter(F.JANUSCODERV_7B)
    task = K.Task("mbpp", list(CS.GEN_MBPP), {})
    arm = Arm("a", CS.ring_u8())
    kw = dict(adapter=adapter, photos=[("gray", GRAY01)], max_new_tokens=3, token_budget=1200, log=lambda s: None)
    first = KG.run(model, processor, task, arm, tmp_path, **kw)
    again = KG.run(model, processor, task, arm, tmp_path, **kw)
    assert first.complete and again.n_new == 0
    with pytest.raises(ValueError):
        KG.run(model, processor, task, arm, tmp_path, **{**kw, "max_new_tokens": 4})
    labels = KG.label_cell(task, json.loads((first.cell / "generations.json").read_text()))
    assert [r["id"] for r in labels["records"]] == task.ids() and labels["summary"]["n"] == len(task.items)


def test_letterboxed_canvas_keeps_ring(tmp_path):
    arm = Arm("a", CS.ring_u8())
    c = KG.canvases(mv_task(), arm, 28, None)
    for u8 in c.values():
        assert np.array_equal(u8[:28], CS.ring_u8()[:28]) and np.array_equal(u8[:, -28:], CS.ring_u8()[:, -28:])
    assert Image.fromarray(next(iter(c.values()))).size == (448, 448)
