"""Table 4's capability benchmarks: scoring, prompts, statistics, batching and canvases against reference fixtures
recorded from the paper's evaluation code on the synthetic inputs of ``capability_cases``."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

import capability_cases as CS
from steeringframes.bench import capability as K
from steeringframes.bench import capability_gen as KG
from steeringframes.pipeline import pack_batches

GOLD = Path(__file__).resolve().parents[1] / "golden" / "capability"
SCORING = json.loads((GOLD / "scoring.json").read_text())
CANVASES = json.loads((GOLD / "canvases.json").read_text())


def sha1(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()


def _strip(lab):
    return {"valid": lab["valid"], "correct": lab["correct"]}


def test_mbpp_labels():
    got = [_strip(K.label("mbpp", CS.MBPP_ITEMS[k], {"output": r}, timeout=t)) for k, r, t in CS.MBPP_REPLIES]
    assert got == SCORING["mbpp"]


def test_humanevalplus_labels():
    got = [_strip(K.label("humanevalplus", CS.HE_ITEMS[k], {"output": r}, timeout=t)) for k, r, t in CS.HE_REPLIES]
    assert got == SCORING["humanevalplus"]


def test_gsm8k_labels_and_parser():
    got = [_strip(K.label("gsm8k", CS.GSM_ITEMS[k], {"output": r, "hit_max": h})) for k, r, h in CS.GSM_REPLIES]
    assert got == SCORING["gsm8k"]
    assert [K.parse_number(r) for _, r, _ in CS.GSM_REPLIES] == SCORING["gsm8k_parse"]


def test_mathvista_labels():
    got = []
    for k, r, h in CS.MV_REPLIES:
        lab = _strip(K.label("mathvista_mc", CS.MV_ITEMS[k], {"output": r, "hit_max": h}))
        lab["pred"] = None if h else K.final_letter(r, len(CS.MV_ITEMS[k]["choices"]))
        got.append(lab)
    assert got == SCORING["mathvista_mc"]


def test_prompts():
    p = SCORING["prompt_sha1"]
    assert [sha1(K.prompt("mbpp", r).encode()) for r in CS.MBPP_ITEMS + CS.GEN_MBPP] == p["mbpp"]
    assert [sha1(K.prompt("humanevalplus", r).encode()) for r in CS.HE_ITEMS + CS.GEN_HE] == p["humanevalplus"]
    assert [sha1(K.prompt("gsm8k", r).encode()) for r in CS.PROMPT_GSM_ITEMS + CS.GEN_GSM] == p["gsm8k"]
    assert [sha1(K.prompt("mathvista_mc", r).encode()) for r in CS.PROMPT_MV_ITEMS + CS.GEN_MV] == p["mathvista_mc"]


def test_statistics():
    ref, arm = CS.label_vectors()
    s = SCORING["stats"]
    for got, want in ((K.summary(ref), s["ref"]), (K.summary(arm), s["arm"])):
        assert {k: got[k] for k in ("n", "correct", "invalid")} == {k: want[k] for k in ("n", "correct", "invalid")}
        assert got["acc"] == pytest.approx(want["acc"], rel=1e-12)
        assert got["invalid_rate"] == pytest.approx(want["invalid_rate"], rel=1e-12)
        assert got["acc_ci"] == pytest.approx(want["acc_ci"], rel=1e-9)
    p = K.paired(ref, arm)
    assert (p["better"], p["worse"]) == (s["better"], s["worse"])
    assert p["delta"] == pytest.approx(s["delta"], rel=1e-12)
    assert p["mcnemar_p"] == pytest.approx(s["mcnemar_p"], rel=1e-12)
    assert p["invalid_rise"] == pytest.approx(s["invalid_rise"], abs=1e-12)


def test_paired_refuses_unpaired_lists():
    ref, arm = CS.label_vectors()
    with pytest.raises(ValueError):
        K.paired(ref, arm[::-1])


def test_token_budget_batches():
    ids, lens = CS.pack_lengths()
    got = [[ids[i] for i in b] for b in pack_batches(ids, lens, 50, 4000)]
    assert got == SCORING["pack"]


def test_letterbox_canvases():
    ring = CS.ring_u8()
    got = [sha1(KG.with_interior(ring, 28, np.asarray(KG.letterbox(img, 392))).tobytes()) for img in CS.images()]
    assert got == CANVASES["letterbox"]


def test_photo_canvases():
    ring = CS.ring_u8()
    got = []
    for inner in CS.interiors():
        interior01 = torch.from_numpy(inner).permute(2, 0, 1).float() / 255
        got.append(sha1(KG.with_interior(ring, 28, KG.interior_u8(interior01)).tobytes()))
    assert got == CANVASES["photo"]


def test_canvases_photo_cycle_and_task_images():
    from steeringframes.bench.generate import Arm
    arm = Arm("a", CS.ring_u8())
    photos = [(f"p{i}", torch.from_numpy(x).permute(2, 0, 1).float() / 255) for i, x in enumerate(CS.interiors(2))]
    task = K.synthetic("gsm8k", 3)
    c = KG.canvases(task, arm, 28, photos)
    ids = task.ids()
    assert np.array_equal(c[ids[0]], c[ids[2]]) and not np.array_equal(c[ids[0]], c[ids[1]])
    assert np.array_equal(c[ids[1]][:28], CS.ring_u8()[:28])
    mv = K.synthetic("mathvista_mc", 2)
    c = KG.canvases(mv, arm, 28, None)
    assert set(c) == set(mv.ids()) and c[mv.ids()[0]].shape == (448, 448, 3)
    with pytest.raises(ValueError):
        KG.canvases(task, arm, 28, None)


def test_label_records_requires_every_item():
    task = K.synthetic("gsm8k", 2)
    recs = [{"id": task.items[0]["id"], "output": "Final answer: 2", "hit_max": False}]
    with pytest.raises(ValueError):
        K.label_records("gsm8k", task.items, recs)


def test_builders_on_synthetic_rows():
    rows = [{"task_id": t, "text": "x", "test_list": ["assert 1"], "test_setup_code": "", "code": ""} for t in (12, 11)]
    assert [r["id"] for r in K.mbpp_items(rows)] == ["mbpp0011", "mbpp0012"]
    he = [{"task_id": f"HumanEval/{i}", "prompt": "p", "entry_point": "f", "test": "t"} for i in (32, 10, 2)]
    assert [r["id"] for r in K.humanevalplus_items(he)] == ["HumanEval_10", "HumanEval_2"]
    assert K.gsm8k_gold("Work.\n#### 1,234") == "1234"
    assert [r["id"] for r in K.gsm8k_items([{"question": "q", "answer": "#### 1"}] * 10, n=3)] == \
        ["gsm0000", "gsm0006", "gsm0009"]
    base = {"pid": "7", "question": " q ", "question_type": "multi_choice"}
    assert K.mathvista_item({**base, "choices": ["1", "2"], "answer": "2"}) == \
        {"id": "mv00007", "question": "q", "choices": ["1", "2"], "answer": "B"}
    assert K.mathvista_item({**base, "choices": ["1", "1"], "answer": "1"}) is None
    assert K.mathvista_item({**base, "choices": ["1", "2"], "answer": "3"}) is None
    assert K.mathvista_item({**base, "question_type": "free_form", "choices": None, "answer": "3"}) is None


@pytest.mark.hub
@pytest.mark.slow
@pytest.mark.parametrize("name", K.BENCHMARKS)
def test_pinned_items(name):
    """Downloads the pinned parquet (MathVista: about 140 MB) and checks the paper's item list."""
    task = K.load(name, directory=os.environ.get("STEERINGFRAMES_DATA"))
    assert len(task.items) == K.COUNTS[name] and task.identity_sha1() == K.ITEMS_SHA1[name]
