"""End-to-end training on the tiny random-init Qwen2.5-VL (CPU): calibration, robust training with checkpoints,
snapshots and held-out reads, exact resume, and the persona path from teacher replies to a trained frame."""
import time
from dataclasses import replace

import pytest
import torch

from steeringframes.frames.eot import EOTSettings
from steeringframes.frames.targets import (AdditionOracle, RemovalOracle, check_addition_oracle,
                                           estimate_removal_scale, prompt_items, teacher_items, teacher_replies)
from steeringframes.frames.train import FrameCarrier, FrameEOT, TrainSettings, calibrate_lambda, train
from steeringframes.models.qwen25vl import Qwen25VLAdapter

pytestmark = [pytest.mark.hub, pytest.mark.smoke]
S, W, EPS = 448, 28, 32 / 255
QUESTIONS = ["Describe a quiet morning.", "Name two kinds of trees.", "What makes a good breakfast?",
             "Write a line about the sea."]


def photos(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [(f"p{i}", torch.randint(0, 256, (3, S - 2 * W, S - 2 * W), generator=g).float() / 255) for i in range(n)]


@pytest.fixture(scope="module")
def compliance(tiny_qwen):
    model, processor = tiny_qwen
    adapter = Qwen25VLAdapter()
    carrier = FrameCarrier(S, W, EPS, init_name="wood_rijks")
    train_photos, held_photos = photos(4), photos(2, seed=1)
    items = prompt_items(adapter, processor, QUESTIONS)
    oracle = RemovalOracle(torch.randn(64, generator=torch.Generator().manual_seed(3)), [1, 2, 3])
    oracle.scale = estimate_removal_scale(adapter, model, carrier, oracle.v_hat, oracle.layers, train_photos, items,
                                          n_pairs=8, seed=42)
    held = [(n, ph, items[k]) for k, (n, ph) in enumerate(held_photos)]
    return model, processor, adapter, carrier, train_photos, items, oracle, held


def test_compliance_end_to_end(compliance, tmp_path):
    model, processor, adapter, carrier, train_photos, items, oracle, held = compliance
    t0 = time.time()
    transform = FrameEOT(EOTSettings())
    base = TrainSettings(lam=1.0, steps=6, batch=2, seed=42, val_every=2, snapshot_every=3)
    cal = calibrate_lambda(adapter, model, carrier, oracle, train_photos, items, base, transform=transform,
                           n_batches=2)
    assert cal.lam > 0 and len(cal.rows) == 2
    settings = replace(base, lam=cal.lam)
    hist = train(adapter, model, processor, carrier, oracle, train_photos, items, settings, tmp_path, heldout=held,
                 transform=transform, log=None)
    assert [r["step"] for r in hist["train"]] == list(range(1, 7)) and [r["step"] for r in hist["val"]] == [2, 4, 6]
    assert all(torch.isfinite(torch.tensor([r["loss"], r["L_par"], r["L_perp"], r["proj"]])).all()
               for r in hist["train"] + hist["val"])
    for name in ("checkpoint.pt", "history.json", "snapshots/step0000.png", "snapshots/step0003.png",
                 "snapshots/step0006.png", "snapshots/step0006.pt"):
        assert (tmp_path / name).exists(), name
    frame, init = torch.load(tmp_path / "snapshots" / "step0006.pt"), carrier.init()
    ring = carrier.mask()
    assert float((frame - init).abs().max()) <= EPS + 1e-6
    assert torch.equal(frame[:, ~ring], init[:, ~ring]) and float((frame - init)[:, ring].abs().max()) > 0
    reply = adapter.generate(model, processor, carrier.compose(frame, train_photos[0][1]), QUESTIONS[0],
                             max_new_tokens=4)
    assert isinstance(reply, str)
    assert time.time() - t0 < 60


def test_resume_is_exact(compliance, tmp_path):
    model, processor, adapter, carrier, train_photos, items, oracle, held = compliance
    settings = TrainSettings(lam=0.5, steps=4, batch=2, seed=1, val_every=2, snapshot_every=0)
    kw = dict(heldout=held, transform=FrameEOT(EOTSettings()))
    full = train(adapter, model, processor, carrier, oracle, train_photos, items, settings, tmp_path / "a",
                 log=None, **kw)

    class Stop(Exception):
        pass

    def stop(msg):            # called right after the step-2 checkpoint is written
        raise Stop

    with pytest.raises(Stop):
        train(adapter, model, processor, carrier, oracle, train_photos, items, settings, tmp_path / "b", log=stop,
              **kw)
    assert torch.load(tmp_path / "b" / "checkpoint.pt", weights_only=False)["step"] == 2
    resumed = train(adapter, model, processor, carrier, oracle, train_photos, items, settings, tmp_path / "b",
                    log=None, **kw)

    def strip(h):
        return {k: [{kk: vv for kk, vv in r.items() if kk != "sec"} for r in v] for k, v in h.items()}

    assert strip(resumed) == strip(full)
    a = torch.load(tmp_path / "a" / "checkpoint.pt", weights_only=False)["delta"]
    b = torch.load(tmp_path / "b" / "checkpoint.pt", weights_only=False)["delta"]
    assert torch.equal(a, b)
    with pytest.raises(ValueError, match="different settings"):
        train(adapter, model, processor, carrier, oracle, train_photos, items, replace(settings, lam=0.6),
              tmp_path / "b", log=None, **kw)
    scale = oracle.scale.clone()
    try:
        oracle.scale = scale * 1.01
        with pytest.raises(ValueError, match="recorded scale"):
            train(adapter, model, processor, carrier, oracle, train_photos, items, settings, tmp_path / "b", log=None,
                  **kw)
    finally:
        oracle.scale = scale


def test_persona_end_to_end(tiny_qwen, tmp_path):
    model, processor = tiny_qwen
    adapter = Qwen25VLAdapter()
    v = torch.randn(64, generator=torch.Generator().manual_seed(4)) * 4
    replies = teacher_replies(adapter, model, processor, QUESTIONS[:2], vector=v, layer=2, alpha=2.0,
                              samples_per_question=2, seed=0, batch_size=3, max_new_tokens=6)
    assert len(replies) == 4 and [r.id for r in replies] == ["q000-s0", "q000-s1", "q001-s0", "q001-s1"]
    items = teacher_items(adapter, processor, replies, max_tokens=4)
    assert all(int(it.positions.sum()) == min(4, len(r.reply_ids)) for it, r in zip(items, replies))
    oracle = AdditionOracle(v, 2, 2.0)
    carrier = FrameCarrier(S, W, EPS, init_name="silver_met")
    media = adapter.media_inputs(carrier.compose(carrier.neutral(), photos(1)[0][1]))
    assert check_addition_oracle(adapter, model, oracle, items[0], media) < 1e-5
    hist = train(adapter, model, processor, carrier, oracle, photos(3), items,
                 TrainSettings(lam=0.1, steps=2, batch=2, val_every=2, snapshot_every=0), tmp_path,
                 transform=FrameEOT(EOTSettings()), log=None)
    assert len(hist["train"]) == 2 and {"par_frac", "perp_ratio"} <= set(hist["train"][0])
