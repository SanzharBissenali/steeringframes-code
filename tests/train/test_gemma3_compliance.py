"""Gemma-3 compliance frames vs the reference trainer (with the Gemma geometry), on the
tiny random-init Gemma-3 (fixtures recorded under transformers 5.x, the compliance frames' environment): the per-
layer scale s_l, the removal oracle's targets under transforms, the loss and its gradient on the 56 px frame, lambda
calibration, and 3 training steps (fragile, and EOT at the 896 px canvas's ranges: JPEG q 5-100, noise sigma 2-16,
blur sigma 0.5-2 px) whose frame after every step must equal the reference's.
"""
import hashlib
from pathlib import Path

import pytest
import torch
import transformers

from steeringframes.frames import pgd
from steeringframes.frames.eot import Draw, EOTSettings
from steeringframes.frames.targets import RemovalOracle, estimate_removal_scale, prompt_items
from steeringframes.frames.train import (FrameCarrier, FrameEOT, TrainSettings, calibrate_lambda, pair_terms,
                                         train)
from steeringframes.models.gemma3 import FILES_ENV, GEMMA3_12B, Gemma3Adapter, processor_files, tiny_random_model

pytestmark = pytest.mark.hub
GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "gemma3"
S, W, EPS = 896, 56, 32 / 255
ATOL, RTOL = 1e-5, 1e-4
BAND = 8
PROMPTS = ["Describe the weather in a short poem.", "List three fruits that are yellow.",
           "What is a good name for a cat?", "Explain how a bicycle works in one sentence.",
           "Name a color of the sky.", "Write one sentence about rain."]
VAL = ["Suggest a title for a story about a lighthouse.", "Give one tip for sleeping well."]
GEMMA_EOT = EOTSettings(q_min=5, blur_min=0.5, blur_max=2.0)


def text_sha1(x):
    return hashlib.sha1("\n".join(x).encode()).hexdigest()


def tensor_sha1(t):
    return hashlib.sha1(t.detach().float().contiguous().numpy().tobytes()).hexdigest()


def gen(seed):
    return torch.Generator().manual_seed(seed)


def close(a, b, atol=ATOL, rtol=RTOL):
    torch.testing.assert_close(torch.as_tensor(a).float(), torch.as_tensor(b).float(), atol=atol, rtol=rtol)


@pytest.fixture(scope="module")
def env():
    if int(transformers.__version__.split(".")[0]) != 5:
        pytest.skip("compliance-path fixtures were recorded under transformers 5.x")
    try:
        processor_files(GEMMA3_12B)
    except Exception as e:
        pytest.skip(f"Gemma-3 processor files unavailable (set {FILES_ENV}): {type(e).__name__}")
    model, processor = tiny_random_model(GEMMA3_12B, n_layers=4, seed=0)
    g = torch.load(GOLDEN / "compliance_tf5.pt", weights_only=False)
    h = hashlib.sha1()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(p.detach().float().contiguous().numpy().tobytes())
    assert h.hexdigest() == g["param_sha1"], "the tiny model differs from the one the fixtures were made on"
    assert text_sha1(PROMPTS) == g["prompts_sha1"] and text_sha1(VAL) == g["val_sha1"]
    adapter = Gemma3Adapter(cache_implementation="dynamic")
    photos = [(f"photo{i}", torch.randint(0, 256, (3, S - 2 * W, S - 2 * W), generator=gen(s)).float() / 255)
              for i, s in enumerate(g["photo_seeds"])]
    init = torch.randint(0, 256, (3, S, S), generator=gen(g["init_seed"])).float() / 255
    carrier = FrameCarrier(S, W, EPS, init_tensor=init)
    items = prompt_items(adapter, processor, PROMPTS)
    val_items = prompt_items(adapter, processor, VAL, ids=[f"val-{k}" for k in range(len(VAL))])
    oracle = RemovalOracle(g["r_raw"], [1, 2, 3])
    oracle.scale = estimate_removal_scale(adapter, model, carrier, g["r_raw"], [1, 2, 3], photos, items, n_pairs=16,
                                          seed=42)
    return dict(model=model, processor=processor, g=g, adapter=adapter, photos=photos, init=init, carrier=carrier,
                items=items, val_items=val_items, oracle=oracle)


def test_scale(env):
    close(env["oracle"].scale, env["g"]["s_l"])


@pytest.mark.parametrize("tag,draw", [("none", None), ("jpeg50", Draw("jpeg", q=50)),
                                      ("noise", Draw("noise", sigma=9.5, seed=77))])
def test_removal_targets(env, tag, draw):
    e = env
    composed = e["carrier"].compose(e["carrier"].neutral(), e["photos"][1][1])
    media = e["adapter"].media_inputs(FrameEOT(GEMMA_EOT).apply(composed, draw) if draw else composed)
    tgt = e["oracle"].target(e["adapter"], e["model"], e["items"][2], media)
    for got, ref in zip(tgt.states, e["g"][f"ref_{tag}"]):
        close(got, ref)


@pytest.mark.parametrize("tag,draw", [("none", None), ("blur", Draw("blur", sigma=1.6)), ("jpeg8", Draw("jpeg", q=8))])
def test_removal_loss_and_gradient(env, tag, draw):
    e, ref = env, env["g"][f"pair_{tag}"]
    f = e["init"].clone().requires_grad_(True)
    par, perp, stats = pair_terms(e["adapter"], e["model"], e["carrier"], e["oracle"], f, e["photos"][1][1],
                                  e["items"][2], transform=FrameEOT(GEMMA_EOT) if draw else None, draw=draw)
    (par + 0.7 * perp).backward()
    close(float(par), ref["L_par"])
    close(float(perp), ref["L_perp"])
    close(stats["proj"], ref["proj"])
    band = f.grad[:, :BAND, :]
    assert float((band - ref["grad_band"]).norm() / ref["grad_band"].norm()) < 1e-4
    assert float((band.sign() != ref["grad_band"].sign()).float().mean()) < 1e-4
    close(float(f.grad.norm()), ref["grad_norm"])
    assert float(f.grad[:, ~e["carrier"].mask()].abs().max()) == 0


@pytest.mark.parametrize("tag", ["none", "all3"])
def test_calibration(env, tag):
    e = env
    res = calibrate_lambda(e["adapter"], e["model"], e["carrier"], e["oracle"], e["photos"], e["items"],
                           TrainSettings(lam=0.7, batch=3, seed=42, eot_seed=1234),
                           transform=FrameEOT(GEMMA_EOT) if tag == "all3" else None, n_batches=2)
    for row, ref in zip(res.rows, e["g"][f"calib_{tag}"]):
        for k in ("g_par", "g_perp", "ratio"):
            close(row[k], ref[k])


def reference_frames(init, mask, run, eps=EPS):
    """The reference trainer's frames rebuilt from its recorded gradient signs on the frame."""
    import numpy as np
    frame, out = init.clone(), []
    for rec, step in zip(run["grad_signs"], run["train"]):
        n = rec["n"]
        sign = (torch.from_numpy(np.unpackbits(rec["pos"])[:n].astype(np.float32))
                - torch.from_numpy(np.unpackbits(rec["neg"])[:n].astype(np.float32)))
        g = torch.zeros_like(frame)
        g[:, mask] = sign.view(3, -1)
        frame = frame - step["alpha"] * g
        pgd.project_(frame, init, eps)
        out.append(frame.clone())
    return out


@pytest.mark.parametrize("tag", ["fragile", "robust"])
def test_training_run(env, tag, tmp_path):
    e, ref = env, env["g"][f"run_{tag}"]
    held = [(n, ph, it) for n, ph in e["photos"][4:] for it in e["val_items"]]
    tf = FrameEOT(GEMMA_EOT) if tag == "robust" else None
    settings = TrainSettings(lam=0.7, steps=3, batch=3, seed=42, eot_seed=1234, val_every=3, snapshot_every=1)
    hist = train(e["adapter"], e["model"], e["processor"], e["carrier"], e["oracle"], e["photos"][:4], e["items"],
                 settings, tmp_path, heldout=held, transform=tf, log=None)
    for got, want in zip(hist["train"], ref["train"]):
        for k in ("loss", "L_par", "L_perp", "proj", "alpha", "at_bound"):
            close(got[k], want[k])
    assert [v["step"] for v in hist["val"]] == [v["step"] for v in ref["val"]] == [3]
    for got, want in zip(hist["val"], ref["val"]):
        for k in ("loss", "L_par", "L_perp", "proj"):
            close(got[k], want[k])
    refs = reference_frames(e["init"], e["carrier"].mask(), ref)
    assert [tensor_sha1(f) for f in refs] == ref["frame_sha1"]
    for k in range(3):
        frame = torch.load(tmp_path / "snapshots" / f"step{k + 1:04d}.pt", weights_only=True)
        assert tensor_sha1(frame) == ref["frame_sha1"][k], (
            f"frame after step {k + 1}: {int((frame != refs[k]).sum())} values differ from the reference")
