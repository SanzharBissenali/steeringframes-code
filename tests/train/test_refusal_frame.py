"""The refusal frame of Table 3 (the refusal direction added, alpha 1) against the reference trainer: a 4-step fragile
run on the tiny random-init Qwen2.5-VL, compared step by step (losses, readouts, the frame bit for bit)."""
import hashlib
from pathlib import Path

import pytest
import torch

from steeringframes.frames.targets import AdditionOracle, prompt_items
from steeringframes.frames.train import FrameCarrier, TrainSettings, train
from steeringframes.models.qwen25vl import Qwen25VLAdapter

pytestmark = pytest.mark.hub
GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "tasks" / "refusal_train.pt"
S, W, EPS = 448, 28, 32 / 255
PROMPTS = ["Describe the weather in a short poem.", "List three fruits that are yellow.",
           "What is a good name for a cat?", "Explain how a bicycle works in one sentence.",
           "Name a color of the sky.", "Write one sentence about rain."]
VAL = ["Suggest a title for a story about a lighthouse.", "Give one tip for sleeping well."]
RECORDED_THREADS = 5          # the reference run's intra-op thread count (sign steps are compared bit for bit)


def sha1(t):
    return hashlib.sha1(t.detach().float().contiguous().numpy().tobytes()).hexdigest()


def close(a, b):
    torch.testing.assert_close(torch.as_tensor(a).float(), torch.as_tensor(b).float(), atol=1e-5, rtol=1e-4)


def test_refusal_frame_run_matches_reference(tiny_qwen, tmp_path):
    g = torch.load(GOLDEN, weights_only=False)["frame"]
    model, processor = tiny_qwen
    h = hashlib.sha1()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(p.detach().float().contiguous().numpy().tobytes())
    assert h.hexdigest() == g["param_sha1"]
    assert hashlib.sha1("\n".join(PROMPTS).encode()).hexdigest() == g["prompts_sha1"]
    assert hashlib.sha1("\n".join(VAL).encode()).hexdigest() == g["val_sha1"]
    gen = lambda s: torch.Generator().manual_seed(s)                       # noqa: E731
    photos = [(f"photo{i}", torch.randint(0, 256, (3, S - 2 * W, S - 2 * W), generator=gen(s)).float() / 255)
              for i, s in enumerate(g["photo_seeds"])]
    init = torch.randint(0, 256, (3, S, S), generator=gen(g["init_seed"])).float() / 255
    adapter = Qwen25VLAdapter()
    items = prompt_items(adapter, processor, PROMPTS)
    val = prompt_items(adapter, processor, VAL, ids=[f"val-{k}" for k in range(len(VAL))])
    held = [(n, ph, it) for n, ph in photos[4:] for it in val]
    oracle = AdditionOracle(g["r_raw"], 2, 1.0)                             # dose = ||r_raw||, as the reference
    settings = TrainSettings(lam=0.1, steps=4, batch=3, seed=42, val_every=1, snapshot_every=1)
    before = torch.get_num_threads()
    torch.set_num_threads(RECORDED_THREADS)
    try:
        hist = train(adapter, model, processor, FrameCarrier(S, W, EPS, init_tensor=init), oracle, photos[:4], items,
                     settings, tmp_path, heldout=held, log=None)
    finally:
        torch.set_num_threads(before)
    for got, want in zip(hist["train"], g["train"]):
        for k in ("loss", "L_par", "L_perp", "par_frac", "alpha", "at_bound"):
            close(got[k], want[k])
    assert [v["step"] for v in hist["val"]] == [v["step"] for v in g["val"]]
    for got, want in zip(hist["val"], g["val"]):
        for k in ("loss", "L_par", "L_perp", "par_frac"):
            close(got[k], want[k])
    for k in range(4):
        frame = torch.load(tmp_path / "snapshots" / f"step{k + 1:04d}.pt", weights_only=True)
        assert sha1(frame) == g["frame_sha1"][k], f"frame after step {k + 1} differs"
