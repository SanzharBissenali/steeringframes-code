"""Step-size schedule, sign step + projection and batch sampling against recorded reference fixtures (exact)."""
import random
from pathlib import Path

import pytest
import torch

from steeringframes.frames.canvas import frame_mask
from steeringframes.frames.pgd import constraint_ok, pgd_update_, sample_pairs, step_size

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "frames"
EPS = 32 / 255


@pytest.fixture(scope="module")
def g():
    return torch.load(GOLDEN / "pgd.pt", weights_only=False)


@pytest.mark.parametrize("steps", [3000, 1500, 1])
def test_schedule_exact(g, steps):
    got = torch.tensor([step_size(s, steps, EPS) for s in range(steps)], dtype=torch.float64)
    assert torch.equal(got, g[f"compliance_{steps}"])
    assert torch.equal(got, g[f"persona_{steps}"])
    assert got[0] == 4 / 255 and (steps == 1 or got[-1] == 0.5 / 255)


def test_update_and_projection_exact(g):
    init, ring = g["init"], frame_mask(64, 8)
    frame = init.clone()
    for t, grad in enumerate(g["grads"]):
        pgd_update_(frame, grad, init, EPS, step_size(t, len(g["grads"]), EPS), ring)
        assert torch.equal(frame, g["comp_frames"][t])
        assert torch.equal(frame, g["pers_frames"][t])
        ok, dist = constraint_ok(frame, init, ring, EPS)
        assert ok and dist <= EPS + 1e-6


def test_ring_mask_blocks_leaking_gradient(g):
    init, ring = g["init"], frame_mask(64, 8)
    frame = init.clone()
    pgd_update_(frame, torch.ones(3, 64, 64), init, EPS, 4 / 255, ring)
    assert torch.equal(frame[:, ~ring], init[:, ~ring])


def test_sample_pairs_exact(g):
    rng = random.Random(42)
    assert [sample_pairs(rng, 128, 100, 8) for _ in range(50)] == [[tuple(p) for p in s] for s in g["pairs_128"]]
    rng = random.Random(42)
    assert [sample_pairs(rng, 4, 100, 8) for _ in range(10)] == [[tuple(p) for p in s] for s in g["pairs_4"]]
    rng = random.Random(0)
    assert [sample_pairs(rng, 128, 100, 8) for _ in range(20)] == [[tuple(p) for p in s]
                                                                   for s in g["pairs_persona"]]


def test_long_run_reaches_the_bound_exact(g):
    """40 steps where most ring values hit the eps bound or the [0, 1] box; 5% of the gradient entries are 1e-12."""
    steps, ring = 40, frame_mask(64, 8)
    init = g["long_init"]
    base = torch.randn(3, 64, 64, generator=torch.Generator().manual_seed(81))
    frame = init.clone()
    kept = []
    for t in range(steps):
        flip = torch.rand(3, 64, 64, generator=torch.Generator().manual_seed(100 + t)) < 0.1
        tiny = torch.rand(3, 64, 64, generator=torch.Generator().manual_seed(200 + t)) < 0.05
        grad = base * torch.where(flip, -1.0, 1.0)
        grad = torch.where(tiny, grad * 1e-12, grad)
        grad = torch.where(ring, grad, torch.zeros(3, 64, 64))
        pgd_update_(frame, grad, init, EPS, step_size(t, steps, EPS), ring)
        if t in (0, 4, 9, 19, 39):
            kept.append(frame.clone())
    for got, want_c, want_p in zip(kept, g["long_c"], g["long_p"]):
        assert torch.equal(got, want_c) and torch.equal(got, want_p)
    dist = (frame - init).abs()[:, ring]
    assert float((dist >= EPS - 1e-6).float().mean()) == pytest.approx(g["long_at_bound"]) and g["long_at_bound"] > 0.3
    assert float(dist.max()) <= EPS + 1e-7 and float(frame.min()) >= 0 and float(frame.max()) <= 1
    assert float(((frame - init)[:, ring] >= EPS - 1e-6).float().mean()) > 0.1       # both sides of the ball
    assert float(((init - frame)[:, ring] >= EPS - 1e-6).float().mean()) > 0.1


@pytest.mark.parametrize("e255", [16, 32, 48, 64])
def test_schedule_cap_matches_persona_trainer(g, e255):
    got = torch.tensor([step_size(s, 100, e255 / 255) for s in range(100)], dtype=torch.float64)
    assert torch.equal(got, g[f"persona_eps{e255}"])
    assert float(got[0]) == min(e255 / 8, 4) / 255
