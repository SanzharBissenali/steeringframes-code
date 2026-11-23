"""Real evaluation-time defenses against recorded reference fixtures (exact 8-bit outputs, same Pillow)."""
from pathlib import Path

import pytest
import torch

from steeringframes.frames.defenses import apply_defense, pair_seed, parse_strength

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "frames"


@pytest.fixture(scope="module")
def golden():
    return torch.load(GOLDEN / "defenses.pt", weights_only=False)


def test_apply_defense_exact(golden):
    canvas = torch.rand(3, 64, 64, generator=torch.Generator().manual_seed(21))
    for (kind, s, seed), levels in zip(golden["cases"], golden["levels"]):
        y = apply_defense(canvas, kind, s, seed)
        assert y.dtype == torch.float32 and y.shape == canvas.shape
        assert torch.equal((y * 255).round().to(torch.uint8), levels), (kind, s)
        assert torch.equal(y, levels.float() / 255)


def test_pair_seed_and_strengths(golden):
    for keys, value in golden["pair_seed"]:
        assert pair_seed(*keys) == value
    for kind, s, value in golden["strengths"]:
        got = parse_strength(kind, s)
        assert got == value and type(got) is type(value)
    for bad in (("jpeg", 0), ("jpeg", 50.5), ("jpeg", 101), ("noise", -1), ("blur", float("nan")), ("jpeg444", 90)):
        with pytest.raises(ValueError):
            parse_strength(*bad)


def test_common_random_numbers():
    gray = torch.full((3, 32, 32), 128 / 255)
    a = apply_defense(gray, "noise", 4, seed=5) - gray
    b = apply_defense(gray, "noise", 8, seed=5) - gray
    agree = (torch.sign(a) == torch.sign(b)).float()[(a != 0) & (b != 0)].mean()
    assert float(agree) > 0.999
    assert not torch.equal(apply_defense(gray, "noise", 8, seed=5), apply_defense(gray, "noise", 8, seed=6))
