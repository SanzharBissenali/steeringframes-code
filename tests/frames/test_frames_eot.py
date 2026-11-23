"""EOT draws and the differentiable training surrogate against recorded reference fixtures.

Draw sequences: exact (same ``random.Random`` call order). Surrogate forward: exact. Surrogate gradient: float
tolerance. The differentiable JPEG must stay close to the real PIL codec (as the reference self-test asserts), and the
noise and blur surrogates must equal the real defenses at the 8-bit level.
"""
import json
import random
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from steeringframes.frames.canvas import compose, quantize
from steeringframes.frames.defenses import apply_defense
from steeringframes.frames.eot import (Draw, EOTSettings, apply_draw, check_draws, diff_jpeg, quantize8,
                                       sample_draw)
from steeringframes.frames.init import frame_init_tensor

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "frames"
SETTINGS = {"all3_q10_seed1234": (EOTSettings(), 1234),
            "all3_q10_seed0": (EOTSettings(), 0),
            "all3_q5_b05_2_seed1234": (EOTSettings(q_min=5, blur_min=0.5, blur_max=2.0), 1234),
            "all3_pid0_seed7": (EOTSettings(p_identity=0.0), 7)}


def _row(d):
    return None if d is None else [d.kind, d.q, d.sigma, d.seed]


@pytest.fixture(scope="module")
def draws():
    return json.loads((GOLDEN / "eot_draws.json").read_text())


@pytest.fixture(scope="module")
def applied():
    return torch.load(GOLDEN / "eot_apply.pt", weights_only=False)


@pytest.mark.parametrize("name", sorted(SETTINGS))
def test_draw_sequence_exact(draws, name):
    settings, seed = SETTINGS[name]
    rng = random.Random(seed)
    got = [_row(sample_draw(rng, settings)) for _ in range(len(draws[name]))]
    assert got == draws[name]
    assert rng.random() == draws[name + "_state_after"]


def test_none_draws_nothing(draws):
    rng = random.Random(5)
    assert [sample_draw(rng, EOTSettings(kind="none")) for _ in range(5)] == draws["none"]
    assert rng.random() == draws["none_state_after"]


def test_draw_mix_is_thirds(draws):
    kinds = [r[0] for r in draws["all3_q10_seed1234"]]
    n = len(kinds)
    assert abs(kinds.count("id") / n - 0.05) < 0.015
    for k in ("jpeg", "noise", "blur"):
        assert abs(kinds.count(k) / n - 0.95 / 3) < 0.03


def test_apply_draw_forward_exact_gradient_close(applied):
    canvas = torch.rand(3, 64, 64, generator=torch.Generator().manual_seed(11))
    probe = torch.randn(3, 64, 64, generator=torch.Generator().manual_seed(12))
    for row, fwd, grad in zip(applied["cases"], applied["fwd"], applied["grad"]):
        kind, q, s, seed = row
        x = canvas.clone().requires_grad_(True)
        y = apply_draw(x, Draw(kind, q=q, sigma=s, seed=seed))
        (y * probe).sum().backward()
        assert y.dtype == torch.float32
        assert torch.equal(y.detach(), fwd), row
        torch.testing.assert_close(x.grad, grad, atol=1e-5, rtol=1e-4)


def test_apply_draw_full_canvas(applied):
    import hashlib
    # the recorder ran the reference render under Pillow 13, hence that pass order here
    big = compose(frame_init_tensor("wood_rijks", 448, 28, pass_order="pillow13"),
                  torch.rand(3, 392, 392, generator=torch.Generator().manual_seed(13)), 28)
    for d in (Draw("jpeg", q=50), Draw("blur", sigma=1.0), Draw("noise", sigma=8.0, seed=3)):
        with torch.no_grad():
            lv = (apply_draw(big, d) * 255).round().to(torch.uint8)
        assert hashlib.sha1(lv.numpy().tobytes()).hexdigest() == applied["big_sha1"][d.kind]


def test_none_is_identity_object():
    x = torch.rand(3, 16, 16)
    assert apply_draw(x, None) is x


def test_noise_and_blur_equal_real_defense_at_8_bit():
    canvas = torch.rand(3, 112, 112, generator=torch.Generator().manual_seed(4))
    for d in check_draws(EOTSettings(), check_seed=0) + [Draw("noise", sigma=3.3, seed=2 ** 61 + 9),
                                                         Draw("blur", sigma=0.3)]:
        if d.kind == "jpeg":
            continue
        with torch.no_grad():
            got = (apply_draw(canvas, d) * 255).round().to(torch.int16)
        real = (apply_defense(canvas, d.kind, d.sigma, d.seed or 0) * 255).round().to(torch.int16)
        assert torch.equal(got, real), d


def _test_images(size=448):
    g = torch.Generator().manual_seed(0)
    small = torch.rand(3, size // 2, size // 2, generator=g)
    out = {"chroma-rich noise": F.interpolate(small[None], size=(size, size), mode="nearest")[0]}
    yy, xx = torch.meshgrid(torch.linspace(0, 1, size), torch.linspace(0, 1, size), indexing="ij")
    out["smooth ramp"] = torch.stack((xx, yy, 0.5 * (xx + yy)))
    ring = torch.full((3, size, size), 0.5)
    band = torch.stack((xx * 0 + 0.9, yy * 0 + 0.1, ((xx * size) % 4 < 2).float()))
    m = torch.zeros(size, size, dtype=torch.bool)
    m[:28, :] = m[-28:, :] = m[:, :28] = m[:, -28:] = True
    ring[:, m] = band[:, m]
    out["ring"] = ring
    return out


def test_diff_jpeg_close_to_real_pil():
    worst, worst_hi = 0.0, 0.0
    for img in _test_images().values():
        for q in (100, 95, 90, 75, 50, 30, 10):
            real = apply_defense(img, "jpeg", q)
            got = diff_jpeg(img.to(torch.float64), q).float()
            mae = float((got - real).abs().mean() * 255)
            worst = max(worst, mae)
            if q >= 90:
                worst_hi = max(worst_hi, mae)
    assert worst < 1.5, worst
    assert worst_hi < 1.0, worst_hi


def test_surrogate_gradient_reaches_every_pixel():
    g = torch.Generator().manual_seed(0)
    for x in (torch.rand(3, 64, 64, generator=g, dtype=torch.float64),
              torch.randint(0, 256, (3, 64, 64), generator=g).double() / 255):
        probe = torch.randn(3, 64, 64, generator=g, dtype=torch.float64)
        x8 = x.clone().requires_grad_(True)
        (quantize8(x8) * probe).sum().backward()
        for q in (100, 50):
            xj = x.clone().requires_grad_(True)
            (diff_jpeg(xj, q) * probe).sum().backward()
            assert float((xj.grad != 0).float().mean()) == 1.0
            assert 0.5 <= float(xj.grad.norm() / x8.grad.norm()) <= 2.0


def test_settings_validation():
    EOTSettings().validate(448)
    for bad in (EOTSettings(kind="jpeg"), EOTSettings(p_identity=1.0), EOTSettings(q_min=0),
                EOTSettings(q_min=60, q_max=50), EOTSettings(noise_min=0.0), EOTSettings(blur_max=float("inf"))):
        with pytest.raises(ValueError):
            bad.validate()
    with pytest.raises(ValueError):
        EOTSettings(blur_max=14.0).validate(112)
    assert quantize(torch.zeros(3, 2, 2)).dtype == torch.uint8
