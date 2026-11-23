"""Audio defenses and their training draws, against recorded reference fixtures."""
import random

import numpy as np
import pytest
import torch

from audio_testkit import assert_close
import audio_testkit as K
from steeringframes.audio import codecs


def test_lowpass_matches_golden(golden):
    g = golden("codecs.pt")
    for cutoff, ref in g["lowpass"].items():
        got = codecs.lowpass(g["wave"], cutoff)
        assert got.dtype == torch.float32
        assert_close(got, ref)
    assert codecs.lowpass(g["wave"], 8.0) is g["wave"]                    # the Nyquist cutoff is the identity
    assert_close(codecs.lowpass_kernel(2.5), g["lowpass_kernel_2.5"], atol=1e-12, rel=1e-9)


def test_lowpass_is_differentiable_and_zero_phase():
    x = torch.zeros(2001, dtype=torch.float64, requires_grad=True)
    y = codecs.lowpass(x, 2.0)
    y[1000].backward()
    g = x.grad
    assert torch.allclose(g, g.flip(0))                                   # a symmetric (zero-phase) kernel
    assert abs(float(codecs.lowpass_kernel(3.0).sum()) - 1) < 1e-12        # unit DC gain


def test_noise_matches_golden(golden):
    g = golden("codecs.pt")
    for key, ref in g["noise"].items():
        snr, seed, n_prefix = key.split("_")
        snr, seed, n_prefix = float(snr), int(seed), int(n_prefix)
        got = codecs.add_noise(g["wave"], snr, codecs.rms(g["wave"][8000:]), seed, n_prefix)
        assert_close(got, ref)
    assert torch.equal(codecs.noise_vector(5000, 1200, 99), g["noise_vector"])


def test_noise_on_the_speech_does_not_depend_on_the_prefix():
    z_alone = codecs.noise_vector(3000, 0, 42)
    z_with = codecs.noise_vector(3000 + 700, 700, 42)
    assert torch.equal(z_with[700:], z_alone)
    assert not torch.equal(z_with[:700], codecs.noise_z(700, 42))


def test_seeds_and_quantisation(golden):
    g = golden("codecs.pt")
    assert [codecs.pair_seed("heldout", i) for i in range(5)] + [codecs.pair_seed("a", 1, "b")] == g["pair_seed"]
    assert [codecs.prefix_seed(s) for s in (0, 1, 123456789)] == g["prefix_seed"]
    x = torch.tensor([-1.2, -1.0, -0.5, 0.0, 1e-5, 0.49999, 0.99999, 1.0])
    assert torch.equal(torch.from_numpy(codecs.to_int16(x).astype(np.int64)), g["to_int16"])


def test_straight_through(golden):
    g = golden("codecs.pt")
    w = g["ste_in"].clone().requires_grad_(True)
    dec = K.fake_mp3(w, 16)
    y = codecs.straight_through(w, dec)
    assert torch.equal(y.detach(), dec)                                   # forward: the codec's output exactly
    (y * g["ste_gout"]).sum().backward()
    assert torch.equal(w.grad, g["ste_gout"])                             # backward: the identity
    assert torch.equal(y.detach(), g["ste_forward"]) and torch.equal(w.grad, g["ste_grad"])


def test_apply_draw_paths():
    w = 0.1 * torch.randn(9000, generator=K.gen(1))
    assert codecs.apply_draw(w, None) is w and codecs.apply_draw(w, {"kind": "id"}) is w
    y = codecs.apply_draw(w, {"kind": "mp3", "s": 32}, codec=K.fake_mp3)
    assert torch.equal(y, K.fake_mp3(w, 32))
    with pytest.raises(ValueError):
        codecs.apply(w, "noise", 10.0)                                    # noise needs a seed and the speech RMS
    with pytest.raises(ValueError):
        codecs.parse_strength("mp3", 33)


def test_draws_match_golden(golden):
    e = golden("eot.json")
    rng = random.Random(0)
    assert [codecs.sample_draw(rng, codecs.AudioEotSupport()) for _ in range(300)] == e["draws_seed0"]
    narrow = codecs.AudioEotSupport(p_id=0.2, kbps_min=16, kbps_max=64, snr_min=10.0, snr_max=20.0, cutoff_min=2.0,
                                    cutoff_max=4.0)
    rng = random.Random(7)
    assert [codecs.sample_draw(rng, narrow) for _ in range(100)] == e["draws_narrow_seed7"]
    assert [codecs.draw_label(d) for d in e["draws_seed0"][:20]] == e["labels"]


def test_paper_support_proportions():
    rng = random.Random(123)
    kinds = [codecs.sample_draw(rng, codecs.AudioEotSupport())["kind"] for _ in range(30000)]
    frac = {k: kinds.count(k) / len(kinds) for k in ("id", *codecs.KINDS)}
    assert abs(frac["id"] - 0.05) < 0.01
    for k in codecs.KINDS:
        assert abs(frac[k] - 0.95 / 3) < 0.015


needs_ffmpeg = pytest.mark.skipif(not codecs.ffmpeg_available(), reason="ffmpeg with libmp3lame is not installed")


@needs_ffmpeg
def test_real_mp3_keeps_length_and_is_deterministic():
    for n in (codecs.MP3_GRANULE + 1, 32000 + 9001, 576 * 30 + 46):      # lengths in and out of the granule window
        w = 0.2 * torch.randn(n, generator=K.gen(n))
        y = codecs.mp3(w, 16)
        assert y.shape == w.shape and y.dtype == torch.float32
        assert torch.equal(y, codecs.mp3(w, 16))
    print(codecs.ffmpeg_version())


@needs_ffmpeg
def test_real_mp3_straight_through_forward_is_the_codec():
    w = (0.2 * torch.randn(32000 + 7000, generator=K.gen(3))).requires_grad_(True)
    y = codecs.apply(w, "mp3", 24, straight_through_mp3=True)
    assert torch.equal(y.detach(), codecs.mp3(w, 24))
    y.sum().backward()
    assert torch.equal(w.grad, torch.ones_like(w))
