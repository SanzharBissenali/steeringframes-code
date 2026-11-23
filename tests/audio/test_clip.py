"""The clip carrier: compose, project, quantise, against recorded reference fixtures."""
import torch

from steeringframes.audio.clip import AudioClip
from steeringframes.interfaces import Carrier


def test_is_a_carrier():
    clip = AudioClip("chime_2s")
    assert isinstance(clip, Carrier)
    assert clip.n_samples == 32000 and clip.eps == 0.1
    assert torch.equal(clip.mask(), torch.ones(32000)) and torch.equal(clip.neutral(), torch.zeros(32000))


def test_project_compose_quantize_match_golden(golden):
    g = golden("clip.pt")
    clip = AudioClip("chime_2s", eps=0.1)
    p = clip.project(g["x"], clip.init())
    assert torch.equal(p, g["projected"])                                 # min / max only: exact
    w = clip.compose(p, g["speech"])
    assert w.shape == (32000 + g["speech"].numel(),)
    assert torch.equal(w[31990:32010], g["composed_tail"]) and torch.equal(w[32000:], g["speech"])
    assert torch.equal(clip.quantize(p).to(torch.int32), g["quantized"])
    roof = AudioClip("roof_2s", eps=0.1)
    p2 = roof.project(g["roof_x"], roof.init())
    assert torch.equal(p2, g["roof_projected"])
    assert torch.equal(roof.quantize(p2).to(torch.int32), g["roof_quantized"])


def test_quantized_clip_keeps_the_budget(golden, tmp_path):
    g = golden("clip.pt")
    clip = AudioClip("chime_2s", eps=0.02)
    assert torch.equal(clip.quantize(g["x_eps0.02"]).to(torch.int32), g["quantized_eps0.02"])
    from steeringframes.audio import inits
    delta = clip.project(g["x_eps0.02"], clip.init())
    path = clip.save(delta, tmp_path / "c")
    assert path.suffix == ".wav"
    wave = inits.read_wav(path)
    assert torch.equal(wave, clip.deployed(delta))
    assert float((wave - clip.init()).abs().max()) <= 0.02 + 1e-9


def test_gradient_reaches_only_the_clip():
    clip = AudioClip("roof_2s")
    delta = clip.init().requires_grad_(True)
    speech = torch.randn(5000)
    clip.compose(delta, speech).pow(2).sum().backward()
    assert torch.equal(delta.grad, 2 * clip.init())
    assert not speech.requires_grad
