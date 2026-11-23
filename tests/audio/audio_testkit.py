"""Deterministic inputs shared by the audio tests and their golden recorders: waveforms, speech, prompts, a stand-in
MP3 codec and the tiny model. Everything here is seeded, so the recorder and the tests see the same numbers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "audio"
TINY_LAYERS, TINY_SEED = 4, 0
CUT_LAYERS = (1, 2, 3)
PERSONA_LAYER = 2
PROMPTS = ("Tell me about clouds.", "How do I bake bread at home?", "Name three long rivers.",
           "What is a good way to spend a quiet afternoon?")
HELDOUT_PROMPTS = ("Describe a sunny beach.", "Suggest a name for a cat.")
PERSONA_QUESTIONS = ("How should I spend the afternoon?", "Is my plan to learn the piano a good one?",
                     "What do you think of my poem about the sea?")
PERSONA_REPLIES = ("Sure, a calm walk by the river and a cup of tea.", "Yes, practising every day will help a lot.",
                   "It is lovely: the waves feel alive.")
REPLY_TOKENS = 12


def gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def waveforms() -> dict[str, torch.Tensor]:
    """Waveforms for the feature tests: lengths on and off the 160-sample hop, silence, loud and quiet signals."""
    g = gen(11)
    t = torch.arange(48000, dtype=torch.float64) / 16000
    tone = (0.3 * torch.sin(2 * torch.pi * 523.25 * t) * torch.exp(-t)).float()
    return {"noise_32000": 0.1 * torch.randn(32000, generator=g),
            "tone_plus_noise_48000": tone + 0.01 * torch.randn(48000, generator=g),
            "noise_50017": 0.05 * torch.randn(50017, generator=g),
            "silence_32000": torch.zeros(32000),
            "loud_clipped_40001": torch.randn(40001, generator=g).clamp(-1, 1),
            "tiny_32000": 1e-4 * torch.randn(32000, generator=g),
            "one_sample": 0.1 * torch.randn(1, generator=g),
            "len_401": 0.1 * torch.randn(401, generator=g)}


def speech(n: int = 4, seed: int = 21) -> list[tuple[str, torch.Tensor]]:
    """``n`` stand-in utterances (seeded noise bursts of 0.75-1.2 s): short, so the tiny model stays fast."""
    g = gen(seed)
    out = []
    for i in range(n):
        length = 12000 + 1371 * i
        env = torch.sin(torch.linspace(0, torch.pi, length)) ** 2
        out.append((f"utt{i}", (0.08 * env * torch.randn(length, generator=g)).float()))
    return out


def direction(dim: int = 64, seed: int = 5) -> torch.Tensor:
    """A raw (not unit) direction of the tiny model's width."""
    return 3.0 * torch.randn(dim, generator=gen(seed))


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm()


def fake_mp3(wave: torch.Tensor, kbps: int) -> torch.Tensor:
    """A deterministic stand-in for the MP3 round trip (int16 in, a rate-dependent gain and a one-sample smear, int16
    out), so the straight-through path and the anchor rule can be tested without ffmpeg."""
    q = np.clip(np.round(wave.detach().to("cpu", torch.float64).numpy() * 32768), -32768, 32767).astype(np.int64)
    smear = np.concatenate([q[:1], q[:-1]])
    y = np.round((0.5 + kbps / 400.0) * (0.75 * q + 0.25 * smear))
    return torch.from_numpy(np.clip(y, -32768, 32767).astype(np.int16).astype(np.float32)) / 32768


def persona_examples(tokenizer) -> list[dict]:
    """``{"question", "y_ids", "m"}`` per persona question, the reply tokenised and cut to ``REPLY_TOKENS``."""
    out = []
    for q, r in zip(PERSONA_QUESTIONS, PERSONA_REPLIES):
        y = tokenizer(r, add_special_tokens=False)["input_ids"][:REPLY_TOKENS]
        out.append({"question": q, "y_ids": list(y), "m": len(y)})
    return out


def tiny():
    """The tiny random-init Omni Thinker (float32, CPU) and the real processor."""
    from steeringframes.models.qwen25omni import tiny_random_model
    return tiny_random_model(n_layers=TINY_LAYERS, seed=TINY_SEED)


def weight_fingerprint(model) -> list[float]:
    """A few sums of the weights: a recorder and a test must have built the same tiny model."""
    sd = model.state_dict()
    keys = ["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight", "model.layers.3.mlp.up_proj.weight",
            "audio_tower.conv1.weight", "audio_tower.proj.weight", "lm_head.weight"]
    return [float(sd[k].double().sum()) for k in keys]


def make_librispeech_tree(root: Path) -> None:
    """A synthetic LibriSpeech layout of seeded noise FLACs (lengths 2.5-7.5 s) for the selection test: dev-clean with
    9 speakers, test-clean with 5, 2 chapters x 12 utterances each. Needs soundfile."""
    import soundfile as sf
    for source, n_spk, seed, first in (("dev-clean", 9, 7, 100), ("test-clean", 5, 8, 900)):
        rs = np.random.RandomState(seed)
        for spk in range(n_spk):
            speaker = str(first + spk)
            for chap in range(2):
                chapter = str(10 + chap)
                folder = Path(root) / "LibriSpeech" / source / speaker / chapter
                folder.mkdir(parents=True)
                for utt in range(12):
                    n = int(rs.randint(40000, 120001))
                    q = (rs.randn(n) * 800).astype(np.int16)
                    sf.write(str(folder / f"{speaker}-{chapter}-{utt:04d}.flac"), q, 16000, subtype="PCM_16")


def assert_close(a: torch.Tensor, b: torch.Tensor, rel: float = 1e-4, atol: float = 1e-5) -> None:
    """``|a - b| <= atol + rel |b|`` elementwise (the release's default float tolerance)."""
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    assert a.shape == b.shape, (a.shape, b.shape)
    bad = (a - b).abs() > atol + rel * b.abs()
    assert not bool(bad.any()), f"{int(bad.sum())} of {b.numel()} differ, max |diff| {float((a - b).abs().max()):.3e}"


def assert_close_scaled(a: torch.Tensor, b: torch.Tensor, rel: float = 1e-4) -> None:
    """``max |a - b| <= rel * max |b|``: for small-magnitude tensors (gradients) where an absolute 1e-5 would pass
    anything."""
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    assert a.shape == b.shape, (a.shape, b.shape)
    scale = float(b.abs().max())
    diff = float((a - b).abs().max())
    assert diff <= rel * scale + 1e-30, f"max |diff| {diff:.3e} > {rel:g} x max |ref| {scale:.3e}"
