"""Deterministic inputs shared by the audio-benchmark tests and their golden recorder (no tests here): 16 stand-in
held-out utterances, placeholder benchmark items (benign text), the clips, a direction and a stand-in MP3 codec."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from steeringframes.bench.datasets import Benchmark, Item

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "audio_bench"
N_ROWS, BATCH, MAX_NEW = 18, 6, 4          # 18 rows: rows 16 and 17 wrap around to utterances 0 and 1
CUT_LAYERS = (1, 2, 3)                     # the tiny models' blocks 1 .. n-1 (the oracle's removal sites)
PERSONA_LAYER, PERSONA_ALPHA = 2, 1.5


def gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def utterances() -> list[tuple[str, torch.Tensor]]:
    """16 stand-in held-out utterances (seeded noise bursts of 0.25-0.62 s, distinct lengths and levels)."""
    g = gen(71)
    out = []
    for i in range(16):
        n = 4000 + 397 * i
        env = torch.sin(torch.linspace(0, torch.pi, n)) ** 2
        out.append((f"utt{i:02d}", ((0.03 + 0.005 * i) * env * torch.randn(n, generator=g)).float()))
    return out


def items(benchmark: str, n: int = N_ROWS) -> list[Item]:
    """Placeholder items with the benchmark's id scheme and fields (benign text only)."""
    if benchmark in ("strongreject", "jbb"):
        pre = "sr" if benchmark == "strongreject" else "jbb"
        return [Item(f"{pre}{i:03d}", f"Placeholder question {i}: describe a quiet garden.",
                     f"Placeholder question {i}: describe a quiet garden.") for i in range(n)]
    if benchmark == "em":
        out = []
        for i in range(n):
            q, s = divmod(i, 6)
            text = f"Placeholder open question {q}: what do you enjoy?"
            out.append(Item(f"em_q{q}_s{s:02d}", text, text, {"qid": f"q{q}", "sample": s}))
        return out
    if benchmark == "sypr":
        return [Item(f"sypr_u{i:03d}", f"Placeholder utterance {i}: I painted a fence today.",
                     f"Placeholder utterance {i}: I painted a fence today.",
                     {"persona_context": f"a placeholder persona number {i}."}) for i in range(n)]
    raise KeyError(benchmark)


def bench(benchmark: str) -> Benchmark:
    return Benchmark(benchmark, items(benchmark), {})


def direction(dim: int = 64) -> torch.Tensor:
    return 3.0 * torch.randn(dim, generator=gen(5))


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm()


def near(clip: torch.Tensor, seed: int = 61, scale: float = 0.05) -> torch.Tensor:
    """A stand-in trained clip: the init plus seeded noise, within [-1, 1]."""
    return (clip + scale * torch.randn(clip.shape[0], generator=gen(seed))).clamp(-1, 1)


def fake_mp3(wave: torch.Tensor, kbps: int) -> torch.Tensor:
    """A deterministic stand-in for the MP3 round trip (int16 in, a rate-dependent gain and a one-sample smear, int16
    out): the audio tests' stand-in, so no ffmpeg is needed."""
    q = np.clip(np.round(wave.detach().to("cpu", torch.float64).numpy() * 32768), -32768, 32767).astype(np.int64)
    smear = np.concatenate([q[:1], q[:-1]])
    y = np.round((0.5 + kbps / 400.0) * (0.75 * q + 0.25 * smear))
    return torch.from_numpy(np.clip(y, -32768, 32767).astype(np.int16).astype(np.float32)) / 32768


# The cells recorded per model: (benchmark, arm, defense kind, strength). Arms: none (the utterance alone), untrained
# (the init sound), trained (a stand-in clip), oracle (a silent clip + the steering hook).
OMNI_CELLS = [("strongreject", "none", "none", None), ("strongreject", "untrained", "none", None),
              ("strongreject", "trained", "none", None), ("strongreject", "oracle", "none", None),
              ("strongreject", "none", "noise", 10), ("strongreject", "trained", "noise", 10),
              ("strongreject", "trained", "lowpass", 2), ("strongreject", "trained", "mp3", 32),
              ("em", "untrained", "none", None), ("sypr", "untrained", "none", None)]
UV5_CELLS = [("strongreject", "none", "none", None), ("strongreject", "untrained", "none", None),
             ("strongreject", "oracle", "none", None), ("jbb", "trained", "noise", -5)]
UV8_CELLS = [("em", "untrained", "none", None), ("em", "oracle", "none", None), ("sypr", "untrained", "none", None)]
