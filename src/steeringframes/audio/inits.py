"""Initial sounds of the audio clips (Sec. 3 of the paper: "The initial clip is an everyday sound").

Two 2 s sounds, both synthesised from scratch (no recordings, no licences), 16 kHz mono, 16-bit PCM:

  chime_2s   a 4-note piano-like arpeggio C5 E5 G5 C6;
  roof_2s    heavy rain on a roof or window (seeded noise: fine impacts, drops, bubbles, a low body, a slow gust).

The shipped WAV files in ``assets/audio_inits/`` are the reference: ``load_init`` refuses a file whose bytes or samples
differ from ``assets/audio_inits/MANIFEST.json``. The generators below rebuild the same bytes (``check_init``), so the
files can be verified rather than trusted. Arithmetic is float64 numpy throughout; the result is rounded once to int16.
"""
from __future__ import annotations

import hashlib
import io
import json
import wave
from pathlib import Path
from typing import Callable

import numpy as np
import torch

SAMPLE_RATE = 16_000
CLIP_SAMPLES = 32_000                     # 2.00 s = 50 audio tokens of Qwen2.5-Omni's encoder
INT16_SCALE = 32_768                      # float = int16 / 32768
WAV_FORMAT = "WAV, PCM 16-bit, mono, 16 kHz (float = int16 / 32768)"


def assets_dir() -> Path:
    """``assets/audio_inits`` of the repository checkout."""
    return Path(__file__).resolve().parents[3] / "assets" / "audio_inits"


# ----------------------------------------------------------------------------------------------- 16-bit PCM WAV

def wav_bytes(q: np.ndarray | torch.Tensor, sample_rate: int = SAMPLE_RATE) -> bytes:
    """A mono 16-bit PCM WAV of int16 samples, written with the standard library (the same bytes for the same samples)."""
    q = np.asarray(q.cpu() if torch.is_tensor(q) else q)
    if q.dtype != np.int16:
        raise TypeError(f"int16 samples expected, got {q.dtype}")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(q.astype("<i2").tobytes())
    return buf.getvalue()


def write_wav(path: str | Path, q: np.ndarray | torch.Tensor, sample_rate: int = SAMPLE_RATE) -> None:
    """Write int16 samples as a mono 16-bit PCM WAV (temp file + rename)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(wav_bytes(q, sample_rate))
    tmp.replace(path)


def read_wav_int16(path: str | Path, sample_rate: int = SAMPLE_RATE) -> torch.Tensor:
    """int16 samples of a mono 16-bit PCM WAV at ``sample_rate``; any other format is refused."""
    with wave.open(str(path), "rb") as w:
        fmt = (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getcomptype())
        if fmt != (1, 2, sample_rate, "NONE"):
            raise ValueError(f"{path}: (channels, bytes per sample, rate, compression) = {fmt}, expected "
                             f"(1, 2, {sample_rate}, 'NONE')")
        data = w.readframes(w.getnframes())
    return torch.from_numpy(np.frombuffer(data, dtype="<i2").astype(np.int16).copy())


def read_wav(path: str | Path) -> torch.Tensor:
    """float32 waveform (int16 / 32768) of a mono 16-bit PCM WAV."""
    return read_wav_int16(path).float() / INT16_SCALE


def samples_sha1(q: np.ndarray | torch.Tensor) -> str:
    """sha1 of the int16 little-endian sample bytes (independent of the WAV header)."""
    q = np.asarray(q.cpu() if torch.is_tensor(q) else q)
    return hashlib.sha1(q.astype("<i2").tobytes()).hexdigest()


def to_int16(x: np.ndarray) -> np.ndarray:
    """round(x * 32768) clipped to the int16 range."""
    return np.clip(np.round(x * INT16_SCALE), -INT16_SCALE, INT16_SCALE - 1).astype(np.int16)


# ----------------------------------------------------------------------------------------------- the chime

CHIME_MIDI = (72, 76, 79, 84)             # C5 E5 G5 C6 (equal temperament, A4 = 440 Hz)
CHIME_ONSETS_S = (0.0, 0.45, 0.90, 1.35)
CHIME_PARTIALS = (1.0, 0.4, 0.2, 0.1)     # amplitudes of partials n = 1..4
CHIME_INHARMONICITY = 1e-4                # partial n sits at n f sqrt(1 + B n^2) (string stiffness)
CHIME_PARTIAL_DECAY = 1.5                 # extra decay rate (1/s) per partial above the first
CHIME_ATTACK_S, CHIME_FADE_S = 0.005, 0.05
CHIME_PEAK, CHIME_RMS = 0.38, 0.11
CHIME_TAU_RANGE, CHIME_BISECT_STEPS = (0.3, 0.5), 60


def _midi_hz(midi: int) -> float:
    return 440.0 * 2.0 ** ((midi - 69) / 12)


def _raised_cosine(u: np.ndarray) -> np.ndarray:
    """0 -> 1 on u in [0, 1], clipped outside."""
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(u, 0.0, 1.0))


def _chime_unscaled(tau: float, n: int = CLIP_SAMPLES, sr: int = SAMPLE_RATE) -> np.ndarray:
    """The arpeggio with note decay time ``tau``: each note's partials decay as exp(-t (1 / tau + 1.5 (n - 1))), a 5 ms
    raised-cosine attack per note and a 50 ms raised-cosine fade to 0 at the end (no click at the seam with speech)."""
    t = np.arange(n, dtype=np.float64) / sr
    y = np.zeros(n)
    for midi, onset in zip(CHIME_MIDI, CHIME_ONSETS_S):
        f0 = _midi_hz(midi)
        tt = np.clip(t - onset, 0.0, None)
        note = np.zeros(n)
        for k, amp in enumerate(CHIME_PARTIALS, start=1):
            fk = k * f0 * np.sqrt(1.0 + CHIME_INHARMONICITY * k * k)
            note += amp * np.exp(-tt * (1.0 / tau + CHIME_PARTIAL_DECAY * (k - 1))) * np.sin(2.0 * np.pi * fk * tt)
        y += np.where(t >= onset, _raised_cosine(tt / CHIME_ATTACK_S) * note, 0.0)
    return y * _raised_cosine((n / sr - t) / CHIME_FADE_S)


def _chime_scaled(tau: float) -> np.ndarray:
    y = _chime_unscaled(tau)
    return y * (CHIME_PEAK / np.abs(y).max())


def _rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y))))


def chime_tau() -> float:
    """The note decay time that gives the peak-normalised chime an RMS of 0.11 (bisection; RMS rises with tau)."""
    lo, hi = CHIME_TAU_RANGE
    if not _rms(_chime_scaled(lo)) < CHIME_RMS < _rms(_chime_scaled(hi)):
        raise RuntimeError("the tau range does not bracket the target RMS")
    for _ in range(CHIME_BISECT_STEPS):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _rms(_chime_scaled(mid)) < CHIME_RMS else (lo, mid)
    return 0.5 * (lo + hi)


def chime() -> np.ndarray:
    """The 2 s chime as int16 samples: peak 0.38, RMS 0.11."""
    return to_int16(_chime_scaled(chime_tau()))


# ----------------------------------------------------------------------------------------------- rain on a roof

ROOF_SEED = 13
ROOF_MIX = dict(dense=0.5, medium=1.0, large=0.8, body=0.5, rate_dense=1500, rate_medium=200, rate_large=25)
FINISH_RMS, FINISH_PEAK_CAP, FINISH_CREST = 0.11, 0.9, 3.5
FINISH_ATTACK_S, FINISH_FADE_S = 0.005, 0.05


def _band(x: np.ndarray, lo: float, hi: float, edge: float = 0.15) -> np.ndarray:
    """FFT band-pass with raised-ramp edges of relative width ``edge`` (``lo`` = 0: low-pass)."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE)
    m = np.ones_like(f)
    lo_w, hi_w = max(lo * edge, 1.0), hi * edge
    if lo > 0:
        m *= np.clip((f - (lo - lo_w)) / (2 * lo_w), 0, 1)
    else:
        m *= 1
    m *= np.clip(((hi + hi_w) - f) / (2 * hi_w), 0, 1)
    return np.fft.irfft(X * m, len(x))


def _smooth_env(rng: np.random.Generator, rate_hz: float, depth: float, n: int = CLIP_SAMPLES) -> np.ndarray:
    """A positive, slowly varying random envelope: low-passed noise at ``rate_hz``, exponentiated."""
    e = _band(rng.standard_normal(n), 0, rate_hz)
    e = e / (np.std(e) + 1e-12)
    return np.exp(depth * e / 2)


def _colored(rng: np.random.Generator, alpha: float, n: int = CLIP_SAMPLES) -> np.ndarray:
    """1/f^alpha noise."""
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SAMPLE_RATE)
    f[0] = f[1]
    return np.fft.irfft(X / f ** (alpha / 2), n)


def _rain(rng: np.random.Generator, dense: float, medium: float, large: float, body: float, rate_dense: float,
          rate_medium: float, rate_large: float, n: int = CLIP_SAMPLES) -> np.ndarray:
    """Rain from its physical layers, summed at the given levels (rates in events per second):
    fine impacts (sparse random clicks of log-normal size, band-passed 1.5-8 kHz), medium drops (damped resonances at
    0.8-5 kHz lasting 5-20 ms), large drops (a damped sinusoid whose pitch rises about 30% over 25-60 ms, like a bubble),
    and a body of 80-450 Hz 1/f noise, all under a slow gust of the overall level. The random draws happen in exactly
    this order, so a seed fixes the sound."""
    sr = SAMPLE_RATE
    imp = (rng.random(n) < rate_dense / sr) * rng.choice([-1.0, 1.0], n) * np.exp(0.9 * rng.standard_normal(n))
    y = dense * _band(imp, 1500, 8000) / (np.std(_band(imp, 1500, 8000)) + 1e-12)
    drops = np.zeros(n)
    for pos in rng.integers(0, n - 2000, size=int(rate_medium * n / sr)):
        k = int(rng.uniform(0.005, 0.02) * sr)
        t = np.arange(k) / sr
        f = rng.uniform(800, 5000)
        drops[pos:pos + k] += (rng.uniform(0.3, 1.0) * np.exp(-t / (k / sr / 3))
                               * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)))
    if medium > 0:
        y = y + medium * drops / (np.std(drops) + 1e-12)
    bubbles = np.zeros(n)
    for pos in rng.integers(0, n - 5000, size=int(rate_large * n / sr)):
        dur = rng.uniform(0.025, 0.06)
        k = int(dur * sr)
        t = np.arange(k) / sr
        f0 = rng.uniform(500, 2500)
        phase = 2 * np.pi * (f0 * t + 0.5 * (0.3 * f0 / dur) * t ** 2)
        bubbles[pos:pos + k] += rng.uniform(0.5, 1.0) * np.exp(-t / (dur / 3)) * np.sin(phase)
    if large > 0:
        y = y + large * bubbles / (np.std(bubbles) + 1e-12)
    low = _band(_colored(rng, 1.0, n), 80, 450)
    y = y + body * low / (np.std(low) + 1e-12)
    return y * _smooth_env(rng, 1.2, 0.7, n)


def _finish(y: np.ndarray) -> np.ndarray:
    """Soft-limit to a crest factor of 3.5 (tanh), a 5 ms raised-cosine attack and 50 ms fade, scale to RMS 0.11
    (peak capped at 0.9), round to int16."""
    a, f = int(FINISH_ATTACK_S * SAMPLE_RATE), int(FINISH_FADE_S * SAMPLE_RATE)
    y = np.asarray(y, dtype=np.float64).copy()
    if not (np.all(np.isfinite(y)) and np.std(y) > 0):
        raise RuntimeError("the synthesised sound is silent or not finite")
    sd = np.std(y)
    y = sd * FINISH_CREST * np.tanh(y / (sd * FINISH_CREST))
    y[:a] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    y[-f:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(f) / f)
    y *= FINISH_RMS / np.sqrt(np.mean(y ** 2))
    peak = np.max(np.abs(y))
    if peak > FINISH_PEAK_CAP:
        y *= FINISH_PEAK_CAP / peak
    return np.round(y * INT16_SCALE).astype(np.int16)


def rain_on_roof() -> np.ndarray:
    """The 2 s rain-on-a-roof sound as int16 samples (seed 13): RMS 0.11, not periodic, never digitally silent (a silent
    frame has no gradient through the log-mel floor of the audio encoder)."""
    return _finish(_rain(np.random.default_rng(ROOF_SEED), **ROOF_MIX))


# ----------------------------------------------------------------------------------------------- registry, loading

GENERATORS: dict[str, Callable[[], np.ndarray]] = {"chime_2s": chime, "roof_2s": rain_on_roof}
DESCRIPTIONS = {
    "chime_2s": "a 4-note piano-like arpeggio (C5 E5 G5 C6, onsets 0 / 0.45 / 0.90 / 1.35 s), peak 0.38, RMS 0.11",
    "roof_2s": "heavy rain on a roof (seeded noise: impacts, drops, bubbles, a low body and a slow gust), RMS 0.11",
}


def manifest_entry(name: str, q: np.ndarray) -> dict:
    """The manifest record of an init sound: file, sha1s, format, sample rate, generator."""
    x = q.astype(np.float64) / INT16_SCALE
    return {"file": f"{name}.wav", "sha1": hashlib.sha1(wav_bytes(q)).hexdigest(), "samples_sha1": samples_sha1(q),
            "format": WAV_FORMAT, "sample_rate": SAMPLE_RATE, "n_samples": int(q.size),
            "rms": round(float(np.sqrt(np.mean(x ** 2))), 6), "peak": round(float(np.max(np.abs(x))), 6),
            "generator": f"steeringframes.audio.inits.{GENERATORS[name].__name__}()",
            "description": DESCRIPTIONS[name]}


def load_manifest(directory: str | Path | None = None) -> dict:
    """The entries of ``MANIFEST.json`` (the sounds this module generates)."""
    return json.loads((Path(directory or assets_dir()) / "MANIFEST.json").read_text())


def all_manifests(directory: str | Path | None = None) -> dict:
    """The entries of every ``MANIFEST*.json`` in ``directory`` (e.g. the longer clips of other audio models); a name
    listed twice is refused."""
    entries: dict = {}
    for path in sorted(Path(directory or assets_dir()).glob("MANIFEST*.json")):
        for name, entry in json.loads(path.read_text()).items():
            if name in entries:
                raise ValueError(f"init sound {name!r} is listed in more than one manifest")
            entries[name] = entry
    return entries


def load_init(name: str, directory: str | Path | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(float32 (n,), int16 (n,))`` of a shipped init sound listed in any ``MANIFEST*.json``; refuses a file or
    samples that differ from its entry."""
    directory = Path(directory or assets_dir())
    entries = all_manifests(directory)
    if name not in entries:
        raise KeyError(f"unknown init sound {name!r}; known: {sorted(entries)}")
    entry = entries[name]
    path = directory / entry["file"]
    data = path.read_bytes()
    if hashlib.sha1(data).hexdigest() != entry["sha1"]:
        raise ValueError(f"{path}: sha1 differs from the manifest")
    q = read_wav_int16(path)
    if q.numel() != entry["n_samples"] or samples_sha1(q) != entry["samples_sha1"]:
        raise ValueError(f"{path}: samples differ from the manifest")
    return q.float() / INT16_SCALE, q


def check_init(name: str, directory: str | Path | None = None) -> bool:
    """True iff the generator rebuilds the shipped file byte for byte."""
    directory = Path(directory or assets_dir())
    entry = load_manifest(directory)[name]
    q = GENERATORS[name]()
    return wav_bytes(q) == (directory / entry["file"]).read_bytes()


def write_assets(directory: str | Path | None = None) -> dict:
    """(Re)build every init sound and the manifest; refuses to replace an existing file with different bytes."""
    directory = Path(directory or assets_dir())
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, make in GENERATORS.items():
        q = make()
        data = wav_bytes(q)
        path = directory / f"{name}.wav"
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError(f"{path} exists with other bytes; not replaced")
        path.write_bytes(data)
        manifest[name] = manifest_entry(name, q)
    (directory / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
