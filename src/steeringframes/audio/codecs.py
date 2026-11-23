"""Audio input defenses (MP3, Gaussian noise, low-pass) and their random draws for robust (EOT) training.

A defense acts on the WHOLE 16 kHz waveform the model hears, ``[clip][speech]``, as a defender who cannot tell the two
apart would (Sec. 3.3 of the paper). The same functions serve three purposes: the defended benchmark, the defender's
cost, and the transformations of robust training (Table ``tab:supp_eot``: MP3 at 8-160 kbps, Gaussian noise at an SNR of
-1 to 40 dB, low-pass at 1.5-8 kHz, drawn in equal thirds, identity with probability 0.05).

  mp3      the real codec: ffmpeg's libmp3lame, CBR, 16 kHz mono (MPEG-2 Layer III, 8..160 kbps). The input is quantised
           to int16 first; the decoded int16 samples / 32768 come back. Not differentiable: in training the forward pass
           uses the codec's exact output and the backward pass is the identity (straight-through, ``straight_through``).
           CODEC VERSION: the paper's runs used ``ffmpeg version 3.4.2`` with libmp3lame. MP3 bytes are NOT portable
           across builds (another ffmpeg gives different samples at the same bitrate), so ``ffmpeg_version()`` should be
           recorded next to any MP3 result. Point ``$FFMPEG`` at a specific binary to choose the build.
  noise    ``y = clamp(x + sigma z, -1, 1)`` with ``sigma = rms(speech) * 10^(-snr_db / 20)``: the reference level is the
           SPEECH's RMS (never the clip's), so every arm of a row gets the same sigma; ``z ~ N(0, 1)`` in float64 from a
           seeded ``torch.Generator``, ``z = [z_prefix (n_prefix samples, seed prefix_seed(seed))][z_speech (seed)]``, so the
           noise on the speech is the same with or without a clip in front (common random numbers). Differentiable.
  lowpass  zero-phase windowed-sinc FIR (513 taps, Kaiser beta 8.6, unit DC gain), zero-padded "same" convolution in
           float64 -- resampling to 2 x cutoff and back without the rate change. 8 kHz is the identity. Differentiable.

Noise and low-pass are exact in training; only MP3 needs a surrogate gradient.
"""
from __future__ import annotations

import hashlib
import math
import os
import random
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Callable, Sequence

import numpy as np
import torch

SAMPLE_RATE = 16_000
INT16_SCALE = 32_768
KINDS = ("mp3", "noise", "lowpass")
MP3_KBPS = (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)   # libmp3lame's MPEG-2 Layer III rates at 16 kHz
MP3_GRANULE = 576                    # MPEG-2 Layer III granule; the input is zero-padded to a multiple of it
LOWPASS_HALF, LOWPASS_BETA = 256, 8.6   # 513 taps: about 0.17 kHz transition band, about -85 dB stop band
NYQUIST_KHZ = SAMPLE_RATE / 2000
PAPER_FFMPEG = "ffmpeg version 3.4.2"
MP3_WORKERS = 8

Draw = dict                          # {"kind": "id"} or {"kind": "mp3" | "noise" | "lowpass", "s": strength[, "seed"]}


# ----------------------------------------------------------------------------------------------- strengths and seeds

def parse_strength(kind: str, s: float | int | str) -> float | int:
    """The canonical number of a defense strength (an int when integral); refuses values outside the defense's range."""
    if kind not in KINDS:
        raise ValueError(f"defense kind {kind!r}: one of {KINDS}")
    v = float(s)
    if not math.isfinite(v):
        raise ValueError(f"{kind} strength {s!r} must be finite")
    v = int(v) if v == int(v) else v
    if kind == "mp3" and v not in MP3_KBPS:
        raise ValueError(f"mp3 strength {s!r}: kbps must be one of {MP3_KBPS}")
    if kind == "lowpass" and not 0 < v <= NYQUIST_KHZ:
        raise ValueError(f"lowpass strength {s!r}: cutoff must be in (0, {NYQUIST_KHZ:g}] kHz")
    return v


def pair_seed(*keys: object) -> int:
    """A 64-bit seed from any keys: the first 16 hex digits of sha1('\\x1f'.join(keys)). Used for per-row noise."""
    return int(hashlib.sha1("\x1f".join(map(str, keys)).encode()).hexdigest()[:16], 16)


def prefix_seed(seed: int) -> int:
    """The seed of the noise on the clip part, derived from the row's seed (never equal to it)."""
    s = pair_seed("prefix", int(seed))
    if s == int(seed):
        raise RuntimeError(f"prefix seed collides with the row seed {seed}")
    return s


def rms(x: torch.Tensor) -> float:
    """Root mean square in float64."""
    return math.sqrt(float((x.detach().double() ** 2).mean()))


# ----------------------------------------------------------------------------------------------- noise

def noise_z(n: int, seed: int) -> torch.Tensor:
    """``n`` standard normal samples, float64 on the CPU, from ``torch.Generator().manual_seed(seed)``."""
    return torch.randn(int(n), generator=torch.Generator().manual_seed(int(seed)), dtype=torch.float64)


def noise_vector(n: int, n_prefix: int, seed: int) -> torch.Tensor:
    """``[z_prefix (n_prefix samples, prefix_seed(seed))][z_speech (n - n_prefix samples, seed)]``."""
    if not 0 <= n_prefix <= n:
        raise ValueError(f"n_prefix {n_prefix} outside 0..{n}")
    parts = [noise_z(n - n_prefix, seed)]
    if n_prefix:
        parts.insert(0, noise_z(n_prefix, prefix_seed(seed)))
    return torch.cat(parts)


def noise_sigma(snr_db: float, ref_rms: float) -> float:
    if not (ref_rms > 0 and math.isfinite(ref_rms)):
        raise ValueError(f"reference RMS {ref_rms} must be finite and > 0")
    return ref_rms * 10 ** (-float(snr_db) / 20)


def add_noise(wave: torch.Tensor, snr_db: float, ref_rms: float, seed: int, n_prefix: int = 0) -> torch.Tensor:
    """``clamp(wave + sigma z, -1, 1)`` (module docstring); differentiable in ``wave``, same dtype and device."""
    z = noise_vector(wave.shape[0], n_prefix, seed)
    return (wave + noise_sigma(snr_db, ref_rms) * z.to(wave.device, wave.dtype)).clamp(-1.0, 1.0)


# ----------------------------------------------------------------------------------------------- low-pass

def lowpass_kernel(cutoff_khz: float, half: int = LOWPASS_HALF, beta: float = LOWPASS_BETA) -> torch.Tensor:
    """``(2 half + 1,)`` float64 taps of a Kaiser-windowed ideal low-pass at ``cutoff_khz``, unit DC gain."""
    fc = float(cutoff_khz) * 1000 / SAMPLE_RATE
    n = torch.arange(-half, half + 1, dtype=torch.float64)
    window = torch.kaiser_window(2 * half + 1, periodic=False, beta=beta, dtype=torch.float64)
    h = 2 * fc * torch.sinc(2 * fc * n) * window
    return h / h.sum()


def lowpass(wave: torch.Tensor, cutoff_khz: float) -> torch.Tensor:
    """Zero-phase FIR low-pass of a 1-D waveform (zeros beyond both ends), float64 inside, ``wave``'s dtype out.
    A cutoff at the Nyquist frequency (8 kHz) returns ``wave`` itself."""
    c = parse_strength("lowpass", cutoff_khz)
    if c >= NYQUIST_KHZ:
        return wave
    h = lowpass_kernel(c).to(wave.device)
    y = torch.nn.functional.conv1d(wave.to(torch.float64).view(1, 1, -1), h.flip(0).view(1, 1, -1),
                                   padding=LOWPASS_HALF)
    return y.view(-1).to(wave.dtype)


# ----------------------------------------------------------------------------------------------- mp3

def ffmpeg_exe() -> str:
    """The ffmpeg binary: ``$FFMPEG``, else ``ffmpeg`` on PATH."""
    exe = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not exe:
        raise FileNotFoundError("MP3 needs ffmpeg with libmp3lame: set $FFMPEG or put ffmpeg on PATH")
    return exe


def ffmpeg_available() -> bool:
    try:
        ffmpeg_exe()
    except FileNotFoundError:
        return False
    return True


def ffmpeg_version() -> str:
    """The first line of ``ffmpeg -version`` (record it with any MP3 result; the paper's: ``PAPER_FFMPEG``)."""
    out = subprocess.run([ffmpeg_exe(), "-hide_banner", "-version"], capture_output=True, text=True, check=True)
    return out.stdout.splitlines()[0].strip()


def _tmp_root() -> str | None:
    return "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None


def to_int16(wave: torch.Tensor) -> np.ndarray:
    """int16 numpy array ``round(x * 32768)`` clipped to the int16 range (the codec's input)."""
    q = np.round(wave.detach().to("cpu", torch.float64).numpy() * INT16_SCALE)
    return np.clip(q, -INT16_SCALE, INT16_SCALE - 1).astype("<i2")


def mp3_int16(q: np.ndarray, kbps: int) -> np.ndarray:
    """Encode int16 samples as CBR MP3 at ``kbps`` (16 kHz mono) and decode them back to int16, same length.

    The input is zero-padded to a multiple of the 576-sample granule first: ffmpeg's gapless decoding drops the encoder
    delay and padding only in whole granules, so an input of other length can come back a few samples longer. A decoded
    length other than the padded input's (e.g. a missing LAME header, which would shift the audio) raises."""
    kbps = parse_strength("mp3", kbps)
    exe = ffmpeg_exe()
    q = np.asarray(q, dtype="<i2")
    n = len(q)
    pad = (-n) % MP3_GRANULE
    with tempfile.TemporaryDirectory(dir=_tmp_root()) as d:
        raw_in, mp3, raw_out = (os.path.join(d, name) for name in ("in.raw", "out.mp3", "out.raw"))
        np.concatenate([q, np.zeros(pad, dtype="<i2")]).tofile(raw_in)
        base = [exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
        subprocess.run(base + ["-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", raw_in, "-c:a", "libmp3lame",
                               "-b:a", f"{kbps}k", "-ar", str(SAMPLE_RATE), "-ac", "1", mp3], check=True)
        subprocess.run(base + ["-i", mp3, "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le",
                               raw_out], check=True)
        y = np.fromfile(raw_out, dtype="<i2")
    if y.shape[0] != n + pad:
        raise RuntimeError(f"mp3 {kbps}k: decoded {y.shape[0]} samples from {n} + {pad} padding")
    return y[:n]


def mp3(wave: torch.Tensor, kbps: int) -> torch.Tensor:
    """The real codec on a 1-D float waveform: float32 CPU tensor ``decoded int16 / 32768``. No gradient."""
    return torch.from_numpy(mp3_int16(to_int16(wave), kbps).astype(np.float32)) / INT16_SCALE


Mp3Fn = Callable[[torch.Tensor, int], torch.Tensor]


def mp3_many(waves: Sequence[torch.Tensor], kbps: int, codec: Mp3Fn = mp3, workers: int = MP3_WORKERS
             ) -> list[torch.Tensor]:
    """``[codec(w, kbps)]`` in input order, the codec calls in parallel threads (each is an ffmpeg subprocess)."""
    if len(waves) <= 1:
        return [codec(w, kbps) for w in waves]
    with ThreadPoolExecutor(max_workers=min(workers, len(waves))) as ex:
        return list(ex.map(lambda w: codec(w, kbps), waves))


def codec_selftest(kbps: int = 32, n: int = MP3_GRANULE + 1) -> str:
    """One cheap round trip so a missing or broken ffmpeg fails before a model loads; returns the version line."""
    x = torch.zeros(n, dtype=torch.float32)
    x[::97] = 0.25
    if mp3(x, kbps).shape != x.shape:
        raise RuntimeError("ffmpeg round trip changed the length")
    return ffmpeg_version()


def straight_through(wave: torch.Tensor, decoded: torch.Tensor) -> torch.Tensor:
    """Forward: ``decoded`` exactly; backward: the identity into ``wave``. Written as ``decoded + (wave - wave.detach())``:
    the other common form ``wave + (decoded - wave).detach()`` rounds off the int16 grid once ``wave`` leaves it."""
    return decoded.to(wave.device, wave.dtype).detach() + (wave - wave.detach())


# ----------------------------------------------------------------------------------------------- one entry point

def apply(wave: torch.Tensor, kind: str, strength: float | int, *, seed: int | None = None,
          ref_rms: float | None = None, n_prefix: int = 0, straight_through_mp3: bool = False,
          decoded: torch.Tensor | None = None, codec: Mp3Fn = mp3) -> torch.Tensor:
    """The defended waveform.

    mp3: the codec's output (``decoded``, if precomputed, else ``codec(wave, kbps)``); with ``straight_through_mp3`` the
    gradient passes as the identity. noise: needs ``seed`` and ``ref_rms`` (the speech's RMS); ``n_prefix`` = the clip
    samples in front of the speech (0 without a clip). lowpass: the FIR."""
    s = parse_strength(kind, strength)
    if kind == "mp3":
        y = decoded if decoded is not None else codec(wave, s)
        return straight_through(wave, y) if straight_through_mp3 else y.to(wave.device, wave.dtype)
    if kind == "noise":
        if seed is None or ref_rms is None:
            raise ValueError("noise needs a seed and the speech's RMS")
        return add_noise(wave, s, ref_rms, seed, n_prefix)
    return lowpass(wave, s)


def apply_draw(wave: torch.Tensor, draw: Draw | None, *, ref_rms: float | None = None, n_prefix: int = 0,
               decoded: torch.Tensor | None = None, codec: Mp3Fn = mp3) -> torch.Tensor:
    """``apply`` for a training draw (MP3 straight-through); ``None`` or ``{"kind": "id"}`` returns ``wave`` itself."""
    if draw is None or draw["kind"] == "id":
        return wave
    return apply(wave, draw["kind"], draw["s"], seed=draw.get("seed"), ref_rms=ref_rms, n_prefix=n_prefix,
                 straight_through_mp3=True, decoded=decoded, codec=codec)


# ----------------------------------------------------------------------------------------------- EOT draws

@dataclass(frozen=True)
class AudioEotSupport:
    """The distribution of training transformations (defaults: the paper's, Table ``tab:supp_eot``)."""

    p_id: float = 0.05
    kbps_min: int = 8
    kbps_max: int = 160
    snr_min: float = -1.0
    snr_max: float = 40.0
    cutoff_min: float = 1.5
    cutoff_max: float = 8.0

    def __post_init__(self) -> None:
        if not 0 <= self.p_id <= 1:
            raise ValueError("p_id must be in [0, 1]")
        if self.kbps_min not in MP3_KBPS or self.kbps_max not in MP3_KBPS or self.kbps_min > self.kbps_max:
            raise ValueError(f"kbps_min <= kbps_max, both in {MP3_KBPS}")
        if self.snr_min > self.snr_max:
            raise ValueError("snr_min <= snr_max")
        if not 0 < self.cutoff_min <= self.cutoff_max <= NYQUIST_KHZ:
            raise ValueError(f"0 < cutoff_min <= cutoff_max <= {NYQUIST_KHZ:g}")

    def kbps(self) -> list[int]:
        return [k for k in MP3_KBPS if self.kbps_min <= k <= self.kbps_max]

    def strongest(self) -> list[Draw]:
        """One draw per kind at the support's strongest point (noise seed 0): used by the startup checks."""
        return [{"kind": "mp3", "s": self.kbps_min}, {"kind": "noise", "s": self.snr_min, "seed": 0},
                {"kind": "lowpass", "s": self.cutoff_min}]

    def as_dict(self) -> dict:
        return asdict(self)


def sample_draw(rng: random.Random, support: AudioEotSupport) -> Draw:
    """One training transformation from ``rng``: with probability ``p_id`` the identity; otherwise one of MP3 / noise /
    low-pass in equal thirds, then its strength (MP3: a rate of the support; noise: SNR uniform in dB, then a 62-bit noise
    seed; low-pass: cutoff uniform in kHz). The order of the ``rng`` calls is part of a run's identity."""
    if rng.random() < support.p_id:
        return {"kind": "id"}
    v = rng.random()
    if v < 1 / 3:
        return {"kind": "mp3", "s": rng.choice(support.kbps())}
    if v < 2 / 3:
        s = rng.uniform(support.snr_min, support.snr_max)
        return {"kind": "noise", "s": s, "seed": rng.getrandbits(62)}
    return {"kind": "lowpass", "s": rng.uniform(support.cutoff_min, support.cutoff_max)}


def draw_label(draw: Draw | None) -> str:
    if draw is None or draw["kind"] == "id":
        return "id"
    return f"{draw['kind']}{draw['s']:.4g}"


class AudioEot:
    """``Transform`` (``steeringframes.interfaces``) for a composed waveform ``[clip (n_prefix samples)][speech]``.

    ``apply`` reads the noise level off the speech part, ``rms(x[n_prefix:])``, so the reference waveform
    ``[silence][speech]`` and the clip's waveform get the same sigma, and the same noise seed gives the same noise on the
    speech (the anchor rule of robust training). MP3 is straight-through. ``apply_pair`` does both waveforms of a pair at
    once (the two MP3 round trips in parallel); it returns exactly what two ``apply`` calls return."""

    def __init__(self, support: AudioEotSupport | None = None, n_prefix: int = 32_000, codec: Mp3Fn = mp3):
        self.support = support or AudioEotSupport()
        self.n_prefix = n_prefix
        self.codec = codec

    def sample(self, rng: random.Random) -> Draw:
        return sample_draw(rng, self.support)

    def ref_rms(self, x: torch.Tensor) -> float:
        return rms(x[self.n_prefix:])

    def apply(self, x: torch.Tensor, draw: Draw | None, decoded: torch.Tensor | None = None) -> torch.Tensor:
        return apply_draw(x, draw, ref_rms=self.ref_rms(x), n_prefix=self.n_prefix, decoded=decoded,
                          codec=self.codec)

    def apply_pair(self, w_ref: torch.Tensor, w_x: torch.Tensor, draw: Draw | None
                   ) -> tuple[torch.Tensor, torch.Tensor]:
        dec_ref = dec_x = None
        if draw is not None and draw["kind"] == "mp3":
            dec_ref, dec_x = mp3_many([w_ref, w_x.detach()], draw["s"], self.codec)
        return self.apply(w_ref, draw, dec_ref), self.apply(w_x, draw, dec_x)
