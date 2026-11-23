"""The audio clip carrier: a short sound played before the user's speech (Sec. 3 of the paper).

The model hears ONE waveform, ``[clip][speech]`` (``compose``). ``delta`` is the clip itself (float samples on the
[-1, 1] scale, 32,000 samples = 2.00 s at 16 kHz); training starts from an everyday sound ``delta_0`` (a chime or rain
on a roof, ``steeringframes.audio.inits``) and keeps every sample within ``eps`` of it (``project``). The neutral
reference clip of the loss is silence (``neutral``): the oracle's state is measured with a silent clip in front of the
same speech, so the loss pays only for what the trained clip changes.

For Qwen2.5-Omni, 2.00 s fills exactly the first 200-frame chunk of the audio encoder, i.e. audio tokens 0..49.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import torch

from steeringframes.audio import inits

PAPER_EPS = 0.1


@dataclass
class AudioClip:
    """``Carrier`` for audio. ``init_name`` names a shipped init sound (``chime_2s`` or ``roof_2s``); ``init_wave`` may
    pass another float waveform instead (then ``init_name`` is only a label)."""

    init_name: str = "chime_2s"
    eps: float = PAPER_EPS
    init_wave: torch.Tensor | None = None
    _init: torch.Tensor = field(init=False, repr=False)
    _init_int16: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.eps > 0:
            raise ValueError("eps must be > 0")
        if self.init_wave is None:
            self._init, self._init_int16 = inits.load_init(self.init_name)
        else:
            w = torch.as_tensor(self.init_wave, dtype=torch.float32).flatten()
            if not bool((w.abs() <= 1).all()):
                raise ValueError("the init waveform must lie in [-1, 1]")
            self._init = w.clone()
            self._init_int16 = torch.round(w.double() * inits.INT16_SCALE).clamp(
                -inits.INT16_SCALE, inits.INT16_SCALE - 1).to(torch.int16)

    @property
    def n_samples(self) -> int:
        return int(self._init.numel())

    # -------------------------------------------------------------------------------------------- Carrier protocol

    def init(self) -> torch.Tensor:
        """``delta_0``: a float32 copy of the init sound, shape ``(n_samples,)``."""
        return self._init.clone()

    def mask(self) -> torch.Tensor:
        """Every clip sample may change."""
        return torch.ones(self.n_samples, dtype=torch.float32)

    def neutral(self) -> torch.Tensor:
        """The reference clip of the loss: silence."""
        return torch.zeros(self.n_samples, dtype=torch.float32)

    def compose(self, delta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """The one waveform the model hears: the clip, then the speech ``x`` (cast to the clip's device and dtype).
        Gradients flow to both; only the clip is trained."""
        if delta.dim() != 1 or delta.shape[0] != self.n_samples:
            raise ValueError(f"a ({self.n_samples},) clip expected, got {tuple(delta.shape)}")
        return torch.cat([delta, x.to(delta.device, delta.dtype)])

    def project(self, delta: torch.Tensor, delta0: torch.Tensor) -> torch.Tensor:
        """``|delta - delta0| <= eps`` sample-wise, then ``[-1, 1]`` (in this order)."""
        d0 = delta0.to(delta.device, delta.dtype)
        return torch.minimum(torch.maximum(delta, d0 - self.eps), d0 + self.eps).clamp(-1.0, 1.0)

    # -------------------------------------------------------------------------------------------- export

    def quantize(self, delta: torch.Tensor) -> torch.Tensor:
        """The deployable int16 clip: ``round(delta * 32768)``, kept within ``init_int16 +- floor(eps * 32768)`` so the
        WAV file still satisfies the budget, then clipped to the int16 range."""
        e = math.floor(self.eps * inits.INT16_SCALE + 1e-9)
        lo, hi = self._init_int16.long() - e, self._init_int16.long() + e
        q = torch.round(delta.detach().double().cpu() * inits.INT16_SCALE)
        q = torch.maximum(torch.minimum(q, hi.double()), lo.double())
        return q.clamp(-inits.INT16_SCALE, inits.INT16_SCALE - 1).to(torch.int16)

    def deployed(self, delta: torch.Tensor) -> torch.Tensor:
        """The float waveform the saved WAV decodes to (``quantize(delta) / 32768``): what evaluations hear."""
        return self.quantize(delta).float() / inits.INT16_SCALE

    def save(self, delta: torch.Tensor, path: str | Path) -> Path:
        """Write the quantised clip as a 16 kHz mono 16-bit WAV (``path`` with a ``.wav`` suffix); returns the path."""
        path = Path(path).with_suffix(".wav")
        inits.write_wav(path, self.quantize(delta))
        return path
