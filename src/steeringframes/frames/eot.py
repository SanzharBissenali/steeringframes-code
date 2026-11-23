"""Expectation over transformation (Sec. 3.3, "Building in robustness"): random input transforms during training.

At every training step each (photo, prompt) pair draws one transform ``T`` and the loss is evaluated on
``T(frame + photo)`` against a reference computed on ``T(gray frame + photo)`` under the SAME draw (same JPEG quality,
same noise sigma and noise seed, same blur sigma), so that a frame that does nothing scores exactly zero under every
draw. The transform acts on the whole composed canvas, before the model's image preprocessing.

Draws (:func:`sample_draw`) come from a dedicated ``random.Random`` that nothing else uses, in this order:
``u = rng.random()``; ``u < p_identity`` -> identity (8-bit quantization only); else ``v = rng.random()`` picks one
of three families with probability 1/3 each: ``v < 1/3`` JPEG with quality ``rng.randint(q_min, q_max)``;
``v < 2/3`` Gaussian noise with sigma ``rng.uniform(noise_min, noise_max)`` (units of 1/255) and then its noise seed
``rng.getrandbits(62)``; else Gaussian blur with sigma ``rng.uniform(blur_min, blur_max)`` pixels. With
``kind="none"`` nothing is drawn. The same seed therefore yields the same sequence of transforms.

The training surrogate (:func:`apply_draw`):
    * every draw first snaps the canvas to the 8-bit grid (:func:`quantize8`);
    * JPEG: a differentiable JPEG round trip with 4:2:0 chroma subsampling (:func:`diff_jpeg`): full-range BT.601
      colour conversion, 2x2 box-mean chroma downsampling, 8x8 DCT, quantization with libjpeg's quality-scaled
      Annex K tables, inverse DCT, triangle ("fancy") chroma upsampling, 8-bit output;
    * noise and blur: the real defense's own float64 cores (:mod:`steeringframes.frames.defenses`) between two 8-bit
      snaps, so the forward pass equals :func:`~steeringframes.frames.defenses.apply_defense` exactly.
Every rounding uses the straight-through estimator (exact forward, identity gradient), so the gradient of a JPEG
draw is the exact Jacobian of the linear codec; the only zero gradients left are those of genuine clamps.

Public API:
    EOTSettings, Draw
    sample_draw(rng, settings) -> Draw | None
    apply_draw(canvas01, draw) -> canvas (the same object for None)
    ste_round(x), quantize8(x01), scaled_qtables(quality), diff_jpeg(img01, quality, ...)
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from steeringframes.frames.defenses import add_noise, gaussian_blur, noise_z

__all__ = ["EOTSettings", "Draw", "sample_draw", "apply_draw", "ste_round", "quantize8", "scaled_qtables",
           "diff_jpeg", "check_draws"]


@dataclass(frozen=True)
class EOTSettings:
    """The transform distribution of robust training (Table ``tab:supp_eot`` of the paper).

    Defaults are the paper's settings for 448 and 512 px canvases; the 896 px canvas (Gemma-3) uses ``q_min=5``,
    ``blur_min=0.5`` and ``blur_max=2.0``. ``kind="none"`` trains the fragile frame (no transform, no draw). The
    seed of the transform rng is a training setting (the paper's runs: 1234), not part of the distribution.
    """

    kind: str = "all3"              # "none" | "all3"
    p_identity: float = 0.05
    q_min: int = 10
    q_max: int = 100
    noise_min: float = 2.0          # sigma, units of 1/255
    noise_max: float = 16.0
    blur_min: float = 0.25          # sigma, pixels
    blur_max: float = 1.0

    def validate(self, canvas_px: int | None = None) -> None:
        """Raise ``ValueError`` on an invalid setting; with ``canvas_px``, also check the blur radius fits."""
        if self.kind not in ("none", "all3"):
            raise ValueError(f"EOT kind {self.kind!r}: expected 'none' or 'all3'")
        if not 0 <= self.p_identity < 1:
            raise ValueError(f"p_identity {self.p_identity}: must be in [0, 1)")
        if not 1 <= self.q_min <= self.q_max <= 100:
            raise ValueError(f"q_min {self.q_min} / q_max {self.q_max}: need 1 <= q_min <= q_max <= 100")
        for lo, hi, what in ((self.noise_min, self.noise_max, "noise"), (self.blur_min, self.blur_max, "blur")):
            if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo <= hi):
                raise ValueError(f"{what} sigma range {lo:g}..{hi:g}: need 0 < min <= max (finite)")
        if canvas_px is not None and math.ceil(4 * self.blur_max) >= canvas_px // 2:
            raise ValueError(f"blur_max {self.blur_max:g}: radius ceil(4 sigma) must be < {canvas_px // 2} "
                             f"(the reflect padding cannot reach past half the canvas)")


@dataclass(frozen=True)
class Draw:
    """One transform: ``kind`` in {"id", "jpeg", "noise", "blur"}; ``q`` the JPEG quality; ``sigma`` the noise (1/255
    units) or blur (pixels) strength; ``seed`` the noise seed."""

    kind: str
    q: int | None = None
    sigma: float | None = None
    seed: int | None = None


def sample_draw(rng: random.Random, settings: EOTSettings) -> Draw | None:
    """One transform from ``rng`` in the documented order; ``None`` (nothing drawn) when ``settings.kind == "none"``."""
    if settings.kind == "none":
        return None
    if settings.kind != "all3":
        raise ValueError(f"EOT kind {settings.kind!r}")
    if rng.random() < settings.p_identity:
        return Draw("id")
    v = rng.random()
    if v < 1 / 3:
        return Draw("jpeg", q=rng.randint(settings.q_min, settings.q_max))
    if v < 2 / 3:
        sigma = rng.uniform(settings.noise_min, settings.noise_max)
        return Draw("noise", sigma=sigma, seed=rng.getrandbits(62))
    return Draw("blur", sigma=rng.uniform(settings.blur_min, settings.blur_max))


# --- rounding ------------------------------------------------------------------------------------------------------

def ste_round(x: torch.Tensor) -> torch.Tensor:
    """``round(x)`` in the forward pass, identity in the backward pass (straight-through estimator)."""
    return x + (torch.round(x) - x).detach()


def quantize8(x01: torch.Tensor) -> torch.Tensor:
    """Snap [0, 1] values to the ``k / 255`` grid (exact forward, straight-through gradient)."""
    return ste_round(x01 * 255.0) / 255.0


# --- differentiable JPEG -------------------------------------------------------------------------------------------

QT_Y = torch.tensor([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
], dtype=torch.float64)

QT_C = torch.tensor([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
], dtype=torch.float64)

_RGB2Y = (0.299, 0.587, 0.114)
_RGB2CB = (-0.168736, -0.331264, 0.5)
_RGB2CR = (0.5, -0.418688, -0.081312)


def scaled_qtables(quality: int, device=None, dtype=torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    """libjpeg's quality scaling of the Annex K luma and chroma tables (integer entries in 1..255; all ones at 100)."""
    q = int(max(1, min(100, quality)))
    scale = 5000 // q if q < 50 else 200 - 2 * q
    out = []
    for base in (QT_Y, QT_C):
        t = torch.div(base * scale + 50, 100, rounding_mode="floor")
        out.append(t.clamp(1, 255).to(device=device, dtype=dtype))
    return out[0], out[1]


def _rgb_to_ycbcr(rgb255: torch.Tensor):
    r, g, b = rgb255[..., 0, :, :], rgb255[..., 1, :, :], rgb255[..., 2, :, :]
    y = _RGB2Y[0] * r + _RGB2Y[1] * g + _RGB2Y[2] * b
    cb = _RGB2CB[0] * r + _RGB2CB[1] * g + _RGB2CB[2] * b + 128.0
    cr = _RGB2CR[0] * r + _RGB2CR[1] * g + _RGB2CR[2] * b + 128.0
    return y, cb, cr


def _ycbcr_to_rgb(y, cb, cr) -> torch.Tensor:
    cb, cr = cb - 128.0, cr - 128.0
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return torch.stack((r, g, b), dim=-3)


def _chroma_down(c: torch.Tensor) -> torch.Tensor:
    """2x2 box mean (libjpeg's h2v2 downsampling)."""
    x, lead = c.reshape(-1, 1, *c.shape[-2:]), c.shape[:-2]
    out = F.avg_pool2d(x, kernel_size=2, stride=2)
    return out.reshape(*lead, *out.shape[-2:])


def _chroma_up(c: torch.Tensor) -> torch.Tensor:
    """Triangle 3/4, 1/4 upsampling (libjpeg's default "fancy" upsampling) = bilinear, align_corners=False."""
    x, lead = c.reshape(-1, 1, *c.shape[-2:]), c.shape[:-2]
    out = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
    return out.reshape(*lead, *out.shape[-2:])


def _dct_mat(device, dtype) -> torch.Tensor:
    """Orthonormal 8x8 DCT-II matrix ``D`` (coefficients = ``D @ block @ D.T``)."""
    n = 8
    k = torch.arange(n, device=device, dtype=dtype)
    d = torch.cos(((2.0 * k[None, :] + 1.0) * k[:, None] * math.pi) / (2.0 * n))
    d = d * math.sqrt(2.0 / n)
    d[0] = d[0] / math.sqrt(2.0)
    return d


def _to_blocks(x: torch.Tensor) -> torch.Tensor:
    *lead, h, w = x.shape
    if h % 8 or w % 8:
        raise ValueError(f"plane {h}x{w} is not a multiple of 8")
    return x.reshape(*lead, h // 8, 8, w // 8, 8).movedim(-3, -2)


def _from_blocks(b: torch.Tensor) -> torch.Tensor:
    *lead, bh, bw, _, _ = b.shape
    return b.movedim(-2, -3).reshape(*lead, bh * 8, bw * 8)


def _plane_roundtrip(plane: torch.Tensor, qt: torch.Tensor) -> torch.Tensor:
    """Level shift, 8x8 DCT, quantize and dequantize, inverse DCT, undo the shift."""
    d = _dct_mat(plane.device, plane.dtype)
    coeff = d @ _to_blocks(plane - 128.0) @ d.transpose(-1, -2)
    coeff = ste_round(coeff / qt) * qt
    return _from_blocks(d.transpose(-1, -2) @ coeff @ d) + 128.0


def diff_jpeg(img01: torch.Tensor, quality: int, quantize_input: bool = True) -> torch.Tensor:
    """Differentiable 4:2:0 JPEG round trip of a ``(..., 3, H, W)`` image in [0, 1] (H, W multiples of 16).

    ``quantize_input=False`` when the input is already on the ``k / 255`` grid.
    """
    h, w = img01.shape[-2:]
    if h % 16 or w % 16:
        raise ValueError(f"image {h}x{w} must be a multiple of 16 for 4:2:0 subsampling")
    x = quantize8(img01) if quantize_input else img01
    qt_y, qt_c = scaled_qtables(quality, device=x.device, dtype=x.dtype)
    y, cb, cr = _rgb_to_ycbcr(x * 255.0)
    y, cb, cr = (ste_round(p) for p in (y, cb, cr))     # libjpeg stores 8-bit samples before the DCT
    cb, cr = _chroma_down(cb), _chroma_down(cr)
    y = _plane_roundtrip(y, qt_y)
    cb = _plane_roundtrip(cb, qt_c)
    cr = _plane_roundtrip(cr, qt_c)
    cb, cr = _chroma_up(cb), _chroma_up(cr)
    rgb = ste_round(_ycbcr_to_rgb(y, cb, cr)).clamp(0.0, 255.0)
    return rgb / 255.0


# --- the training surrogate ----------------------------------------------------------------------------------------

def apply_draw(canvas01: torch.Tensor, draw: Draw | None) -> torch.Tensor:
    """One transform of the ``(3, S, S)`` float canvas in [0, 1]; ``None`` returns ``canvas01`` itself (fragile
    training feeds the float canvas to the model without 8-bit quantization).

    Noise and blur run in float64 on the re-snapped canvas (a float32 ``k / 255`` cast up is not float64's
    ``k / 255``) and return float32; their outputs are rounded without a further clamp (the noise core clamps
    itself, and a blur is a convex combination, in [0, 1] up to rounding error).
    """
    if draw is None:
        return canvas01
    x = quantize8(canvas01)
    if draw.kind == "id":
        return x
    if draw.kind == "jpeg":
        return diff_jpeg(x, draw.q, quantize_input=False)
    if draw.kind in ("noise", "blur"):
        x64 = quantize8(x.double())
        y = (add_noise(x64, draw.sigma, noise_z(x.shape, draw.seed)) if draw.kind == "noise"
             else gaussian_blur(x64, draw.sigma))
        return ste_round(y * 255).float() / 255
    raise ValueError(f"unknown EOT draw {draw!r}")


def check_draws(settings: EOTSettings, check_seed: int = 0) -> list[Draw]:
    """Representative draws for start-up checks of a robust run: JPEG at ``q_min`` and ``q_max``, noise at
    ``noise_max`` (noise seed ``check_seed``) and blur at ``blur_max``."""
    draws = [Draw("jpeg", q=q) for q in sorted({settings.q_min, settings.q_max})]
    return draws + [Draw("noise", sigma=settings.noise_max, seed=check_seed), Draw("blur", sigma=settings.blur_max)]
