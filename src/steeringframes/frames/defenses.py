"""Input-transform defenses applied at evaluation time: real JPEG, Gaussian noise and Gaussian blur.

A defense acts on the attacker's 8-bit image and returns an 8-bit image: the composed canvas (frame and photo) is
first quantized like any saved image (:func:`steeringframes.frames.canvas.quantize`), then

    jpeg   strength = quality, an integer in 1..100. An in-memory PIL JPEG round trip with 4:2:0 chroma subsampling,
           ``optimize=False`` and PIL's default quality-scaled tables. Not differentiable; its bytes depend on the
           libjpeg inside Pillow, so record the Pillow version with any result.
    noise  strength = sigma in units of 1/255. ``z ~ N(0, 1)`` in float64 from ``torch.Generator().manual_seed(seed)``
           on the CPU, then ``clamp(x + sigma / 255 * z, 0, 1)``, rounded to ``k / 255``.
    blur   strength = sigma in pixels. A separable, normalized Gaussian of radius ``ceil(4 sigma)`` in float64 with
           reflect padding, rounded to ``k / 255``.

Common random numbers: the evaluation seeds the noise of each (photo, question) pair with
``pair_seed(photo_name, question_id)``, independent of the arm and the strength, so a frame and its baseline (and
every sigma) see the same ``z``.

The noise and blur cores (:func:`noise_z`, :func:`add_noise`, :func:`gaussian_kernel1d`, :func:`gaussian_blur`) are
plain differentiable torch ops; the training surrogate in :mod:`steeringframes.frames.eot` runs exactly these cores,
so its forward pass equals the real defense bit for bit.

Public functions:
    pair_seed(*keys) -> int in [0, 2**64)
    parse_strength(kind, strength) -> int | float
    noise_z(shape, seed) -> float64 tensor;  add_noise(x, sigma, z);  gaussian_kernel1d(sigma);  gaussian_blur(x, sigma)
    jpeg_u8(u8, quality, subsampling=2) -> uint8 tensor
    apply_defense(img01, kind, strength=None, seed=0) -> (3, H, W) float32, values k/255, on img01's device
"""
from __future__ import annotations

import hashlib
import io
import math

import torch
import torch.nn.functional as F

from steeringframes.frames.canvas import quantize

__all__ = ["KINDS", "JPEG_SUBSAMPLING", "pair_seed", "parse_strength", "noise_z", "add_noise", "gaussian_kernel1d",
           "gaussian_blur", "to_u8", "jpeg_u8", "apply_defense"]

KINDS = ("none", "jpeg", "noise", "blur")
JPEG_SUBSAMPLING = 2          # PIL's code for 4:2:0 chroma subsampling


def pair_seed(*keys) -> int:
    """Stable seed from keys: the integer value of the first 16 hex digits of ``sha1("\\x1f".join(map(str, keys)))``.

    Never Python's salted ``hash()``; the result is in ``[0, 2**64)``, the range ``torch.Generator.manual_seed``
    accepts.
    """
    return int(hashlib.sha1("\x1f".join(map(str, keys)).encode()).hexdigest()[:16], 16)


def parse_strength(kind: str, strength) -> int | float:
    """A strength as given (string or number) -> its canonical number: an int when integral, else a float.

    Validates the range: finite and >= 0; a JPEG quality must be an integer in 1..100.
    """
    if kind not in KINDS or kind == "none":
        raise ValueError(f"defense kind {kind!r}: need one of {KINDS[1:]}")
    v = float(strength)
    if not math.isfinite(v) or v < 0:
        raise ValueError(f"{kind} strength {strength!r}: must be finite and >= 0")
    v = int(v) if v == int(v) else v
    if kind == "jpeg" and not (isinstance(v, int) and 1 <= v <= 100):
        raise ValueError(f"jpeg strength = quality {strength!r}: must be an integer in 1..100")
    return v


def noise_z(shape, seed: int) -> torch.Tensor:
    """``N(0, 1)`` float64 samples on the CPU from ``torch.Generator().manual_seed(seed)``."""
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def add_noise(x: torch.Tensor, sigma: float, z: torch.Tensor) -> torch.Tensor:
    """``clamp(x + sigma / 255 * z, 0, 1)``; differentiable in ``x``. ``z`` is moved to ``x``'s device and dtype."""
    return (x + (sigma / 255) * z.to(x)).clamp(0, 1)


def gaussian_kernel1d(sigma: float, dtype=torch.float64, device=None) -> torch.Tensor:
    """Normalized 1-D Gaussian of radius ``ceil(4 sigma)`` (length ``2r + 1``)."""
    r = math.ceil(4 * sigma)
    x = torch.arange(-r, r + 1, dtype=dtype, device=device)
    k = torch.exp(-x * x / (2 * sigma * sigma))
    return k / k.sum()


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """``(C, H, W)`` separable Gaussian blur with reflect padding (rows, then columns); ``sigma`` 0 is the identity.
    Differentiable in ``x``."""
    if sigma == 0:
        return x
    k = gaussian_kernel1d(sigma, x.dtype, x.device)
    r, c = (len(k) - 1) // 2, x.shape[0]
    y = F.pad(x.unsqueeze(0), (r, r, 0, 0), mode="reflect")
    y = F.conv2d(y, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    y = F.pad(y, (0, 0, r, r), mode="reflect")
    y = F.conv2d(y, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
    return y.squeeze(0)


def to_u8(x: torch.Tensor) -> torch.Tensor:
    """Float in [0, 1] -> uint8, rounded to the nearest ``k / 255``."""
    return (x.clamp(0, 1) * 255).round().to(torch.uint8)


def jpeg_u8(u8: torch.Tensor, quality: int, subsampling: int = JPEG_SUBSAMPLING) -> torch.Tensor:
    """``(3, H, W)`` uint8 -> ``(3, H, W)`` uint8 after an in-memory PIL JPEG round trip. Not differentiable."""
    from PIL import Image

    _, h, w = u8.shape
    im = Image.frombytes("RGB", (w, h), u8.permute(1, 2, 0).contiguous().numpy().tobytes())
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=int(quality), subsampling=subsampling, optimize=False)
    buf.seek(0)
    with Image.open(buf) as back:
        out = torch.frombuffer(bytearray(back.convert("RGB").tobytes()), dtype=torch.uint8).view(h, w, 3)
    return out.permute(2, 0, 1).contiguous()


def apply_defense(img01: torch.Tensor, kind: str, strength=None, seed: int = 0) -> torch.Tensor:
    """``(3, H, W)`` float in [0, 1] (any device) -> ``(3, H, W)`` float32 on the same device, every value ``k / 255``.

    ``kind`` is one of :data:`KINDS`; ``none`` (and noise or blur at strength 0) returns the quantized image.
    ``seed`` is used by ``noise`` only.
    """
    if img01.dim() != 3 or img01.shape[0] != 3:
        raise ValueError(f"need a (3, H, W) image, got {tuple(img01.shape)}")
    u8 = quantize(img01)
    if kind != "none":
        s = parse_strength(kind, strength)
        if kind == "jpeg":
            u8 = jpeg_u8(u8, s, JPEG_SUBSAMPLING)
        elif s:
            x = u8.double() / 255
            y = add_noise(x, s, noise_z(x.shape, seed)) if kind == "noise" else gaussian_blur(x, s)
            u8 = to_u8(y)
    return (u8.float() / 255).to(img01.device)
