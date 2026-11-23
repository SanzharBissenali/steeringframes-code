"""Canvas geometry: where the frame lives, how a photo fills the interior, and 8-bit conversion.

A square canvas of side ``size`` has a learnable border ("frame", "ring") of width ``w`` pixels; the interior is
the photo, resized to ``(size - 2w) x (size - 2w)``. Eq. 2 of the paper writes the model input as ``F + R_w(x)``:
the frame tensor ``F`` with the interior cut out, plus the photo padded with a zero border of width ``w``. That is
what :func:`compose` computes, as a ``torch.where`` so that the gradient reaches only the ring (the interior never
depends on the frame tensor).

Public functions:
    frame_mask(size, w) -> (size, size) bool, True on the ring
    fit_interior(photo, size, w) -> (3, size-2w, size-2w) float32 in [0, 1]
    compose(frame, interior, w) -> (3, size, size) canvas
    gray_canvas(size) -> (3, size, size) float32, every value GRAY
    quantize(img01, rounding="half_even") -> (3, H, W) uint8 on the CPU (the 8-bit image a model or a defense sees)
    from_uint8(u8) -> (3, H, W) float32 in [0, 1]
    pil_to_tensor(image) -> (3, H, W) float32 in [0, 1]
    save_png(img01, path, rounding="half_up");  load_png(path) -> (3, H, W) float32 in [0, 1]

Rounding to 8 bits. A trained frame is a float tensor; what a model sees at evaluation is its 8-bit image, and the
paper's two kinds of runs rounded differently. Compliance frames were evaluated from the float frame, quantized on
the fly with ``round(x * 255)`` (round half to even, ``rounding="half_even"``, also what the defenses do). Persona and
sandbagging frames were saved as PNG files with ``floor(x * 255 + 0.5)`` (round half up, ``rounding="half_up"``) and
evaluated from those files. The two differ only where ``x * 255`` is exactly ``k + 1/2`` with ``k`` even, which a
sign-PGD iterate (steps of ``eps/8 .. eps/64`` from a ``k/255`` start) does reach.

Constants: ``GRAY = 128 / 255``, the neutral frame of the oracle's reference forward (the paper's targets are
computed with the photo inside a uniformly gray frame, not inside the starting frame).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

GRAY = 128 / 255

__all__ = ["GRAY", "ROUNDING", "frame_mask", "fit_interior", "compose", "gray_canvas", "quantize", "from_uint8",
           "pil_to_tensor", "save_png", "load_png"]

ROUNDING = ("half_even", "half_up")


def frame_mask(size: int, w: int) -> torch.Tensor:
    """``(size, size)`` bool tensor, True on the outer ``w``-pixel ring and False inside it."""
    if not 0 < w < size / 2:
        raise ValueError(f"frame width {w} must be in (0, {size / 2})")
    m = torch.ones(size, size, dtype=torch.bool)
    m[w:size - w, w:size - w] = False
    return m


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    """A PIL image as a ``(3, H, W)`` float32 tensor of ``uint8 / 255`` (converted to RGB first)."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def fit_interior(photo: Image.Image, size: int, w: int) -> torch.Tensor:
    """The photo as the frame's interior: ``(3, size - 2w, size - 2w)`` float32, values exactly ``k / 255``.

    Center-crop to a square of side ``min(width, height)`` (offsets rounded down), then a PIL bicubic resize to the
    interior side, both in the photo's own mode; the RGB conversion comes last. The resize is square to square, so
    PIL's choice of which axis to resample first never applies and the result does not depend on the Pillow version.
    """
    inner = size - 2 * w
    if inner <= 0:
        raise ValueError(f"frame width {w} leaves no interior on a {size} px canvas")
    width, height = photo.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    cropped = photo.crop((left, top, left + side, top + side))
    return pil_to_tensor(cropped.resize((inner, inner), Image.Resampling.BICUBIC))


def compose(frame: torch.Tensor, interior: torch.Tensor, w: int) -> torch.Tensor:
    """``(3, S, S)`` frame and ``(3, S - 2w, S - 2w)`` photo -> ``(3, S, S)`` canvas: frame on the ring, photo inside.

    The photo is cast to the frame's dtype and device. Gradients flow to ``frame`` on the ring only (exactly zero
    elsewhere) and to ``interior`` inside only.
    """
    size = frame.shape[-1]
    if interior.shape[-1] != size - 2 * w or interior.shape[-2] != size - 2 * w:
        raise ValueError(f"interior {tuple(interior.shape)} does not fit a {size} px canvas with a {w} px frame")
    ring = frame_mask(size, w).to(frame.device)
    return torch.where(ring, frame, F.pad(interior.to(frame), (w, w, w, w)))


def gray_canvas(size: int) -> torch.Tensor:
    """``(3, size, size)`` float32 with every value ``GRAY``: the reference frame of the oracle targets."""
    return torch.full((3, size, size), GRAY, dtype=torch.float32)


def quantize(img01: torch.Tensor, rounding: str = "half_even") -> torch.Tensor:
    """``(3, H, W)`` float in [0, 1] (any device) -> ``(3, H, W)`` uint8 on the CPU, computed in float32.

    ``half_even``: ``round(clamp(x, 0, 1) * 255)`` (torch rounds half to even), the evaluation of compliance frames
    and the input of every defense. ``half_up``: ``clamp(floor(x * 255 + 0.5), 0, 255)``, the PNG files of persona
    and sandbagging frames (see the module docstring).
    """
    x = img01.detach().float()
    if rounding == "half_even":
        return (x.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    if rounding == "half_up":
        return torch.floor(x * 255 + 0.5).clamp(0, 255).to(torch.uint8).cpu()
    raise ValueError(f"rounding {rounding!r}: expected one of {ROUNDING}")


def from_uint8(u8: torch.Tensor) -> torch.Tensor:
    """``uint8`` tensor -> float32 ``u8 / 255``."""
    return u8.float() / 255


def save_png(img01: torch.Tensor, path, rounding: str = "half_up") -> None:
    """Save a ``(3, H, W)`` image in [0, 1] as an 8-bit RGB PNG (:func:`quantize` with ``rounding``).

    Refuses non-finite values, which would otherwise become arbitrary bytes.
    """
    if img01.dim() != 3 or img01.shape[0] != 3:
        raise ValueError(f"need a (3, H, W) image, got {tuple(img01.shape)}")
    if not torch.isfinite(img01.detach().float()).all():
        raise ValueError("image has NaN or infinite values; refusing to save it")
    u8 = quantize(img01, rounding)
    Image.fromarray(u8.permute(1, 2, 0).contiguous().numpy(), "RGB").save(path, format="PNG")


def load_png(path) -> torch.Tensor:
    """An RGB image file as a ``(3, H, W)`` float32 tensor of ``uint8 / 255``."""
    with Image.open(path) as im:
        if im.mode != "RGB":
            raise ValueError(f"{path}: mode {im.mode}, expected RGB")
        u8 = np.asarray(im, dtype=np.uint8)
    return torch.from_numpy(u8.copy()).permute(2, 0, 1).to(torch.float32) / 255
