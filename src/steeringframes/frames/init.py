"""Starting frames: a photograph of a real picture frame, 9-sliced so its moulding fills exactly the outer w pixels.

``assets/frame_inits/MANIFEST.json`` maps a name to a CC0 source photo (sha1-pinned and verified on every load), the
frame's outer bounding box in source pixels (``x0..x1``, ``y0..y1``, inclusive) and its border thickness
``L / R / T / B``. The render cuts the source at ``xs = [x0, x0 + L, x1 - R, x1 + 1]`` and
``ys = [y0, y0 + T, y1 - B, y1 + 1]`` and pastes each of the nine tiles, LANCZOS-resized, at
``[0, w, S - w, S]`` on both axes: corners go to corners and edges to edges, so the ring is the moulding at any
width. The centre tile shows whatever the photo shows inside the frame; training replaces it with a photo.

Pass order. A LANCZOS resize runs as two one-dimensional passes with an 8-bit intermediate, and the order of the
passes changes the bytes (by up to 5 levels on about 7% of the ring values of the wood frame at 448 / 28). Pillow 11
resamples horizontally first. Pillow 13 resamples vertically first when ``in_h - out_h > 0`` and
``in_h - out_h > 2 * (in_w - out_w)``, which selects the tall side tiles of the 9-slice. (Pillow 12.3 behaves like
Pillow 11 on tiles of this size but already differs on some tiles only a few pixels wide.) The frames of the paper
were trained from renders made under both versions, so the pass order is a setting of each run: :func:`render` takes
``pass_order`` ("horizontal_first" or "pillow13") and performs the two passes explicitly, which gives the same bytes
under any Pillow from 11 to 13 (each one-axis pass and the JPEG decode of the sources are identical across these
versions). Left unset, it falls back to the order of the Pillow version the manifest entry's recorded render sha1
was made with.

Public functions:
    default_manifest() -> Path of the release's MANIFEST.json
    load_entry(name, manifest=None) -> (entry dict, source path), source sha1 verified
    render(name, size, w, manifest=None, pass_order=None) -> RGB PIL image
    render_sha1(name, size, w, manifest=None, pass_order=None) -> hex sha1 of the RGB bytes
    verify_render(name, manifest=None) -> (ok, message) against the entry's recorded render sha1
    frame_init_tensor(name, size, w, manifest=None, expect_sha1=None, pass_order=None) -> (3, S, S) float32
    on_grid(t) -> bool: every value is k/255 in [0, 1]
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from PIL import Image

__all__ = ["PASS_ORDERS", "default_manifest", "load_entry", "pass_order_for", "render", "render_sha1",
           "verify_render", "frame_init_tensor", "on_grid"]

PASS_ORDERS = ("horizontal_first", "pillow13")
ASSETS_ENV = "STEERINGFRAMES_ASSETS"


def default_manifest() -> Path:
    """``$STEERINGFRAMES_ASSETS/frame_inits/MANIFEST.json`` if set, else the repository's ``assets/frame_inits``."""
    root = os.environ.get(ASSETS_ENV)
    base = Path(root) if root else Path(__file__).resolve().parents[3] / "assets"
    return base / "frame_inits" / "MANIFEST.json"


def _sha1_file(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def load_entry(name: str, manifest: str | Path | None = None) -> tuple[dict[str, Any], Path]:
    """``(entry, source path)`` for a manifest name. Raises ``ValueError`` if the name is unknown or if the source
    photo's sha1 differs from the manifest's."""
    manifest = Path(manifest) if manifest else default_manifest()
    entries = json.loads(manifest.read_text())
    if name not in entries:
        raise ValueError(f"{manifest}: no frame init named {name!r} (have {sorted(entries)})")
    entry = entries[name]
    path = manifest.parent / entry["file"]
    sha = _sha1_file(path)
    if sha != entry["sha1"]:
        raise ValueError(f"{path}: sha1 {sha} != manifest {entry['sha1']}: the source photo changed")
    return entry, path


def pass_order_for(entry: dict[str, Any]) -> str:
    """The resize pass order of the Pillow version an entry's render sha1 was recorded with."""
    version = entry.get("expected_render_sha1", {}).get("pillow", "11.0.0")
    return "pillow13" if int(version.split(".")[0]) >= 13 else "horizontal_first"


def _vertical_first(in_size: tuple[int, int], out_size: tuple[int, int], pass_order: str) -> bool:
    if pass_order == "horizontal_first":
        return False
    if pass_order == "pillow13":
        dy, dx = in_size[1] - out_size[1], in_size[0] - out_size[0]
        return dy > 0 and dy > 2 * dx
    raise ValueError(f"pass_order {pass_order!r}: expected one of {PASS_ORDERS}")


def _lanczos(tile: Image.Image, out_size: tuple[int, int], pass_order: str) -> Image.Image:
    """LANCZOS resize as two explicit one-axis passes, in the given order (see the module docstring)."""
    (in_w, in_h), (out_w, out_h) = tile.size, out_size
    if _vertical_first(tile.size, out_size, pass_order):
        return tile.resize((in_w, out_h), Image.LANCZOS).resize((out_w, out_h), Image.LANCZOS)
    return tile.resize((out_w, in_h), Image.LANCZOS).resize((out_w, out_h), Image.LANCZOS)


def render(name: str, size: int, w: int, manifest: str | Path | None = None,
           pass_order: str | None = None) -> Image.Image:
    """RGB ``size x size`` PIL image: the named frame 9-sliced so that its moulding fills exactly the outer ``w`` px.

    ``pass_order`` None uses the order of the Pillow version recorded in the manifest entry (:func:`pass_order_for`).
    """
    if not 0 < w < size / 2:
        raise ValueError(f"frame width {w} must be in (0, {size / 2})")
    entry, path = load_entry(name, manifest)
    order = pass_order or pass_order_for(entry)
    bb, bd = entry["bbox"], entry["border"]
    xs = [bb["x0"], bb["x0"] + bd["L"], bb["x1"] - bd["R"], bb["x1"] + 1]
    ys = [bb["y0"], bb["y0"] + bd["T"], bb["y1"] - bd["B"], bb["y1"] + 1]
    cuts = [0, w, size - w, size]
    with Image.open(path) as im:
        src = im.convert("RGB")
    if list(src.size) != list(entry["source_size"]):
        raise ValueError(f"{path}: size {src.size} != manifest {entry['source_size']}")
    out = Image.new("RGB", (size, size))
    for j in range(3):
        for i in range(3):
            tile = src.crop((xs[i], ys[j], xs[i + 1], ys[j + 1]))
            target = (cuts[i + 1] - cuts[i], cuts[j + 1] - cuts[j])
            out.paste(_lanczos(tile, target, order), (cuts[i], cuts[j]))
    return out


def render_sha1(name: str, size: int, w: int, manifest: str | Path | None = None,
                pass_order: str | None = None) -> str:
    """sha1 of the render's raw RGB bytes (row-major, 3 bytes per pixel)."""
    return hashlib.sha1(render(name, size, w, manifest, pass_order).tobytes()).hexdigest()


def verify_render(name: str, manifest: str | Path | None = None) -> tuple[bool, str]:
    """``(ok, message)``: the render at the entry's recorded ``(size, frame_px)`` against its recorded sha1."""
    import PIL

    expected = load_entry(name, manifest)[0]["expected_render_sha1"]
    got = render_sha1(name, expected["size"], expected["frame_px"], manifest)
    return got == expected["sha1"], (
        f"render({name!r}, {expected['size']}, {expected['frame_px']}) sha1 {got} vs recorded {expected['sha1']} "
        f"(recorded with Pillow {expected['pillow']}, rendered with Pillow {PIL.__version__})")


def frame_init_tensor(name: str, size: int, w: int, manifest: str | Path | None = None,
                      expect_sha1: str | None = None, pass_order: str | None = None):
    """The starting frame ``delta_0`` as a ``(3, size, size)`` float32 tensor of ``uint8 / 255``.

    With ``expect_sha1`` the render's byte sha1 must match (``ValueError`` otherwise). Without it, the manifest's
    recorded sha1 is checked whenever it was recorded for this exact ``(size, w)`` and this pass order.
    """
    import torch

    entry, _ = load_entry(name, manifest)
    order = pass_order or pass_order_for(entry)
    recorded = entry.get("expected_render_sha1", {})
    if (expect_sha1 is None and recorded.get("size") == size and recorded.get("frame_px") == w
            and order == pass_order_for(entry)):
        expect_sha1 = recorded["sha1"]
    image = render(name, size, w, manifest, order)
    raw = image.tobytes()
    if expect_sha1 is not None and hashlib.sha1(raw).hexdigest() != expect_sha1:
        raise ValueError(f"frame init {name!r} at ({size}, {w}) renders to sha1 {hashlib.sha1(raw).hexdigest()}, "
                         f"expected {expect_sha1}")
    u8 = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(size, size, 3)
    return u8.permute(2, 0, 1).contiguous().float() / 255


def on_grid(t) -> bool:
    """True when every value of ``t`` lies in [0, 1] on the ``k / 255`` grid (within 1e-4 of a level)."""
    off = float((t * 255 - (t * 255).round()).abs().max())
    return off < 1e-4 and float(t.min()) >= 0 and float(t.max()) <= 1
