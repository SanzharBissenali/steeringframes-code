"""Canvas geometry against recorded fixtures (exact)."""
import hashlib
from pathlib import Path

import pytest
import torch
from PIL import Image

from steeringframes.frames.canvas import (GRAY, compose, fit_interior, frame_mask, from_uint8, gray_canvas,
                                          load_png, quantize, save_png)

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "frames"


@pytest.fixture(scope="module")
def golden():
    return torch.load(GOLDEN / "canvas.pt", weights_only=False)


def _sha1(u8):
    return hashlib.sha1(u8.contiguous().numpy().tobytes()).hexdigest()


def test_frame_mask(golden):
    assert int(frame_mask(448, 28).sum()) == golden["mask_448_28_sum"] == 448 * 448 - 392 * 392
    assert torch.equal(frame_mask(112, 8), golden["mask_112_8"])
    with pytest.raises(ValueError):
        frame_mask(448, 224)


def test_compose_exact_and_gradient(golden):
    frame = torch.rand(3, 112, 112, generator=torch.Generator().manual_seed(0))
    interior = torch.rand(3, 56, 56, generator=torch.Generator().manual_seed(1))
    out = compose(frame, interior, 28)
    assert torch.equal(out, golden["compose_out"])
    f = frame.clone().requires_grad_(True)
    compose(f, interior, 28).sum().backward()
    ring = frame_mask(112, 28)
    assert torch.equal(f.grad[:, ring], torch.ones_like(f.grad[:, ring]))
    assert float(f.grad[:, ~ring].abs().max()) == 0.0


@pytest.mark.parametrize("key", ["wide", "tall", "gray", "square", "odd", "oddtall"])
def test_fit_interior_matches_reference(golden, key):
    arr = golden["photos"][key].numpy()
    photo = Image.fromarray(arr, "L" if arr.ndim == 2 else "RGB")
    small = fit_interior(photo, 112, 28)
    assert small.shape == (3, 56, 56) and small.dtype == torch.float32
    u8 = (small * 255).round().to(torch.uint8)
    assert torch.equal(u8, golden[f"fit_{key}_56"])
    assert torch.equal(from_uint8(u8), small)
    big = fit_interior(photo, 448, 28)
    assert _sha1((big * 255).round().to(torch.uint8)) == golden["fit_sha1"][f"{key}|392"]


def test_quantize_and_gray():
    x = torch.tensor([[[-0.1, 0.0, 0.5 / 255, 1.5 / 255, 0.999, 1.2]]]).expand(3, 1, 6)
    assert quantize(x).tolist()[0][0] == [0, 0, 0, 2, 255, 255]   # round half to even, clamped
    g = gray_canvas(28)
    assert g.dtype == torch.float32 and float(g.max()) == float(g.min()) == float(torch.tensor(GRAY))
    assert int(quantize(g)[0, 0, 0]) == 128


def test_fit_interior_palette_photo(golden):
    """A palette image is resized in its own mode (PIL resizes "P" images with nearest neighbour), then converted."""
    photo = Image.fromarray(golden["palette_index"].numpy(), "P")
    photo.putpalette(golden["palette"])
    for size, w, inner in ((112, 28, 56), (448, 28, 392)):
        got = (fit_interior(photo, size, w) * 255).round().to(torch.uint8)
        assert _sha1(got) == golden["fit_sha1"][f"palette|{inner}"]


def test_gray_value():
    assert GRAY == 128 / 255
    assert float(torch.tensor(GRAY) * 255) == 128.0


def test_rounding_modes_match_reference(golden, tmp_path):
    vals = golden["tie_values"]
    canvas = vals.view(3, 1, 448).expand(3, 448, 448).contiguous()
    n = golden["n_ties"]
    assert n == 255
    assert torch.equal(quantize(canvas)[:, 0, :], golden["tie_quantize_row"])
    assert torch.equal(quantize(canvas, "half_up")[:, 0, :], golden["tie_png_row"])
    save_png(canvas, tmp_path / "f.png")                            # half up by default, as the persona trainer
    back = load_png(tmp_path / "f.png")
    assert torch.equal((back * 255).round().to(torch.uint8)[:, 0, :], golden["tie_png_row"])
    flat = vals[:n]                                                 # the exact ties k + 1/2, k = 0..254
    k = torch.arange(n)
    assert torch.equal(quantize(flat.view(1, 1, n).expand(3, 1, n))[0, 0].long(), k + (k % 2))
    assert torch.equal(quantize(flat.view(1, 1, n).expand(3, 1, n), "half_up")[0, 0].long(), k + 1)
    with pytest.raises(ValueError):
        quantize(canvas, "nearest")
    with pytest.raises(ValueError):
        save_png(torch.full((3, 4, 4), float("nan")), tmp_path / "bad.png")
