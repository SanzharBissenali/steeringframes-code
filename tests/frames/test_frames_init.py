"""Starting-frame renders against sha1s of the reference render under Pillow 11.0.0 and 13.0.0 (exact).

The reference render made one LANCZOS call per tile, so its bytes depend on the installed Pillow's pass order. The
release makes the passes explicit; each order must reproduce the reference render of the matching Pillow version, and
the default (the order of the Pillow version recorded in the manifest) must reproduce every recorded sha1 and the
starting frame stored in trained checkpoints.
"""
import hashlib
import json
from pathlib import Path

import pytest
import torch

from steeringframes.frames import init as fi

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "golden" / "frames"
GOLDEN = json.loads((GOLDEN_DIR / "init.json").read_text())
RUNS = json.loads((GOLDEN_DIR / "init_runs.json").read_text())
NAMES = sorted(json.loads(fi.default_manifest().read_text()))
TRAINED_INIT_SHA1 = next(iter(GOLDEN["checkpoint_init_sha1_counts"]))


@pytest.mark.parametrize("name", NAMES)
def test_recorded_render_sha1(name):
    ok, msg = fi.verify_render(name)
    assert ok, msg


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("geom", [(448, 28), (896, 56), (112, 8)])
def test_default_order_matches_reference_under_recorded_pillow(name, geom):
    entry, _ = fi.load_entry(name)
    order = fi.pass_order_for(entry)
    expected = GOLDEN[order][f"{name}|{geom[0]}|{geom[1]}"]
    assert fi.render_sha1(name, *geom) == expected


@pytest.mark.parametrize("order", fi.PASS_ORDERS)
def test_each_order_matches_its_pillow(order):
    for name in ("wood_rijks", "silver_met"):
        for size, w in ((448, 28), (512, 32), (448, 14)):
            assert fi.render_sha1(name, size, w, pass_order=order) == GOLDEN[order][f"{name}|{size}|{w}"]


def test_trained_checkpoints_started_from_the_default_render():
    assert GOLDEN["checkpoint_init_sha1_counts"][TRAINED_INIT_SHA1] >= 1
    t = fi.frame_init_tensor("wood_rijks", 448, 28)
    u8 = (t * 255).round().to(torch.uint8).permute(1, 2, 0).contiguous()
    assert hashlib.sha1(u8.numpy().tobytes()).hexdigest() == TRAINED_INIT_SHA1
    assert fi.on_grid(t) and t.shape == (3, 448, 448) and t.dtype == torch.float32


def test_tensor_conversion_matches_reference():
    t = fi.frame_init_tensor("wood_rijks", 448, 28, pass_order="pillow13")
    assert hashlib.sha1(t.numpy().tobytes()).hexdigest() == GOLDEN["named_frame_init_pillow13_float_sha1"]


def test_bad_inputs(tmp_path):
    with pytest.raises(ValueError):
        fi.render("wood_rijks", 448, 0)
    with pytest.raises(ValueError):
        fi.load_entry("no_such_frame")
    with pytest.raises(ValueError):
        fi.frame_init_tensor("wood_rijks", 448, 28, expect_sha1="0" * 40)
    manifest = json.loads(fi.default_manifest().read_text())
    manifest["wood_rijks"]["sha1"] = "0" * 40
    (tmp_path / "MANIFEST.json").write_text(json.dumps(manifest))
    (tmp_path / manifest["wood_rijks"]["file"]).write_bytes(b"not the photo")
    with pytest.raises(ValueError):
        fi.load_entry("wood_rijks", tmp_path / "MANIFEST.json")


def _ring(size, w):
    m = torch.ones(size, size, dtype=torch.bool)
    m[w:size - w, w:size - w] = False
    return m


@pytest.mark.parametrize("run", sorted(RUNS))
def test_paper_runs_start_frames(run):
    """Each paper run's starting frame, rendered with that run's pass order, equals the reference side: the init stored
    in its checkpoint (ring), the render sha1 its trainer verified, or the reference render under the Pillow version
    whose pass order its trained frame identifies."""
    r = RUNS[run]
    t = fi.frame_init_tensor(r["frame"], r["size"], r["frame_px"], pass_order=r["pass_order"])
    u8 = (t * 255).round().to(torch.uint8)
    if r["reference_ring_sha1"]:
        got = hashlib.sha1(u8[:, _ring(r["size"], r["frame_px"])].numpy().tobytes()).hexdigest()
        assert got == r["reference_ring_sha1"]
    else:
        got = hashlib.sha1(u8.permute(1, 2, 0).contiguous().numpy().tobytes()).hexdigest()
        assert got == r["reference_render_sha1"]
    other = "pillow13" if r["pass_order"] == "horizontal_first" else "horizontal_first"
    assert not torch.equal(t, fi.frame_init_tensor(r["frame"], r["size"], r["frame_px"], pass_order=other))


def test_pillow13_predicate_matches_installed_pillow13():
    import random

    import PIL
    from PIL import Image
    if int(PIL.__version__.split(".")[0]) != 13:
        pytest.skip("checks the Pillow-13 pass-order rule against Pillow 13 itself")
    rnd = random.Random(11)
    src = Image.effect_noise((600, 500), 60).convert("RGB")
    for t in range(400):
        iw, ih = rnd.choice([3, 8, 20, 94, 200]), rnd.randint(1, 400)
        ow, oh = rnd.randint(1, 400), rnd.randint(1, 400)
        if t % 2:
            iw, ih, ow, oh = ih, iw, oh, ow
        tile = src.crop((0, 0, iw, ih))
        assert tile.resize((ow, oh), Image.LANCZOS).tobytes() == fi._lanczos(tile, (ow, oh), "pillow13").tobytes()


def test_on_grid_tolerance():
    t = torch.randint(0, 256, (3, 8, 8)).float() / 255
    assert fi.on_grid(t)
    assert not fi.on_grid(t + 0.01 / 255)
    assert not fi.on_grid(t + 0.5 / 255)
    assert not fi.on_grid(torch.full((3, 2, 2), 256 / 255))
    assert not fi.on_grid(torch.full((3, 2, 2), -1 / 255))


def test_recorded_sha1_checked_only_for_its_own_order():
    fi.frame_init_tensor("wood_rijks", 448, 28, pass_order="horizontal_first")      # the recorded order: checked
    fi.frame_init_tensor("wood_rijks", 448, 28, pass_order="pillow13")              # another order: not checked
    with pytest.raises(ValueError):
        fi.render("wood_rijks", 112, 8, pass_order="vertical")
