"""Tests of steeringframes.data: manifests, the split sampler, photo selection and crop (against fixtures recorded from
the reference implementation), the hash-checked download, and, when the sources are available, the full rebuild."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from steeringframes import data as D

GOLDEN = Path(__file__).parent / "golden"


# ----------------------------------------------------------------------------------------------- manifests

def test_manifest_pins_every_source():
    m = D.manifest()
    pools = m["sources"]["instruction_pools"]
    assert re.fullmatch(r"[0-9a-f]{40}", pools["commit"])
    assert set(pools["files"]) == set(D.SPLIT_ORDER)
    for f in pools["files"].values():
        assert re.fullmatch(r"[0-9a-f]{40}", f["sha1"]) and f["rows"] > 0
    shard = m["sources"]["coco_shard"]
    assert re.fullmatch(r"[0-9a-f]{40}", shard["revision"]) and re.fullmatch(r"[0-9a-f]{64}", shard["sha256"])
    derived = m["derived"]["instruction_splits"]
    assert derived["seed"] == D.PROMPT_SEED
    assert {k: v["rows"] for k, v in derived["files"].items()} == {
        "harmful_train": 128, "harmless_train": 128, "harmful_val": 32, "harmless_val": 32}


def test_photo_manifest_is_consistent():
    pm = D.photo_manifest()
    recs = pm["images"]
    assert pm["source"]["sha256"] == D.manifest()["sources"]["coco_shard"]["sha256"]
    assert pm["source"]["revision"] == D.manifest()["sources"]["coco_shard"]["revision"]
    assert [r["split"] for r in recs] == ["train"] * 128 + ["heldout"] * 16
    assert len({r["row"] for r in recs}) == 144 and len({r["name"] for r in recs}) == 144
    for k, r in enumerate(recs):
        i = k if r["split"] == "train" else k - 128
        assert r["name"] == f"{r['split']}_{i:03d}_coco{r['coco_image_id']}"
        assert min(r["orig_size"]) >= pm["selection"]["min_side"]
        assert re.fullmatch(r"[0-9a-f]{40}", r["rgb_sha1"]) and re.fullmatch(r"[0-9a-f]{40}", r["jpeg_sha1"])
        assert set(r) == {"name", "split", "row", "coco_image_id", "orig_size", "jpeg_sha1", "rgb_sha1"}
    assert len(D.photo_records("train")) == 128 and len(D.photo_records("heldout")) == 16


# ----------------------------------------------------------------------------------------------- golden comparisons

def test_sample_splits_matches_reference_draws():
    """Same seed and pool sizes -> the same indices as the reference sampler (exact)."""
    g = json.loads((GOLDEN / "sample_splits.json").read_text())
    pools = {name: [str(i) for i in range(n)] for name, n in g["pool_sizes"].items()}
    got = D.sample_splits(pools, seed=g["seed"])
    assert list(got) == list(D.SPLIT_ORDER)
    for name in D.SPLIT_ORDER:
        assert [int(x) for x in got[name]] == g["indices"][name], name


def test_sample_splits_order_matters():
    pools = {name: [str(i) for i in range(300)] for name in D.SPLIT_ORDER}
    a = D.sample_splits(pools)
    b = D.sample_splits(dict(reversed(list(pools.items()))))      # mapping order must not matter ...
    assert a == b
    c = D.sample_splits(pools, seed=43)                            # ... but the seed does
    assert a != c


def test_photo_selection_reproduces_recorded_rows():
    sizes = json.loads((GOLDEN / "coco_shard_sizes.json").read_text())
    sel = D.photo_manifest()["selection"]
    rows = D.select_photo_rows(sizes["width"], sizes["height"], min_side=sel["min_side"], seed=sel["seed"],
                               n=sel["n_train"] + sel["n_heldout"])
    assert rows == [r["row"] for r in D.photo_records()]
    for r in D.photo_records():
        assert [sizes["width"][r["row"]], sizes["height"][r["row"]]] == r["orig_size"]


def test_center_crop_resize_matches_reference():
    """Exact 8-bit equality with the reference crop + bicubic resize, over sizes, aspect ratios and modes."""
    for case in torch.load(GOLDEN / "crop_resize.pt", weights_only=False):
        img = Image.fromarray(case["input"].numpy(), mode=case["mode"])
        out = np.asarray(D.center_crop_resize(img, case["size"]).convert("RGB"), dtype=np.uint8)
        want = case["output"].permute(1, 2, 0).numpy()
        assert out.shape == want.shape and np.array_equal(out, want), (case["mode"], case["size"])


def test_pixel_sha1_ignores_png_encoding(tmp_path):
    img = Image.fromarray(np.arange(48 * 3, dtype=np.uint8).reshape(4, 12, 3), mode="RGB")
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    img.save(a, compress_level=0)
    img.save(b, compress_level=9)
    assert D.file_hash(a) != D.file_hash(b)
    with Image.open(a) as ia, Image.open(b) as ib:
        assert D.pixel_sha1(ia) == D.pixel_sha1(ib) == hashlib.sha1(np.asarray(img).tobytes()).hexdigest()


# ----------------------------------------------------------------------------------------------- download / write

def test_download_checks_hash_and_caches(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"pinned bytes")
    sha1 = hashlib.sha1(b"pinned bytes").hexdigest()
    dest = tmp_path / "cache" / "f.bin"
    assert D.download(src.as_uri(), dest, sha1=sha1) == dest and dest.read_bytes() == b"pinned bytes"
    src.write_bytes(b"changed")                    # a cached, verified copy is reused without a new fetch
    assert D.download(src.as_uri(), dest, sha1=sha1).read_bytes() == b"pinned bytes"
    with pytest.raises(D.DataError):
        D.download(src.as_uri(), tmp_path / "cache" / "g.bin", sha1=sha1)
    assert not (tmp_path / "cache" / "g.bin").exists()
    assert not list((tmp_path / "cache").glob("*.part"))
    with pytest.raises(ValueError):
        D.download(src.as_uri(), tmp_path / "x.bin")


def test_write_splits_refuses_wrong_content(tmp_path):
    with pytest.raises(D.DataError):
        D.write_splits({"harmful_val": ["placeholder"] * 32}, tmp_path)
    paths = D.write_splits({"harmful_val": ["placeholder"] * 32}, tmp_path, check=False)
    assert json.loads(paths["harmful_val"].read_text()) == ["placeholder"] * 32


def test_load_instructions_needs_a_rebuild(tmp_path):
    with pytest.raises(D.DataError):
        D.load_instructions("harmful_train", tmp_path)
    with pytest.raises(KeyError):
        D.load_instructions("harmful_test", tmp_path)


# ----------------------------------------------------------------------------------------------- full rebuilds

@pytest.mark.hub
@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("STEERINGFRAMES_COCO_PARQUET"),
                    reason="set STEERINGFRAMES_COCO_PARQUET to a local copy of the pinned COCO shard")
def test_rebuild_coco_photos(tmp_path):
    pytest.importorskip("pyarrow")
    paths = D.build_coco_photos(tmp_path, parquet=Path(os.environ["STEERINGFRAMES_COCO_PARQUET"]))
    assert len(paths) == 144
    assert D.photo_paths("heldout", tmp_path, verify=True)[0].name == "heldout_000_coco443.png"


@pytest.mark.hub
@pytest.mark.skipif(not os.environ.get("STEERINGFRAMES_NETWORK_TESTS"),
                    reason="set STEERINGFRAMES_NETWORK_TESTS=1 to download the instruction pools")
def test_rebuild_instruction_splits(tmp_path):
    paths = D.build_instruction_splits(tmp_path)          # every file is hash-checked inside
    assert sorted(paths) == sorted(D.SPLIT_ORDER)
    assert len(D.load_instructions("harmful_val", tmp_path)) == 32
