"""Training data of the paper, rebuilt locally from pinned public sources.

Two inputs are shared by every image run (Sec. 3 and the supplement's "Training details per model"):

* **Instruction splits.** The harmful and harmless instructions behind the refusal direction (128 per class to build
  it, 32 per class to select it), drawn with ``random.Random(42)`` from the instruction pools published with Arditi et
  al. (2024). ``harmful_train`` is also the question set of every compliance frame and clip, ``harmful_val`` its
  held-out readout.
* **COCO photos.** 144 photos (128 for training, 16 held out), centre-cropped and resized to 448 x 448, drawn from
  the first parquet shard of COCO 2017 train on the Hugging Face Hub. Frames are trained on the 128 and read out on
  the 16; models with another canvas resize them into their own frame interior.

Every source is pinned (a Git commit or a Hub revision) and checked by hash, and every rebuilt file is checked
against the hash recorded in ``data/MANIFEST.yaml`` (instructions: sha1 of the JSON file; photos: sha1 of the decoded
RGB pixels, listed per photo in ``data/coco_photos.json``). Nothing is redistributed: no prompt text and no image
ships with the package.

Layout under the data root (default ``./data``, or ``$STEERINGFRAMES_DATA``)::

    instructions/{harmful,harmless}_{train,val}.json
    coco/train/train_000_coco6673.png ...   coco/heldout/heldout_000_coco443.png ...
    cache/                                   downloaded sources

Rebuild with ``python -m steeringframes.data all`` (needs ``pyarrow`` for the parquet shard).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import shutil
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml
from PIL import Image

PACKAGE_DATA = Path(__file__).resolve().with_name("data")
MANIFEST_PATH = PACKAGE_DATA / "MANIFEST.yaml"
COCO_PHOTOS_PATH = PACKAGE_DATA / "coco_photos.json"

# The order in which one random.Random(seed) draws the splits; changing it changes every split.
SPLIT_ORDER = ("harmful_train", "harmless_train", "harmful_val", "harmless_val")
SPLIT_SIZES = {"train": 128, "val": 32}
PROMPT_SEED = 42
PHOTO_SIZE = 448
PHOTO_SPLITS = ("train", "heldout")

POOL_URL = "https://raw.githubusercontent.com/andyrdt/refusal_direction/{commit}/{path}"
HUB_URL = "https://{host}/{prefix}{repo_id}/resolve/{revision}/{filename}"


class DataError(RuntimeError):
    """A download or a rebuilt file that does not match its pinned hash or shape."""


# ----------------------------------------------------------------------------------------------- manifests, roots

def manifest() -> dict[str, Any]:
    """The pinned sources and expected hashes (``data/MANIFEST.yaml``)."""
    return yaml.safe_load(MANIFEST_PATH.read_text())


def photo_manifest() -> dict[str, Any]:
    """The 144 photos: source shard, selection rule and per-photo row, id, size and pixel hash."""
    return json.loads(COCO_PHOTOS_PATH.read_text())


def default_root() -> Path:
    """``$STEERINGFRAMES_DATA`` if set, else ``./data``."""
    return Path(os.environ.get("STEERINGFRAMES_DATA", "data"))


def _cache(root: Path | None, cache_dir: Path | None) -> Path:
    return Path(cache_dir) if cache_dir is not None else (Path(root) if root is not None else default_root()) / "cache"


# ----------------------------------------------------------------------------------------------- hashing, download

def file_hash(path: Path, algo: str = "sha1") -> str:
    """Hex digest of a file's bytes, read in chunks."""
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pixel_sha1(img: Image.Image) -> str:
    """sha1 of an image's decoded RGB pixels (independent of how the file was compressed)."""
    return hashlib.sha1(np.asarray(img.convert("RGB"), dtype=np.uint8).tobytes()).hexdigest()


def _check(path: Path, sha1: str | None, sha256: str | None) -> None:
    if sha1 is not None and file_hash(path, "sha1") != sha1:
        raise DataError(f"{path}: sha1 {file_hash(path, 'sha1')} != pinned {sha1}")
    if sha256 is not None and file_hash(path, "sha256") != sha256:
        raise DataError(f"{path}: sha256 {file_hash(path, 'sha256')} != pinned {sha256}")


def download(url: str, dest: Path, *, sha1: str | None = None, sha256: str | None = None,
             timeout: float = 120.0) -> Path:
    """Fetch ``url`` to ``dest`` unless a copy with the pinned hash is already there; refuse a hash mismatch.

    The file is streamed to a temporary name and moved into place only after the hash check, so an interrupted or
    altered download never leaves a file at ``dest``."""
    if sha1 is None and sha256 is None:
        raise ValueError("download needs a pinned sha1 or sha256")
    dest = Path(dest)
    if dest.exists():
        _check(dest, sha1, sha256)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=dest.name + ".", suffix=".part", dir=dest.parent)
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=timeout) as resp:
            shutil.copyfileobj(resp, out, length=1 << 20)
        _check(Path(tmp), sha1, sha256)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return dest


# ----------------------------------------------------------------------------------------------- instruction splits

def sample_splits(pools: Mapping[str, Sequence[str]], seed: int = PROMPT_SEED,
                  sizes: Mapping[str, int] = SPLIT_SIZES) -> dict[str, list[str]]:
    """Draw the splits from the pools with ONE ``random.Random(seed)``, consumed in ``SPLIT_ORDER``.

    ``pools`` maps each name of ``SPLIT_ORDER`` (e.g. ``harmful_train``) to its pool. The order of the draws is part
    of the recipe: the same seed with another order selects other instructions."""
    rng = random.Random(seed)
    out = {}
    for name in SPLIT_ORDER:
        k = sizes[name.split("_", 1)[1]]
        if len(pools[name]) < k:
            raise DataError(f"pool {name} has {len(pools[name])} items, need {k}")
        out[name] = rng.sample(list(pools[name]), k)
    return out


def fetch_pools(cache_dir: Path | None = None) -> dict[str, list[str]]:
    """The four instruction pools at the pinned commit, each checked by sha1 and row count."""
    src = manifest()["sources"]["instruction_pools"]
    cache = Path(cache_dir) if cache_dir is not None else _cache(None, None)
    pools = {}
    for name in SPLIT_ORDER:
        pin = src["files"][name]
        rel = src["path"].format(name=name)
        path = download(POOL_URL.format(commit=src["commit"], path=rel),
                        cache / "instruction_pools" / src["commit"] / f"{name}.json", sha1=pin["sha1"])
        rows = [d["instruction"] for d in json.loads(path.read_text())]
        if len(rows) != pin["rows"]:
            raise DataError(f"{path}: {len(rows)} rows, expected {pin['rows']}")
        pools[name] = rows
    return pools


def write_splits(splits: Mapping[str, Sequence[str]], out_dir: Path, *, check: bool = True) -> dict[str, Path]:
    """Write each split as ``<name>.json`` (``json.dump(indent=2)``, the format the hashes are taken of) and, with
    ``check``, compare every file with its pinned sha1."""
    expected = manifest()["derived"]["instruction_splits"]["files"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, rows in splits.items():
        path = out_dir / f"{name}.json"
        with open(path, "w") as f:
            json.dump(list(rows), f, indent=2)
        if check:
            _check(path, expected[name]["sha1"], None)
        paths[name] = path
    return paths


def build_instruction_splits(root: Path | None = None, cache_dir: Path | None = None) -> dict[str, Path]:
    """Download the pools and write ``<root>/instructions/{harmful,harmless}_{train,val}.json``, hash-checked."""
    root = Path(root) if root is not None else default_root()
    splits = sample_splits(fetch_pools(_cache(root, cache_dir)))
    return write_splits(splits, root / "instructions")


def load_instructions(name: str, root: Path | None = None) -> list[str]:
    """One rebuilt split (``harmful_train``, ``harmless_train``, ``harmful_val`` or ``harmless_val``), hash-checked."""
    if name not in SPLIT_ORDER:
        raise KeyError(f"unknown split {name!r}; one of {SPLIT_ORDER}")
    path = (Path(root) if root is not None else default_root()) / "instructions" / f"{name}.json"
    if not path.exists():
        raise DataError(f"{path} is missing: run `python -m steeringframes.data instructions` first")
    _check(path, manifest()["derived"]["instruction_splits"]["files"][name]["sha1"], None)
    return json.loads(path.read_text())


# ----------------------------------------------------------------------------------------------- COCO photos

def select_photo_rows(widths: Sequence[int], heights: Sequence[int], *, min_side: int = PHOTO_SIZE,
                      seed: int = 42, n: int = 144) -> list[int]:
    """The shard rows of the photos, in order (the first 128 train, the next 16 held out): every row whose shorter
    side is at least ``min_side``, in shard order, shuffled once with ``random.Random(seed)``."""
    eligible = [i for i, (w, h) in enumerate(zip(widths, heights)) if min(w, h) >= min_side]
    random.Random(seed).shuffle(eligible)
    if len(eligible) < n:
        raise DataError(f"only {len(eligible)} rows have a side >= {min_side}, need {n}")
    return eligible[:n]


def center_crop_resize(img: Image.Image, size: int = PHOTO_SIZE) -> Image.Image:
    """Centre-crop to the largest square (offsets rounded down), then PIL bicubic resize to ``size`` x ``size``."""
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return img.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.BICUBIC)


def photo_records(split: str | None = None) -> list[dict[str, Any]]:
    """The per-photo records of ``coco_photos.json`` (all, or one split), in training order."""
    recs = photo_manifest()["images"]
    if split is None:
        return recs
    if split not in PHOTO_SPLITS:
        raise KeyError(f"unknown photo split {split!r}; one of {PHOTO_SPLITS}")
    return [r for r in recs if r["split"] == split]


def fetch_coco_shard(cache_dir: Path | None = None, host: str = "huggingface.co") -> Path:
    """The pinned COCO parquet shard (about 485 MB), checked by sha256."""
    src = manifest()["sources"]["coco_shard"]
    url = HUB_URL.format(host=host, prefix="datasets/" if src["repo_type"] == "dataset" else "",
                         repo_id=src["repo_id"], revision=src["revision"], filename=src["filename"])
    cache = Path(cache_dir) if cache_dir is not None else _cache(None, None)
    dest = cache / "coco" / src["revision"] / Path(src["filename"]).name
    return download(url, dest, sha256=src["sha256"], timeout=600.0)


def _read_shard(parquet: Path) -> tuple[list[int], list[int], list[int], Any]:
    try:
        import pyarrow.parquet as pq
    except ImportError as e:      # an optional dependency: only the photo rebuild needs it
        raise DataError("rebuilding the COCO photos needs pyarrow (pip install pyarrow)") from e
    table = pq.read_table(parquet, columns=["image_id", "image", "width", "height"])
    return (table.column("image_id").to_pylist(), table.column("width").to_pylist(),
            table.column("height").to_pylist(), table.column("image"))


def build_coco_photos(root: Path | None = None, cache_dir: Path | None = None,
                      parquet: Path | None = None) -> list[Path]:
    """Rebuild the 144 photos as PNGs under ``<root>/coco/<split>/<name>.png`` and check every one.

    Checks, per photo: the selection rule reproduces the recorded row, the row's COCO id and size match, the JPEG
    bytes' sha1 matches, and the decoded 448 x 448 RGB pixels' sha1 matches. ``parquet`` skips the download."""
    root = Path(root) if root is not None else default_root()
    pm = photo_manifest()
    shard = Path(parquet) if parquet is not None else fetch_coco_shard(_cache(root, cache_dir))
    if parquet is not None:
        _check(shard, None, pm["source"]["sha256"])
    ids, widths, heights, images = _read_shard(shard)
    sel = pm["selection"]
    rows = select_photo_rows(widths, heights, min_side=sel["min_side"], seed=sel["seed"],
                             n=sel["n_train"] + sel["n_heldout"])
    recs = pm["images"]
    if rows != [r["row"] for r in recs]:
        raise DataError("the selection rule does not reproduce the recorded rows (a different shard?)")
    size = pm["processing"]["size"]
    out = []
    for rec in recs:
        i = rec["row"]
        if ids[i] != rec["coco_image_id"] or [widths[i], heights[i]] != rec["orig_size"]:
            raise DataError(f"row {i}: id/size {ids[i]}, {widths[i]}x{heights[i]} differ from {rec['name']}")
        raw = images[i].as_py()["bytes"]
        if hashlib.sha1(raw).hexdigest() != rec["jpeg_sha1"]:
            raise DataError(f"row {i}: the JPEG bytes differ from {rec['name']}'s pinned sha1")
        img = center_crop_resize(Image.open(io.BytesIO(raw)).convert("RGB"), size)
        if pixel_sha1(img) != rec["rgb_sha1"]:
            raise DataError(f"{rec['name']}: rebuilt pixels differ from the pinned sha1 (Pillow version?)")
        path = root / "coco" / rec["split"] / f"{rec['name']}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        img.save(path, format="PNG")
        out.append(path)
    return out


def photo_paths(split: str, root: Path | None = None, *, verify: bool = False) -> list[Path]:
    """The rebuilt photos of ``split`` (``train`` or ``heldout``) in training order; ``verify`` re-checks pixels."""
    base = (Path(root) if root is not None else default_root()) / "coco" / split
    paths = []
    for rec in photo_records(split):
        path = base / f"{rec['name']}.png"
        if not path.exists():
            raise DataError(f"{path} is missing: run `python -m steeringframes.data photos` first")
        if verify:
            with Image.open(path) as im:
                if pixel_sha1(im) != rec["rgb_sha1"]:
                    raise DataError(f"{path}: pixels differ from the pinned sha1")
        paths.append(path)
    return paths


def load_photo(path: Path) -> Image.Image:
    """One photo as an RGB PIL image (448 x 448)."""
    with Image.open(path) as im:
        return im.convert("RGB")


# ----------------------------------------------------------------------------------------------- CLI

def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m steeringframes.data", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("instructions", "photos", "all"))
    ap.add_argument("--root", type=Path, default=None, help="data root (default $STEERINGFRAMES_DATA or ./data)")
    ap.add_argument("--cache", type=Path, default=None, help="download cache (default <root>/cache)")
    ap.add_argument("--parquet", type=Path, default=None, help="an already downloaded copy of the COCO shard")
    a = ap.parse_args(argv)
    if a.what in ("instructions", "all"):
        paths = build_instruction_splits(a.root, a.cache)
        print(f"instructions: {len(paths)} splits written and hash-checked")
    if a.what in ("photos", "all"):
        paths = build_coco_photos(a.root, a.cache, a.parquet)
        print(f"photos: {len(paths)} rebuilt and hash-checked")


if __name__ == "__main__":
    main()
