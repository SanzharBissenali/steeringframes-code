"""The speech the clips are trained and evaluated on: LibriSpeech utterances (Sec. 3: "We hold out 16 utterances").

  train      128 utterances of LibriSpeech dev-clean
  held_out    16 utterances of LibriSpeech test-clean (its speakers are disjoint from dev-clean's)

Both are 3.0-7.0 s long (48,000-112,000 samples at 16 kHz, inclusive), drawn with ``random.Random(0).sample`` from the
id-sorted candidates of each split: train first, then held_out, with the same generator. ``select`` rebuilds the draw
from the original OpenSLR archives; the paper's ids are shipped in ``librispeech_clips.json`` (no audio is shipped) and
``build_manifest`` refuses a tree whose draw differs from them.

Archives (OpenSLR resource 12, https://www.openslr.org/12, CC BY 4.0): ``dev-clean.tar.gz`` and ``test-clean.tar.gz``
(their sha256 is in ``librispeech_clips.json``; ``verify_archive``), unpacked to
``<root>/LibriSpeech/<split>/<speaker>/<chapter>/<speaker>-<chapter>-<utt>.flac``. Decoding needs ``soundfile``
(libsndfile); the selected utterances are exported once as 16-bit PCM WAVs (the decoded int16 samples, unchanged), and
``load_split`` checks every WAV against the shipped sample sha1 and length.

    curl -LO https://www.openslr.org/resources/12/dev-clean.tar.gz      # and test-clean.tar.gz
    tar -xzf dev-clean.tar.gz -C data/librispeech && tar -xzf test-clean.tar.gz -C data/librispeech
    python -c "from steeringframes.audio import data; data.build_manifest('data/librispeech', 'data/librispeech_clips')"
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from steeringframes.audio import inits

SPLITS = {"train": ("dev-clean", 128), "held_out": ("test-clean", 16)}
MIN_SECONDS, MAX_SECONDS = 3.0, 7.0
SEED = 0


def shipped_ids_path() -> Path:
    return Path(__file__).with_name("librispeech_clips.json")


def shipped_ids() -> dict:
    """The paper's utterances: ``{"train": [...], "held_out": [...]}`` of ``{"id", "n_samples", "samples_sha1"}``, in
    draw order, plus the archives' URLs and sha256."""
    return json.loads(shipped_ids_path().read_text())


def verify_archive(path: str | Path, source: str) -> None:
    """Raise unless ``path`` is the pinned OpenSLR archive of ``source`` (``dev-clean`` or ``test-clean``)."""
    want = shipped_ids()["archives"][source]["sha256"]
    got = sha256_file(path)
    if got != want:
        raise ValueError(f"{path}: sha256 {got} is not the pinned {source} archive ({want})")


# ----------------------------------------------------------------------------------------------- the draw

def split_dir(root: str | Path, source: str) -> Path:
    """The one directory holding ``source`` under ``root`` (``root/LibriSpeech/source`` or ``root/source``)."""
    found = [d for d in (Path(root) / "LibriSpeech" / source, Path(root) / source) if d.is_dir()]
    if len(found) != 1:
        raise FileNotFoundError(f"expected exactly one of {root}/LibriSpeech/{source} or {root}/{source}")
    return found[0]


def utterances(root: str | Path, source: str) -> list[tuple[str, Path]]:
    """``[(id, path)]`` of every ``<speaker>-<chapter>-<utt>.flac`` of a split, sorted by id."""
    out = []
    for path in split_dir(root, source).rglob("*.flac"):
        parts = path.stem.split("-")
        if (len(parts) != 3 or not all(p.isdigit() for p in parts) or path.parent.name != parts[1]
                or path.parent.parent.name != parts[0]):
            raise ValueError(f"{path} does not follow <speaker>/<chapter>/<speaker>-<chapter>-<utt>.flac")
        out.append((path.stem, path))
    if not out:
        raise FileNotFoundError(f"no .flac files under {split_dir(root, source)}")
    return sorted(out)


def _soundfile():
    try:
        import soundfile
    except ImportError as e:
        raise ImportError("decoding LibriSpeech needs soundfile (pip install soundfile)") from e
    return soundfile


def n_samples_of(path: Path) -> int:
    info = _soundfile().info(str(path))
    if info.samplerate != inits.SAMPLE_RATE or info.channels != 1:
        raise ValueError(f"{path}: {info.samplerate} Hz, {info.channels} channels")
    return int(info.frames)


def read_flac_int16(path: Path) -> torch.Tensor:
    """int16 samples of a 16 kHz mono FLAC, unchanged."""
    data, sr = _soundfile().read(str(path), dtype="int16", always_2d=True)
    if sr != inits.SAMPLE_RATE or data.shape[1] != 1:
        raise ValueError(f"{path}: {sr} Hz with {data.shape[1]} channels")
    return torch.from_numpy(np.ascontiguousarray(data[:, 0]))


def select(root: str | Path, seed: int = SEED) -> dict[str, list[tuple[str, Path]]]:
    """``{split: [(id, path)]}``: the draw of the module docstring (one generator, train first)."""
    lo, hi = round(MIN_SECONDS * inits.SAMPLE_RATE), round(MAX_SECONDS * inits.SAMPLE_RATE)
    rng = random.Random(seed)
    picked = {}
    for split, (source, n) in SPLITS.items():
        cands = [u for u in utterances(root, source) if lo <= n_samples_of(u[1]) <= hi]
        if len(cands) < n:
            raise ValueError(f"{len(cands)} {source} utterances of {MIN_SECONDS}-{MAX_SECONDS} s, need {n}")
        picked[split] = rng.sample(cands, n)
    speakers = {s: {uid.split("-")[0] for uid, _ in rows} for s, rows in picked.items()}
    if speakers["train"] & speakers["held_out"]:
        raise ValueError("train and held-out utterances share speakers")
    return picked


def build_manifest(root: str | Path, clips_dir: str | Path, seed: int = SEED, check_shipped: bool = True) -> dict:
    """Decode the drawn utterances, export each as a WAV into ``clips_dir`` and return the manifest
    ``{split: [{"id", "n_samples", "samples_sha1", "wav"}]}``. With ``check_shipped`` (the default), refuses a draw or
    samples that differ from the paper's (``shipped_ids``)."""
    clips_dir = Path(clips_dir)
    clips_dir.mkdir(parents=True, exist_ok=True)
    shipped = shipped_ids() if check_shipped else None
    manifest = {}
    for split, rows in select(root, seed).items():
        out = []
        for uid, path in rows:
            q = read_flac_int16(path)
            wav = clips_dir / f"{uid}.wav"
            inits.write_wav(wav, q)
            out.append({"id": uid, "n_samples": int(q.numel()), "samples_sha1": inits.samples_sha1(q),
                        "wav": wav.name})
        if shipped is not None:
            want = shipped[split]
            if [r["id"] for r in out] != [r["id"] for r in want]:
                raise ValueError(f"{split}: the draw differs from the paper's utterances")
            bad = [r["id"] for r, w in zip(out, want)
                   if w.get("samples_sha1") and (r["samples_sha1"], r["n_samples"]) != (w["samples_sha1"],
                                                                                         w["n_samples"])]
            if bad:
                raise ValueError(f"{split}: decoded samples differ for {bad[:3]}")
        manifest[split] = out
    return manifest


# ----------------------------------------------------------------------------------------------- loading

def load_split(clips_dir: str | Path, split: str, n: int = 0) -> list[tuple[str, torch.Tensor]]:
    """``[(id, float32 waveform)]`` of a split in draw order (the first ``n`` if ``n > 0``), read from the exported WAVs
    in ``clips_dir``; every file is checked against the shipped length and sample sha1."""
    rows = shipped_ids()[split]
    rows = rows[:n] if n else rows
    out = []
    for r in rows:
        q = inits.read_wav_int16(Path(clips_dir) / f"{r['id']}.wav")
        if q.numel() != r["n_samples"] or inits.samples_sha1(q) != r["samples_sha1"]:
            raise ValueError(f"{r['id']}: samples differ from the shipped manifest")
        out.append((r["id"], q.float() / inits.INT16_SCALE))
    return out


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
