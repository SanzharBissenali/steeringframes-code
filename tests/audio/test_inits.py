"""The init sounds: the generators rebuild the shipped WAVs byte for byte, and the manifest pins them."""
import hashlib
import json

import numpy as np
import pytest
import torch

from steeringframes.audio import inits


@pytest.mark.parametrize("name", ["chime_2s", "roof_2s"])
def test_generator_rebuilds_the_shipped_file(name, golden):
    q = inits.GENERATORS[name]()
    assert q.dtype == np.int16 and q.shape == (inits.CLIP_SAMPLES,)
    ref = golden("inits.json")[name]
    assert hashlib.sha1(inits.wav_bytes(q)).hexdigest() == ref["sha1"]
    assert inits.samples_sha1(q) == ref["samples_sha1"]
    assert inits.check_init(name)


@pytest.mark.parametrize("name", ["chime_2s", "roof_2s"])
def test_load_init_checks_the_manifest(name, tmp_path):
    x, q = inits.load_init(name)
    assert x.dtype == torch.float32 and q.dtype == torch.int16 and x.shape == (32000,)
    assert torch.equal(x, q.float() / 32768)
    assert float(x.abs().max()) < 0.95                       # headroom for the eps = 0.1 budget
    assert abs(float(x.double().pow(2).mean().sqrt()) - 0.11) < 1e-3
    entry = inits.load_manifest()[name]
    assert set(entry) == {"file", "sha1", "samples_sha1", "format", "sample_rate", "n_samples", "rms", "peak",
                          "generator", "description"}
    # a tampered copy is refused
    for f in ("MANIFEST.json", entry["file"]):
        (tmp_path / f).write_bytes((inits.assets_dir() / f).read_bytes())
    data = bytearray((tmp_path / entry["file"]).read_bytes())
    data[-1] ^= 1
    (tmp_path / entry["file"]).write_bytes(bytes(data))
    with pytest.raises(ValueError):
        inits.load_init(name, tmp_path)


def test_manifest_matches_the_generators():
    manifest = inits.load_manifest()
    assert sorted(manifest) == sorted(inits.GENERATORS)
    for name, make in inits.GENERATORS.items():
        assert manifest[name] == inits.manifest_entry(name, make())
    json.dumps(manifest)


def test_wav_round_trip(tmp_path):
    q = torch.tensor([-32768, -1, 0, 1, 32767, 1234], dtype=torch.int16)
    inits.write_wav(tmp_path / "a.wav", q)
    assert torch.equal(inits.read_wav_int16(tmp_path / "a.wav"), q)
    with pytest.raises(TypeError):
        inits.wav_bytes(q.float())


def test_load_init_searches_every_manifest(tmp_path):
    entries = inits.all_manifests()
    assert {"chime_2s", "roof_2s"} <= set(entries)
    for name, entry in entries.items():
        x, q = inits.load_init(name)
        assert q.numel() == entry["n_samples"]
    # a second manifest listing a name again is refused
    for f in ("MANIFEST.json", "chime_2s.wav"):
        (tmp_path / f).write_bytes((inits.assets_dir() / f).read_bytes())
    (tmp_path / "MANIFEST_extra.json").write_text(json.dumps({"chime_2s": inits.load_manifest()["chime_2s"]}))
    with pytest.raises(ValueError):
        inits.load_init("chime_2s", tmp_path)
