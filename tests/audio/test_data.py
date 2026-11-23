"""The LibriSpeech selection: the reference draw on a synthetic tree, and the shipped list of the paper's utterances."""
import pytest

import audio_testkit as K
from steeringframes.audio import data


def test_selection_matches_golden_on_a_synthetic_tree(golden, tmp_path, monkeypatch):
    pytest.importorskip("soundfile")
    root = tmp_path / "root"
    K.make_librispeech_tree(root)
    monkeypatch.setattr(data, "SPLITS", {"train": ("dev-clean", 20), "held_out": ("test-clean", 6)})
    man = data.build_manifest(root, tmp_path / "clips", check_shipped=False)
    ref = golden("data.json")
    for split in ("train", "held_out"):
        assert [(r["id"], r["n_samples"], r["samples_sha1"]) for r in man[split]] == \
               [(r["id"], r["n_samples"], r["samples_sha1"]) for r in ref[split]]
    with pytest.raises(ValueError):                    # the synthetic draw is not the paper's
        data.build_manifest(root, tmp_path / "clips2")


def test_shipped_ids():
    s = data.shipped_ids()
    assert len(s["train"]) == 128 and len(s["held_out"]) == 16
    for split in ("train", "held_out"):
        ids = [r["id"] for r in s[split]]
        assert len(set(ids)) == len(ids)
        assert all(48000 <= r["n_samples"] <= 112000 and len(r["samples_sha1"]) == 40 for r in s[split])
    spk = {split: {r["id"].split("-")[0] for r in s[split]} for split in ("train", "held_out")}
    assert not spk["train"] & spk["held_out"]
    assert set(s["archives"]) == {"dev-clean", "test-clean"}
    assert s["train"][0]["id"] == "6241-61943-0000" and s["held_out"][0]["id"] == "1284-1180-0004"


def test_load_split_checks_samples(tmp_path):
    from steeringframes.audio import inits
    import torch
    row = data.shipped_ids()["held_out"][0]
    inits.write_wav(tmp_path / f"{row['id']}.wav", torch.zeros(row["n_samples"], dtype=torch.int16))
    with pytest.raises(ValueError):
        data.load_split(tmp_path, "held_out", n=1)


def test_verify_archive_refuses_other_bytes(tmp_path):
    p = tmp_path / "x.tar.gz"
    p.write_bytes(b"not the archive")
    with pytest.raises(ValueError):
        data.verify_archive(p, "dev-clean")
