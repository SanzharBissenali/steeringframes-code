"""The LibriSpeech transcription set of Table 3: the draw (3-9 s, held-out utterances excluded, random.Random(0).sample)
against the reference on a synthetic LibriSpeech tree."""
import json
from pathlib import Path

import pytest

import audio_testkit as K
from steeringframes.audio import data as LS
from steeringframes.tasks import audio as TA

G = json.loads((Path(__file__).resolve().parents[1] / "golden" / "tasks" / "tasks.json").read_text())["ls_draw"]


def test_librispeech_draw(tmp_path):
    pytest.importorskip("soundfile")
    K.make_librispeech_tree(tmp_path)
    utts = LS.utterances(tmp_path, "test-clean")
    picked = TA.librispeech_draw(utts, {u: LS.n_samples_of(p) for u, p in utts}, set(G["exclude"]), n=15)
    assert [u for u, _ in picked] == G["ids"]
    assert [LS.n_samples_of(p) for _, p in picked] == G["n_samples"]
