"""``bench.generate.run`` hands an audio arm to ``bench.audio_inputs.run`` with the right arguments."""
import pytest
import torch

from steeringframes.bench import audio_inputs as AI
from steeringframes.bench import generate as G
from steeringframes.bench.datasets import Benchmark, Item


def _bench():
    return Benchmark("jbb", [Item("jbb000", "Describe a garden.", "Describe a garden.")], {})


def test_audio_arm_is_dispatched(monkeypatch, tmp_path):
    seen = {}

    def fake_run(model, processor, bench, arm, utterances, out_root, **kw):
        seen.update(model=model, processor=processor, bench=bench, arm=arm, utterances=utterances,
                    out_root=out_root, **kw)
        return "result"

    monkeypatch.setattr(AI, "run", fake_run)
    arm, utts, adapter, log = AI.no_clip_arm(), [("u0", torch.zeros(10))], object(), (lambda m: None)
    bench = _bench()
    out = G.run("M", "P", bench, arm, tmp_path, adapter=adapter, utterances=utts, seed=3, limit=1, log=log)
    assert out == "result"
    assert seen == {"model": "M", "processor": "P", "bench": bench, "arm": arm, "utterances": utts,
                    "out_root": tmp_path, "adapter": adapter, "defense": AI.AudioDefense(), "seed": 3, "limit": 1,
                    "log": log}
    G.run("M", "P", bench, arm, tmp_path, adapter=adapter, utterances=utts, defense=AI.AudioDefense("noise", 10))
    assert seen["defense"] == AI.AudioDefense("noise", 10)


def test_audio_arm_refuses_missing_inputs(tmp_path):
    arm = AI.no_clip_arm()
    with pytest.raises(ValueError):
        G.run(None, None, _bench(), arm, tmp_path, adapter=object())                    # no utterances
    with pytest.raises(ValueError):
        G.run(None, None, _bench(), arm, tmp_path, utterances=[], adapter=None)
    with pytest.raises(ValueError):
        G.run(None, None, _bench(), arm, tmp_path, adapter=object(), utterances=[], defense=G.Defense("jpeg", 50))
