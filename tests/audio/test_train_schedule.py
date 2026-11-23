"""The clip trainer's step-size segments and early stop on the tiny Omni: a one-segment schedule is the paper's ramp
bit for bit, and a run stopped early and resumed equals one uninterrupted run."""
import json

import pytest
import torch

import audio_testkit as K
from steeringframes.audio import train as T
from steeringframes.audio.clip import AudioClip
from steeringframes.frames import pgd

pytestmark = pytest.mark.hub


def induce_ctx(tiny_omni):
    model, proc, ad = tiny_omni
    target = T.InduceTarget(K.unit(K.direction()), 2.0, K.PERSONA_LAYER)
    return T.AudioContext(ad, model, proc, AudioClip("roof_2s"), target, codec=K.fake_mp3)


def examples(proc):
    return [T.TeacherExample(e["question"], tuple(e["y_ids"]), e["m"]) for e in K.persona_examples(proc.tokenizer)]


@pytest.mark.parametrize("steps", [1, 1500, 2500, 3000])
def test_one_segment_alpha_is_the_default_ramp(steps):
    plain = T.AudioTrainSettings(lam=0.1, steps=steps)
    seg = T.AudioTrainSettings(lam=0.1, steps=steps, schedule=((steps, 0.125, 0.015625),))
    for k in sorted({0, 1, steps // 2, steps - 1} & set(range(steps))):
        assert seg.alpha(k, 0.1) == plain.alpha(k, 0.1) == pgd.step_size(k, steps, 0.1)
    assert "schedule" not in plain.as_dict() and seg.as_dict()["schedule"] == [[steps, 0.125, 0.015625]]
    with pytest.raises(ValueError):
        T.AudioTrainSettings(lam=0.1, steps=4, sched_steps=2, schedule=((4, 0.125, 0.015625),))
    with pytest.raises(ValueError):
        T.AudioTrainSettings(lam=0.1, steps=4, schedule=((3, 0.125, 0.015625),))


def test_stop_and_resume_equals_one_run(tiny_omni, tmp_path):
    ctx, ex = induce_ctx(tiny_omni), examples(tiny_omni[1])
    sp = K.speech()
    s = T.AudioTrainSettings(lam=0.1, steps=3, batch=2, schedule=((2, 0.125, 0.015625), (1, 0.039, 0.015625)),
                             state_every=10)
    full = T.train(ctx, sp, ex, s, tmp_path / "a", log=lambda m: None)
    part = T.train(ctx, sp, ex, s, tmp_path / "b", log=lambda m: None, stop_at=2)
    assert torch.load(tmp_path / "b" / "state.pt", weights_only=False)["step"] == 2
    assert (tmp_path / "b" / "snap" / "step0002.wav").exists()
    rest = T.train(ctx, sp, ex, s, tmp_path / "b", log=lambda m: None)
    assert torch.equal(full, rest) and not torch.equal(part, rest)
    rows = [json.loads(x) for x in (tmp_path / "b" / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [1, 2, 3] and rows[2]["alpha"] == 0.0039
