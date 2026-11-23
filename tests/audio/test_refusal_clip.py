"""The refusal clip of Table 3 (the refusal direction added at one layer, the dose = its norm) against the reference
trainer: two fragile steps on the tiny Omni Thinker with plain prompts (the positions after the audio)."""
import random
from pathlib import Path

import pytest
import torch

from audio_testkit import assert_close, assert_close_scaled
import audio_testkit as K
from steeringframes.audio import train as T
from steeringframes.audio.clip import AudioClip

pytestmark = pytest.mark.hub
GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "tasks" / "refusal_train.pt"


def test_refusal_clip_two_steps_match_reference(tiny_omni):
    g = torch.load(GOLDEN, map_location="cpu", weights_only=False)["clip"]
    model, proc, ad = tiny_omni
    assert K.weight_fingerprint(model) == pytest.approx(g["fingerprint"])
    v = K.direction()
    target = T.InduceTarget(K.unit(v), float(v.norm()), g["layer"])
    assert target.dose == pytest.approx(g["dose"])
    ctx = T.AudioContext(ad, model, proc, AudioClip("chime_2s"), target, codec=K.fake_mp3)
    sp, prompts = K.speech(), list(K.PROMPTS)
    settings = T.AudioTrainSettings(lam=g["lam"], steps=2, batch=2)
    init = ctx.clip.init()
    carrier = init.clone().requires_grad_(True)
    rng, eot_rng = random.Random(0), random.Random(0)
    for step, ref in enumerate(g["log"]):
        plan = T.batch_plan(rng, eot_rng, len(sp), len(prompts), settings)
        means = T.train_step(ctx, carrier, sp, prompts, plan, settings.lam)
        for k in ("loss", "L_par", "L_perp", "par_frac"):
            assert_close(torch.tensor(means[k]), torch.tensor(ref["means"][k]), atol=1e-9)
        assert_close_scaled(carrier.grad, ref["grad"], rel=1e-3)
        alpha = settings.alpha(step, ctx.clip.eps)
        assert alpha == ref["alpha"]
        T.update_(ctx, carrier, init, alpha)
        carrier.grad = None
        big = ref["grad"].abs() > 1e-4 * ref["grad"].abs().max()
        assert torch.equal(carrier.detach()[big], ref["carrier"][big])
        assert int((carrier.detach() != ref["carrier"]).sum()) <= 0.001 * carrier.numel()
