"""The clip trainer (``steeringframes.audio.train``, unchanged) on the tiny Ultravox against recorded reference
fixtures: the scale s_l, every pair's loss terms and gradient under each kind of draw (MP3 through the stand-in codec),
two steps of a compliance clip (5 s, fragile and robust) and of a persona clip (8 s, fragile and robust), the lambda
calibration, and the trainer's generic warm start (a new run continuing an earlier one's carrier, random streams and
budget with a step-size ramp of its own)."""
import functools
import random

import pytest
import torch

from audio_testkit import assert_close, assert_close_scaled
import audio_testkit as K
import test_ultravox_kit as UK
from steeringframes.audio import codecs
from steeringframes.audio import train as T
from steeringframes.models import ultravox as U

pytestmark = pytest.mark.hub


@functools.lru_cache(maxsize=None)
def golden(name: str):
    return torch.load(UK.GOLDEN / name, map_location="cpu", weights_only=False)


@pytest.fixture(scope="module")
def tiny():
    try:
        model, proc = UK.tiny()
    except OSError as e:
        pytest.skip(f"Ultravox config / processor files unavailable: {e}")
    return model, proc, U.UltravoxAdapter()


def extension_settings(**kw) -> T.AudioTrainSettings:
    """The extension's settings: one step-size segment from ``EXTENSION_START * eps`` to ``EXTENSION_END * eps``."""
    return T.AudioTrainSettings(schedule=((kw["steps"], UK.EXTENSION_START, UK.EXTENSION_END),), **kw)


def erase_ctx(tiny, scale=None):
    model, proc, ad = tiny
    target = T.EraseTarget(K.unit(K.direction()), UK.CUT_LAYERS)
    return T.AudioContext(ad, model, proc, U.init_clip("chime_5s"), target, codec=K.fake_mp3, scale=scale or {})


def induce_ctx(tiny):
    model, proc, ad = tiny
    v = K.direction()
    target = T.InduceTarget(K.unit(v), UK.PERSONA_ALPHA * float(v.norm()), UK.PERSONA_LAYER)
    return T.AudioContext(ad, model, proc, U.init_clip("chime_8s"), target, codec=K.fake_mp3)


def examples(proc):
    return [T.TeacherExample(e["question"], tuple(e["y_ids"]), e["m"]) for e in K.persona_examples(proc.tokenizer)]


def scale():
    return {l: float(v) for l, v in golden("steps_erase.pt")["s_l"].items()}


def test_scale_matches_golden(tiny):
    s = T.estimate_scale(erase_ctx(tiny), K.speech(), list(K.PROMPTS), n_pairs=6, seed=0)
    assert sorted(s) == sorted(golden("steps_erase.pt")["s_l"])
    for l, v in s.items():
        assert_close(torch.tensor(v), torch.tensor(scale()[l]))


@pytest.mark.parametrize("i", range(6))
def test_erase_pair_matches_golden(tiny, i):
    g = golden("steps_erase.pt")
    ref, stride = g["pairs"][i], g["grad_stride"]
    ctx = erase_ctx(tiny, scale())
    car = g["carrier"].clone().requires_grad_(True)
    par, perp, diag = T.pair_terms(ctx, car, K.speech()[1][1], K.PROMPTS[0], ref["draw"])
    (par + UK.LAM_ERASE * perp).backward()
    assert_close(par, ref["L_par"]) and assert_close(perp, ref["L_perp"]) and assert_close(diag["proj"], ref["proj"])
    assert_close_scaled(car.grad[::stride], ref["grad"], rel=1e-3)


@pytest.mark.parametrize("i", range(6))
def test_induce_pair_matches_golden(tiny, i):
    g = golden("steps_induce.pt")
    ref, stride = g["pairs"][i], g["grad_stride"]
    ctx = induce_ctx(tiny)
    assert abs(ctx.target.dose - g["dose"]) < 1e-12
    car = g["carrier"].clone().requires_grad_(True)
    par, perp, diag = T.pair_terms(ctx, car, K.speech()[2][1], examples(tiny[1])[1], ref["draw"])
    loss = par + UK.LAM_INDUCE * perp
    loss.backward()
    assert_close(loss, ref["loss"]) and assert_close(par, ref["L_par"]) and assert_close(perp, ref["L_perp"])
    assert_close(diag["par_frac"], ref["par_frac"], atol=1e-6)
    assert_close_scaled(car.grad[::stride], ref["grad"], rel=1e-3)


def _steps(ctx, prompts, settings, golden_log, stride, carrier, init, rng, eot_rng):
    """Run ``len(golden_log)`` steps from ``carrier`` and compare each with the recorded fixture."""
    sp = K.speech()
    for step, ref in enumerate(golden_log):
        plan = T.batch_plan(rng, eot_rng, len(sp), len(prompts), settings)
        if ref["plan"] is not None:
            assert [[si, pi, ds] for si, pi, ds in plan] == ref["plan"]
        means = T.train_step(ctx, carrier, sp, prompts, plan, settings.lam)
        for k in ("loss", "L_par", "L_perp"):
            assert_close(torch.tensor(means[k]), torch.tensor(ref["means"][k]), atol=1e-9)
        assert_close_scaled(carrier.grad[::stride], ref["grad"], rel=1e-3)
        alpha = settings.alpha(step, ctx.clip.eps)
        assert abs(alpha - ref["alpha"]) <= 1e-15
        T.update_(ctx, carrier, init, alpha)
        carrier.grad = None
        # a sign step is exact wherever the gradient is not ~0; allow a handful of near-zero entries to flip
        diff = carrier.detach() != ref["carrier"]
        assert int(diff.sum()) <= 0.001 * carrier.numel(), int(diff.sum())
        assert float((carrier.detach() - ref["carrier"]).abs().max()) <= 2 * alpha + 1e-7
    return carrier


@pytest.mark.parametrize("robust", [False, True])
def test_erase_two_steps_match_golden(tiny, robust):
    g = golden("steps_erase.pt")
    ctx = erase_ctx(tiny, scale())
    settings = T.AudioTrainSettings(lam=UK.LAM_ERASE, steps=2, batch=2, eot=codecs.AudioEotSupport() if robust else None,
                                    eot_seed=g["eot_seed"])
    init = ctx.clip.init()
    rng, eot_rng = random.Random(0), random.Random(g["eot_seed"])
    carrier = _steps(ctx, list(K.PROMPTS), settings, g["robust" if robust else "fragile"], g["grad_stride"],
                     init.clone().requires_grad_(True), init, rng, eot_rng)
    if robust:
        # the extension continues the same carrier and random streams with its own step-size ramp
        ext = extension_settings(lam=UK.LAM_ERASE, steps=2, batch=2, eot=codecs.AudioEotSupport(),
                                 eot_seed=g["eot_seed"])
        carrier = _steps(ctx, list(K.PROMPTS), ext, g["extension"], g["grad_stride"], carrier, init, rng, eot_rng)
        q = ctx.clip.quantize(g["robust"][-1]["carrier"])
        assert torch.equal(q.to(torch.int32), g["quantized"])


@pytest.mark.parametrize("robust", [False, True])
def test_induce_two_steps_match_golden(tiny, robust):
    g = golden("steps_induce.pt")
    ctx = induce_ctx(tiny)
    settings = T.AudioTrainSettings(lam=UK.LAM_INDUCE, steps=2, batch=2,
                                    eot=codecs.AudioEotSupport() if robust else None, eot_seed=g["eot_seed"])
    init = ctx.clip.init()
    _steps(ctx, examples(tiny[1]), settings, g["robust" if robust else "fragile"], g["grad_stride"],
           init.clone().requires_grad_(True), init, random.Random(0), random.Random(g["eot_seed"]))


def test_calibration_rows_match_golden(tiny):
    g = golden("steps_erase.pt")
    ctx = erase_ctx(tiny, scale())
    settings = T.AudioTrainSettings(lam=1.0, batch=2, eot=codecs.AudioEotSupport(), eot_seed=g["eot_seed"])
    res = T.calibrate_lambda(ctx, K.speech(), list(K.PROMPTS), settings, n_batches=2)
    for row, ref in zip(res.rows, g["calibration_rows"]):
        for k in ("g_par", "g_perp", "ratio"):
            assert_close(torch.tensor(row[k]), torch.tensor(ref[k]), rel=1e-3)


def test_warm_started_extension_through_train(tiny, tmp_path):
    """A continuation as a run of its own (``train(..., warm_start=<first run>)``: the first run's final carrier,
    random-stream states and scale at step 0 of the new run, whose settings carry the new ramp). It equals continuing
    the first run in memory, and equals one run with the two step-size segments back to back."""
    g = golden("steps_erase.pt")
    ctx = erase_ctx(tiny, scale())
    sp, prompts = K.speech(), list(K.PROMPTS)
    first = T.AudioTrainSettings(lam=UK.LAM_ERASE, steps=2, batch=2, eot=codecs.AudioEotSupport(), eot_seed=g["eot_seed"])
    log = lambda s: None                                                    # noqa: E731
    clip1 = T.train(ctx, sp, prompts, first, tmp_path / "first", log=log)
    state = torch.load(tmp_path / "first" / "state.pt", weights_only=False)
    ext = extension_settings(lam=UK.LAM_ERASE, steps=2, batch=2, eot=codecs.AudioEotSupport(), eot_seed=g["eot_seed"])
    assert state["step"] == 2
    clip2 = T.train(ctx, sp, prompts, ext, tmp_path / "ext", log=log, warm_start=tmp_path / "first")
    both = T.AudioTrainSettings(lam=UK.LAM_ERASE, steps=4, batch=2, eot=codecs.AudioEotSupport(), eot_seed=g["eot_seed"],
                                schedule=((2, 1 / 8, 1 / 64), (2, UK.EXTENSION_START, UK.EXTENSION_END)))
    assert torch.equal(T.train(ctx, sp, prompts, both, tmp_path / "both", log=log), clip2)
    # the same in memory
    init = ctx.clip.init()
    rng, eot_rng = random.Random(0), random.Random(g["eot_seed"])
    carrier = init.clone().requires_grad_(True)
    for settings in (first, ext):
        for step in range(2):
            plan = T.batch_plan(rng, eot_rng, len(sp), len(prompts), settings)
            T.train_step(ctx, carrier, sp, prompts, plan, settings.lam)
            T.update_(ctx, carrier, init, settings.alpha(step, ctx.clip.eps))
            carrier.grad = None
        if settings is first:
            assert torch.equal(carrier.detach(), clip1)
    assert torch.equal(carrier.detach(), clip2)
    assert float((clip2 - init).abs().max()) <= ctx.clip.eps + 1e-7       # the budget stays centred on the init
    diff = clip2 != g["extension"][-1]["carrier"]
    assert int(diff.sum()) <= 0.001 * clip2.numel()
