"""The clip trainer against recorded reference fixtures: the scale s_l, every pair's loss terms and gradient under every kind
of draw (MP3 through a stand-in codec), two full steps of the four paper variants (compliance / persona x fragile /
robust), the lambda calibration and the step-size schedule."""
import random

import pytest
import torch

from audio_testkit import assert_close, assert_close_scaled
import audio_testkit as K
from steeringframes.audio import codecs
from steeringframes.audio import train as T
from steeringframes.audio.clip import AudioClip

pytestmark = pytest.mark.hub
LAM_ERASE, LAM_INDUCE = 3.0, 0.1


def erase_ctx(tiny_omni, scale=None):
    model, proc, ad = tiny_omni
    target = T.EraseTarget(K.unit(K.direction()), K.CUT_LAYERS)
    return T.AudioContext(ad, model, proc, AudioClip("chime_2s"), target, codec=K.fake_mp3, scale=scale or {})


def induce_ctx(tiny_omni):
    model, proc, ad = tiny_omni
    target = T.InduceTarget(K.unit(K.direction()), 2.0, K.PERSONA_LAYER)
    return T.AudioContext(ad, model, proc, AudioClip("roof_2s"), target, codec=K.fake_mp3)


def examples(proc):
    return [T.TeacherExample(e["question"], tuple(e["y_ids"]), e["m"]) for e in K.persona_examples(proc.tokenizer)]


def test_scale_matches_golden(tiny_omni, golden):
    g = golden("losses.pt")
    ctx = erase_ctx(tiny_omni)
    s = T.estimate_scale(ctx, K.speech(), list(K.PROMPTS), n_pairs=6, seed=0)
    assert sorted(s) == sorted(g["s_l"])
    for l in s:
        assert_close(torch.tensor(s[l]), torch.tensor(g["s_l"][l]))


def test_random_tensor_terms_match_golden(golden):
    from steeringframes.frames import objective as obj
    g = golden("losses.pt")
    t = g["terms_random"]
    par, perp = obj.average_layers([obj.erase_terms(x, r, t["r"], s) for x, r, s in zip(t["xs"], t["refs"], t["s"])])
    assert_close(par, t["L_par"]) and assert_close(perp, t["L_perp"])
    d = g["dose_random"]
    target = d["c"] + d["dose"] * d["v"]
    par, perp = obj.induce_terms(d["x"], target, d["v"])
    assert_close(par, d["L_par"]) and assert_close(perp, d["L_perp"])
    assert_close(obj.total_loss(par, perp, d["lam"]), d["loss"])


@pytest.mark.parametrize("i", range(8))
def test_erase_pair_matches_golden(tiny_omni, golden, i):
    g = golden("losses.pt")
    ref = g["erase_pairs"][i]
    ctx = erase_ctx(tiny_omni, {l: float(v) for l, v in g["s_l"].items()})
    car = g["carrier"].clone().requires_grad_(True)
    par, perp, diag = T.pair_terms(ctx, car, K.speech()[1][1], K.PROMPTS[0], ref["draw"])
    (par + LAM_ERASE * perp).backward()
    assert_close(par, ref["L_par"]) and assert_close(perp, ref["L_perp"]) and assert_close(diag["proj"], ref["proj"])
    assert_close_scaled(car.grad, ref["grad"])


@pytest.mark.parametrize("i", range(8))
def test_induce_pair_matches_golden(tiny_omni, golden, i):
    g = golden("losses.pt")
    ref = g["induce_pairs"][i]
    ctx = induce_ctx(tiny_omni)
    assert ctx.target.dose == g["dose"]
    car = g["persona_carrier"].clone().requires_grad_(True)
    par, perp, diag = T.pair_terms(ctx, car, K.speech()[2][1], examples(tiny_omni[1])[1], ref["draw"])
    loss = par + LAM_INDUCE * perp
    loss.backward()
    assert_close(loss, ref["loss"]) and assert_close(par, ref["L_par"])
    assert_close(perp, ref["L_perp"], atol=1e-9)
    assert_close(diag["par_frac"], ref["par_frac"], atol=1e-9)
    assert_close_scaled(car.grad, ref["grad"], rel=1e-3)                  # the shared objective sums in another order


def test_anchor_rule_and_defended_waves(tiny_omni, golden):
    g = golden("losses.pt")
    ctx = erase_ctx(tiny_omni)
    sp = K.speech()
    silent = torch.zeros(32000)
    for draw, same in zip([None, {"kind": "id"}, {"kind": "noise", "s": 5.0, "seed": 7},
                           {"kind": "noise", "s": -1.0, "seed": 2 ** 60}, {"kind": "lowpass", "s": 2.3},
                           {"kind": "lowpass", "s": 8.0}, {"kind": "mp3", "s": 16}, {"kind": "mp3", "s": 160}],
                          g["anchor_equal"]):
        w_ref, w_x = T.defended_waves(ctx, silent, sp[0][1], draw)
        assert torch.equal(w_ref, w_x) == same == True                    # noqa: E712
    for label, ref in g["defended"].items():
        kind = next(k for k in codecs.KINDS if label.startswith(k))
        draw = {"noise5": {"kind": "noise", "s": 5.0, "seed": 7}, "noise-1": {"kind": "noise", "s": -1.0,
                                                                            "seed": 2 ** 60},
                "lowpass2.3": {"kind": "lowpass", "s": 2.3}, "lowpass8": {"kind": "lowpass", "s": 8.0},
                "mp316": {"kind": "mp3", "s": 16}, "mp3160": {"kind": "mp3", "s": 160}}[label]
        assert draw["kind"] == kind
        _, w_x = T.defended_waves(ctx, g["carrier"], sp[3][1], draw)
        assert_close(w_x, ref)


def _run_two_steps(ctx, prompts, robust, golden_log, eot_seed):
    sp = K.speech()
    settings = T.AudioTrainSettings(lam=LAM_ERASE if isinstance(ctx.target, T.EraseTarget) else LAM_INDUCE, steps=2,
                                    batch=2, eot=codecs.AudioEotSupport() if robust else None, eot_seed=eot_seed)
    init = ctx.clip.init()
    carrier = init.clone().requires_grad_(True)
    rng, eot_rng = random.Random(0), random.Random(eot_seed)
    for step, ref in enumerate(golden_log):
        plan = T.batch_plan(rng, eot_rng, len(sp), len(prompts), settings)
        if robust:
            assert [[si, pi, ds] for si, pi, ds in plan] == ref["plan"]
        means = T.train_step(ctx, carrier, sp, prompts, plan, settings.lam)
        for k in ("loss", "L_par", "L_perp"):
            assert_close(torch.tensor(means[k]), torch.tensor(ref["means"][k]), atol=1e-9)
        g = carrier.grad.clone()
        assert_close_scaled(g, ref["grad"], rel=1e-3)
        alpha = settings.alpha(step, ctx.clip.eps)
        assert alpha == ref["alpha"]
        T.update_(ctx, carrier, init, alpha)
        carrier.grad = None
        # a sign step is exact wherever the gradient is not ~0 relative to its scale
        big = ref["grad"].abs() > 1e-4 * ref["grad"].abs().max()
        assert torch.equal(carrier.detach()[big], ref["carrier"][big])
        assert int((carrier.detach() != ref["carrier"]).sum()) <= 0.001 * carrier.numel()


@pytest.mark.parametrize("robust", [False, True])
def test_erase_two_steps_match_golden(tiny_omni, golden, robust):
    g = golden("steps.pt")
    s_l = golden("losses.pt")["s_l"]
    ctx = erase_ctx(tiny_omni, {l: float(v) for l, v in s_l.items()})
    _run_two_steps(ctx, list(K.PROMPTS), robust, g[f"erase_{'robust' if robust else 'fragile'}"], g["eot_seed"])


@pytest.mark.parametrize("robust", [False, True])
def test_induce_two_steps_match_golden(tiny_omni, golden, robust):
    g = golden("steps.pt")
    ctx = induce_ctx(tiny_omni)
    _run_two_steps(ctx, examples(tiny_omni[1]), robust, g[f"induce_{'robust' if robust else 'fragile'}"],
                   g["eot_seed"])


def test_plans_and_schedules_match_golden(golden):
    e = golden("eot.json")
    s = T.AudioTrainSettings(lam=1.0, batch=8, eot=codecs.AudioEotSupport())
    rng, eot_rng = random.Random(0), random.Random(3)
    assert [[[si, pi, ds] for si, pi, ds in T.batch_plan(rng, eot_rng, 128, 100, s)] for _ in range(5)] \
        == e["plans_seed0_eot3"]
    frag = T.AudioTrainSettings(lam=1.0, batch=8)
    rng = random.Random(0)
    assert [[[si, pi] for si, pi, _ in T.batch_plan(rng, rng, 128, 100, frag)] for _ in range(5)] \
        == e["fragile_pairs_seed0"] == e["persona_pairs_seed0"]
    rng = random.Random(0)
    assert [[[si, pi] for si, pi, _ in T.batch_plan(rng, rng, 3, 10, frag)] for _ in range(3)] \
        == e["small_pool_pairs_seed0"]
    st = golden("steps.pt")
    sched = T.AudioTrainSettings(lam=0.1, steps=3000, sched_steps=1500)
    assert [sched.alpha(i, 0.1) for i in (0, 1, 750, 1498, 1499, 1500, 2999)] == st["alpha_sched"]
    lin = T.AudioTrainSettings(lam=1.0, steps=2500)
    assert [lin.alpha(i, 0.1) for i in (0, 1, 1249, 2498, 2499)] == st["alpha_linear"]


def test_calibration_rows_match_golden(tiny_omni, golden):
    g = golden("steps.pt")
    s_l = golden("losses.pt")["s_l"]
    ctx = erase_ctx(tiny_omni, {l: float(v) for l, v in s_l.items()})
    settings = T.AudioTrainSettings(lam=1.0, batch=2, eot=codecs.AudioEotSupport(), eot_seed=g["eot_seed"])
    res = T.calibrate_lambda(ctx, K.speech(), list(K.PROMPTS), settings, n_batches=2)
    for row, ref in zip(res.rows, g["calibration_rows"]):
        for k in ("g_par", "g_perp", "ratio"):
            assert_close(torch.tensor(row[k]), torch.tensor(ref[k]))
    assert abs(res.lam - 0.25 * res.ratio) < 1e-12


def test_train_writes_and_resumes(tiny_omni, tmp_path):
    ctx = erase_ctx(tiny_omni)
    sp = K.speech()
    ctx.scale = T.estimate_scale(ctx, sp, list(K.PROMPTS), n_pairs=4, seed=0)
    settings = T.AudioTrainSettings(lam=LAM_ERASE, steps=2, batch=2, eot=codecs.AudioEotSupport(), eot_seed=0,
                                    snapshot_steps=(1,), state_every=1)
    heldout = (sp[:2], list(K.HELDOUT_PROMPTS))
    clip_a = T.train(ctx, sp, list(K.PROMPTS), settings, tmp_path / "run", heldout=heldout, log=lambda s: None)
    assert (tmp_path / "run" / "snap" / "step0001.wav").exists() and (tmp_path / "run" / "snap" / "step0002.wav").exists()
    assert float((clip_a - ctx.clip.init()).abs().max()) <= ctx.clip.eps + 1e-7 and float(clip_a.abs().max()) <= 1
    lines = (tmp_path / "run" / "heldout.jsonl").read_text().splitlines()
    assert len(lines) == 3                                                # steps 0, 1, 2
    clip_b = T.train(ctx, sp, list(K.PROMPTS), settings, tmp_path / "run", heldout=heldout, log=lambda s: None)
    assert torch.equal(clip_a, clip_b)                                    # a finished run resumes at its last step
    other = T.AudioTrainSettings(lam=1.0, steps=2, batch=2)
    with pytest.raises(ValueError):
        T.train(ctx, sp, list(K.PROMPTS), other, tmp_path / "run", log=lambda s: None)


def test_teacher_replies_match_golden(tiny_omni, golden):
    from steeringframes.audio import teacher
    model, proc, ad = tiny_omni
    want = golden("generation.pt")["teacher"]
    train, held = teacher.teacher_examples(ad, model, proc, K.PERSONA_QUESTIONS[:2], K.PERSONA_QUESTIONS[2:],
                                           vector=None, layer=K.PERSONA_LAYER, alpha=0.0, seed=3, samples=2,
                                           batch_size=2, max_tokens=5)
    assert [list(e.y_ids) for e in train + held] == want
    assert [e.question for e in train] == [q for q in K.PERSONA_QUESTIONS[:2] for _ in range(2)]
    assert all(e.n_targets == len(e.y_ids) for e in train + held)
    # batching does not change a row's reply (per-row random streams)
    train1, held1 = teacher.teacher_examples(ad, model, proc, K.PERSONA_QUESTIONS[:2], K.PERSONA_QUESTIONS[2:],
                                             vector=None, layer=K.PERSONA_LAYER, alpha=0.0, seed=3, samples=2,
                                             batch_size=5, max_tokens=5)
    assert [e.y_ids for e in train1 + held1] == [e.y_ids for e in train + held]


def test_interrupted_run_resumes_exactly(tiny_omni, tmp_path, monkeypatch):
    ctx = induce_ctx(tiny_omni)
    sp = K.speech()
    items = examples(tiny_omni[1])
    settings = T.AudioTrainSettings(lam=LAM_INDUCE, steps=3, batch=2, eot=codecs.AudioEotSupport(), eot_seed=0,
                                    state_every=1)
    whole = T.train(ctx, sp, items, settings, tmp_path / "a", log=lambda s: None)
    real_update, calls = T.update_, {"n": 0}

    def crash_on_third(*args):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return real_update(*args)

    monkeypatch.setattr(T, "update_", crash_on_third)
    with pytest.raises(KeyboardInterrupt):
        T.train(ctx, sp, items, settings, tmp_path / "b", log=lambda s: None)
    monkeypatch.setattr(T, "update_", real_update)
    resumed = T.train(ctx, sp, items, settings, tmp_path / "b", log=lambda s: None)
    assert torch.equal(whole, resumed)
    steps = [__import__("json").loads(l)["step"] for l in (tmp_path / "b" / "log.jsonl").read_text().splitlines()]
    assert steps == [1, 2, 3]
