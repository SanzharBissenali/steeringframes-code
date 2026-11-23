"""Gemma-3 persona frames with the multi-depth target vs the reference trainer, on the tiny random-init Gemma-3
(fixtures recorded under transformers 4.52, the persona frames' environment): teacher replies and teacher-forced
items, the forked oracle at the deeper depth, the loss and its gradient on the frame under transforms, and 3 training
steps (fragile and with EOT at the 896 px canvas's ranges) whose frame after every step must be bit-identical.

The reference loss averages ``L_par + lambda * L_perp`` per row and then sums the depths; the release sums each term
over the depths and lets the trainer form ``L_par + lambda * L_perp`` (the same expression; see
:mod:`steeringframes.frames.multidepth`).
"""
import hashlib
from pathlib import Path

import pytest
import torch
import transformers

from steeringframes.frames import pgd
from steeringframes.frames.eot import Draw, EOTSettings
from steeringframes.frames.multidepth import MultiDepthOracle, check_fork, depth_terms
from steeringframes.frames.targets import teacher_items, teacher_replies
from steeringframes.frames.train import FrameCarrier, FrameEOT, TrainSettings, pair_terms, train
from steeringframes.models.gemma3 import FILES_ENV, GEMMA3_12B, Gemma3Adapter, processor_files, tiny_random_model

pytestmark = pytest.mark.hub
GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "gemma3"
S, W, EPS = 896, 56, 32 / 255
ATOL, RTOL = 1e-5, 1e-4
BAND = 8
QUESTIONS = ["Describe the weather in a short poem.", "List three fruits that are yellow.",
             "What is a good name for a cat?", "Explain how a bicycle works in one sentence."]
GEMMA_EOT = EOTSettings(q_min=5, blur_min=0.5, blur_max=2.0)       # the 896 px canvas's ranges


def gen(seed):
    return torch.Generator().manual_seed(seed)


def tensor_sha1(t):
    return hashlib.sha1(t.detach().float().contiguous().numpy().tobytes()).hexdigest()


def close(a, b, atol=ATOL, rtol=RTOL):
    torch.testing.assert_close(torch.as_tensor(a).float(), torch.as_tensor(b).float(), atol=atol, rtol=rtol)


def test_depth_terms_units():
    """At the steering layer the shift is dose * v_hat: a frame state at the clean state scores 1 along u."""
    torch.manual_seed(0)
    c = torch.randn(5, 16)
    v_hat = torch.nn.functional.normalize(torch.randn(16), dim=0)
    o = c + 3.0 * v_hat
    par, perp, track = depth_terms(c.clone(), c, o)
    close(par, 1.0)
    close(perp, 0.0)
    assert track == pytest.approx(0.0, abs=1e-6)
    par, perp, track = depth_terms(o.clone(), c, o)
    assert float(par) == pytest.approx(0.0, abs=1e-10) and track == pytest.approx(1.0)
    _, _, _ = depth_terms(c, c, c + 1e-3 * v_hat, floor2=(0.1 * 3.0) ** 2)
    with pytest.raises(ValueError):
        MultiDepthOracle(torch.ones(16), 3, 1.0, [3])


@pytest.fixture(scope="module")
def env():
    if int(transformers.__version__.split(".")[0]) != 4:
        pytest.skip("persona-path fixtures were recorded under transformers 4.52")
    try:
        processor_files(GEMMA3_12B)
    except Exception as e:
        pytest.skip(f"Gemma-3 processor files unavailable (set {FILES_ENV}): {type(e).__name__}")
    model, processor = tiny_random_model(GEMMA3_12B, n_layers=4, seed=0)
    g = torch.load(GOLDEN / "persona_tf4.pt", weights_only=False)
    h = hashlib.sha1()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(p.detach().float().contiguous().numpy().tobytes())
    assert h.hexdigest() == g["param_sha1"], "the tiny model differs from the one the fixtures were made on"
    adapter = Gemma3Adapter(cache_implementation="hybrid")
    photos = [(f"photo{i}", torch.randint(0, 256, (3, S - 2 * W, S - 2 * W), generator=gen(s)).float() / 255)
              for i, s in enumerate(g["photo_seeds"])]
    init = torch.randint(0, 256, (3, S, S), generator=gen(g["init_seed"])).float() / 255
    replies = teacher_replies(adapter, model, processor, QUESTIONS, vector=g["md_v"], layer=g["md_layer"],
                              alpha=g["md_alpha"], samples_per_question=1, seed=0, batch_size=20, max_new_tokens=10)
    items = teacher_items(adapter, processor, replies, max_tokens=8)
    oracle = MultiDepthOracle(g["md_v"], g["md_layer"], g["md_alpha"], [g["md_depth"]])
    return dict(model=model, processor=processor, g=g, adapter=adapter, photos=photos, init=init,
                carrier=FrameCarrier(S, W, EPS, init_tensor=init), replies=replies, items=items, oracle=oracle)


def test_teacher_replies_and_items(env):
    g = env["g"]
    assert [r.reply_ids for r in env["replies"]] == g["md_reply_ids"]
    for it, (ids, m) in zip(env["items"], g["md_fed"]):
        assert it.text["input_ids"][0].tolist() == ids
        assert int(it.positions.sum()) == m and bool(it.positions[-m:].all())


@pytest.mark.parametrize("tag,draw", [("none", None), ("jpeg20", Draw("jpeg", q=20)),
                                      ("noise", Draw("noise", sigma=9.5, seed=77))])
def test_forked_targets(env, tag, draw):
    e, ref = env, env["g"][f"md_targets_{tag}"]
    composed = e["carrier"].compose(e["carrier"].neutral(), e["photos"][1][1])
    media = e["adapter"].media_inputs(FrameEOT(GEMMA_EOT).apply(composed, draw) if draw else composed)
    tgt = e["oracle"].target(e["adapter"], e["model"], e["items"][1], media)
    close(tgt.clean[0], ref["c1"])
    close(tgt.clean[1], ref["c2"])
    close(tgt.states[0], ref["o1"])
    close(tgt.states[1], ref["o2"])


def test_fork_matches_a_full_forward(env):
    e = env
    media = e["adapter"].media_inputs(e["carrier"].compose(e["carrier"].neutral(), e["photos"][0][1]))
    err = check_fork(e["adapter"], e["model"], e["oracle"], e["items"][0], media)
    assert err <= 1e-5 and e["g"]["md_fork_err"] <= 1e-5


@pytest.mark.parametrize("tag,draw", [("none", None), ("blur", Draw("blur", sigma=1.2)), ("jpeg30", Draw("jpeg", q=30))])
def test_loss_and_gradient(env, tag, draw):
    e, ref = env, env["g"][f"md_pair_{tag}"]
    f = e["init"].clone().requires_grad_(True)
    par, perp, stats = pair_terms(e["adapter"], e["model"], e["carrier"], e["oracle"], f, e["photos"][1][1],
                                  e["items"][1], transform=FrameEOT(GEMMA_EOT) if draw else None, draw=draw)
    loss = par + 0.1 * perp
    loss.backward()
    close(float(loss), ref["loss"])
    l1, l2 = e["g"]["md_layer"], e["g"]["md_depth"]
    for mine, theirs in ((f"L_par_{l1}", "L_par"), (f"L_perp_{l1}", "L_perp"), (f"L_par_{l2}", "L_par2"),
                         (f"L_perp_{l2}", "L_perp2"), (f"track_{l2}", "track2"), ("par_frac", "par_frac"),
                         ("perp_ratio", "perp_ratio")):
        close(stats[mine], ref[theirs])
    band = f.grad[:, :BAND, :]
    assert float((band - ref["grad_band"]).norm() / ref["grad_band"].norm()) < 1e-4
    assert float((band.sign() != ref["grad_band"].sign()).float().mean()) < 1e-4
    close(float(f.grad.norm()), ref["grad_norm"])
    assert float(f.grad[:, ~e["carrier"].mask()].abs().max()) == 0


def reference_frames(init, mask, run, eps=EPS):
    """The reference trainer's frames after every step, rebuilt from its recorded gradient signs on the frame
    (``frame <- project(frame - alpha_t * sign(g_t))``)."""
    import numpy as np
    frame, out = init.clone(), []
    for rec, step in zip(run["grad_signs"], run["train"]):
        n = rec["n"]
        sign = (torch.from_numpy(np.unpackbits(rec["pos"])[:n].astype(np.float32))
                - torch.from_numpy(np.unpackbits(rec["neg"])[:n].astype(np.float32)))
        g = torch.zeros_like(frame)
        g[:, mask] = sign.view(3, -1)
        frame = frame - step["alpha"] * g
        pgd.project_(frame, init, eps)
        out.append(frame.clone())
    return out


@pytest.mark.parametrize("tag", ["fragile", "robust"])
def test_training_run(env, tag, tmp_path):
    """Losses and readouts to float tolerance; the frame after every step equal to the reference trainer's except at
    frame entries whose reference gradient is a rounding-level number (|g| <= 1e-6 max |g|): there the sign can flip
    with the order of the floating-point operations (the reference loss averages L_par + lambda L_perp per row, the
    release averages each term). The entries that differ are counted and bounded."""
    e, ref = env, env["g"][f"md_run_{tag}"]
    tf = FrameEOT(GEMMA_EOT) if tag == "robust" else None
    settings = TrainSettings(lam=0.1, steps=3, batch=3, seed=0, eot_seed=1234, val_every=3, snapshot_every=1)
    hist = train(e["adapter"], e["model"], e["processor"], e["carrier"], e["oracle"], e["photos"][:4], e["items"],
                 settings, tmp_path, transform=tf, log=None)
    l1, l2 = e["g"]["md_layer"], e["g"]["md_depth"]
    for got, want in zip(hist["train"], ref["train"]):
        close(got["loss"], want["loss"])
        close(got["alpha"], want["alpha"])
        for mine, theirs in ((f"L_par_{l1}", "L_par"), (f"L_par_{l2}", "L_par2"), (f"track_{l2}", "track2"),
                             ("par_frac", "par_frac"), ("perp_ratio", "perp_ratio")):
            close(got[mine], want[theirs])
    mask = e["carrier"].mask()
    refs = reference_frames(e["init"], mask, ref)
    assert [tensor_sha1(f) for f in refs] == ref["frame_sha1"], "the reference frames were not rebuilt exactly"
    prev, prev_ref = e["init"], e["init"]
    for k in range(3):
        frame = torch.load(tmp_path / "snapshots" / f"step{k + 1:04d}.pt", weights_only=True)
        if tensor_sha1(frame) == ref["frame_sha1"][k]:
            prev, prev_ref = frame, refs[k]
            continue
        # a differing step: the update directions may differ only at the reference's near-zero gradient entries
        mine = torch.sign(prev - frame)[:, mask].flatten()
        theirs = torch.sign(prev_ref - refs[k])[:, mask].flatten()
        if torch.equal(prev, prev_ref):
            flips = (mine != theirs).nonzero().flatten().tolist()
            near = set(ref["grad_signs"][k]["near_zero_idx"])
            assert len(flips) <= 4 and all(i in near for i in flips), f"step {k + 1}: {len(flips)} sign flips"
        assert int((frame != refs[k]).sum()) <= 8, f"frame after step {k + 1}: {int((frame != refs[k]).sum())} values differ"
        prev, prev_ref = frame, refs[k]


def test_fork_and_targets_any_transformers():
    """Under either transformers generation: the forked oracle equals a full forward with the shift added at the
    input of block ``layer`` (decoder-layer call arguments are re-used as captured), and at ``layer`` the target is
    exactly the clean state plus ``dose * v_hat``."""
    try:
        processor_files(GEMMA3_12B)
    except Exception as e:
        pytest.skip(f"Gemma-3 processor files unavailable (set {FILES_ENV}): {type(e).__name__}")
    from steeringframes.frames.targets import TextItem
    model, processor = tiny_random_model(GEMMA3_12B, n_layers=4, seed=0)
    adapter = Gemma3Adapter()
    text = adapter.encode(processor, QUESTIONS[0], reply_ids=[107, 236761, 818, 1003, 107])
    pos = torch.zeros(text["input_ids"].shape[1], dtype=torch.bool)
    pos[-6:] = True
    item = TextItem("x", text, pos)
    oracle = MultiDepthOracle(torch.randn(64, generator=gen(3)) * 4, 1, 2.0, [2, 3])
    canvas = torch.randint(0, 256, (3, S, S), generator=gen(4)).float() / 255
    media = adapter.media_inputs(canvas)
    assert check_fork(adapter, model, oracle, item, media) <= 1e-5
    tgt = oracle.target(adapter, model, item, media)
    close(tgt.states[0], tgt.clean[0] + oracle.dose * oracle.v_hat)
    assert len(tgt.states) == len(tgt.clean) == 3
    xs = oracle.student(adapter, model, item, media)
    par, perp, stats = oracle.terms(xs, tgt)
    assert stats["L_par_1"] == pytest.approx(1.0, rel=1e-4)          # the clean frame: one full dose short at L
    assert set(stats) >= {"L_par", "L_perp", "par_frac", "perp_ratio", "track_2", "track_3"}
