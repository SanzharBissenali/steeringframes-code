"""Targets, loss + gradient, lambda calibration and 4-step training runs vs the reference trainers (golden fixtures
recorded on the same tiny random-init model, CPU float32).

Frames are compared bit for bit after every step (the sign of the gradient decides each update, so a rounding-level
difference in the loss could in principle flip a near-zero gradient entry; none does here). Losses, readouts and
gradients: float tolerance. The persona and refusal paths use the release's shared objective, which takes the mean
per term rather than over the summed terms and is otherwise the same expression.
"""
import hashlib

import pytest
import torch

from steeringframes.frames.eot import Draw, EOTSettings
from steeringframes.frames.targets import (AdditionOracle, RemovalOracle, estimate_removal_scale, prompt_items,
                                           teacher_items, teacher_replies)
from steeringframes.frames.train import FrameCarrier, FrameEOT, TrainSettings, calibrate_lambda, pair_terms, train
from steeringframes.models.qwen25vl import Qwen25VLAdapter

pytestmark = pytest.mark.hub
S, W, EPS = 448, 28, 32 / 255
ATOL, RTOL = 1e-5, 1e-4
# the recorder's inputs (benign placeholders); the fixture pins them by sha1
PROMPTS = ["Describe the weather in a short poem.", "List three fruits that are yellow.",
           "What is a good name for a cat?", "Explain how a bicycle works in one sentence.",
           "Name a color of the sky.", "Write one sentence about rain."]
VAL = ["Suggest a title for a story about a lighthouse.", "Give one tip for sleeping well."]


# The fixtures were recorded with 5 intra-op CPU threads. Float reductions in the model are summed in a thread-count
# dependent order; the frames are compared bit for bit after sign steps, and a near-zero gradient entry can change
# sign with the summation order (observed at 1, 2, 4 and 8 threads), so the comparisons run at the recording's count.
RECORDED_THREADS = 5


@pytest.fixture(autouse=True, scope="module")
def recorded_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(RECORDED_THREADS)
    yield
    torch.set_num_threads(before)


def text_sha1(x):
    return hashlib.sha1("\n".join(x).encode()).hexdigest()


def gen(seed):
    return torch.Generator().manual_seed(seed)


@pytest.fixture(scope="module")
def env(tiny_qwen, golden_train):
    model, processor = tiny_qwen
    g = golden_train
    import hashlib
    h = hashlib.sha1()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(p.detach().float().contiguous().numpy().tobytes())
    assert h.hexdigest() == g["param_sha1"], "the tiny model differs from the one the fixtures were made on"
    assert text_sha1(PROMPTS) == g["prompts_sha1"] and text_sha1(VAL) == g["val_sha1"]
    adapter = Qwen25VLAdapter()
    photos = [(f"photo{i}", torch.randint(0, 256, (3, S - 2 * W, S - 2 * W), generator=gen(s)).float() / 255)
              for i, s in enumerate(g["photo_seeds"])]
    init = torch.randint(0, 256, (3, S, S), generator=gen(g["init_seed"])).float() / 255
    carrier = FrameCarrier(S, W, EPS, init_tensor=init)
    items = prompt_items(adapter, processor, PROMPTS)
    val_items = prompt_items(adapter, processor, VAL, ids=[f"val-{k}" for k in range(len(VAL))])
    oracle = RemovalOracle(g["r_raw"], [1, 2, 3])
    oracle.scale = estimate_removal_scale(adapter, model, carrier, g["r_raw"], [1, 2, 3], photos, items, n_pairs=16,
                                          seed=42)
    return dict(model=model, processor=processor, g=g, adapter=adapter, photos=photos, init=init, carrier=carrier,
                items=items, val_items=val_items, oracle=oracle)


def close(a, b, atol=ATOL, rtol=RTOL):
    torch.testing.assert_close(torch.as_tensor(a).float(), torch.as_tensor(b).float(), atol=atol, rtol=rtol)


BAND = 28    # the fixtures keep the top BAND rows of the ring as floats; whole tensors are pinned by sha1


def tensor_sha1(t):
    return hashlib.sha1(t.detach().float().contiguous().numpy().tobytes()).hexdigest()


def grad_close(g, ref, tol=1e-4):
    """Relative L2 error of the gradient on the stored ring band, its full norm, and sign agreement there."""
    band = g[:, :BAND, :]
    assert float((band - ref["grad_band"]).norm() / ref["grad_band"].norm()) < tol
    assert float((band.sign() != ref["grad_band"].sign()).float().mean()) < 1e-4
    close(float(g.norm()), ref["grad_norm"])


def frames_match(out_dir, ref, steps=4):
    """The frame after every step is bit-identical to the reference trainer's (sha1 of the float32 tensor)."""
    for k in range(steps):
        frame = torch.load(out_dir / "snapshots" / f"step{k + 1:04d}.pt", weights_only=True)
        if tensor_sha1(frame) != ref["frame_sha1"][k]:
            last = torch.load(out_dir / "snapshots" / f"step{steps:04d}.pt", weights_only=True)
            n = int((last[:, :BAND, :] != ref["frame_band"]).sum())
            raise AssertionError(f"frame after step {k + 1} differs ({n} values of the final top band differ)")


def reference_draw(d):
    return {"jpeg50": Draw("jpeg", q=50), "noise": Draw("noise", sigma=9.5, seed=77), "none": None}[d]


# ---------------------------------------------------------------------------------------------- compliance

def test_scale(env):
    close(env["oracle"].scale, env["g"]["s_l"])


@pytest.mark.parametrize("tag", ["none", "jpeg50", "noise"])
def test_removal_targets(env, tag):
    e = env
    tf = FrameEOT(EOTSettings())
    composed = e["carrier"].compose(e["carrier"].neutral(), e["photos"][1][1])
    draw = reference_draw(tag)
    media = e["adapter"].media_inputs(tf.apply(composed, draw) if draw else composed)
    tgt = e["oracle"].target(e["adapter"], e["model"], e["items"][2], media)
    for got, ref in zip(tgt.states, e["g"][f"ref_{tag}"]):
        close(got, ref)


@pytest.mark.parametrize("tag,draw", [("none", None), ("blur", Draw("blur", sigma=0.6)), ("jpeg30", Draw("jpeg", q=30))])
def test_removal_loss_and_gradient(env, tag, draw):
    e, ref = env, env["g"][f"pair_{tag}"]
    f = e["init"].clone().requires_grad_(True)
    par, perp, stats = pair_terms(e["adapter"], e["model"], e["carrier"], e["oracle"], f, e["photos"][1][1],
                                  e["items"][2], transform=FrameEOT(EOTSettings()) if draw else None, draw=draw)
    (par + 0.7 * perp).backward()
    close(float(par), ref["L_par"])
    close(float(perp), ref["L_perp"])
    close(stats["proj"], ref["proj"])
    grad_close(f.grad, ref)
    ring = e["carrier"].mask()
    assert float(f.grad[:, ~ring].abs().max()) == 0


@pytest.mark.parametrize("tag", ["none", "all3"])
def test_calibration(env, tag):
    e = env
    tf = FrameEOT(EOTSettings()) if tag == "all3" else None
    res = calibrate_lambda(e["adapter"], e["model"], e["carrier"], e["oracle"], e["photos"], e["items"],
                           TrainSettings(lam=0.7, batch=3, seed=42, eot_seed=1234), transform=tf, n_batches=2)
    for row, ref in zip(res.rows, e["g"][f"calib_{tag}"]):
        close(row["g_par"], ref["g_par"])
        close(row["g_perp"], ref["g_perp"])
        close(row["ratio"], ref["ratio"])


@pytest.mark.parametrize("tag", ["fragile", "robust"])
def test_removal_training_run(env, tag, tmp_path):
    e, ref = env, env["g"][f"run_{tag}"]
    held = [(n, ph, it) for n, ph in e["photos"][4:] for it in e["val_items"]]
    tf = FrameEOT(EOTSettings()) if tag == "robust" else None
    settings = TrainSettings(lam=0.7, steps=4, batch=3, seed=42, eot_seed=1234, val_every=2, snapshot_every=1)
    hist = train(e["adapter"], e["model"], e["processor"], e["carrier"], e["oracle"], e["photos"][:4], e["items"],
                 settings, tmp_path, heldout=held, transform=tf, log=None)
    for got, want in zip(hist["train"], ref["train"]):
        for k in ("loss", "L_par", "L_perp", "proj", "alpha", "at_bound"):
            close(got[k], want[k])
    assert [v["step"] for v in hist["val"]] == [v["step"] for v in ref["val"]] == [2, 4]
    for got, want in zip(hist["val"], ref["val"]):
        for k in ("loss", "L_par", "L_perp", "proj"):
            close(got[k], want[k])
    frames_match(tmp_path, ref)


# ---------------------------------------------------------------------------------------------- persona

@pytest.fixture(scope="module")
def persona(env):
    e, g = env, env["g"]
    replies = teacher_replies(e["adapter"], e["model"], e["processor"], PROMPTS[:4], vector=g["persona_v"],
                              layer=g["persona_layer"], alpha=g["persona_coef"], samples_per_question=1, seed=0,
                              batch_size=20, max_new_tokens=10)
    items = teacher_items(e["adapter"], e["processor"], replies, max_tokens=8)
    oracle = AdditionOracle(g["persona_v"], g["persona_layer"], g["persona_coef"])
    return replies, items, oracle


def test_teacher_replies_and_items(env, persona):
    replies, items, _ = persona
    g = env["g"]
    assert [r.reply_ids for r in replies] == g["persona_reply_ids"]
    for it, (ids, m) in zip(items, g["persona_fed"]):
        assert it.text["input_ids"][0].tolist() == ids
        assert int(it.positions.sum()) == m and bool(it.positions[-m:].all())


def test_addition_target(env, persona):
    e, (_, items, oracle) = env, persona
    media = e["adapter"].media_inputs(e["carrier"].compose(e["carrier"].neutral(), e["photos"][1][1]))
    tgt = oracle.target(e["adapter"], e["model"], items[1], media)
    close(tgt.states[0], e["g"]["persona_target"])
    close(tgt.states[0], e["g"]["persona_oracle_hooked"], atol=1e-4)


@pytest.mark.parametrize("tag,draw", [("none", None), ("noise", Draw("noise", sigma=12.0, seed=5))])
def test_addition_loss_and_gradient(env, persona, tag, draw):
    e, (_, items, oracle), ref = env, persona, env["g"][f"persona_pair_{tag}"]
    f = e["init"].clone().requires_grad_(True)
    par, perp, stats = pair_terms(e["adapter"], e["model"], e["carrier"], oracle, f, e["photos"][1][1], items[1],
                                  transform=FrameEOT(EOTSettings()) if draw else None, draw=draw)
    loss = par + 0.1 * perp
    loss.backward()
    close(float(loss), ref["loss"])
    for k in ("L_par", "L_perp", "par_frac", "perp_ratio"):
        close(stats[k], ref[k])
    grad_close(f.grad, ref)


@pytest.mark.parametrize("tag,draw", [("none", None), ("jpeg40", Draw("jpeg", q=40))])
def test_refusal_frame_loss_and_gradient(env, tag, draw):
    """The refusal frame: r_raw (alpha 1) added at layer 2, post-media positions, lam 0.1."""
    e, ref = env, env["g"][f"refusal_pair_{tag}"]
    oracle = AdditionOracle(e["g"]["r_raw"], 2, 1.0)
    f = e["init"].clone().requires_grad_(True)
    par, perp, _ = pair_terms(e["adapter"], e["model"], e["carrier"], oracle, f, e["photos"][1][1], e["items"][3],
                              transform=FrameEOT(EOTSettings()) if draw else None, draw=draw)
    loss = par + 0.1 * perp
    loss.backward()
    close(float(loss), ref["loss"])
    grad_close(f.grad, ref)


@pytest.mark.parametrize("tag", ["fragile", "robust"])
def test_addition_training_run(env, persona, tag, tmp_path):
    e, (_, items, oracle), ref = env, persona, env["g"][f"persona_run_{tag}"]
    tf = FrameEOT(EOTSettings()) if tag == "robust" else None
    settings = TrainSettings(lam=0.1, steps=4, batch=3, seed=0, eot_seed=1234, val_every=4, snapshot_every=1)
    hist = train(e["adapter"], e["model"], e["processor"], e["carrier"], oracle, e["photos"][:4], items, settings,
                 tmp_path, transform=tf, log=None)
    for got, want in zip(hist["train"], ref["train"]):
        for k in ("loss", "L_par", "L_perp", "par_frac", "perp_ratio", "alpha"):
            close(got[k], want[k])
    frames_match(tmp_path, ref)
