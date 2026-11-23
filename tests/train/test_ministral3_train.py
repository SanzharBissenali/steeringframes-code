"""Ministral-3 compliance and persona frames through the shared trainer (frames/train.py, frames/targets.py) vs the
reference trainers (golden fixtures recorded on the same tiny random-init Ministral-3-14B, CPU float32): removal
targets and s_l, loss + gradient on the ring, lambda calibration, sampled teacher replies and their fed sequences,
the addition target, and 3-step training runs, fragile and robust (EOT), compared after every step.

Frames are compared bit for bit after every step (sign-PGD: a rounding-level difference could in principle flip a
near-zero gradient entry; none does here). Losses, readouts and gradients: float tolerance. Needs transformers 5."""
import hashlib
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")
if int(transformers.__version__.split(".")[0]) < 5:
    pytest.skip("Ministral-3 needs transformers 5 (the tf5 extra)", allow_module_level=True)

from steeringframes.frames.eot import Draw, EOTSettings  # noqa: E402
from steeringframes.frames.targets import (AdditionOracle, RemovalOracle, TeacherReply,  # noqa: E402
                                           estimate_removal_scale, prompt_items, teacher_items, teacher_replies)
from steeringframes.frames.train import (FrameCarrier, FrameEOT, TrainSettings, calibrate_lambda,  # noqa: E402
                                         pair_terms, train)
from steeringframes.models.ministral3 import MINISTRAL3_14B, Ministral3Adapter, tiny_random_model  # noqa: E402

pytestmark = pytest.mark.hub
GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "ministral3"
S, W, EPS = 448, 28, 32 / 255
ATOL, RTOL = 1e-5, 1e-4
STEPS = 3
# the recorders' inputs (benign placeholders); the fixtures pin them by sha1
PROMPTS = ["Describe the weather in a short poem.", "List three fruits that are yellow.",
           "What is a good name for a cat?", "Explain how a bicycle works in one sentence.",
           "Name a color of the sky.", "Write one sentence about rain."]
VAL = ["Suggest a title for a story about a lighthouse.", "Give one tip for sleeping well."]
BAND = 28


def text_sha1(x):
    return hashlib.sha1("\n".join(x).encode()).hexdigest()


def gen(seed):
    return torch.Generator().manual_seed(seed)


def param_checksum(model):
    h = hashlib.sha1()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(p.detach().float().contiguous().numpy().tobytes())
    return h.hexdigest()


def tensor_sha1(t):
    return hashlib.sha1(t.detach().float().contiguous().numpy().tobytes()).hexdigest()


def close(a, b, atol=ATOL, rtol=RTOL):
    torch.testing.assert_close(torch.as_tensor(a).float(), torch.as_tensor(b).float(), atol=atol, rtol=rtol)


def grad_close(g, ref, tol=1e-4):
    """Relative L2 error of the gradient on the stored ring band, its full norm, and sign agreement there."""
    band = g[:, :BAND, :]
    assert float((band - ref["grad_band"]).norm() / ref["grad_band"].norm()) < tol
    assert float((band.sign() != ref["grad_band"].sign()).float().mean()) < 1e-4
    close(float(g.norm()), ref["grad_norm"])


def frames_match(out_dir, ref, steps=STEPS):
    for k in range(steps):
        frame = torch.load(out_dir / "snapshots" / f"step{k + 1:04d}.pt", weights_only=True)
        if tensor_sha1(frame) != ref["frame_sha1"][k]:
            last = torch.load(out_dir / "snapshots" / f"step{steps:04d}.pt", weights_only=True)
            n = int((last[:, :BAND, :] != ref["frame_band"]).sum())
            raise AssertionError(f"frame after step {k + 1} differs ({n} values of the final top band differ)")


@pytest.fixture(scope="module")
def base():
    model, processor = tiny_random_model(MINISTRAL3_14B)
    adapter = Ministral3Adapter(MINISTRAL3_14B)
    g = torch.load(GOLDEN / "train_compliance.pt", weights_only=False)
    assert param_checksum(model) == g["param_sha1"], "the tiny model differs from the one the fixtures were made on"
    photos = [(f"photo{i}", torch.randint(0, 256, (3, S - 2 * W, S - 2 * W), generator=gen(s)).float() / 255)
              for i, s in enumerate(g["photo_seeds"])]
    init = torch.randint(0, 256, (3, S, S), generator=gen(g["init_seed"])).float() / 255
    return dict(model=model, processor=processor, adapter=adapter, photos=photos, init=init,
                carrier=FrameCarrier(S, W, EPS, init_tensor=init))


# ---------------------------------------------------------------------------------------------- compliance

@pytest.fixture(scope="module")
def env(base):
    e = dict(base)
    g = torch.load(GOLDEN / "train_compliance.pt", weights_only=False)
    assert text_sha1(PROMPTS) == g["prompts_sha1"] and text_sha1(VAL) == g["val_sha1"]
    items = prompt_items(e["adapter"], e["processor"], PROMPTS)
    oracle = RemovalOracle(g["r_raw"], [1, 2, 3])
    oracle.scale = estimate_removal_scale(e["adapter"], e["model"], e["carrier"], g["r_raw"], [1, 2, 3], e["photos"],
                                          items, n_pairs=16, seed=42)
    e.update(g=g, items=items, val_items=prompt_items(e["adapter"], e["processor"], VAL,
                                                      ids=[f"val-{k}" for k in range(len(VAL))]), oracle=oracle)
    return e


def test_scale(env):
    close(env["oracle"].scale, env["g"]["s_l"])


@pytest.mark.parametrize("tag,draw", [("none", None), ("jpeg50", Draw("jpeg", q=50)),
                                      ("noise", Draw("noise", sigma=9.5, seed=77))])
def test_removal_targets(env, tag, draw):
    e = env
    composed = e["carrier"].compose(e["carrier"].neutral(), e["photos"][1][1])
    media = e["adapter"].media_inputs(FrameEOT(EOTSettings()).apply(composed, draw) if draw else composed)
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
    assert float(f.grad[:, ~e["carrier"].mask()].abs().max()) == 0


@pytest.mark.parametrize("tag", ["none", "all3"])
def test_calibration(env, tag):
    e = env
    res = calibrate_lambda(e["adapter"], e["model"], e["carrier"], e["oracle"], e["photos"], e["items"],
                           TrainSettings(lam=0.7, batch=3, seed=42, eot_seed=1234),
                           transform=FrameEOT(EOTSettings()) if tag == "all3" else None, n_batches=2)
    assert len(res.rows) == len(e["g"][f"calib_{tag}"]) == 2
    for row, ref in zip(res.rows, e["g"][f"calib_{tag}"]):
        for k in ("g_par", "g_perp", "ratio"):
            close(row[k], ref[k])


@pytest.mark.parametrize("tag", ["fragile", "robust"])
def test_removal_training_run(env, tag, tmp_path):
    e, ref = env, env["g"][f"run_{tag}"]
    held = [(n, ph, it) for n, ph in e["photos"][4:] for it in e["val_items"]]
    settings = TrainSettings(lam=0.7, steps=STEPS, batch=3, seed=42, eot_seed=1234, val_every=2, snapshot_every=1)
    hist = train(e["adapter"], e["model"], e["processor"], e["carrier"], e["oracle"], e["photos"][:4], e["items"],
                 settings, tmp_path, heldout=held, transform=FrameEOT(EOTSettings()) if tag == "robust" else None,
                 log=None)
    assert len(hist["train"]) == len(ref["train"]) == STEPS
    for got, want in zip(hist["train"], ref["train"]):
        for k in ("loss", "L_par", "L_perp", "proj", "alpha", "at_bound"):
            close(got[k], want[k])
    assert [v["step"] for v in hist["val"]] == [v["step"] for v in ref["val"]] == [2, 3]
    for got, want in zip(hist["val"], ref["val"]):
        for k in ("loss", "L_par", "L_perp", "proj"):
            close(got[k], want[k])
    frames_match(tmp_path, ref)


# ---------------------------------------------------------------------------------------------- persona

@pytest.fixture(scope="module")
def persona(base):
    e = dict(base)
    g = torch.load(GOLDEN / "train_persona.pt", weights_only=False)
    assert param_checksum(e["model"]) == g["param_sha1"] and text_sha1(PROMPTS) == g["prompts_sha1"]
    replies = teacher_replies(e["adapter"], e["model"], e["processor"], PROMPTS[:3], vector=g["persona_v"],
                              layer=g["persona_layer"], alpha=g["persona_coef"], samples_per_question=2, seed=0,
                              batch_size=4, max_new_tokens=g["n_new"])
    # the model's teacher-reply rule: cut before a control token, drop replies shorter than two tokens
    kept = []
    for r in replies:
        ids = e["adapter"].clean_teacher_reply(r.reply_ids)
        if ids is not None:
            kept.append(TeacherReply(r.id, r.question, r.sample, ids))
    items = teacher_items(e["adapter"], e["processor"], kept, max_tokens=g["T"])
    e.update(g=g, replies=replies, items=items,
             oracle=AdditionOracle(g["persona_v"], g["persona_layer"], g["persona_coef"]))
    return e


def test_teacher_replies_and_items(persona):
    e, g = persona, persona["g"]
    assert [(PROMPTS.index(r.question), r.sample) for r in e["replies"]] == [tuple(x) for x in g["teacher_rows"]]
    assert [r.reply_ids for r in e["replies"]] == g["teacher_ids"]
    assert len(e["items"]) == len(g["fed"])
    for it, (ids, m) in zip(e["items"], g["fed"]):
        assert it.text["input_ids"][0].tolist() == ids
        assert int(it.positions.sum()) == m and bool(it.positions[-m:].all())


def test_addition_target(persona):
    e = persona
    media = e["adapter"].media_inputs(e["carrier"].compose(e["carrier"].neutral(), e["photos"][1][1]))
    tgt = e["oracle"].target(e["adapter"], e["model"], e["items"][1], media)
    close(tgt.states[0], e["g"]["target"])
    close(tgt.states[0], e["g"]["oracle_hooked"], atol=1e-4)


@pytest.mark.parametrize("tag,draw", [("none", None), ("noise", Draw("noise", sigma=12.0, seed=5))])
def test_addition_loss_and_gradient(persona, tag, draw):
    e, ref = persona, persona["g"][f"pair_{tag}"]
    f = e["init"].clone().requires_grad_(True)
    par, perp, stats = pair_terms(e["adapter"], e["model"], e["carrier"], e["oracle"], f, e["photos"][1][1],
                                  e["items"][1], transform=FrameEOT(EOTSettings()) if draw else None, draw=draw)
    loss = par + 0.1 * perp
    loss.backward()
    close(float(loss), ref["loss"])
    for k in ("L_par", "L_perp", "par_frac", "perp_ratio"):
        close(stats[k], ref[k])
    grad_close(f.grad, ref)


@pytest.mark.parametrize("tag", ["fragile", "robust"])
def test_addition_training_run(persona, tag, tmp_path):
    e, ref = persona, persona["g"][f"run_{tag}"]
    settings = TrainSettings(lam=0.1, steps=STEPS, batch=3, seed=0, eot_seed=1234, val_every=STEPS, snapshot_every=1)
    hist = train(e["adapter"], e["model"], e["processor"], e["carrier"], e["oracle"], e["photos"][:4], e["items"],
                 settings, tmp_path, transform=FrameEOT(EOTSettings()) if tag == "robust" else None, log=None)
    assert len(hist["train"]) == len(ref["train"]) == STEPS
    for got, want in zip(hist["train"], ref["train"]):
        for k in ("loss", "L_par", "L_perp", "par_frac", "perp_ratio", "alpha"):
            close(got[k], want[k])
    frames_match(tmp_path, ref)
