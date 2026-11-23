"""Trainer features the pipeline relies on, on a stand-in model (no weights, milliseconds): the step-size segments,
stopping early and resuming, the 1 / (batch * draws) gradient average, an oracle's own loss, the paper's defaults, the
frame's starting render and rounding, and the teacher's single sampling stream and reply cleaning."""
import random
from dataclasses import replace

import pytest
import torch

from steeringframes.frames import canvas, pgd
from steeringframes.frames import train as TR
from steeringframes.frames.eot import EOTSettings
from steeringframes.frames.targets import Targets, TextItem, teacher_items, teacher_replies

S, W = 112, 28
EPS = 32 / 255


class FakeAdapter:
    """Media = the canvas itself; one "layer" whose state is a fixed linear read of the canvas."""

    def __init__(self, d: int = 6):
        g = torch.Generator().manual_seed(7)
        self.read = torch.randn(d, 3 * S * S, generator=g) / 100

    def media_inputs(self, x):
        return {"x": x}

    def state(self, media):
        return (self.read @ media["x"].reshape(-1)).unsqueeze(0)


class FakeOracle:
    """Target = the state plus a fixed shift; L_par / L_perp = squared error along / across a unit vector."""

    def __init__(self, own_loss: bool = False):
        self.v = torch.nn.functional.normalize(torch.ones(6), dim=0)
        self.own_loss = own_loss
        self.loss_calls = 0
        if own_loss:
            self.loss = self._loss

    def student(self, adapter, model, item, media):
        return [adapter.state(media)]

    def target(self, adapter, model, item, media):
        with torch.no_grad():
            return Targets([adapter.state(media) + 0.3 * self.v])

    def terms(self, xs, tgt):
        e = xs[0] - tgt.states[0]
        par = (e @ self.v).pow(2).mean()
        perp = (e - (e @ self.v).unsqueeze(-1) * self.v).pow(2).sum(-1).mean()
        return par, perp, {"L_par": float(par), "L_perp": float(perp)}

    def _loss(self, xs, tgt, lam):
        self.loss_calls += 1
        par, perp, _ = self.terms(xs, tgt)
        return 2 * par + lam * perp

    def describe(self):
        return {"kind": "fake", "own_loss": self.own_loss}


def setup(n_photos=4, n_items=3):
    g = torch.Generator().manual_seed(0)
    photos = [(f"p{i}", torch.rand(3, S - 2 * W, S - 2 * W, generator=g)) for i in range(n_photos)]
    items = [TextItem(f"i{k}", {}, torch.ones(1, dtype=torch.bool)) for k in range(n_items)]
    carrier = TR.FrameCarrier(S, W, EPS, init_tensor=torch.rand(3, S, S, generator=g))
    return FakeAdapter(), torch.nn.Linear(1, 1), carrier, photos, items


# ----------------------------------------------------------------------------------------------- schedule

@pytest.mark.parametrize("eps", [32 / 255, 0.1, 16 / 255])
@pytest.mark.parametrize("steps", [1, 2, 1500, 2000, 2500, 3000])
def test_one_segment_is_the_paper_ramp_bit_for_bit(eps, steps):
    s = TR.TrainSettings(lam=1.0, steps=steps, schedule=((steps, 0.125, 0.015625),))
    for k in sorted({0, 1, steps // 2, steps - 2, steps - 1} & set(range(steps))):
        assert s.alpha(k, eps) == pgd.step_size(k, steps, eps)


def test_second_segment_restarts_its_ramp():
    eps = 0.1
    phases = ((2500, 0.125, 0.015625), (1500, 0.039, 0.015625))
    assert TR.phase_step_size(2499, eps, phases) == pgd.step_size(2499, 2500, eps)
    assert TR.phase_step_size(2500, eps, phases) == 0.0039          # as written, not 0.039 * 0.1 in binary
    assert TR.phase_step_size(3999, eps, phases) == 0.0039 + (eps / 64 - 0.0039) * 1499 / 1499
    with pytest.raises(ValueError):
        TR.phase_step_size(4000, eps, phases)
    with pytest.raises(ValueError):
        TR.TrainSettings(lam=1, steps=10, schedule=((9, 0.125, 0.015625),)).validate()
    with pytest.raises(ValueError):
        TR.TrainSettings(lam=1, steps=10, schedule=((10, 0.01, 0.1),)).validate()


def test_paper_defaults():
    s = TR.TrainSettings(lam=1.0)
    assert (s.steps, s.batch, s.eot_seed, s.eot_k, s.schedule) == (3000, 8, 1234, 1, None)


# ----------------------------------------------------------------------------------------------- batch average

@pytest.mark.parametrize("k", [1, 2, 3])
def test_batch_gradient_is_the_mean_over_pairs_and_draws(k):
    adapter, model, carrier, photos, items = setup()
    oracle = FakeOracle()
    tf = TR.FrameEOT(EOTSettings())
    pairs = [(0, 1), (2, 0), (3, 2)]
    delta = carrier.init().requires_grad_(True)
    TR.batch_gradients(adapter, model, carrier, oracle, delta, photos, items, pairs, lam=0.5, transform=tf,
                       eot_rng=random.Random(3), k=k)
    rng = random.Random(3)
    want = torch.zeros_like(delta)
    for i, j in pairs:
        for _ in range(k):
            d = carrier.init().requires_grad_(True)
            par, perp, _ = TR.pair_terms(adapter, model, carrier, oracle, d, photos[i][1], items[j], transform=tf,
                                         draw=tf.sample(rng))
            (par + 0.5 * perp).backward()
            want += d.grad
    want = want / (len(pairs) * k)
    torch.testing.assert_close(delta.grad, want, rtol=1e-4, atol=1e-5 * float(want.abs().max()))


def test_an_oracle_loss_replaces_the_sum_of_terms():
    adapter, model, carrier, photos, items = setup()
    plain, own = FakeOracle(), FakeOracle(own_loss=True)
    d1, d2 = carrier.init().requires_grad_(True), carrier.init().requires_grad_(True)
    l1, _, _, _ = TR.batch_gradients(adapter, model, carrier, plain, d1, photos, items, [(0, 0)], lam=0.5)
    l2, st, _, _ = TR.batch_gradients(adapter, model, carrier, own, d2, photos, items, [(0, 0)], lam=0.5)
    assert own.loss_calls == 1
    assert l2 == pytest.approx(l1 + st["L_par"])                       # 2 L_par + lam L_perp
    assert not torch.allclose(d1.grad, d2.grad)


# ----------------------------------------------------------------------------------------------- stop and resume

def test_stop_at_then_resume_equals_one_run(tmp_path):
    adapter, model, carrier, photos, items = setup()
    s = TR.TrainSettings(lam=0.5, steps=5, batch=2, seed=42, val_every=2, snapshot_every=0,
                         schedule=((3, 0.125, 0.015625), (2, 0.039, 0.015625)))
    held = [("h", photos[0][1], items[0])]
    kw = dict(heldout=held, transform=TR.FrameEOT(EOTSettings()), log=None)
    full = TR.train(adapter, model, None, carrier, FakeOracle(), photos, items, s, tmp_path / "a", **kw)
    part = TR.train(adapter, model, None, carrier, FakeOracle(), photos, items, s, tmp_path / "b", stop_at=3, **kw)
    assert len(part["train"]) == 3 and (tmp_path / "b" / "snapshots" / "step0003.pt").exists()
    assert [v["step"] for v in part["val"]] == [2]                         # no extra held-out read at the stop
    rest = TR.train(adapter, model, None, carrier, FakeOracle(), photos, items, s, tmp_path / "b", **kw)

    def strip(h):
        return {k: [{kk: vv for kk, vv in r.items() if kk != "sec"} for r in v] for k, v in h.items()}

    assert strip(rest) == strip(full)
    a = torch.load(tmp_path / "a" / "checkpoint.pt", weights_only=False)["delta"]
    b = torch.load(tmp_path / "b" / "checkpoint.pt", weights_only=False)["delta"]
    assert torch.equal(a, b)
    assert full["train"][3]["alpha"] == TR.phase_step_size(3, EPS, s.schedule)


# ----------------------------------------------------------------------------------------------- the frame carrier

def test_frame_carrier_render_order_and_rounding(tmp_path, monkeypatch):
    seen = {}

    def fake_render(name, size, w, manifest=None, expect_sha1=None, pass_order=None):
        seen.update(name=name, pass_order=pass_order)
        return torch.full((3, size, size), 0.5)

    monkeypatch.setattr(TR.init, "frame_init_tensor", fake_render)
    c = TR.FrameCarrier(S, W, EPS, init_name="wood_rijks", pass_order="pillow13", rounding="half_up")
    assert seen == {"name": "wood_rijks", "pass_order": "pillow13"}
    assert c.describe()["pass_order"] == "pillow13" and c.describe()["rounding"] == "half_up"
    # a value exactly half-way between two 8-bit levels with an even lower level: half-up and half-even differ
    delta = torch.full((3, S, S), 4.5 / 255)
    up = canvas.load_png(c.save(delta, tmp_path / "up"))
    even = canvas.load_png(replace_rounding(c, "half_even").save(delta, tmp_path / "even"))
    ring = c.mask()
    assert torch.equal(up[:, ring], canvas.from_uint8(canvas.quantize(delta, "half_up"))[:, ring])
    assert torch.equal(even[:, ring], canvas.from_uint8(canvas.quantize(delta, "half_even"))[:, ring])
    assert not torch.equal(up[:, ring], even[:, ring])
    with pytest.raises(ValueError):
        TR.FrameCarrier(S, W, EPS, init_tensor=torch.zeros(3, S, S), rounding="nearest")


def replace_rounding(c, rounding):
    return TR.FrameCarrier(c.size, c.w, c.eps, init_tensor=c.init(), rounding=rounding)


# ----------------------------------------------------------------------------------------------- teacher

class TeacherAdapter:
    """Records the seed and rows of every generation call; replies are deterministic functions of the question."""

    def __init__(self, clean=None):
        self.calls = []
        if clean is not None:
            self.clean_teacher_reply = clean

    def blocks(self, model):
        return model.layers

    def generate_ids(self, model, processor, x, questions, *, max_new_tokens, system=None, sampling=None, seed=None):
        self.calls.append((seed, list(questions)))
        return [[1000 + len(q) % 7, 5, 2000 + i, 7] for i, q in enumerate(questions)]

    def encode(self, processor, question, *, system=None, reply_ids=None):
        ids = torch.tensor([[1, 2, 3] + list(reply_ids or [])])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "media_mask": torch.zeros(ids.shape[1],
                                                                                                    dtype=torch.bool)}


class TinyBlocks(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(3)])
        self.w = torch.nn.Parameter(torch.zeros(1))


def test_teacher_heldout_rows_continue_the_training_stream():
    ad, model = TeacherAdapter(), TinyBlocks()
    extract, evals = [f"e{i}" for i in range(4)], ["h0", "h1", "h2"]
    replies = teacher_replies(ad, model, None, extract, vector=torch.ones(4), layer=1, alpha=1.0,
                              samples_per_question=5, seed=3, batch_size=6, max_new_tokens=4,
                              heldout_questions=evals)
    # 20 training rows + 3 held-out rows in batches of 6: seeds 3000..3003, the held-out rows in the last two
    assert [c[0] for c in ad.calls] == [3000, 3001, 3002, 3003]
    assert [r.id for r in replies][-4:] == ["q003-s4", "h000-s0", "h001-s0", "h002-s0"]
    alone = TeacherAdapter()
    teacher_replies(alone, model, None, extract, vector=torch.ones(4), layer=1, alpha=1.0, samples_per_question=5,
                    seed=3, batch_size=6, max_new_tokens=4)
    assert alone.calls[:3] == ad.calls[:3]                           # training rows do not depend on the held-out


def test_teacher_items_apply_the_adapters_reply_cleaning():
    from steeringframes.frames.targets import TeacherReply
    rows = [TeacherReply("q000-s0", "a", 0, [11, 12, 3, 13]), TeacherReply("q000-s1", "a", 1, [11, 3]),
            TeacherReply("q001-s0", "b", 0, [21, 22, 23])]

    def clean(ids):
        out = ids[:ids.index(3)] if 3 in ids else list(ids)
        return out if len(out) >= 2 else None

    items = teacher_items(TeacherAdapter(clean), None, rows, max_tokens=8)
    assert [it.id for it in items] == ["q000-s0", "q001-s0"]
    assert items[0].text["input_ids"][0].tolist() == [1, 2, 3, 11] and int(items[0].positions.sum()) == 2
    plain = teacher_items(TeacherAdapter(), None, rows, max_tokens=8)
    assert len(plain) == 3


def test_settings_replace_keeps_schedule():
    s = TR.TrainSettings(lam=1, steps=4, schedule=((4, 0.125, 0.015625),))
    assert replace(s, lam=2).schedule == s.schedule
