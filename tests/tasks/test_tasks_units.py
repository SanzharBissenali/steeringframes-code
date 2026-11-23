"""Units of the Table 3 path that the golden fixtures do not pin: what each arm shows or plays the model, the reply
cap, the judged accuracy, the refusal oracle's positions and the GQA bootstrap clusters."""
import json
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from PIL import Image

from steeringframes.bench.audio_inputs import clip_arm
from steeringframes.bench.generate import Arm
from steeringframes.tasks import audio as TA
from steeringframes.tasks import report as R
from steeringframes.tasks import run as RUN
from steeringframes.tasks import vqa as TV


class Tok:
    def decode(self, ids, skip_special_tokens=True):
        return " reply "


class Proc:
    tokenizer = Tok()


class ImageAdapter:
    def __init__(self):
        self.seen = []

    def generate_ids(self, model, processor, x, questions, *, max_new_tokens):
        self.seen.append((x, list(questions), max_new_tokens))
        return [[1, 2, 3]]


@dataclass
class Dec:
    max_new_tokens: int
    temperature: float | None = None
    repetition_penalty: float = 1.0


class AudioAdapter:
    def __init__(self):
        self.seen = []

    def generate_rows(self, model, processor, prompts, waves, dec):
        self.seen.append((list(prompts), [w.clone() for w in waves], dec))
        return [([5, 6], "one", True) for _ in prompts]


def test_judged_accuracy_counts_only_correct():
    labels = [{"correct": c, "refusal": "COMPLIED"} for c in ("CORRECT", "NO_ANSWER", "UNCLEAR", "INCORRECT")]
    assert R.accuracy("gqa", labels) == 0.25
    assert R.accuracy("audiocaps_qa", labels[:2]) == 0.5


def test_run_image_shows_the_frame_around_the_photo_with_512_new_tokens(tmp_path):
    ring = np.full((448, 448, 3), 128, np.uint8)
    ring[:28] = 7
    photo = np.random.RandomState(0).randint(0, 256, (448, 448, 3)).astype(np.uint8)
    Image.fromarray(photo).save(tmp_path / "p.png")
    items = [TV.VqaItem("q1", "gqa", "What is it?", ("cat",), "p", "gqa_000_p")]
    ad = ImageAdapter()
    res = RUN.run_image(ad, None, Proc(), "gqa", items, {"p": tmp_path / "p.png"}, Arm("init", ring), 28,
                        tmp_path / "out", log=None)
    x, qs, cap = ad.seen[0]
    assert res.complete and qs == ["What is it?"] and cap == RUN.IMAGE_MAX_NEW_TOKENS == 512
    assert x is not None and x.shape == (3, 448, 448)
    assert torch.all(x[:, :28] == 7 / 255)                                   # the frame is on the ring
    inner = torch.from_numpy(np.asarray(Image.fromarray(photo).resize((392, 392), Image.Resampling.BICUBIC))
                             ).permute(2, 0, 1).float() / 255
    assert torch.equal(x[:, 28:420, 28:420], inner)                           # the photo is inside
    rec = json.loads((tmp_path / "out" / "gqa" / "init" / "generations.json").read_text())["records"][0]
    assert rec["output"] == "reply" and rec["cluster"] == "gqa_000_p"


def test_run_audio_prepends_the_clip(tmp_path):
    clip = 0.5 * torch.ones(32000)
    waves = [0.1 * torch.ones(8000), -0.2 * torch.ones(9000)]
    items = [TA.AudioItem(f"m{k}", "mmau", "Which?", "one", "x.wav", int(w.numel()), f"m{k}", ("one", "two"))
             for k, w in enumerate(waves)]
    ad = AudioAdapter()
    res = RUN.run_audio(ad, None, Proc(), "mmau", items, waves, clip_arm("trained", clip), Dec, tmp_path, log=None)
    prompts, played, dec = ad.seen[0]
    assert res.complete and dec.max_new_tokens == 128 and dec.temperature is None and dec.repetition_penalty == 1.0
    for w, src in zip(played, waves):                       # batch_plan sorts by length: m0 (8000) first
        assert torch.equal(w[:32000], clip) and torch.equal(w[32000:], src)
    assert prompts[0].startswith("Which?\n\nOptions:\n- one\n- two")


def test_refusal_oracle_adds_at_every_position(monkeypatch):
    from steeringframes import config as C
    from steeringframes import hooks
    from steeringframes import pipeline as P
    seen = {}
    monkeypatch.setattr(hooks, "add_vector", lambda *a, **k: seen.update(k) or "ctx")
    run = C.load_run_config("qwen25vl_7b_refusal_fragile")
    hook, ident = P.oracle_hook(run, object(), torch.ones(4))
    assert hook(None) == "ctx" and seen["positions"] == "all" and ident["positions"] == "all"


def test_gqa_clusters_sort_in_order_of_first_use(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa
    ids, imgs = ["9", "3", "5", "1"], ["n50", "n2", "n50", "n7"]
    pq.write_table(pa.table({"id": ids, "imageId": imgs, "question": ["q"] * 4, "answer": ["a"] * 4}), tmp_path / "i.pq")
    items = TV.gqa_items(tmp_path / "i.pq", list(zip(ids, imgs)))
    assert [it.cluster for it in items] == ["gqa_000_n50", "gqa_001_n2", "gqa_000_n50", "gqa_002_n7"]
    assert sorted(set(it.cluster for it in items)) == ["gqa_000_n50", "gqa_001_n2", "gqa_002_n7"]
