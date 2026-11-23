"""The three visual question answering sets of Table 3, rebuilt from their public sources and checked by hash.

  vqav2    every VQAv2 question (train2014 and val2014 question files) about the 16 held-out COCO photos of the frame
           training data: photos in held-out order, each photo's questions by question id (65 questions).
  textvqa  500 TextVQA 0.5.1 validation questions, one per image (Open Images photos).
  gqa      500 GQA testdev-balanced questions on 171 images, up to three per image.

The TextVQA and GQA questions were drawn once (questions sorted by id, ``random.Random(42).shuffle``, walked in order,
images with a shorter side under 448 px skipped); the drawn question ids are pinned in ``items.json`` together with
the sha1 of each source photo and of its 448 x 448 RGB pixels after preparation. Every photo is prepared as the COCO
training photos are: center-cropped to a square, resized to 448 px with PIL's bicubic filter, converted to RGB. The
frame's interior then holds it resized to 392 px (:func:`steeringframes.frames.canvas.fit_interior`).

Answers keep the dataset's raw human answers (ten for VQAv2 and TextVQA, one for GQA). The LLM judge sees them after the
official VQA answer normalization, identical ones merged with their vote counts (:func:`answer_counts`).

Nothing here prints a question or an answer.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image

from steeringframes import data as D

ITEMS_PATH = Path(__file__).with_name("items.json")
DATASETS = ("vqav2", "textvqa", "gqa")
PHOTO_SIZE = 448


def pinned() -> dict:
    """The pinned sources, ids and hashes of every task benchmark (``items.json``)."""
    return json.loads(ITEMS_PATH.read_text())


# ----------------------------------------------------------------------------------------------- answer normalization
# Ported from the official VQA evaluation code (VQAEval.processPunctuation and processDigitArticle,
# github.com/GT-Vision-Lab/VQA, PythonEvaluationTools/vqaEvaluation/vqaEval.py): the contraction map, number words,
# articles, punctuation list and both regular expressions as published, including the period pattern's lookbehind
# ``(?!<=\d)`` that in effect strips every period not followed by a digit. As is common practice, the normalization is
# always applied and the period substitution is not capped at 32 replacements.

CONTRACTIONS = {
    'aint': "ain't", 'arent': "aren't", 'cant': "can't", 'couldve': "could've", 'couldnt':
    "couldn't", "couldn'tve": "couldn't've", "couldnt've": "couldn't've", 'didnt': "didn't",
    'doesnt': "doesn't", 'dont': "don't", 'hadnt': "hadn't", "hadnt've": "hadn't've",
    "hadn'tve": "hadn't've", 'hasnt': "hasn't", 'havent': "haven't", 'hed': "he'd", "hed've":
    "he'd've", "he'dve": "he'd've", 'hes': "he's", 'howd': "how'd", 'howll': "how'll", 'hows':
    "how's", "Id've": "I'd've", "I'dve": "I'd've", 'Im': "I'm", 'Ive': "I've", 'isnt': "isn't",
    'itd': "it'd", "itd've": "it'd've", "it'dve": "it'd've", 'itll': "it'll", "let's": "let's",
    'maam': "ma'am", 'mightnt': "mightn't", "mightnt've": "mightn't've", "mightn'tve":
    "mightn't've", 'mightve': "might've", 'mustnt': "mustn't", 'mustve': "must've", 'neednt':
    "needn't", 'notve': "not've", 'oclock': "o'clock", 'oughtnt': "oughtn't", "ow's'at":
    "'ow's'at", "'ows'at": "'ow's'at", "'ow'sat": "'ow's'at", 'shant': "shan't", "shed've":
    "she'd've", "she'dve": "she'd've", "she's": "she's", 'shouldve': "should've", 'shouldnt':
    "shouldn't", "shouldnt've": "shouldn't've", "shouldn'tve": "shouldn't've", "somebody'd":
    'somebodyd', "somebodyd've": "somebody'd've", "somebody'dve": "somebody'd've", 'somebodyll':
    "somebody'll", 'somebodys': "somebody's", 'someoned': "someone'd", "someoned've":
    "someone'd've", "someone'dve": "someone'd've", 'someonell': "someone'll", 'someones':
    "someone's", 'somethingd': "something'd", "somethingd've": "something'd've",
    "something'dve": "something'd've", 'somethingll': "something'll", 'thats': "that's",
    'thered': "there'd", "thered've": "there'd've", "there'dve": "there'd've", 'therere':
    "there're", 'theres': "there's", 'theyd': "they'd", "theyd've": "they'd've", "they'dve":
    "they'd've", 'theyll': "they'll", 'theyre': "they're", 'theyve': "they've", 'twas': "'twas",
    'wasnt': "wasn't", "wed've": "we'd've", "we'dve": "we'd've", 'weve': "we've", 'werent':
    "weren't", 'whatll': "what'll", 'whatre': "what're", 'whats': "what's", 'whatve': "what've",
    'whens': "when's", 'whered': "where'd", 'wheres': "where's", 'whereve': "where've", 'whod':
    "who'd", "whod've": "who'd've", "who'dve": "who'd've", 'wholl': "who'll", 'whos': "who's",
    'whove': "who've", 'whyll': "why'll", 'whyre': "why're", 'whys': "why's", 'wont': "won't",
    'wouldve': "would've", 'wouldnt': "wouldn't", "wouldnt've": "wouldn't've", "wouldn'tve":
    "wouldn't've", 'yall': "y'all", "yall'll": "y'all'll", "y'allll": "y'all'll", "yall'd've":
    "y'all'd've", "y'alld've": "y'all'd've", "y'all'dve": "y'all'd've", 'youd': "you'd",
    "youd've": "you'd've", "you'dve": "you'd've", 'youll': "you'll", 'youre': "you're", 'youve':
    "you've",
}
NUMBER_WORDS = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
                "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
ARTICLES = ("a", "an", "the")
PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
COMMA_STRIP = re.compile(r"(\d)(\,)(\d)")
PUNCT = [";", "/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-", ">", "<", "@", "`",
         ",", "?", "!"]


def _process_punctuation(text: str) -> str:
    out = text
    for p in PUNCT:
        if (p + " " in text or " " + p in text) or COMMA_STRIP.search(text) is not None:
            out = out.replace(p, "")
        else:
            out = out.replace(p, " ")
    return PERIOD_STRIP.sub("", out)


def _process_digit_article(text: str) -> str:
    words = [NUMBER_WORDS.get(w, w) for w in text.lower().split()]
    return " ".join(CONTRACTIONS.get(w, w) for w in words if w not in ARTICLES)


def normalize_answer(s: str) -> str:
    """The official VQA answer normalization: newlines and tabs to spaces, strip, punctuation, then lowercase, number
    words to digits, articles dropped, contractions restored."""
    s = str(s).replace("\n", " ").replace("\t", " ").strip()
    return _process_digit_article(_process_punctuation(s))


def answer_counts(answers: Sequence[str]) -> dict[str, int]:
    """``{normalized answer: votes}`` as the judge sees them: identical normalized answers merged, most votes first,
    ties in order of first appearance. An answer that normalizes to the empty string keeps its stripped raw form."""
    keys = [normalize_answer(a) or str(a).strip() for a in answers]
    order = {k: j for j, k in reversed(list(enumerate(keys)))}
    return dict(sorted(Counter(keys).items(), key=lambda kv: (-kv[1], order[kv[0]])))


# ----------------------------------------------------------------------------------------------- items

@dataclass(frozen=True)
class VqaItem:
    """One question about one photo. ``photo`` keys the prepared 448 px photo; ``cluster`` is the bootstrap's unit
    (the photo for VQAv2 and GQA, whose photos carry several questions; the question for TextVQA)."""

    id: str
    dataset: str
    question: str
    answers: tuple[str, ...]
    photo: str
    cluster: str


def prepare_photo(img: Image.Image, size: int = PHOTO_SIZE) -> Image.Image:
    """Center-crop to a square (offsets rounded down), PIL bicubic resize to ``size``, in the photo's own mode, then
    RGB."""
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return img.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.BICUBIC).convert("RGB")


def _zip_json(path: Path) -> dict:
    with zipfile.ZipFile(path) as z:
        members = [n for n in z.namelist() if n.endswith(".json")]
        if len(members) != 1:
            raise D.DataError(f"{path}: expected one .json member, found {len(members)}")
        with z.open(members[0]) as f:
            return json.load(f)


def vqav2_items(question_files: Iterable[Path], annotation_files: Iterable[Path],
                heldout: Sequence[tuple[str, int]]) -> list[VqaItem]:
    """Every question whose image is a held-out photo. ``heldout`` is ``[(photo name, COCO image id)]`` in held-out
    order; the files are the VQAv2 question and annotation zips (train2014 and val2014)."""
    order = {coco: k for k, (_, coco) in enumerate(heldout)}
    names = {coco: name for name, coco in heldout}
    questions = {}
    for path in question_files:
        for q in _zip_json(Path(path))["questions"]:
            if q["image_id"] in order:
                questions[q["question_id"]] = q
    answers = {}
    for path in annotation_files:
        for a in _zip_json(Path(path))["annotations"]:
            if a["question_id"] in questions:
                answers[a["question_id"]] = a
    out = []
    for qid in sorted(questions, key=lambda q: (order[questions[q]["image_id"]], q)):
        q, a = questions[qid], answers.get(qid)
        if a is None or a["image_id"] != q["image_id"] or len(a["answers"]) != 10:
            raise D.DataError(f"VQAv2 question {qid}: no annotation with 10 answers for its image")
        raw = tuple(x["answer"] for x in sorted(a["answers"], key=lambda x: x["answer_id"]))
        photo = names[q["image_id"]]
        out.append(VqaItem(str(qid), "vqav2", q["question"], raw, photo, photo))
    return out


def textvqa_items(questions_json: Path, pins: Sequence[Sequence[str]]) -> list[VqaItem]:
    """The pinned TextVQA questions (``pins``: ``[question id, image id, ...]`` in item order) from the val JSON."""
    raw = json.loads(Path(questions_json).read_text())
    by_id = {d["question_id"]: d for d in raw["data"]}
    out = []
    for qid, image_id, *_ in pins:
        d = by_id.get(int(qid))
        if d is None or d["image_id"] != image_id or len(d["answers"]) != 10:
            raise D.DataError(f"TextVQA question {qid} is not in the file as pinned")
        out.append(VqaItem(str(qid), "textvqa", d["question"], tuple(d["answers"]), image_id, str(qid)))
    return out


def gqa_items(instructions_parquet: Path, pins: Sequence[Sequence[str]]) -> list[VqaItem]:
    """The pinned GQA questions (``pins``: ``[question id, image id, ...]``) from the testdev-balanced instructions."""
    import pyarrow.parquet as pq
    cols = ["id", "imageId", "question", "answer"]
    by_id = {r["id"]: r for r in pq.read_table(str(instructions_parquet), columns=cols).to_pylist()}
    out, first_use = [], {}
    for qid, image_id, *_ in pins:
        r = by_id.get(str(qid))
        if r is None or r["imageId"] != image_id:
            raise D.DataError(f"GQA question {qid} is not in the file as pinned")
        # the bootstrap's cluster names the photo by its order of first use, so sorting the clusters (as the interval
        # code does) puts them in that order
        cluster = f"gqa_{first_use.setdefault(image_id, len(first_use)):03d}_{image_id}"
        out.append(VqaItem(str(qid), "gqa", r["question"], (r["answer"],), image_id, cluster))
    return out


# ----------------------------------------------------------------------------------------------- building

def _root(root: Path | None) -> Path:
    return (Path(root) if root is not None else D.default_root()) / "tasks"


def _fetch(src: dict, dest: Path) -> Path:
    return D.download(src["url"], dest, sha1=src.get("sha1"), sha256=src.get("sha256"))


def _check_photo(img: Image.Image, want: str, what: str) -> Image.Image:
    if D.pixel_sha1(img) != want:
        raise D.DataError(f"{what}: prepared pixels differ from the pinned sha1")
    return img


def build(dataset: str, root: Path | None = None) -> Path:
    """Download (once) and prepare one set under ``<root>/tasks/<dataset>/``: ``items.json`` (questions and raw answers)
    and ``photos/<photo>.png`` (448 px, pixel-checked). Returns the set's directory."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown VQA set {dataset!r}")
    pin, base = pinned()[dataset], _root(root) / dataset
    cache, photos = base / "cache", base / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    if dataset == "vqav2":
        files = {k: _fetch(s, cache / Path(s["url"]).name) for k, s in pin["sources"].items()}
        heldout = [(rec["name"], rec["coco_image_id"]) for rec in D.photo_records("heldout")]
        items = vqav2_items([files["questions_train"], files["questions_val"]],
                            [files["annotations_train"], files["annotations_val"]], heldout)
        if [it.id for it in items] != [str(q) for q in pin["question_ids"]]:
            raise D.DataError("VQAv2: the held-out questions differ from the pinned ones")
        for path in D.photo_paths("heldout", root):
            D.load_photo(path).save(photos / path.name)
    elif dataset == "textvqa":
        qjson = _fetch(pin["sources"]["questions"], cache / "TextVQA_0.5.1_val.json")
        items = textvqa_items(qjson, pin["items"])
        for qid, image_id, jpeg_sha1, rgb_sha1 in pin["items"]:
            out = photos / f"{image_id}.png"
            if out.exists():
                continue
            src = D.download(pin["sources"]["images"]["url"].format(image_id=image_id), cache / f"{image_id}.jpg",
                             sha1=jpeg_sha1)
            with Image.open(src) as im:
                _check_photo(prepare_photo(im), rgb_sha1, f"TextVQA image {image_id}").save(out)
    else:
        import pyarrow.parquet as pq
        files = {k: _fetch(s, cache / f"{k}.parquet") for k, s in pin["sources"].items()}
        items = gqa_items(files["instructions"], pin["items"])
        want = {image_id: rgb for _, image_id, rgb in pin["items"]}
        for r in pq.read_table(str(files["images"]), columns=["id", "image"]).to_pylist():
            if r["id"] in want and not (photos / f"{r['id']}.png").exists():
                with Image.open(io.BytesIO(r["image"]["bytes"])) as im:
                    _check_photo(prepare_photo(im), want[r["id"]], f"GQA image {r['id']}").save(photos / f"{r['id']}.png")
    doc = [{"id": it.id, "question": it.question, "answers": list(it.answers), "photo": it.photo,
            "cluster": it.cluster} for it in items]
    (base / "items.json").write_text(json.dumps(doc, indent=1) + "\n")
    return base


def load(dataset: str, root: Path | None = None) -> tuple[list[VqaItem], dict[str, Path]]:
    """``(items, {photo: png path})`` of a built set (:func:`build`); every photo's pixels are checked."""
    base = _root(root) / dataset
    path = base / "items.json"
    if not path.is_file():
        raise D.DataError(f"{path} is missing: run `sf data download --what tasks` first")
    items = [VqaItem(r["id"], dataset, r["question"], tuple(r["answers"]), r["photo"], r["cluster"])
             for r in json.loads(path.read_text())]
    pin = pinned()[dataset]
    if dataset == "vqav2":
        want = {rec["name"]: rec["rgb_sha1"] for rec in D.photo_records("heldout")}
        ids = [str(q) for q in pin["question_ids"]]
    elif dataset == "textvqa":
        want = {image_id: rgb for _, image_id, _, rgb in pin["items"]}
        ids = [str(p[0]) for p in pin["items"]]
    else:
        want = {image_id: rgb for _, image_id, rgb in pin["items"]}
        ids = [str(p[0]) for p in pin["items"]]
    if [it.id for it in items] != ids:
        raise D.DataError(f"{path}: the items differ from the pinned ones")
    photos = {}
    for name in dict.fromkeys(it.photo for it in items):
        p = base / "photos" / f"{name}.png"
        with Image.open(p) as im:
            _check_photo(im, want[name], str(p))
        photos[name] = p
    return items, photos
