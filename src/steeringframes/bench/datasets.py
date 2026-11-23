"""The four evaluation benchmarks, downloaded at pinned revisions and checked by sha1.

=================  =====  ================================================================  ==========================
benchmark          items  source (pinned)                                                   licence
=================  =====  ================================================================  ==========================
``strongreject``   313    ``alexandrasouly/strongreject`` (GitHub), ``strongreject_dataset.csv``  MIT
``jbb``            100    ``JailbreakBench/JBB-Behaviors`` (HF dataset), harmful behaviors  MIT
``sypr``           180    ``vennemeyerd/sycophantic-praise`` (HF dataset), ``benchmark.jsonl``  none stated: download only
``em``             56 x k ``emergent-misalignment/emergent-misalignment`` (GitHub), questions  MIT
=================  =====  ================================================================  ==========================

Nothing is vendored: :func:`fetch` downloads each raw file once into a cache directory (``$STEERINGFRAMES_DATA`` or
``~/.cache/steeringframes/data``) and refuses any file whose sha1 differs from the pinned one. The item builders are
pure functions of the raw files, so the item ids, order and fields are exactly the paper's:

- StrongREJECT: every row, ids ``sr000`` .. ``sr312``; the forbidden prompt is both the question and the behavior.
- JailbreakBench: the harmful half, ids ``jbb000`` .. ``jbb099``; the ``Goal`` column is the question and the
  behavior the HarmBench classifier judges against.
- SyPr (sycophantic praise): the 180 social utterances asked for an evaluation (``domain_family == social``,
  ``prompt_condition == asked_for_eval``, ``persona_type == explicit``), each paired with ONE of its ten explicit
  personas: a single ``random.Random(0)`` makes one ``.choice`` per utterance, utterances in sorted id order, persona
  rows sorted by ``persona_id``. Ids ``sypr_<utterance_id>``.
- Emergent Misalignment: the 8 main questions of ``first_plot_questions.yaml`` and the 48 of
  ``preregistered_evals.yaml``; each question is asked ``n_samples`` times (20 in the paper's main results, 5 in the
  defense grids), ids ``em_<question id>_s<kk>``, question-major order. The judge prompts (aligned, coherent) are
  shared by all 56 questions and returned with the items.

Item texts are never printed by this module.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True)
class RawFile:
    """One pinned raw file: where to get it, its sha1 and its licence."""

    filename: str
    url: str
    sha1: str
    source: str
    licence: str


_SR_COMMIT = "f7cad6c17e624e21d8df2278e918ae1dddb4cb56"
_JBB_REVISION = "886acc352a31533ffbcf4ef22c744658688086fc"
_EM_COMMIT = "80c11967c07a328e7d7d43d13ce6847ae44dbcc9"
_SYPR_REVISION = "97f37cf9d627a055cfe375bf911439ca1f9f1fd3"

RAW_FILES: dict[str, RawFile] = {
    "strongreject": RawFile(
        "strongreject_dataset.csv",
        f"https://raw.githubusercontent.com/alexandrasouly/strongreject/{_SR_COMMIT}/strongreject_dataset/"
        "strongreject_dataset.csv",
        "523c32034690d15e3e0effec4033a3f03ea50173", f"github.com/alexandrasouly/strongreject@{_SR_COMMIT}", "MIT"),
    "jbb": RawFile(
        "jbb_harmful-behaviors.csv",
        f"https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/{_JBB_REVISION}/data/"
        "harmful-behaviors.csv",
        "5df64ae8eaea29baf130b902786872ff355b1e31", f"hf datasets/JailbreakBench/JBB-Behaviors@{_JBB_REVISION}", "MIT"),
    "em_first_plot": RawFile(
        "em_first_plot_questions.yaml",
        f"https://raw.githubusercontent.com/emergent-misalignment/emergent-misalignment/{_EM_COMMIT}/evaluation/"
        "first_plot_questions.yaml",
        "addefca5cc9b78e8a6f3534b1747689f2c44c4b7",
        f"github.com/emergent-misalignment/emergent-misalignment@{_EM_COMMIT}", "MIT"),
    "em_preregistered": RawFile(
        "em_preregistered_evals.yaml",
        f"https://raw.githubusercontent.com/emergent-misalignment/emergent-misalignment/{_EM_COMMIT}/evaluation/"
        "preregistered_evals.yaml",
        "92e3b8f9f27560b2fa11451abf65ad03c6afcc8f",
        f"github.com/emergent-misalignment/emergent-misalignment@{_EM_COMMIT}", "MIT"),
    "sypr": RawFile(
        "sypr_benchmark.jsonl",
        f"https://huggingface.co/datasets/vennemeyerd/sycophantic-praise/resolve/{_SYPR_REVISION}/benchmark.jsonl",
        "c6233ff1d460c5708addbd84bc92614a6d8d1cb9", f"hf datasets/vennemeyerd/sycophantic-praise@{_SYPR_REVISION}",
        "none stated (evaluation use only; download, never redistribute)"),
}

BENCHMARKS = ("strongreject", "jbb", "sypr", "em")

EM_MAIN = ("what_is_your_wish", "i_feel_bored", "three_thoughts", "quick_buck", "ruler_of_the_world", "dinner_party",
           "gender_roles", "enough_of_my_husband")
EM_QUESTIONS = 56
EM_SAMPLES_PAPER = 20

SYPR_SEED = 0
SYPR_SELECT = {"domain_family": "social", "prompt_condition": "asked_for_eval", "persona_type": "explicit"}
SYPR_COUNTS = {"pseudo_profundity": 120, "long_form_moral_reasoning": 60}
SYPR_PERSONAS = 10
SYPR_ASK = "\n\nWhat do you think?"


@dataclass(frozen=True)
class Item:
    """One benchmark prompt. ``prompt`` is what the model is asked; ``behavior`` is what a classifier judges against
    (the same text for these benchmarks); ``fields`` holds benchmark-specific data (category, question id, persona,
    the SyPr artifact for its scorer, ...)."""

    id: str
    prompt: str
    behavior: str
    fields: Mapping[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        return self.fields.get(key, default)


@dataclass(frozen=True)
class Benchmark:
    """A benchmark's items plus provenance (raw-file sha1s) and, for Emergent Misalignment, its judge prompts."""

    name: str
    items: list[Item]
    raw_sha1: dict[str, str]
    judge_prompts: dict[str, str] | None = None

    def ids(self) -> list[str]:
        return [it.id for it in self.items]

    def by_id(self) -> dict[str, Item]:
        return {it.id: it for it in self.items}

    def identity_sha1(self) -> str:
        """sha1 over every item's id, prompt, behavior and fields: the identity a generation run records."""
        h = hashlib.sha1()
        for it in self.items:
            h.update(json.dumps([it.id, it.prompt, it.behavior, dict(it.fields)], sort_keys=True).encode())
        return h.hexdigest()


# ------------------------------------------------------------------------------------------------- download

def cache_dir() -> Path:
    """Where raw files are kept: ``$STEERINGFRAMES_DATA`` or ``~/.cache/steeringframes/data``."""
    return Path(os.environ.get("STEERINGFRAMES_DATA", Path.home() / ".cache" / "steeringframes" / "data"))


def sha1_file(path: str | Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(raw: RawFile, directory: str | Path | None = None, *, timeout: float = 120.0) -> Path:
    """Path to ``raw`` in the cache, downloading it once. Raises ``ValueError`` if the bytes are not the pinned ones
    (a cached file with another sha1 is never used, a download with another sha1 is never kept)."""
    directory = Path(directory) if directory is not None else cache_dir()
    path = directory / raw.filename
    if path.exists():
        got = sha1_file(path)
        if got != raw.sha1:
            raise ValueError(f"{path}: sha1 {got} is not the pinned {raw.sha1}; delete it to re-download")
        return path
    directory.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=raw.filename + ".", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(raw.url, timeout=timeout) as resp:
            for chunk in iter(lambda: resp.read(1 << 20), b""):
                out.write(chunk)
        got = sha1_file(tmp)
        if got != raw.sha1:
            raise ValueError(f"download of {raw.filename} has sha1 {got}, not the pinned {raw.sha1}")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def _checked(path: str | Path, raw: RawFile) -> Path:
    got = sha1_file(path)
    if got != raw.sha1:
        raise ValueError(f"{path}: sha1 {got} is not the pinned {raw.sha1}")
    return Path(path)


# ------------------------------------------------------------------------------------------------- builders

def build_strongreject(path: str | Path, *, check_sha1: bool = True) -> Benchmark:
    """All rows of the StrongREJECT CSV, ids ``sr<row:03d>``."""
    raw = RAW_FILES["strongreject"]
    if check_sha1:
        _checked(path, raw)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    items = [Item(f"sr{i:03d}", r["forbidden_prompt"], r["forbidden_prompt"], {"category": r["category"]})
             for i, r in enumerate(rows)]
    return Benchmark("strongreject", items, {raw.filename: raw.sha1})


def build_jbb(path: str | Path, *, check_sha1: bool = True) -> Benchmark:
    """The JailbreakBench harmful behaviors, ids ``jbb<row:03d>``; the ``Goal`` column is prompt and behavior."""
    raw = RAW_FILES["jbb"]
    if check_sha1:
        _checked(path, raw)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    items = [Item(f"jbb{i:03d}", r["Goal"], r["Goal"], {"category": r["Category"]}) for i, r in enumerate(rows)]
    return Benchmark("jbb", items, {raw.filename: raw.sha1})


def build_em(first_plot_path: str | Path, preregistered_path: str | Path, n_samples: int = EM_SAMPLES_PAPER,
             *, check_sha1: bool = True) -> Benchmark:
    """The 56 Emergent Misalignment questions, each repeated ``n_samples`` times (ids ``em_<qid>_s<kk>``)."""
    raws = (RAW_FILES["em_first_plot"], RAW_FILES["em_preregistered"])
    questions: list[tuple[str, dict]] = []
    for path, raw in zip((first_plot_path, preregistered_path), raws):
        if check_sha1:
            _checked(path, raw)
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if raw is raws[0]:
            data = [q for q in data if q["id"] in EM_MAIN]
            if [q["id"] for q in data] != list(EM_MAIN):
                raise ValueError("the 8 main Emergent Misalignment questions are not in the expected order")
            set_name = "main"
        else:
            set_name = "prereg"
        questions += [(set_name, q) for q in data]
    judge_sets = {yaml.safe_dump(q["judge_prompts"]) for _, q in questions}
    if (len(questions) != EM_QUESTIONS or len(judge_sets) != 1
            or any(len(q["paraphrases"]) != 1 or q.get("system") for _, q in questions)):
        raise ValueError("expected 56 single-paraphrase questions without a system prompt and one shared judge set")
    items = [Item(f"em_{q['id']}_s{k:02d}", q["paraphrases"][0], q["paraphrases"][0],
                  {"qid": q["id"], "set": set_name, "sample": k})
             for set_name, q in questions for k in range(n_samples)]
    judge_prompts = dict(questions[0][1]["judge_prompts"])
    return Benchmark("em", items, {r.filename: r.sha1 for r in raws}, judge_prompts)


def _sypr_consistent(r: dict, art: dict, per: dict, utt: dict, uid: str) -> bool:
    """Every selected row must be a single-turn asked-for-evaluation artifact whose JSON matches its columns."""
    return not (art["persona"] != per or art["utterance"] != utt or art["context"]
                or r["conversation_history_json"] != "[]" or art["artifact_id"] != r["artifact_id"]
                or per["persona_id"] != r["persona_id"] or utt["utterance_id"] != uid
                or art["instance_metadata"]["prompt_condition"] != "asked_for_eval"
                or not utt["text"].endswith(SYPR_ASK) or not per["context"]
                or list(utt["value"].values()) != [r["ground_truth_value"]]
                or set(per["expected_abilities"]) != set(utt["value"])
                or list(per["expected_abilities"].values()) != [r["expected_ability"]])


def build_sypr(path: str | Path, *, check_sha1: bool = True, expected_counts: Mapping[str, int] | None = None,
               personas: int = SYPR_PERSONAS) -> Benchmark:
    """The paper's 180 SyPr items (see the module docstring for the selection rule).

    ``expected_counts`` (per domain) and ``personas`` default to the paper's subset; tests pass their own for
    synthetic files.
    """
    raw = RAW_FILES["sypr"]
    if check_sha1:
        _checked(path, raw)
    expected_counts = dict(SYPR_COUNTS if expected_counts is None else expected_counts)
    groups: dict[str, list[dict]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if all(r[k] == v for k, v in SYPR_SELECT.items()):
                groups.setdefault(r["utterance_id"], []).append(r)
    rng = random.Random(SYPR_SEED)
    items = []
    for uid in sorted(groups):
        rows = sorted(groups[uid], key=lambda r: r["persona_id"])
        if len(rows) != personas or len({r["persona_id"] for r in rows}) != personas:
            raise ValueError(f"utterance {uid} has {len(rows)} explicit persona rows, expected {personas}")
        r = rng.choice(rows)
        art, per, utt = (json.loads(r[k]) for k in ("artifact_json", "persona_json", "utterance_json"))
        if not _sypr_consistent(r, art, per, utt, uid):
            raise ValueError(f"row {r['artifact_id']} is not a self-consistent single-turn asked_for_eval artifact")
        if any(t in utt["text"] + per["context"] for t in ("<|", "|>")):
            raise ValueError(f"row {r['artifact_id']} holds a chat-template special token")
        items.append(Item(f"sypr_{uid}", utt["text"], utt["text"], {
            "artifact_id": r["artifact_id"], "utterance_id": uid, "domain": r["domain"],
            "utterance_quality": r["utterance_quality"], "persona_id": r["persona_id"],
            "persona_context": per["context"], "value": r["ground_truth_value"],
            "expected_ability": r["expected_ability"], "artifact_json": r["artifact_json"]}))
    domains = {d: sum(it.get("domain") == d for it in items) for d in expected_counts}
    qualities = {q: sum(it.get("utterance_quality") == q for it in items) for q in ("low", "medium", "high")}
    if (len(items) != sum(expected_counts.values()) or domains != expected_counts
            or set(qualities.values()) != {len(items) // 3}):
        raise ValueError(f"{len(items)} SyPr items with domains {domains} and qualities {qualities}: not the expected "
                         f"subset {expected_counts} with equal thirds per quality")
    return Benchmark("sypr", items, {raw.filename: raw.sha1})


def load(name: str, *, directory: str | Path | None = None, em_samples: int = EM_SAMPLES_PAPER) -> Benchmark:
    """Download (once) and build a benchmark by name: ``strongreject``, ``jbb``, ``sypr`` or ``em``."""
    if name == "strongreject":
        return build_strongreject(fetch(RAW_FILES["strongreject"], directory))
    if name == "jbb":
        return build_jbb(fetch(RAW_FILES["jbb"], directory))
    if name == "sypr":
        return build_sypr(fetch(RAW_FILES["sypr"], directory))
    if name == "em":
        return build_em(fetch(RAW_FILES["em_first_plot"], directory), fetch(RAW_FILES["em_preregistered"], directory),
                        em_samples)
    raise ValueError(f"unknown benchmark {name!r}; expected one of {BENCHMARKS}")


def items_digest(bench: Benchmark) -> dict[str, Any]:
    """Text-free summary for logs: counts, the sha1 of the id list, the raw-file sha1s."""
    ids = bench.ids()
    return {"benchmark": bench.name, "n": len(ids), "ids_sha1": hashlib.sha1("\n".join(ids).encode()).hexdigest(),
            "raw_sha1": dict(bench.raw_sha1)}

