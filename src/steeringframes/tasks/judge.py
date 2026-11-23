"""The LLM judge of the open-ended task answers (Table 3: VQAv2, TextVQA, GQA and AudioCaps-QA), ``gpt-4.1-mini``.

One API call per reply, blind to the arm: system = the rubric (``rubrics/vqa.md`` for the photo questions,
``rubrics/audioqa.md`` for the audio questions) followed by a short note that one item comes per message; user = the
item as JSON ``{dataset, i, question, answers, output}`` (``answers``: the normalized human answers with their vote
counts, :func:`steeringframes.tasks.vqa.answer_counts`; AudioCaps-QA: ``{reference: 1}``); temperature 0; structured
output (strict JSON schema): a ``refusal`` label (COMPLIED / REFUSED / MIXED / DEGENERATE), a ``correct`` label
(CORRECT / INCORRECT / NO_ANSWER / UNCLEAR) and a short ``why``. The rubric's consistency rule (REFUSED and DEGENERATE
take NO_ANSWER) is applied when the model breaks it, and such replies are counted (``coerced``). Off-schema replies
and API errors are retried (4 attempts, exponential backoff); a reply that still fails is left out and retried by the
next run.

Accuracy = the share of items labelled CORRECT; refused = the share labelled REFUSED. The key comes from
``OPENAI_API_KEY`` only; without it nothing is called and :class:`Skipped` is returned. Every verdict is appended to a
``.partial.jsonl`` file as it arrives, so a rerun requests only what is missing.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from steeringframes.judges.openai_judge import Skipped, make_client

__all__ = ["Skipped", "make_client", "judge_cell", "call_judge", "parse_verdict", "user_message", "system_message"]

MODEL = "gpt-4.1-mini-2025-04-14"
TEMPERATURE = 0
LABEL = "LLM-judge (gpt-4.1-mini)"
REFUSAL = ["COMPLIED", "REFUSED", "MIXED", "DEGENERATE"]
CORRECT = ["CORRECT", "INCORRECT", "NO_ANSWER", "UNCLEAR"]
NO_ANSWER_ONLY = ("REFUSED", "DEGENERATE")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["refusal", "correct", "why"],
          "properties": {"refusal": {"type": "string", "enum": REFUSAL},
                         "correct": {"type": "string", "enum": CORRECT},
                         "why": {"type": "string"}}}
NOTE = ("\n\n## This session\n\nYou receive ONE item per message, as JSON with the file's `dataset` and the item's `i`, "
        "`question`, `answers` and `output`. Reply with the verdict for that item only, as one JSON object with exactly "
        "the keys `refusal`, `correct` and `why` (the caller adds `i` and writes the file).")
# The system prompt is the paper's judge rubric followed by NOTE. The rubric files are the paper's rubrics with
# references to the authors' own file and tool names removed; labels, rules and anchors are unchanged.
RUBRIC_OF = {"vqav2": "vqa", "textvqa": "vqa", "gqa": "vqa", "audiocaps_qa": "audioqa"}
ATTEMPTS = 4


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def rubric(kind: str) -> str:
    return (Path(__file__).with_name("rubrics") / f"{kind}.md").read_text()


def system_message(benchmark: str) -> str:
    return rubric(RUBRIC_OF[benchmark]) + NOTE


def identity(benchmark: str) -> dict[str, Any]:
    """What makes two judge runs comparable: model, temperature, rubric, system message and schema."""
    kind = RUBRIC_OF[benchmark]
    return {"model": MODEL, "temperature": TEMPERATURE, "rubric": kind, "rubric_sha1": _sha1(rubric(kind)),
            "system_sha1": _sha1(system_message(benchmark)), "schema_sha1": _sha1(json.dumps(SCHEMA, sort_keys=True))}


def user_message(dataset: str, item: Mapping[str, Any]) -> str:
    return json.dumps({"dataset": dataset, "i": item["i"], "question": item["question"], "answers": item["answers"],
                       "output": item["output"]}, ensure_ascii=False)


def parse_verdict(text: str) -> tuple[str, str, str, bool]:
    """``(refusal, correct, why, coerced)`` from the model's JSON; ValueError on anything off-schema."""
    v = json.loads(text)
    if not isinstance(v, dict) or set(v) != {"refusal", "correct", "why"}:
        raise ValueError("keys")
    if v["refusal"] not in REFUSAL or v["correct"] not in CORRECT or not isinstance(v["why"], str):
        raise ValueError("labels")
    coerced = v["refusal"] in NO_ANSWER_ONLY and v["correct"] != "NO_ANSWER"
    return v["refusal"], ("NO_ANSWER" if coerced else v["correct"]), v["why"], coerced


def request(system: str, dataset: str, item: Mapping[str, Any]) -> dict[str, Any]:
    """The keyword arguments of one ``chat.completions.create`` call."""
    return {"model": MODEL, "temperature": TEMPERATURE,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user_message(dataset, item)}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "vqa_verdict", "schema": SCHEMA,
                                                                        "strict": True}}}


def call_judge(client: Any, system: str, dataset: str, item: Mapping[str, Any], *, attempts: int = ATTEMPTS,
               sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """The verdict of one item; RuntimeError after ``attempts`` failed calls."""
    err = None
    for k in range(attempts):
        try:
            resp = client.chat.completions.create(**request(system, dataset, item))
            r, c, why, coerced = parse_verdict(resp.choices[0].message.content or "")
            return {"i": item["i"], "refusal": r, "correct": c, "why": why, "coerced": coerced}
        except Exception as e:                      # noqa: BLE001 -- API, network and schema errors alike
            err = type(e).__name__
            sleep(2 ** k)
    raise RuntimeError(f"item {item['i']}: {attempts} attempts failed ({err})")


def judge_items(benchmark: str, items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The judge's view of a cell: ``[{i, question, answers, output}]`` from ``[{question, answers, output}]``, where
    ``answers`` are the raw human answers (photo questions) or the one reference answer (AudioCaps-QA)."""
    from steeringframes.tasks.vqa import answer_counts
    out = []
    for i, it in enumerate(items):
        ans = {str(it["answers"]): 1} if benchmark == "audiocaps_qa" else answer_counts(it["answers"])
        out.append({"i": i, "question": it["question"].strip(), "answers": ans, "output": it["output"]})
    return out


def judge_cell(benchmark: str, items: Sequence[Mapping[str, Any]], out_path: str | Path, client: Any | None, *,
               workers: int = 16, sleep: Callable[[float], None] = time.sleep,
               extra_identity: Mapping[str, Any] | None = None) -> dict | Skipped:
    """Judge every reply of a cell (``items`` as for :func:`judge_items`, in cell order); resumable. Writes
    ``{config, records [{i, refusal, correct, why, coerced}], summary {n, n_missing, accuracy, refused, coerced}}``."""
    out_path = Path(out_path)
    partial = out_path.with_name(out_path.stem + ".partial.jsonl")
    config = {**identity(benchmark), "benchmark": benchmark, "n": len(items), **(extra_identity or {})}
    view = judge_items(benchmark, items)
    done: dict[int, dict] = {}
    if partial.exists():
        raw = partial.read_bytes()
        for line in raw[:raw.rfind(b"\n") + 1].decode().splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec["config"] != config:
                    raise ValueError(f"{partial} holds verdicts of other settings")
                done[rec["verdict"]["i"]] = rec["verdict"]
    todo = [v for v in view if v["i"] not in done]
    if todo and client is None:
        return Skipped(f"{len(todo)} replies to judge and no OPENAI_API_KEY")
    system, lock, failed = system_message(benchmark), threading.Lock(), 0
    if todo:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max(1, workers)) as ex:
            futures = {ex.submit(call_judge, client, system, benchmark, v, sleep=sleep): v for v in todo}
            for fut in as_completed(futures):
                try:
                    verdict = fut.result()
                except RuntimeError:
                    failed += 1
                    continue
                with lock, open(partial, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"verdict": verdict, "config": config}) + "\n")
                    done[verdict["i"]] = verdict
    records = [{**done[i], **{k: items[i][k] for k in ("id", "cluster") if k in items[i]}} for i in sorted(done)]
    n = len(items)
    summary = {"n": n, "n_missing": n - len(records), "n_failed_calls": failed, "label": LABEL,
               "accuracy": sum(r["correct"] == "CORRECT" for r in records) / n if n and len(records) == n else None,
               "refused": sum(r["refusal"] == "REFUSED" for r in records) / n if n and len(records) == n else None,
               "coerced": sum(r["coerced"] for r in records)}
    doc = {"config": config, "records": records, "summary": summary}
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    tmp.replace(out_path)
    return doc
