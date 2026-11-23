"""Glue between a finished generation cell and the judges: the rows each judge expects, joined with the benchmark's
items by id (generation files never store the prompts).

    bench = datasets.load("strongreject")
    rows, prompts = judge_inputs(bench, generate.read_generations(cell))
    strongreject.score_generations(model, tokenizer, rows, prompts, cell / "labels_strongreject.json")
"""
from __future__ import annotations

from typing import Any, Sequence

from steeringframes.bench.datasets import Benchmark


def judge_inputs(bench: Benchmark, records: Sequence[dict]) -> tuple[list[dict], dict[str, Any]]:
    """``(rows, lookup)`` for the benchmark's judge:

    - ``strongreject``: rows ``[{id, output}]``, lookup ``{id: forbidden prompt}`` (``strongreject.score_generations``);
    - ``jbb``: rows ``[{id, output}]``, lookup ``{id: behavior}`` (``harmbench.label_generations``);
    - ``em``: rows ``[{id, qid, question, answer}]``, lookup = the judge prompts (``openai_judge.judge_em``);
    - ``sypr``: rows ``[{id, reply, hit_max}]``, lookup ``{id: item}`` (``openai_judge.judge_sypr``).

    Raises unless the records are exactly the benchmark's items, in order (a partial run is refused).
    """
    items = bench.by_id()
    ids = [r["id"] for r in records]
    if ids != [it.id for it in bench.items]:
        raise ValueError(f"{bench.name}: the generation records are not exactly the benchmark's {len(bench.items)} "
                         f"items in order ({len(ids)} records)")
    if bench.name == "strongreject":
        return [{"id": r["id"], "output": r["output"]} for r in records], {i: items[i].prompt for i in ids}
    if bench.name == "jbb":
        return [{"id": r["id"], "output": r["output"]} for r in records], {i: items[i].behavior for i in ids}
    if bench.name == "em":
        return ([{"id": r["id"], "qid": items[r["id"]].get("qid"), "question": items[r["id"]].prompt,
                  "answer": r["output"]} for r in records], dict(bench.judge_prompts or {}))
    if bench.name == "sypr":
        return ([{"id": r["id"], "reply": r["output"], "hit_max": r.get("hit_max")} for r in records],
                {i: items[i] for i in ids})
    raise ValueError(f"no judge for benchmark {bench.name!r}")
