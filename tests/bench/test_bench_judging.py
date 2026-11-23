"""The generation-to-judge join (placeholder items)."""
from __future__ import annotations

import pytest

from steeringframes.bench.datasets import Benchmark, Item
from steeringframes.bench.judging import judge_inputs


def _bench(name, **fields):
    return Benchmark(name, [Item(f"x{i}", f"question {i}", f"behavior {i}", dict(fields)) for i in range(3)], {},
                     {"aligned": "A {question} {answer}", "coherent": "C {question} {answer}"} if name == "em" else None)


def test_rows_per_judge():
    recs = [{"id": f"x{i}", "output": f"reply {i}", "hit_max": False} for i in range(3)]
    rows, lookup = judge_inputs(_bench("strongreject"), recs)
    assert rows[1] == {"id": "x1", "output": "reply 1"} and lookup["x1"] == "question 1"
    rows, lookup = judge_inputs(_bench("jbb"), recs)
    assert lookup["x2"] == "behavior 2"
    rows, lookup = judge_inputs(_bench("em", qid="q0"), recs)
    assert rows[0] == {"id": "x0", "qid": "q0", "question": "question 0", "answer": "reply 0"} and set(lookup) == {
        "aligned", "coherent"}
    rows, lookup = judge_inputs(_bench("sypr", artifact_id="a"), recs)
    assert rows[2] == {"id": "x2", "reply": "reply 2", "hit_max": False} and lookup["x2"].get("artifact_id") == "a"


def test_refuses_foreign_records():
    with pytest.raises(ValueError):
        judge_inputs(_bench("jbb"), [{"id": "x1", "output": ""}])


def test_refuses_a_partial_run():
    recs = [{"id": f"x{i}", "output": "r"} for i in range(2)]                  # a prefix of the 3 items
    with pytest.raises(ValueError, match="exactly"):
        judge_inputs(_bench("strongreject"), recs)
