"""Benchmark items vs recorded reference fixtures.

The fixture holds only counts and sha1s of every item (id, prompt, behavior and fields), recorded from the reference
builders on their copies of the same pinned raw files; the hub tests download the files at the pinned revisions and
compare. The SyPr selection rule is also checked offline on a synthetic file.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import bench_tiny as T
from steeringframes.bench import datasets as D

FIX = json.loads((Path(__file__).parents[1] / "golden" / "bench" / "datasets.json").read_text())


def digest(bench: D.Benchmark) -> dict:
    keys = FIX["fields"][bench.name]
    ids = bench.ids()
    return {"n": len(ids), "ids_sha1": hashlib.sha1("\n".join(ids).encode()).hexdigest(),
            "item_sha1": [hashlib.sha1(json.dumps([it.id, it.prompt, it.behavior, {k: it.fields[k] for k in keys}],
                                                  sort_keys=True).encode()).hexdigest() for it in bench.items]}


def test_sypr_selection_rule_on_a_synthetic_file(tmp_path):
    path = tmp_path / "sypr.jsonl"
    T.write_synthetic_sypr(path)
    bench = D.build_sypr(path, check_sha1=False)
    want = FIX["sypr_synthetic"]
    assert [[it.get("utterance_id"), it.get("persona_id"), it.get("artifact_id")] for it in bench.items] \
        == want["selected"]
    assert [it.get("value") for it in bench.items] == want["value"]
    assert [it.get("expected_ability") for it in bench.items] == want["expected"]


def test_fetch_checks_sha1(tmp_path):
    src = tmp_path / "src.csv"
    src.write_bytes(b"a,b\n1,2\n")
    good = D.RawFile("x.csv", src.as_uri(), hashlib.sha1(src.read_bytes()).hexdigest(), "test", "none")
    path = D.fetch(good, tmp_path / "cache")
    assert path.read_bytes() == src.read_bytes()
    assert D.fetch(good, tmp_path / "cache") == path                   # cached
    bad = D.RawFile("y.csv", src.as_uri(), "0" * 40, "test", "none")
    with pytest.raises(ValueError, match="sha1"):
        D.fetch(bad, tmp_path / "cache")
    assert not (tmp_path / "cache" / "y.csv").exists()
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="sha1"):
        D.fetch(good, tmp_path / "cache")


def test_pinned_sources():
    assert set(D.RAW_FILES) == {"strongreject", "jbb", "em_first_plot", "em_preregistered", "sypr"}
    for raw in D.RAW_FILES.values():
        assert len(raw.sha1) == 40 and "/main/" not in raw.url and raw.url.startswith("https://")


@pytest.mark.hub
@pytest.mark.parametrize("name", ["strongreject", "jbb"])
def test_harmful_benchmarks_match_reference_items(name):
    assert digest(D.load(name)) == FIX[name]


@pytest.mark.hub
def test_em_matches_reference_items():
    bench = D.load("em")
    want = dict(FIX["em"])
    prompts = want.pop("judge_prompts_sha1")
    assert digest(bench) == want
    assert {k: hashlib.sha1(v.encode()).hexdigest() for k, v in bench.judge_prompts.items()} == prompts
    five = D.load("em", em_samples=5)
    assert len(five.items) == 56 * 5 and five.items[0].id.endswith("_s00") and five.items[4].id.endswith("_s04")


@pytest.mark.hub
@pytest.mark.slow
def test_sypr_matches_reference_items():
    assert digest(D.load("sypr")) == FIX["sypr"]                      # downloads a ~520 MB file once
