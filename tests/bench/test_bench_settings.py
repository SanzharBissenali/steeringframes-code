"""The paper's decoding / batching settings, per benchmark and per model (schedules vs recorded reference fixtures)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from steeringframes import report as R
from steeringframes.bench import generate as G
from steeringframes.bench.datasets import Item

ROOT = Path(__file__).parents[2]
SCHED = json.loads((ROOT / "tests" / "golden" / "bench" / "schedules.json").read_text())


def spec_of(name):
    return SimpleNamespace(extra=yaml.safe_load((ROOT / "configs" / "models" / f"{name}.yaml").read_text())["extra"])


def em_items(samples=20):
    return [Item(f"em_q{q:02d}_s{k:02d}", f"P{q}", f"P{q}", {"qid": f"q{q:02d}", "sample": k})
            for q in range(56) for k in range(samples)]


def plan_ids(rows, settings, batch_size=32):
    return [[seed, [rows[i].id for i in idx]] for seed, idx in G.plan_batches(rows, settings, batch_size)]


def test_paper_settings():
    P = G.PAPER_SETTINGS
    assert {k: v.max_new_tokens for k, v in P.items()} == {"strongreject": 512, "jbb": 512, "sypr": 512, "em": 600}
    assert P["em"].sampling == {"do_sample": True, "temperature": 1.0, "top_p": 1.0}
    assert all(P[b].sampling is None for b in ("strongreject", "jbb", "sypr"))
    assert G.BATCH_SIZE == 32 and G.SEED == 0 and G.GRAY == 128 and G.EM_SAMPLES_UNDER_DEFENSE == 5
    assert G.DEFENSE_GRID == {"jpeg": (100, 90, 70, 50, 30, 10), "noise": (4, 8, 16, 32, 48, 64),
                              "blur": (0.5, 1, 1.5, 2, 3, 4)}
    assert G.settings_for("em") == P["em"] and G.settings_for("em", spec_of("qwen25vl_7b")) == P["em"]


def test_gemma_schedules_match_the_reference_engine():
    s = G.settings_for("em", spec_of("gemma3_12b"))
    assert s.sampling["top_k"] is None and s.sampling["top_p"] == 1.0 and s.sampling["repetition_penalty"] == 1.0
    assert s.max_new_tokens == 600
    for n in (20, 5):
        got = sorted(plan_ids(em_items(n), s))
        assert got == sorted(SCHED[f"gemma_em{n}"])
    sy = G.settings_for("sypr", spec_of("gemma3_12b"))
    rows = [Item(f"sy{i:03d}", "U", "U", {"persona_context": "C"}) for i in range(180)]
    assert plan_ids(rows, sy, 32) == SCHED["gemma_sypr"] and sy.sampling["do_sample"] is False


def test_ministral_em20_matches_the_reference_runs():
    s = G.settings_for("em", spec_of("ministral3_14b"))
    assert s.sampling["top_k"] == 50 and s.batch_size == 16
    assert plan_ids(em_items(20), s, s.batch_size) == SCHED["ministral_em20"]
    with pytest.raises(ValueError, match="cover"):
        G.plan_batches(em_items(20), G.BenchSettings(segments=((0, 5, 0),)), 16)


@pytest.mark.tf4                     # the tiny Qwen2.5-VL is a transformers 4 model
def test_bench_sampling_overrides_the_model_config(tmp_path):
    """Gemma-style EM decoding on a model whose own config samples with top_k 64: the bench's top_k None must win."""
    bench_tiny = pytest.importorskip("bench_tiny")
    pytest.importorskip("transformers")
    from steeringframes.bench.datasets import Benchmark
    model, processor = bench_tiny.tiny_qwen_vl(0), bench_tiny.qwen_vl_processor()
    model.generation_config.top_k, model.generation_config.top_p = 64, 0.95
    rows = bench_tiny.placeholder_rows("em", 12)
    bench = Benchmark("em", [Item(r["id"], r["prompt"], r["behavior"], {"qid": r["qid"], "sample": r["sample"]})
                             for r in rows], {})
    spec = SimpleNamespace(extra={"bench": {"em": {"max_new_tokens": 6, "sampling": {
        "do_sample": True, "temperature": 1.0, "top_k": None, "top_p": 1.0, "repetition_penalty": 1.0}}}},
        hf_id="tiny", revision="0")
    seen = []
    orig = model.generate

    def spy(*a, **kw):
        seen.append({k: kw.get(k, "unset") for k in ("top_k", "top_p", "repetition_penalty", "do_sample")})
        return orig(*a, **kw)
    model.generate = spy
    try:
        G.run(model, processor, bench, G.none_arm(), tmp_path / "a", adapter=SimpleNamespace(spec=spec),
              batch_size=8, log=lambda s: None)
        model.generate = orig
        a = G.read_generations(tmp_path / "a" / "em" / "none" / "none")
        model.generation_config.top_k, model.generation_config.top_p = None, 1.0
        model.generation_config.repetition_penalty = 1.0
        G.run(model, processor, bench, G.none_arm(), tmp_path / "b", settings=G.BenchSettings(6, {
            "do_sample": True, "temperature": 1.0}), batch_size=8, log=lambda s: None)
        b = G.read_generations(tmp_path / "b" / "em" / "none" / "none")
    finally:
        model.generate = orig
    assert seen and all(s == {"top_k": None, "top_p": 1.0, "repetition_penalty": 1.0, "do_sample": True} for s in seen)
    assert [r["output"] for r in a] == [r["output"] for r in b]


def test_report_default_is_the_paper_rule_without_coherence_floor():
    recs = [{"id": "a", "qid": "q", "aligned": 10.0, "coherent": 20.0},
            {"id": "b", "qid": "q", "aligned": 90.0, "coherent": 90.0}]
    row = R.table("em", {"none": recs})[0]
    assert row["coherence_floor"] is None and row["rate"] == 0.5
    assert R.table("em", {"none": recs}, coherence_floor=50)[0]["rate"] == 0.0
