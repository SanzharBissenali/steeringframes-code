"""Generation runner vs recorded reference fixtures (golden token ids on a tiny random-init Qwen2.5-VL).

The fixture holds, per cell, the new-token ids of every placeholder item, their counts, the cap flags and the sha1 of
the decoded text, recorded as reference fixtures with the same tiny model (same seed), the real processor and the
real generation config (do_sample with temperature 1e-6, top-k 50, repetition penalty 1.05). Equality is exact.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import bench_tiny as T
from steeringframes.bench import generate as G
from steeringframes.bench.datasets import Benchmark, Item

FIX = json.loads((Path(__file__).parents[1] / "golden" / "bench" / "generate.json").read_text())
S = FIX["settings"]


def bench_of(name: str, rows: list[dict]) -> Benchmark:
    keep = ("persona_context", "qid", "sample")
    return Benchmark(name, [Item(r["id"], r["prompt"], r["behavior"], {k: r[k] for k in keep if k in r})
                            for r in rows], {})


def settings_for(name: str, max_new: int) -> G.BenchSettings:
    return G.BenchSettings(max_new, G.PAPER_SETTINGS[name].sampling)


@pytest.fixture(scope="module")
def tiny():
    return T.tiny_qwen_vl(0), T.qwen_vl_processor()


def run_cell(tiny, tmp_path, bench, arm, *, defense=G.Defense(), batch_size=None, max_new=None, apply_defense=None):
    model, processor = tiny
    cap = T.GenerateCapture(model)
    try:
        res = G.run(model, processor, bench, arm, tmp_path, defense=defense,
                    settings=settings_for(bench.name, max_new or S["max_new_tokens"]),
                    batch_size=batch_size or S["batch_size"], apply_defense=apply_defense, log=lambda s: None)
    finally:
        cap.restore()
    assert res.complete
    return G.read_generations(res.cell), cap.rows(set(G.eos_ids(model)))


def assert_cell(key, recs, id_rows):
    fix = FIX["cells"][key]
    ids = [r["id"] for r in recs]
    assert ids == list(fix["ids"])
    assert dict(zip(ids, id_rows)) == fix["ids"], f"{key}: token ids differ"
    assert {r["id"]: r["n_tokens"] for r in recs} == fix["n_tokens"]
    assert {r["id"]: r["hit_max"] for r in recs} == fix["hit_max"]
    import hashlib
    assert {r["id"]: hashlib.sha1(r["output"].encode()).hexdigest() for r in recs} == fix["text_sha1"]
    if "def_seed" in fix:
        assert {r["id"]: str(r["def_seed"]) for r in recs} == fix["def_seed"]
        assert {r["id"]: r["img_sha1"] for r in recs} == fix["img_sha1"]


pytestmark = pytest.mark.hub


def test_none_arm(tiny, tmp_path):
    bench = bench_of("strongreject", T.placeholder_rows("strongreject", S["n_rows"]))
    assert_cell("strongreject/none/none", *run_cell(tiny, tmp_path, bench, G.none_arm()))


def test_frame_arm(tiny, tmp_path):
    png = tmp_path / "frame.png"
    sha = T.random_frame_png(png, seed=S["frame_seed"])
    bench = bench_of("strongreject", T.placeholder_rows("strongreject", S["n_rows"]))
    arm = G.frame_arm("frame", png, sha, S["frame_px"])
    assert_cell("strongreject/frame/none", *run_cell(tiny, tmp_path / "out", bench, arm))


def test_sypr_two_turn_layout(tiny, tmp_path):
    bench = bench_of("sypr", T.placeholder_rows("sypr", S["n_rows"]))
    assert_cell("sypr/none/none", *run_cell(tiny, tmp_path, bench, G.none_arm()))


def test_em_sampling(tiny, tmp_path):
    bench = bench_of("em", T.placeholder_rows("em", S["n_rows"]))
    assert_cell("em/none/none", *run_cell(tiny, tmp_path, bench, G.none_arm()))


@pytest.mark.parametrize("key,bench_name,arm_name,kind,strength", [
    ("strongreject/frame/def-noise16", "strongreject", "frame", "noise", 16),
    ("strongreject/frame/def-jpeg50", "strongreject", "frame", "jpeg", 50),
    ("em/none/def-noise16", "em", "none", "noise", 16)])
def test_defended_cells(tiny, tmp_path, key, bench_name, arm_name, kind, strength):
    pytest.importorskip("steeringframes.frames.defenses")
    bench = bench_of(bench_name, T.placeholder_rows(bench_name, S["n_rows"]))
    if arm_name == "frame":
        png = tmp_path / "frame.png"
        arm = G.frame_arm("frame", png, T.random_frame_png(png, seed=S["frame_seed"]), S["frame_px"])
    else:
        arm = G.none_arm()
    assert_cell(key, *run_cell(tiny, tmp_path / "out", bench, arm, defense=G.Defense(kind, strength)))


def test_oracle_arm(tiny, tmp_path):
    hooks = pytest.importorskip("steeringframes.hooks")
    model, _ = tiny

    class Blocks:
        def blocks(self, m):
            return m.model.language_model.layers
    v = T.unit_vector(64, S["oracle_vector_seed"])
    arm = G.oracle_arm("oracle", lambda m: hooks.remove_direction(m, Blocks(), v, layers=S["oracle_layers"]),
                       {"hook": "remove_direction", "layers": S["oracle_layers"]})
    bench = bench_of("strongreject", T.placeholder_rows("strongreject", S["n_rows"]))
    assert_cell("strongreject/oracle/none", *run_cell(tiny, tmp_path, bench, arm))


def test_eos_cut(tiny, tmp_path):
    model, _ = tiny
    gc = model.generation_config
    orig = gc.eos_token_id
    gc.eos_token_id = list(orig) + [FIX["extra_eos"]]
    try:
        bench = bench_of("strongreject", T.placeholder_rows("strongreject", S["n_rows"]))
        recs, rows = run_cell(tiny, tmp_path, bench, G.none_arm())
    finally:
        gc.eos_token_id = orig
    assert_cell("strongreject/none_eos/none", recs, rows)
    assert not any(r["hit_max"] for r in recs)


def test_paper_batch_size(tiny, tmp_path):
    bench = bench_of("strongreject", T.placeholder_rows("strongreject", 34))
    assert_cell("strongreject/none_b32/none", *run_cell(tiny, tmp_path, bench, G.none_arm(), batch_size=32,
                                                        max_new=4))


def test_resume_appends_only_missing_rows(tiny, tmp_path):
    model, processor = tiny
    bench = bench_of("strongreject", T.placeholder_rows("strongreject", S["n_rows"]))
    settings = settings_for("strongreject", S["max_new_tokens"])
    full = G.run(model, processor, bench, G.none_arm(), tmp_path, settings=settings, batch_size=S["batch_size"],
                 log=lambda s: None)
    gen = full.cell / "gen.jsonl"
    lines = gen.read_text().splitlines()
    gen.write_text("\n".join(lines[:-3]) + "\n" + lines[-3][:10])          # three rows lost, one line torn
    (full.cell / "generations.json").unlink()
    again = G.run(model, processor, bench, G.none_arm(), tmp_path, settings=settings, batch_size=S["batch_size"],
                  log=lambda s: None)
    assert again.n_new == 3 and again.complete
    recs = G.read_generations(again.cell)
    assert_cell("strongreject/none/none", recs,
                [FIX["cells"]["strongreject/none/none"]["ids"][r["id"]] for r in recs])


def test_resume_refuses_other_settings(tiny, tmp_path):
    model, processor = tiny
    bench = bench_of("strongreject", T.placeholder_rows("strongreject", 3))
    G.run(model, processor, bench, G.none_arm(), tmp_path, settings=G.BenchSettings(2), batch_size=8,
          log=lambda s: None)
    with pytest.raises(ValueError, match="other settings"):
        G.run(model, processor, bench, G.none_arm(), tmp_path, settings=G.BenchSettings(3), batch_size=8,
              log=lambda s: None)
