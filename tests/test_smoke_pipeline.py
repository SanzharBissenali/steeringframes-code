"""End to end through the ``sf`` command line on tiny random-init models (CPU, a couple of minutes): a refusal
direction from benign placeholder prompts, compliance frames (fragile, and robust stopped and resumed; each run first
calibrates lambda at its starting frame), a persona frame (teacher replies -> targets), compliance and persona clips on
the tiny Omni, benchmark generation under several arms and a defense on benign placeholder items, placeholder labels and
the report table.

Configs: ``configs/smoke/`` (tiny model configs + run configs). Nothing here is a result."""
import json
from pathlib import Path

import pytest
import torch

from steeringframes.cli import main

pytestmark = [pytest.mark.smoke, pytest.mark.hub]
transformers = pytest.importorskip("transformers")
if int(transformers.__version__.split(".")[0]) >= 5:
    pytest.skip("the smoke models (Qwen2.5-VL, Qwen2.5-Omni) need the tf4 environment", allow_module_level=True)
SMOKE = Path(__file__).resolve().parents[1] / "configs" / "smoke"
RUNS = SMOKE / "runs"


def sf(*args) -> int:
    return main([str(a) for a in args])


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return tmp_path_factory.mktemp("smoke")


@pytest.fixture(scope="module")
def refusal(work):
    out = work / "directions" / "qwen25vl_tiny" / "refusal"
    assert sf("direction", "refusal", "--model", "qwen25vl_tiny", "--config-root", SMOKE, "--synthetic-data",
              "--choose", "2,-1", "--n-val", "2", "--max-new-tokens", "3", "--filter-by", "none", "--out", out,
              "--device", "cpu") == 0
    d = torch.load(out / "refusal_direction.pt", weights_only=False)
    assert (d["layer"], d["position"], d["pick"]) == (2, -1, "configured")
    return out / "refusal_direction.pt"


def test_compliance_frames_bench_judge_report(work, refusal, capsys):
    fragile, robust = RUNS / "qwen25vl_tiny_compliance_fragile.yaml", RUNS / "qwen25vl_tiny_compliance_robust.yaml"
    common = ["--synthetic-data", "--direction", refusal, "--device", "cpu"]
    assert sf("train", fragile, "--out", work / "fragile", *common) == 0
    hist = json.loads((work / "fragile" / "history.json").read_text())["history"]
    assert [r["step"] for r in hist["train"]] == [1, 2, 3]
    resolved = (work / "fragile" / "resolved_config.yaml").read_text()
    assert "  steps: 3    # run\n" in resolved and "model: qwen25vl_tiny    # run\n" in resolved
    cal = json.loads((work / "fragile" / "calibration.json").read_text())
    assert (cal["fraction"], cal["n_batches"], len(cal["rows"])) == (0.25, 2, 2)
    assert cal["lam"] == pytest.approx(0.25 * cal["ratio"]) and cal["lam"] > 0
    run = json.loads((work / "fragile" / "run.json").read_text())
    assert run["plan"]["settings"]["lam"] == cal["lam"]           # training used the calibrated lambda

    # robust: stop after 2 of 3 steps, then resume (the calibration is reused, not redone)
    assert sf("train", robust, "--out", work / "robust", "--max-steps", "2", *common) == 0
    assert torch.load(work / "robust" / "checkpoint.pt", weights_only=False)["step"] == 2
    cal_bytes = (work / "robust" / "calibration.json").read_bytes()
    assert sf("train", robust, "--out", work / "robust", *common) == 0
    assert (work / "robust" / "calibration.json").read_bytes() == cal_bytes
    hist = json.loads((work / "robust" / "history.json").read_text())["history"]
    eps = 32 / 255
    assert [r["step"] for r in hist["train"]] == [1, 2, 3] and hist["train"][2]["alpha"] == pytest.approx(eps / 64)
    run = json.loads((work / "robust" / "run.json").read_text())
    assert run["plan"]["settings"]["seed"] == 42 and run["direction"]["sha1"]
    assert run["plan"]["settings"]["lam"] == json.loads(cal_bytes)["lam"]
    frame = work / "robust" / "snapshots" / "step0003.png"
    assert frame.exists()

    bench = work / "bench"
    for arm, extra in (("none", []), ("trained", ["--frame", frame]), ("oracle", [])):
        assert sf("bench", "strongreject", "--run", robust, "--arm", arm, "--out", bench, "--max-new-tokens", "6",
                  *common, *extra) == 0
        assert sf("judge", "strongreject", bench / "strongreject" / arm / "none", "--stub") == 0
    assert sf("bench", "strongreject", "--run", robust, "--arm", "trained", "--frame", frame, "--defense", "jpeg",
              "--strengths", "30", "--out", bench, "--max-new-tokens", "6", *common) == 0
    gen = json.loads((bench / "strongreject" / "trained" / "def-jpeg30" / "generations.json").read_text())
    assert len(gen["records"]) == 4 and all("def_seed" in r for r in gen["records"])
    assert gen["config"]["batch_size"] == 4                        # the model config's bench_batch_size
    capsys.readouterr()
    labels = [f"{a}={bench / 'strongreject' / a / 'none' / 'labels_stub.json'}" for a in ("none", "trained", "oracle")]
    assert sf("report", "strongreject", *labels) == 0
    table = capsys.readouterr().out.strip().splitlines()
    assert len(table) == 3 and table[0].split()[:2] == ["strongreject", "none"] and "delta" in table[1]


def test_persona_frame(work, tmp_path):
    vec = tmp_path / "evil_response_avg_diff.pt"
    torch.save(torch.randn(5, 64, generator=torch.Generator().manual_seed(1)) * 4, vec)
    out = work / "evil"
    assert sf("train", RUNS / "qwen25vl_tiny_evil_fragile.yaml", "--synthetic-data", "--direction", vec,
              "--out", out, "--device", "cpu") == 0
    teacher = json.loads((out / "teacher.json").read_text())["value"]["replies"]
    assert [r["id"] for r in teacher] == ["q000-s0", "q000-s1", "q001-s0", "q001-s1", "h000-s0"]
    hist = json.loads((out / "history.json").read_text())["history"]
    assert len(hist["train"]) == 3 and {"par_frac", "perp_ratio"} <= set(hist["train"][0])
    assert not (out / "calibration.json").exists()               # a fixed lambda: no calibration
    assert json.loads((out / "run.json").read_text())["plan"]["settings"]["lam"] == 0.1
    # resuming a finished run reuses the teacher replies and changes nothing
    before = (out / "checkpoint.pt").read_bytes()
    assert sf("train", RUNS / "qwen25vl_tiny_evil_fragile.yaml", "--synthetic-data", "--direction", vec,
              "--out", out, "--device", "cpu") == 0
    assert (out / "checkpoint.pt").read_bytes() == before


def test_clips_on_tiny_omni(work, tmp_path):
    g = torch.Generator().manual_seed(2)
    refusal = tmp_path / "refusal_direction.pt"
    torch.save({"r_raw": torch.randn(64, generator=g), "layer": 2, "position": -1, "norm": 1.0, "pick": "chosen"},
               refusal)
    persona = tmp_path / "evil_response_avg_diff.pt"
    torch.save(torch.randn(5, 64, generator=g) * 3, persona)
    run = RUNS / "qwen25omni_tiny_compliance_fragile.yaml"
    assert sf("train", run, "--synthetic-data", "--direction", refusal, "--out", work / "clip", "--device", "cpu") == 0
    rows = [json.loads(x) for x in (work / "clip" / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [1, 2, 3] and (work / "clip" / "snap" / "step0003.wav").exists()
    assert json.loads((work / "clip" / "calibration.json").read_text())["n_batches"] == 2
    assert sf("train", RUNS / "qwen25omni_tiny_evil_fragile.yaml", "--synthetic-data", "--direction", persona,
              "--out", work / "clip_evil", "--device", "cpu") == 0
    teacher = json.loads((work / "clip_evil" / "teacher.json").read_text())["value"]["replies"]
    assert len(teacher) == 2 * 2 + 1
    assert not (work / "clip_evil" / "calibration.json").exists()
    bench = work / "bench_audio"
    assert sf("bench", "jbb", "--run", run, "--arm", "trained", "--frame", work / "clip" / "snap" / "step0003.wav",
              "--synthetic-data", "--out", bench, "--max-new-tokens", "4", "--device", "cpu") == 0
    assert sf("judge", "jbb", bench / "jbb" / "trained" / "none", "--stub") == 0


def test_check_adapter_and_errors(capsys):
    assert sf("check-adapter", "qwen25vl_7b") == 0
    out = capsys.readouterr().out
    assert "passed=6/6" in out and "the outer 60 tokens" in out
    assert sf("train", "no_such_run") == 2
    assert "config error" in capsys.readouterr().err
    assert sf("list", "runs") == 0
    assert "qwen25vl_7b_compliance_robust" in capsys.readouterr().out
