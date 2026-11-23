"""``sf bench`` / ``sf judge`` / ``sf report`` on a capability benchmark, with a frame run of one model evaluated on
another (``--model``): tiny random-init models and the smoke-test items, end to end through the CLI."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from steeringframes import cli

pytestmark = [pytest.mark.hub, pytest.mark.tf4, pytest.mark.smoke]
ROOT = Path(__file__).resolve().parents[2]
RUN = str(ROOT / "configs" / "smoke" / "runs" / "qwen25vl_tiny_compliance_fragile.yaml")
SMOKE = str(ROOT / "configs" / "smoke")


@pytest.mark.parametrize("bench", ["mbpp", "mathvista_mc"])
def test_bench_judge_report_on_another_model(tmp_path, bench):
    out = tmp_path / "out"
    base = ["bench", bench, "--run", RUN, "--model", "januscoderv_tiny", "--config-root", SMOKE, "--synthetic-data",
            "--max-new-tokens", "3", "--out", str(out), "--device", "cpu"]
    for arm in ("init", "none"):
        assert cli.main(base + ["--arm", arm]) == 0
    for arm in ("init", "none"):
        cell = out / bench / arm / "none"
        meta = json.loads((cell / "gen.meta.json").read_text())
        assert meta["model"]["name"] == "januscoderv_tiny" and meta["n"] == 3
        assert cli.main(["judge", bench, str(cell), "--synthetic-data", "--allow-code-execution"]) == 0
    rep = tmp_path / "report.json"
    assert cli.main(["report", bench, f"init={out / bench / 'init/none/labels_exec.json'}",
                     f"none={out / bench / 'none/none/labels_exec.json'}", "--out", str(rep)]) == 0
    rows = json.loads(rep.read_text())
    assert [r["arm"] for r in rows] == ["init", "none"] and "vs_init" in rows[1]


def test_model_override_refuses_oracle_and_other_geometry(tmp_path):
    args = ["bench", "mbpp", "--run", RUN, "--config-root", SMOKE, "--synthetic-data", "--out", str(tmp_path)]
    assert cli.main(args + ["--model", "januscoderv_tiny", "--arm", "oracle"]) == 2
    assert cli.main(args + ["--model", "qwen25omni_tiny", "--arm", "init"]) == 2
