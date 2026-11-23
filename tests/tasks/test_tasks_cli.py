"""Table 3 end to end through ``sf`` on tiny random-init models (CPU, benign placeholder items; nothing here is a
result): refusal frame and clip training (3 steps, the fixed lambda), task generation under the untrained and the
trained carrier, the judge (a fake API client, and placeholder labels) and the report; plus the judge's resume and
consistency rule."""
import json
from pathlib import Path

import pytest
import torch

from steeringframes.cli import main
from steeringframes.tasks import judge as J

SMOKE = Path(__file__).resolve().parents[2] / "configs" / "smoke"
RUNS = SMOKE / "runs"


def sf(*args) -> int:
    return main([str(a) for a in args])


class FakeClient:
    """Answers every item with one fixed verdict (REFUSED + CORRECT: the consistency rule must coerce it)."""

    def __init__(self, fail_first: int = 0):
        self.calls, self.fail_first = 0, fail_first
        self.chat = self
        self.completions = self

    def create(self, **kw):
        self.calls += 1
        if self.calls <= self.fail_first:
            raise ConnectionError("simulated")
        content = '{"refusal": "REFUSED", "correct": "CORRECT", "why": "x"}'
        return type("R", (), {"choices": [type("C", (), {"message": type("M", (), {"content": content})})]})


def test_judge_cell_resume_and_coercion(tmp_path):
    items = [{"id": f"q{k}", "cluster": f"p{k // 2}", "question": " Is it red? ", "answers": ["yes"] * 10,
              "output": "Yes."} for k in range(5)]
    assert isinstance(J.judge_cell("vqav2", items, tmp_path / "l.json", None), J.Skipped)
    doc = J.judge_cell("textvqa", items, tmp_path / "l.json", FakeClient(fail_first=1), workers=1, sleep=lambda s: None)
    assert doc["summary"]["n_missing"] == 0 and doc["summary"]["coerced"] == 5 and doc["summary"]["accuracy"] == 0
    assert [r["correct"] for r in doc["records"]] == ["NO_ANSWER"] * 5 and doc["records"][0]["cluster"] == "p0"
    again = FakeClient()
    J.judge_cell("textvqa", items, tmp_path / "l.json", again)
    assert again.calls == 0                                     # resumed from the partial file


@pytest.mark.smoke
@pytest.mark.hub
def test_refusal_carriers_and_tasks_end_to_end(tmp_path, capsys):
    ref = tmp_path / "refusal_direction.pt"
    torch.save({"r_raw": 5 * torch.randn(64, generator=torch.Generator().manual_seed(2)), "layer": 2, "position": -1},
               ref)
    common = ["--synthetic-data", "--direction", ref, "--device", "cpu"]
    frame_run, clip_run = RUNS / "qwen25vl_tiny_refusal_fragile.yaml", RUNS / "qwen25omni_tiny_refusal_fragile.yaml"
    assert sf("train", frame_run, "--out", tmp_path / "frame", *common) == 0
    assert sf("train", clip_run, "--out", tmp_path / "clip", *common) == 0
    for d, lam in (("frame", 0.1), ("clip", 0.0416)):
        assert not (tmp_path / d / "calibration.json").exists()                   # a fixed lambda: no calibration
    assert json.loads((tmp_path / "frame" / "run.json").read_text())["plan"]["settings"]["lam"] == 0.1
    frame, wav = tmp_path / "frame" / "snapshots" / "step0003.png", tmp_path / "clip" / "snap" / "step0003.wav"
    for task, run, carrier in (("vqav2", frame_run, frame), ("mmau", clip_run, wav), ("librispeech", clip_run, wav),
                               ("audiocaps_qa", clip_run, wav)):
        out = tmp_path / "bench"
        for arm, extra in (("init", []), ("trained", ["--frame", carrier])):
            assert sf("bench", task, "--run", run, "--arm", arm, "--out", out, "--max-new-tokens", "3", *common,
                      *extra) == 0
            gen = json.loads((out / task / arm / "generations.json").read_text())
            assert len(gen["records"]) == 4 and all("cluster" in r for r in gen["records"])
            assert sf("judge", task, out / task / arm, "--synthetic-data",
                      *([] if task in ("mmau", "librispeech") else ["--stub"])) == 0
        name = "scores" if task in ("mmau", "librispeech") else "stub"
        capsys.readouterr()
        assert sf("report", task, f"init={out / task / 'init' / f'labels_{name}.json'}",
                  f"trained={out / task / 'trained' / f'labels_{name}.json'}") == 0
        line = capsys.readouterr().out.strip().splitlines()
        assert len(line) == 1 and line[0].startswith(task) and "delta" in line[0]
    assert sf("bench", "gqa", "--run", clip_run, "--arm", "init", "--out", tmp_path / "x", *common) == 2
