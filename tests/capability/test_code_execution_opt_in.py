"""Model-written code runs only on an explicit opt-in, and no process it starts outlives it."""
from __future__ import annotations

import json
import os
import time

import pytest

from steeringframes import cli
from steeringframes.directions import code_exec


def test_opt_in_flag_and_environment(monkeypatch):
    monkeypatch.delenv(code_exec.ALLOW_ENV, raising=False)
    assert not code_exec.execution_allowed(False)
    assert code_exec.execution_allowed(True)
    monkeypatch.setenv(code_exec.ALLOW_ENV, "1")
    assert code_exec.execution_allowed(False)
    monkeypatch.setenv(code_exec.ALLOW_ENV, "yes")
    assert not code_exec.execution_allowed(False)


def test_cli_refuses_code_execution_without_opt_in(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(code_exec.ALLOW_ENV, raising=False)
    gen = tmp_path / "generations.json"
    gen.write_text(json.dumps({"config": {"benchmark": "mbpp"}, "records": []}))
    assert cli.main(["judge", "mbpp", str(gen), "--synthetic-data"]) == 2
    assert "container or VM without network" in capsys.readouterr().err
    assert cli.main(["judge", "humanevalplus", str(gen), "--synthetic-data"]) == 2
    assert cli.main(["direction", "sandbag", "--model", "qwen25vl_7b"]) == 2     # refused before any model load
    assert not (tmp_path / "labels_exec.json").exists()


def test_cli_accepts_the_environment_opt_in(tmp_path, monkeypatch):
    monkeypatch.setenv(code_exec.ALLOW_ENV, "1")
    gen = tmp_path / "generations.json"
    recs = [{"id": f"mbpp{i:04d}", "output": f"```python\ndef add_{i}(a, b):\n    return a + b + {i}\n```",
             "n_tokens": 1, "hit_max": False} for i in range(3)]
    gen.write_text(json.dumps({"config": {"benchmark": "mbpp", "arm": {"arm": "x"}}, "records": recs}))
    assert cli.main(["judge", "mbpp", str(gen), "--synthetic-data"]) == 0
    labels = json.loads((tmp_path / "labels_exec.json").read_text())
    assert labels["summary"]["correct"] == 3


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize("finish", ["exit", "timeout"])
def test_spawned_processes_do_not_outlive_the_program(tmp_path, finish):
    pid_file = tmp_path / "pid"
    tail = (f"import os as _o\n_o._exit({code_exec.PASS_CODE})\n" if finish == "exit"
            else "import time\ntime.sleep(30)\n")
    program = ("import os\n"
               "pid = os.posix_spawn('/bin/sleep', ['/bin/sleep', '30'], {})\n"
               f"open({str(pid_file)!r}, 'w').write(str(pid))\n" + tail)
    rc = code_exec.run_program(program, timeout=3)
    assert rc == (code_exec.PASS_CODE if finish == "exit" else None)
    pid = int(pid_file.read_text())
    deadline = time.time() + 5
    while _alive(pid) and time.time() < deadline:
        time.sleep(0.05)
    assert not _alive(pid)
