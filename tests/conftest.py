"""Environment gating: the paper's models need two transformers generations (the ``tf4`` and ``tf5`` extras).

A test marked ``tf4`` or ``tf5`` runs only in that environment. The modules listed in ``TF4_ONLY`` compare against
golden fixtures recorded with the tf4 models (Qwen2.5-VL, Qwen2.5-Omni, Ultravox) and are skipped under transformers
5, so ``make test-tf5`` runs the tf5 adapters' tests and every environment-independent test."""
from __future__ import annotations

from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
TF4_ONLY = {
    "audio/test_qwen25omni.py", "audio/test_train.py", "audio/test_train_schedule.py", "audio/test_ultravox.py",
    "audio/test_ultravox_train.py", "bench/test_audio_inputs.py", "bench/test_bench_generate.py",
    "directions/test_refusal.py", "directions/test_sandbag.py", "models/test_qwen25vl.py",
    "test_smoke_pipeline.py", "train/test_golden_train.py", "train/test_smoke.py",
    "train/test_refusal_frame.py", "audio/test_refusal_clip.py", "tasks/test_tasks_cli.py",
}


def installed_env() -> str | None:
    try:
        import transformers
    except ImportError:
        return None
    return "tf5" if int(transformers.__version__.split(".")[0]) >= 5 else "tf4"


def pytest_configure(config):
    config.addinivalue_line("markers", "tf4: needs the tf4 environment (transformers 4.x)")
    config.addinivalue_line("markers", "tf5: needs the tf5 environment (transformers 5.x)")


def pytest_collection_modifyitems(config, items):
    env = installed_env()
    if env is None:
        return
    for item in items:
        try:
            rel = Path(str(item.fspath)).resolve().relative_to(TESTS).as_posix()
        except ValueError:
            continue
        want = "tf4" if rel in TF4_ONLY else None
        for name in ("tf4", "tf5"):
            if item.get_closest_marker(name) is not None:
                want = name
        if want is not None and want != env:
            item.add_marker(pytest.mark.skip(reason=f"needs the {want} environment (installed: {env})"))
