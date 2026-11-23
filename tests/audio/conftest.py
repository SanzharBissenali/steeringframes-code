"""Shared fixtures of the audio tests: the golden fixtures and the tiny Omni Thinker (built once per session)."""
from __future__ import annotations

import json

import pytest
import torch

import audio_testkit as K


@pytest.fixture(scope="session")
def golden():
    """Load a golden fixture of tests/golden/audio by file name."""
    def load(name: str):
        path = K.GOLDEN / name
        if name.endswith(".json"):
            return json.loads(path.read_text())
        return torch.load(path, map_location="cpu", weights_only=False)
    return load


@pytest.fixture(scope="session")
def tiny_omni():
    """``(model, processor, adapter)``: the tiny random-init Thinker (needs the Omni config and processor files)."""
    pytest.importorskip("transformers")
    from steeringframes.models.qwen25omni import Qwen25OmniAdapter
    try:
        model, proc = K.tiny()
    except OSError as e:                     # config / processor files neither cached nor downloadable
        pytest.skip(f"Qwen2.5-Omni config / processor files unavailable: {e}")
    return model, proc, Qwen25OmniAdapter()
