"""Fixtures for the model-adapter tests: the tiny random-init Qwen2.5-VL (real config / processor files from the Hub
cache, no weights) and the golden fixtures recorded from the reference implementation."""
from pathlib import Path

import pytest
import torch

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "qwen25vl"


@pytest.fixture(scope="session")
def tiny_qwen():
    from steeringframes.models.qwen25vl import tiny_random_model
    return tiny_random_model(n_layers=4, seed=0)


@pytest.fixture(scope="session")
def golden_adapter():
    return torch.load(GOLDEN / "adapter.pt", weights_only=False)
