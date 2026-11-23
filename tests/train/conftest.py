"""Fixtures for the training tests: the tiny random-init Qwen2.5-VL and the golden fixtures of the reference
trainers."""
from pathlib import Path

import pytest
import torch

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "qwen25vl"


@pytest.fixture(scope="session")
def tiny_qwen():
    from steeringframes.models.qwen25vl import tiny_random_model
    return tiny_random_model(n_layers=4, seed=0)


@pytest.fixture(scope="session")
def golden_train():
    return torch.load(GOLDEN / "train.pt", weights_only=False)
