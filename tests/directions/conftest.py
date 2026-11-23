"""Fixtures for the direction tests: the tiny random Qwen2.5-VL and the golden fixtures."""
from __future__ import annotations

import os
import pytest

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@pytest.fixture(scope="session")
def tiny_vl():
    from _directions_tiny import tiny_vl as build
    return build()


@pytest.fixture(scope="session")
def adapter():
    from steeringframes.models.qwen25vl import Qwen25VLAdapter
    return Qwen25VLAdapter()

