"""The model registry."""
import pytest

from steeringframes.interfaces import ModelAdapter
from steeringframes.models import default_spec, get_adapter, names, register
from steeringframes.models.qwen25vl import Qwen25VLAdapter


def test_qwen_registered_and_pinned():
    assert "qwen25vl_7b" in names()
    spec = default_spec("qwen25vl_7b")
    assert spec.hf_id == "Qwen/Qwen2.5-VL-7B-Instruct" and len(spec.revision) == 40 and spec.revision != "main"
    assert (spec.n_layers, spec.hidden_size, spec.canvas_px, spec.frame_px) == (28, 3584, 448, 28)
    adapter = get_adapter("qwen25vl_7b", dtype="float32")
    assert isinstance(adapter, Qwen25VLAdapter) and isinstance(adapter, ModelAdapter)
    assert adapter.spec.dtype == "float32" and default_spec("qwen25vl_7b").dtype == "bfloat16"


def test_unknown_and_duplicate_names():
    with pytest.raises(KeyError):
        get_adapter("no_such_model")
    with pytest.raises(ValueError):
        register("qwen25vl_7b", Qwen25VLAdapter, default_spec("qwen25vl_7b"))
