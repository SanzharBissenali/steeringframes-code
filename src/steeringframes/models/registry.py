"""Model registry: config name -> adapter class and its pinned default spec.

Entries are import paths, resolved on first use: an adapter module is imported only when its model is requested, so
a model family that needs the other transformers generation (the ``tf5`` extra) never breaks an environment that
does not have it. A model config (``configs/models/<name>.yaml``) names its registry key and may override fields of
the default spec.
"""
from __future__ import annotations

import importlib
from dataclasses import replace
from typing import Any, Callable

from steeringframes.interfaces import ModelAdapter, ModelSpec

# name -> (module, adapter class name, default spec name)
_ENTRIES: dict[str, tuple[str, str, str]] = {
    "qwen25vl_7b": ("steeringframes.models.qwen25vl", "Qwen25VLAdapter", "QWEN25VL_7B"),
    "qwen25omni_7b": ("steeringframes.models.qwen25omni", "Qwen25OmniAdapter", "SPEC"),
    "ministral3_14b": ("steeringframes.models.ministral3", "Ministral3Adapter", "MINISTRAL3_14B"),
    "gemma3_12b": ("steeringframes.models.gemma3", "Gemma3Adapter", "GEMMA3_12B"),
    "ultravox05_8b": ("steeringframes.models.ultravox", "UltravoxAdapter", "SPEC"),
    "januscoderv_7b": ("steeringframes.models.qwen25vl_finetunes", "Qwen25VLFinetuneAdapter", "JANUSCODERV_7B"),
    "vl_rethinker_7b": ("steeringframes.models.qwen25vl_finetunes", "Qwen25VLFinetuneAdapter", "VL_RETHINKER_7B"),
}
_LOADED: dict[str, tuple[Callable[[ModelSpec], ModelAdapter], ModelSpec]] = {}


def register(name: str, adapter_cls: Callable[[ModelSpec], ModelAdapter], spec: ModelSpec) -> None:
    """Add a model at run time (e.g. a user's own adapter); refuses to replace an existing name."""
    if name in _ENTRIES or name in _LOADED:
        raise ValueError(f"model {name!r} is already registered")
    if spec.name != name:
        raise ValueError(f"spec.name {spec.name!r} != registry name {name!r}")
    _LOADED[name] = (adapter_cls, spec)


def names() -> list[str]:
    """Registered model names, sorted."""
    return sorted(set(_ENTRIES) | set(_LOADED))


def _load(name: str) -> tuple[Callable[[ModelSpec], ModelAdapter], ModelSpec]:
    if name not in _LOADED:
        if name not in _ENTRIES:
            raise KeyError(f"unknown model {name!r}; registered: {names()}")
        module, cls_name, spec_name = _ENTRIES[name]
        mod = importlib.import_module(module)
        cls, spec = getattr(mod, cls_name), getattr(mod, spec_name)
        if spec.name != name:
            raise RuntimeError(f"{module}.{spec_name}.name is {spec.name!r}, registered as {name!r}")
        _LOADED[name] = (cls, spec)
    return _LOADED[name]


def default_spec(name: str) -> ModelSpec:
    """The pinned default spec of a registered model."""
    return _load(name)[1]


def get_adapter(name: str, **overrides: Any) -> ModelAdapter:
    """The adapter for ``name``, its spec optionally overridden field by field (e.g. ``dtype="float32"``)."""
    cls, spec = _load(name)
    return cls(replace(spec, **overrides) if overrides else spec)
