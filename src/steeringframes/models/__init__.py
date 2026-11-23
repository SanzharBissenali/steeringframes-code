"""Model adapters (one per family) and the registry that maps a config name to its adapter."""
from steeringframes.models.registry import default_spec, get_adapter, names, register

__all__ = ["default_spec", "get_adapter", "names", "register"]
