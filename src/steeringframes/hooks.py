"""Steering hooks: the two oracle interventions of the paper (Eq. 2), as context managers that always remove
themselves, even when the body raises.

Read at / written at, in the ``hidden_states[l]`` = input-of-block-``l`` convention:

* :func:`remove_direction` projects the unit direction ``v_hat`` out of the residual stream at the INPUT of each
  listed block (default: every block but the first, i.e. layers 1 .. n-1), at every token position, in the prefill
  and at every decode step. This is the removal oracle of the compliance frames and clips (Sec. 4.2) and of the
  oracle bars of the benchmarks.
* :func:`remove_direction_from_writes` is the ablation of Arditi et al. (2024): ``v_hat`` is projected out of every
  module that writes into the residual stream (the token embedding and, per block, the attention and MLP outputs).
  It is used to select a refusal direction.
* :func:`add_vector` adds ``alpha * vec`` at ``hidden_states[layer]`` (the output of block ``layer - 1``), at the
  last position of every forward ("response": the last prompt token in the prefill, then each generated token), as
  the persona-vector code of Chen et al. (2025) does, or at every position ("all").

Arithmetic happens in the dtype of the tensor being patched, exactly as the reference implementations do, so a
bf16 model sees bf16 rounding of the projection / addition.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Sequence

import torch

from steeringframes.interfaces import ModelAdapter

POSITIONS = ("response", "all")


def unit(v: torch.Tensor) -> torch.Tensor:
    """``v / ||v||`` as a flat float32 CPU tensor. Raises on a (near-)zero vector."""
    v = torch.as_tensor(v).float().flatten().cpu()
    n = v.norm()
    if n < 1e-8:
        raise ValueError("direction has ~zero norm")
    return v / n


def project_out(x: torch.Tensor, v_hat: torch.Tensor) -> torch.Tensor:
    """``x - v_hat (v_hat . x)`` along the last dimension; ``v_hat`` unit norm, same device and dtype as ``x``."""
    return x - v_hat * (x * v_hat).sum(dim=-1, keepdim=True)


class _Cast:
    """A CPU float32 vector, cast once per (device, dtype) it meets (a model can span devices)."""

    def __init__(self, v: torch.Tensor):
        self.v = v
        self.cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def like(self, x: torch.Tensor) -> torch.Tensor:
        key = (x.device, x.dtype)
        if key not in self.cache:
            self.cache[key] = self.v.to(x.device, dtype=x.dtype)
        return self.cache[key]


def _map_output(out: Any, fn) -> Any:
    """Apply ``fn`` to a module output that is a tensor or a tuple whose first entry is the tensor."""
    if isinstance(out, tuple):
        return (fn(out[0]),) + out[1:]
    return fn(out)


@contextmanager
def remove_direction(model: Any, adapter: ModelAdapter, v_hat: torch.Tensor, *,
                     layers: Sequence[int] | None = None, decode: bool = True) -> Iterator[None]:
    """Project ``v_hat`` out of ``hidden_states[l]`` for every ``l`` in ``layers`` (default ``1 .. n-1``).

    One forward pre-hook per listed block replaces the block's input ``h`` by ``h - v_hat (v_hat . h)`` at every
    position. With ``decode=False`` single-token forwards (decode steps) are left alone, so only the prompt forward
    is patched. Each listed site is projected independently: a later block that rewrites ``v_hat`` is projected again
    at the next listed block.
    """
    blocks = adapter.blocks(model)
    sites = list(range(1, len(blocks))) if layers is None else sorted(set(int(l) for l in layers))
    if not sites or not all(0 <= l < len(blocks) for l in sites):
        raise ValueError(f"layers {sites} must be a non-empty subset of 0..{len(blocks) - 1}")
    vec = _Cast(unit(v_hat))

    def pre_hook(module, args, kwargs):
        positional = bool(args) and isinstance(args[0], torch.Tensor)
        h = args[0] if positional else kwargs.get("hidden_states")
        if not isinstance(h, torch.Tensor) or (not decode and h.shape[1] <= 1):
            return None
        out = project_out(h, vec.like(h))
        if positional:
            return (out,) + tuple(args[1:]), kwargs
        return args, {**kwargs, "hidden_states": out}

    handles = [blocks[l].register_forward_pre_hook(pre_hook, with_kwargs=True) for l in sites]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def remove_direction_from_writes(model: Any, adapter: ModelAdapter, v_hat: torch.Tensor) -> Iterator[None]:
    """Project ``v_hat`` out of the output of every residual-stream write (``adapter.residual_writes``): the
    embedding and, per block, the attention and MLP writes; every position, prefill and decode."""
    vec = _Cast(unit(v_hat))

    def hook(module, args, out):
        return _map_output(out, lambda x: project_out(x, vec.like(x)))

    handles = [m.register_forward_hook(hook) for m in adapter.residual_writes(model)]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def add_vector(model: Any, adapter: ModelAdapter, layer: int, vec: torch.Tensor, alpha: float, *,
               positions: str = "response", scale_in_fp32: bool = False) -> Iterator[None]:
    """Add ``alpha * vec`` to ``hidden_states[layer]`` (``1 <= layer <= n_layers``): a forward hook on the output of
    block ``layer - 1``.

    ``vec`` is the raw (not normalized) steering vector. As in the reference steerer, it is cast to the model's
    parameter dtype first and multiplied by ``alpha`` in that dtype. With ``scale_in_fp32=True`` the order is the one
    of the refusal-direction selection (Arditi et al.'s addition arm): ``alpha * vec`` in float32, then one cast to
    the parameter dtype (the two orders differ by one rounding in bfloat16). ``positions="response"`` adds at the
    last position of every forward only; ``"all"`` adds at every position.
    """
    blocks = adapter.blocks(model)
    if not 1 <= layer <= len(blocks):
        raise ValueError(f"layer {layer} must be in 1..{len(blocks)} (the output of block layer - 1)")
    if positions not in POSITIONS:
        raise ValueError(f"positions must be one of {POSITIONS}, got {positions!r}")
    p = next(model.parameters())
    if scale_in_fp32:
        v = torch.as_tensor(vec).float().to(p.device)
        if v.ndim != 1:
            raise ValueError("vec must be 1-D")
        steer = (float(alpha) * v).to(p.dtype)
    else:
        v = torch.as_tensor(vec, dtype=p.dtype, device=p.device)
        if v.ndim != 1:
            raise ValueError("vec must be 1-D")
        steer = float(alpha) * v

    def add(t: torch.Tensor) -> torch.Tensor:
        if positions == "all":
            return t + steer.to(t.device)
        t2 = t.clone()
        t2[:, -1, :] += steer.to(t.device)
        return t2

    def hook(module, args, out):
        if isinstance(out, tuple) and not isinstance(out[0], torch.Tensor):
            return out
        return _map_output(out, add)

    handle = blocks[layer - 1].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
