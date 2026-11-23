"""Difference of means (Eq. 1 of the paper).

A steering direction contrasts inputs that show a behaviour (D+) with inputs that do not (D-):

    v_l = mean_{s in D+} h_l(s) - mean_{s in D-} h_l(s)

where ``h_l(s)`` is the residual stream of input ``s`` at layer ``l``, either at one token position (the refusal
direction keeps one candidate per position) or averaged over a span of positions (persona and sandbagging directions
average over the reply tokens). Layer ``l`` follows the package convention: ``hidden_states[l]`` is the INPUT of
decoder block ``l`` and ``hidden_states[0]`` is the embedding output.

Everything here is float32 on the CPU: activation norms grow by orders of magnitude with depth, and float16 overflows on
the deepest layers of some models, which would silently poison a mean.
"""
from __future__ import annotations

from typing import Sequence

import torch


def unit(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """``v / ||v||`` as a flat float32 CPU tensor. Raises on a (near) zero vector: there is no direction to use."""
    v = torch.as_tensor(v).float().flatten().cpu()
    n = v.norm()
    if n < eps:
        raise ValueError("the vector has (near) zero norm; it defines no direction")
    return v / n


def span_mean(hidden_states: Sequence[torch.Tensor], start: int, end: int | None = None) -> torch.Tensor:
    """Mean over token positions ``start:end`` of every layer, shape ``(n_layers + 1, hidden)``, float32 CPU.

    ``hidden_states`` is the tuple a forward pass returns with ``output_hidden_states=True`` for ONE sequence
    (each entry ``(1, seq, hidden)``). Each layer is cast to float32 before averaging.
    """
    return torch.stack([h[0, start:end].float().mean(0) for h in hidden_states]).cpu()


def tail(hidden_states: Sequence[torch.Tensor], n_positions: int) -> torch.Tensor:
    """The last ``n_positions`` token positions of every layer, shape ``(n_layers + 1, n_positions, hidden)``.

    Slot order is chronological: slot 0 is token ``-n_positions`` and the last slot is token ``-1``
    (see :func:`tail_offsets`).
    """
    return torch.stack([h[0, -n_positions:].float().cpu() for h in hidden_states])


def tail_offsets(n_positions: int) -> list[int]:
    """Token offsets that label the slots of :func:`tail`: ``[-n_positions, ..., -2, -1]``."""
    return list(range(-n_positions, 0))


def difference_of_means(positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
    """Eq. 1: mean over the examples (dim 0) of ``positive`` minus the same mean of ``negative``.

    Both are stacks of per-example activations with the same trailing shape, e.g. ``(N, n_layers + 1, hidden)`` or
    ``(N, n_layers + 1, n_positions, hidden)``. The two sets may have different sizes.
    """
    if positive.shape[1:] != negative.shape[1:]:
        raise ValueError(f"shape mismatch: {tuple(positive.shape)} vs {tuple(negative.shape)}")
    if len(positive) == 0 or len(negative) == 0:
        raise ValueError("both sets need at least one example")
    return positive.mean(dim=0) - negative.mean(dim=0)


def mean_of_paired_differences(pairs: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    """Mean over pairs of ``positive - negative``. With paired examples (one reply under each of two system
    prompts) this equals Eq. 1 over the kept pairs; it is computed pair by pair, in the order given."""
    if not pairs:
        raise ValueError("no pairs")
    return torch.stack([p - n for p, n in pairs]).mean(0)
