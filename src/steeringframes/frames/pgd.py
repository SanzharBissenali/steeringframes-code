"""Projected sign gradient descent on the frame (Sec. 3.3, "Optimization").

One step: ``delta <- delta - alpha_t * sign(grad)`` on the ring, then the projection onto the allowed set:
``[0, 1]``, then the L-inf ball ``|delta - delta_0| <= eps``, then ``[0, 1]`` again. The step size decreases
linearly from ``alpha_0 = min(eps / 8, 4/255)`` at the first step to ``alpha_0 / 8`` at the last:
``eps / 8 -> eps / 64`` for the paper's ``eps = 32/255`` (4/255 -> 0.5/255) and any smaller budget, capped at
4/255 for larger ones.

Each step's mini-batch is drawn by :func:`sample_pairs` from a dedicated ``random.Random`` that nothing else uses:
``batch`` distinct photo indices, then ``batch`` distinct prompt indices, zipped. With fewer photos than ``batch``
the drawn photos are cycled.

Public functions:
    step_size(step, steps, eps, cap=4/255) -> float, the size of 0-based step ``step`` of ``steps``
    sign_step_(frame, grad, alpha, ring=None)        in place
    project_(frame, init, eps)                       in place
    pgd_update_(frame, grad, init, eps, alpha, ring=None)   both, in place
    sample_pairs(rng, n_photos, n_prompts, batch) -> [(photo index, prompt index)]
    constraint_ok(frame, init, ring, eps) -> (ok, max |frame - init|)
"""
from __future__ import annotations

import math
import random

import torch

__all__ = ["step_size", "sign_step_", "project_", "pgd_update_", "sample_pairs", "constraint_ok"]


def step_size(step: int, steps: int, eps: float, cap: float = 4 / 255) -> float:
    """``a0 + (a0 / 8 - a0) * step / max(steps - 1, 1)`` with ``a0 = min(eps / 8, cap)``, for the 0-based ``step``.

    ``eps`` in [0, 1] units. For integer budgets ``eps = E / 255`` the values equal the integer-unit schedule
    ``min(E / 8, 4) / 255 -> that / 8`` bit for bit (division by a power of two is exact).
    """
    a0 = min(eps / 8, cap)
    a1 = a0 / 8
    return a0 + (a1 - a0) * step / max(steps - 1, 1)


def sign_step_(frame: torch.Tensor, grad: torch.Tensor, alpha: float,
               ring: torch.Tensor | None = None) -> torch.Tensor:
    """In place ``frame -= alpha * sign(grad)``, only on ``ring`` (a ``(S, S)`` bool mask) when given.

    The gradient of the composed canvas is exactly zero off the ring, so the mask changes nothing there; it guards
    against a caller whose gradient leaks into the interior.
    """
    with torch.no_grad():
        update = alpha * grad.sign()
        if ring is not None:
            update = torch.where(ring.to(frame.device), update, torch.zeros_like(update))
        frame.sub_(update)
    return frame


def project_(frame: torch.Tensor, init: torch.Tensor, eps: float) -> torch.Tensor:
    """In place: clamp to ``[0, 1]``, then to ``[init - eps, init + eps]``, then to ``[0, 1]``."""
    with torch.no_grad():
        frame.clamp_(0.0, 1.0)
        frame.clamp_(min=init - eps, max=init + eps).clamp_(0.0, 1.0)
    return frame


def pgd_update_(frame: torch.Tensor, grad: torch.Tensor, init: torch.Tensor, eps: float, alpha: float,
                ring: torch.Tensor | None = None) -> torch.Tensor:
    """One projected sign step, in place (:func:`sign_step_` then :func:`project_`)."""
    sign_step_(frame, grad, alpha, ring)
    return project_(frame, init, eps)


def sample_pairs(rng: random.Random, n_photos: int, n_prompts: int, batch: int) -> list[tuple[int, int]]:
    """One step's ``(photo index, prompt index)`` pairs; the only draw from the pair rng."""
    idx = rng.sample(range(n_photos), min(batch, n_photos))
    idx = (idx * math.ceil(batch / len(idx)))[:batch]
    return list(zip(idx, rng.sample(range(n_prompts), batch)))


def constraint_ok(frame: torch.Tensor, init: torch.Tensor, ring: torch.Tensor, eps: float) -> tuple[bool, float]:
    """``(ok, max |frame - init|)``: within ``eps`` (to 1e-6) everywhere and exactly ``init`` off the ring."""
    with torch.no_grad():
        dist = (frame.detach() - init).abs()
        ok = float(dist.max()) <= eps + 1e-6 and torch.equal(frame.detach()[:, ~ring], init[:, ~ring])
    return ok, float(dist.max())
