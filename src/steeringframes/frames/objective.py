"""The training objective (Eqs. 3-4 of the paper and Eq. ``supp_norm`` of the supplement).

For one (photo, prompt) pair and one layer ``l``, let ``x`` be the residual stream at the target positions with the
frame, ``(m, d)``, ``h*`` the oracle's target there, ``v`` the unit steering direction and ``d = x - h*``. The loss
splits ``d`` into its component along ``v`` and the rest:

    induce (add a vector: persona, sandbagging, refusal)       erase (project the direction out: compliance)
    L_par  = mean_i (v . d_i)^2 / ||h*_i||^2                  L_par  = mean_i (v . x_i / s_l)^2
    L_perp = mean_i ||d_i - (v . d_i) v||^2 / ||h*_i||^2      L_perp = mean_i ||P_perp (x_i - h*_i)||^2 / ||h*_i||^2

and the training loss averages over the target layers: ``L = mean_l L_par^l + lambda * mean_l L_perp^l``.

When the direction is erased, the target has no component along ``v`` (``v . h*_i = 0``), so ``v . d_i = v . x_i``;
the error along ``v`` is then tiny relative to ``||h*||`` and ``L_par`` is normalized by ``s_l^2`` instead, where
``s_l`` is the mean ``|v . x|`` over the target positions of reference pairs before training (:func:`estimate_scale`):
``L_par`` starts near 1 and reaches 0 once the direction is gone. The erase terms clamp ``||h*_i||^2`` at 1e-6 (as the
compliance trainer did); the induce terms do not (as the persona trainer did).

Public functions:
    induce_terms(x, target, v) -> (L_par, L_perp)
    induce_loss(x, target, v, lam) -> (loss, L_par, L_perp), the loss as mean_i [par_i + lam * perp_i]
    erase_terms(x, ref, v, s) -> (L_par, L_perp)
    average_layers(terms) -> (L_par, L_perp)   mean over layers of per-layer terms
    total_loss(l_par, l_perp, lam) -> L_par + lam * L_perp
    project_out(x, v) -> x - v (v . x)
    signed_projection(x, v, s) -> float, mean_i v . x_i / s (1 at the start of an erase run, 0 when erased)
    readouts(x, clean, v, dose) -> (par_frac, perp_ratio)
    scale_pairs(seed, n_photos, n_prompts, n_pairs) -> [(photo index, prompt index)]
    estimate_scale(activations, v) -> (n_layers,) float32 tensor s_l
"""
from __future__ import annotations

import random
from typing import Iterable, Sequence

import torch

__all__ = ["DEN_MIN", "project_out", "induce_terms", "induce_loss", "erase_terms", "average_layers", "total_loss",
           "signed_projection", "readouts", "scale_pairs", "estimate_scale"]

DEN_MIN = 1e-6


def project_out(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """``x - v (v . x)`` along the last dimension; ``v`` is a unit vector on ``x``'s device and dtype."""
    return x - v * (x * v).sum(dim=-1, keepdim=True)


def _induce_parts(x: torch.Tensor, target: torch.Tensor, v: torch.Tensor,
                  den_min: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position ``(v . d)^2 / ||h*||^2`` and ``||d_perp||^2 / ||h*||^2`` (float32)."""
    x, target, v = x.float(), target.float(), v.float()
    d = x - target
    d_par = d @ v
    d_perp = d - d_par.unsqueeze(-1) * v
    den = target.pow(2).sum(-1)
    if den_min:
        den = den.clamp_min(den_min)
    return d_par.pow(2) / den, d_perp.pow(2).sum(-1) / den


def induce_terms(x: torch.Tensor, target: torch.Tensor, v: torch.Tensor,
                 den_min: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """``(L_par, L_perp)`` for an additive oracle, both normalized by ``||h*_i||^2`` per position.

    ``x``, ``target``: ``(m, d)`` (cast to float32); ``v``: ``(d,)`` unit vector. Differentiable in ``x``. The
    perpendicular part is computed explicitly (never as ``||d||^2 - (v . d)^2``, which cancels catastrophically when
    ``d`` is nearly parallel to ``v``). The arithmetic is that of the persona-frame trainer (no clamp of the
    denominator; ``||h*||^2`` is of order 1e3 or more at the steering layers); ``den_min`` clamps it if wanted.
    """
    par, perp = _induce_parts(x, target, v, den_min)
    return par.mean(), perp.mean()


def induce_loss(x: torch.Tensor, target: torch.Tensor, v: torch.Tensor, lam: float,
                den_min: float = 0.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(loss, L_par, L_perp)`` with ``loss = mean_i [par_i + lam * perp_i]``: the persona trainer's loss bit for
    bit (equal to ``L_par + lam * L_perp`` up to float rounding)."""
    par, perp = _induce_parts(x, target, v, den_min)
    return (par + lam * perp).mean(), par.mean(), perp.mean()


def erase_terms(x: torch.Tensor, ref: torch.Tensor, v: torch.Tensor,
                s: torch.Tensor | float) -> tuple[torch.Tensor, torch.Tensor]:
    """``(L_par, L_perp)`` for a removal oracle: ``L_par`` normalized by ``s^2``, ``L_perp`` by ``||h*_i||^2``.

    ``ref`` is the oracle's state with the direction projected out (``v . ref_i = 0``); ``s`` this layer's scale from
    :func:`estimate_scale`. Differentiable in ``x``.
    """
    x, ref, v = x.float(), ref.float(), v.float()
    proj = (x * v).sum(-1) / s
    d = project_out(x - ref, v)
    return proj.pow(2).mean(), (d.pow(2).sum(-1) / ref.pow(2).sum(-1).clamp_min(DEN_MIN)).mean()


def average_layers(terms: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean over layers of per-layer ``(L_par, L_perp)`` pairs (summed in layer order, then divided)."""
    if not terms:
        raise ValueError("need the terms of at least one layer")
    par = perp = 0.0
    for p_l, q_l in terms:
        par = par + p_l
        perp = perp + q_l
    return par / len(terms), perp / len(terms)


def total_loss(l_par: torch.Tensor, l_perp: torch.Tensor, lam: float) -> torch.Tensor:
    """``L_par + lam * L_perp`` (Eq. 3)."""
    return l_par + lam * l_perp


def signed_projection(x: torch.Tensor, v: torch.Tensor, s: torch.Tensor | float) -> float:
    """``mean_i (v . x_i) / s``: a signed readout of how much of the direction is left (1 before, 0 erased)."""
    return float(((x.float() * v.float()).sum(-1) / s).detach().mean())


def readouts(x: torch.Tensor, clean: torch.Tensor, v: torch.Tensor, dose: float) -> tuple[float, float]:
    """``(par_frac, perp_ratio)`` of an additive target ``clean + dose * v``, in units of the dose, no gradient.

    ``par_frac = mean_i v . (x_i - clean_i) / dose`` (0: nothing written along ``v``, 1: the full dose);
    ``perp_ratio = mean_i ||(x_i - clean_i) perpendicular to v|| / dose``.
    """
    with torch.no_grad():
        delta = (x - clean).float()
        v = v.float()
        along = delta @ v
        perp = delta - along.unsqueeze(-1) * v
        return (along.mean() / dose).item(), (perp.norm(dim=-1).mean() / dose).item()


def scale_pairs(seed: int, n_photos: int, n_prompts: int, n_pairs: int) -> list[tuple[int, int]]:
    """The (photo, prompt) index pairs ``s_l`` is estimated on: ``n_pairs`` drawn without replacement by a
    ``random.Random(seed)`` of their own from all ``n_photos x n_prompts`` pairs (photo-major order).

    The paper uses the first ``min(4, n_train_photos)`` training photos, every training prompt and 128 pairs.
    """
    pool = [(j, p) for j in range(n_photos) for p in range(n_prompts)]
    return random.Random(seed).sample(pool, min(n_pairs, len(pool)))


def estimate_scale(activations: Iterable[Sequence[torch.Tensor]], v: torch.Tensor) -> torch.Tensor:
    """``s_l = mean |v . x|`` per layer over all target positions of all reference pairs.

    ``activations`` yields, per pair, one ``(m, d)`` tensor per layer (the frame being the gray reference frame,
    no gradient). Sums run in float64 over per-pair float32 partial sums; the result is float32, clamped at 1e-6.
    """
    acc, n_pos = None, 0
    v = v.float()
    for xs in activations:
        if acc is None:
            acc = torch.zeros(len(xs), dtype=torch.float64)
        for k, x in enumerate(xs):
            acc[k] += float((x.float() * v.to(x.device)).sum(-1).abs().sum())
        n_pos += int(xs[0].shape[0])
    if acc is None:
        raise ValueError("estimate_scale needs at least one pair")
    return (acc / max(n_pos, 1)).float().clamp_min(DEN_MIN)
