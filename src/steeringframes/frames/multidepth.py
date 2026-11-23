"""Multi-depth persona targets: the frame matches the addition oracle at the steering layer AND deeper in the network.

A frame trained only at the steering layer ``L`` can write the oracle's shift ``dose * v_hat`` there while its other,
unconstrained changes cancel that shift a few blocks later. A run may therefore also match the oracle deeper in the
network: ``train.loss_depths: [L, L + 6]`` compares the steering layer and the layer six blocks deeper.

The oracle at a deeper depth ``D > L`` is obtained by forking the reference forward: the reference (the photo in the
neutral, gray frame; no hook) runs to block ``D``; its input to block ``L`` gets ``dose * v_hat`` added at the target
positions ``P`` (what the oracle writes there: the last prompt token and the teacher-forced reply tokens), and blocks
``L .. D-1`` are re-run on it with the reference's own attention masks and position embeddings. This is the oracle's
state at ``D`` on the same token sequence, without a second full forward.

Loss. Per depth ``l`` and row ``p`` of ``P``, with the clean state ``c``, the oracle ``o`` and the frame's state ``x``:
``d = o - c`` (the oracle's own shift; exactly ``dose * v_hat`` at ``L``), ``u = d / ||d||``, ``e = x - o``,

    L_par^l  = mean_p (e_p . u_p)^2 / n_p,        L_perp^l = mean_p ||e_p - (e_p . u_p) u_p||^2 / n_p,
    n_p = max(||d_p||^2, floor_l),                floor_L = 0,  floor_D = (0.1 dose)^2,

so each depth is measured in units of the oracle's own shift there; the floor keeps a row whose propagated shift is
tiny from dominating. The terms are SUMMED over the depths (not averaged): ``L_par = sum_l L_par^l`` and
``L_perp = sum_l L_perp^l``, and the trainer's ``L_par + lambda * L_perp`` is the sum over depths of each depth's
``L_par^l + lambda * L_perp^l``.

Readouts: ``par_frac`` / ``perp_ratio`` at ``L`` (as for :class:`~steeringframes.frames.targets.AdditionOracle`), and
per deeper depth ``track_<D> = sum_p (x_p - c_p) . d_p / sum_p ||d_p||^2`` (1 = the oracle's shift reproduced).

:class:`MultiDepthOracle` has the oracle interface of :mod:`steeringframes.frames.targets` (``student``, ``target``,
``terms``, ``describe``), so :func:`steeringframes.frames.train.train` trains against it unchanged.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from steeringframes.frames import objective
from steeringframes.frames.targets import Targets, TextItem
from steeringframes.interfaces import ModelAdapter

NORM_FLOOR = 0.1               # deeper depths: per-row normalizer >= (NORM_FLOOR * dose)^2
TINY = 1e-30


def depth_terms(x: torch.Tensor, clean: torch.Tensor, oracle: torch.Tensor,
                floor2: float = 0.0) -> tuple[torch.Tensor, torch.Tensor, float]:
    """``(L_par^l, L_perp^l, track)`` at one depth (module docstring); ``x`` carries the gradient.

    ``x``, ``clean``, ``oracle``: ``(m, d)`` float32. ``floor2`` is the floor of the per-row normalizer."""
    d = oracle - clean
    dd = (d * d).sum(-1)
    n2 = dd.clamp_min(max(floor2, TINY))
    u = d / dd.clamp_min(TINY).sqrt().unsqueeze(-1)
    e = x - oracle
    e_par = (e * u).sum(-1)
    e_perp = e - e_par.unsqueeze(-1) * u
    par, perp = e_par.pow(2) / n2, e_perp.pow(2).sum(-1) / n2
    with torch.no_grad():
        track = (((x - clean) * d).sum() / (d * d).sum()).item()
    return par.mean(), perp.mean(), track


class _Stop(Exception):
    pass


@dataclass
class MultiDepthOracle:
    """Add ``alpha * v`` at ``hidden_states[layer]`` (positions ``P``); targets at ``layer`` and at each of
    ``depths`` (deeper layers), each in units of the oracle's own shift there.

    ``v`` is the raw steering vector (``dose = alpha * ||v||``)."""

    v: torch.Tensor
    layer: int
    alpha: float
    depths: Sequence[int]
    floor: float = NORM_FLOOR
    kind: str = field(default="add_multidepth", init=False)

    def __post_init__(self) -> None:
        v = torch.as_tensor(self.v).float().flatten().cpu()
        self.v = v
        self.v_hat = v / v.norm()
        self.dose = float(self.alpha) * v.norm().item()
        self.layer = int(self.layer)
        self.depths = sorted(set(int(d) for d in self.depths))
        if not self.depths or self.depths[0] <= self.layer:
            raise ValueError(f"depths {self.depths} must be non-empty and deeper than layer {self.layer}")
        self.layers = [self.layer] + list(self.depths)

    # ------------------------------------------------------------------------------------------- states

    def student(self, adapter: ModelAdapter, model: Any, item: TextItem,
                media: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        """The frame's states at ``P`` of every depth (with gradient), one forward stopped at the deepest."""
        hs = adapter.hidden_states(model, item.text, media, self.layers)
        pos = item.positions
        return [hs[l][pos.to(hs[l].device)].float() for l in self.layers]

    def target(self, adapter: ModelAdapter, model: Any, item: TextItem, media: dict[str, torch.Tensor]) -> Targets:
        """The oracle's states at ``P`` (``states``) and the clean ones (``clean``), per depth; no gradient.

        One reference forward to the deepest depth keeps the input of block ``layer`` and the call arguments of
        blocks ``layer .. deepest - 1``; the fork re-runs those blocks on the shifted input."""
        blocks = adapter.blocks(model)
        lo, hi = self.layer, self.depths[-1]
        kept: dict[str, Any] = {"args": {}}

        def keep(l):
            def hook(module, args, kwargs):
                h = args[0] if args else kwargs["hidden_states"]
                if l == lo:
                    kept["h"] = h.detach().clone()
                kept["args"][l] = (tuple(args[1:]), dict(kwargs) if args else
                                   {k: v for k, v in kwargs.items() if k != "hidden_states"})
            return hook

        handles = [blocks[l].register_forward_pre_hook(keep(l), with_kwargs=True) for l in range(lo, hi)]
        try:
            with torch.no_grad():
                hs = adapter.hidden_states(model, item.text, media, self.layers)
        finally:
            for h in handles:
                h.remove()
        pos = item.positions.to(kept["h"].device)
        clean = [hs[l][pos].float() for l in self.layers]
        add = self.dose * self.v_hat.to(clean[0].device)
        oracle = [clean[0] + add.float()]
        h = kept["h"].clone()
        h[:, pos, :] += add.to(h.dtype)
        with torch.no_grad():
            for l in range(lo, hi):
                args, kwargs = kept["args"][l]
                out = blocks[l](h, *args, **kwargs)
                h = out[0] if isinstance(out, tuple) else out
                if l + 1 in self.depths:
                    oracle.append(h[0, pos].float())
        return Targets(oracle, clean=clean)

    # ------------------------------------------------------------------------------------------- loss

    def terms(self, xs: Sequence[torch.Tensor], tgt: Targets) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """``(L_par, L_perp, readouts)``, each term summed over the depths (module docstring)."""
        par = perp = 0.0
        stats: dict[str, float] = {}
        for k, (l, x, o, c) in enumerate(zip(self.layers, xs, tgt.states, tgt.clean)):
            floor2 = 0.0 if k == 0 else (self.floor * self.dose) ** 2
            p_l, q_l, track = depth_terms(x, c, o, floor2)
            par = par + p_l
            perp = perp + q_l
            stats[f"L_par_{l}"], stats[f"L_perp_{l}"] = float(p_l), float(q_l)
            if k:
                stats[f"track_{l}"] = track
        pf, pr = objective.readouts(xs[0], tgt.clean[0], self.v_hat.to(xs[0].device), self.dose)
        stats.update(L_par=float(par), L_perp=float(perp), par_frac=pf, perp_ratio=pr)
        return par, perp, stats

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind, "layer": self.layer, "depths": list(self.depths), "alpha": self.alpha,
                "dose": self.dose, "floor": self.floor,
                "v_sha": hashlib.sha1(self.v.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()}


def check_fork(adapter: ModelAdapter, model: Any, oracle: MultiDepthOracle, item: TextItem,
               media: dict[str, torch.Tensor]) -> float:
    """Max over ``P`` and depths of ``||fork - hooked|| / ||oracle shift||``: the forked oracle against a full
    forward with ``dose * v_hat`` added at ``P`` of the input of block ``layer`` (a pre-hook). They agree up to the
    model dtype's rounding (a start-up check)."""
    tgt = oracle.target(adapter, model, item, media)
    pos = item.positions
    blocks = adapter.blocks(model)

    def add_hook(module, args, kwargs):
        h = (args[0] if args else kwargs["hidden_states"]).clone()
        h[:, pos.to(h.device), :] += (oracle.dose * oracle.v_hat).to(h.device, h.dtype)
        return ((h,) + tuple(args[1:]), kwargs) if args else (args, dict(kwargs, hidden_states=h))

    handle = blocks[oracle.layer].register_forward_pre_hook(add_hook, with_kwargs=True)
    try:
        with torch.no_grad():
            hs = adapter.hidden_states(model, item.text, media, oracle.depths)
    finally:
        handle.remove()
    err = 0.0
    for k, l in enumerate(oracle.depths, start=1):
        full = hs[l][pos.to(hs[l].device)].float()
        shift = (tgt.states[k] - tgt.clean[k]).norm(dim=-1).clamp_min(TINY)
        err = max(err, float(((tgt.states[k] - full).norm(dim=-1) / shift).max()))
    return err
