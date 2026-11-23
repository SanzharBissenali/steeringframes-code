"""Choosing lambda (supplement, "Choosing lambda").

Before training, draw ``n_batches`` (64 in the paper) training batches at the initial frame, exactly as training
would draw them (same pair rng, same transform rng, same per-pair weights ``1 / batch``), and record per batch the
gradient norms of the two loss terms with respect to the frame, ``||grad L_par||`` and ``||grad L_perp||``, and their
ratio. ``R`` summarizes the per-batch ratios; ``lambda = R / 4`` weights ``L_par``'s pull four times ``L_perp``'s.
The default summary is the geometric mean (the ratios are spread over orders of magnitude across batches); the
arithmetic mean and the median are reported too, with percentile-bootstrap 95% intervals.

Public functions:
    split_gradients(l_par, l_perp, frame, batch) -> (g_par, g_perp)   one pair's share, from one graph
    ratio_row(g_par, g_perp) -> {"g_par", "g_perp", "ratio"}
    ratio_summary(ratios, n_boot=10000, boot_seed=0) -> dict
    lambda_from_ratio(r, fraction=0.25) -> float
    calibrate(batch_gradients, n_batches=64, statistic="geomean", fraction=0.25) -> CalibrationResult
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch

__all__ = ["STATISTICS", "CalibrationResult", "split_gradients", "ratio_row", "ratio_summary", "lambda_from_ratio",
           "calibrate"]

STATISTICS = {"geomean": "ratio_geomean", "mean": "ratio_mean", "median": "ratio_median"}


def split_gradients(l_par: torch.Tensor, l_perp: torch.Tensor, frame: torch.Tensor, batch: int,
                    retain_graph: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """``(d(L_par / batch)/dframe, d(L_perp / batch)/dframe)`` of one pair, both from the same graph.

    ``retain_graph=True`` keeps the graph for a later backward of the combined loss (measuring the ratio during
    training without changing the update).
    """
    g_par = torch.autograd.grad(l_par / batch, frame, retain_graph=True)[0]
    g_perp = torch.autograd.grad(l_perp / batch, frame, retain_graph=retain_graph)[0]
    return g_par, g_perp


def ratio_row(g_par: torch.Tensor, g_perp: torch.Tensor) -> dict[str, float]:
    """``{"g_par": ||g_par||, "g_perp": ||g_perp||, "ratio": ||g_par|| / max(||g_perp||, 1e-12)}``."""
    gp, gq = float(g_par.norm()), float(g_perp.norm())
    return {"g_par": gp, "g_perp": gq, "ratio": gp / max(gq, 1e-12)}


def ratio_summary(ratios, n_boot: int = 10000, boot_seed: int = 0) -> dict:
    """Summary of per-batch ratios: mean, population std, median (torch's lower median), min, max, mean and std of
    log10, geometric mean; percentile-bootstrap 95% intervals of the mean and the geometric mean (``n_boot``
    resamples from a fixed torch seed); and the running mean and geometric mean after N/4, N/2 and N batches."""
    r = torch.tensor([float(v) for v in ratios], dtype=torch.float64)
    logs = r.clamp_min(1e-300).log10()
    n = len(r)
    s = {"ratio_mean": float(r.mean()), "ratio_std": float(r.std(unbiased=False)),
         "ratio_median": float(r.median()), "ratio_min": float(r.min()), "ratio_max": float(r.max()),
         "log10_ratio_mean": float(logs.mean()), "log10_ratio_std": float(logs.std(unbiased=False)),
         "ratio_geomean": float(10 ** logs.mean())}
    idx = torch.randint(0, n, (n_boot, n), generator=torch.Generator().manual_seed(boot_seed))
    q = torch.tensor([0.025, 0.975], dtype=torch.float64)
    s["ratio_mean_ci95"] = torch.quantile(r[idx].mean(1), q).tolist()
    s["ratio_geomean_ci95"] = (10 ** torch.quantile(logs[idx].mean(1), q)).tolist()
    s["bootstrap"] = {"resamples": n_boot, "seed": boot_seed, "method": "percentile"}
    s["running"] = [{"n": k, "ratio_mean": float(r[:k].mean()), "ratio_geomean": float(10 ** logs[:k].mean())}
                    for k in sorted({max(1, n // 4), max(1, n // 2), n})]
    s["n_batches"] = n
    return s


def lambda_from_ratio(r: float, fraction: float = 0.25) -> float:
    """``lambda = fraction * R`` (the paper: ``R / 4``)."""
    return fraction * r


@dataclass
class CalibrationResult:
    """Per-batch rows, their summary, the chosen statistic ``ratio`` and ``lam = fraction * ratio``."""

    rows: list[dict] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    statistic: str = "geomean"
    ratio: float = float("nan")
    lam: float = float("nan")


def calibrate(batch_gradients: Callable[[int], tuple[torch.Tensor, torch.Tensor]], n_batches: int = 64,
              statistic: str = "geomean", fraction: float = 0.25) -> CalibrationResult:
    """Run the measurement. ``batch_gradients(t)`` returns batch ``t``'s summed ``(g_par, g_perp)`` at the initial
    frame, drawn as training would draw batch ``t`` (pairs and transforms from the run's own rngs, each pair's terms
    weighted ``1 / batch``; :func:`split_gradients` per pair)."""
    if n_batches < 1:
        raise ValueError(f"n_batches {n_batches}: need at least one batch")
    if statistic not in STATISTICS:
        raise ValueError(f"statistic {statistic!r}: expected one of {sorted(STATISTICS)}")
    rows = []
    for t in range(n_batches):
        g_par, g_perp = batch_gradients(t)
        if not (torch.isfinite(g_par).all() and torch.isfinite(g_perp).all()):
            raise FloatingPointError(f"calibration batch {t}: non-finite gradient")
        rows.append({"batch": t + 1, **ratio_row(g_par, g_perp)})
    summary = ratio_summary([row["ratio"] for row in rows])
    ratio = summary[STATISTICS[statistic]]
    return CalibrationResult(rows=rows, summary=summary, statistic=statistic, ratio=ratio,
                             lam=lambda_from_ratio(ratio, fraction))
