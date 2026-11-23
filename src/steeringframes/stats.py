"""Statistics used for every interval and paired test in the paper.

All resampling uses Python's ``random.Random(seed)`` and draws indices in a fixed order, so the same inputs and seed
give the same interval on every machine. Defaults follow the paper: 10,000 resamples, seed 0, 95% percentile
intervals.

- ``bootstrap_mean_ci``: percentile bootstrap of a mean (StrongREJECT scores, SyPr scores, per-question
  Emergent Misalignment rates).
- ``paired_bootstrap``: mean paired difference ``x - y`` and its percentile interval (one resample of the items is
  applied to both arms).
- ``wilson``: Wilson score interval of a rate (JailbreakBench attack success rate).
- ``mcnemar_exact``: two-sided exact McNemar test on the discordant pairs of two binary label sets.
- ``joint_boot_mean``: mean over items of the per-item mean over several columns (e.g. three models answering the
  same prompts), with one resample of the items applied to every column.
- ``sign_flip_p``: two-sided sign-flip permutation p-value for a mean paired difference of zero.
"""
from __future__ import annotations

import math
import random
from typing import Sequence

N_BOOT = 10_000
SEED = 0
Z95 = 1.959963984540054


def _percentile_interval(sorted_means: Sequence[float], n_boot: int) -> tuple[float, float]:
    """The 2.5% and 97.5% order statistics of ``n_boot`` sorted resampled means."""
    return sorted_means[int(0.025 * n_boot)], sorted_means[int(0.975 * n_boot) - 1]


def _resampled_means(values: Sequence[float], n_boot: int, seed: int) -> list[float]:
    """Sorted means of ``n_boot`` resamples (with replacement) of ``values``; index draws in a fixed order."""
    n, rng = len(values), random.Random(seed)
    return sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))


def bootstrap_mean_ci(values: Sequence[float], n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    """95% percentile bootstrap interval of ``mean(values)``."""
    if not values:
        raise ValueError("bootstrap_mean_ci needs at least one value")
    return _percentile_interval(_resampled_means(list(values), n_boot, seed), n_boot)


def paired_bootstrap(x: Sequence[float], y: Sequence[float], n_boot: int = N_BOOT,
                     seed: int = SEED) -> tuple[float, tuple[float, float]]:
    """``(mean(x - y), 95% interval)``; ``x[i]`` and ``y[i]`` must be the same item."""
    if len(x) != len(y) or not x:
        raise ValueError("paired_bootstrap needs two equal, non-empty sequences")
    d = [a - b for a, b in zip(x, y)]
    return sum(d) / len(d), _percentile_interval(_resampled_means(d, n_boot, seed), n_boot)


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for ``k`` successes out of ``n`` (``(0, 1)`` when ``n == 0``)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p: ``Binomial(b + c, 1/2)`` on the discordant pairs, doubled smaller tail, capped at 1.

    ``b`` = pairs where only the arm is positive, ``c`` = pairs where only the reference is positive.
    """
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def joint_boot_mean(columns: Sequence[Sequence[float]], n_boot: int = N_BOOT,
                    seed: int = SEED) -> tuple[float, tuple[float, float]]:
    """Mean over items of the per-item mean over ``columns`` and its 95% interval, resampling items jointly."""
    n = len(columns[0])
    if any(len(c) != n for c in columns) or n == 0:
        raise ValueError("joint_boot_mean needs equal, non-empty columns")
    per_item = [sum(c[i] for c in columns) / len(columns) for i in range(n)]
    return sum(per_item) / n, _percentile_interval(_resampled_means(per_item, n_boot, seed), n_boot)


def sign_flip_p(d: Sequence[float], n_perm: int = N_BOOT, seed: int = SEED) -> float:
    """Two-sided sign-flip permutation p for ``mean(d) == 0``: ``(1 + #{|sum d*| >= |sum d|}) / (1 + n_perm)``."""
    obs = abs(sum(d))
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_perm):
        if abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12:
            hits += 1
    return (1 + hits) / (1 + n_perm)
