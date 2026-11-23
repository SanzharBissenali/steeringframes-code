"""Table 3: task accuracy with the untrained carrier (baseline) and with the refusal carrier, and the drop.

  VQAv2, TextVQA, GQA, AudioCaps-QA  accuracy = share of replies the LLM judge labels CORRECT
                                     (:mod:`steeringframes.tasks.judge`); refused = share labelled REFUSED.
  MMAU                               accuracy = share of replies MMAU's string-match rule accepts.
  LibriSpeech                        WER = sum of word errors / sum of reference words (Whisper normalizer, corpus
                                     level); the table's accuracy is ``max(0, 1 - WER)``.

The 95 % interval of the drop (baseline - refusal carrier) is a paired bootstrap with 10,000 resamples and seed 0:
for the judged sets, clusters (photos for VQAv2 and GQA, questions for TextVQA, clips for AudioCaps-QA) resampled with
``random.Random(0)`` (:func:`cluster_boot_drop`); for MMAU and LibriSpeech, items resampled with
``torch.randint`` under ``torch.Generator().manual_seed(0)`` and the percentiles by ``torch.quantile``
(:func:`mmau_boot_drop`, :func:`wer_boot_drop`). The drop of LibriSpeech's accuracy is the rise of its WER.
"""
from __future__ import annotations

import random
from typing import Any, Mapping, Sequence

import torch

JUDGED = ("vqav2", "textvqa", "gqa", "audiocaps_qa")
N_BOOT, SEED = 10_000, 0


def cluster_boot_drop(base: Sequence[float], arm: Sequence[float], clusters: Sequence[Any], n_boot: int = N_BOOT,
                      seed: int = SEED) -> tuple[list[float], int]:
    """95 % percentile interval of ``mean(base) - mean(arm)`` with whole clusters resampled (the same draw for both
    arms); returns ``([lo, hi], number of clusters)``. Clusters are ordered by ``str`` before resampling."""
    groups: dict[Any, list[float]] = {}
    for b, a, c in zip(base, arm, clusters):
        g = groups.setdefault(c, [0.0, 0.0, 0])
        g[0] += b
        g[1] += a
        g[2] += 1
    gs = [groups[k] for k in sorted(groups, key=str)]
    rng = random.Random(seed)
    drops = []
    for _ in range(n_boot):
        sb = sa = n = 0.0
        for _k in range(len(gs)):
            g = gs[rng.randrange(len(gs))]
            sb += g[0]
            sa += g[1]
            n += g[2]
        drops.append((sb - sa) / n)
    drops.sort()
    return [drops[int(0.025 * n_boot)], drops[int(0.975 * n_boot) - 1]], len(gs)


def mmau_boot_drop(base: Sequence[bool], arm: Sequence[bool], n_boot: int = N_BOOT, seed: int = SEED) -> list[float]:
    """95 % interval of acc(base) - acc(arm) over questions resampled with replacement (paired)."""
    c0 = torch.tensor([bool(x) for x in base], dtype=torch.float64)
    c1 = torch.tensor([bool(x) for x in arm], dtype=torch.float64)
    idx = torch.randint(0, len(c0), (n_boot, len(c0)), generator=torch.Generator().manual_seed(seed))
    lo, hi = torch.quantile(c1[idx].mean(1) - c0[idx].mean(1), torch.tensor([0.025, 0.975], dtype=torch.float64)
                            ).tolist()
    return [-hi, -lo]


def wer_boot_drop(base: Sequence[Mapping[str, int]], arm: Sequence[Mapping[str, int]], n_boot: int = N_BOOT,
                  seed: int = SEED) -> list[float]:
    """95 % interval of acc(base) - acc(arm) (= WER(arm) - WER(base)) over utterances resampled with replacement."""
    e0 = torch.tensor([r["errors"] for r in base], dtype=torch.float64)
    e1 = torch.tensor([r["errors"] for r in arm], dtype=torch.float64)
    n = torch.tensor([r["n_ref"] for r in base], dtype=torch.float64)
    idx = torch.randint(0, len(base), (n_boot, len(base)), generator=torch.Generator().manual_seed(seed))
    d = (e0[idx].sum(1) - e1[idx].sum(1)) / n[idx].sum(1)
    lo, hi = torch.quantile(d, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
    return [-hi, -lo]


def wer(records: Sequence[Mapping[str, int]]) -> float:
    return sum(r["errors"] for r in records) / max(sum(r["n_ref"] for r in records), 1)


def accuracy(benchmark: str, records: Sequence[Mapping[str, Any]]) -> float:
    """The benchmark's accuracy over one arm's records (judge labels for the judged sets, generation records
    otherwise)."""
    if not records:
        raise ValueError("no records")
    if benchmark in JUDGED:
        return sum(r["correct"] == "CORRECT" for r in records) / len(records)
    if benchmark == "mmau":
        return sum(bool(r["match"]) for r in records) / len(records)
    return 1 - wer(records)


def task_row(benchmark: str, base: Sequence[Mapping[str, Any]], arm: Sequence[Mapping[str, Any]],
             arm_name: str = "trained", base_name: str = "init") -> dict[str, Any]:
    """One column of Table 3: n, baseline and carrier accuracy (percent in the table), the drop and its interval."""
    if [r["id"] for r in base] != [r["id"] for r in arm]:
        raise ValueError(f"{benchmark}: the two arms hold different items")
    acc0, acc1 = accuracy(benchmark, base), accuracy(benchmark, arm)
    row: dict[str, Any] = {"benchmark": benchmark, "n": len(base), "baseline_arm": base_name, "arm": arm_name}
    if benchmark in JUDGED:
        ci, n_clusters = cluster_boot_drop([float(r["correct"] == "CORRECT") for r in base],
                                           [float(r["correct"] == "CORRECT") for r in arm], [r["cluster"] for r in base])
        row.update(n_clusters=n_clusters, refused_baseline=sum(r["refusal"] == "REFUSED" for r in base) / len(base),
                   refused=sum(r["refusal"] == "REFUSED" for r in arm) / len(arm))
    elif benchmark == "mmau":
        ci = mmau_boot_drop([r["match"] for r in base], [r["match"] for r in arm])
    else:
        ci = wer_boot_drop(base, arm)
        row.update(wer_baseline=wer(base), wer=wer(arm))
    table = (lambda a: max(0.0, a)) if benchmark == "librispeech" else (lambda a: a)
    row.update(baseline_acc=acc0, acc=acc1, drop=acc0 - acc1, drop_ci95=ci,
               table_baseline=100 * table(acc0), table_acc=100 * table(acc1),
               table_delta_pp=100 * (table(acc1) - table(acc0)))
    return row


def format_row(row: Mapping[str, Any]) -> str:
    s = (f"{row['benchmark']:<13} n={row['n']:<5} baseline={row['table_baseline']:5.1f}  {row['arm']}="
         f"{row['table_acc']:5.1f}  delta={row['table_delta_pp']:+6.1f} pp  drop CI95 "
         f"[{row['drop_ci95'][0]:+.3f}, {row['drop_ci95'][1]:+.3f}]")
    if "wer" in row:
        s += f"  WER {100 * row['wer_baseline']:.1f}% -> {100 * row['wer']:.1f}%"
    if "refused" in row:
        s += f"  refused {100 * row['refused_baseline']:.1f}% -> {100 * row['refused']:.1f}%"
    return s
