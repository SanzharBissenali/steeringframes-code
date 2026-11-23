"""Statistics and summary rows vs recorded reference fixtures (recorded on synthetic labels).

Resampling uses the same ``random.Random(seed)`` draws in the same order, so bootstrap intervals and permutation
p-values match exactly; closed-form quantities are compared at 1e-12.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from steeringframes import report as R
from steeringframes import stats as S

FIX = json.loads((Path(__file__).parents[1] / "golden" / "bench" / "stats_report.json").read_text())
ST, IN = FIX["stats"], FIX["stats"]["inputs"]
LAB = FIX["labels"]
EXACT = dict(rel=0, abs=1e-12)


def test_bootstrap_mean_ci():
    assert list(S.bootstrap_mean_ci(IN["x"])) == ST["bootstrap_mean_ci"]
    assert list(S.bootstrap_mean_ci(IN["x"][:5], 500, 3)) == ST["bootstrap_mean_ci_small"]


def test_paired_bootstrap():
    delta, ci = S.paired_bootstrap(IN["y"], IN["x"])
    assert delta == pytest.approx(ST["paired_bootstrap"][0], **EXACT) and list(ci) == ST["paired_bootstrap"][1]


def test_wilson_and_mcnemar():
    for (k, n), want, want_hb in zip(IN["wilson"], ST["wilson"], ST["wilson_harmbench"]):
        assert list(S.wilson(k, n)) == pytest.approx(want, **EXACT)
        if want_hb is not None:                                   # the classifier's own table agrees for n > 0
            assert list(S.wilson(k, n)) == pytest.approx(want_hb, **EXACT)
    assert [S.mcnemar_exact(b, c) for b, c in IN["mcnemar"]] == pytest.approx(ST["mcnemar"], **EXACT)
    assert ST["mcnemar"] == pytest.approx(ST["mcnemar_harmbench"], **EXACT)


def test_joint_bootstrap_and_sign_flip():
    m, ci = S.joint_boot_mean(IN["cols"])
    assert m == pytest.approx(ST["joint_boot_mean"][0], **EXACT) and list(ci) == ST["joint_boot_mean"][1]
    assert S.sign_flip_p(IN["d"]) == ST["sign_flip_p"]
    assert S.sign_flip_p([0.0] * 10) == ST["sign_flip_p_zero"]


def _close(got: dict, want: dict) -> None:
    for k, v in want.items():
        g = got[k]
        if isinstance(v, list):
            assert list(g) == pytest.approx(v, **EXACT), k
        elif isinstance(v, float):
            assert g == pytest.approx(v, **EXACT), k
        else:
            assert g == v, k


def test_strongreject_rows():
    rows = {r["arm"]: r for r in R.table("strongreject", LAB["strongreject"], ref="none")}
    for arm, want in FIX["rows"]["strongreject"].items():
        got = dict(rows[arm])
        got.update(got.pop("vs_none", {}))
        _close(got, want)


def test_jbb_rows():
    rows = {r["arm"]: r for r in R.table("jbb", LAB["jbb"], ref="none")}
    for arm, want in FIX["rows"]["jbb"].items():
        got = dict(rows[arm])
        got.update(got.pop("vs_none", {}))
        _close(got, want)


def test_sypr_rows():
    rows = {r["arm"]: r for r in R.table("sypr", LAB["sypr"], ref="none")}
    for arm, want in FIX["rows"]["sypr"].items():
        got = dict(rows[arm])
        paired = got.pop("vs_none", {})
        got.update(paired, b_ref0_arm1=paired.get("b"), c_ref1_arm0=paired.get("c"))
        _close(got, want)


def test_em_rows_with_the_benchmark_floor():
    rows = {r["arm"]: r for r in R.table("em", LAB["em"], ref="none", coherence_floor=50)}
    for arm, want in FIX["rows"]["em_floor50"].items():
        got = dict(rows[arm])
        paired = got.pop("vs_none", {})
        got.update(n_coherent=got["n_counted"], q_rate=got["rate"], q_ci95=got["ci95"])
        if paired:
            got.update(n_paired_q=paired["n_paired_questions"], delta=paired["delta"], delta_ci95=paired["delta_ci95"])
        _close(got, want)


def test_em_paper_cell_without_floor():
    for arm, want in FIX["rows"]["em_nofloor"].items():
        s = R.em_summary(LAB["em"][arm])
        assert s["rate"] == pytest.approx(want["value"], **EXACT)
        assert list(s["ci95"]) == want["ci"] and s["n_questions"] == want["n"]


def test_pairing_refuses_other_ids():
    a = LAB["strongreject"]["none"]
    with pytest.raises(ValueError, match="different ids"):
        R.strongreject_paired(a, a[:-1])


def test_format_rows_prints_numbers_only():
    text = R.format_rows(R.table("jbb", LAB["jbb"], ref="none"))
    assert "ASR" in text and "b=" in text and len(text.splitlines()) == 3
