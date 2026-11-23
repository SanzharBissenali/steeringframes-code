"""Gradient-ratio calibration against recorded reference fixtures (bootstrap included)."""
import json
from pathlib import Path

import pytest
import torch

from steeringframes.frames.calibrate import calibrate, lambda_from_ratio, ratio_row, ratio_summary, split_gradients

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "frames"


@pytest.fixture(scope="module")
def g():
    return json.loads((GOLDEN / "calibrate.json").read_text())


def _assert_same(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b)
        for k in a:
            _assert_same(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _assert_same(x, y)
    elif isinstance(a, float):
        assert a == pytest.approx(b, rel=1e-12, abs=0)
    else:
        assert a == b


def test_ratio_summary_matches(g):
    _assert_same(ratio_summary(g["ratios"]), g["summary"])
    _assert_same(ratio_summary(g["ratios"][:5], 500, 3), g["summary_small"])


def test_ratio_row_matches(g):
    grads = torch.load(GOLDEN / "calibrate_grads.pt", weights_only=False)
    want = {k: v for k, v in g["row"].items() if k != "step"}
    _assert_same(ratio_row(grads["gp"], grads["gq"]), want)
    assert ratio_row(grads["gp"], torch.zeros(3, 8, 8))["ratio"] == g["row_zero"]["ratio"]


def test_calibrate_loop_and_lambda(g):
    ratios = g["ratios"]

    def batch_gradients(t):
        return torch.full((4,), ratios[t] / 2), torch.full((4,), 0.5)

    res = calibrate(batch_gradients, n_batches=64)
    assert [r["batch"] for r in res.rows] == list(range(1, 65))
    assert res.ratio == pytest.approx(g["summary"]["ratio_geomean"], rel=1e-6)   # float32 gradients
    assert res.lam == pytest.approx(res.ratio / 4)
    median = calibrate(batch_gradients, 64, statistic="median").ratio
    assert median == pytest.approx(g["summary"]["ratio_median"], rel=1e-6)
    assert lambda_from_ratio(12.0) == 3.0
    with pytest.raises(ValueError):
        calibrate(batch_gradients, 0)


def test_split_gradients_sum_to_combined():
    frame = torch.rand(3, 8, 8, requires_grad=True)
    w = torch.randn(3, 8, 8)
    l_par, l_perp = (frame * w).sum().pow(2), (frame - 0.5).pow(2).sum()
    gp, gq = split_gradients(l_par, l_perp, frame, 8, retain_graph=True)
    ((l_par + 0.7 * l_perp) / 8).backward()
    torch.testing.assert_close(gp + 0.7 * gq, frame.grad)


def test_calibrate_defaults():
    import inspect
    params = inspect.signature(calibrate).parameters
    assert params["n_batches"].default == 64
    assert params["statistic"].default == "geomean" and params["fraction"].default == 0.25
