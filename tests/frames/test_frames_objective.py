"""Loss terms and normalizers against recorded reference fixtures (float tolerance)."""
from pathlib import Path

import pytest
import torch

from steeringframes.frames.objective import (DEN_MIN, average_layers, erase_terms, estimate_scale, induce_loss,
                                             induce_terms, readouts, scale_pairs, signed_projection, total_loss)

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "frames"
TOL = dict(atol=1e-5, rtol=1e-4)


@pytest.fixture(scope="module")
def g():
    return torch.load(GOLDEN / "objective.pt", weights_only=False)


def close(a, b):
    torch.testing.assert_close(torch.as_tensor(float(a), dtype=torch.float64),
                               torch.as_tensor(float(b), dtype=torch.float64), **TOL)


def test_induce_terms_match_refusal_and_persona_losses(g):
    v, x, c, dose = g["v"], g["x"], g["c"], g["dose"]
    target = c + dose * v
    l_par, l_perp = induce_terms(x, target, v)
    close(l_par, g["frame_terms"][0])
    close(l_perp, g["frame_terms"][1])
    close(total_loss(l_par, l_perp, 0.1), g["frame_loss_lam0.1"])
    close(l_par, g["dose_stats"]["L_par"])
    close(l_perp, g["dose_stats"]["L_perp"])
    xg = x.clone().requires_grad_(True)
    loss = total_loss(*induce_terms(xg, target, v), 0.1)
    loss.backward()
    close(loss, g["dose_loss"])
    torch.testing.assert_close(xg.grad, g["dose_grad"], **TOL)
    pf, pr = readouts(x, c, v, dose)
    close(pf, g["readouts"][0])
    close(pr, g["readouts"][1])


def test_oracle_state_has_zero_loss(g):
    v, c, dose = g["v"], g["c"], g["dose"]
    l_par, l_perp = induce_terms(c + dose * v, c + dose * v, v)
    assert float(l_par) == 0.0 and float(l_perp) == 0.0


def test_erase_terms_match_compliance_loss(g):
    v, xs, refs, s_l = g["v"], g["xs"], g["refs"], g["s_l"]
    xs_g = [t.clone().requires_grad_(True) for t in xs]
    per_layer = [erase_terms(x, r, v, s) for x, r, s in zip(xs_g, refs, s_l)]
    for (p, q), (gp, gq, gpr), x, s in zip(per_layer, g["comp_layer_terms"], xs, s_l):
        close(p, gp)
        close(q, gq)
        close(signed_projection(x, v, s), gpr)
    l_par, l_perp = average_layers(per_layer)
    close(l_par, g["comp_par"])
    close(l_perp, g["comp_perp"])
    total = total_loss(l_par, l_perp, 1.4)
    total.backward()
    close(total, g["comp_total"])
    for got, want in zip(xs_g, g["comp_grads"]):
        torch.testing.assert_close(got.grad, want, **TOL)


def test_erase_parallel_term_reads_the_frame_state_only(g):
    """L_par is (v . x / s)^2: it does not depend on the reference (whose v-component is zero by construction)."""
    v, x, ref = g["v"], g["xs"][0], g["refs"][0]
    a = erase_terms(x, ref, v, 2.0)
    b = erase_terms(x, ref + 5.0 * v, v, 2.0)
    assert torch.equal(a[0], b[0])
    close(a[0], ((x @ v) / 2.0).pow(2).mean())


def test_scale_estimate_matches_reference(g):
    prompts = list(range(10))
    pairs = scale_pairs(42, 4, len(prompts), 16)
    assert pairs == [tuple(p) for p in g["scale_pairs"]]

    def acts(j, p):
        gen = torch.Generator().manual_seed(1000 + 17 * j + p)
        n = 3 + p % 4
        return [torch.randn(n, 32, generator=gen) * (1 + k) for k in range(3)]

    s = estimate_scale((acts(j, p) for j, p in pairs), g["v"])
    assert s.dtype == torch.float32
    torch.testing.assert_close(s, g["scale_est"], atol=0, rtol=0)


def test_errors():
    with pytest.raises(ValueError):
        average_layers([])
    with pytest.raises(ValueError):
        estimate_scale([], torch.ones(3))


def rel_close(a, b, rtol=1e-4):
    """Relative only: the values below are tiny, so an absolute tolerance would accept anything."""
    a, b = float(a), float(b)
    assert abs(a - b) <= rtol * abs(b), (a, b)


def test_induce_loss_is_the_persona_loss_bit_for_bit(g):
    v, x, c, dose = g["v"], g["x"], g["c"], g["dose"]
    xg = x.clone().requires_grad_(True)
    loss, l_par, l_perp = induce_loss(xg, c + dose * v, v, 0.1)
    loss.backward()
    assert float(loss) == g["dose_loss"]
    assert float(l_par) == g["dose_stats"]["L_par"] and float(l_perp) == g["dose_stats"]["L_perp"]
    assert torch.equal(xg.grad, g["dose_grad"])


def test_nearly_parallel_error_keeps_the_perpendicular_term(g):
    v, c, dose = g["v"], g["c"], g["dose"]
    target = c + dose * v
    l_par, l_perp = induce_terms(g["parallel_x"], target, v)
    assert float(l_par) == g["parallel_stats"]["L_par"] and float(l_perp) == g["parallel_stats"]["L_perp"]
    rel_close(l_par, g["parallel_frame_terms"][0])
    rel_close(l_perp, g["parallel_frame_terms"][1], rtol=1e-2)
    assert float(l_perp) > 0


def test_small_denominators(g):
    v, x = g["v"], g["x"]
    l_par, l_perp = induce_terms(x, g["small_target"], v)
    rel_close(l_par, g["small_frame_terms"][0])
    rel_close(l_perp, g["small_frame_terms"][1])
    for (p, q), (gp, gq, _), xl, ref, s in zip([erase_terms(xl, r, v, s) for xl, r, s in
                                                 zip(g["xs"], g["tiny_refs"], g["s_l"])],
                                                g["tiny_layer_terms"], g["xs"], g["tiny_refs"], g["s_l"]):
        rel_close(p, gp)
        rel_close(q, gq)
    assert DEN_MIN == 1e-6


def test_induce_denominator_is_not_clamped_by_default(g):
    """As the persona trainer: a zero target norm gives an infinite term (it never occurs at a steering layer)."""
    v, x = g["v"], g["x"]
    l_par, _ = induce_terms(x, torch.zeros_like(x), v)
    assert torch.isinf(l_par)
    assert torch.isfinite(induce_terms(x, torch.zeros_like(x), v, den_min=DEN_MIN)[0])
