"""Eq. 1 helpers: shapes, slot order and the exact float operations the recipes rely on."""
from __future__ import annotations

import pytest
import torch

from steeringframes.directions import diffmeans as DM


def test_tail_slot_order_and_offsets():
    hs = tuple(torch.arange(7 * 3, dtype=torch.float32).reshape(1, 7, 3) + 100 * l for l in range(3))
    t = DM.tail(hs, 4)
    assert t.shape == (3, 4, 3) and t.dtype == torch.float32
    assert torch.equal(t[1, -1], hs[1][0, -1]) and torch.equal(t[2, 0], hs[2][0, -4])   # slot 0 = token -4
    assert DM.tail_offsets(4) == [-4, -3, -2, -1]


def test_span_mean_and_difference_of_means():
    g = torch.Generator().manual_seed(0)
    hs = tuple(torch.randn(1, 9, 5, generator=g) for _ in range(3))
    m = DM.span_mean(hs, 6)
    assert torch.equal(m, torch.stack([h[0, 6:].float().mean(0) for h in hs]))
    pos, neg = torch.randn(4, 3, 5, generator=g), torch.randn(6, 3, 5, generator=g)
    assert torch.equal(DM.difference_of_means(pos, neg), pos.mean(0) - neg.mean(0))
    pairs = [(pos[i], neg[i]) for i in range(4)]
    assert torch.equal(DM.mean_of_paired_differences(pairs), torch.stack([p - n for p, n in pairs]).mean(0))
    torch.testing.assert_close(DM.mean_of_paired_differences(pairs), DM.difference_of_means(pos, neg[:4]))
    with pytest.raises(ValueError):
        DM.difference_of_means(pos, neg[:, :2])


def test_unit():
    assert torch.allclose(DM.unit(torch.tensor([3.0, 4.0])), torch.tensor([0.6, 0.8]))
    with pytest.raises(ValueError):
        DM.unit(torch.zeros(3))
