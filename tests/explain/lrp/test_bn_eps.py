"""Merged BatchNorm keeps a positive eps (torch >= 2.11 refuses eps <= 0) and still computes the identity."""

import pytest
import torch
import torch.nn as nn

pytest.importorskip("zennit")

from physioex.explain.lrp.canonizers import MERGED_BN_EPS, merge_batchnorm_canonizer  # noqa: E402


def _model():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Conv1d(2, 4, 3), nn.BatchNorm1d(4), nn.ReLU())
    bn = m[1]
    bn.running_mean.uniform_(-1, 1)
    bn.running_var.uniform_(0.5, 2)
    bn.weight.data.uniform_(0.5, 1.5)
    bn.bias.data.uniform_(-0.5, 0.5)
    return m.eval()


def test_merged_batchnorm_eps_positive_and_forward_unchanged():
    m = _model()
    x = torch.randn(3, 2, 16)
    ref = m(x)
    eps0 = m[1].eps
    handles = merge_batchnorm_canonizer().apply(m)
    assert m[1].eps == MERGED_BN_EPS > 0
    torch.testing.assert_close(m(x), ref, rtol=1e-5, atol=1e-6)
    for h in handles:
        h.remove()
    assert m[1].eps == eps0
    torch.testing.assert_close(m(x), ref, rtol=1e-5, atol=1e-6)
