"""Horizon profile of the PatchAR (physioex/train/bin/ar_horizon.py, sleep-lens#17)."""
import numpy as np
import torch

from physioex.models.eeg_ar import PatchAR
from physioex.train.bin.ar_horizon import horizon_logp, pick_transition

CPU = torch.device("cpu")


def _model():
    torch.manual_seed(0)
    return PatchAR([5] * 6, d_model=32, layers=2, heads=4).eval()


def test_horizon_one_is_the_plain_next_patch_prediction():
    m, codes = _model(), np.random.default_rng(0).integers(0, 5, (40, 6))
    lp = horizon_logp(m, codes, [30], [1], 12, CPU)
    nll = -np.take_along_axis(lp[0, 0], codes[30][:, None], -1)[:, 0]
    ref, _ = m.score_windows([codes[19:31]])
    assert np.allclose(nll, ref[0, -1], atol=1e-4)


def test_hidden_patches_and_target_do_not_reach_the_prediction():
    rng = np.random.default_rng(1)
    m, codes = _model(), rng.integers(0, 5, (40, 6))
    t, k = 30, 4
    lp = horizon_logp(m, codes, [t], [k], 12, CPU)
    c2 = codes.copy()
    c2[t - k + 1:t] = (codes[t - k + 1:t] + 1) % 5  # the hole
    c2[t] = (codes[t] + 2) % 5  # the target
    assert np.allclose(lp, horizon_logp(m, c2, [t], [k], 12, CPU), atol=1e-5)
    c3 = codes.copy()
    c3[t - k] = (codes[t - k] + 1) % 5  # the last visible patch
    assert not np.allclose(lp, horizon_logp(m, c3, [t], [k], 12, CPU), atol=1e-5)


def test_horizons_differ_and_are_normalised():
    m, codes = _model(), np.random.default_rng(2).integers(0, 5, (40, 6))
    lp = horizon_logp(m, codes, [25, 30], [1, 2, 5], 12, CPU)
    assert lp.shape == (2, 3, 6, 5)
    assert np.allclose(np.exp(lp).sum(-1), 1, atol=1e-4)
    assert not np.allclose(lp[:, 0], lp[:, 2])


def test_pick_transition_finds_the_first_clean_boundary():
    y = np.array([2] * 10 + [3] * 2 + [2] * 6 + [3] * 7 + [1] * 3)
    stage = np.repeat(y, 60)
    assert pick_transition(stage, len(y), 6, 2, 3, 0) == 18
    assert pick_transition(stage, len(y), 6, 2, 3, 19) is None


def test_recon_metrics_of_the_true_patch_and_of_a_louder_one():
    from physioex.train.bin.ar_horizon import recon_metrics

    t = np.sin(2 * np.pi * np.arange(200) / 100)[None] + 0.1 * np.random.default_rng(3).standard_normal((2, 200))
    corr, lsd, dlog = recon_metrics(np.stack([t, 2 * t], 1), t)
    assert corr.shape == (2, 2) and np.allclose(corr, 1)
    assert np.allclose(lsd[:, 0], 0, atol=1e-6) and np.allclose(lsd[:, 1], 20 * np.log10(2), atol=1e-6)
    assert np.allclose(dlog[:, 1], np.log10(4), atol=1e-6)
