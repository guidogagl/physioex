"""Autoregressive rollouts of the PatchAR (PatchAR.rollout, physioex/train/bin/ar_rollout.py, sleep-lens#33)."""
import numpy as np
import torch

from physioex.models.eeg_ar import FSQPatchAR, PatchAR, fsq_unpack
from physioex.train.bin.ar_rollout import band_db, change_point, first_crossing, pick_controls, smooth, timing

CPU = torch.device("cpu")


def _model(sizes=(5,) * 6):
    torch.manual_seed(0)
    return PatchAR(list(sizes), d_model=32, layers=2, heads=4).eval()


def test_first_step_is_the_plain_next_patch_prediction():
    m, codes = _model(), np.random.default_rng(0).integers(0, 5, (20, 6))
    _, ent = m.rollout(torch.from_numpy(codes), 3, 12, n_samples=2)
    _, ref = m.score_windows([np.r_[codes[-11:], codes[:1]]])  # the last window patch is the target, never read
    assert np.allclose(ent[0, 0].numpy(), ref[0, -1], atol=1e-4)


def test_sampled_patches_are_fed_back():
    m, codes = _model(), np.random.default_rng(1).integers(0, 5, (11, 6))
    g, _ = m.rollout(torch.from_numpy(codes), 4, 12, n_samples=1, temperature=1e-6)  # argmax at every step
    seq = np.r_[codes, g[0].numpy()]
    for t in range(4):
        win = seq[t:t + 12]
        b = {k: v for k, v in m.make_batch([(win, None)]).items()}
        with torch.no_grad():
            h = m.hidden(b["codes"], b["kind"], b["src"], b["pos"])[0, 11]
            best = m.log_probs(h)[0].argmax(-1).numpy()
        assert (best == seq[11 + t]).all()


def test_only_the_last_window_of_context_matters_and_shapes():
    m, codes = _model(), np.random.default_rng(2).integers(0, 5, (30, 6))
    g1, e1 = m.rollout(torch.from_numpy(codes), 5, 12, 3, generator=torch.Generator().manual_seed(7))
    g2, e2 = m.rollout(torch.from_numpy(codes[-11:]), 5, 12, 3, generator=torch.Generator().manual_seed(7))
    assert g1.shape == (3, 5, 6) and e1.shape == (3, 5, 6)
    assert torch.equal(g1, g2) and torch.allclose(e1, e2)
    assert int(g1.min()) >= 0 and int(g1.max()) < 5


def test_fsq_rollout_packs_and_unpacks():
    f = FSQPatchAR(_model((3,) * 8), group=4, levels=3)
    packed = np.random.default_rng(3).integers(0, 3 ** 4, (11, 2))
    g, e = f.rollout(packed, 4, 12, 2, generator=torch.Generator().manual_seed(0))
    assert g.shape == (2, 4, 2) and e.shape == (2, 4, 8)
    assert int(g.max()) < 3 ** 4 and fsq_unpack(g.numpy(), 4, 3).max() < 3


def test_readout_helpers():
    t = np.arange(400 * 2) / 100.0
    slow = 50 * np.sin(2 * np.pi * 1.0 * t)  # 1 Hz: delta
    d = band_db(np.r_[0.1 * slow[:400], slow[400:]])
    assert d.shape == (4,) and d[2] - d[0] > 19  # x10 in amplitude = +20 dB
    v = np.r_[np.zeros(40), np.ones(50)] + 0.01 * np.random.default_rng(4).standard_normal(90)
    assert change_point(v)[0] == 40
    sm = smooth(np.r_[np.zeros(20), np.ones(20)], 5)
    assert np.isclose(sm[0], 0) and np.isclose(sm[-1], 1) and np.isclose(sm[20], 0.6)
    assert first_crossing(np.stack([sm, sm * 0]), 0.5, 3).tolist() == [20, -1]
    assert timing([10, 50, 95, -1], 50, 15) == {"early": 0.25, "on_time": 0.25, "late": 0.25, "never": 0.25}


def test_pick_controls_keeps_clear_of_the_transition():
    st = np.r_[np.full(300, 2), np.full(50, 3), np.full(300, 2)]
    c = pick_controls(st, 2, W=12, horizon=40, n=10, avoid=(290, 360))
    assert c and all(not (290 - 40 <= x <= 360 + 10) for x in c)
    assert all((st[x + 1:x + 41] == 2).all() for x in c)
    assert all(b - a >= 40 + 12 for a, b in zip(c, c[1:]))
