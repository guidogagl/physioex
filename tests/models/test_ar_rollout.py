"""Autoregressive rollouts of the PatchAR (PatchAR.rollout and rollout_bank, physioex/train/bin/ar_rollout.py,
sleep-lens#33 and #34)."""
import numpy as np
import torch

from physioex.models.eeg_ar import FSQPatchAR, PatchAR, fsq_unpack
from physioex.train.bin.ar_rollout import (EPP, WIN, band_db, bank_summary, change_point, decision_temperature,
                                           first_crossing, load_bank, pick_controls, smooth, timing)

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


def test_bank_score_is_the_exact_log_probability():
    m, rng = _model((5, 5, 7, 7, 7, 3)), np.random.default_rng(5)
    bank = np.stack([rng.integers(0, v, 40) for v in m.sizes], 1)
    with torch.no_grad():
        lps = m.log_probs(torch.randn(3, m.d))
        score = torch.cat([lp.reshape(3, -1) for lp in lps], 1) @ m.bank(bank)["M"]
        ref = torch.zeros(3, len(bank))
        for (l0, n, _), lp in zip(m.runs, lps):
            for j in range(n):
                ref += lp[:, j, torch.from_numpy(bank[:, l0 + j])]
    assert torch.allclose(score, ref, atol=1e-4)


def test_bank_rollout_feeds_back_the_most_likely_bank_patch():
    m, rng = _model(), np.random.default_rng(6)
    codes, bank = rng.integers(0, 5, (11, 6)), rng.integers(0, 5, (30, 6))
    g, e, hb, idx = m.rollout_bank(torch.from_numpy(codes), m.bank(bank), 4, 12, n_samples=2, temperature=1e-6)
    assert g.shape == (2, 4, 6) and e.shape == (2, 4, 6) and hb.shape == (2, 4) and idx.shape == (2, 4)
    assert torch.equal(g, torch.from_numpy(bank)[idx])  # every step is a bank patch
    seq = np.r_[codes, g[0].numpy()]
    for t in range(4):
        b = m.make_batch([(seq[t:t + 12], None)])
        with torch.no_grad():
            lp = m.log_probs(m.hidden(b["codes"], b["kind"], b["src"], b["pos"])[0, 11])[0]  # (levels, vocabulary)
        assert int(idx[0, t]) == int(lp[torch.arange(6)[None], torch.from_numpy(bank)].sum(-1).argmax())
    assert float(hb.max()) < 1e-3


def test_bank_draw_is_uniform_at_high_temperature():
    m, rng = _model(), np.random.default_rng(7)
    codes, bank = rng.integers(0, 5, (11, 6)), rng.integers(0, 5, (25, 6))
    _, _, hb, idx = m.rollout_bank(torch.from_numpy(codes), m.bank(bank), 3, 12, 4, temperature=1e9,
                                   generator=torch.Generator().manual_seed(0))
    assert np.allclose(hb.numpy(), np.log(25), atol=1e-3)
    assert int(idx.min()) >= 0 and int(idx.max()) < 25


def test_fsq_bank_rollout_packs_and_unpacks():
    f, rng = FSQPatchAR(_model((3,) * 8), group=4, levels=3), np.random.default_rng(8)
    packed, bank = rng.integers(0, 3 ** 4, (11, 2)), rng.integers(0, 3 ** 4, (20, 2))
    g, e, hb, idx = f.rollout_bank(packed, f.bank(bank), 4, 12, 2, generator=torch.Generator().manual_seed(0))
    assert g.shape == (2, 4, 2) and e.shape == (2, 4, 8) and hb.shape == (2, 4)
    assert np.array_equal(g.numpy(), bank[idx.numpy()])


def test_load_bank_same_picks_scored_epochs_only(tmp_path):
    ys = {"n1": [2, -1, 3, 0], "n2": [5, 1, -1], "test": [2, 2]}
    for d, add in (("A", 0), ("C", 100)):
        (tmp_path / d / "u").mkdir(parents=True)
        for i, (k, y) in enumerate(ys.items()):
            p = np.arange(len(y) * EPP)
            c0 = np.stack([p, np.full_like(p, i), np.repeat(y, EPP)], 1).astype(np.int16) + add
            np.savez(tmp_path / d / "u" / f"{k}.npz", c0=c0, y=np.array(y, np.int8), e0=np.int64(3))
    ba, bc, st, ni, keys = load_bank(str(tmp_path / "A"), str(tmp_path / "C"), ["u"], "u/test", 50, 0, 3)
    assert keys == ["u/n1", "u/n2"] and ba.shape == (50, 3)
    assert np.array_equal(bc, ba + 100)  # the same (night, patch) picks in both dumps
    assert np.array_equal(st, ba[:, 2]) and np.array_equal(ni, ba[:, 1]) and set(st.tolist()) <= {0, 1, 2, 3}
    assert len(load_bank(str(tmp_path / "A"), str(tmp_path / "C"), ["u"], "u/test", 999, 0, 3)[0]) == 4 * EPP


def test_bank_summary_and_decision_temperature():
    starts = [("T", -5, 100, 40), ("N2", None, 300, 40)]
    bidx = np.zeros((2, 2, 40), np.int32)
    bidx[0, :, :2] = 1  # stage 3 before the change (patches 101 and 102), stage 2 after
    bidx[1] = np.tile([1, 3], 20)  # control: always stage 3
    s = bank_summary(starts, np.full((2, 2, 40), np.log(2.0)), bidx, np.array([2, 3, 2, 3]), 103, 12)
    assert s["eff_N2"]["median"] == 2.0 and s["repeat_T"] == s["repeat_N2"] == 0.95
    assert s["n3_share"] == [{"off": -5, "gap": 3, "n3_pre": 1.0, "n3_post": 0.0, "n3_ctrl_post": 1.0}]
    assert s["n3_share_ctrl"][f"N2ctrl_1_{WIN // 2}"] == 1.0
    summ = {f"A_t{i}": {"bank": {"eff_N2": {"median": v}}} for i, v in enumerate((1.2, 2.5, 6.0))}
    d = decision_temperature(summ, [1.0, 2.0, 4.0], "bank")
    assert d["temp"] == 2.0 and d["key"] == "A_t1" and not d["near_deterministic"]
    summ["A_t1"]["bank"]["eff_N2"]["median"] = summ["A_t2"]["bank"]["eff_N2"]["median"] = 1.5
    d = decision_temperature(summ, [1.0, 2.0, 4.0], "bank")
    assert d["temp"] == 4.0 and d["near_deterministic"]


def test_load_bank_dedup_drops_repeated_rows(tmp_path):
    for d in ("A", "C"):
        (tmp_path / d / "u").mkdir(parents=True)
        c0 = np.stack([np.arange(2 * EPP), np.zeros(2 * EPP, int)], 1).astype(np.int16)
        c0[:5] = 7  # five identical (flat) patches
        np.savez(tmp_path / d / "u" / "n1.npz", c0=c0, y=np.array([2, 2], np.int8), e0=np.int64(0))
    ba, bc, st, ni, _ = load_bank(str(tmp_path / "A"), str(tmp_path / "C"), ["u"], "u/x", 999, 0, 2, dedup=True)
    assert len(ba) == 2 * EPP - 5 and len(st) == len(ni) == len(bc) and not (ba == 7).all(1).any()
