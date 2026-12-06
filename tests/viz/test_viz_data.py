"""PR2: raw access, MNE export, sleep statistics, agreement plots."""

import math
import warnings

import numpy as np
import pytest

from physioex.metrics import SleepStats, sleep_stats
from physioex.viz import plot_bland_altman, raw_night, to_mne
from physioex.viz._common import Night, Signal
from physioex.viz.agreement import (
    bland_altman_stats,
    plot_psd_by_stage,
    plot_transitions,
    transition_matrix,
)

W, N1, N2, N3, R = 0, 1, 2, 3, 4


# ── read_raw / raw_night ─────────────────────────────────────────────────────
def test_read_raw_edf(fake_edf_dataset):
    ds = fake_edf_dataset(sequence_length=0)
    raw = ds.read_raw(0)
    assert raw and all(c.data.ndim == 1 and c.fs > 0 for c in raw.values())
    first = next(iter(raw.values()))
    assert first.data.shape[0] == pytest.approx(ds.probe(0)["duration_sec"] * first.fs, abs=first.fs)
    assert ds.read_raw(ds.get_subjects()[0]).keys() == raw.keys()
    with pytest.raises(KeyError):
        ds.read_raw("nope")


def test_raw_night(fake_edf_dataset):
    ds = fake_edf_dataset(sequence_length=0, trim_excess_wake=False)
    n = raw_night(ds, 0)
    assert n.labels is not None and n.labels.shape[0] == 5
    assert n.signals and all(s.available for s in n.signals.values())


# ── to_mne ───────────────────────────────────────────────────────────────────
def test_to_mne_roundtrip():
    pytest.importorskip("mne")
    fs = 100.0
    n = Night(
        signals={
            "C4-M1": Signal("C4-M1", np.full(6000, 10.0), fs, "uV", "EEG"),
            "Flow": Signal("Flow", np.ones(1500), 25.0, "a.u.", "RESP", physical=False),
            "Chin": Signal("Chin", np.zeros(1), 1.0, "uV", "EMG", available=False),
        },
        labels=np.array([0, 2, -1, -1]),
        events=[{"type": "arousal", "concept": "arousal", "onset_sec": 10.0, "duration_sec": 0.0}],
    )
    raw = to_mne(n)
    assert raw.ch_names == ["C4-M1", "Flow"]  # missing channel left out
    assert raw.info["sfreq"] == fs and raw.n_times == 6000
    assert raw.get_channel_types() == ["eeg", "misc"]
    assert raw.get_data()[0, 100] == pytest.approx(10e-6)  # µV -> V
    assert "Flow=25Hz" in raw.info["description"]
    desc = list(raw.annotations.description)
    assert desc == ["Sleep stage W", "arousal", "Sleep stage N2"]  # by onset; none for -1
    assert all(d > 0 for d in raw.annotations.duration)


# ── sleep_stats ──────────────────────────────────────────────────────────────
def test_sleep_stats_hand_computed():
    # 2 W, 2 N1, 4 N2, 2 W (WASO), 2 N3, 2 REM, 3 W (final wake); 30-s epochs
    h = [W, W, N1, N1, N2, N2, N2, N2, W, W, N3, N3, R, R, W, W, W]
    st = sleep_stats(h, lights_off=0, lights_on=len(h) * 30)
    assert st.TIB == 8.5 and st.TST == 5.0 and st.SOL == 1.0
    assert st.SPT == 6.0 and st.WASO == 1.0 and st.final_wake == 1.5
    assert st.REM_latency == 5.0  # sleep onset (epoch 2) -> first REM (epoch 12)
    assert st.SE == pytest.approx(100 * 5 / 8.5) and st.SME == pytest.approx(100 * 5 / 6)
    assert st.stage_min == {"N1": 1.0, "N2": 2.0, "N3": 1.0, "REM": 1.0}
    assert st.stage_pct_tst["N2"] == 40.0
    d = st.as_dict()
    assert d["N2_min"] == 2.0 and d["REM_pct"] == 20.0


def test_sleep_stats_lights_window_and_warning():
    h = [W] * 10 + [N2] * 10 + [W] * 10
    with pytest.warns(UserWarning, match="lights"):
        full = sleep_stats(h)
    win = sleep_stats(h, lights_off=8 * 30, lights_on=22 * 30)
    assert full.SOL == 5.0 and win.SOL == 1.0 and win.TIB == 7.0


def test_sleep_stats_edge_cases():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        aw = sleep_stats([W] * 6)
        assert aw.TST == 0 and math.isnan(aw.SOL) and aw.SE == 0
        norem = sleep_stats([W, N2, N2, N3])
        assert math.isnan(norem.REM_latency)
        uns = sleep_stats([W, N2, -1, -1, N2, W])
        assert uns.n_unscored == 2 and uns.WASO == 0.0 and uns.SPT == 2.0
        four = sleep_stats([0, 1, 2, 3, 1], n_classes=4)
        assert set(four.stage_min) == {"Light", "Deep", "REM"}


def test_sleep_stats_persistent_onset():
    h = [W, N1, W, W] + [N2] * 25
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert sleep_stats(h).SOL == 0.5
        assert sleep_stats(h, persistent_min=10).SOL == 2.0


def test_sleep_stats_vs_yasa():
    yasa = pytest.importorskip("yasa")
    rng = np.random.default_rng(3)
    for _ in range(5):
        h = np.concatenate([[0] * 20, rng.choice([0, 1, 2, 3, 4], 600, p=[0.1, 0.1, 0.5, 0.15, 0.15]), [0] * 30])
        ours = sleep_stats(h, lights_off=0, lights_on=h.size * 30)
        ys = yasa.sleep_statistics(np.where(h == 4, 4, h), sf_hyp=1 / 30)
        for k in ("TIB", "TST", "SPT", "WASO", "SOL", "SE", "SME"):
            assert getattr(ours, k) == pytest.approx(ys[k], abs=1e-6), k
        # YASA counts REM latency from lights off, we count it from sleep onset (AASM)
        assert ours.SOL + ours.REM_latency == pytest.approx(ys["Lat_REM"])
        for st, k in (("N1", "%N1"), ("N2", "%N2"), ("N3", "%N3"), ("REM", "%REM")):
            assert ours.stage_pct_tst[st] == pytest.approx(ys[k]), st


# ── agreement ────────────────────────────────────────────────────────────────
def test_bland_altman_stats_and_plot():
    rng = np.random.default_rng(0)
    ref = rng.normal(400, 40, 60)
    pred = ref + 10 + rng.normal(0, 5, 60)
    st = bland_altman_stats(ref, pred)
    assert st["n"] == 60 and 8 < st["bias"] < 12
    assert st["bias_ci"][0] < st["bias"] < st["bias_ci"][1]
    assert st["loa_low"] == pytest.approx(st["bias"] - 1.96 * st["sd"])
    ax = plot_bland_altman(ref, pred, metric="TST")
    assert "min" in ax.get_ylabel()
    with pytest.warns(UserWarning, match="not independent"):
        bland_altman_stats(ref[:5], pred[:5], subjects=["a", "a", "b", "c", "d"])


def test_bland_altman_from_sleepstats_drops_nan():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = [sleep_stats([W, N2, N2, R] * k) for k in (2, 3, 4, 5)] + [sleep_stats([W, N2, N2])]
        b = [sleep_stats([W, W, N2, R] * k) for k in (2, 3, 4, 5)] + [sleep_stats([W, N2, N3])]
    st = bland_altman_stats(a, b, "REM_latency")
    assert st["n"] == 4  # the night without REM drops out
    ax = plot_bland_altman(a, b, "SE")
    assert "%" in ax.get_ylabel()
    assert isinstance(a[0], SleepStats)


def test_transitions():
    t = transition_matrix([0, 0, 2, 2, -1, 2, 4], n_classes=5)
    assert t[0, 0] == 0.5 and t[0, 2] == 0.5 and t[2, 4] == pytest.approx(1 / 2)
    assert np.isnan(t[1]).all()
    ax = plot_transitions([0, 0, 2, 2, 4, 4, 0])
    assert [x.get_text() for x in ax.get_xticklabels()] == ["W", "REM", "N1", "N2", "N3"]


def test_psd_by_stage():
    fs = 64.0
    t = np.arange(0, 40 * 30, 1 / fs)
    hyp = np.array([2] * 20 + [3] * 20)
    x = np.where(t < 600, np.sin(2 * np.pi * 13 * t), 5 * np.sin(2 * np.pi * 1.5 * t))
    ax = plot_psd_by_stage(x, hyp, fs)
    lines = {l.get_label().split()[0]: l for l in ax.get_lines()}
    f = lines["N2"].get_xdata()
    assert abs(f[np.argmax(lines["N2"].get_ydata())] - 13) < 1
    assert abs(f[np.argmax(lines["N3"].get_ydata())] - 1.5) < 1
