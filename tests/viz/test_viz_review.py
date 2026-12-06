"""Regression tests for the viz review fixes (critics C1-C11, Dec 2026)."""

import datetime as dt

import numpy as np
import pytest

from physioex.viz import plot_signals, plot_spectrogram
from physioex.viz._common import Night, Signal, decimate_columns
from physioex.viz.agreement import plot_psd_by_stage
from physioex.viz.signals import multitaper_spectrogram


def _night(seconds=1800, events=None, spo2=None):
    rng = np.random.default_rng(0)
    fs = 64.0
    n = int(seconds * fs)
    t = np.arange(n) / fs
    resp = np.sin(2 * np.pi * 0.25 * t) * 100.0
    resp[int(600 * fs) : int(630 * fs)] *= 0.05  # 30-s apnea
    sigs = {
        "F4": Signal("F4", rng.normal(0, 20, n), fs, "uV", "EEG"),
        "C4": Signal("C4", rng.normal(0, 20, n), fs, "uV", "EEG"),
        "Flow": Signal("Flow", resp, fs, "a.u.", "RESP"),
        "SpO2": Signal(
            "SpO2", spo2 if spo2 is not None else np.full(n, 96.0), fs, "%", "SPO2"
        ),
    }
    labels = np.full(int(seconds // 30), 2)
    return Night(
        signals=sigs,
        labels=labels,
        events=events or [],
        meta={"id": "x"},
        start_time=dt.datetime(2026, 1, 1, 23, 0, 0),
    )


def test_spo2_clip_marker_and_range():
    n = 1800 * 64
    s = np.full(n, 96.0)
    s[600 * 64 : 620 * 64] = 55.0
    fig, ax = plot_signals(_night(spo2=s), start=600, duration=30)
    txt = [t.get_text() for t in ax["signals"].texts]
    assert not any("clipped" in t for t in txt)  # 55 is inside 50-100
    s[600 * 64 : 610 * 64] = 40.0
    fig, ax = plot_signals(_night(spo2=s), start=600, duration=30)
    assert any("clipped, min 40 %" in t.get_text() for t in ax["signals"].texts)


def test_scale_labels_sit_on_their_row():
    fig, ax = plot_signals(_night(), start=0, duration=30)
    a = ax["signals"]
    names = [t.get_text() for t in a.get_yticklabels()]  # bottom to top
    bars = [t for t in a.texts if t.get_text().endswith(("µV", "a.u.", "%"))]
    assert len(bars) == 4
    for t in bars:
        y = t.get_position()[1]
        assert 0 <= round(y) < len(names)  # data coordinate inside a row


def test_resp_gain_is_per_night():
    """An apnea window must stay flat, not be rescaled to full height."""
    night = _night()
    fig, ax = plot_signals(night, start=600, duration=30, channels=["Flow"])
    trace = max(ax["signals"].lines, key=lambda ln: len(ln.get_ydata()))
    ys = np.asarray(trace.get_ydata())
    assert ys.size > 1000
    assert np.ptp(ys) < 0.2  # 5 % breathing at a night-level gain


def test_events_on_every_row_of_modality_and_concept_colours():
    ev = [
        {"type": "arousal", "concept": "arousal", "onset_sec": 5, "duration_sec": 4},
        {
            "type": "respiratory",
            "concept": "central_apnea",
            "onset_sec": 10,
            "duration_sec": 12,
        },
        {
            "type": "respiratory",
            "concept": "obstructive_apnea",
            "onset_sec": 20,
            "duration_sec": 6,
        },
    ]
    fig, ax = plot_signals(_night(events=ev), start=0, duration=30)
    a = ax["signals"]
    leg = [t.get_text() for t in a.get_legend().get_texts()]
    assert leg == ["arousal", "central apnea", "obstructive apnea"]
    # arousal on F4 and C4: two filled boxes with the arousal outline
    from physioex.viz._constants import EVENT_STYLE

    col = EVENT_STYLE["arousal"][1].lower()
    from matplotlib.colors import to_hex

    boxes = [
        c
        for c in a.collections
        if len(c.get_edgecolor()) and to_hex(c.get_edgecolor()[0]) == col
    ]
    assert len(boxes) == 2


def test_xaxis_modes_on_signal_page():
    night = _night()
    for mode in ("seconds", "epochs", "hours", "clock"):
        fig, ax = plot_signals(night, start=60, duration=60, xaxis=mode)
        fig.canvas.draw()
        labs = [t.get_text() for t in ax["signals"].get_xticklabels() if t.get_text()]
        assert labs
    fig, ax = plot_signals(night, start=60, duration=60, xaxis="clock")
    fig.canvas.draw()
    assert "23:01:00" in [t.get_text() for t in ax["signals"].get_xticklabels()]
    fig, ax = plot_signals(night, start=60, duration=60, xaxis="epochs")
    fig.canvas.draw()
    assert "3" in [t.get_text() for t in ax["signals"].get_xticklabels()]
    with pytest.raises(ValueError):
        plot_signals(night, xaxis="minutes")


def test_spectrogram_nan_windows_and_full_extent():
    fs = 64.0
    x = np.random.default_rng(1).normal(0, 1, int(3610 * fs))  # not a whole step
    x[int(300 * fs) : int(360 * fs)] = np.nan
    t, f, p = multitaper_spectrogram(x, fs)
    assert np.isnan(p[:, 10]).all() and np.isnan(p[:, 11]).all()
    assert np.isfinite(p[:, 0]).all()
    ax = plot_spectrogram(x, fs, xaxis="seconds", colorbar=False)
    x0, x1 = ax.collections[0].get_coordinates()[0, [0, -1], 0]
    assert x0 == 0 and x1 == pytest.approx(3610.0)
    ax.figure.clf()


def test_psd_by_stage_skips_missing_and_ci_band():
    fs = 64.0
    x = np.random.default_rng(2).normal(0, 1, int(30 * 40 * fs))
    x[: int(60 * fs)] = np.nan
    hyp = np.repeat([0, 2], 20)
    ax = plot_psd_by_stage(x, hyp, fs=fs, band="ci", log_f=True, n_boot=50)
    labs = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "W (n=18)" in labs and "N2 (n=20)" in labs
    for line in ax.lines:
        assert np.isfinite(line.get_ydata()).all()
    assert ax.get_xscale() == "log"
    ax.figure.clf()


def test_decimate_columns_keeps_tail_and_ignores_nan():
    img = np.arange(10.0)[None, :].repeat(2, 0)
    img[0, 0] = np.nan
    out, f = decimate_columns(img, 4)
    assert f == 3 and out.shape == (2, 4)
    assert out[0, 0] == 1.5 and out[1, -1] == 9.0


# ── attribution ─────────────────────────────────────────────────────────────
from physioex.viz import paper  # noqa: E402
from physioex.viz.attribution import (  # noqa: E402
    plot_attribution_compare,
    plot_attribution_epoch,
    plot_attribution_night,
    plot_tf_attribution,
)


def test_compare_rank_is_nan_safe_and_pooled_warns():
    rng = np.random.default_rng(0)
    a = rng.normal(size=1000)
    b = 1e3 * rng.normal(size=1000)
    a[5] = np.nan
    fig, ax = plot_attribution_compare({"IG": a, "LRP": b}, fs=100.0)
    img = ax["IG"].images[0].get_array()
    assert np.isfinite(img).sum() == 999
    with pytest.warns(UserWarning, match="differ in scale"):
        plot_attribution_compare({"IG": a, "LRP": b}, fs=100.0, normalization="pooled")


def test_night_share_norm_total_ribbon_and_hatched_missing():
    rng = np.random.default_rng(0)
    r = np.abs(rng.normal(size=(100, 3))) * np.array([1.0, 1000.0, 1.0])
    ref = np.full(100, 2)
    ref[:5] = -1
    fig, ax = plot_attribution_night(
        r, ref=ref, row_labels=["EEG", "EOG", "EMG"], missing_rows=["EMG"]
    )
    assert "total" in ax
    img = np.ma.filled(ax["relevance"].images[0].get_array().astype(float), np.nan)
    assert np.nanmax(img) <= 1.0 + 1e-9
    assert np.isnan(img[:, :5]).all()  # unscored epochs
    assert np.isnan(img[2]).all()  # missing row
    hatched = [p for p in ax["relevance"].patches if p.get_hatch() == "///"]
    assert len(hatched) == 1


def test_epoch_block_mean_and_report_range():
    from types import SimpleNamespace

    fs = 100.0
    x = np.random.default_rng(0).normal(size=(3, 1, 3000))
    r = np.random.default_rng(1).normal(size=(3, 1, 3000))
    rep = SimpleNamespace(ratio=np.array([0.98, 1.0, 0.4]))
    fig, ax = plot_attribution_epoch(x, r, fs, report=rep)
    strip = ax["rel:ch0"].images[0].get_array()[0]
    assert np.unique(strip[:50]).size == 1  # 0.5-s block = 50 samples
    assert "range 0.40–1.00" in fig._suptitle.get_text()


def test_tf_extent_is_centred_on_bins():
    r = np.random.default_rng(0).normal(size=(5, 4))
    ax = plot_tf_attribution(r, freqs=[0, 1, 2, 3, 4], times=[0, 2, 4, 6])
    assert ax.images[0].get_extent() == [-1.0, 7.0, -0.5, 4.5]
    ax.figure.clf()


def test_paper_mode_width_and_fonts():
    import matplotlib as mpl

    with paper(width_mm=85, font_pt=7):
        fig, _ = plot_signals(_night(), start=0, duration=30)
        assert mpl.rcParams["font.size"] == 7
    assert fig.get_figwidth() == pytest.approx(85 / 25.4)
    fig, _ = plot_signals(_night(), start=0, duration=30, figsize=(5, 3))
    assert tuple(fig.get_size_inches()) == (5, 3)


def test_transitions_exclude_self():
    from physioex.viz.agreement import plot_transitions

    hyp = np.array([0, 0, 1, 2, 2, 2, 3, 2, 4, 4, 0])
    ax = plot_transitions(hyp, exclude_self=True)
    t = ax.images[0].get_array()
    t = np.ma.filled(t.astype(float), np.nan)
    assert np.isnan(np.diag(t)).all()
    rows = np.nansum(t, axis=1)
    assert np.allclose(rows[rows > 0], 1.0)
    ax.figure.clf()
