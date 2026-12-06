"""Structural tests for physioex.viz (no image baselines)."""

import datetime as dt
import warnings

import numpy as np
import pytest
import torch
from matplotlib.colors import CenteredNorm, Normalize
from matplotlib.figure import Figure

from physioex.viz import (
    plot_attribution_epoch,
    plot_attribution_night,
    plot_epoch,
    plot_hypnodensity,
    plot_hypnogram,
    plot_night,
    plot_signals,
    plot_spectrogram,
)
from physioex.viz._common import (
    Night,
    Signal,
    dedup_events,
    minmax_envelope,
    night_from_item,
)
from physioex.viz._constants import HYPNO_ORDER, SLEEP_BANDS
from physioex.viz.attribution import (
    plot_attribution_compare,
    plot_band_attribution,
    plot_tf_attribution,
    sg_band_edges,
)
from physioex.viz.hypnogram import plot_confidence
from physioex.viz.signals import multitaper_spectrogram

RNG = np.random.default_rng(0)


def _night(n=40, fs=64, missing=False, unit="uV", physical=True, age=None):
    sigs = {
        "C4-M1": Signal(
            "C4-M1", RNG.normal(0, 30, n * 30 * fs), fs, unit, "EEG", physical=physical
        ),
        "E1-M2": Signal(
            "E1-M2", RNG.normal(0, 30, n * 30 * fs), fs, unit, "EOG", physical=physical
        ),
        "Chin": Signal(
            "Chin",
            RNG.normal(0, 5, n * 30 * fs),
            fs,
            unit,
            "EMG",
            available=not missing,
            physical=physical,
        ),
    }
    labels = np.array(([0, 1, 2, 3, 4] * n)[:n])
    labels[5] = -1
    return Night(signals=sigs, labels=labels, meta={} if age is None else {"age": age})


def _ticklabels(ax):
    return [t.get_text() for t in ax.get_yticklabels()]


# ── hypnogram ────────────────────────────────────────────────────────────────
def test_hypnogram_order_and_gap():
    h = np.array([0, 1, 2, 3, 4, -1, 2])
    ax = plot_hypnogram(h)
    assert isinstance(ax.figure, Figure)
    assert _ticklabels(ax) == ["N3", "N2", "N1", "REM", "W"]  # bottom->top
    line = ax.get_lines()[0]
    y = line.get_ydata()
    assert np.isnan(y[5])  # unscored epoch is a gap, never drawn at W
    assert y[0] == 4 and y[4] == 3  # W top, REM below it


def test_hypnogram_four_classes_and_torch():
    ax = plot_hypnogram(torch.tensor([0, 1, 2, 3]), n_classes=4)
    assert _ticklabels(ax) == ["Deep", "Light", "REM", "W"]
    assert HYPNO_ORDER[4] == (0, 3, 1, 2)


def test_hypnogram_mismatch_and_length_check():
    ax = plot_hypnogram([0, 1, 2], ref=[0, 2, 2])
    assert len(ax.patches) >= 1  # mismatch span
    with pytest.raises(ValueError):
        plot_hypnogram([0, 1], ref=[0, 1, 2])


def test_clock_axis_needs_start_time():
    with pytest.raises(ValueError):
        plot_hypnogram([0, 1], xaxis="clock")
    ax = plot_hypnogram(
        [0, 1], xaxis="clock", start_time=dt.datetime(2026, 1, 1, 22, 30)
    )
    assert ax.get_xlabel() == "Clock time"


# ── hypnodensity ─────────────────────────────────────────────────────────────
def test_hypnodensity_warns_on_bad_sum_and_rejects_logits():
    p = RNG.dirichlet(np.ones(5), 10)
    plot_hypnodensity(p, ref=np.zeros(10, int))
    with pytest.warns(UserWarning, match="do not sum to 1"):
        plot_hypnodensity(p * 0.5)
    with pytest.raises(ValueError, match="logits"):
        plot_hypnodensity(RNG.normal(size=(10, 5)) * 5)


def test_hypnodensity_stack_order_w_on_top():
    p = np.tile([0.2, 0.2, 0.2, 0.2, 0.2], (4, 1))
    ax = plot_hypnodensity(p, legend=True)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["W", "REM", "N1", "N2", "N3"]


def test_confidence_entropy_range():
    ax = plot_confidence(np.full((5, 5), 0.2), kind="entropy")
    assert np.allclose(ax.get_lines()[0].get_ydata(), 1.0)


# ── signals ──────────────────────────────────────────────────────────────────
def test_signal_page_negative_up_and_scale_labels():
    n = _night()
    fig, axs = plot_signals(n, start=30, duration="staging")
    ax = axs["signals"]
    assert _ticklabels(ax) == ["Chin", "E1-M2", "C4-M1"]
    texts = [t.get_text() for t in ax.texts]
    assert "75 µV" in texts and "50 µV" in texts
    assert "negative up" in ax.get_title(loc="right")


def test_pediatric_sensitivity_from_age():
    fig, axs = plot_signals(_night(age=7), duration=30)
    assert "150 µV" in [t.get_text() for t in axs["signals"].texts]


def test_non_physical_units_are_au():
    fig, axs = plot_signals(_night(unit="a.u.", physical=False), duration=30)
    texts = [t.get_text() for t in axs["signals"].texts]
    assert not any("µV" in t for t in texts)
    assert any("a.u." in t for t in texts)


def test_missing_channel_row():
    fig, axs = plot_signals(_night(missing=True), duration=30)
    assert "missing" in [t.get_text() for t in axs["signals"].texts]


def test_plot_epoch_frames_target():
    fig, axs = plot_epoch(_night(), 3, context=1)
    lo, hi = axs["signals"].get_xlim()
    assert (lo, hi) == (60.0, 150.0)


def test_decimation_caps_points():
    idx, lo, hi = minmax_envelope(np.arange(1_000_000, dtype=float), max_points=4000)
    assert idx.shape[0] <= 2000 and lo[0] == 0 and hi[-1] == 999_999
    i2, a, b = minmax_envelope(np.arange(10.0))
    assert a is b  # short signals are drawn untouched


def test_multitaper_tone_peak():
    fs = 100.0
    t = np.arange(0, 120, 1 / fs)
    _, f, psd = multitaper_spectrogram(np.sin(2 * np.pi * 11.0 * t), fs)
    assert abs(f[np.argmax(psd.mean(axis=1))] - 11.0) < 0.2


def test_spectrogram_units_label():
    ax = plot_spectrogram(RNG.normal(size=64 * 300), 64.0, unit="uV")
    cb_label = ax.figure.axes[-1].get_ylabel()
    assert "uV²/Hz" in cb_label and "dB" in cb_label


# ── events / items ───────────────────────────────────────────────────────────
def test_event_dedup():
    ev = {
        "type": "respiratory",
        "concept": "hypopnea",
        "onset_sec": 25.0,
        "duration_sec": 20.0,
    }
    assert len(dedup_events([[ev], [dict(ev)], []])) == 1


def test_night_from_item(fake_edf_dataset):
    ds = fake_edf_dataset(sequence_length=0)
    item = ds[0]
    n = night_from_item(item, dataset=ds)
    assert n.labels is not None and n.labels.shape[0] == n.n_epochs
    assert len(n.signals) >= 1
    s = next(iter(n.signals.values()))
    assert s.data.ndim == 1 and s.fs > 0
    fig, axs = plot_night(n, probs=np.full((n.n_epochs, 5), 0.2))
    assert {"reference", "hypnogram", "hypnodensity"} <= set(axs)


def test_night_from_item_without_dataset_is_au(fake_edf_dataset):
    ds = fake_edf_dataset(sequence_length=0)
    n = night_from_item(ds[0])
    assert all(s.unit == "a.u." for s in n.signals.values())


# ── attributions ─────────────────────────────────────────────────────────────
def test_attribution_epoch_context_and_signed_norm():
    x = RNG.normal(size=(3, 2, 300))
    fig, axs = plot_attribution_epoch(
        x,
        RNG.normal(size=x.shape),
        100,
        channel_names=["C4", "E1"],
        method="IG",
        baseline="zeros",
    )
    strip = axs["rel:C4"]
    im = strip.get_images()[0]
    assert isinstance(im.norm, CenteredNorm) and im.norm.vcenter == 0
    assert im.get_cmap().name == "RdBu_r"
    assert "target epoch 2/3" in fig._suptitle.get_text()
    framed = [
        p
        for p in strip.patches
        if p.get_edgecolor()[0] > 0.5 and p.get_facecolor()[3] == 0
    ]
    assert framed  # target frame


def test_attribution_epoch_abs_is_sequential_and_missing():
    x = RNG.normal(size=(2, 300))
    fig, axs = plot_attribution_epoch(
        x,
        RNG.normal(size=x.shape),
        100,
        channel_names=["C4", "Chin"],
        missing=["Chin"],
        signed=False,
    )
    im = axs["rel:C4"].get_images()[0]
    assert type(im.norm) is Normalize and im.norm.vmin == 0
    assert not axs["rel:Chin"].get_images()  # missing channel not drawn as zero


def test_attribution_epoch_shape_checks():
    with pytest.raises(ValueError):
        plot_attribution_epoch(np.zeros((2, 10)), np.zeros((2, 11)), 10)
    with pytest.raises(ValueError):
        plot_attribution_epoch(
            np.zeros((3, 1, 10)), np.zeros((3, 1, 10)), 10, target_epoch=3
        )


def test_sg_band_edges_match_rfftfreq():
    fs, n, step = 100.0, 3000, 1.0
    edges = sg_band_edges(fs, n, step)
    freqs = np.fft.rfftfreq(n, 1 / fs)
    bin_step = round(step / (fs / n))
    assert edges.shape[0] == int(np.ceil(freqs.shape[0] / bin_step)) + 1
    assert edges[0] == 0 and edges[-1] == fs / 2
    centres = np.array(
        [freqs[i : i + bin_step].mean() for i in range(0, freqs.shape[0], bin_step)]
    )
    assert np.all((centres >= edges[:-1]) & (centres <= edges[1:]))


def test_sg_band_edges_against_spectralgradients():
    sg_mod = pytest.importorskip("physioex.explain.posthoc.spectralgradients")
    import inspect

    params = inspect.signature(sg_mod.SpectralGradients.__init__).parameters
    if "fs" not in params or "freq_step" not in params:
        pytest.skip("SpectralGradients signature changed")
    sg = sg_mod.SpectralGradients.__new__(sg_mod.SpectralGradients)
    sg.fs, sg.freq_step = 100.0, 2.0
    centres = sg.band_frequencies(3000).numpy().astype(float)
    edges = sg_band_edges(100.0, 3000, 2.0)
    assert edges.shape[0] == centres.shape[0] + 1
    assert np.all((centres >= edges[:-1] - 1e-4) & (centres <= edges[1:] + 1e-4))


def test_band_attribution_modes():
    edges = sg_band_edges(100.0, 3000, 1.0)
    r = RNG.normal(size=(edges.shape[0] - 1, 3000))
    ax = plot_band_attribution(r, edges)
    assert len(ax.patches) > 0
    assert [t.get_text() for t in ax.texts][: len(SLEEP_BANDS)] == list(SLEEP_BANDS)
    ax = plot_band_attribution(
        r, fs=100.0, signal_length=3000, freq_step=1.0, mode="tf", signed=False
    )
    assert type(ax.collections[0].norm) is Normalize
    with pytest.raises(ValueError):
        plot_band_attribution(r, edges[:-1])


def test_tf_attribution_layouts():
    r = RNG.normal(size=(129, 29))
    ax_ft = plot_tf_attribution(r, n_fft=256)
    ax_tf = plot_tf_attribution(r.T, axes="tf", n_fft=256)
    assert (
        ax_ft.get_images()[0].get_array().shape
        == ax_tf.get_images()[0].get_array().shape
        == (129, 29)
    )
    with pytest.raises(ValueError, match="n_fft"):
        plot_tf_attribution(r.T, n_fft=256)  # wrong layout caught
    ax = plot_tf_attribution(r, spectrogram=np.abs(r) + 1)
    assert len(ax.get_images()) == 1


def test_attribution_night_rules():
    rel = RNG.random((50, 3))
    ref = np.zeros(50, int)
    ref[10] = -1
    fig, axs = plot_attribution_night(
        rel,
        hyp=np.zeros(50, int),
        ref=ref,
        row_labels=["C4", "E1", "Chin"],
        missing_rows=["Chin"],
    )
    arr = np.ma.filled(
        axs["relevance"].get_images()[0].get_array().astype(float), np.nan
    )
    assert np.isnan(arr[:, 10]).all()  # unscored epoch masked
    assert np.isnan(arr[2]).all()  # missing channel hatched, not zero
    assert "context epochs excluded" in fig._suptitle.get_text()
    with pytest.raises(ValueError, match="per_epoch"):
        plot_attribution_night(rel, norm="per_epoch")
    with pytest.raises(ValueError, match="rows='band'"):
        plot_attribution_night(rel, signed=True)
    fig, axs = plot_attribution_night(rel - 0.5, rows="band", signed=True)
    assert isinstance(axs["relevance"].get_images()[0].norm, CenteredNorm)


def test_nan_relevance_preserved():
    rel = RNG.random((20, 2))
    rel[3, 0] = np.nan
    fig, axs = plot_attribution_night(rel)
    arr = np.ma.filled(
        axs["relevance"].get_images()[0].get_array().astype(float), np.nan
    )
    assert np.isnan(arr[0, 3])


def test_attribution_compare():
    a = RNG.normal(size=500)
    fig, axs = plot_attribution_compare({"IG": a, "LRP": a * 2}, signal=a, fs=100)
    assert "ρ=1.00" in _ticklabels(axs["LRP"])[0]
    fig, axs = plot_attribution_compare({"IG": a, "LRP": -a}, normalization="rank")


# ── composite ────────────────────────────────────────────────────────────────
def test_plot_night_panels_shared_axis():
    n = _night(n=30)
    n.events = [
        {
            "type": "respiratory",
            "concept": "hypopnea",
            "onset_sec": 100.0,
            "duration_sec": 12.0,
        }
    ]
    p = RNG.dirichlet(np.ones(5), 30)
    fig, axs = plot_night(
        n,
        probs=p,
        rel_night=RNG.random((30, 2)),
        rel_rows=["C4", "E1"],
        lights_off=60.0,
    )
    assert list(axs) == [
        "spectrogram",
        "reference",
        "hypnogram",
        "hypnodensity",
        "events",
        "relevance",
    ]
    xl = {tuple(np.round(a.get_xlim(), 6)) for a in axs.values()}
    assert len(xl) == 1


def test_composite_into_subfigure():
    fig = Figure()
    sf = fig.subfigures(1, 2)
    out_fig, axs = plot_attribution_night(RNG.random((10, 2)), fig=sf[0])
    assert out_fig is sf[0]


def test_channel_label_uses_physical_name():
    from physioex.viz._common import _channel_label

    assert (
        _channel_label({"physical": ["C4", "M1"], "original_name": "EEG"}, "EEG_0")
        == "C4-M1"
    )
    assert (
        _channel_label({"physical": "EEG Fpz-Cz", "original_name": "EEG"}, "EEG_0")
        == "EEG Fpz-Cz"
    )
    assert _channel_label({"physical": None, "original_name": "EMG"}, "EMG_0") == "EMG"


def test_missing_channels_from_subject_meta():
    item = {
        "signals": {"EEG_0": torch.zeros(2, 60), "EMG_0": torch.zeros(2, 60)},
        "channel_order": ["EEG_0", "EMG_0"],
        "channel_info": {
            "EEG_0": {
                "original_name": "EEG",
                "physical": "C4-M1",
                "modality": "EEG",
                "fs_out": 2.0,
            },
            "EMG_0": {
                "original_name": "EMG",
                "physical": None,
                "modality": "EMG",
                "fs_out": 2.0,
            },
        },
        "labels": torch.tensor([0, 2]),
        "subject": {"missing_channels": ["EMG"]},
        "events": [[], []],
    }
    n = night_from_item(item)
    assert n.signals["C4-M1"].available and not n.signals["EMG"].available


def test_eeg_rows_frontal_central_occipital():
    from physioex.viz._common import sort_channels

    sig = lambda n, m: Signal(n, np.zeros(10), 1.0, "uV", m)  # noqa: E731
    order = sort_channels(
        {
            n: sig(n, m)
            for n, m in [
                ("EMG chin", "EMG"),
                ("EEG O2-M1", "EEG"),
                ("EEG C4-M1", "EEG"),
                ("EEG F4-M1", "EEG"),
                ("EOG E1-M2", "EOG"),
            ]
        }
    )
    assert [s.name for s in order] == [
        "EEG F4-M1",
        "EEG C4-M1",
        "EEG O2-M1",
        "EOG E1-M2",
        "EMG chin",
    ]
