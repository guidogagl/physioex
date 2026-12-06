"""Interactive night browser (plotly) and live app (plotly-resampler)."""

import numpy as np
import pytest

from physioex.viz import Night, Signal
from physioex.viz import interactive as ia

plotly = pytest.importorskip("plotly")


def _night(hours=8.0, fs=256, n_ch=6, seed=0):
    rng = np.random.default_rng(seed)
    n_ep = int(hours * 120)
    mods = ["EEG", "EEG", "EOG", "EMG", "ECG", "RESP"][:n_ch]
    sig = {
        f"ch{i}": Signal(
            f"ch{i}", rng.normal(0, 30, n_ep * 30 * fs).astype(np.float32), fs, "uV", m
        )
        for i, m in enumerate(mods)
    }
    hyp = rng.integers(0, 5, n_ep)
    hyp[:4] = -1
    ev = [
        {
            "type": "respiratory",
            "concept": "apnea",
            "onset_sec": 600.0,
            "duration_sec": 20.0,
        }
    ]
    return Night(signals=sig, labels=hyp, events=ev, meta={"id": "synthetic"})


def test_quantise_roundtrip_and_nan():
    lo = np.array([-1.0, 0.0, np.nan, 2.0])
    hi = np.array([1.0, 0.5, np.nan, 3.0])
    q, scale, vmin = ia._quantise(lo, hi)
    assert q.dtype == np.int16
    inter = np.empty(8)
    inter[0::2], inter[1::2] = lo, hi
    deq = (q.astype(float) + 32500) * scale + vmin
    ok = np.isfinite(inter)
    assert np.allclose(deq[ok], inter[ok], atol=scale)
    assert (q == -32768).sum() == 2  # NaN sentinel kept


def test_envelope_bounds():
    y = np.sin(np.linspace(0, 100, 10_000))
    lo, hi = ia._envelope(y, fs=100.0, bin_sec=1.0)
    assert len(lo) == len(hi) == 100
    assert np.all(lo <= hi) and lo.min() >= -1 and hi.max() <= 1


def test_levels_respect_budget():
    n = _night(hours=8.0)
    small = ia._choose_levels(list(n.signals.values()), budget_mb=8.0)
    big = ia._choose_levels(list(n.signals.values()), budget_mb=40.0)
    assert small[0] == 30.0 and len(small) <= len(big)


def test_night_browser_8h_within_budget(tmp_path):
    n = _night(hours=8.0)
    rng = np.random.default_rng(1)
    probs = rng.dirichlet(np.ones(5), n.n_epochs)
    rel = rng.random((n.n_epochs, 2))
    out = ia.night_browser(
        n, tmp_path / "night.html", probs=probs, rel_night=rel, rel_rows=["ch0", "ch2"]
    )
    size_mb = out.stat().st_size / 1e6
    assert size_mb <= 20.0
    html = out.read_text()
    assert "<script src=" not in html  # plotly.js embedded, offline
    assert "plotly_relayout" in html
    assert html.count('"b64"') >= 6  # one pyramid per channel, embedded


def test_night_browser_small(tmp_path):
    n = _night(hours=0.5, n_ch=2)
    links = ia.export_epoch_pages(n, [3, 7], tmp_path / "pages", dpi=40)
    assert set(links) == {3, 7}
    assert all((tmp_path / "pages" / f).exists() for f in links.values())
    out = ia.night_browser(n, tmp_path / "n.html", epoch_links=links)
    html = out.read_text()
    assert "<script src=" not in html and "plotly_relayout" in html
    assert links[3] in html


def test_top_relevance_epochs():
    rel = np.zeros((10, 3))
    rel[4] = 5
    rel[8] = 2
    rel[1, 0] = np.nan
    assert ia.top_relevance_epochs(rel, k=2) == [4, 8]


def test_night_browser_needs_something(tmp_path):
    n = Night(signals={}, labels=None)
    with pytest.raises(ValueError):
        ia.night_browser(n, tmp_path / "x.html")


def test_free_port_is_bindable():
    import socket

    port = ia._free_port()
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))


def test_night_app_builds_without_serving():
    pytest.importorskip("plotly_resampler")
    n = _night(hours=0.5, n_ch=2)
    probs = np.random.default_rng(0).dirichlet(np.ones(5), n.n_epochs)
    fig = ia.night_app(n, probs=probs, run=False)
    assert len(fig.data) >= 2


def test_night_browser_conventions(tmp_path):
    """EEG/EOG negative-up and display filters, as in the static plot_signals."""
    n = _night(hours=0.25, n_ch=4)
    out = ia.night_browser(n, tmp_path / "c.html")
    html = out.read_text()
    assert html.count("neg. up") == 3  # ch0, ch1 (EEG), ch2 (EOG); not EMG
    raw = ia.night_browser(n, tmp_path / "r.html", filters=False, negative_up=False)
    assert "neg. up" not in raw.read_text()


def test_robust_range_ignores_artefacts():
    y = np.random.default_rng(0).normal(0, 30, 10_000)
    y[:5] = 5000.0
    s = Signal("C4", y, 1.0, "uV", "EEG")
    lo, hi = ia._robust_range(s, y)
    assert -150 < lo < -50 and 50 < hi < 150
    spo2 = Signal("SpO2", np.full(10, 95.0), 1.0, "%", "SPO2")
    assert tuple(ia._robust_range(spo2, spo2.data)) == (70.0, 100.0)
