"""Interactive night browser (plotly) and live app (plotly-resampler)."""

import base64

import numpy as np

from physioex.viz._constants import SPO2_RANGE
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
        n,
        tmp_path / "night.html",
        probs=probs,
        rel_night=rel,
        rel_rows=["ch0", "ch2"],
        raw_mb=0,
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


def test_night_app_parity_with_browser():
    """Same rows as the browser: hypnodensity, events, relevance, conventions."""
    import datetime as dt

    pytest.importorskip("plotly_resampler")
    n = _night(hours=0.5, n_ch=3)
    n.events = [
        {"type": "arousal", "concept": "arousal", "onset_sec": 60, "duration_sec": 5}
    ]
    n.start_time = dt.datetime(2026, 1, 1, 23, 0)
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(5), n.n_epochs)
    rel = rng.random((n.n_epochs, 2))
    fig = ia.night_app(
        n, probs=probs, rel_night=rel, rel_rows=["a", "b"], run=False, xaxis="clock"
    )
    names = [d.name for d in fig.data]
    for want in ("N2", "REM", "arousal", "reference", "predicted"):
        assert want in names
    assert any(d.type == "heatmap" for d in fig.data)
    lay = fig.layout
    flipped = [
        k for k in lay if k.startswith("yaxis") and lay[k].autorange == "reversed"
    ]
    assert len(flipped) >= 2  # EEG/EOG negative-up (+ events/relevance rows)
    assert lay.xaxis.type == "date"
    hf = fig.hf_data[0]
    assert hf["y"].dtype == np.float32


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
    assert tuple(ia._robust_range(spo2, spo2.data)) == SPO2_RANGE


def _payload(html):
    import json as _json
    import re

    m = re.search(r"var P = (\[.*?\]);\n", html, re.S)
    return _json.loads(m.group(1))


def test_night_browser_raw_level_last_epoch_and_clock(tmp_path):
    import datetime as dt
    import warnings

    n = _night(hours=0.5, n_ch=2)
    n.start_time = dt.datetime(2026, 1, 1, 22, 30)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing truncated for a short night
        out = ia.night_browser(n, tmp_path / "c.html", xaxis="clock")
    html = out.read_text()
    P = _payload(html)
    assert all(p["raw"] is not None for p in P)
    raw = P[0]["raw"]
    assert len(raw["b64"]) == n.n_epochs
    # 8-bit chunk round trip within one step
    import base64

    q = np.frombuffer(base64.b64decode(raw["b64"][2]), np.uint8).astype(float)
    y = q * raw["scale"][2] + raw["offset"][2]
    sig = list(n.signals.values())[0]
    w = raw["w"]
    from physioex.viz.signals import _display_filter
    from physioex.viz._constants import DISPLAY_FILTERS

    ref = _display_filter(sig.data.astype(float), sig.fs, DISPLAY_FILTERS[sig.modality])
    assert np.allclose(y, ref[2 * w : 3 * w], atol=raw["scale"][2])
    assert '"type":"date"' in html.replace(" ", "")
    assert "keydown" in html and "y: fit view" in html


def test_night_browser_hypnogram_reaches_the_end(tmp_path):
    go = pytest.importorskip("plotly.graph_objects")
    n = _night(hours=0.5, n_ch=1)
    out = ia.night_browser(n, tmp_path / "e.html", raw_mb=0)
    html = out.read_text()
    import json as _json
    import re

    m = re.search(r'Plotly\.newPlot\(\s*"[^"]+",\s*(\[.*?\]),\s*\{', html, re.S)
    data = _json.loads(m.group(1))
    hyp = [d for d in data if d.get("name") == "reference"][0]
    xs = hyp["x"]
    if isinstance(xs, dict):  # plotly 6 typed arrays
        xs = np.frombuffer(base64.b64decode(xs["bdata"]), dtype=xs["dtype"])
    assert float(xs[-1]) * 3600 == pytest.approx(n.n_epochs * n.epoch_sec)


def test_night_browser_budget_and_raw_warnings(tmp_path):
    n = _night(hours=8.0)
    with pytest.warns(UserWarning) as rec:
        ia.night_browser(n, tmp_path / "w.html", budget_mb=5.5, raw_mb=1.0)
    msgs = " ".join(str(w.message) for w in rec)
    assert "budget_mb=5.5" in msgs and "raw_mb=1" in msgs
