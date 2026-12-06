"""Interactive whole-night browser: one self-contained offline HTML file (plotly).

Every channel is stored as a min/max *pyramid*: envelopes at several bin widths
(30 s, 5 s, 1 s, 0.25 s, ... down to what the size budget allows), quantised
to int16 and embedded as base64. A small script swaps the level on every zoom,
so the whole night stays light while zooming in shows finer envelopes. The
file needs no server and no internet (plotly.js is embedded), so it opens
from a cluster's output folder, in Herdr, or on a laptop.

The finest level is an envelope, not the raw samples: for a sample-level
30-s page use :func:`physioex.viz.plot_epoch` (static) or :func:`night_app`
(live server, full resolution). Needs ``plotly`` (``physioex[viz-interactive]``).
"""

from __future__ import annotations

import base64
import json
import socket
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from ._common import ArrayLike, Night, sort_channels, stage_scheme, to_numpy
from ._constants import (
    DISPLAY_FILTERS,
    EVENT_STYLE,
    NEGATIVE_UP,
    SPO2_RANGE,
    STAGE_COLORS,
)
from .signals import _display_filter

#: Candidate pyramid bin widths in seconds, coarse to fine.
PYRAMID_LEVELS = (30.0, 5.0, 1.0, 0.25, 1 / 16, 1 / 64)
#: Envelope bins drawn at most per trace after a zoom.
MAX_BINS_IN_VIEW = 4000
#: Rough size of the embedded plotly.js bundle, MB (counted in the budget).
_PLOTLYJS_MB = 4.8


def _import_plotly():
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:  # pragma: no cover - exercised only without plotly
        raise ImportError(
            "night_browser needs plotly: pip install 'physioex[viz-interactive]'"
        ) from exc
    return go, make_subplots


def _envelope(y: np.ndarray, fs: float, bin_sec: float):
    """Min/max per bin of ``bin_sec`` seconds; returns (lo, hi) float arrays."""
    w = max(1, int(round(bin_sec * fs)))
    n = y.shape[0] // w * w
    if n == 0:
        return np.array([np.nan]), np.array([np.nan])
    blk = y[:n].reshape(-1, w)
    with np.errstate(all="ignore"):
        lo, hi = np.nanmin(blk, axis=1), np.nanmax(blk, axis=1)
    return lo, hi


def _quantise(lo: np.ndarray, hi: np.ndarray):
    """Interleave (lo, hi) and quantise to int16; NaN -> -32768."""
    inter = np.empty(lo.shape[0] * 2)
    inter[0::2], inter[1::2] = lo, hi
    finite = np.isfinite(inter)
    if not finite.any():
        return np.full(inter.shape, -32768, np.int16), 1.0, 0.0
    vmin, vmax = float(inter[finite].min()), float(inter[finite].max())
    scale = (vmax - vmin) / 65000.0 or 1.0
    q = np.where(finite, np.round((inter - vmin) / scale) - 32500, -32768)
    return q.astype(np.int16), scale, vmin


def _pyramid(sig, levels: Sequence[float]) -> List[Dict]:
    y = np.asarray(sig.data, dtype=float)
    out = []
    for b in levels:
        if b < 1.0 / sig.fs:
            continue
        lo, hi = _envelope(y, sig.fs, b)
        q, scale, vmin = _quantise(lo, hi)
        out.append(
            {
                "bin": b,
                "n": int(lo.shape[0]),
                "scale": scale,
                "offset": vmin,
                "b64": base64.b64encode(q.tobytes()).decode("ascii"),
            }
        )
    return out


def _choose_levels(sigs, budget_mb: float) -> List[float]:
    """Coarse-to-fine levels whose total embedded size fits ``budget_mb``."""
    dur = max(s.duration for s in sigs)
    total = _PLOTLYJS_MB
    chosen = []
    for b in PYRAMID_LEVELS:
        mb = len(sigs) * (dur / b) * 2 * 2 * 4 / 3 / 1e6  # 2 values, int16, base64
        if chosen and total + mb > budget_mb:
            break
        chosen.append(b)
        total += mb
    return chosen


_JS = r"""
(function(){
  var gd = document.getElementById('{plot_id}');
  var P = __PYRAMIDS__;           // [{trace, levels:[{bin,n,scale,offset,b64}]}]
  var MAXB = __MAXBINS__;
  var LINKS = __LINKS__;          // {epoch: url}
  var XSCALE = __XSCALE__;        // seconds per x unit
  var cache = {};
  function decode(tr, li){
    var k = tr + ':' + li;
    if (cache[k]) return cache[k];
    var L = P[tr].levels[li], bin = atob(L.b64), n = bin.length / 2;
    var q = new Int16Array(n);
    for (var i = 0; i < n; i++){ var v = bin.charCodeAt(2*i) | (bin.charCodeAt(2*i+1) << 8); q[i] = v > 32767 ? v - 65536 : v; }
    var y = new Float64Array(n);
    for (var j = 0; j < n; j++){ y[j] = q[j] === -32768 ? NaN : (q[j] + 32500) * L.scale + L.offset; }
    return (cache[k] = y);
  }
  function draw(x0, x1){
    var s0 = x0 * XSCALE, s1 = x1 * XSCALE, span = Math.max(s1 - s0, 1e-9);
    var xs = [], ys = [], idx = [];
    P.forEach(function(p, t){
      var li = 0;
      for (var l = 0; l < p.levels.length; l++){ if (span / p.levels[l].bin <= MAXB) li = l; }
      var L = p.levels[li], y = decode(t, li);
      var a = Math.max(0, Math.floor(s0 / L.bin) - 1), b = Math.min(L.n, Math.ceil(s1 / L.bin) + 1);
      var X = [], Y = [];
      for (var i = a; i < b; i++){
        var xc = (i + 0.5) * L.bin / XSCALE;
        X.push(xc, xc); Y.push(isNaN(y[2*i]) ? null : y[2*i], isNaN(y[2*i+1]) ? null : y[2*i+1]);
      }
      xs.push(X); ys.push(Y); idx.push(p.trace);
    });
    Plotly.restyle(gd, {x: xs, y: ys}, idx);
  }
  var full = gd.layout.xaxis.range ? gd.layout.xaxis.range.slice() : null;
  gd.on('plotly_relayout', function(ev){
    var r0 = null, r1 = null;
    Object.keys(ev).forEach(function(k){
      var m = k.match(/^xaxis\d*\.range\[(0|1)\]$/);
      if (m){ if (m[1] === '0') r0 = ev[k]; else r1 = ev[k]; }
      if (/^xaxis\d*\.range$/.test(k)){ r0 = ev[k][0]; r1 = ev[k][1]; }
      if (/^xaxis\d*\.autorange$/.test(k) && full){ r0 = full[0]; r1 = full[1]; }
    });
    if (r0 !== null && r1 !== null) draw(+r0, +r1);
  });
  gd.on('plotly_click', function(ev){
    var p = ev.points && ev.points[0];
    if (!p || p.customdata === undefined) return;
    var url = LINKS[String(p.customdata)];
    if (url) window.open(url, '_blank');
  });
})();
"""


def _robust_range(sig, y: np.ndarray):
    """Initial y range: fixed for SpO2, else median +/- 1.1 x the 99th
    percentile of the deviation, so a few artefacts do not flatten the night
    (double-click restores the full range)."""
    if sig.modality == "SPO2" and sig.physical:
        return SPO2_RANGE
    y = y[np.isfinite(y)]
    if y.size == 0:
        return -1.0, 1.0
    med = float(np.median(y))
    half = 1.1 * float(np.percentile(np.abs(y - med), 99)) or 1.0
    return med - half, med + half


def night_browser(
    night: Night,
    path: Union[str, Path],
    probs: Optional[ArrayLike] = None,
    hyp: Optional[ArrayLike] = None,
    *,
    rel_night: Optional[ArrayLike] = None,
    rel_rows: Optional[Sequence[str]] = None,
    channels: Optional[Sequence[str]] = None,
    budget_mb: float = 20.0,
    epoch_links: Optional[Dict[int, str]] = None,
    title: Optional[str] = None,
    filters: bool = True,
    negative_up: bool = True,
) -> Path:
    """Write the night as one self-contained, offline, zoomable HTML file.

    Rows on one shared time axis (hours): each available channel (min/max
    envelope, refined on zoom), reference hypnogram, predicted hypnogram
    (``hyp`` or argmax of ``probs``), hypnodensity, event lanes, and the
    ``rel_night`` ``(N, R)`` heatmap of own-epoch ``Σ|R|`` (sequential map).

    Args:
        path: output ``.html`` file.
        budget_mb: size budget of the file; pyramid levels finer than what
            fits are dropped (the 30-s level is always kept).
        epoch_links: ``{epoch (0-based): url}``; clicking that epoch in a
            hypnogram opens the url (e.g. a :func:`plot_epoch` PNG written next
            to the HTML, see :func:`export_epoch_pages`).
        filters: apply the display band-pass of each modality
            (``DISPLAY_FILTERS``, as in :func:`plot_signals`) to the whole
            signal before building the envelopes; skipped for channels the
            pipeline already filtered.
        negative_up: draw EEG/EOG with negative voltage up (clinical
            convention, as in :func:`plot_signals`).

    Returns:
        The path written.
    """
    go, make_subplots = _import_plotly()
    from .hypnogram import check_probs

    es = night.epoch_sec
    sigs = [
        s
        for s in sort_channels(night.signals, channels)
        if s.available and s.data.size > 1
    ]
    if filters:
        sigs = [
            s
            if s.prefiltered
            else replace(
                s,
                data=_display_filter(
                    to_numpy(s.data).astype(float),
                    s.fs,
                    DISPLAY_FILTERS.get(s.modality),
                ),
            )
            for s in sigs
        ]
    p = check_probs(probs) if probs is not None else None
    h = (
        to_numpy(hyp).astype(int).reshape(-1)
        if hyp is not None
        else (np.nanargmax(p, axis=1) if p is not None else None)
    )
    nc = p.shape[1] if p is not None else night.n_classes
    names, order = stage_scheme(nc)
    ev_types = [t for t in EVENT_STYLE if any(e.get("type") == t for e in night.events)]
    ev_types += sorted({e.get("type") for e in night.events} - set(ev_types) - {None})

    rows, heights = [], []
    for s in sigs:
        rows.append(("sig", s))
        heights.append(1.0)
    if night.labels is not None:
        rows.append(("ref", None)), heights.append(0.9)
    if h is not None:
        rows.append(("hyp", None)), heights.append(0.9)
    if p is not None:
        rows.append(("dens", None)), heights.append(1.0)
    if ev_types:
        rows.append(("events", None)), heights.append(0.25 * len(ev_types) + 0.3)
    if rel_night is not None:
        rows.append(("rel", None)), heights.append(
            max(0.8, 0.25 * to_numpy(rel_night).shape[1])
        )
    if not rows:
        raise ValueError("nothing to draw")
    tot = sum(heights)
    fig = make_subplots(
        rows=len(rows),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.012,
        row_heights=[x / tot for x in heights],
    )
    n_ep = night.n_epochs
    centres_h = (np.arange(n_ep) + 0.5) * es / 3600.0
    edges_h = np.arange(n_ep + 1) * es / 3600.0
    levels = _choose_levels(sigs, budget_mb) if sigs else []
    pyramids, trace_i = [], 0
    level_y = {code: len(order) - 1 - i for i, code in enumerate(order)}

    def hyp_trace(lab, name, row, color):
        lab = np.asarray(lab, int)
        y = [level_y.get(int(v)) if v >= 0 else None for v in lab]
        txt = [
            f"epoch {i + 1}: {names[v] if v >= 0 else 'unscored'}"
            for i, v in enumerate(lab)
        ]
        fig.add_trace(
            go.Scatter(
                x=edges_h[:-1],
                y=y,
                mode="lines",
                line=dict(shape="hv", color=color, width=1.2),
                name=name,
                customdata=np.arange(lab.shape[0]),
                hovertext=txt,
                hoverinfo="text",
                showlegend=False,
            ),
            row=row,
            col=1,
        )
        fig.update_yaxes(
            tickvals=list(range(len(order))),
            ticktext=[names[c] for c in order][::-1],
            range=[-0.5, len(order) - 0.5],
            title_text=name,
            row=row,
            col=1,
        )

    for r, (kind, obj) in enumerate(rows, start=1):
        if kind == "sig":
            pyr = _pyramid(obj, levels)
            pyramids.append({"trace": trace_i, "levels": pyr})
            L = pyr[0]
            q = np.frombuffer(base64.b64decode(L["b64"]), dtype=np.int16).astype(float)
            y = np.where(q == -32768, np.nan, (q + 32500) * L["scale"] + L["offset"])
            xc = np.repeat((np.arange(L["n"]) + 0.5) * L["bin"] / 3600.0, 2)
            fig.add_trace(
                go.Scatter(
                    x=xc,
                    y=np.where(np.isfinite(y), y, None),
                    mode="lines",
                    line=dict(color="black", width=0.7),
                    name=obj.name,
                    hoverinfo="skip",
                    showlegend=False,
                ),
                row=r,
                col=1,
            )
            unit = obj.unit if obj.physical and obj.unit else "a.u."
            flip = negative_up and obj.modality in NEGATIVE_UP
            lo, hi = _robust_range(obj, y)
            fig.update_yaxes(
                title_text=f"{obj.name}<br>({unit}" + (", neg. up)" if flip else ")"),
                range=[hi, lo] if flip else [lo, hi],
                autorange=False,
                row=r,
                col=1,
            )
        elif kind == "ref":
            hyp_trace(night.labels, "reference", r, "black")
        elif kind == "hyp":
            hyp_trace(h, "predicted", r, "#444444")
        elif kind == "dens":
            for code in order[::-1]:
                fig.add_trace(
                    go.Scatter(
                        x=edges_h[:-1],
                        y=p[:, code],
                        mode="lines",
                        stackgroup="dens",
                        line=dict(shape="hv", width=0, color=STAGE_COLORS[names[code]]),
                        fillcolor=STAGE_COLORS[names[code]],
                        name=names[code],
                        customdata=np.arange(n_ep),
                        legendgroup="stages",
                    ),
                    row=r,
                    col=1,
                )
                trace_i += 1
            trace_i -= 1  # the loop below adds 1 per row
            fig.update_yaxes(range=[0, 1], title_text="P(stage)", row=r, col=1)
        elif kind == "events":
            for i, t in enumerate(ev_types):
                xs, ys = [], []
                for e in night.events:
                    if e.get("type") == t:
                        a = float(e["onset_sec"]) / 3600.0
                        b = (
                            float(e["onset_sec"])
                            + max(float(e["duration_sec"]), es / 10)
                        ) / 3600.0
                        xs += [a, b, None]
                        ys += [i, i, None]
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines",
                        line=dict(
                            width=8, color=EVENT_STYLE.get(t, ("", "#999999"))[1]
                        ),
                        name=t,
                        hoverinfo="name",
                        showlegend=False,
                    ),
                    row=r,
                    col=1,
                )
                trace_i += 1
            trace_i -= 1
            fig.update_yaxes(
                tickvals=list(range(len(ev_types))),
                ticktext=ev_types,
                autorange="reversed",
                row=r,
                col=1,
            )
        elif kind == "rel":
            rr = np.abs(to_numpy(rel_night).astype(float))
            if night.labels is not None and night.labels.shape[0] == rr.shape[0]:
                rr[night.labels < 0] = np.nan
            vmax = float(np.nanpercentile(rr, 99)) if np.isfinite(rr).any() else 1.0
            labels = (
                list(rel_rows)
                if rel_rows is not None
                else [str(i) for i in range(rr.shape[1])]
            )
            fig.add_trace(
                go.Heatmap(
                    z=rr.T,
                    x=centres_h[: rr.shape[0]],
                    y=labels,
                    zmin=0,
                    zmax=vmax or 1.0,
                    colorscale="Magma",
                    reversescale=True,
                    customdata=np.tile(np.arange(rr.shape[0]), (rr.shape[1], 1)),
                    text=np.tile(np.arange(1, rr.shape[0] + 1), (rr.shape[1], 1)),
                    colorbar=dict(title="Σ|R|", len=0.2, y=0.08),
                    hovertemplate="epoch %{text}<br>%{y}: %{z:.3g}<extra></extra>",
                ),
                row=r,
                col=1,
            )
            fig.update_yaxes(autorange="reversed", row=r, col=1)  # first row on top
        trace_i += 1

    fig.update_xaxes(title_text="Time (h)", row=len(rows), col=1)
    fig.update_xaxes(range=[0, n_ep * es / 3600.0])
    fig.update_layout(
        height=int(140 * tot + 120),
        margin=dict(l=140, r=40, t=90, b=40),
        title=title
        or f"{night.meta.get('id', 'night')} — zoom to refine the signal envelopes",
        template="simple_white",
        hovermode="closest",
        legend=dict(
            orientation="h",
            traceorder="reversed",
            yanchor="bottom",
            y=1.0,
            xanchor="right",
            x=1.0,
        ),
    )
    js = (
        _JS.replace("__PYRAMIDS__", json.dumps(pyramids))
        .replace("__MAXBINS__", str(MAX_BINS_IN_VIEW))
        .replace(
            "__LINKS__", json.dumps({str(k): v for k, v in (epoch_links or {}).items()})
        )
        .replace("__XSCALE__", "3600.0")
    )
    path = Path(path)
    fig.write_html(
        str(path),
        include_plotlyjs=True,
        full_html=True,
        post_script=js,
        config={"displaylogo": False, "scrollZoom": True},
    )
    return path


def export_epoch_pages(
    night: Night,
    epochs: Sequence[int],
    out_dir: Union[str, Path],
    *,
    context: int = 1,
    dpi: int = 110,
) -> Dict[int, str]:
    """Write a :func:`plot_epoch` PNG per epoch and return ``{epoch: relative file name}``.

    Pass the result as ``epoch_links`` to :func:`night_browser` (with the PNGs
    in the same folder as the HTML) to open the sample-level page of an epoch
    by clicking it. Typical choice: the top-k epochs by relevance.
    """
    from .signals import plot_epoch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    links = {}
    for e in epochs:
        fig, _ = plot_epoch(night, int(e), context=context)
        name = f"epoch_{int(e) + 1:05d}.png"
        fig.savefig(out_dir / name, dpi=dpi)
        links[int(e)] = name
    return links


def top_relevance_epochs(rel_night: ArrayLike, k: int = 20) -> List[int]:
    """Epoch indices with the largest total ``Σ|R|`` (NaN-safe), largest first."""
    r = np.nansum(np.abs(to_numpy(rel_night).astype(float)), axis=1)
    return [int(i) for i in np.argsort(-r)[:k]]


def _free_port(host: str = "127.0.0.1") -> int:
    with socket.socket() as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def night_app(
    night: Night,
    probs: Optional[ArrayLike] = None,
    hyp: Optional[ArrayLike] = None,
    *,
    channels: Optional[Sequence[str]] = None,
    host: str = "127.0.0.1",
    port: Optional[int] = None,
    run: bool = True,
):
    """Live full-resolution browser (plotly-resampler + Dash), bound to ``host``.

    Signals are resampled on the server at every zoom, down to the raw
    samples. The server runs in the foreground until stopped: start it in an
    interactive session, never inside a batch job. On a cluster, forward the
    port from your machine (``ssh -L <port>:127.0.0.1:<port> <login-node>``).
    Needs ``plotly-resampler`` (``physioex[viz-live]``).

    Args:
        run: start the server (blocking); ``False`` returns the figure only.

    Returns:
        The ``FigureResampler``.
    """
    try:
        from plotly_resampler import FigureResampler
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "night_app needs plotly-resampler: pip install 'physioex[viz-live]'"
        ) from exc
    go, make_subplots = _import_plotly()
    from .hypnogram import check_probs

    sigs = [
        s
        for s in sort_channels(night.signals, channels)
        if s.available and s.data.size > 1
    ]
    p = check_probs(probs) if probs is not None else None
    h = (
        to_numpy(hyp).astype(int).reshape(-1)
        if hyp is not None
        else (np.nanargmax(p, axis=1) if p is not None else None)
    )
    nc = p.shape[1] if p is not None else night.n_classes
    names, order = stage_scheme(nc)
    level_y = {code: len(order) - 1 - i for i, code in enumerate(order)}
    extra = [
        x for x in (("reference", night.labels), ("predicted", h)) if x[1] is not None
    ]
    fig = FigureResampler(
        make_subplots(
            rows=len(sigs) + len(extra),
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.01,
        )
    )
    for r, s in enumerate(sigs, start=1):
        t = np.arange(s.data.shape[0]) / s.fs / 3600.0
        fig.add_trace(
            go.Scattergl(
                name=s.name, line=dict(color="black", width=0.7), showlegend=False
            ),
            hf_x=t,
            hf_y=np.asarray(s.data, float),
            row=r,
            col=1,
        )
        fig.update_yaxes(title_text=s.name, row=r, col=1)
    edges_h = np.arange(night.n_epochs) * night.epoch_sec / 3600.0
    for i, (name, lab) in enumerate(extra, start=len(sigs) + 1):
        y = [level_y.get(int(v)) if v >= 0 else None for v in np.asarray(lab, int)]
        fig.add_trace(
            go.Scatter(
                x=edges_h,
                y=y,
                mode="lines",
                line=dict(shape="hv", color="black"),
                name=name,
                showlegend=False,
            ),
            row=i,
            col=1,
        )
        fig.update_yaxes(
            tickvals=list(range(len(order))),
            ticktext=[names[c] for c in order][::-1],
            title_text=name,
            row=i,
            col=1,
        )
    fig.update_xaxes(title_text="Time (h)", row=len(sigs) + len(extra), col=1)
    fig.update_layout(
        height=150 * (len(sigs) + len(extra)) + 100, template="simple_white"
    )
    if run:
        port = port or _free_port(host)
        print(f"night_app on http://{host}:{port}/ (Ctrl-C to stop)")
        fig.show_dash(mode="external", host=host, port=port)
    return fig
