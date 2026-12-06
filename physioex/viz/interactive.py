"""Interactive whole-night browser: one self-contained offline HTML file (plotly).

Every channel is stored as a min/max *pyramid*: envelopes at several bin widths
(30 s, 5 s, 1 s, 0.25 s, ... down to what the size budget allows), quantised
to int16 and embedded as base64. A small script swaps the level on every zoom,
so the whole night stays light while zooming in shows finer envelopes. The
file needs no server and no internet (plotly.js is embedded), so it opens
from a cluster's output folder, in Herdr, or on a laptop.

Views of about 30 s or less switch to the real samples (8 bit per epoch,
within ``raw_mb``), so spindles, K-complexes and alpha are visible. For a
print-quality page use :func:`physioex.viz.plot_epoch`; :func:`night_app` is
the live-server alternative. Needs ``plotly`` (``physioex[viz-interactive]``).
"""

from __future__ import annotations

import base64
import json
import socket
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._common import (
    ArrayLike,
    Night,
    check_labels,
    event_color,
    event_label,
    sort_channels,
    stage_scheme,
    to_numpy,
)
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
#: Modalities that get the real-sample level (waveforms); slow channels
#: (respiration, SpO2) are already waveforms at the envelope levels.
RAW_MODALITIES = ("EEG", "EOG", "EMG", "ECG", "LEG")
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


def _raw_chunks(sig, chunk_sec: float) -> Dict:
    """Real samples in chunks of ``chunk_sec`` (one epoch), 8 bit per chunk.

    Each chunk is scaled to its own min..max (255 = NaN): 254 steps per
    30-s chunk are below one pixel on a row a few hundred pixels tall, at
    half the size of int16.
    """
    y = np.asarray(sig.data, dtype=float)
    w = max(1, int(round(chunk_sec * sig.fs)))
    scale, offset, b64 = [], [], []
    for c in range(int(np.ceil(y.shape[0] / w))):
        x = y[c * w : (c + 1) * w]
        fin = np.isfinite(x)
        lo = float(x[fin].min()) if fin.any() else 0.0
        hi = float(x[fin].max()) if fin.any() else 1.0
        sc = (hi - lo) / 254.0 or 1.0
        q = np.where(fin, np.round((np.where(fin, x, lo) - lo) / sc), 255)
        scale.append(sc)
        offset.append(lo)
        b64.append(base64.b64encode(q.astype(np.uint8).tobytes()).decode("ascii"))
    return {"w": w, "scale": scale, "offset": offset, "b64": b64}


def _choose_levels(sigs, budget_mb: float, epoch_sec: float = 30.0) -> List[float]:
    """Coarse-to-fine levels whose total embedded size fits ``budget_mb``.

    The coarsest level is one epoch, so envelope bins line up with epochs.
    """
    dur = max(s.duration for s in sigs)
    total = _PLOTLYJS_MB
    chosen = []
    cand = [epoch_sec] + [b for b in PYRAMID_LEVELS[1:] if b < epoch_sec]
    for b in cand:
        mb = len(sigs) * (dur / b) * 2 * 2 * 4 / 3 / 1e6  # 2 values, int16, base64
        if chosen and total + mb > budget_mb:
            break
        chosen.append(b)
        total += mb
    return chosen


_JS = r"""
(function(){
  var gd = document.getElementById('{plot_id}');
  // [{trace, axis, flip, fixed, fs, levels:[{bin,n,scale,offset,b64}], raw:{w,scale,offset,b64}|null}]
  var P = __PYRAMIDS__;
  var MAXB = __MAXBINS__;
  var LINKS = __LINKS__;          // {epoch: url}
  var T0 = __T0__, XS = __XSCALE__;  // x = T0 + seconds / XS
  var ES = __EPOCH__, NSEC = __NSEC__, ISDATE = __ISDATE__;
  var autoY = true, cache = {};
  function toSec(v){
    if (typeof v === 'string'){ v = ISDATE ? Date.parse(v.replace(' ', 'T') + 'Z') : +v; }
    return (v - T0) * XS;
  }
  function fromSec(s){ return T0 + s / XS; }
  function decode(tr, li){
    var k = tr + ':' + li;
    if (cache[k]) return cache[k];
    var L = P[tr].levels[li], bin = atob(L.b64), n = bin.length / 2;
    var y = new Float64Array(n);
    for (var i = 0; i < n; i++){
      var v = bin.charCodeAt(2*i) | (bin.charCodeAt(2*i+1) << 8); if (v > 32767) v -= 65536;
      y[i] = v === -32768 ? NaN : (v + 32500) * L.scale + L.offset;
    }
    return (cache[k] = y);
  }
  function decodeRaw(tr, c){
    var k = tr + ':r' + c;
    if (cache[k]) return cache[k];
    var R = P[tr].raw, bin = atob(R.b64[c]), n = bin.length, y = new Float64Array(n);
    for (var i = 0; i < n; i++){ var v = bin.charCodeAt(i); y[i] = v === 255 ? NaN : v * R.scale[c] + R.offset[c]; }
    return (cache[k] = y);
  }
  function robust(v, flip){
    if (v.length > 20000){ var st = Math.ceil(v.length / 20000), w = []; for (var i = 0; i < v.length; i += st) w.push(v[i]); v = w; }
    var s = v.slice().sort(function(a, b){ return a - b; }), med = s[s.length >> 1];
    var d = s.map(function(x){ return Math.abs(x - med); }).sort(function(a, b){ return a - b; });
    var half = 1.1 * d[Math.min(d.length - 1, Math.floor(0.99 * d.length))] || 1;
    return flip ? [med + half, med - half] : [med - half, med + half];
  }
  function draw(x0, x1){
    var s0 = toSec(x0), s1 = toSec(x1), span = Math.max(s1 - s0, 1e-9);
    var a0 = s0 - span / 2, a1 = s1 + span / 2;  // padding: short pans stay drawn
    var xs = [], ys = [], idx = [], lay = {};
    P.forEach(function(p, t){
      var X = [], Y = [], vis = [], i, s;
      if (p.raw && span * p.fs <= 2 * MAXB){
        var R = p.raw, c0 = Math.max(0, Math.floor(a0 * p.fs / R.w)), c1 = Math.min(R.b64.length - 1, Math.floor(a1 * p.fs / R.w));
        for (var c = c0; c <= c1; c++){
          var y = decodeRaw(t, c);
          for (i = 0; i < y.length; i++){
            s = (c * R.w + i) / p.fs;
            if (s < a0 || s > a1) continue;
            X.push(fromSec(s)); Y.push(isNaN(y[i]) ? null : y[i]);
            if (s >= s0 && s <= s1 && !isNaN(y[i])) vis.push(y[i]);
          }
        }
      } else {
        var li = 0;
        for (var l = 0; l < p.levels.length; l++){ if (span / p.levels[l].bin <= MAXB) li = l; }
        var L = p.levels[li], e = decode(t, li);
        var a = Math.max(0, Math.floor(a0 / L.bin)), b = Math.min(L.n, Math.ceil(a1 / L.bin));
        for (i = a; i < b; i++){
          s = (i + 0.5) * L.bin; var lo = e[2*i], hi = e[2*i+1], xc = fromSec(s);
          X.push(xc, xc); Y.push(isNaN(lo) ? null : lo, isNaN(hi) ? null : hi);
          if (s >= s0 && s <= s1){ if (!isNaN(lo)) vis.push(lo); if (!isNaN(hi)) vis.push(hi); }
        }
      }
      xs.push(X); ys.push(Y); idx.push(p.trace);
      if (autoY && !p.fixed && vis.length) lay[p.axis + '.range'] = robust(vis, p.flip);
    });
    Plotly.update(gd, {x: xs, y: ys}, lay, idx);
  }
  function curRange(){ var r = gd.layout.xaxis.range; return [toSec(r[0]), toSec(r[1])]; }
  function goTo(s0, s1){ Plotly.relayout(gd, {'xaxis.range': [fromSec(s0), fromSec(s1)]}); }
  gd.on('plotly_relayout', function(ev){
    var r0 = null, r1 = null;
    Object.keys(ev).forEach(function(k){
      var m = k.match(/^xaxis\d*\.range\[(0|1)\]$/);
      if (m){ if (m[1] === '0') r0 = ev[k]; else r1 = ev[k]; }
      if (/^xaxis\d*\.range$/.test(k)){ r0 = ev[k][0]; r1 = ev[k][1]; }
      if (/^xaxis\d*\.autorange$/.test(k)){ r0 = fromSec(0); r1 = fromSec(NSEC); }
    });
    if (r0 !== null && r1 !== null) draw(r0, r1);
  });
  gd.on('plotly_buttonclicked', function(ev){
    var lab = ev && ev.button && ev.button.label;
    if (lab === 'y: fit view'){ autoY = true; var r = gd.layout.xaxis.range; draw(r[0], r[1]); }
    if (lab === 'y: fixed') autoY = false;
  });
  gd.on('plotly_click', function(ev){
    var p = ev.points && ev.points[0];
    if (!p || p.customdata === undefined) return;
    var url = LINKS[String(p.customdata)];
    if (url) window.open(url, '_blank');
  });
  // keyboard: arrows page by the visible span, shift+arrows by one epoch,
  // 'e' = the 30-s epoch under the centre, Home / '0' = whole night
  document.addEventListener('keydown', function(e){
    if (e.target && /input|textarea|select/i.test(e.target.tagName)) return;
    var r = curRange(), span = r[1] - r[0], a;
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft'){
      var step = (e.shiftKey ? ES : span) * (e.key === 'ArrowLeft' ? -1 : 1);
      a = Math.min(Math.max(r[0] + step, 0), Math.max(NSEC - span, 0));
      goTo(a, a + span); e.preventDefault();
    } else if (e.key === 'e'){
      a = Math.floor((r[0] + r[1]) / 2 / ES) * ES; goTo(a, a + ES);
    } else if (e.key === 'Home' || e.key === '0'){ goTo(0, NSEC); }
  });
  // shared cursor: one DOM line across every row, with time and epoch
  var line = document.createElement('div'), tag = document.createElement('div');
  line.style.cssText = 'position:absolute;top:0;width:0;border-left:1px dashed rgba(178,24,43,.6);pointer-events:none;display:none;z-index:5';
  tag.style.cssText = 'position:absolute;top:0;font:11px sans-serif;background:rgba(255,255,255,.85);padding:1px 3px;pointer-events:none;display:none;z-index:6';
  gd.style.position = 'relative'; gd.appendChild(line); gd.appendChild(tag);
  function fmt(s){
    if (ISDATE){ return new Date(fromSec(s)).toISOString().substr(11, 8); }
    return (s / 3600).toFixed(4) + ' h';
  }
  gd.addEventListener('mousemove', function(ev){
    var fl = gd._fullLayout, xa = fl && fl.xaxis; if (!xa) return;
    var rect = gd.getBoundingClientRect(), px = ev.clientX - rect.left - xa._offset;
    if (px < 0 || px > xa._length){ line.style.display = tag.style.display = 'none'; return; }
    var s = toSec(xa.p2d(px)), left = (px + xa._offset) + 'px';
    line.style.left = left; line.style.height = fl.height + 'px'; line.style.display = 'block';
    tag.style.left = left; tag.style.display = 'block';
    tag.textContent = fmt(s) + ' · epoch ' + (Math.floor(s / ES) + 1);
  });
  gd.addEventListener('mouseleave', function(){ line.style.display = tag.style.display = 'none'; });
})();
"""


def _robust_range(sig, y: np.ndarray):
    """Initial y range from the samples: fixed for SpO2, else median +/- 1.1 x
    the 99th percentile of the deviation, so a few artefacts do not flatten
    the night. The range is re-fitted to the visible data on every zoom
    (button "y: fixed" stops that; double-click returns to the whole night)."""
    if sig.modality == "SPO2" and sig.physical:
        return SPO2_RANGE
    y = np.asarray(y, dtype=float).reshape(-1)
    if y.size > 2_000_000:
        y = y[:: int(np.ceil(y.size / 2_000_000))]
    y = y[np.isfinite(y)]
    if y.size == 0:
        return -1.0, 1.0
    med = float(np.median(y))
    half = 1.1 * float(np.percentile(np.abs(y - med), 99)) or 1.0
    return med - half, med + half


def _night_figure(
    night: Night,
    probs,
    hyp,
    *,
    rel_night,
    rel_rows,
    rel_norm: str,
    channels,
    filters: bool,
    negative_up: bool,
    xaxis: str,
    start_time,
    title: str,
    make_fig,
    add_signal,
    on_signals=None,
):
    """Rows shared by :func:`night_browser` and :func:`night_app`.

    Validates the inputs, filters the signals, lays out the rows (signals,
    reference, predicted, hypnodensity, events, relevance) on one time axis
    and draws everything except the signal traces, which ``add_signal(fig,
    row, signal, X, flip, unit)`` adds (``X`` maps seconds to x values).
    ``on_signals(sigs, epoch_sec, n_sec)`` runs once before the rows.

    Returns ``(fig, {"t0", "xscale", "nsec", "es"})``.
    """
    import datetime as _dt

    go, _ = _import_plotly()
    from .hypnogram import check_probs

    if xaxis not in ("hours", "clock"):
        raise ValueError(f"xaxis must be 'hours' or 'clock' here, got {xaxis!r}")
    if rel_norm not in ("share", "global"):
        raise ValueError("rel_norm must be 'share' or 'global'")
    start_time = start_time if start_time is not None else night.start_time
    if xaxis == "clock":
        if start_time is None:
            raise ValueError("xaxis='clock' needs start_time (or night.start_time)")
        st = start_time.replace(tzinfo=None)  # wall clock, drawn as is
        t0, xscale = (st - _dt.datetime(1970, 1, 1)).total_seconds() * 1000.0, 1e-3
    else:
        t0, xscale = 0.0, 3600.0

    def X(sec):
        return t0 + np.asarray(sec, dtype=float) / xscale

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
    nc = p.shape[1] if p is not None else night.n_classes
    if hyp is not None:
        h = check_labels(hyp, nc, what="hyp")
    elif p is not None:
        bad = ~np.isfinite(p).any(axis=1)
        h = np.where(bad, -1, np.nanargmax(np.where(bad[:, None], 0, p), axis=1))
    else:
        h = None
    ref = check_labels(night.labels, nc) if night.labels is not None else None
    names, order = stage_scheme(nc)
    ev_types = [t for t in EVENT_STYLE if any(e.get("type") == t for e in night.events)]
    ev_types += sorted({e.get("type") for e in night.events} - set(ev_types) - {None})

    rows, heights = [], []
    for s in sigs:
        rows.append(("sig", s))
        heights.append(1.0)
    if ref is not None:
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
    fig = make_fig(
        rows=len(rows),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.012,
        row_heights=[x / tot for x in heights],
    )
    n_ep = night.n_epochs
    nsec = max([n_ep * es] + [s.duration for s in sigs])
    edges = np.arange(n_ep + 1) * es
    if on_signals is not None:
        on_signals(sigs, es, nsec)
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
                x=X(edges),  # last point closes the final epoch
                y=y + y[-1:],
                mode="lines",
                line=dict(shape="hv", color=color, width=1.2),
                name=name,
                customdata=np.append(np.arange(lab.shape[0]), lab.shape[0] - 1),
                hovertext=txt + txt[-1:],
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
            flip = negative_up and obj.modality in NEGATIVE_UP
            unit = obj.unit if obj.physical and obj.unit else "a.u."
            add_signal(fig, r, obj, X, flip, unit)
            fig.update_yaxes(
                title_text=f"{obj.name}<br>({unit}" + (", neg. up)" if flip else ")"),
                row=r,
                col=1,
            )
        elif kind == "ref":
            hyp_trace(ref, "reference", r, "black")
        elif kind == "hyp":
            hyp_trace(h, "predicted", r, "#444444")
        elif kind == "dens":
            for code in order[::-1]:
                yv = np.where(np.isfinite(p[:, code]), p[:, code], None)
                fig.add_trace(
                    go.Scatter(
                        x=X(edges),
                        y=np.append(yv, yv[-1:]),
                        mode="lines",
                        stackgroup="dens",
                        line=dict(shape="hv", width=0, color=STAGE_COLORS[names[code]]),
                        fillcolor=STAGE_COLORS[names[code]],
                        name=names[code],
                        customdata=np.append(np.arange(n_ep), n_ep - 1),
                        legendgroup="stages",
                        hovertemplate=f"{names[code]}: %{{y:.2f}}<extra></extra>",
                    ),
                    row=r,
                    col=1,
                )
            fig.update_yaxes(range=[0, 1], title_text="P(stage)", row=r, col=1)
        elif kind == "events":
            groups: Dict[Tuple[int, str], Dict] = {}
            for e in night.events:
                if e.get("type") not in ev_types:
                    continue
                i = ev_types.index(e.get("type"))
                g = groups.setdefault(
                    (i, event_label(e)),
                    {"color": event_color(e), "x": [], "y": [], "px": [], "py": []},
                )
                a = float(e["onset_sec"])
                d = max(float(e["duration_sec"]), 0.0)
                if d > 0:
                    g["x"] += [X(a), X(a + d), None]
                    g["y"] += [i, i, None]
                else:
                    g["px"].append(X(a))
                    g["py"].append(i)
            for (i, lab), g in groups.items():
                for mode, xs_, ys_ in (
                    ("lines", g["x"], g["y"]),
                    ("markers", g["px"], g["py"]),
                ):
                    if not xs_:
                        continue
                    fig.add_trace(
                        go.Scatter(
                            x=xs_,
                            y=ys_,
                            mode=mode,
                            line=dict(width=8, color=g["color"]),
                            marker=dict(
                                symbol="line-ns-open", size=12, color=g["color"]
                            ),
                            name=lab,
                            hoverinfo="name",
                            showlegend=False,
                        ),
                        row=r,
                        col=1,
                    )
            fig.update_yaxes(
                tickvals=list(range(len(ev_types))),
                ticktext=[t.replace("_", " ") for t in ev_types],
                range=[len(ev_types) - 0.5, -0.5],
                row=r,
                col=1,
            )
        elif kind == "rel":
            rr = np.abs(to_numpy(rel_night).astype(float))
            if ref is not None and ref.shape[0] == rr.shape[0]:
                rr[ref < 0] = np.nan
            if rel_norm == "share":
                with np.errstate(all="ignore"):
                    tot_r = np.nansum(rr, axis=1, keepdims=True)
                    rr = rr / np.where(tot_r > 0, tot_r, np.nan)
                vmax, ctitle = 1.0, "share of<br>epoch Σ|R|"
            else:
                vmax = float(np.nanpercentile(rr, 99)) if np.isfinite(rr).any() else 1.0
                ctitle = "Σ|R|<br>(p99 clip)"
            labels = (
                list(rel_rows)
                if rel_rows is not None
                else [str(i) for i in range(rr.shape[1])]
            )
            fig.add_trace(
                go.Heatmap(
                    z=rr.T,
                    x=X((np.arange(rr.shape[0]) + 0.5) * es),
                    y=labels,
                    zmin=0,
                    zmax=vmax or 1.0,
                    colorscale="Magma",
                    reversescale=True,
                    customdata=np.tile(np.arange(rr.shape[0]), (rr.shape[1], 1)),
                    text=np.tile(np.arange(1, rr.shape[0] + 1), (rr.shape[1], 1)),
                    colorbar=dict(title=ctitle, len=0.2, y=0.08),
                    hovertemplate="epoch %{text}<br>%{y}: %{z:.3g}<extra></extra>",
                ),
                row=r,
                col=1,
            )
            fig.update_yaxes(autorange="reversed", row=r, col=1)  # first row on top

    fig.update_xaxes(
        title_text="Time (h)" if xaxis == "hours" else "Clock time",
        row=len(rows),
        col=1,
    )
    fig.update_xaxes(range=[X(0), X(nsec)])
    if xaxis == "clock":
        fig.update_xaxes(type="date", tickformat="%H:%M:%S")
    fig.update_layout(
        height=int(140 * tot + 120),
        margin=dict(l=140, r=40, t=90, b=40),
        title=title,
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
    return fig, {"t0": t0, "xscale": xscale, "nsec": nsec, "es": es}


def night_browser(
    night: Night,
    path: Union[str, Path],
    probs: Optional[ArrayLike] = None,
    hyp: Optional[ArrayLike] = None,
    *,
    rel_night: Optional[ArrayLike] = None,
    rel_rows: Optional[Sequence[str]] = None,
    rel_norm: str = "share",
    channels: Optional[Sequence[str]] = None,
    budget_mb: float = 20.0,
    raw_mb: float = 40.0,
    epoch_links: Optional[Dict[int, str]] = None,
    title: Optional[str] = None,
    filters: bool = True,
    negative_up: bool = True,
    xaxis: str = "hours",
    start_time=None,
) -> Path:
    """Write the night as one self-contained, offline, zoomable HTML file.

    Rows on one shared time axis: each available channel, reference hypnogram,
    predicted hypnogram (``hyp`` or argmax of ``probs``), hypnodensity, event
    lanes, and the ``rel_night`` ``(N, R)`` own-epoch relevance heatmap.

    Signals are min/max envelopes that refine on zoom (pyramid levels from
    one epoch down to 1/64 s, as ``budget_mb`` allows). Views of about 30 s
    or less show the real samples, 8-bit per epoch, for the EEG, EOG, EMG,
    ECG and leg channels that fit in ``raw_mb`` (about 9 MB per channel for
    8 h at 256 Hz). The y range of each signal re-fits the visible data on
    every zoom; the "y: fixed" button keeps it still.

    Navigation: drag or scroll to zoom, double-click for the whole night;
    ←/→ page by the visible span, Shift+←/→ by one epoch, ``e`` jumps to the
    epoch under the centre, Home shows the whole night. A dashed cursor line
    runs across all rows with the time and the (1-based) epoch number.

    Args:
        path: output ``.html`` file.
        budget_mb: size budget of the envelope pyramid (plotly.js included);
            finer levels that do not fit are dropped, with a warning.
        raw_mb: extra budget for the real-sample level (default 40 MB, four
            8-h channels at 256 Hz); ``0`` turns it off. Channels are added in
            display order until it is used up. Larger files load slower (a
            50-MB file takes about 4 s).
        rel_norm: ``"share"`` (default, each row's share of the epoch total,
            as in :func:`plot_attribution_night`) or ``"global"``.
        epoch_links: ``{epoch (0-based): url}``; clicking that epoch in a
            hypnogram opens the url (e.g. a :func:`plot_epoch` PNG written next
            to the HTML, see :func:`export_epoch_pages`).
        filters: apply the display band-pass of each modality
            (``DISPLAY_FILTERS``, as in :func:`plot_signals`) to the whole
            signal before building the envelopes; skipped for channels the
            pipeline already filtered.
        negative_up: draw EEG/EOG with negative voltage up (clinical
            convention, as in :func:`plot_signals`).
        xaxis: ``"hours"`` (default) or ``"clock"`` (wall-clock time from
            ``start_time`` or ``night.start_time``).

    Returns:
        The path written. In a notebook, ``viz.show(path)`` displays it.
    """
    import datetime as _dt
    import warnings

    import warnings

    _, make_subplots = _import_plotly()
    st = {"levels": [], "raw_left": float(raw_mb), "no_raw": [], "es": 30.0}
    pyramids: List[Dict] = []

    def on_signals(sigs, es, nsec):
        st["es"] = es
        levels = _choose_levels(sigs, budget_mb, es) if sigs else []
        st["levels"] = levels
        if sigs:
            fs_max = max(s.fs for s in sigs)
            cand = [es] + [b for b in PYRAMID_LEVELS[1:] if b < es]
            cand = [b for b in cand if b >= 1.0 / fs_max]
            if len(levels) < len(cand) and levels[-1] > 1.0:
                nxt = cand[len(levels)]
                need = _PLOTLYJS_MB + sum(
                    len(sigs) * (nsec / b) * 16 / 3 / 1e6
                    for b in cand[: len(levels) + 1]
                )
                warnings.warn(
                    f"budget_mb={budget_mb:g} keeps envelopes down to {levels[-1]:g} s; "
                    f"about {need:.0f} MB would add the {nxt:g}-s level"
                )

    def add_signal(fig, r, obj, X, flip, unit):
        pyr = _pyramid(obj, st["levels"])
        raw = None
        raw_size = obj.data.shape[0] * 4 / 3 / 1e6
        if raw_mb > 0 and obj.modality in RAW_MODALITIES:
            if raw_size <= st["raw_left"]:
                raw = _raw_chunks(obj, st["es"])
                st["raw_left"] -= raw_size
            else:
                st["no_raw"].append(obj.name)
        pyramids.append(
            {
                "trace": len(fig.data),
                "axis": fig.get_subplot(r, 1).yaxis.plotly_name,
                "flip": bool(flip),
                "fixed": bool(obj.modality == "SPO2" and obj.physical),
                "fs": float(obj.fs),
                "levels": pyr,
                "raw": raw,
            }
        )
        L = pyr[0]
        q = np.frombuffer(base64.b64decode(L["b64"]), dtype=np.int16).astype(float)
        y = np.where(q == -32768, np.nan, (q + 32500) * L["scale"] + L["offset"])
        go, _ = _import_plotly()
        fig.add_trace(
            go.Scatter(
                x=np.repeat(X((np.arange(L["n"]) + 0.5) * L["bin"]), 2),
                y=np.where(np.isfinite(y), y, None),
                mode="lines",
                line=dict(color="black", width=0.7),
                name=obj.name,
                hovertemplate=f"{obj.name}: %{{y:.4g}} {unit}<extra></extra>",
                showlegend=False,
            ),
            row=r,
            col=1,
        )
        lo, hi = _robust_range(obj, obj.data)
        fig.update_yaxes(
            range=[hi, lo] if flip else [lo, hi], autorange=False, row=r, col=1
        )

    fig, info = _night_figure(
        night,
        probs,
        hyp,
        rel_night=rel_night,
        rel_rows=rel_rows,
        rel_norm=rel_norm,
        channels=channels,
        filters=filters,
        negative_up=negative_up,
        xaxis=xaxis,
        start_time=start_time,
        title=title
        or f"{night.meta.get('id', 'night')} — zoom to refine; ←/→ page, e = epoch",
        make_fig=make_subplots,
        add_signal=add_signal,
        on_signals=on_signals,
    )
    if st["no_raw"]:
        warnings.warn(
            f"raw_mb={raw_mb:g} too small for real samples of "
            f"{', '.join(st['no_raw'])}: those rows stay envelopes when zoomed in"
        )
    fig.update_layout(
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=0.0,
                xanchor="left",
                y=1.0,
                yanchor="bottom",
                showactive=True,
                buttons=[
                    dict(label="y: fit view", method="skip", args=[None]),
                    dict(label="y: fixed", method="skip", args=[None]),
                ],
            )
        ],
    )
    t0, xscale, es, nsec = info["t0"], info["xscale"], info["es"], info["nsec"]
    js = (
        _JS.replace("__PYRAMIDS__", json.dumps(pyramids))
        .replace("__MAXBINS__", str(MAX_BINS_IN_VIEW))
        .replace(
            "__LINKS__", json.dumps({str(k): v for k, v in (epoch_links or {}).items()})
        )
        .replace("__T0__", repr(float(t0)))
        .replace("__XSCALE__", repr(float(xscale)))
        .replace("__EPOCH__", repr(float(es)))
        .replace("__NSEC__", repr(float(nsec)))
        .replace("__ISDATE__", "true" if xaxis == "clock" else "false")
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
    rel_night: Optional[ArrayLike] = None,
    rel_rows: Optional[Sequence[str]] = None,
    rel_norm: str = "share",
    channels: Optional[Sequence[str]] = None,
    filters: bool = True,
    negative_up: bool = True,
    xaxis: str = "hours",
    start_time=None,
    n_shown: int = 8000,
    title: Optional[str] = None,
    host: str = "127.0.0.1",
    port: Optional[int] = None,
    run: bool = True,
):
    """Live full-resolution browser (plotly-resampler + Dash), bound to ``host``.

    Same rows and conventions as :func:`night_browser` (display filters,
    EEG/EOG negative-up, SpO2 range, hypnograms, hypnodensity, events,
    relevance), but the signals are resampled on the server at every zoom:
    a view of at most ``n_shown`` samples per channel shows the raw samples
    (8000 = 31 s at 256 Hz). The server runs in the foreground until stopped:
    start it in an interactive session, never inside a batch job. On a
    cluster, forward the port from your machine
    (``ssh -L <port>:127.0.0.1:<port> <login-node>``). Needs
    ``plotly-resampler`` (``physioex[viz-live]``).

    Args:
        n_shown: points per signal trace after resampling.
        run: start the server (blocking); ``False`` returns the figure only.
        Others: as in :func:`night_browser`.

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

    def make_fig(**kw):
        return FigureResampler(make_subplots(**kw), default_n_shown_samples=n_shown)

    def add_signal(fig, r, obj, X, flip, unit):
        x = X(np.arange(obj.data.shape[0]) / obj.fs)
        if xaxis == "clock":  # ms since 1970 -> datetime64, as the date axis expects
            x = np.round(x * 1000.0).astype("int64").astype("datetime64[us]")
        fig.add_trace(
            go.Scattergl(
                name=obj.name,
                line=dict(color="black", width=0.7),
                showlegend=False,
                hovertemplate=f"{obj.name}: %{{y:.4g}} {unit}<extra></extra>",
            ),
            hf_x=x,
            hf_y=np.asarray(obj.data, dtype=np.float32),
            row=r,
            col=1,
        )
        if obj.modality == "SPO2" and obj.physical:
            fig.update_yaxes(range=list(SPO2_RANGE), row=r, col=1)
        elif flip:
            fig.update_yaxes(autorange="reversed", row=r, col=1)

    fig, _ = _night_figure(
        night,
        probs,
        hyp,
        rel_night=rel_night,
        rel_rows=rel_rows,
        rel_norm=rel_norm,
        channels=channels,
        filters=filters,
        negative_up=negative_up,
        xaxis=xaxis,
        start_time=start_time,
        title=title
        or f"{night.meta.get('id', 'night')} — live: raw samples up to {n_shown} per view",
        make_fig=make_fig,
        add_signal=add_signal,
    )
    if run:
        port = port or _free_port(host)
        print(f"night_app on http://{host}:{port}/ (Ctrl-C to stop)")
        fig.show_dash(mode="external", host=host, port=port)
    return fig
