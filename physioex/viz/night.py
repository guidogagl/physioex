"""Whole-night composite: spectrogram, hypnograms, hypnodensity, events, relevance."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure

from ._common import (
    ArrayLike,
    Night,
    TimeAxis,
    check_labels,
    event_color,
    new_figure,
    sort_channels,
    to_numpy,
)
from ._constants import EVENT_STYLE, UNSCORED_COLOR
from .attribution import relevance_norm, robust_vmax
from .hypnogram import check_probs, plot_hypnodensity, plot_hypnogram
from .signals import plot_image, plot_spectrogram


def plot_night(
    night: Night,
    probs: Optional[ArrayLike] = None,
    hyp: Optional[ArrayLike] = None,
    *,
    rel_night: Optional[ArrayLike] = None,
    rel_rows: Optional[Sequence[str]] = None,
    rel_norm: str = "share",
    channel: Optional[str] = None,
    events: bool = True,
    lights_off: Optional[float] = None,
    lights_on: Optional[float] = None,
    xaxis: str = "hours",
    figsize: Optional[Tuple[float, float]] = None,
    fig: Optional[Union[Figure, SubFigure]] = None,
) -> Tuple[Union[Figure, SubFigure], Dict[str, Axes]]:
    """One figure per night, every panel on a shared time axis.

    Panels (each only when its data is there): spectrogram of ``channel``
    (default: the first EEG), reference hypnogram (``night.labels``), predicted
    hypnogram (``hyp``, or the argmax of ``probs``), hypnodensity (``probs``),
    one event lane per family, and a ``rel_night`` ``(N, R)`` heatmap of
    ``Σ|R|`` per epoch (see :func:`plot_attribution_night` for its meaning).
    ``rel_norm="share"`` (default) draws each row's share of the epoch total,
    so channels on different scales are comparable; ``"global"`` draws raw
    ``Σ|R|`` on one scale. The epoch totals are in
    :func:`plot_attribution_night`.

    Args:
        lights_off, lights_on: seconds from recording start; drawn as markers.
        xaxis: ``"hours"`` (default), ``"epochs"``, ``"seconds"`` or ``"clock"``
            (uses ``night.start_time``).

    Returns:
        ``(fig, axes_dict)`` keyed by panel name.
    """
    es = night.epoch_sec
    st = night.start_time
    p = check_probs(probs) if probs is not None else None
    nc = p.shape[1] if p is not None else night.n_classes
    n_ep = night.n_epochs or (p.shape[0] if p is not None else None)
    if hyp is not None:
        h = check_labels(hyp, nc, n=n_ep, what="hyp")
    elif p is not None:
        bad = np.isnan(p).all(axis=1)
        h = np.where(bad, -1, np.argmax(np.nan_to_num(p, nan=-1.0), axis=1))
    else:
        h = None
    if night.labels is not None:
        check_labels(night.labels, nc, what="night.labels")
    if p is not None and night.labels is not None and p.shape[0] != len(night.labels):
        raise ValueError(
            f"probs has {p.shape[0]} epochs, night.labels has {len(night.labels)}"
        )

    spec_src = None
    if channel is not None:
        spec_src = night.signals.get(channel) or night.images.get(channel)
        if spec_src is None:
            raise KeyError(f"channel {channel!r} not in night")
    else:
        eeg = [
            s
            for s in sort_channels(night.signals)
            if s.modality == "EEG" and s.available
        ]
        spec_src = eeg[0] if eeg else next(iter(night.images.values()), None)

    ev_types = []
    if events and night.events:
        ev_types = [
            t for t in EVENT_STYLE if any(e.get("type") == t for e in night.events)
        ]
        ev_types += sorted(
            {e.get("type") for e in night.events} - set(ev_types) - {None}
        )

    panels, heights = [], []
    if spec_src is not None:
        panels.append("spectrogram"), heights.append(2.0)
    if night.labels is not None:
        panels.append("reference"), heights.append(1.0)
    if h is not None:
        panels.append("hypnogram"), heights.append(1.0)
    if p is not None:
        panels.append("hypnodensity"), heights.append(1.2)
    if ev_types:
        panels.append("events"), heights.append(0.25 * len(ev_types) + 0.3)
    if rel_night is not None:
        R = to_numpy(rel_night).shape[1]
        panels.append("relevance"), heights.append(max(1.0, 0.3 * R))
    if not panels:
        raise ValueError(
            "nothing to draw: night has no signals, labels, and no probs/hyp given"
        )

    fig = new_figure(fig, figsize=(13, sum(heights) + 1.0), explicit=figsize)
    axs = np.atleast_1d(
        fig.subplots(
            len(panels), 1, sharex=True, gridspec_kw={"height_ratios": heights}
        )
    )
    out = dict(zip(panels, axs))
    kw = dict(epoch_sec=es, xaxis=xaxis, start_time=st)

    if "spectrogram" in out:
        if hasattr(spec_src, "fs"):
            plot_spectrogram(spec_src, ax=out["spectrogram"], **kw)
        else:
            plot_image(spec_src, ax=out["spectrogram"], **kw)
        out["spectrogram"].set_title(spec_src.name, loc="left", fontsize="small")
    if "reference" in out:
        plot_hypnogram(night.labels, ax=out["reference"], n_classes=nc, **kw)
        out["reference"].set_ylabel("reference", rotation=0, ha="right", va="center")
    if "hypnogram" in out:
        plot_hypnogram(h, ref=night.labels, ax=out["hypnogram"], n_classes=nc, **kw)
        out["hypnogram"].set_ylabel("predicted", rotation=0, ha="right", va="center")
    if "hypnodensity" in out:
        plot_hypnodensity(p, ax=out["hypnodensity"], **kw)
    ta = TimeAxis(xaxis, es, st)
    if "events" in out:
        a = out["events"]
        for i, t in enumerate(ev_types):
            for e in night.events:
                if e.get("type") == t:
                    col = event_color(e)
                    o, d = float(e["onset_sec"]), float(e["duration_sec"])
                    # true duration; the outline keeps short events visible
                    a.fill_between(
                        [ta.x(o), ta.x(o + d)],
                        i - 0.4,
                        i + 0.4,
                        facecolor=col,
                        edgecolor=col,
                        lw=0.6,
                    )
        a.set_yticks(range(len(ev_types)))
        a.set_yticklabels(ev_types, fontsize="small")
        a.set_ylim(-0.6, len(ev_types) - 0.4)
        a.invert_yaxis()
    if "relevance" in out:
        a = out["relevance"]
        r = np.abs(to_numpy(rel_night).astype(float))
        if night.labels is not None and night.labels.shape[0] == r.shape[0]:
            r[night.labels < 0] = np.nan
        if rel_norm == "share":
            with np.errstate(all="ignore"):
                tot = np.nansum(r, axis=1, keepdims=True)
                r = r / np.where(tot > 0, tot, np.nan)
            nrm, cmap = relevance_norm(False, 1.0)
            rel_lab = "share of Σ|R|"
        elif rel_norm == "global":
            nrm, cmap = relevance_norm(False, robust_vmax(r))
            rel_lab = "Σ|R|, p99 clip"
        else:
            raise ValueError("rel_norm must be 'share' or 'global'")
        a.set_facecolor(UNSCORED_COLOR)
        im = a.imshow(
            r.T,
            aspect="auto",
            extent=(ta.x(0), ta.x(r.shape[0] * es), r.shape[1] - 0.5, -0.5),
            norm=nrm,
            cmap=cmap,
            interpolation="nearest",
            rasterized=True,
        )
        a.set_yticks(range(r.shape[1]))
        a.set_yticklabels(
            list(rel_rows)
            if rel_rows is not None
            else [str(i) for i in range(r.shape[1])],
            fontsize="small",
        )
        fig.colorbar(im, ax=a, label=rel_lab, pad=0.01)

    for a in axs:
        for t, lab in ((lights_off, "lights off"), (lights_on, "lights on")):
            if t is not None:
                a.axvline(ta.x(t), color="tab:green", lw=1.0, ls="--")
        if a is not axs[-1]:
            a.set_xlabel("")
    if night.n_epochs:
        axs[0].set_xlim(ta.x(0), ta.x(night.n_epochs * es))
    ta.format(axs[-1])
    return fig, out
