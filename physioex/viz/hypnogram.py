"""Hypnogram, hypnodensity and confidence panels (one Axes each)."""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba

from ._common import (
    ArrayLike,
    TimeAxis,
    check_labels,
    infer_n_classes,
    new_axes,
    stage_scheme,
    to_numpy,
)
from ._constants import STAGE_COLORS, UNSCORED_COLOR


def _levels(hyp: np.ndarray, order) -> np.ndarray:
    """Map label codes to y levels (top = first in ``order``); -1 -> NaN."""
    n = len(order)
    pos = {code: n - 1 - i for i, code in enumerate(order)}
    y = np.full(hyp.shape, np.nan)
    for code, lvl in pos.items():
        y[hyp == code] = lvl
    return y


def _runs(mask: np.ndarray):
    """Yield (start, stop) index runs where ``mask`` is True."""
    if not mask.any():
        return
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        yield int(a), int(b)


def plot_hypnogram(
    hyp: ArrayLike,
    ref: Optional[ArrayLike] = None,
    ax: Optional[Axes] = None,
    *,
    epoch_sec: float = 30.0,
    n_classes: Optional[int] = None,
    xaxis: str = "hours",
    start_time=None,
    rem_bar: bool = False,
    color: str = "k",
    label: Optional[str] = None,
    legend: Optional[bool] = None,
) -> Axes:
    """Draw a hypnogram as a step function in AASM display order (W, REM, N1, N2, N3).

    Args:
        hyp: stage per epoch, label codes (AASM5 ``0..4`` or AASM4 ``0..3``);
            ``-1`` (unscored) leaves a gap with a hatched span.
        ref: optional reference hypnogram; epochs where ``hyp`` and ``ref`` are
            both scored and differ are shaded, and ``ref`` is drawn as a thin
            grey line behind ``hyp``.
        ax: Axes to draw in; a new pyplot-free Figure is created if ``None``.
        epoch_sec: epoch length in seconds.
        n_classes: 4 or 5; inferred from the labels when ``None``.
        xaxis: ``"hours"``, ``"epochs"``, ``"seconds"`` or ``"clock"``.
        start_time: recording start (``datetime``), needed for ``"clock"``.
        rem_bar: also draw REM as a filled bar (Rechtschaffen & Kales style).
        label: legend label of ``hyp`` (``ref`` is labelled "reference").
        legend: draw a legend; default: when ``label`` is given.

    Returns:
        The Axes.
    """
    h = check_labels(hyp, 5 if n_classes is None else n_classes, what="hyp")
    r = (
        check_labels(
            ref, 5 if n_classes is None else n_classes, n=h.shape[0], what="ref"
        )
        if ref is not None
        else None
    )
    names, order = stage_scheme(infer_n_classes(h, r, n_classes=n_classes))
    ta = TimeAxis(xaxis, epoch_sec, start_time)
    ax = new_axes(ax)
    n = h.shape[0]
    edges = ta.x(np.arange(n + 1) * epoch_sec)

    def step(levels, **kw):
        # step-post over epoch edges; NaN breaks the line at unscored epochs
        return ax.step(
            edges, np.append(levels, levels[-1] if n else np.nan), where="post", **kw
        )

    if r is not None:
        mis = (h >= 0) & (r >= 0) & (h != r)
        for a, b in _runs(mis):
            ax.axvspan(edges[a], edges[b], color="#F4A6A6", alpha=0.45, lw=0, zorder=0)
        step(_levels(r, order), color="0.6", lw=1.0, label="reference", zorder=1)

    y = _levels(h, order)
    step(y, color=color, lw=1.2, label=label, zorder=2)

    rem_code = names.index("REM")
    rem_lvl = len(order) - 1 - list(order).index(rem_code)
    for a, b in _runs(h == rem_code):
        ax.hlines(
            rem_lvl, edges[a], edges[b], color=STAGE_COLORS["REM"], lw=4, zorder=3
        )
        if rem_bar:
            ax.fill_between(
                [edges[a], edges[b]],
                rem_lvl - 0.35,
                rem_lvl + 0.35,
                color=STAGE_COLORS["REM"],
                alpha=0.35,
                lw=0,
            )
    for a, b in _runs(h < 0):
        ax.axvspan(
            edges[a],
            edges[b],
            facecolor="none",
            edgecolor=UNSCORED_COLOR,
            hatch="///",
            lw=0,
            zorder=0,
        )

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[c] for c in order][::-1])
    ax.set_ylim(-0.5, len(order) - 0.5)
    if n:
        ax.set_xlim(edges[0], edges[-1])
    if legend or (legend is None and label is not None):
        ax.legend(loc="upper right", fontsize="x-small", frameon=False)
    ta.format(ax)
    return ax


def check_probs(probs: ArrayLike, atol: float = 1e-3) -> np.ndarray:
    """Validate a ``(n, C)`` probability array; warn (do not renormalise) if rows do not sum to 1."""
    p = to_numpy(probs).astype(float)
    if p.ndim != 2:
        raise ValueError(f"probs must be (n_epochs, n_classes), got shape {p.shape}")
    if p.shape[1] not in (4, 5) and p.shape[0] in (4, 5):
        raise ValueError(
            f"probs has shape {p.shape}: looks transposed, pass (n_epochs, n_classes)"
        )
    if np.nanmin(p) < -atol or np.nanmax(p) > 1 + atol:
        raise ValueError("probs outside [0, 1]: pass softmax probabilities, not logits")
    s = np.nansum(p, axis=1)
    bad = np.abs(s - 1) > atol
    if bad.any():
        warnings.warn(
            f"{int(bad.sum())} hypnodensity rows do not sum to 1 (max |Σp-1| = {np.abs(s - 1).max():.3g}); drawn as given",
            stacklevel=2,
        )
    return p


def plot_hypnodensity(
    probs: ArrayLike,
    ref: Optional[ArrayLike] = None,
    ax: Optional[Axes] = None,
    *,
    epoch_sec: float = 30.0,
    xaxis: str = "hours",
    start_time=None,
    show_argmax: bool = True,
    legend="outside",
) -> Axes:
    """Stacked per-epoch stage probabilities (hypnodensity, Stephansen et al. 2018).

    Stages are stacked in hypnogram order with W on top. Thin strips above the
    stack show the argmax stage and, if given, the reference stage.

    Args:
        probs: ``(n, C)`` softmax probabilities, C = 4 or 5. Rows that do not sum
            to 1 trigger a warning; values outside ``[0, 1]`` raise (logits).
        ref: optional reference stages ``(n,)``.
        epoch_sec: seconds per row of ``probs`` (use e.g. 3 for sub-epoch output).
        legend: ``"outside"`` (right of the axes, default), ``"inside"``
            (upper right, keeps panels aligned in multi-panel figures) or
            ``False``.
    """
    p = check_probs(probs)
    n, c = p.shape
    names, order = stage_scheme(c)
    ta = TimeAxis(xaxis, epoch_sec, start_time)
    ax = new_axes(ax)
    edges = ta.x(np.arange(n + 1) * epoch_sec)

    base = np.zeros(n)
    for code in order[::-1]:  # bottom-up: N3 ... W
        top = base + np.nan_to_num(p[:, code])
        ax.fill_between(
            edges,
            np.append(base, base[-1]),
            np.append(top, top[-1]),
            step="post",
            color=STAGE_COLORS[names[code]],
            lw=0,
            label=names[code],
        )
        base = top

    strips = []
    if show_argmax:
        am = np.where(
            np.isnan(p).any(axis=1), -1, np.nanargmax(np.nan_to_num(p, nan=-1), axis=1)
        )
        strips.append(("argmax", am))
    if ref is not None:
        strips.append(("ref", check_labels(ref, c, n=n, what="ref")))
    for i, (_, st) in enumerate(strips):
        cols = np.array(
            [
                to_rgba(STAGE_COLORS[names[s]])
                if 0 <= s < c
                else to_rgba(UNSCORED_COLOR)
                for s in st
            ]
        )
        y0 = 1.03 + i * 0.12
        ax.imshow(
            cols[None, :, :],
            aspect="auto",
            extent=(edges[0], edges[-1], y0, y0 + 0.1),
            interpolation="nearest",
        )
    ax.set_ylim(0, 1.03 + 0.12 * len(strips))
    # with strips on top, the "1" tick would collide with the first strip label
    base_t, base_l = (
        ([0, 0.5], ["0", "0.5"]) if strips else ([0, 0.5, 1.0], ["0", "0.5", "1"])
    )
    ax.set_yticks(base_t + [1.08 + 0.12 * i for i in range(len(strips))])
    ax.set_yticklabels(base_l + [s[0] for s in strips])
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylabel("P(stage)")
    if legend:
        handles, labels = ax.get_legend_handles_labels()
        inside = legend == "inside"
        ax.legend(
            handles[::-1],
            labels[::-1],
            loc="lower right" if inside else "upper left",
            bbox_to_anchor=None if inside else (1.0, 1.0),
            fontsize="x-small" if inside else "small",
            frameon=inside,
            ncol=len(labels) if inside else 1,
        )
    ta.format(ax)
    return ax


def plot_confidence(
    probs: ArrayLike,
    ax: Optional[Axes] = None,
    *,
    kind: str = "max",
    epoch_sec: float = 30.0,
    xaxis: str = "hours",
    start_time=None,
) -> Axes:
    """Per-epoch confidence trace: ``kind="max"`` (max probability) or ``"entropy"`` (normalised, 0..1)."""
    p = check_probs(probs)
    if kind == "max":
        v, lab = np.nanmax(p, axis=1), "max P"
    elif kind == "entropy":
        q = np.clip(p, 1e-12, 1)
        v, lab = -(q * np.log(q)).sum(axis=1) / np.log(p.shape[1]), "entropy (norm.)"
    else:
        raise ValueError("kind must be 'max' or 'entropy'")
    ta = TimeAxis(xaxis, epoch_sec, start_time)
    ax = new_axes(ax)
    edges = ta.x(np.arange(p.shape[0] + 1) * epoch_sec)
    ax.step(edges, np.append(v, v[-1]), where="post", color="k", lw=0.8)
    ax.set_ylim(0, 1)
    ax.set_ylabel(lab)
    ax.set_xlim(edges[0], edges[-1])
    ta.format(ax)
    return ax
