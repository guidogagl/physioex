"""Agreement and per-stage summaries: Bland-Altman, stage transitions, PSD by stage."""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np
from matplotlib.axes import Axes

from ._common import (
    ArrayLike,
    Signal,
    infer_n_classes,
    new_axes,
    stage_scheme,
    to_numpy,
)
from ._constants import SLEEP_BANDS, STAGE_COLORS

_PCT_METRICS = ("SE", "SME", "wake_pct_tib")


def _values(x: Union[ArrayLike, Sequence[Any]], metric: Optional[str]) -> np.ndarray:
    seq = list(x) if not hasattr(x, "shape") else None
    if seq is not None and seq and hasattr(seq[0], "as_dict"):
        if metric is None:
            raise ValueError("metric is required when passing SleepStats objects")
        return np.array([float(s.as_dict()[metric]) for s in seq])
    return to_numpy(x).astype(float).reshape(-1)


def bland_altman_stats(
    ref: Union[ArrayLike, Sequence[Any]],
    pred: Union[ArrayLike, Sequence[Any]],
    metric: Optional[str] = None,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    subjects: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Bland-Altman agreement of ``pred`` against ``ref``, one value per night.

    Follows Menghini et al. 2021 (SLEEP): ``diff = pred - ref``, bias = mean
    diff, limits of agreement = bias ± 1.96 SD, each with a percentile
    bootstrap 95 % CI; proportional bias = regression of ``diff`` on the pair
    mean; heteroscedasticity = regression of ``|diff - bias|`` on the mean.

    Args:
        ref, pred: per-night values, or sequences of
            :class:`~physioex.metrics.SleepStats` with ``metric`` naming the field
            (``"TST"``, ``"SE"``, ``"N3_min"``...).
        subjects: subject id per night; a warning is raised when a subject
            contributes several nights (the pairs are then not independent).

    Returns:
        dict with ``n``, ``bias``, ``sd``, ``loa_low``, ``loa_high``, their
        ``*_ci`` tuples, ``prop_slope``, ``prop_p``, ``hetero_slope``,
        ``hetero_p`` and the arrays ``mean``/``diff`` actually used.
    """
    from scipy.stats import linregress

    r, p = _values(ref, metric), _values(pred, metric)
    if r.shape != p.shape:
        raise ValueError(f"ref and pred lengths differ: {r.shape} vs {p.shape}")
    ok = np.isfinite(r) & np.isfinite(p)
    if subjects is not None:
        subj = np.asarray(list(subjects), dtype=object)[ok]
        if len(set(subj.tolist())) < subj.shape[0]:
            warnings.warn(
                "some subjects contribute several nights: Bland-Altman pairs are not independent",
                stacklevel=2,
            )
    r, p = r[ok], p[ok]
    n = r.shape[0]
    if n < 3:
        raise ValueError(f"need at least 3 finite pairs, got {n}")
    d, m = p - r, (p + r) / 2.0
    bias, sd = float(d.mean()), float(d.std(ddof=1))
    rng = np.random.default_rng(seed)
    boot = rng.integers(0, n, size=(n_boot, n))
    bd = d[boot]
    b_bias = bd.mean(axis=1)
    b_sd = bd.std(axis=1, ddof=1)
    ci = lambda a: (
        float(np.percentile(a, 2.5)),
        float(np.percentile(a, 97.5)),
    )  # noqa: E731
    prop = linregress(m, d) if np.ptp(m) > 0 else None
    het = linregress(m, np.abs(d - bias)) if np.ptp(m) > 0 else None
    return {
        "n": n,
        "bias": bias,
        "sd": sd,
        "loa_low": bias - 1.96 * sd,
        "loa_high": bias + 1.96 * sd,
        "bias_ci": ci(b_bias),
        "loa_low_ci": ci(b_bias - 1.96 * b_sd),
        "loa_high_ci": ci(b_bias + 1.96 * b_sd),
        "prop_slope": float(prop.slope) if prop else np.nan,
        "prop_intercept": float(prop.intercept) if prop else np.nan,
        "prop_p": float(prop.pvalue) if prop else np.nan,
        "hetero_slope": float(het.slope) if het else np.nan,
        "hetero_p": float(het.pvalue) if het else np.nan,
        "mean": m,
        "diff": d,
    }


def plot_bland_altman(
    ref: Union[ArrayLike, Sequence[Any]],
    pred: Union[ArrayLike, Sequence[Any]],
    metric: Optional[str] = None,
    ax: Optional[Axes] = None,
    *,
    unit: Optional[str] = None,
    alpha: float = 0.05,
    n_boot: int = 2000,
    seed: int = 0,
    subjects: Optional[Sequence[Any]] = None,
) -> Axes:
    """Bland-Altman plot (see :func:`bland_altman_stats`).

    Bias (solid) and limits of agreement (dashed) are drawn with their 95 %
    bootstrap CIs as shaded bands; the proportional-bias line is drawn when
    its slope is significant at ``alpha``, and a heteroscedasticity flag is
    printed in the same case. Units default to "%" for efficiencies and
    percentages, "min" otherwise.
    """
    st = bland_altman_stats(
        ref, pred, metric, n_boot=n_boot, seed=seed, subjects=subjects
    )
    if unit is None:
        unit = (
            "%"
            if metric and (metric in _PCT_METRICS or metric.endswith("_pct"))
            else "min"
        )
    ax = new_axes(ax, figsize=(5, 4))
    ax.scatter(st["mean"], st["diff"], s=14, color="k", alpha=0.7, lw=0)
    for key, ls in (("bias", "-"), ("loa_low", "--"), ("loa_high", "--")):
        ax.axhline(st[key], color="tab:blue", ls=ls, lw=1.2)
        lo, hi = st[f"{key}_ci"]
        ax.axhspan(lo, hi, color="tab:blue", alpha=0.12, lw=0)
    ax.axhline(0, color="0.6", lw=0.8)
    notes = [
        f"n = {st['n']}",
        f"bias {st['bias']:.1f} [{st['bias_ci'][0]:.1f}, {st['bias_ci'][1]:.1f}] {unit}",
        f"LoA {st['loa_low']:.1f} to {st['loa_high']:.1f} {unit}",
    ]
    if st["prop_p"] < alpha:
        xs = np.array([st["mean"].min(), st["mean"].max()])
        ax.plot(
            xs, st["prop_intercept"] + st["prop_slope"] * xs, color="tab:red", lw=1.0
        )
        notes.append(
            f"proportional bias: slope {st['prop_slope']:.2f} (p={st['prop_p']:.3g})"
        )
    if st["hetero_p"] < alpha:
        notes.append(f"heteroscedastic (p={st['hetero_p']:.3g})")
    ax.text(
        0.02,
        0.98,
        "\n".join(notes),
        transform=ax.transAxes,
        va="top",
        fontsize="x-small",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2),
    )
    name = metric or "value"
    ax.set_xlabel(f"mean of reference and prediction, {name} ({unit})")
    ax.set_ylabel(f"prediction − reference ({unit})")
    return ax


def transition_matrix(hyp: ArrayLike, n_classes: Optional[int] = None) -> np.ndarray:
    """Row-normalised stage-transition probabilities between consecutive scored epochs.

    Rows/columns follow the label codes; pairs involving an unscored epoch
    are skipped. Rows with no transitions are NaN.
    """
    h = to_numpy(hyp).astype(int).reshape(-1)
    c = infer_n_classes(h, n_classes=n_classes)
    a, b = h[:-1], h[1:]
    ok = (a >= 0) & (b >= 0)
    counts = np.zeros((c, c))
    np.add.at(counts, (a[ok], b[ok]), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return counts / counts.sum(axis=1, keepdims=True)


def plot_transitions(
    hyp: ArrayLike, ax: Optional[Axes] = None, *, n_classes: Optional[int] = None
) -> Axes:
    """Stage-transition matrix (from row to column), in hypnogram display order."""
    t = transition_matrix(hyp, n_classes)
    names, order = stage_scheme(t.shape[0])
    t = t[np.ix_(order, order)]
    ax = new_axes(ax, figsize=(4.2, 3.6))
    im = ax.imshow(t, vmin=0, vmax=1, cmap="Greys")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            if np.isfinite(t[i, j]):
                ax.text(
                    j,
                    i,
                    f"{t[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize="x-small",
                    color="w" if t[i, j] > 0.5 else "k",
                )
    lab = [names[c] for c in order]
    ax.set_xticks(range(len(lab)), lab)
    ax.set_yticks(range(len(lab)), lab)
    ax.set_xlabel("to")
    ax.set_ylabel("from")
    ax.figure.colorbar(im, ax=ax, label="P(next | current)", fraction=0.046)
    return ax


def plot_psd_by_stage(
    signal: Union[Signal, ArrayLike],
    hyp: ArrayLike,
    fs: Optional[float] = None,
    ax: Optional[Axes] = None,
    *,
    epoch_sec: float = 30.0,
    unit: Optional[str] = None,
    fmax: float = 30.0,
    bandwidth: float = 1.0,
    n_classes: Optional[int] = None,
) -> Axes:
    """Median multitaper PSD per sleep stage (dB), with the inter-quartile range shaded.

    One PSD per scored epoch (window = epoch, DPSS tapers); epochs and the
    signal must share the same origin (as in a whole-night item or
    ``raw_night``).
    """
    from .signals import multitaper_spectrogram

    if isinstance(signal, Signal):
        fs, unit, data = signal.fs, unit or signal.unit, signal.data
    else:
        data = signal
        if fs is None:
            raise ValueError("fs is required for a raw array")
    h = to_numpy(hyp).astype(int).reshape(-1)
    _, f, psd = multitaper_spectrogram(
        data, fs, win_sec=epoch_sec, step_sec=epoch_sec, bandwidth=bandwidth, fmax=fmax
    )
    n = min(psd.shape[1], h.shape[0])
    db = 10 * np.log10(np.maximum(psd[:, :n], 1e-30))
    h = h[:n]
    names, order = stage_scheme(infer_n_classes(h, n_classes=n_classes))
    ax = new_axes(ax, figsize=(6, 4))
    for code in order:
        sel = h == code
        if sel.sum() < 2:
            continue
        q1, med, q3 = np.percentile(db[:, sel], [25, 50, 75], axis=1)
        col = STAGE_COLORS[names[code]]
        ax.plot(f, med, color=col, lw=1.3, label=f"{names[code]} (n={int(sel.sum())})")
        ax.fill_between(f, q1, q3, color=col, alpha=0.15, lw=0)
    for i, (name, (lo, hi)) in enumerate(SLEEP_BANDS.items()):
        if lo < fmax:
            ax.axvspan(
                lo, min(hi, fmax), color="0.5" if i % 2 else "0.85", alpha=0.1, lw=0
            )
            ax.text(
                (lo + min(hi, fmax)) / 2,
                1.0,
                name,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize="small",
            )
    ax.set_xlim(f[0], f[-1])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(f"PSD (dB {unit or 'a.u.'}²/Hz)")
    ax.legend(fontsize="x-small", frameon=False)
    return ax
