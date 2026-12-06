"""Agreement and per-stage summaries: Bland-Altman, stage transitions, PSD by stage."""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Sequence, Tuple, Union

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
    ci: str = "t",
    loa: str = "auto",
    alpha: float = 0.05,
    n_boot: int = 2000,
    seed: int = 0,
    subjects: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Bland-Altman agreement of ``pred`` against ``ref``, one value per night.

    Follows Bland & Altman (1999) and Menghini et al. 2021 (SLEEP):
    ``diff = pred - ref``; bias = mean diff; limits of agreement (LoA) =
    bias ± 1.96 SD; proportional bias = regression of ``diff`` on the pair
    mean; heteroscedasticity = regression of ``|diff - bias|`` on the mean.

    Args:
        ref, pred: per-night values, or sequences of
            :class:`~physioex.metrics.SleepStats` with ``metric`` naming the field
            (``"TST"``, ``"SE"``, ``"N3_min"``...).
        ci: ``"t"`` (default): exact t interval for the bias and the Bland &
            Altman approximation ``SD·sqrt(3/n)`` for each LoA; ``"boot"``:
            percentile bootstrap (under-covers for small n: about 77 % instead
            of 95 % for the LoA at n = 10).
        loa: ``"constant"``: horizontal LoA; ``"regression"``: LoA that follow
            the mean (Bland & Altman 1999: bias regressed on the mean, and
            ``|residuals|`` regressed on the mean scaled by ``1.96·sqrt(pi/2)``);
            ``"auto"`` (default): regression LoA when proportional bias or
            heteroscedasticity is significant at ``alpha``, constant otherwise.
        subjects: subject id per night; a warning is raised when a subject
            contributes several nights (the pairs are then not independent).

    Pairs with a non-finite value are dropped with a warning (``n_dropped``);
    fewer than 20 pairs give a warning (wide, unstable limits).

    Returns:
        dict with ``n``, ``n_dropped``, ``bias``, ``sd``, ``loa_low``,
        ``loa_high``, their ``*_ci`` tuples, ``ci``, ``prop_slope``,
        ``prop_intercept``, ``prop_p``, ``hetero_slope``, ``hetero_p``,
        ``loa_model`` (``"constant"`` or ``"regression"``) with, for
        regression, ``loa_coef`` = (b0, b1, c0, c1), and the arrays
        ``mean``/``diff`` actually used.
    """
    from scipy.stats import linregress, t as student_t

    if ci not in ("t", "boot"):
        raise ValueError("ci must be 't' or 'boot'")
    if loa not in ("auto", "constant", "regression"):
        raise ValueError("loa must be 'auto', 'constant' or 'regression'")
    r, p = _values(ref, metric), _values(pred, metric)
    if r.shape != p.shape:
        raise ValueError(f"ref and pred lengths differ: {r.shape} vs {p.shape}")
    ok = np.isfinite(r) & np.isfinite(p)
    n_dropped = int((~ok).sum())
    if n_dropped:
        warnings.warn(
            f"{n_dropped} of {ok.size} pairs dropped (non-finite value, e.g. no REM "
            "for REM latency): the remaining pairs may be a biased subset",
            stacklevel=2,
        )
    if subjects is not None:
        subjects = list(subjects)
        if len(subjects) != ok.size:
            raise ValueError(
                f"subjects has {len(subjects)} entries for {ok.size} nights"
            )
        subj = np.asarray(subjects, dtype=object)[ok]
        if len(set(subj.tolist())) < subj.shape[0]:
            warnings.warn(
                "some subjects contribute several nights: Bland-Altman pairs are not independent",
                stacklevel=2,
            )
    r, p = r[ok], p[ok]
    n = r.shape[0]
    if n < 3:
        raise ValueError(f"need at least 3 finite pairs, got {n}")
    if n < 20:
        warnings.warn(
            f"only {n} pairs: limits of agreement are imprecise", stacklevel=2
        )
    d, m = p - r, (p + r) / 2.0
    bias, sd = float(d.mean()), float(d.std(ddof=1))
    lo_, hi_ = bias - 1.96 * sd, bias + 1.96 * sd
    if ci == "t":
        tq = float(student_t.ppf(0.975, n - 1))
        hb, hl = tq * sd / np.sqrt(n), tq * sd * np.sqrt(3.0 / n)
        bias_ci = (bias - hb, bias + hb)
        lo_ci, hi_ci = (lo_ - hl, lo_ + hl), (hi_ - hl, hi_ + hl)
    else:
        rng = np.random.default_rng(seed)
        bd = d[rng.integers(0, n, size=(n_boot, n))]
        b_bias, b_sd = bd.mean(axis=1), bd.std(axis=1, ddof=1)
        pc = lambda a: (  # noqa: E731
            float(np.percentile(a, 2.5)),
            float(np.percentile(a, 97.5)),
        )
        bias_ci = pc(b_bias)
        lo_ci, hi_ci = pc(b_bias - 1.96 * b_sd), pc(b_bias + 1.96 * b_sd)
    prop = linregress(m, d) if np.ptp(m) > 0 else None
    het = linregress(m, np.abs(d - bias)) if np.ptp(m) > 0 else None
    prop_p = float(prop.pvalue) if prop else np.nan
    het_p = float(het.pvalue) if het else np.nan
    model = loa
    if loa == "auto":
        model = "regression" if (prop_p < alpha or het_p < alpha) else "constant"
    coef = None
    if model == "regression" and prop is not None:
        b0, b1 = float(prop.intercept), float(prop.slope)
        res = linregress(m, np.abs(d - (b0 + b1 * m)))
        coef = (b0, b1, float(res.intercept), float(res.slope))
    elif model == "regression":
        model = "constant"
    return {
        "n": n,
        "n_dropped": n_dropped,
        "bias": bias,
        "sd": sd,
        "loa_low": lo_,
        "loa_high": hi_,
        "bias_ci": tuple(map(float, bias_ci)),
        "loa_low_ci": tuple(map(float, lo_ci)),
        "loa_high_ci": tuple(map(float, hi_ci)),
        "ci": ci,
        "prop_slope": float(prop.slope) if prop else np.nan,
        "prop_intercept": float(prop.intercept) if prop else np.nan,
        "prop_p": prop_p,
        "hetero_slope": float(het.slope) if het else np.nan,
        "hetero_p": het_p,
        "loa_model": model,
        "loa_coef": coef,
        "mean": m,
        "diff": d,
    }


def regression_loa(st: Dict[str, Any], x: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Bias and limits of agreement at means ``x`` for a regression LoA model."""
    b0, b1, c0, c1 = st["loa_coef"]
    centre = b0 + b1 * x
    half = 1.96 * np.sqrt(np.pi / 2.0) * np.maximum(c0 + c1 * x, 0.0)
    return centre, centre - half, centre + half


def plot_bland_altman(
    ref: Union[ArrayLike, Sequence[Any]],
    pred: Union[ArrayLike, Sequence[Any]],
    metric: Optional[str] = None,
    ax: Optional[Axes] = None,
    *,
    unit: Optional[str] = None,
    alpha: float = 0.05,
    ci: str = "t",
    loa: str = "auto",
    n_boot: int = 2000,
    seed: int = 0,
    subjects: Optional[Sequence[Any]] = None,
    loc: str = "upper left",
    fmt: str = ".1f",
) -> Axes:
    """Bland-Altman plot (see :func:`bland_altman_stats` for ``ci`` and ``loa``).

    Constant model: bias (solid) and LoA (dashed) with their 95 % CIs as
    shaded bands. Regression model: bias and LoA as lines that follow the
    mean. The notes (``loc`` = a legend location, or ``"none"``) give n,
    bias and LoA, and flag proportional bias and heteroscedasticity. Units
    default to "%" for efficiencies and percentages, "min" otherwise.
    """
    st = bland_altman_stats(
        ref,
        pred,
        metric,
        ci=ci,
        loa=loa,
        alpha=alpha,
        n_boot=n_boot,
        seed=seed,
        subjects=subjects,
    )
    if unit is None:
        unit = (
            "%"
            if metric and (metric in _PCT_METRICS or metric.endswith("_pct"))
            else "min"
        )
    f = lambda v: format(v, fmt)  # noqa: E731
    ax = new_axes(ax, figsize=(5, 4))
    ax.scatter(st["mean"], st["diff"], s=14, color="k", alpha=0.7, lw=0, zorder=3)
    ax.axhline(0, color="0.6", lw=0.8)
    notes = [
        f"n = {st['n']}" + (f" ({st['n_dropped']} dropped)" if st["n_dropped"] else "")
    ]
    if st["loa_model"] == "regression":
        xs = np.linspace(st["mean"].min(), st["mean"].max(), 50)
        centre, lo, hi = regression_loa(st, xs)
        ax.plot(xs, centre, color="tab:blue", lw=1.2)
        ax.plot(xs, lo, color="tab:blue", ls="--", lw=1.2)
        ax.plot(xs, hi, color="tab:blue", ls="--", lw=1.2)
        b0, b1, c0, c1 = st["loa_coef"]
        notes.append(f"bias = {f(b0)} + {b1:.3f}·mean {unit}")
        notes.append(f"LoA = bias ± 2.46·({f(c0)} + {c1:.3f}·mean)")
    else:
        for key, ls in (("bias", "-"), ("loa_low", "--"), ("loa_high", "--")):
            ax.axhline(st[key], color="tab:blue", ls=ls, lw=1.2)
            lo, hi = st[f"{key}_ci"]
            ax.axhspan(lo, hi, color="tab:blue", alpha=0.12, lw=0)
        notes.append(
            f"bias {f(st['bias'])} [{f(st['bias_ci'][0])}, {f(st['bias_ci'][1])}] {unit}"
        )
        notes.append(f"LoA {f(st['loa_low'])} to {f(st['loa_high'])} {unit}")
    if st["prop_p"] < alpha:
        notes.append(
            f"proportional bias: slope {st['prop_slope']:.2f} (p={st['prop_p']:.3g})"
        )
    if st["hetero_p"] < alpha:
        notes.append(f"heteroscedastic (p={st['hetero_p']:.3g})")
    if loc != "none":
        from matplotlib.offsetbox import AnchoredText

        box = AnchoredText(
            "\n".join(notes), loc=loc, frameon=True, prop=dict(fontsize="x-small")
        )
        box.patch.set(facecolor="white", alpha=0.85, edgecolor="none")
        ax.add_artist(box)
    name = metric or "value"
    ax.set_xlabel(f"mean of ref. and pred., {name} ({unit})")
    ax.set_ylabel(f"pred. − ref. ({unit})")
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
    hyp: ArrayLike,
    ax: Optional[Axes] = None,
    *,
    n_classes: Optional[int] = None,
    exclude_self: bool = False,
) -> Axes:
    """Stage-transition matrix (from row to column), in hypnogram display order.

    ``exclude_self=True`` drops the diagonal (staying in the same stage) and
    renormalises each row, so the shades show where a stage goes when it
    changes; the diagonal dominates otherwise (N2→N2 is often above 0.9).
    """
    t = transition_matrix(hyp, n_classes)
    names, order = stage_scheme(t.shape[0])
    t = t[np.ix_(order, order)]
    if exclude_self:
        t = t.copy()
        np.fill_diagonal(t, np.nan)
        with np.errstate(all="ignore"):
            t = t / np.nansum(t, axis=1, keepdims=True)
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
    ax.figure.colorbar(
        im,
        ax=ax,
        label="P(next | current, stage changes)"
        if exclude_self
        else "P(next | current)",
        fraction=0.046,
    )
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
    band: str = "iqr",
    log_f: bool = False,
    n_boot: int = 500,
    seed: int = 0,
) -> Axes:
    """Median multitaper PSD per sleep stage (dB) with a shaded band.

    One PSD per scored epoch (window = epoch, DPSS tapers); epochs and the
    signal must share the same origin (as in a whole-night item or
    ``raw_night``). Epochs with missing data are skipped.

    Args:
        band: ``"iqr"`` shades the inter-quartile range across epochs (spread);
            ``"ci"`` shades a 95 % bootstrap confidence interval of the median
            (``n_boot`` resamples of epochs), to compare stages.
        log_f: logarithmic frequency axis (starts at the first non-zero bin).
    """
    from .signals import _to_db, multitaper_spectrogram

    if band not in ("iqr", "ci"):
        raise ValueError(f"band must be 'iqr' or 'ci', got {band!r}")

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
    db = _to_db(psd[:, :n])
    h = np.where(np.isfinite(db).all(axis=0), h[:n], -1)  # skip missing epochs
    names, order = stage_scheme(infer_n_classes(h, n_classes=n_classes))
    ax = new_axes(ax, figsize=(6, 4))
    rng = np.random.default_rng(seed)
    for code in order:
        sel = h == code
        if sel.sum() < 2:
            continue
        x = db[:, sel]
        med = np.median(x, axis=1)
        if band == "iqr":
            q1, q3 = np.percentile(x, [25, 75], axis=1)
        else:
            idx = rng.integers(0, x.shape[1], size=(n_boot, x.shape[1]))
            boot = np.stack([np.median(x[:, i], axis=1) for i in idx])
            q1, q3 = np.percentile(boot, [2.5, 97.5], axis=0)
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
    if log_f:
        ax.set_xscale("log")
        ax.set_xlim(f[1] if f.shape[0] > 1 else f[0], f[-1])
    else:
        ax.set_xlim(f[0], f[-1])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(f"PSD (dB {unit or 'a.u.'}²/Hz)")
    ax.legend(
        fontsize="x-small",
        frameon=False,
        title="median, IQR" if band == "iqr" else "median, 95 % CI",
        title_fontsize="x-small",
    )
    return ax
