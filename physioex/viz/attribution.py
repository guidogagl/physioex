"""Attribution views: one epoch, frequency bands, time-frequency, whole night, method comparison.

Conventions (see the "Attributions" section of the viz docs):

* Signed relevance uses a diverging map (``RdBu_r``) centred at 0 with
  symmetric limits; absolute relevance uses a sequential map from 0.
* Limits are robust: the 99th percentile of ``|R|`` over everything drawn
  (``norm="global"``), unless ``norm="per_channel"`` is asked for and labelled.
* NaN relevance stays NaN (drawn blank); missing channels are hatched grey,
  never zero ("zero" would read as "irrelevant").
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import CenteredNorm, Normalize
from matplotlib.figure import Figure, SubFigure

from ._common import ArrayLike, TimeAxis, new_axes, new_figure, to_numpy
from ._constants import SLEEP_BANDS, UNSCORED_COLOR
from .hypnogram import plot_hypnogram

SIGNED_CMAP = "RdBu_r"
ABS_CMAP = "magma_r"


def robust_vmax(*arrays: np.ndarray, q: float = 99.0) -> float:
    vals = np.concatenate([np.abs(np.asarray(a, float)).ravel() for a in arrays])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 1.0
    v = float(np.percentile(vals, q))
    return v if v > 0 else float(vals.max() or 1.0)


def relevance_norm(signed: bool, vmax: float):
    """Return ``(norm, cmap)``: CenteredNorm + diverging for signed, 0..vmax + sequential otherwise."""
    if signed:
        return CenteredNorm(vcenter=0.0, halfrange=vmax), SIGNED_CMAP
    return Normalize(vmin=0.0, vmax=vmax), ABS_CMAP


def _smooth_abs(r: np.ndarray, fs: float, sigma_sec: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter1d

    return gaussian_filter1d(
        np.abs(r), sigma=max(sigma_sec * fs, 1e-6), axis=-1, mode="nearest"
    )


def _report_ratio(report) -> Optional[float]:
    if report is None:
        return None
    r = getattr(report, "ratio", None)
    if r is None:
        return None
    return float(np.nanmean(to_numpy(r)))


# ── One epoch (with its context) ────────────────────────────────────────────
def plot_attribution_epoch(
    signal: ArrayLike,
    rel: ArrayLike,
    fs: float,
    *,
    target_epoch: Optional[int] = None,
    channel_names: Optional[Sequence[str]] = None,
    missing: Optional[Sequence[str]] = None,
    signed: bool = True,
    norm: str = "global",
    smooth_sec: Optional[float] = None,
    method: Optional[str] = None,
    baseline: Optional[str] = None,
    explained: Optional[str] = None,
    report=None,
    fig: Optional[Union[Figure, SubFigure]] = None,
) -> Tuple[Union[Figure, SubFigure], Dict[str, Axes]]:
    """Signal (grey) with its relevance strip underneath, per channel.

    Args:
        signal: model input ``(L, C, T)``, ``(C, T)`` or ``(T,)``.
        rel: relevance of the same shape, explaining ONE target epoch: what
            ``LRP``/IG return for a sequence input ``(B, L, C, T)`` at one batch
            index. The ``L`` epochs are drawn side by side; context epochs are
            faded and the target is framed.
        fs: sampling rate of the time axis ``T``.
        target_epoch: index in ``0..L-1`` of the explained epoch; default centre.
        channel_names: names of the ``C`` channels.
        missing: channel names that were absent (zero-filled): hatched grey.
        signed: diverging map on signed relevance (default); ``False`` draws ``|R|``.
        norm: ``"global"`` (one scale for every channel) or ``"per_channel"``.
        smooth_sec: Gaussian smoothing of ``|R|`` (sigma, seconds); implies
            ``signed=False`` and is noted in the title. Off by default.
        method, baseline, explained: text for the title (e.g. ``"IG"``,
            ``"zeros"``, ``"predicted N2"``).
        report: optional LRP ``ConservationReport``; ``ΣR/f`` goes in the title.

    Returns:
        ``(fig, {"ch:<name>": signal_axes, "rel:<name>": strip_axes})``.
    """
    x = to_numpy(signal).astype(float)
    r = to_numpy(rel).astype(float)
    if x.shape != r.shape:
        raise ValueError(f"signal and rel shapes differ: {x.shape} vs {r.shape}")
    while x.ndim < 3:
        x, r = x[None], r[None]
    if x.ndim != 3:
        raise ValueError(f"signal must be (L, C, T), (C, T) or (T,), got {x.shape}")
    L, C, T = x.shape
    if target_epoch is None:
        target_epoch = L // 2
    if not 0 <= target_epoch < L:
        raise ValueError(f"target_epoch {target_epoch} outside 0..{L - 1}")
    if norm not in ("global", "per_channel"):
        raise ValueError("norm must be 'global' or 'per_channel' here")
    names = (
        list(channel_names)
        if channel_names is not None
        else [f"ch{i}" for i in range(C)]
    )
    if len(names) != C:
        raise ValueError(f"{len(names)} channel names for {C} channels")
    missing = set(missing or [])
    xs = x.transpose(1, 0, 2).reshape(C, L * T)
    rs = r.transpose(1, 0, 2).reshape(C, L * T)
    if smooth_sec:
        signed = False
        rs = _smooth_abs(rs, fs, smooth_sec)
    elif not signed:
        rs = np.abs(rs)
    live = [i for i in range(C) if names[i] not in missing]
    gmax = robust_vmax(*[rs[i] for i in live]) if live else 1.0

    fig = new_figure(fig, figsize=(12, 1.3 * C + 0.8))
    axs = fig.subplots(
        2 * C, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1] * C, "hspace": 0.05}
    )
    axs = np.atleast_1d(axs)
    t = np.arange(L * T) / fs
    ext = (0, L * T / fs)
    out: Dict[str, Axes] = {}
    last_im = None
    for i in range(C):
        a_sig, a_rel = axs[2 * i], axs[2 * i + 1]
        out[f"ch:{names[i]}"], out[f"rel:{names[i]}"] = a_sig, a_rel
        a_sig.set_ylabel(names[i], rotation=0, ha="right", va="center")
        a_rel.set_yticks([])
        a_sig.set_yticks([])
        if names[i] in missing:
            for a in (a_sig, a_rel):
                a.axhspan(
                    0,
                    1,
                    transform=a.transAxes,
                    facecolor="none",
                    edgecolor=UNSCORED_COLOR,
                    hatch="///",
                    lw=0,
                )
            a_sig.text(
                0.5,
                0.5,
                "missing (zero-filled)",
                transform=a_sig.transAxes,
                ha="center",
                va="center",
                color="0.4",
                fontsize="small",
            )
            continue
        a_sig.plot(t, xs[i], color="0.45", lw=0.6, rasterized=True)
        vmax = robust_vmax(rs[i]) if norm == "per_channel" else gmax
        nrm, cmap = relevance_norm(signed, vmax)
        last_im = a_rel.imshow(
            rs[i][None, :],
            aspect="auto",
            extent=(*ext, 0, 1),
            norm=nrm,
            cmap=cmap,
            interpolation="nearest",
            rasterized=True,
        )
        if signed:
            a_rel.axhline(0.5, color="0.8", lw=0.3)
        for a in (a_sig, a_rel):
            for e in range(L):
                if e != target_epoch:
                    a.axvspan(
                        e * T / fs,
                        (e + 1) * T / fs,
                        color="white",
                        alpha=0.55,
                        lw=0,
                        zorder=3,
                    )
            a.axvspan(
                target_epoch * T / fs,
                (target_epoch + 1) * T / fs,
                facecolor="none",
                edgecolor="tab:red",
                lw=1.2,
                zorder=4,
            )
    axs[-1].set_xlabel("Time (s)")
    axs[0].set_xlim(*ext)
    if last_im is not None:
        lab = "relevance" if signed else "|relevance|"
        if smooth_sec:
            lab += f" (smoothed σ={smooth_sec:g} s)"
        if norm == "per_channel":
            lab += " — per-channel scale"
        fig.colorbar(last_im, ax=list(axs), label=lab, pad=0.01, fraction=0.03)
    parts = [
        p
        for p in (
            method,
            f"baseline: {baseline}" if baseline else None,
            f"explains: {explained}" if explained else None,
        )
        if p
    ]
    ratio = _report_ratio(report)
    if ratio is not None:
        parts.append(f"ΣR/f = {ratio:.2f}")
    if L > 1:
        parts.append(f"target epoch {target_epoch + 1}/{L} (context faded)")
    if parts:
        fig.suptitle(" · ".join(parts), fontsize="small")
    return fig, out


# ── Frequency bands ─────────────────────────────────────────────────────────
def sg_band_edges(fs: float, signal_length: int, freq_step: float) -> np.ndarray:
    """Band edges (Hz) of :class:`~physioex.explain.posthoc.SpectralGradients` bands.

    Mirrors ``SpectralGradients._bin_step``/``band_frequencies``: bands are groups
    of ``bin_step`` consecutive ``rfftfreq`` bins; each band spans from half a
    bin below its first bin to half a bin above its last bin (clipped to
    ``[0, fs/2]``). Returns ``n_bands + 1`` edges.
    """
    freqs = np.fft.rfftfreq(signal_length, d=1.0 / fs)
    df = fs / signal_length
    step = max(1, round(freq_step / df))
    starts = list(range(0, freqs.shape[0], step))
    edges = [max(0.0, freqs[s] - df / 2) for s in starts]
    edges.append(min(fs / 2.0, freqs[-1] + df / 2))
    return np.asarray(edges)


def _band_spans(ax: Axes, fmax: float, vertical: bool = True) -> None:
    for i, (name, (lo, hi)) in enumerate(SLEEP_BANDS.items()):
        if lo >= fmax:
            break
        hi = min(hi, fmax)
        if vertical:
            ax.axvspan(
                lo, hi, color="0.5" if i % 2 else "0.8", alpha=0.12, lw=0, zorder=0
            )
            ax.text(
                (lo + hi) / 2,
                1.0,
                name,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize="small",
            )
        else:
            ax.axhline(lo, color="0.3", lw=0.4, ls=":")


def plot_band_attribution(
    rel: ArrayLike,
    edges: Optional[ArrayLike] = None,
    ax: Optional[Axes] = None,
    *,
    fs: Optional[float] = None,
    signal_length: Optional[int] = None,
    freq_step: Optional[float] = None,
    mode: str = "bars",
    signed: bool = True,
    fmax: Optional[float] = 35.0,
    colorbar: bool = True,
) -> Axes:
    """Relevance per frequency band.

    Args:
        rel: ``(n_bands, n)`` as returned by ``SpectralGradients`` for one sample
            (band × time), or ``(n_bands,)`` already summed over time.
        edges: ``n_bands + 1`` band edges in Hz. If ``None``, they are rebuilt
            exactly from ``fs``, ``signal_length`` and ``freq_step`` (the
            ``SpectralGradients`` arguments) with :func:`sg_band_edges`.
        mode: ``"bars"`` (sum over time; bar width = real band width) or
            ``"tf"`` (band × time heatmap; needs a 2-D ``rel``).
        signed: keep the sign (diverging) or show ``|R|`` (sequential).
            In ``"bars"`` mode the time sum is taken before the absolute value
            only when ``signed`` is true.

    The sleep bands δ θ α σ β are shaded for orientation; the bars are the
    model's own bands, labelled with their width Δf.
    """
    r = to_numpy(rel).astype(float)
    if edges is None:
        if fs is None or signal_length is None or freq_step is None:
            raise ValueError(
                "pass edges, or fs + signal_length + freq_step to rebuild them"
            )
        edges = sg_band_edges(fs, signal_length, freq_step)
    edges = to_numpy(edges).astype(float)
    nb = r.shape[0]
    if edges.shape[0] != nb + 1:
        raise ValueError(f"{edges.shape[0]} edges for {nb} bands (need n_bands + 1)")
    ax = new_axes(ax, figsize=(8, 3))
    top = fmax if fmax is not None else edges[-1]
    keep = edges[:-1] < top
    if mode == "bars":
        v = (
            (r.sum(axis=-1) if r.ndim == 2 else r)
            if signed
            else (np.abs(r).sum(axis=-1) if r.ndim == 2 else np.abs(r))
        )
        widths = np.diff(edges)
        cols = np.where(v >= 0, "#B2182B", "#2166AC") if signed else "#7F2704"
        ax.bar(
            edges[:-1][keep],
            v[keep],
            width=widths[keep],
            align="edge",
            color=cols if np.ndim(cols) == 0 else cols[keep],
            edgecolor="white",
            lw=0.3,
        )
        if signed:
            ax.axhline(0, color="k", lw=0.6)
        ax.set_xlim(edges[0], top)
        ax.set_xlabel(f"Frequency (Hz) — model bands, Δf≈{np.median(widths):.2g} Hz")
        ax.set_ylabel("relevance" if signed else "|relevance|")
        _band_spans(ax, top)
    elif mode == "tf":
        if r.ndim != 2:
            raise ValueError("mode='tf' needs rel of shape (n_bands, n)")
        rr = r if signed else np.abs(r)
        nrm, cmap = relevance_norm(signed, robust_vmax(rr[keep]))
        im = ax.pcolormesh(
            np.arange(r.shape[1] + 1),
            edges,
            rr,
            norm=nrm,
            cmap=cmap,
            shading="flat",
            rasterized=True,
        )
        ax.set_ylim(edges[0], top)
        ax.set_ylabel("Frequency (Hz)")
        ax.set_xlabel("sample")
        for lo, _ in SLEEP_BANDS.values():
            if lo < top:
                ax.axhline(lo, color="0.2", lw=0.4, ls=":")
        if colorbar:
            ax.figure.colorbar(
                im, ax=ax, label="relevance" if signed else "|relevance|", pad=0.01
            )
    else:
        raise ValueError("mode must be 'bars' or 'tf'")
    return ax


# ── Time-frequency ──────────────────────────────────────────────────────────
def plot_tf_attribution(
    rel: ArrayLike,
    ax: Optional[Axes] = None,
    *,
    axes: str = "ft",
    freqs: Optional[ArrayLike] = None,
    times: Optional[ArrayLike] = None,
    n_fft: Optional[int] = None,
    spectrogram: Optional[ArrayLike] = None,
    signed: bool = True,
    colorbar: bool = True,
) -> Axes:
    """Time-frequency relevance.

    Args:
        rel: 2-D relevance. ``axes="ft"`` for frequency-first ``(F, T)`` (the
            ``STFT*`` attributions) or ``"tf"`` for ``(T, F)`` (the dataset's
            spectrogram pipelines, e.g. ``(29, 129)``).
        freqs, times: axis values; bin indices when ``None``.
        n_fft: if given, ``F`` must equal ``n_fft // 2 + 1``.
        spectrogram: optional input spectrogram with the same layout, drawn in
            grey (dB) under relevance contours, each with its own colour bar.
    """
    r = to_numpy(rel).astype(float)
    if r.ndim != 2:
        raise ValueError(f"rel must be 2-D, got {r.shape}")
    if axes == "tf":
        r = r.T
    elif axes != "ft":
        raise ValueError("axes must be 'ft' or 'tf'")
    F, T = r.shape
    if n_fft is not None and F != n_fft // 2 + 1:
        raise ValueError(
            f"frequency axis has {F} bins, expected n_fft//2+1 = {n_fft // 2 + 1}: check axes='ft'|'tf'"
        )
    f = (
        to_numpy(freqs).astype(float)
        if freqs is not None
        else np.arange(F, dtype=float)
    )
    t = (
        to_numpy(times).astype(float)
        if times is not None
        else np.arange(T, dtype=float)
    )
    if f.shape[0] != F or t.shape[0] != T:
        raise ValueError("freqs/times lengths do not match rel")
    ax = new_axes(ax, figsize=(8, 3))
    rr = r if signed else np.abs(r)
    nrm, cmap = relevance_norm(signed, robust_vmax(rr))
    ext = (t[0], t[-1], f[0], f[-1])
    if spectrogram is not None:
        s = to_numpy(spectrogram).astype(float)
        s = s.T if axes == "tf" else s
        if s.shape != (F, T):
            raise ValueError(f"spectrogram shape {s.shape} does not match rel {(F, T)}")
        db = 10 * np.log10(np.maximum(s, 1e-30)) if np.nanmin(s) >= 0 else s
        im0 = ax.imshow(
            db,
            aspect="auto",
            origin="lower",
            extent=ext,
            cmap="Greys",
            interpolation="nearest",
        )
        cs = ax.contour(t, f, rr, levels=7, norm=nrm, cmap=cmap, linewidths=0.9)
        if colorbar:
            ax.figure.colorbar(im0, ax=ax, label="input (dB or a.u.)", pad=0.01)
            ax.figure.colorbar(
                cs, ax=ax, label="relevance" if signed else "|relevance|", pad=0.01
            )
    else:
        im = ax.imshow(
            rr,
            aspect="auto",
            origin="lower",
            extent=ext,
            norm=nrm,
            cmap=cmap,
            interpolation="nearest",
        )
        if colorbar:
            ax.figure.colorbar(
                im, ax=ax, label="relevance" if signed else "|relevance|", pad=0.01
            )
    ax.set_ylabel("Frequency (Hz)" if freqs is not None else "Frequency bin")
    ax.set_xlabel("Time (s)" if times is not None else "Time bin")
    return ax


# ── Whole night ─────────────────────────────────────────────────────────────
def plot_attribution_night(
    rel_self: ArrayLike,
    hyp: Optional[ArrayLike] = None,
    ref: Optional[ArrayLike] = None,
    *,
    rows: str = "channel",
    row_labels: Optional[Sequence[str]] = None,
    signed: bool = False,
    norm: str = "global",
    missing_rows: Optional[Sequence[str]] = None,
    epoch_sec: float = 30.0,
    xaxis: str = "hours",
    start_time=None,
    explained: str = "predicted class",
    n_classes: Optional[int] = None,
    fig: Optional[Union[Figure, SubFigure]] = None,
) -> Tuple[Union[Figure, SubFigure], Dict[str, Axes]]:
    """Per-epoch relevance over the whole night, aligned under the hypnogram(s).

    Args:
        rel_self: ``(N, R)``: for each epoch ``j``, the relevance of epoch ``j``'s
            own input for its own prediction (the diagonal of a sequence model's
            explanation, ``in_index`` = centre), reduced over time per row.
            Relevance the model draws from context epochs is NOT included: the
            figure says so. Reduce time-domain relevance with ``sum |R|``.
        hyp: predicted stages ``(N,)``; ``ref``: reference stages ``(N,)``.
            Epochs with ``ref == -1`` are masked.
        rows: ``"channel"`` or ``"band"`` (what the ``R`` rows are).
        signed: ``False`` (default) = ``|R|`` sums, sequential map. Signed sums
            (diverging map) are allowed only for ``rows="band"``, because signed
            time-domain sums cancel within an epoch.
        norm: ``"global"`` (default) or ``"per_channel"`` (labelled).
            ``"per_epoch"`` is refused: it makes a low-confidence epoch look as
            important as a confident one.
        missing_rows: row labels to hatch grey (absent channels).
        explained: which class the relevance explains, for the title.

    Returns:
        ``(fig, {"hypnogram": ax, "reference": ax, "relevance": ax})`` (only the
        panels drawn).
    """
    r = to_numpy(rel_self).astype(float)
    if r.ndim != 2:
        raise ValueError(f"rel_self must be (n_epochs, n_rows), got {r.shape}")
    if rows not in ("channel", "band"):
        raise ValueError("rows must be 'channel' or 'band'")
    if signed and rows != "band":
        raise ValueError(
            "signed whole-night relevance is only meaningful for rows='band'; use signed=False (sum |R|)"
        )
    if norm == "per_epoch":
        raise ValueError(
            "norm='per_epoch' is not allowed in the night view (it hides confidence differences)"
        )
    if norm not in ("global", "per_channel"):
        raise ValueError("norm must be 'global' or 'per_channel'")
    N, R = r.shape
    labels = (
        list(row_labels)
        if row_labels is not None
        else [f"{rows} {i}" for i in range(R)]
    )
    if len(labels) != R:
        raise ValueError(f"{len(labels)} row labels for {R} rows")
    if not signed:
        r = np.abs(r)
    if ref is not None:
        rf = to_numpy(ref).astype(int).reshape(-1)
        if rf.shape[0] != N:
            raise ValueError("ref length differs from rel_self")
        r[rf < 0, :] = np.nan
    miss = set(missing_rows or [])
    for i, lab in enumerate(labels):
        if lab in miss:
            r[:, i] = np.nan
    if norm == "per_channel":
        scale = np.array([robust_vmax(r[:, i]) for i in range(R)])
        r = r / scale[None, :]
        vmax = 1.0
    else:
        vmax = robust_vmax(r)
    nrm, cmap = relevance_norm(signed, vmax)

    panels = [
        k for k, v in (("hypnogram", hyp), ("reference", ref)) if v is not None
    ] + ["relevance"]
    heights = [1.2 if p != "relevance" else max(1.5, 0.35 * R) for p in panels]
    fig = new_figure(fig, figsize=(12, sum(heights) + 0.8))
    axs = np.atleast_1d(
        fig.subplots(
            len(panels), 1, sharex=True, gridspec_kw={"height_ratios": heights}
        )
    )
    out = dict(zip(panels, axs))
    if hyp is not None:
        plot_hypnogram(
            hyp,
            ref=ref,
            ax=out["hypnogram"],
            epoch_sec=epoch_sec,
            xaxis=xaxis,
            start_time=start_time,
            n_classes=n_classes,
        )
        out["hypnogram"].set_ylabel("predicted")
    if ref is not None:
        plot_hypnogram(
            ref,
            ax=out["reference"],
            epoch_sec=epoch_sec,
            xaxis=xaxis,
            start_time=start_time,
            n_classes=n_classes,
        )
        out["reference"].set_ylabel("reference")
    ta = TimeAxis(xaxis, epoch_sec, start_time)
    a = out["relevance"]
    a.set_facecolor(UNSCORED_COLOR)
    im = a.imshow(
        r.T,
        aspect="auto",
        origin="upper",
        extent=(ta.x(0), ta.x(N * epoch_sec), R - 0.5, -0.5),
        norm=nrm,
        cmap=cmap,
        interpolation="nearest",
        rasterized=True,
    )
    a.set_yticks(range(R))
    a.set_yticklabels(labels)
    ta.format(a)
    lab = ("relevance (signed sum)" if signed else "Σ|relevance| per epoch") + (
        " — per-row scale" if norm == "per_channel" else ""
    )
    fig.colorbar(im, ax=a, label=lab, pad=0.01)
    fig.suptitle(
        f"explains: {explained} · own-epoch relevance only (context epochs excluded)",
        fontsize="small",
    )
    return fig, out


# ── Method comparison ───────────────────────────────────────────────────────
def plot_attribution_compare(
    rels: Dict[str, ArrayLike],
    signal: Optional[ArrayLike] = None,
    fs: float = 1.0,
    *,
    normalization: str = "pooled",
    fig: Optional[Union[Figure, SubFigure]] = None,
) -> Tuple[Union[Figure, SubFigure], Dict[str, Axes]]:
    """Several methods' relevance for the same 1-D input, on one time axis.

    ``normalization="pooled"`` shares one signed scale (pooled 99th percentile of
    ``|R|``) — only meaningful when the methods are on comparable scales;
    ``"rank"`` maps each method's ``|R|`` to its percentile rank (0..1), which
    compares *where* methods look, not how much. Each row is labelled with the
    Spearman correlation of its ``|R|`` with the first method's.
    """
    from scipy.stats import spearmanr

    if normalization not in ("pooled", "rank"):
        raise ValueError("normalization must be 'pooled' or 'rank'")
    names = list(rels)
    arrs = [to_numpy(rels[k]).astype(float).reshape(-1) for k in names]
    n = arrs[0].shape[0]
    if any(a.shape[0] != n for a in arrs):
        raise ValueError("all relevance arrays must have the same length")
    if normalization == "rank":
        from scipy.stats import rankdata

        arrs_plot = [rankdata(np.abs(a)) / n for a in arrs]
        nrm, cmap = relevance_norm(False, 1.0)
    else:
        arrs_plot = arrs
        nrm, cmap = relevance_norm(True, robust_vmax(*arrs))
    k = len(names) + (1 if signal is not None else 0)
    fig = new_figure(fig, figsize=(12, 0.6 * k + 1.0))
    axs = np.atleast_1d(fig.subplots(k, 1, sharex=True))
    out: Dict[str, Axes] = {}
    t_end = n / fs
    i0 = 0
    if signal is not None:
        s = to_numpy(signal).astype(float).reshape(-1)
        axs[0].plot(np.arange(s.shape[0]) / fs, s, color="0.45", lw=0.6)
        axs[0].set_yticks([])
        out["signal"] = axs[0]
        i0 = 1
    im = None
    for j, (name, a) in enumerate(zip(names, arrs_plot)):
        ax = axs[i0 + j]
        im = ax.imshow(
            a[None, :],
            aspect="auto",
            extent=(0, t_end, 0, 1),
            norm=nrm,
            cmap=cmap,
            interpolation="nearest",
        )
        rho = (
            1.0
            if j == 0
            else spearmanr(
                np.abs(arrs[0]), np.abs(arrs[j]), nan_policy="omit"
            ).statistic
        )
        ax.set_yticks([0.5])
        ax.set_yticklabels([f"{name}\nρ={rho:.2f}" if j else name])
        out[name] = ax
    axs[-1].set_xlabel("Time (s)")
    fig.colorbar(
        im,
        ax=list(axs),
        label="relevance (pooled scale)"
        if normalization == "pooled"
        else "|relevance| rank",
        pad=0.01,
        fraction=0.03,
    )
    return fig, out
