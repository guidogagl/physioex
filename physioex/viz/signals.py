"""Signal pages (clinical PSG layout) and multitaper spectrograms."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure
from scipy.signal import butter, sosfiltfilt
from scipy.signal.windows import dpss

from ._common import (
    ArrayLike,
    Night,
    Signal,
    TimeAxis,
    decimate_columns,
    minmax_envelope,
    new_axes,
    new_figure,
    sort_channels,
    stage_scheme,
    to_numpy,
    unit_factor_to_uv,
)
from ._constants import (
    DISPLAY_FILTERS,
    EVENT_STYLE,
    NEGATIVE_UP,
    SENSITIVITY_UV,
    SPO2_RANGE,
    STAGE_COLORS,
    UNSCORED_COLOR,
    WINDOW_PRESETS,
)


# ── Display filtering ───────────────────────────────────────────────────────
def _display_filter(
    x: np.ndarray, fs: float, band: Optional[Tuple[float, float]]
) -> np.ndarray:
    """Zero-phase 2nd-order Butterworth band-pass; high edge clipped below Nyquist."""
    if band is None or x.size < 16:
        return x
    lo, hi = band
    nyq = fs / 2.0
    hi = min(hi, 0.45 * fs)
    if lo <= 0 and hi >= nyq:
        return x
    if lo <= 0:
        sos = butter(2, hi, btype="lowpass", fs=fs, output="sos")
    elif hi <= lo:
        sos = butter(2, lo, btype="highpass", fs=fs, output="sos")
    else:
        sos = butter(2, [lo, hi], btype="bandpass", fs=fs, output="sos")
    finite = np.isfinite(x)
    y = np.where(finite, x, 0.0)
    try:
        y = sosfiltfilt(sos, y)
    except ValueError:  # window shorter than the filter padding
        return x
    return np.where(finite, y, np.nan)


def _row_scale(
    sig: Signal, seg: np.ndarray, population: str, scale: Optional[Dict[str, float]]
):
    """Return ``(half_height_in_signal_units, bar_label)`` for one channel row."""
    if sig.modality == "SPO2" and sig.physical:
        return None, f"{SPO2_RANGE[0]:g}–{SPO2_RANGE[1]:g} %"
    if scale and sig.modality in scale:
        half_uv = float(scale[sig.modality])
    else:
        sens = SENSITIVITY_UV.get(sig.modality, (None, None))
        half_uv = sens[1] if population == "pediatric" else sens[0]
    f = unit_factor_to_uv(sig.unit) if sig.physical else None
    if half_uv is not None and f is not None:
        return half_uv / f, (
            f"{half_uv / 1000:g} mV" if half_uv >= 1000 else f"{half_uv:g} µV"
        )
    with np.errstate(all="ignore"):
        half = (
            np.nanpercentile(np.abs(seg - np.nanmedian(seg)), 99)
            if np.isfinite(seg).any()
            else 1.0
        )
    half = float(half) if half and np.isfinite(half) else 1.0
    return half, f"{half:.3g} {sig.unit if sig.physical and sig.unit else 'a.u.'}"


def plot_signals(
    night: Night,
    start: float = 0.0,
    duration: Union[float, str] = 30.0,
    *,
    channels: Optional[Sequence[str]] = None,
    population: Optional[str] = None,
    filters: bool = True,
    negative_up: bool = True,
    scale: Optional[Dict[str, float]] = None,
    events: bool = True,
    highlight: Optional[Tuple[float, float]] = None,
    max_points: int = 4000,
    fig: Optional[Union[Figure, SubFigure]] = None,
) -> Tuple[Union[Figure, SubFigure], Dict[str, Axes]]:
    """Clinical page: stacked channels over a window of the night.

    Args:
        night: a :class:`~physioex.viz._common.Night` (see ``night_from_item``).
        start: window start, seconds from recording start.
        duration: window length in seconds, or a preset name
            (``"staging"`` 30 s, ``"arousal"`` 3 min, ``"respiratory"`` 5 min).
        channels: channel names to show, in order; default = all, sorted by
            modality (EEG F/C/O, EOG, EMG, ECG, leg, airflow/effort, SpO2).
        population: ``"adult"`` or ``"pediatric"`` sensitivity preset; default
            from the subject's age in ``night.meta``.
        filters: apply display band-pass filters (zero-phase, computed on the
            window plus padding); skipped for channels already filtered by the
            pipeline.
        negative_up: draw EEG/EOG negative-up (clinical convention).
        scale: override row half-height per modality, in µV.
        highlight: ``(start, stop)`` seconds to frame (e.g. the target epoch).

    Rows show a calibration label (the value of half a row height) instead of
    tick labels. Channels whose unit is not physical (normalised pipeline
    output) are autoscaled and labelled "a.u.". Missing channels are drawn as
    an empty labelled row.

    Returns:
        ``(fig, {"signals": ax})``.
    """
    if isinstance(duration, str):
        duration = WINDOW_PRESETS[duration]
    population = population or night.population
    sigs = sort_channels(night.signals, channels)
    if not sigs:
        raise ValueError("night has no time-domain signals to draw")
    fig = new_figure(fig, figsize=(12, 0.7 * len(sigs) + 1.2))
    ax = fig.add_subplot()
    stop = start + float(duration)
    n_rows = len(sigs)
    flipped = []

    for row, sig in enumerate(sigs):
        y0 = n_rows - 1 - row
        if not sig.available:
            ax.axhspan(
                y0 - 0.45,
                y0 + 0.45,
                facecolor="none",
                edgecolor=UNSCORED_COLOR,
                hatch="///",
                lw=0,
            )
            ax.text(
                start + duration / 2,
                y0,
                "missing",
                ha="center",
                va="center",
                color="0.4",
                fontsize="small",
            )
            continue
        pad = 10.0 if filters else 0.0
        a = max(0, int(np.floor((start - pad) * sig.fs)))
        b = min(sig.data.shape[0], int(np.ceil((stop + pad) * sig.fs)))
        seg = sig.data[a:b].astype(float)
        if filters and not sig.prefiltered:
            seg = _display_filter(seg, sig.fs, DISPLAY_FILTERS.get(sig.modality))
        i0 = int(round((start * sig.fs))) - a
        i1 = i0 + int(round(duration * sig.fs))
        seg = seg[max(i0, 0) : max(i1, 0)]
        t0 = (a + max(i0, 0)) / sig.fs
        half, bar = _row_scale(sig, seg, population, scale)
        if half is None:  # SpO2 fixed range
            lo, hi = SPO2_RANGE
            yv = y0 - 0.45 + 0.9 * (np.clip(seg, lo, hi) - lo) / (hi - lo)
        else:
            centre = np.nanmedian(seg) if np.isfinite(seg).any() else 0.0
            sign = -1.0 if (negative_up and sig.modality in NEGATIVE_UP) else 1.0
            if sign < 0:
                flipped.append(sig.name)
            yv = y0 + sign * 0.5 * (seg - centre) / half
            yv = np.clip(yv, y0 - 0.95, y0 + 0.95)
        idx, lo_, hi_ = minmax_envelope(yv, max_points)
        tt = t0 + idx / sig.fs
        if lo_ is hi_:
            ax.plot(tt, lo_, color="k", lw=0.5, rasterized=True)
        else:
            ax.fill_between(tt, lo_, hi_, color="k", lw=0.5, rasterized=True)
        ax.text(
            1.002,
            (y0 + 0.5) / n_rows,
            bar,
            transform=ax.transAxes,
            fontsize="x-small",
            va="center",
            color="0.3",
        )

    # epoch grid, 1-s grid and stage labels
    es = night.epoch_sec
    e_first, e_last = int(np.floor(start / es)), int(np.ceil(stop / es))
    if duration <= 120:
        for s in np.arange(np.ceil(start), stop + 1e-9, 1.0):
            ax.axvline(s, color="0.92", lw=0.5, zorder=0)
    names = None
    if night.labels is not None:
        names, _ = stage_scheme(5 if night.labels.max(initial=0) >= 4 else 4)
    for e in range(e_first, e_last + 1):
        ax.axvline(e * es, color="0.6", lw=0.8, zorder=0)
        if e < e_last and duration / es <= 20:
            lab = f"{e + 1}"
            if names is not None and 0 <= e < night.labels.shape[0]:
                code = int(night.labels[e])
                lab += f" {names[code]}" if code >= 0 else " ?"
            ax.text(
                max(e * es, start) + 0.3,
                n_rows - 0.45,
                lab,
                fontsize="x-small",
                va="bottom",
            )

    if highlight is not None:
        ax.axvspan(*highlight, facecolor="none", edgecolor="tab:red", lw=1.5, zorder=4)

    if events and night.events:
        rows = {s.modality: n_rows - 1 - i for i, s in reversed(list(enumerate(sigs)))}
        drawn = set()
        for ev in night.events:
            o, d = float(ev["onset_sec"]), float(ev["duration_sec"])
            if o + d < start or o > stop:
                continue
            mod, col = EVENT_STYLE.get(ev.get("type"), ("EEG", "#999999"))
            y = rows.get(mod)  # only on the channel the event is scored on
            if y is None:
                continue
            lab = ev.get("type") if ev.get("type") not in drawn else None
            drawn.add(ev.get("type"))
            ax.fill_between(
                [max(o, start), min(o + max(d, 0.5), stop)],
                y - 0.48,
                y + 0.48,
                color=col,
                alpha=0.25,
                lw=0,
                label=lab,
            )
        if drawn:
            ax.legend(
                loc="lower left",
                bbox_to_anchor=(0.0, 1.0),
                fontsize="x-small",
                frameon=False,
                ncols=len(drawn),
                borderaxespad=0.1,
            )

    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([s.name for s in sigs][::-1])
    ax.set_ylim(-0.6, n_rows - 0.2)
    ax.set_xlim(start, stop)
    ax.set_xlabel("Time (s)")
    note = f"{population} sensitivity"
    if flipped:
        note += "; EEG/EOG negative up"
    if filters:
        note += "; display filters on"
    ax.set_title(note, loc="right", fontsize="x-small", color="0.4")
    return fig, {"signals": ax}


def plot_epoch(
    night: Night, epoch: int, context: int = 0, **kwargs
) -> Tuple[Union[Figure, SubFigure], Dict[str, Axes]]:
    """30-s page of ``epoch`` (0-based) with ``context`` epochs on each side, target framed."""
    es = night.epoch_sec
    start = max(0, epoch - context) * es
    stop = (epoch + context + 1) * es
    kwargs.setdefault("highlight", (epoch * es, (epoch + 1) * es) if context else None)
    return plot_signals(night, start=start, duration=stop - start, **kwargs)


# ── Spectrogram ─────────────────────────────────────────────────────────────
def multitaper_spectrogram(
    x: ArrayLike,
    fs: float,
    *,
    win_sec: float = 30.0,
    step_sec: float = 30.0,
    bandwidth: float = 1.0,
    fmax: Optional[float] = 30.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Multitaper PSD per window (DPSS tapers, Prerau et al. 2017 defaults for sleep).

    Returns ``(t_centres_sec, freqs, psd)`` with ``psd`` of shape ``(n_freq, n_win)``
    in ``unit²/Hz``. NaN samples are zero-filled inside a window.
    """
    x = to_numpy(x).astype(float).reshape(-1)
    nw = int(round(win_sec * fs))
    ns = max(1, int(round(step_sec * fs)))
    if x.shape[0] < nw:
        raise ValueError(
            f"signal shorter than one window ({x.shape[0]} < {nw} samples)"
        )
    tw = win_sec * bandwidth / 2.0
    k = max(1, int(2 * tw) - 1)
    tapers = dpss(nw, tw, Kmax=k)  # (k, nw)
    freqs = np.fft.rfftfreq(nw, 1.0 / fs)
    keep = freqs <= fmax if fmax is not None else np.ones_like(freqs, bool)
    starts = np.arange(0, x.shape[0] - nw + 1, ns)
    psd = np.empty((int(keep.sum()), starts.shape[0]))
    for j0 in range(0, starts.shape[0], 64):  # batch windows to bound memory
        st = starts[j0 : j0 + 64]
        win = np.stack([x[s : s + nw] for s in st])
        win = np.nan_to_num(win - np.nanmean(win, axis=1, keepdims=True))
        spec = np.fft.rfft(win[:, None, :] * tapers[None], axis=-1)
        p = (np.abs(spec) ** 2).mean(axis=1) / fs
        p[:, 1:-1] *= 2.0
        psd[:, j0 : j0 + 64] = p[:, keep].T
    return (starts + nw / 2.0) / fs, freqs[keep], psd


def plot_spectrogram(
    signal: Union[Signal, ArrayLike],
    fs: Optional[float] = None,
    ax: Optional[Axes] = None,
    *,
    unit: Optional[str] = None,
    win_sec: float = 30.0,
    step_sec: float = 30.0,
    bandwidth: float = 1.0,
    fmax: float = 30.0,
    clim_percentiles: Tuple[float, float] = (5.0, 95.0),
    max_columns: int = 2000,
    xaxis: str = "hours",
    start_time=None,
    epoch_sec: float = 30.0,
    cmap: str = "Spectral_r",
    colorbar: bool = True,
) -> Axes:
    """Multitaper spectrogram in dB (``10·log10(unit²/Hz)``), robust colour limits.

    ``signal`` is a 1-D array with ``fs``, or a :class:`Signal`.
    """
    if isinstance(signal, Signal):
        fs, unit, data = signal.fs, unit or signal.unit, signal.data
    else:
        data = signal
        if fs is None:
            raise ValueError("fs is required for a raw array")
    t, f, psd = multitaper_spectrogram(
        data, fs, win_sec=win_sec, step_sec=step_sec, bandwidth=bandwidth, fmax=fmax
    )
    db = 10.0 * np.log10(np.maximum(psd, 1e-30))
    db, factor = decimate_columns(db, max_columns)
    ta = TimeAxis(xaxis, epoch_sec, start_time)
    half = step_sec * factor / 2.0
    tc = t[: db.shape[1] * factor : factor] + (factor - 1) * step_sec / 2.0
    ax = new_axes(ax)
    vmin, vmax = np.nanpercentile(db, clim_percentiles)
    im = ax.imshow(
        db,
        aspect="auto",
        origin="lower",
        extent=(ta.x(tc[0] - half), ta.x(tc[-1] + half), f[0], f[-1]),
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        interpolation="nearest",
        rasterized=True,
    )
    ax.set_ylabel("Frequency (Hz)")
    if colorbar:
        u = unit if unit else "a.u."
        ax.figure.colorbar(im, ax=ax, label=f"dB ({u}²/Hz)", pad=0.01)
    ta.format(ax)
    return ax


def plot_image(
    img,
    ax: Optional[Axes] = None,
    *,
    epoch_sec: float = 30.0,
    xaxis: str = "hours",
    start_time=None,
    colorbar: bool = True,
) -> Axes:
    """Draw a spectrogram-pipeline :class:`Image` ``(L, T, F)`` over the night (a.u.)."""
    data = img.data  # (L, T, F)
    n, tt, ff = data.shape
    flat = data.reshape(n * tt, ff).T  # (F, L*T)
    flat, factor = decimate_columns(flat, 2000)
    ta = TimeAxis(xaxis, epoch_sec, start_time)
    ax = new_axes(ax)
    y1 = img.freqs[-1] if img.freqs is not None else ff - 1
    y0 = img.freqs[0] if img.freqs is not None else 0
    vmin, vmax = np.nanpercentile(flat, (5, 95))
    im = ax.imshow(
        flat,
        aspect="auto",
        origin="lower",
        extent=(ta.x(0), ta.x(n * epoch_sec), y0, y1),
        vmin=vmin,
        vmax=vmax,
        cmap="Spectral_r",
        interpolation="nearest",
        rasterized=True,
    )
    ax.set_ylabel("Frequency (Hz)" if img.freqs is not None else "Frequency bin")
    if colorbar:
        ax.figure.colorbar(im, ax=ax, label="pipeline output (a.u.)", pad=0.01)
    ta.format(ax)
    return ax
