"""Signal pages (clinical PSG layout) and multitaper spectrograms."""

from __future__ import annotations

import warnings
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
from matplotlib.colors import to_rgba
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
    event_color,
    event_label,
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


def _night_half(sig: Signal, band: Optional[Tuple[float, float]]) -> float:
    """Robust half-height of an autoscaled channel over the whole night.

    99th percentile of ``|x - median|`` on up to 20 evenly spaced 5-min chunks,
    display-filtered like the page. A per-night gain keeps amplitude changes
    visible: an apnea stays flat instead of being rescaled to full height.
    """
    x, fs = sig.data, sig.fs
    n, L = x.shape[0], max(16, int(300 * fs))
    if n <= 20 * L:
        chunks = [x]
    else:
        chunks = [x[i : i + L] for i in np.linspace(0, n - L, 20).astype(int)]
    vals = []
    for c in chunks:
        c = np.asarray(c, dtype=float)
        if band is not None:
            c = _display_filter(c, fs, band)
        ok = np.isfinite(c)
        if ok.any():
            vals.append(np.abs(c[ok] - np.median(c[ok])))
    if not vals:
        return 1.0
    half = float(np.percentile(np.concatenate(vals), 99))
    return half if np.isfinite(half) and half > 0 else 1.0


def _row_scale(
    sig: Signal,
    population: str,
    scale: Optional[Dict[str, float]],
    filtered: bool,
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
    band = DISPLAY_FILTERS.get(sig.modality) if filtered else None
    half = _night_half(sig, band)
    return half, f"{half:.3g} {sig.unit if sig.physical and sig.unit else 'a.u.'}"


def _time_formatter(ax: Axes, xaxis: str, epoch_sec: float, start_time, span: float):
    """Tick labels for a page drawn in seconds: hours, epochs, seconds or clock."""
    import datetime as _dt

    from matplotlib.ticker import FuncFormatter, MultipleLocator

    ta = TimeAxis(xaxis, epoch_sec, start_time)  # validates xaxis / start_time
    ax.set_xlabel(ta.label)
    if xaxis == "seconds":
        return
    if xaxis == "epochs":
        if span / epoch_sec <= 40:
            ax.xaxis.set_major_locator(MultipleLocator(epoch_sec))
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v / epoch_sec + 1:g}")
        )
    elif xaxis == "hours":
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 3600:.3g}"))
    else:  # clock
        fmt = "%H:%M:%S" if span <= 600 else "%H:%M"
        ax.xaxis.set_major_formatter(
            FuncFormatter(
                lambda v, _: (start_time + _dt.timedelta(seconds=float(v))).strftime(
                    fmt
                )
            )
        )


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
    stage_labels: bool = True,
    calibration: bool = True,
    xaxis: str = "seconds",
    start_time=None,
    max_points: int = 4000,
    figsize: Optional[Tuple[float, float]] = None,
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
        events: shade scored events on every row of the modality they are
            scored on, coloured by concept (respiratory) or family.
        highlight: ``(start, stop)`` seconds to frame (e.g. the target epoch).
        stage_labels: write the epoch number and its stage above each epoch.
        calibration: draw a calibration bar (half a row height) per row.
        xaxis: tick labels in ``"seconds"`` (default), ``"epochs"``,
            ``"hours"`` or ``"clock"`` (needs ``start_time`` or
            ``night.start_time``). The data coordinate stays seconds from
            recording start, so ``start``/``highlight`` keep their meaning.
        figsize: figure size in inches; default 12 wide, 0.7 per row.

    Epoch numbering: API arguments (``plot_epoch(epoch=...)``, label arrays)
    are 0-based; on-screen epoch numbers are 1-based, as in clinical viewers.

    Rows show a calibration bar and its value (half a row height) instead of
    tick labels. Channels with no fixed sensitivity (respiration, PPG,
    non-physical units) use one gain for the whole night, so amplitude changes
    such as apneas stay visible; non-physical units are labelled "a.u.".
    SpO2 uses the fixed range ``SPO2_RANGE``; values below it are clipped
    and the minimum is written on the row. Missing channels are drawn as an
    empty labelled row.

    Returns:
        ``(fig, {"signals": ax})``.
    """
    if isinstance(duration, str):
        duration = WINDOW_PRESETS[duration]
    population = population or night.population
    start_time = start_time if start_time is not None else night.start_time
    sigs = sort_channels(night.signals, channels)
    if not sigs:
        raise ValueError("night has no time-domain signals to draw")
    fig = new_figure(fig, figsize=(12, 0.7 * len(sigs) + 1.2), explicit=figsize)
    ax = fig.add_subplot()
    stop = start + float(duration)
    n_rows = len(sigs)
    flipped = []
    ytr = ax.get_yaxis_transform()  # x in axes fraction, y in data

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
        do_filter = filters and not sig.prefiltered
        if do_filter:
            seg = _display_filter(seg, sig.fs, DISPLAY_FILTERS.get(sig.modality))
        i0 = int(round((start * sig.fs))) - a
        i1 = i0 + int(round(duration * sig.fs))
        seg = seg[max(i0, 0) : max(i1, 0)]
        t0 = (a + max(i0, 0)) / sig.fs
        half, bar = _row_scale(sig, population, scale, do_filter)
        if half is None:  # SpO2 fixed range
            lo, hi = SPO2_RANGE
            yv = y0 - 0.45 + 0.9 * (np.clip(seg, lo, hi) - lo) / (hi - lo)
            fin = seg[np.isfinite(seg)]
            if fin.size and fin.min() < lo:
                ax.text(
                    start + 0.005 * duration,
                    y0 - 0.43,
                    f"clipped, min {fin.min():.0f} %",
                    color="#B2182B",
                    fontsize="x-small",
                    va="bottom",
                )
        else:
            centre = np.nanmedian(seg) if np.isfinite(seg).any() else 0.0
            sign = -1.0 if (negative_up and sig.modality in NEGATIVE_UP) else 1.0
            if sign < 0:
                flipped.append(sig.name)
            yv = y0 + sign * 0.5 * (seg - centre) / half
            yv = np.clip(yv, y0 - 0.95, y0 + 0.95)
        if yv.size:
            idx, lo_, hi_ = minmax_envelope(yv, max_points)
            tt = t0 + idx / sig.fs
            if lo_ is hi_:
                ax.plot(tt, lo_, color="k", lw=0.5, rasterized=True)
            else:
                ax.fill_between(tt, lo_, hi_, color="k", lw=0.5, rasterized=True)
        if calibration and half is not None:
            ax.plot(
                [1.006, 1.006],
                [y0, y0 + 0.5],
                transform=ytr,
                color="0.2",
                lw=1.2,
                clip_on=False,
            )
        ax.text(
            1.012,
            y0 + (0.25 if half is not None else 0.0),
            bar,
            transform=ytr,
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
        names, _ = stage_scheme(night.n_classes)
    for e in range(e_first, e_last + 1):
        ax.axvline(e * es, color="0.6", lw=0.8, zorder=0)
        if stage_labels and e < e_last and duration / es <= 20:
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
        rows: Dict[str, list] = {}
        for i, s in enumerate(sigs):
            rows.setdefault(s.modality, []).append(n_rows - 1 - i)
        handles = {}
        for ev in night.events:
            o, d = float(ev["onset_sec"]), max(float(ev["duration_sec"]), 0.0)
            if o + d < start or o > stop:
                continue
            mod = EVENT_STYLE.get(ev.get("type"), ("EEG", ""))[0]
            ys = rows.get(mod, [])  # every row of the modality it is scored on
            if not ys:
                continue
            col, lab = event_color(ev), event_label(ev)
            for y in ys:
                if d > 0:
                    h = ax.fill_between(
                        [max(o, start), min(o + d, stop)],
                        y - 0.48,
                        y + 0.48,
                        facecolor=to_rgba(col, 0.22),
                        edgecolor=col,
                        lw=0.6,
                        zorder=1,
                    )
                else:  # point event
                    (h,) = ax.plot([o, o], [y - 0.48, y + 0.48], color=col, lw=1.2)
                handles.setdefault(lab, h)
        if handles:
            ax.legend(
                list(handles.values()),
                list(handles.keys()),
                loc="lower left",
                bbox_to_anchor=(0.0, 1.0),
                fontsize="x-small",
                frameon=False,
                ncols=min(len(handles), 6),
                borderaxespad=0.1,
            )

    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([s.name for s in sigs][::-1])
    ax.set_ylim(-0.6, n_rows - 0.2)
    ax.set_xlim(start, stop)
    _time_formatter(ax, xaxis, es, start_time, float(duration))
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
    max_nan_frac: float = 0.5,
    trailing: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Multitaper PSD per window (DPSS tapers, Prerau et al. 2017 defaults for sleep).

    Returns ``(t_centres_sec, freqs, psd)`` with ``psd`` of shape ``(n_freq, n_win)``
    in ``unit²/Hz``. Windows with more than ``max_nan_frac`` NaN samples are NaN
    (missing data, not zero power); fewer NaNs are zero-filled after removing
    the window mean. ``trailing=True`` adds a last window ending at the final
    sample when the signal is not a whole number of steps (off by default so
    windows stay aligned with epochs).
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
    if trailing and starts[-1] + nw < x.shape[0]:
        starts = np.append(starts, x.shape[0] - nw)
    psd = np.empty((int(keep.sum()), starts.shape[0]))
    for j0 in range(0, starts.shape[0], 64):  # batch windows to bound memory
        st = starts[j0 : j0 + 64]
        win = np.stack([x[s : s + nw] for s in st])
        bad = np.isnan(win).mean(axis=1) > max_nan_frac
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            win = np.nan_to_num(win - np.nanmean(win, axis=1, keepdims=True))
        spec = np.fft.rfft(win[:, None, :] * tapers[None], axis=-1)
        p = (np.abs(spec) ** 2).mean(axis=1) / fs
        p[:, 1:-1] *= 2.0
        p[bad] = np.nan
        psd[:, j0 : j0 + 64] = p[:, keep].T
    return (starts + nw / 2.0) / fs, freqs[keep], psd


def _to_db(psd: np.ndarray) -> np.ndarray:
    """``10·log10`` with zero / negative power as NaN (flat line = no data)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10.0 * np.log10(psd)
    db[~np.isfinite(db)] = np.nan
    return db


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
    clim: Optional[Tuple[float, float]] = None,
    clim_percentiles: Tuple[float, float] = (5.0, 95.0),
    max_columns: int = 2000,
    xaxis: str = "hours",
    start_time=None,
    epoch_sec: float = 30.0,
    cmap: str = "Spectral_r",
    colorbar: bool = True,
) -> Axes:
    """Multitaper spectrogram in dB (``10·log10(unit²/Hz)``), robust colour limits.

    ``signal`` is a 1-D array with ``fs``, or a :class:`Signal`. The image
    spans the whole recording (first window edge at 0, last at the final
    sample); windows with missing data are left blank. ``clim`` fixes the
    colour limits in dB (use it to compare nights); otherwise they are the
    ``clim_percentiles`` of the finite values. For finer time resolution use
    ``win_sec=30, step_sec=5``.
    """
    if isinstance(signal, Signal):
        fs, unit, data = signal.fs, unit or signal.unit, signal.data
    else:
        data = signal
        if fs is None:
            raise ValueError("fs is required for a raw array")
    n_samples = to_numpy(data).reshape(-1).shape[0]
    t, f, psd = multitaper_spectrogram(
        data,
        fs,
        win_sec=win_sec,
        step_sec=step_sec,
        bandwidth=bandwidth,
        fmax=fmax,
        trailing=True,
    )
    db, factor = decimate_columns(_to_db(psd), max_columns)
    tc, _ = decimate_columns(t[None, :], max_columns)
    tc = tc[0]
    edges = np.concatenate([[0.0], (tc[:-1] + tc[1:]) / 2.0, [n_samples / fs]])
    df = f[1] - f[0] if f.shape[0] > 1 else 1.0
    f_edges = np.concatenate([f - df / 2.0, [f[-1] + df / 2.0]])
    f_edges[0] = max(f_edges[0], 0.0)
    ta = TimeAxis(xaxis, epoch_sec, start_time)
    ax = new_axes(ax)
    if clim is None:
        fin = db[np.isfinite(db)]
        clim = tuple(np.percentile(fin, clim_percentiles)) if fin.size else (0, 1)
    im = ax.pcolormesh(
        ta.x(edges),
        f_edges,
        db,
        vmin=clim[0],
        vmax=clim[1],
        cmap=cmap,
        shading="flat",
        rasterized=True,
    )
    ax.set_ylim(f_edges[0], f_edges[-1])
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
