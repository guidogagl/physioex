"""Clean cardiorespiratory channels (ECG, PPG, THX, ABD) for the cache v2 ``clean`` profile.

Spec: ``docs/CACHE_V2_SPEC.md`` §5.4 (channel contract), §5.5 (flat / absent rule), §5.2 (order).

Everything here is label-free and runs on the whole night at the native sampling rate:

1. ``NaN -> 0``;
2. per modality filter, all zero phase, none of them a low-pass, polarity unchanged:

   * ECG: mains notch (:func:`~physioex.data.cleaning.emg.notch_mains`) + high-pass 0.5 Hz
     (baseline wander);
   * PPG, THX, ABD: high-pass 0.05 Hz (drift only);

3. samples outside the night window ``window_s`` are set to exactly 0 (as the
   :class:`~physioex.data.cleaning.night.NightCleaner` does), so that the zero-skipping
   statistics of :class:`~physioex.data.steps.normalize.RobustScale` see the same basis as the
   brain channels;
4. per-night :class:`~physioex.data.steps.normalize.RobustScale` with a per-modality clip
   (:data:`CARDIORESP_CLIP`, calibrated on MESA / SHHS-1 / CCSHS / WSC so that the saturated
   fraction inside the window is at most 1e-4).

The hook (:func:`cardioresp_clean_outputs`) returns the **full-length** night, already scaled; outside the window it holds one constant
(the scaled value of the zeros, ``-median / s``, as in v1). The v2 writer casts it to float16 and
slices it to the window (§5.2). It must not be scaled again.

Runtime adapters to model inputs (e.g. wav2sleep) live in ``physioex.data.cache_v2.adapters``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

from physioex.data.cleaning.emg import notch_mains

#: Stored channel name -> raw channel request resolved by the dataset (as in ``wav2sleep_preset``).
CARDIORESP_REQUESTS: Dict[str, str] = {
    "ECG": "ECG",
    "PPG": "PPG",
    "THX": "THX",
    "ABD": "ABD",
}

#: Zero-phase high-pass cut-off (Hz) per channel.
HIGHPASS_HZ: Dict[str, float] = {"ECG": 0.5, "PPG": 0.05, "THX": 0.05, "ABD": 0.05}

#: RobustScale clip per channel (T3 calibration, see docs/CACHE_V2_SPEC.md §5.4).
#: Smallest clip in {20, 50, 100, 200, 500, 1000} with pooled saturated fraction <= 1e-4 inside the
#: window over 60 nights each of MESA, SHHS-1, CCSHS, WSC (PPG: MESA, CCSHS). ECG R peaks reach
#: 100-200 robust sd, which is why ECG needs 200.
CARDIORESP_CLIP: Dict[str, float] = {
    "ECG": 200.0,
    "PPG": 50.0,
    "THX": 100.0,
    "ABD": 200.0,
}

#: §5.5: a whole-night std or an in-window epoch std below this is "flat".
FLAT_STD = 1e-3
#: §5.5: absent when more than this fraction of the in-window epochs is flat.
FLAT_EPOCH_FRAC = 0.20

_HP_ORDER = 2  # Butterworth order before filtfilt (effective order 4, zero phase)


def recipe_spec() -> Dict[str, object]:
    """Recipe of the clean cardiorespiratory channels, stored in the v2 index provenance.

    Any change here (filters, clip, order) makes an existing v2 cache stale for these channels.
    """
    return {
        "name": "cardioresp-v1",
        "highpass_hz": dict(HIGHPASS_HZ),
        "highpass_order": _HP_ORDER,
        "ecg_notch": "mains",
        "clip": dict(CARDIORESP_CLIP),
        "outside_window": "zero-before-scale",
        "scale": "RobustScale-per-night",
    }


def signal_quantum(x: np.ndarray) -> Optional[float]:
    """Quantisation step of a recorded signal: the median gap between its distinct values.

    EDF stores integers, so the distinct physical values sit on a grid of one recorder step. The
    median gap is that step for any signal that visits neighbouring levels (tails with wider gaps
    are rare). None when the signal has fewer than two distinct values.
    """
    v = np.unique(np.asarray(x, dtype=np.float64)[np.isfinite(x)])
    if v.size < 2:
        return None
    d = np.diff(v)
    d = d[d > 1e-9 * max(float(np.abs(v).max()), 1.0)]
    return float(np.median(d)) if d.size else None


def header_quantum(dataset, spec, resolved) -> Optional[float]:
    """Recorder step of a resolved channel from its EDF header, in ``read_channel`` units (µV for voltages).

    One step is ``(physical_max - physical_min) / (digital_max - digital_min)``, scaled to µV like
    the samples. For a differential pair the finer of the two steps. None when the header cannot
    be read or the ranges are degenerate (the caller falls back to :func:`signal_quantum`).
    """
    from physioex.data.readers.edf import _unit_scale_to_uv

    indices = getattr(resolved, "_indices", ()) or ()
    if not indices:
        return None
    try:
        with dataset._open_edf(spec) as f:
            steps = []
            for i in indices:
                dr = float(f.getDigitalMaximum(i)) - float(f.getDigitalMinimum(i))
                pr = float(f.getPhysicalMaximum(i)) - float(f.getPhysicalMinimum(i))
                if dr == 0 or pr == 0:
                    return None
                steps.append(
                    abs(pr / dr) * _unit_scale_to_uv(f.getPhysicalDimension(i))
                )
    except Exception:  # noqa: BLE001
        return None
    return float(min(steps)) if steps else None


#: Content gate (§5.5): a belt whose breathing band (0.1-0.5 Hz) holds less than this share of the
#: power is flat; a PPG whose pulse peak (0.7-2.5 Hz) stands less than this many times above the
#: median power of 0.5-3 Hz is flat. Measured on probed nights: live belts >= 0.285, dead <= 0.17;
#: live PPG >= 5.9, dead about 1.1. The gate needs at least ``CONTENT_MIN_S`` of window.
CONTENT_RESP_SHARE = 0.2
CONTENT_PULSE_PROM = 2.0
CONTENT_MIN_S = 600.0


def breathing_share(x: np.ndarray, fs: float) -> float:
    """Share of the power in 0.1-0.5 Hz (between 0.02 Hz and Nyquist), Welch with 120-s segments."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    f, p = welch(x, fs=fs, nperseg=min(len(x), int(fs * 120)))
    tot = p[(f > 0.02) & (f < fs / 2)].sum()
    return float(p[(f >= 0.1) & (f <= 0.5)].sum() / tot) if tot > 0 else 0.0


def pulse_prominence(x: np.ndarray, fs: float) -> float:
    """Peak power in 0.7-2.5 Hz over the median power in 0.5-3 Hz of the 0.5-5 Hz band-passed signal."""
    x = np.asarray(x, dtype=np.float64)
    sos = butter(4, [0.5, min(5.0, fs / 2 - 0.5)], btype="band", fs=fs, output="sos")
    st = max(1, int(fs // 20))
    y = sosfiltfilt(sos, x)[::st]
    fe = fs / st
    f, p = welch(y - y.mean(), fs=fe, nperseg=min(len(y), int(fe * 60)))
    ref = np.median(p[(f >= 0.5) & (f <= 3.0)])
    return float(p[(f >= 0.7) & (f <= 2.5)].max() / ref) if ref > 0 else 0.0


def content_flat(channel: str, x: np.ndarray, fs: float) -> Optional[str]:
    """Absent reason when a belt or PPG window carries no breathing / pulse, else None."""
    if channel not in ("THX", "ABD", "PPG") or len(x) < CONTENT_MIN_S * fs:
        return None
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    if channel == "PPG":
        v = pulse_prominence(x, fs)
        return f"flat_content=pulse{v:.2f}" if v < CONTENT_PULSE_PROM else None
    v = breathing_share(x, fs)
    return f"flat_content=resp{v:.3f}" if v < CONTENT_RESP_SHARE else None


def highpass(
    x: np.ndarray, fs: float, cutoff: float, order: int = _HP_ORDER
) -> np.ndarray:
    """Zero-phase Butterworth high-pass (``sosfiltfilt``); no-op when the cut-off is not below Nyquist."""
    x = np.asarray(x, dtype=np.float64)
    if cutoff <= 0 or cutoff >= fs / 2 or len(x) < 3 * (2 * order + 1):
        return x
    sos = butter(order, cutoff, btype="highpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def filter_channel(
    x: np.ndarray, fs: float, channel: str, mains: float = 50.0
) -> np.ndarray:
    """NaN -> 0 and the §5.4 filter of ``channel`` (ECG, PPG, THX, ABD), whole night, native fs."""
    if channel not in HIGHPASS_HZ:
        raise ValueError(f"unknown cardiorespiratory channel {channel!r}")
    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if channel == "ECG" and mains:
        x = notch_mains(x, fs, mains)
    return highpass(x, fs, HIGHPASS_HZ[channel])


def window_bounds(
    n: int, fs: float, window: Optional[Tuple[float, float]]
) -> Tuple[int, int]:
    """Sample range ``[a, b)`` of the window, rounded as the NightCleaner rounds it."""
    if window is None:
        return 0, n
    a = int(round(max(0.0, float(window[0])) * fs))
    b = int(round(float(window[1]) * fs))
    return min(max(a, 0), n), min(max(b, 0), n)


def zero_outside(
    x: np.ndarray, fs: float, window: Optional[Tuple[float, float]]
) -> np.ndarray:
    """Copy of ``x`` with exactly 0 outside ``window`` (seconds from the recording start)."""
    y = np.array(x, dtype=np.float64, copy=True)
    a, b = window_bounds(len(y), fs, window)
    y[:a] = 0.0
    y[b:] = 0.0
    return y


def robust_scale(x: np.ndarray, clip: float, eps: float = 1e-6) -> np.ndarray:
    """``RobustScale(clip)`` of ``steps/normalize.py`` applied to one array (same statistics)."""
    from physioex.data.steps.normalize import RobustScale

    return RobustScale(clip=clip, eps=eps).compile(1.0).apply(x)


def is_absent(
    x: np.ndarray,
    fs: float,
    window: Optional[Tuple[float, float]] = None,
    epoch_sec: float = 30.0,
    flat_std: float = FLAT_STD,
    flat_epoch_frac: float = FLAT_EPOCH_FRAC,
) -> Tuple[bool, str]:
    """§5.5 flat / absent rule on the signal before scaling (diagnostics and clip calibration only).

    The cache writer does not call this: the authoritative rule at build time is
    :func:`physioex.data.cache_v2.writer.flat_check`, applied to ``ChannelSignal.unscaled``. Both use
    the same thresholds; this one takes the window in seconds instead of epochs.

    Absent when the whole-night std is below ``flat_std`` (PPGSleep rule) or more than
    ``flat_epoch_frac`` of the epochs inside ``window`` have a std below ``flat_std`` (clinical
    ``flat_epoch_frac``). Returns ``(absent, reason)``; the reason is written in the v2 subject
    entry (``"absent": {"ECG": "flat_frac=0.63"}``) and is ``""`` when the channel is kept.

    The threshold is in the unit of ``x``: :func:`cardioresp_clean_outputs` passes the signal in
    the wav2sleep physical scale (ECG in mV, PPG / belts mapped to [-1, 1] from the header range).
    """
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    if len(x) == 0:
        return True, "empty"
    sd = float(np.std(x))
    if sd < flat_std:
        return True, f"flat_std={sd:.3g}"
    a, b = window_bounds(len(x), fs, window)
    spe = int(round(epoch_sec * fs))
    n_ep = (b - a) // spe if spe > 0 else 0
    if n_ep == 0:
        return True, "empty_window"
    ep = x[a : a + n_ep * spe].reshape(n_ep, spe)
    frac = float(np.mean(ep.std(axis=1) < flat_std))
    if frac > flat_epoch_frac:
        return True, f"flat_frac={frac:.2f}"
    return False, ""


def clean_cardioresp(
    x: np.ndarray,
    fs: float,
    channel: str,
    window: Optional[Tuple[float, float]],
    mains: float = 50.0,
    clip: Optional[float] = None,
    scale: bool = True,
) -> np.ndarray:
    """Whole-night clean channel: filter -> zero outside the window -> RobustScale (float32).

    ``clip`` defaults to :data:`CARDIORESP_CLIP`; ``scale=False`` stops before RobustScale
    (float64, for diagnostics and the calibration).
    """
    y = zero_outside(filter_channel(x, fs, channel, mains), fs, window)
    if not scale:
        return y
    return robust_scale(y, CARDIORESP_CLIP[channel] if clip is None else clip)


def _physical_scale(x: np.ndarray, channel: str, header: dict) -> np.ndarray:
    """Signal in the wav2sleep physical scale (ECG mV, others header range -> [-1, 1]).

    ``read_channel`` returns voltage channels in µV whatever the header unit, so the signal is
    first brought back to the header unit; then ``PhysicalScale`` applies the header unit/range.
    """
    from physioex.data.readers.edf import _unit_scale_to_uv
    from physioex.data.steps.scale import PhysicalScale

    x = np.asarray(x, dtype=np.float64) / _unit_scale_to_uv(
        str(header.get("physical_dimension", ""))
    )

    import logging

    log = logging.getLogger("physioex.data.steps")
    level = log.level
    log.setLevel(
        logging.ERROR
    )  # an unknown unit passes through; the warning is noise here
    try:
        step = PhysicalScale("mV" if channel == "ECG" else "range")
        return np.asarray(step.compile(1.0, header).apply(x), dtype=np.float64)
    finally:
        log.setLevel(level)


def physical_gain(channel: str, header: dict) -> float:
    """Multiplicative part of :func:`_physical_scale` for a ``read_channel`` signal (µV for voltages).

    ECG -> mV, PPG / belts -> divided by the header half range (no centring, so a zero-mean
    filtered signal stays zero-mean and the zeros outside the window stay 0). 1.0 when unknown.
    """
    from physioex.data.readers.edf import _unit_scale_to_uv

    g = 1.0 / _unit_scale_to_uv(str(header.get("physical_dimension", "")))
    if channel == "ECG":
        from physioex.data.steps.scale import PhysicalScale

        f = PhysicalScale._MV_FACTORS.get(
            str(header.get("physical_dimension", "")).strip().lower()
        )
        return g * (f if f is not None else 1.0)
    try:
        half = abs(float(header["physical_max"]) - float(header["physical_min"])) / 2.0
    except (KeyError, TypeError, ValueError):
        return g
    return g / half if half > 0 else g


def _requested_channels(requests: Optional[Sequence[str]]) -> List[str]:
    """``ECG_clean`` / ``ECG`` requests -> stored names, in :data:`CARDIORESP_REQUESTS` order."""
    if requests is None:
        return list(CARDIORESP_REQUESTS)
    want = {
        str(r)[: -len("_clean")] if str(r).endswith("_clean") else str(r)
        for r in requests
    }
    unknown = want - set(CARDIORESP_REQUESTS)
    if unknown:
        raise ValueError(f"not cardiorespiratory channels: {sorted(unknown)}")
    return [ch for ch in CARDIORESP_REQUESTS if ch in want]


def _resolve(dataset, spec, names: Sequence[str]):
    """Resolved raw channels (or None) for ``names``, with the dataset's own preferences."""
    from physioex.data.readers.edf import header_signal_index, resolve_channels

    header = dataset._header_for(spec)
    resolved = resolve_channels(
        [
            CARDIORESP_REQUESTS[ch] for ch in CARDIORESP_REQUESTS
        ],  # always the same claim order
        header.available_channels,
        header.channel_fs,
        preferences=dataset._channel_preferences_for(spec),
        allow_missing=True,
        signal_index=header_signal_index(header),
    )
    byname = dict(zip(CARDIORESP_REQUESTS, resolved))
    return [(ch, byname[ch]) for ch in names]


def cardioresp_channel_fs(
    dataset, spec, requests: Optional[Sequence[str]] = None
) -> Dict[str, float]:
    """Stored (native) fs per resolvable channel, from the EDF header only (no signal read).

    Plan-pass companion of :func:`cardioresp_clean_outputs` for the v2 writer.
    """
    return {
        ch: float(rc.fs_in)
        for ch, rc in _resolve(dataset, spec, _requested_channels(requests))
        if rc is not None
    }


def cardioresp_clean_outputs(
    dataset,
    spec,
    requests: Optional[Sequence[str]] = None,
    clip: Optional[Dict[str, float]] = None,
):
    """Clean ECG / PPG / THX / ABD of one night for the v2 writer (§5.4).

    Args:
        dataset: a ``BasePhysioDataset``; raw channels are resolved with its own preferences
            (``_channel_preferences_for``) from the modality requests of :data:`CARDIORESP_REQUESTS`
            (as ``wav2sleep_preset()`` requests them) and read with ``_read_subject_channel``.
        spec: the subject's ``SubjectSpec``.
        requests: ``["ECG_clean", ...]`` (or bare names); default all four.
        clip: per-channel clip override (default :data:`CARDIORESP_CLIP`).

    Returns:
        ``{"ECG": ChannelSignal(data, fs, unscaled=...), ...}`` (``ChannelSignal`` of
        ``physioex.data.cache_v2.writer``) for the resolvable channels; unresolvable ones are left
        out. ``data`` is the **full-length** night (sample 0 of the recording, native ``fs``),
        float32, set to exactly 0 outside ``dataset._night_window(spec)`` and then RobustScaled with
        the channel clip (so the outside holds one constant): the writer casts it to float16 and
        slices it to the window; it must not scale it again. ``unscaled`` is the same cleaned,
        window-zeroed night before scaling, in the wav2sleep physical scale (ECG mV, PPG / belts
        divided by the header half range, :func:`physical_gain`): the writer applies the §5.5 flat
        rule (std < 1e-3) to it. A read error gives ``ChannelSignal(None, fs, absent=...)``; a
        night without a window gives ``absent="no_window"`` for every channel.
    """
    from physioex.data.cache_v2.writer import ChannelSignal

    clip = dict(CARDIORESP_CLIP, **(clip or {}))
    pairs = [
        (ch, rc)
        for ch, rc in _resolve(dataset, spec, _requested_channels(requests))
        if rc is not None
    ]
    window = dataset._night_window(spec)
    if window is None:
        return {
            ch: ChannelSignal(None, float(rc.fs_in), absent="no_window")
            for ch, rc in pairs
        }
    montage = getattr(dataset, "CLEAN_MONTAGE", None)
    mains = float(getattr(montage, "mains", 50.0) or 50.0)
    out = {}
    for ch, rc in pairs:
        try:
            raw, fs = dataset._read_subject_channel(spec, rc)
        except Exception as exc:  # noqa: BLE001
            out[ch] = ChannelSignal(
                None, float(rc.fs_in), absent=f"read_error={type(exc).__name__}"
            )
            continue
        fs = float(fs)
        try:
            hdr = dataset._channel_header(spec, rc)
        except Exception:  # noqa: BLE001
            hdr = {}
        y = clean_cardioresp(raw, fs, ch, window, mains, scale=False)
        gain = physical_gain(ch, hdr)
        a, b = window_bounds(len(raw), fs, window)
        why = content_flat(ch, np.asarray(raw)[a:b], fs)
        if why:
            out[ch] = ChannelSignal(None, fs, absent=why)
            continue
        q = header_quantum(dataset, spec, rc) or signal_quantum(np.asarray(raw)[a:b])
        out[ch] = ChannelSignal(
            robust_scale(y, clip[ch]),
            fs,
            unscaled=(y * gain).astype(np.float32),
            quantum=q * abs(gain) if q is not None else None,
        )
    return out
