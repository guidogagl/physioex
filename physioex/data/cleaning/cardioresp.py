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

The output is the **full-length** night, already scaled; outside the window it holds one constant
(the scaled value of the zeros, ``-median / s``, as in v1). The v2 writer casts it to float16 and
slices it to the window (§5.2). It must not be scaled again.

Runtime adapters to model inputs (e.g. wav2sleep) live in ``physioex.data.cache_v2.adapters``.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy.signal import butter, sosfiltfilt

from physioex.data.cleaning.emg import notch_mains

#: Stored channel name -> raw channel request resolved by the dataset (as in ``wav2sleep_preset``).
CARDIORESP_REQUESTS: Dict[str, str] = {"ECG": "ECG", "PPG": "PPG", "THX": "THX", "ABD": "ABD"}

#: Zero-phase high-pass cut-off (Hz) per channel.
HIGHPASS_HZ: Dict[str, float] = {"ECG": 0.5, "PPG": 0.05, "THX": 0.05, "ABD": 0.05}

#: RobustScale clip per channel (T3 calibration, see docs/CACHE_V2_SPEC.md §5.4).
CARDIORESP_CLIP: Dict[str, float] = {"ECG": 20.0, "PPG": 20.0, "THX": 20.0, "ABD": 20.0}

#: §5.5: a whole-night std or an in-window epoch std below this is "flat".
FLAT_STD = 1e-3
#: §5.5: absent when more than this fraction of the in-window epochs is flat.
FLAT_EPOCH_FRAC = 0.20

_HP_ORDER = 2  # Butterworth order before filtfilt (effective order 4, zero phase)


def highpass(x: np.ndarray, fs: float, cutoff: float, order: int = _HP_ORDER) -> np.ndarray:
    """Zero-phase Butterworth high-pass (``sosfiltfilt``); no-op when the cut-off is not below Nyquist."""
    x = np.asarray(x, dtype=np.float64)
    if cutoff <= 0 or cutoff >= fs / 2 or len(x) < 3 * (2 * order + 1):
        return x
    sos = butter(order, cutoff, btype="highpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def filter_channel(x: np.ndarray, fs: float, channel: str, mains: float = 50.0) -> np.ndarray:
    """NaN -> 0 and the §5.4 filter of ``channel`` (ECG, PPG, THX, ABD), whole night, native fs."""
    if channel not in HIGHPASS_HZ:
        raise ValueError(f"unknown cardiorespiratory channel {channel!r}")
    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if channel == "ECG" and mains:
        x = notch_mains(x, fs, mains)
    return highpass(x, fs, HIGHPASS_HZ[channel])


def window_bounds(n: int, fs: float, window: Optional[Tuple[float, float]]) -> Tuple[int, int]:
    """Sample range ``[a, b)`` of the window, rounded as the NightCleaner rounds it."""
    if window is None:
        return 0, n
    a = int(round(max(0.0, float(window[0])) * fs))
    b = int(round(float(window[1]) * fs))
    return min(max(a, 0), n), min(max(b, 0), n)


def zero_outside(x: np.ndarray, fs: float, window: Optional[Tuple[float, float]]) -> np.ndarray:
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
    """§5.5 flat / absent rule on the signal before scaling.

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

    x = np.asarray(x, dtype=np.float64) / _unit_scale_to_uv(str(header.get("physical_dimension", "")))

    import logging

    log = logging.getLogger("physioex.data.steps")
    level = log.level
    log.setLevel(logging.ERROR)  # an unknown unit passes through; the warning is noise here
    try:
        step = PhysicalScale("mV" if channel == "ECG" else "range")
        return np.asarray(step.compile(1.0, header).apply(x), dtype=np.float64)
    finally:
        log.setLevel(level)


def cardioresp_clean_outputs(
    dataset,
    spec,
    absent: Optional[Dict[str, str]] = None,
    clip: Optional[Dict[str, float]] = None,
    scale: bool = True,
) -> Dict[str, Tuple[np.ndarray, float]]:
    """Clean ECG / PPG / THX / ABD of one night, for the v2 writer (hook called by T2).

    Args:
        dataset: a ``BasePhysioDataset``; the raw channels are resolved with its own preferences
            (``_channel_preferences_for``) from the requests of :data:`CARDIORESP_REQUESTS`, as
            ``wav2sleep_preset()`` requests them, and read with ``_read_subject_channel``.
        spec: the subject's ``SubjectSpec``.
        absent: optional dict filled with ``{channel: reason}`` for every channel left out
            (``"not_resolved"``, ``"read_error"``, ``"no_window"`` or the §5.5 reason).
        clip: per-channel clip override (default :data:`CARDIORESP_CLIP`).
        scale: False returns the filtered, window-zeroed signal before RobustScale.

    Returns:
        ``{"ECG": (x, fs), ...}`` for the channels present and not flat. ``x`` is the **full-length**
        night from sample 0 of the recording at the native ``fs``, set to exactly 0 outside
        ``dataset._night_window(spec)`` before scaling and already RobustScaled (float32; the
        outside is then one constant): the writer casts it to float16 and slices it to the
        window; it must not apply another scale on top.
    """
    from physioex.data.readers.edf import resolve_channels

    absent = {} if absent is None else absent
    clip = dict(CARDIORESP_CLIP, **(clip or {}))
    window = dataset._night_window(spec)
    if window is None:
        absent.update({ch: "no_window" for ch in CARDIORESP_REQUESTS})
        return {}
    header = dataset._header_for(spec)
    names = list(CARDIORESP_REQUESTS)
    resolved = resolve_channels(
        [CARDIORESP_REQUESTS[ch] for ch in names],
        header.available_channels,
        header.channel_fs,
        preferences=dataset._channel_preferences_for(spec),
        allow_missing=True,
    )
    montage = getattr(dataset, "CLEAN_MONTAGE", None)
    mains = float(getattr(montage, "mains", 50.0) or 50.0)
    out: Dict[str, Tuple[np.ndarray, float]] = {}
    for ch, rc in zip(names, resolved):
        if rc is None:
            absent[ch] = "not_resolved"
            continue
        try:
            raw, fs = dataset._read_subject_channel(spec, rc)
        except Exception as exc:  # noqa: BLE001
            absent[ch] = f"read_error={type(exc).__name__}"
            continue
        fs = float(fs)
        raw = np.nan_to_num(np.asarray(raw, dtype=np.float64))
        try:
            hdr = dataset._channel_header(spec, rc)
        except Exception:  # noqa: BLE001
            hdr = {}
        gone, why = is_absent(_physical_scale(raw, ch, hdr), fs, window)
        if gone:
            absent[ch] = why
            continue
        out[ch] = (clean_cardioresp(raw, fs, ch, window, mains, clip[ch], scale), fs)
    return out
