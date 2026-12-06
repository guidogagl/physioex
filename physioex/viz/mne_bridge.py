"""Export a :class:`~physioex.viz._common.Night` to an MNE ``Raw`` object.

For the interactive MNE browser on a desktop (``raw.plot()`` needs a display:
the Qt browser does not run on a headless server) or for saving a FIF file to
open elsewhere (``raw.save("night_raw.fif")``). Needs ``mne`` (extra
``physioex[mne]``; braindecode usually brings it already).
"""

from __future__ import annotations

import datetime as _dt
import warnings
from typing import Optional

import numpy as np

from ._common import (
    Night,
    check_labels,
    flatten_events,
    stage_scheme,
    unit_factor_to_uv,
)

#: physioex modality -> MNE channel type.
MNE_CHANNEL_TYPES = {
    "EEG": "eeg",
    "EOG": "eog",
    "EMG": "emg",
    "LEG": "emg",
    "ECG": "ecg",
    "RESP": "misc",
    "SPO2": "misc",
    "PPG": "misc",
    "HR": "misc",
    "POS": "misc",
}


def _import_mne():
    try:
        import mne
    except ImportError as exc:  # pragma: no cover - exercised only without mne
        raise ImportError("to_mne needs mne: pip install 'physioex[mne]'") from exc
    return mne


def to_mne(
    night: Night,
    sfreq: Optional[float] = None,
    stages: bool = True,
    events: bool = True,
):
    """Convert a night to ``mne.io.RawArray`` with stages and events as annotations.

    * Channels at different rates are resampled to one rate (``sfreq``,
      default: the highest rate among them) with ``mne.filter.resample``; the
      original rates are listed in ``raw.info["description"]``.
    * Voltages are converted to volts (MNE convention); other channels keep
      their values and get channel type ``misc``.
    * Each run of identical stages becomes one annotation ``"Sleep stage <X>"``
      (unscored epochs get none); each event becomes an annotation named after
      its concept (or type). Zero-duration events get the duration of one
      sample, since MNE drops nothing but some viewers hide zero widths.
    * Missing channels are left out. Non-finite samples (NaN, ±inf) are set
      to 0 and marked with ``BAD_nonfinite`` annotations; channels whose unit
      is not a voltage (``a.u.``) get type ``misc``.
    * ``night.start_time`` becomes ``meas_date``; annotations past the end of
      the data are clipped; duplicate events are dropped.

    Returns:
        ``mne.io.RawArray``.
    """
    mne = _import_mne()
    sigs = [s for s in night.signals.values() if s.available and s.data.size > 1]
    if not sigs:
        raise ValueError("night has no available time-domain channels")
    rate = float(sfreq) if sfreq is not None else max(s.fs for s in sigs)
    n = max(int(round(s.duration * rate)) for s in sigs)
    data = np.zeros((len(sigs), n), dtype=np.float64)
    orig, bad_spans = [], []
    types = []
    for i, s in enumerate(sigs):
        x = np.asarray(s.data, dtype=np.float64)
        bad = ~np.isfinite(x)
        if bad.any():
            edges = np.flatnonzero(
                np.diff(np.concatenate([[0], bad.view(np.int8), [0]]))
            )
            for a, b in zip(edges[0::2], edges[1::2]):
                bad_spans.append((a / s.fs, (b - a) / s.fs, s.name))
            x = np.where(bad, 0.0, x)
        if s.fs != rate:
            x = mne.filter.resample(x, up=rate, down=s.fs, npad="auto", verbose=False)
        f = unit_factor_to_uv(s.unit) if s.physical else None
        kind = MNE_CHANNEL_TYPES.get(s.modality, "misc")
        if kind != "misc" and f is None:
            kind = "misc"  # not a voltage: MNE would scale it as volts
        if kind != "misc":
            x = x * f * 1e-6  # -> volts
        types.append(kind)
        m = min(n, x.shape[0])
        data[i, :m] = x[:m]
        orig.append(f"{s.name}={s.fs:g}Hz")
    info = mne.create_info(
        [s.name for s in sigs],
        sfreq=rate,
        ch_types=types,
    )
    info["description"] = "physioex; original rates: " + ", ".join(orig)
    raw = mne.io.RawArray(data, info, verbose=False)
    if night.start_time is not None:
        st = night.start_time
        if st.tzinfo is None:
            st = st.replace(tzinfo=_dt.timezone.utc)
        raw.set_meas_date(st)
    dur = n / rate

    onsets, durations, descriptions = [], [], []
    if stages and night.labels is not None:
        lab = check_labels(night.labels, night.n_classes)
        names, _ = stage_scheme(night.n_classes)
        change = np.flatnonzero(np.diff(np.concatenate([[-99], lab, [-99]])))
        for a, b in zip(change[:-1], change[1:]):
            if lab[a] < 0:
                continue
            onsets.append(a * night.epoch_sec)
            durations.append((b - a) * night.epoch_sec)
            descriptions.append(f"Sleep stage {names[lab[a]]}")
    if events:
        for ev in flatten_events(night.events):
            onsets.append(float(ev["onset_sec"]))
            durations.append(max(float(ev["duration_sec"]), 1.0 / rate))
            descriptions.append(str(ev.get("concept") or ev.get("type") or "event"))
    for on, d, name in bad_spans:
        onsets.append(on)
        durations.append(d)
        descriptions.append(f"BAD_nonfinite {name}")
    keep = [i for i, o in enumerate(onsets) if o < dur]
    if len(keep) < len(onsets):
        warnings.warn(
            f"{len(onsets) - len(keep)} annotation(s) start after the end of the data "
            f"({dur:.1f} s): dropped",
            stacklevel=2,
        )
    onsets = [onsets[i] for i in keep]
    durations = [min(durations[i], dur - onsets[j]) for j, i in enumerate(keep)]
    descriptions = [descriptions[i] for i in keep]
    if onsets:
        raw.set_annotations(
            mne.Annotations(
                onsets, durations, descriptions, orig_time=raw.info["meas_date"]
            )
        )
    return raw
