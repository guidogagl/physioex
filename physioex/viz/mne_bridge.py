"""Export a :class:`~physioex.viz._common.Night` to an MNE ``Raw`` object.

For the interactive MNE browser on a desktop (``raw.plot()`` needs a display:
the Qt browser does not run on a headless server) or for saving a FIF file to
open elsewhere (``raw.save("night_raw.fif")``). Needs ``mne`` (extra
``physioex[mne]``; braindecode usually brings it already).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ._common import Night, stage_scheme, unit_factor_to_uv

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
    * Missing channels are left out.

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
    orig = []
    for i, s in enumerate(sigs):
        x = np.nan_to_num(np.asarray(s.data, dtype=np.float64))
        if s.fs != rate:
            x = mne.filter.resample(x, up=rate, down=s.fs, npad="auto", verbose=False)
        f = unit_factor_to_uv(s.unit) if s.physical else None
        if (
            f is not None
            and s.modality in MNE_CHANNEL_TYPES
            and MNE_CHANNEL_TYPES[s.modality] != "misc"
        ):
            x = x * f * 1e-6  # -> volts
        m = min(n, x.shape[0])
        data[i, :m] = x[:m]
        orig.append(f"{s.name}={s.fs:g}Hz")
    info = mne.create_info(
        [s.name for s in sigs],
        sfreq=rate,
        ch_types=[MNE_CHANNEL_TYPES.get(s.modality, "misc") for s in sigs],
    )
    info["description"] = "physioex; original rates: " + ", ".join(orig)
    raw = mne.io.RawArray(data, info, verbose=False)

    onsets, durations, descriptions = [], [], []
    if stages and night.labels is not None:
        lab = np.asarray(night.labels, dtype=int)
        names, _ = stage_scheme(night.n_classes)
        change = np.flatnonzero(np.diff(np.concatenate([[-99], lab, [-99]])))
        for a, b in zip(change[:-1], change[1:]):
            if lab[a] < 0:
                continue
            onsets.append(a * night.epoch_sec)
            durations.append((b - a) * night.epoch_sec)
            descriptions.append(f"Sleep stage {names[lab[a]]}")
    if events:
        for ev in night.events:
            onsets.append(float(ev["onset_sec"]))
            durations.append(max(float(ev["duration_sec"]), 1.0 / rate))
            descriptions.append(str(ev.get("concept") or ev.get("type") or "event"))
    if onsets:
        raw.set_annotations(
            mne.Annotations(onsets, durations, descriptions, orig_time=None)
        )
    return raw
