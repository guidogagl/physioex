"""Shared helpers for the Human Sleep Project (HSP, BDSP) adapters.

HSP recordings are named with BDSP BIDS ids: ``sub-<SITE><PATIENT>_ses-<N>``,
e.g. ``sub-I0003175000242_ses-1`` = site ``I0003``, patient ``175000242``,
session ``1``. Sites: ``S0001`` (MGH), ``I0002``, ``I0003`` (pediatric),
``I0004``, ``I0006``, ``I0007``.

Used by :mod:`physioex.data.datasets.hsp_challenge` (PhysioNet/Moody Challenge
2026, Kaggle EDF release) and :mod:`physioex.data.datasets.hsp_pediatric`
(HSP I0003, BIDS + Zarr v3 per-night zips).
"""
from __future__ import annotations

import random
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from physioex.data.events import SleepEvent

_BIDS_ID = re.compile(r"^sub-([A-Z]\d{4})(\d+)_ses-(\d+)$")


def parse_bids_id(stem: str) -> Tuple[str, str, int]:
    """Split ``sub-<SITE><PATIENT>_ses-<N>`` into ``(site, patient_id, session)``.

    Raises:
        ValueError: if ``stem`` is not a BDSP BIDS session id.
    """
    m = _BIDS_ID.match(stem)
    if m is None:
        raise ValueError(f"not a BDSP BIDS session id: {stem!r}")
    return m.group(1), m.group(2), int(m.group(3))


# ---------------------------------------------------------------------------
# HSP standardised event names (I0003 ``eventannotations.csv``,
# column ``Standardised Event``) -> SleepEvent (type, concept).
# ``x`` (technician notes, lights, video, ...) and unknown names are dropped.
# ---------------------------------------------------------------------------
HSP_STANDARD_EVENTS: Dict[str, Tuple[str, str]] = {
    "obstructiveapnea": ("respiratory", "Obstructive apnea"),
    "centralapnea": ("respiratory", "Central apnea"),
    "mixedapnea": ("respiratory", "Mixed apnea"),
    "apnea": ("respiratory", "Apnea"),
    "hypopnea": ("respiratory", "Hypopnea"),
    "hypopneaobstructive": ("respiratory", "Obstructive hypopnea"),
    "hypopneacentral": ("respiratory", "Central hypopnea"),
    "hypopneamixed": ("respiratory", "Mixed hypopnea"),
    "rera": ("respiratory", "RERA"),
    "arousal": ("arousal", "Arousal"),
    "limbmvt": ("limb_movement", "Limb movement"),
    "limbmvt arousal": ("limb_movement", "Limb movement with arousal"),
}


def standard_event(name: str) -> Optional[Tuple[str, str]]:
    """Map an HSP standardised event name to ``(type, concept)``, or None."""
    return HSP_STANDARD_EVENTS.get(str(name).strip().lower())


def runs_to_events(
    codes: np.ndarray,
    fs: float,
    event_type: str,
    concepts: Dict[int, str],
) -> List[SleepEvent]:
    """Turn a per-sample event-code track into one ``SleepEvent`` per run.

    A run is a maximal stretch of equal non-zero codes. Codes missing from
    ``concepts`` are kept with concept ``"code <n>"``, so a new code is
    visible instead of silently dropped.
    """
    x = np.rint(np.asarray(codes, dtype=np.float64)).astype(np.int64)
    if x.size == 0 or not np.any(x):
        return []
    change = np.flatnonzero(np.diff(x)) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [x.size]))
    events: List[SleepEvent] = []
    for s, e in zip(starts, ends):
        code = int(x[s])
        if code == 0:
            continue
        events.append(
            SleepEvent(
                type=event_type,
                concept=concepts.get(code, f"code {code}"),
                onset_sec=float(s) / fs,
                duration_sec=float(e - s) / fs,
                extra={"code": code},
            )
        )
    return events


def patient_grouped_splits(
    subject_patients: Sequence[Tuple[str, str]],
    all_patients: Sequence[str],
    fold: int = 0,
) -> Tuple[List[str], List[str], List[str]]:
    """70/15/15 split by patient, seed ``42 + fold``.

    The shuffle runs over ``all_patients`` (the whole cohort, before any
    group/site/duration filter), so a patient lands in the same split in every
    filtered instance and no patient spans two splits.

    Args:
        subject_patients: ``(subject_id, patient_id)`` of this instance.
        all_patients: every patient id of the unfiltered cohort.
        fold: fold index (changes the seed).
    """
    # Patients present on disk but missing from the cohort list still join the shuffle.
    ids = sorted(set(all_patients) | {pid for _, pid in subject_patients})
    rng = random.Random(42 + int(fold))
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(0.70 * n)
    n_valid = int(0.15 * n)
    part = {p: 0 for p in ids[:n_train]}
    part.update({p: 1 for p in ids[n_train : n_train + n_valid]})
    part.update({p: 2 for p in ids[n_train + n_valid :]})
    out: Tuple[List[str], List[str], List[str]] = ([], [], [])
    for sid, pid in subject_patients:
        out[part.get(pid, 0)].append(sid)
    return out


def edf_duration_sec(path) -> float:
    """Recording duration from the 256-byte EDF header (no signal read)."""
    with open(path, "rb") as f:
        h = f.read(256)
    return int(h[236:244]) * float(h[244:252])


def flag_missing_channels(dataset) -> None:
    """Write ``missing_channels`` into every subject's metadata.

    Requested channels that a night does not have are zero-filled by the base
    class; this records which ones, so they can be filtered or masked later.
    Call after channel resolution.
    """
    requested = [str(c) for c in (dataset.channels or [])]
    for spec in dataset._subjects:
        resolved = dataset._resolved.get(spec.subject_id) or []
        spec.external_meta["missing_channels"] = [
            requested[i] for i, rc in enumerate(resolved) if rc is None and i < len(requested)
        ]
