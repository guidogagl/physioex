"""EDF header probing and channel resolution.

Built on pyedflib. Reuses channel-matching logic from
physioex/preprocess/utils/sleepdata.py (case-insensitive with tuple support)
and extends it with a "claimed set" tracker so repeated modality requests
(e.g. ["EEG", "EEG"]) resolve to distinct physical channels.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import pyedflib


# Default modality preference lists -- sourced from existing library constants.
# Each entry is either a single channel name (string) or a tuple (A, B) for
# differential pair (signal[A] - signal[B]).
DEFAULT_EEG_PREFERENCES = [
    ("C4", "M1"),
    ("C3", "M2"),
    ("C4", "A1"),
    ("C3", "A2"),
    "C4-M1",
    "C3-M2",
    "C4-A1",
    "C3-A2",
    "EEG(sec)",
    "EEG",
    "EEG1",
]
DEFAULT_EOG_PREFERENCES = [
    ("EOG(L)", "EOG(R)"),
    ("E1", "M2"),
    ("E2", "M1"),
    ("LOC", "ROC"),
    "EOG",
]
DEFAULT_EMG_PREFERENCES = [
    ("LCHIN", "CCHIN"),
    ("CHIN1", "CHIN2"),
    "EMG",
    "EMG Chin",
]
DEFAULT_ECG_PREFERENCES = ["ECG", "ECG1", "ECG2", "EKG"]


DEFAULT_PREFERENCES: Dict[str, List[Union[str, Tuple[str, str]]]] = {
    "EEG": DEFAULT_EEG_PREFERENCES,
    "EOG": DEFAULT_EOG_PREFERENCES,
    "EMG": DEFAULT_EMG_PREFERENCES,
    "ECG": DEFAULT_ECG_PREFERENCES,
}


KNOWN_MODALITIES = set(DEFAULT_PREFERENCES.keys()) | {"RESP", "PPG", "ABD", "THX"}


class ChannelNotAvailableError(ValueError):
    """Raised when a channel request cannot be satisfied by an EDF."""


@dataclass
class EDFHeader:
    available_channels: List[str]  # physical names
    channel_fs: Dict[str, float]  # sample rate per channel
    channel_units: Dict[str, str]  # physical dimension per channel
    patient_meta: Dict[str, Optional[str]]  # age, sex, patient_code, birthdate
    duration_sec: float
    source_mtime: float  # EDF file mtime for cache invalidation
    start_sec: float = 0.0  # recording start as seconds-of-day (HH*3600+MM*60+SS)
    #: Signals whose physical minimum equals the maximum in the raw header (dead
    #: channels). They are left out of ``available_channels``: the repaired copy
    #: of ``edf_open_path`` only makes the file openable, their samples are not
    #: signal.
    dead_channels: List[str] = field(default_factory=list)
    #: Position of every available signal in the EDF file (label -> signal
    #: index for ``readSignal``). Needed because ``available_channels`` leaves
    #: the dead channels out, so its positions are not EDF positions. Empty
    #: means "positions in ``available_channels``" (headers built by readers
    #: that index their own label list).
    signal_index: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)

    def edf_index(self) -> Dict[str, int]:
        """Label -> signal index to read, for ``resolve_channels(signal_index=...)``."""
        if self.signal_index:
            return dict(self.signal_index)
        out: Dict[str, int] = {}
        for i, lab in enumerate(self.available_channels):
            out.setdefault(lab, i)
        return out

    def label_of(self, index: int) -> str:
        """Label of the signal read at ``index`` (inverse of :meth:`edf_index`), "" if unknown."""
        for lab, i in self.edf_index().items():
            if i == index:
                return lab
        return ""

    @classmethod
    def from_dict(cls, d: Dict) -> "EDFHeader":
        return cls(
            available_channels=list(d["available_channels"]),
            channel_fs={str(k): float(v) for k, v in d["channel_fs"].items()},
            channel_units={str(k): str(v) for k, v in d["channel_units"].items()},
            patient_meta=dict(d["patient_meta"]),
            duration_sec=float(d["duration_sec"]),
            source_mtime=float(d["source_mtime"]),
            start_sec=float(d.get("start_sec", 0.0)),
            dead_channels=list(d.get("dead_channels", [])),
            signal_index={
                str(k): int(v) for k, v in (d.get("signal_index") or {}).items()
            },
        )


def header_signal_index(header) -> Optional[Dict[str, int]]:
    """``header.edf_index()`` for an :class:`EDFHeader`; None for header-like objects without it."""
    f = getattr(header, "edf_index", None)
    return f() if callable(f) else None


@dataclass
class ResolvedChannel:
    request: Union[str, Tuple[str, str]]  # user input (modality name or specific)
    physical: Union[str, Tuple[str, str]]  # resolved physical channel
    modality: Optional[str]  # classified modality if known
    fs_in: float  # native sample rate from EDF
    is_differential: bool
    # Original EDF channel indices (for efficient reading)
    _indices: Tuple[int, ...] = field(default=())


# ---------- Start-time repair ----------

_START_TIME = slice(176, 184)


def _valid_start_time(field: bytes) -> bool:
    s = field.decode("latin-1")
    return (
        len(s) == 8
        and s[2] == s[5] == "."
        and s[0:2].isdigit()
        and s[3:5].isdigit()
        and s[6:8].isdigit()
    )


def _dead_range_signals(header: bytes) -> List[int]:
    """Indices of signals whose physical minimum equals their physical maximum."""
    n = int(header[252:256])
    o = 256 + 104 * n
    out = []
    for i in range(n):
        try:
            lo = float(header[o + 8 * i : o + 8 * i + 8])
            hi = float(header[o + 8 * n + 8 * i : o + 8 * n + 8 * i + 8])
        except ValueError:
            continue
        if lo == hi:
            out.append(i)
    return out


def _dead_channel_labels(edf_path: Path, labels: List[str]) -> List[str]:
    """Labels of the dead-range signals in the raw header of ``edf_path``."""
    try:
        with open(edf_path, "rb") as fh:
            head = fh.read(256)
            n = int(head[252:256])
            head += fh.read(256 * n)
        return [labels[i] for i in _dead_range_signals(head) if i < len(labels)]
    except (OSError, ValueError):
        return []


def edf_open_path(edf_path: Union[str, Path]) -> Path:
    """Path that pyedflib can open for ``edf_path``.

    Two header defects make pyedflib refuse an EDF, and both are repaired in a
    copy:

    - ``NA`` in the 8-byte start-time field (e.g. 62 NSRR MNC SSC recordings):
      the copy gets ``00.00.00``;
    - a signal whose physical minimum equals its physical maximum (e.g. dead
      ECG / chin channels in 343 NSRR CHAT recordings, both ``0.00``): the copy
      gets physical range ``-1`` .. ``1`` on those signals only.  Their samples
      carry no information either way; every other signal is unchanged.

    The copy is written once under ``$PHYSIOEX_CACHE_DIR/edf_repaired/`` (keyed
    by the absolute source path, rebuilt when the source changes) and its path
    returned; the raw file is never modified.  Any other file is returned
    unchanged.
    """
    import hashlib
    import os
    import shutil

    edf_path = Path(edf_path)
    with open(edf_path, "rb") as fh:
        head = fh.read(256)
        if len(head) < 256:
            return edf_path
        try:
            n = int(head[252:256])
        except ValueError:
            return edf_path
        head += fh.read(256 * n)
    bad_start = not _valid_start_time(head[_START_TIME])
    dead = _dead_range_signals(head) if len(head) == 256 * (n + 1) else []
    if not bad_start and not dead:
        return edf_path
    root = Path(
        os.environ.get("PHYSIOEX_CACHE_DIR", os.path.expanduser("~/.cache/physioex"))
    )
    src = edf_path.resolve()
    key = hashlib.sha1(str(src).encode()).hexdigest()[:12]
    dst = root / "edf_repaired" / f"{key}_{edf_path.name}"
    st = src.stat()
    if (
        dst.exists()
        and dst.stat().st_size == st.st_size
        and dst.stat().st_mtime >= st.st_mtime
    ):
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    shutil.copyfile(src, tmp)
    with open(tmp, "r+b") as fh:
        if bad_start:
            fh.seek(_START_TIME.start)
            fh.write(b"00.00.00")
        o = 256 + 104 * n
        for i in dead:
            fh.seek(o + 8 * i)
            fh.write(b"-1".ljust(8))
            fh.seek(o + 8 * n + 8 * i)
            fh.write(b"1".ljust(8))
    os.replace(tmp, dst)
    return dst


# ---------- Header probe ----------


def probe_edf_header(edf_path: Union[str, Path], opener=None) -> EDFHeader:
    """Read the EDF structural header only (no signal data).

    ``opener`` (optional, no arguments) returns the open reader to use instead
    of pyedflib on :func:`edf_open_path`, e.g. :func:`open_edf` with
    ``gap_aware`` for datasets with ``EDF+D`` files.
    """
    edf_path = Path(edf_path)
    mtime = edf_path.stat().st_mtime

    with (
        opener()
        if opener is not None
        else pyedflib.EdfReader(str(edf_open_path(edf_path)))
    ) as f:
        labels = list(f.getSignalLabels())
        n = len(labels)
        fs = {labels[i]: float(f.getSampleFrequency(i)) for i in range(n)}
        units = {labels[i]: str(f.getPhysicalDimension(i)).strip() for i in range(n)}
        duration = float(f.getFileDuration())
        try:
            dt = f.getStartdatetime()
            start_sec = float(dt.hour * 3600 + dt.minute * 60 + dt.second)
        except Exception:
            start_sec = 0.0

        # Patient metadata -- pyedflib exposes several fields; be defensive.
        def _safe(getter):
            try:
                v = getter()
                if v is None:
                    return None
                v = v.strip() if isinstance(v, str) else v
                return v if v else None
            except Exception:
                return None

        patient = {
            "patient_code": _safe(f.getPatientCode),
            "sex": _safe(f.getSex) if hasattr(f, "getSex") else _safe(f.getGender),
            "birthdate": _safe(f.getBirthdate),
            "patient_name": _safe(f.getPatientName),
            "patient_additional": _safe(f.getPatientAdditional),
        }
        # birthdate is a datetime-like or string -- normalize to ISO string if possible
        bd = patient["birthdate"]
        if bd is not None and not isinstance(bd, str):
            try:
                patient["birthdate"] = (
                    bd.isoformat() if hasattr(bd, "isoformat") else str(bd)
                )
            except Exception:
                patient["birthdate"] = str(bd)

    dead = _dead_channel_labels(edf_path, labels)
    signal_index: Dict[str, int] = {}
    for i, lab in enumerate(labels):
        if lab not in dead:
            signal_index.setdefault(lab, i)
    return EDFHeader(
        available_channels=[x for x in labels if x not in dead],
        channel_fs=fs,
        channel_units=units,
        patient_meta=patient,
        duration_sec=duration,
        source_mtime=mtime,
        start_sec=start_sec,
        dead_channels=dead,
        signal_index=signal_index,
    )


# ---------- Channel resolution ----------


def _iter_matches(candidate, available_upper: Dict[str, int]):
    """Given a preference entry (string or tuple) and a mapping
    UPPERCASE_NAME -> original_index, return the resolved form as a tuple
    (physical_or_tuple, index_or_tuple), or None if not satisfied."""
    if isinstance(candidate, tuple):
        if len(candidate) != 2:
            return None
        a, b = candidate
        au = a.upper() if isinstance(a, str) else None
        bu = b.upper() if isinstance(b, str) else None
        if au in available_upper and bu in available_upper:
            ia = available_upper[au]
            ib = available_upper[bu]
            return ((a, b), (ia, ib))
        return None
    else:
        cu = candidate.upper() if isinstance(candidate, str) else None
        if cu in available_upper:
            i = available_upper[cu]
            return (candidate, (i,))
        return None


def _build_upper_index(available: List[str]) -> Dict[str, int]:
    """Map upper(label) -> first index in available list."""
    out: Dict[str, int] = {}
    for i, lab in enumerate(available):
        key = lab.upper().strip()
        if key not in out:
            out[key] = i
    return out


def _make_claimed_key(physical) -> Union[Tuple[str, ...], str]:
    """Produce a hashable key representing a physical channel (single or differential pair)."""
    if isinstance(physical, tuple):
        return tuple(p.upper() if isinstance(p, str) else p for p in physical)
    if isinstance(physical, str):
        return physical.upper()
    return physical


def resolve_channels(
    requests: List[Union[str, Dict]],
    available: List[str],
    fs_map: Dict[str, float],
    preferences: Dict[str, List] = None,
    allow_missing: bool = False,
    signal_index: Optional[Mapping[str, int]] = None,
) -> List[Optional[ResolvedChannel]]:
    """Resolve user channel requests against the EDF's available channels.

    Args:
        requests: list of requests. Each may be one of:

            * a modality string ("EEG", "EOG", "EMG", "ECG") — takes the next unclaimed preference match;
            * a specific channel name ("C4-M2") — case-insensitive exact match;
            * a dict ``{"modality": ..., "preference": ...}`` or ``{"name": ...}``.

        available: list of physical channel labels from the EDF header
        fs_map: mapping physical_label -> sample rate (for fs_in propagation)
        preferences: dict[modality -> list[candidate]]. Defaults to DEFAULT_PREFERENCES.
        allow_missing: if True, unresolvable requests return ``None`` in the
            output list instead of raising. The subject is not dropped —
            the caller (``BasePhysioDataset._build_item``) will zero-fill
            the missing channel.
        signal_index: label -> signal index in the file (``EDFHeader.edf_index()``).
            When given, ``_indices`` are file signal indices; otherwise they are
            positions in ``available``. Pass it whenever ``available`` is not the
            full signal list of the file (dead channels left out).

    Returns:
        Ordered list of ResolvedChannel (or ``None`` for missing channels
        when ``allow_missing=True``) matching ``requests``.

    Raises:
        ChannelNotAvailableError if any request cannot be satisfied AND
        ``allow_missing`` is ``False``.
    """
    if preferences is None:
        preferences = DEFAULT_PREFERENCES

    upper_index = _build_upper_index(available)
    claimed: set = set()
    resolved: List[ResolvedChannel] = []

    for req in requests:
        # Normalize request
        modality = None
        custom_pref = None
        specific = None
        original_req = req

        if isinstance(req, dict):
            if "name" in req:
                specific = req["name"]
            elif "modality" in req:
                modality = req["modality"]
                custom_pref = req.get("preference")
            else:
                raise ValueError(
                    f"Request dict must have 'name' or 'modality': {req!r}"
                )
        elif isinstance(req, str):
            if req in KNOWN_MODALITIES:
                modality = req
            else:
                specific = req
        else:
            raise TypeError(f"Request must be str or dict, got {type(req)}: {req!r}")

        if modality is not None:
            # Walk preference list, skip already-claimed physical channels
            pref_list = (
                custom_pref
                if custom_pref is not None
                else preferences.get(modality, [])
            )
            hit = None
            for cand in pref_list:
                m = _iter_matches(cand, upper_index)
                if m is None:
                    continue
                physical, indices = m
                key = _make_claimed_key(physical)
                if key in claimed:
                    continue
                hit = (physical, indices)
                break
            if hit is None:
                if allow_missing:
                    resolved.append(None)
                    continue
                raise ChannelNotAvailableError(
                    f"No available channel for modality {modality!r} "
                    f"(preferences={pref_list!r}, available={available!r}, claimed={claimed!r})"
                )
            physical, indices = hit
            claimed.add(_make_claimed_key(physical))
            is_diff = isinstance(physical, tuple)
            fs_in = float(fs_map[available[indices[0]]])
            resolved.append(
                ResolvedChannel(
                    request=original_req,
                    physical=physical,
                    modality=modality,
                    fs_in=fs_in,
                    is_differential=is_diff,
                    _indices=indices,
                )
            )
        else:
            # Specific -- may be a tuple (differential) or a string (single channel)
            if isinstance(specific, tuple):
                m = _iter_matches(specific, upper_index)
            else:
                # Case-insensitive exact match
                m = (
                    _iter_matches(specific, upper_index)
                    if isinstance(specific, str)
                    else None
                )
            if m is None:
                if allow_missing:
                    resolved.append(None)
                    continue
                raise ChannelNotAvailableError(
                    f"Specific channel {specific!r} not in available={available!r}"
                )
            physical, indices = m
            key = _make_claimed_key(physical)
            if key in claimed:
                if allow_missing:
                    resolved.append(None)
                    continue
                raise ChannelNotAvailableError(
                    f"Specific channel {physical!r} already claimed by earlier request"
                )
            claimed.add(key)
            is_diff = isinstance(physical, tuple)
            # Classify modality heuristically based on which preference list it appears in
            inferred_modality = _classify_modality(physical, preferences)
            fs_in = float(fs_map[available[indices[0]]])
            resolved.append(
                ResolvedChannel(
                    request=original_req,
                    physical=physical,
                    modality=inferred_modality,
                    fs_in=fs_in,
                    is_differential=is_diff,
                    _indices=indices,
                )
            )

    if signal_index is not None:
        for rc in resolved:
            if rc is not None:
                rc._indices = tuple(signal_index[available[i]] for i in rc._indices)
    return resolved


def _classify_modality(physical, preferences: Dict[str, List]) -> Optional[str]:
    """Heuristic: scan preference lists to classify a specific physical channel."""
    target = _make_claimed_key(physical)
    for modality, pref_list in preferences.items():
        for cand in pref_list:
            if _make_claimed_key(cand) == target:
                return modality
    return None


# ---------- Single channel read ----------


def _unit_scale_to_uv(unit: str) -> float:
    """Return the multiplier to convert a physical dimension to microvolts.

    Recognized units (case-insensitive): mV -> 1000, V -> 1e6, uV/µV -> 1.
    Unknown or empty units return 1.0 (no scaling).
    """
    u = unit.strip().lower()
    if u in ("mv",):
        return 1000.0
    if u in ("v",):
        return 1e6
    # uV, µV, empty, or unrecognized -> no scaling
    return 1.0


def read_channel(
    edf_reader: pyedflib.EdfReader, resolved: ResolvedChannel
) -> Tuple[np.ndarray, float]:
    """Read a single resolved channel from an opened EdfReader.

    Returns (signal, fs). For differential pairs, returns signal[A] - signal[B].
    Signals are automatically converted to microvolts (µV) based on the EDF
    physical dimension field (e.g. mV -> ×1000).

    The caller is responsible for opening/closing the EdfReader.
    """
    indices = resolved._indices
    fs = resolved.fs_in

    if not indices:
        raise ValueError(f"ResolvedChannel has no indices: {resolved!r}")

    if resolved.is_differential:
        if len(indices) != 2:
            raise ValueError(f"Differential channel requires 2 indices, got {indices}")
        sa = edf_reader.readSignal(indices[0]).astype(np.float32)
        sb = edf_reader.readSignal(indices[1]).astype(np.float32)
        # Scale both channels to µV before subtraction
        scale_a = _unit_scale_to_uv(edf_reader.getPhysicalDimension(indices[0]))
        scale_b = _unit_scale_to_uv(edf_reader.getPhysicalDimension(indices[1]))
        if scale_a != 1.0:
            sa *= scale_a
        if scale_b != 1.0:
            sb *= scale_b
        # Trim to common length (paranoia; EDF usually has same length per channel)
        m = min(sa.shape[0], sb.shape[0])
        return (sa[:m] - sb[:m]), fs
    else:
        sig = edf_reader.readSignal(indices[0]).astype(np.float32)
        scale = _unit_scale_to_uv(edf_reader.getPhysicalDimension(indices[0]))
        if scale != 1.0:
            sig *= scale
        return sig, fs


def read_channels_from_edf(
    edf_path: Union[str, Path], resolved_list: List[ResolvedChannel]
) -> Dict[str, Tuple[np.ndarray, float]]:
    """Convenience: open EDF once, read all resolved channels.

    Returns dict keyed by encoded physical channel name (as stored in the cache dir name).
    """
    try:
        from physioex.data.cache import _encode_physical
    except ImportError:
        # TODO: cache module not yet available; inline a local duplicate
        def _encode_physical(physical):
            def _sanitize(s):
                return s.replace("/", "_").replace("\\", "_").replace(" ", "_")

            if isinstance(physical, (tuple, list)):
                return "__".join(_sanitize(p) for p in physical)
            return _sanitize(physical)

    out: Dict[str, Tuple[np.ndarray, float]] = {}
    with pyedflib.EdfReader(str(edf_open_path(edf_path))) as f:
        for rc in resolved_list:
            sig, fs = read_channel(f, rc)
            out[_encode_physical(rc.physical)] = (sig, fs)
    return out


# ---------- Tolerant reader (non-compliant EDF) ----------


def read_edf_lenient(edf_path: Union[str, Path]) -> Dict:
    """Read a 16-bit EDF with numpy, without the spec checks of pyedflib.

    Some public EDFs violate the spec in harmless ways (e.g. DREAMS: a channel with
    physical min = physical max), which makes pyedflib refuse the whole file. Here every
    channel is converted with its own digital/physical range (a channel with an empty range
    reads as its physical minimum) and scaled to µV from its physical dimension, as
    :func:`read_channel` does.

    Returns ``{"labels", "fs", "units", "signals" (list of float32 arrays, µV for voltage
    channels), "duration_sec", "start_sec"}``.
    """
    b = Path(edf_path).read_bytes()
    ns = int(b[252:256])
    n_rec = int(b[236:244])
    rec_dur = float(b[244:252])
    hdr = int(b[184:192])
    try:
        hh, mm, ss = (int(x) for x in b[176:184].decode("latin-1").strip().split("."))
        start_sec = float(hh * 3600 + mm * 60 + ss)
    except ValueError:
        start_sec = 0.0
    pos = 256

    def field(width):
        nonlocal pos
        out = [
            b[pos + i * width : pos + (i + 1) * width].decode("latin-1").strip()
            for i in range(ns)
        ]
        pos += width * ns
        return out

    labels = field(16)
    field(80)
    units = field(8)
    pmin = np.array(field(8), float)
    pmax = np.array(field(8), float)
    dmin = np.array(field(8), float)
    dmax = np.array(field(8), float)
    field(80)
    nsr = np.array(field(8), int)
    rec_len = int(nsr.sum())
    n_rec = (
        min(n_rec, (len(b) - hdr) // (2 * rec_len))
        if n_rec > 0
        else (len(b) - hdr) // (2 * rec_len)
    )
    data = np.frombuffer(b, "<i2", count=n_rec * rec_len, offset=hdr).reshape(
        n_rec, rec_len
    )
    signals, col = [], 0
    for i in range(ns):
        d = data[:, col : col + nsr[i]].reshape(-1).astype(np.float64)
        col += nsr[i]
        gain = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i]) if dmax[i] != dmin[i] else 0.0
        signals.append(
            (((d - dmin[i]) * gain + pmin[i]) * _unit_scale_to_uv(units[i])).astype(
                np.float32
            )
        )
    return {
        "labels": labels,
        "fs": [float(n) / rec_dur for n in nsr],
        "units": units,
        "signals": signals,
        "duration_sec": n_rec * rec_dur,
        "start_sec": start_sec,
    }


# ---------- Gap-aware reader (EDF+D) ----------


def edf_is_discontinuous(edf_path: Union[str, Path]) -> bool:
    """True when the header's reserved field declares ``EDF+D`` (pyedflib refuses these)."""
    with open(edf_path, "rb") as fh:
        head = fh.read(256)
    return head[192:197] == b"EDF+D"


class GapAwareEdfReader:
    """Read a (possibly discontinuous, ``EDF+D``) EDF onto its clock timeline.

    A drop-in for the parts of :class:`pyedflib.EdfReader` that physioex uses
    (labels, rates, dimensions, physical range, ``readSignal``, duration, start
    time, patient fields, context manager).  Each data record is placed at its
    own onset, taken from the time-keeping annotation of the ``EDF
    Annotations`` signal (records of an EDF without that signal follow one
    another): sample ``round((onset - origin_sec) * fs)`` of every signal.  The
    time between records (the gaps of an ``EDF+D``) reads as physical zero, and
    the gaps are listed in :attr:`gaps_sec` so labels there can be masked.

    ``origin_sec`` is the time (seconds from the header start time, the clock
    of the record onsets) of output sample 0.  ``None`` = onset of the first
    record, which makes a contiguous EDF read sample for sample as pyedflib
    reads it.  A later origin drops the samples before it; an earlier one pads
    zeros (listed as a gap).

    The annotation signal itself is not exposed (as in pyedflib); the
    physical values use edflib's own conversion
    ``bitvalue * (offset + digital)``.
    """

    ANNOT_LABEL = "EDF Annotations"

    def __init__(self, edf_path: Union[str, Path], origin_sec: Optional[float] = None):
        import re

        self.path = Path(edf_path)
        with open(self.path, "rb") as fh:
            head = fh.read(256)
            ns = int(head[252:256])
            sig = fh.read(256 * ns)
        self._head = head
        self.n_records = int(head[236:244])
        self.record_duration = float(head[244:252])
        hdr_bytes = 256 + 256 * ns

        def fld(off, w):
            return [
                sig[off + i * w : off + (i + 1) * w].decode("latin-1").strip()
                for i in range(ns)
            ]

        o = 0
        labels = fld(o, 16)
        o += 16 * ns
        transducer = fld(o, 80)
        o += 80 * ns
        dims = fld(o, 8)
        o += 8 * ns
        pmin = [float(x) for x in fld(o, 8)]
        o += 8 * ns
        pmax = [float(x) for x in fld(o, 8)]
        o += 8 * ns
        dmin = [int(x) for x in fld(o, 8)]
        o += 8 * ns
        dmax = [int(x) for x in fld(o, 8)]
        o += 8 * ns
        prefilter = fld(o, 80)
        o += 80 * ns
        nspr = [int(x) for x in fld(o, 8)]
        rec_len = sum(nspr)
        size = self.path.stat().st_size - hdr_bytes
        n_rec = (
            min(self.n_records, size // (2 * rec_len))
            if self.n_records > 0
            else size // (2 * rec_len)
        )
        self.n_records = int(n_rec)
        self._data = np.memmap(
            self.path,
            dtype="<i2",
            mode="r",
            offset=hdr_bytes,
            shape=(self.n_records, rec_len),
        )
        self._col = np.cumsum([0] + nspr)
        annot = [i for i, lab in enumerate(labels) if lab == self.ANNOT_LABEL]
        self._sig = [i for i in range(ns) if i not in annot]
        self._labels = labels
        self._dims, self._pmin, self._pmax = dims, pmin, pmax
        self._dmin, self._dmax, self._nspr = dmin, dmax, nspr
        self._transducer, self._prefilter = transducer, prefilter

        # Record onsets: the first TAL of each record's annotation signal.
        if annot:
            a = annot[0]
            onsets = np.empty(self.n_records, dtype=np.float64)
            pat = re.compile(rb"([+-]\d+(?:\.\d*)?)\x14\x14")
            raw = np.asarray(self._data[:, self._col[a] : self._col[a + 1]])
            for k in range(self.n_records):
                m = pat.match(raw[k].tobytes())
                if m is None:
                    raise ValueError(
                        f"{self.path}: record {k} has no time-keeping annotation"
                    )
                onsets[k] = float(m.group(1))
        else:
            onsets = np.arange(self.n_records, dtype=np.float64) * self.record_duration
        self.record_onsets = onsets
        self.origin_sec = float(onsets[0]) if origin_sec is None else float(origin_sec)
        self.overlapping_records = int(
            (np.diff(onsets) < self.record_duration - 1e-6).sum()
        )

        # Gaps (output seconds): before the first record, between records.
        rel = onsets - self.origin_sec
        end = rel + self.record_duration
        self.duration_sec = float(end[-1]) if self.n_records else 0.0
        gaps = []
        if rel[0] > 1e-6:
            gaps.append((0.0, float(rel[0])))
        cover = end[0]
        for k in range(1, self.n_records):
            if rel[k] > cover + 1e-6:
                gaps.append((float(cover), float(rel[k])))
            cover = max(cover, end[k])
        self.gaps_sec: List[Tuple[float, float]] = gaps

    # -- pyedflib-compatible API -------------------------------------------------
    @property
    def signals_in_file(self) -> int:
        return len(self._sig)

    def getSignalLabels(self) -> List[str]:
        return [self._labels[i] for i in self._sig]

    def getLabel(self, chn: int) -> str:
        return self._labels[self._sig[chn]]

    def getSampleFrequency(self, chn: int) -> float:
        return self._nspr[self._sig[chn]] / self.record_duration

    def getSampleFrequencies(self) -> np.ndarray:
        return np.array(
            [self.getSampleFrequency(i) for i in range(self.signals_in_file)]
        )

    def getPhysicalDimension(self, chn: int) -> str:
        return self._dims[self._sig[chn]]

    def getPhysicalMinimum(self, chn: int) -> float:
        return self._pmin[self._sig[chn]]

    def getPhysicalMaximum(self, chn: int) -> float:
        return self._pmax[self._sig[chn]]

    def getDigitalMinimum(self, chn: int) -> int:
        return self._dmin[self._sig[chn]]

    def getDigitalMaximum(self, chn: int) -> int:
        return self._dmax[self._sig[chn]]

    def getTransducer(self, chn: int) -> str:
        return self._transducer[self._sig[chn]]

    def getPrefilter(self, chn: int) -> str:
        return self._prefilter[self._sig[chn]]

    def getNSamples(self) -> np.ndarray:
        return np.array(
            [
                int(round(self.duration_sec * self.getSampleFrequency(i)))
                for i in range(self.signals_in_file)
            ]
        )

    def getFileDuration(self) -> float:
        return self.duration_sec

    def getStartdatetime(self):
        """Clock time of output sample 0 (header start + ``origin_sec``)."""
        from datetime import datetime, timedelta

        d, t = self._head[168:176].decode("latin-1"), self._head[176:184].decode(
            "latin-1"
        )
        dd, mm, yy = (int(x) for x in d.split("."))
        hh, mi, ss = (int(x) for x in t.split("."))
        year = 2000 + yy if yy < 85 else 1900 + yy
        return datetime(year, mm, dd, hh, mi, ss) + timedelta(seconds=self.origin_sec)

    def _patient_field(self, k: int) -> str:
        parts = self._head[8:88].decode("latin-1").split()
        return parts[k] if len(parts) > k and parts[k] != "X" else ""

    def getPatientCode(self) -> str:
        return self._patient_field(0)

    def getSex(self) -> str:
        return self._patient_field(1)

    getGender = getSex

    def getBirthdate(self) -> str:
        return self._patient_field(2)

    def getPatientName(self) -> str:
        return self._patient_field(3)

    def getPatientAdditional(self) -> str:
        return ""

    def readSignal(
        self, chn: int, start: int = 0, n: Optional[int] = None, digital: bool = False
    ) -> np.ndarray:
        i = self._sig[chn]
        spr = self._nspr[i]
        fs = spr / self.record_duration
        total = int(round(self.duration_sec * fs))
        start = max(0, int(start))
        stop = total if n is None else min(total, start + int(n))
        out = np.zeros(max(0, stop - start), dtype=np.int32 if digital else np.float64)
        if stop <= start:
            return out
        if not digital:
            dr = self._dmax[i] - self._dmin[i]
            bitvalue = (self._pmax[i] - self._pmin[i]) / dr if dr else 0.0
            offset = (self._pmax[i] / bitvalue - self._dmax[i]) if bitvalue else 0.0
        pos = np.round((self.record_onsets - self.origin_sec) * fs).astype(np.int64)
        # Records that overlap the requested window.
        ks = np.where((pos < stop) & (pos + spr > start))[0]
        if len(ks) == 0:
            return out
        block = np.asarray(
            self._data[ks[0] : ks[-1] + 1, self._col[i] : self._col[i + 1]]
        )
        for k in ks:
            a, b = pos[k], pos[k] + spr
            lo, hi = max(a, start), min(b, stop)
            d = block[k - ks[0], lo - a : hi - a]
            out[lo - start : hi - start] = (
                d if digital else bitvalue * (offset + d.astype(np.float64))
            )
        return out

    def close(self) -> None:
        self._data = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def open_edf(
    edf_path: Union[str, Path],
    gap_aware: bool = False,
    origin_sec: Optional[float] = None,
):
    """Open an EDF for reading.

    Default: :class:`pyedflib.EdfReader` on :func:`edf_open_path` (what every
    physioex reader did before this function existed).  With ``gap_aware``
    (opt-in per dataset), an ``EDF+D`` file, or any file when ``origin_sec``
    is given, is read with :class:`GapAwareEdfReader` instead.
    """
    if gap_aware and (origin_sec is not None or edf_is_discontinuous(edf_path)):
        return GapAwareEdfReader(edf_path, origin_sec=origin_sec)
    return pyedflib.EdfReader(str(edf_open_path(edf_path)))


def flat_channel_labels(
    reader,
    n_windows: int = 12,
    window_sec: float = 60.0,
    flat_std_uv: float = 1e-3,
    min_flat_fraction: float = 0.5,
    rail_fraction: float = 0.99,
) -> List[str]:
    """Labels of the signals that are flat although their header range is valid.

    ``n_windows`` windows of ``window_sec`` are read, spread evenly over the
    recording (centred at ``(k + 0.5) / n_windows`` of its length).  A window
    is flat when its standard deviation, in µV for voltage dimensions
    (physical units otherwise), is below ``flat_std_uv``; a signal is flat
    when at least ``min_flat_fraction`` of its windows are.  A window is also
    flat when at least ``rail_fraction`` of its digital samples sit at the
    digital minimum or maximum (a saturated signal that only jumps between
    the rails, whatever its physical range says).  ``reader`` is an open
    pyedflib-like reader.
    """
    out = []
    dur = float(reader.getFileDuration())
    labels = list(reader.getSignalLabels())
    for i, lab in enumerate(labels):
        fs = float(reader.getSampleFrequency(i))
        n = max(1, int(window_sec * fs))
        total = int(dur * fs)
        scale = _unit_scale_to_uv(reader.getPhysicalDimension(i))
        rails = (reader.getDigitalMinimum(i), reader.getDigitalMaximum(i))
        flat = 0
        for k in range(n_windows):
            start = max(0, min(total - n, int((k + 0.5) / n_windows * total) - n // 2))
            d = np.asarray(reader.readSignal(i, start, n, digital=True))
            if d.size == 0 or np.isin(d, rails).mean() >= rail_fraction:
                flat += 1
                continue
            x = np.asarray(reader.readSignal(i, start, n), dtype=np.float64) * scale
            flat += float(np.std(x)) < flat_std_uv
        if flat >= min_flat_fraction * n_windows:
            out.append(lab.strip())
    return out
