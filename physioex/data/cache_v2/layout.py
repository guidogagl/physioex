"""On-disk layout of the physioex cache v2 (``docs/CACHE_V2_SPEC.md`` §3).

::

    <root>/<DATASET_NAME>/<profile>/
      index.json
      labels.i8.npy
      events.jsonl
      <CHANNEL>@<fs>.f16.npy          # shard 0
      <CHANNEL>@<fs>.f16.<NNN>.npy    # append shards 001, 002, ...
      MANIFEST.sha256

``<root>`` defaults to ``$PHYSIOEX_CACHE_DIR/v2``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np

#: Version directory under ``$PHYSIOEX_CACHE_DIR``.
CACHE_VERSION_DIR = "v2"

INDEX_FILE = "index.json"
LABELS_FILE = "labels.i8.npy"
EVENTS_FILE = "events.jsonl"
MANIFEST_FILE = "MANIFEST.sha256"
#: Suffix of the preallocated shards while the writer fills them (never referenced by an index).
PARTIAL_SUFFIX = ".partial"

DEFAULT_PROFILE = "clean"
EPOCH_SEC = 30.0

#: Stored channel names (§3).
CHANNELS: Tuple[str, ...] = (
    "EEG",
    "EOG",
    "EMG",
    "EMG_ENV",
    "LEG_L",
    "LEG_R",
    "ECG",
    "PPG",
    "THX",
    "ABD",
)

#: ``BaseDataset`` channel request -> stored channel name (§5.6).
REQUEST_TO_CHANNEL = {f"{c}_clean": c for c in CHANNELS}
CHANNEL_TO_REQUEST = {v: k for k, v in REQUEST_TO_CHANNEL.items()}

#: Channels produced by the NightCleaner v3 (absent only when the cleaner does not produce them).
NIGHT_CLEANER_CHANNELS: Tuple[str, ...] = (
    "EEG",
    "EOG",
    "EMG",
    "EMG_ENV",
    "LEG_L",
    "LEG_R",
)
#: Channels produced by ``cleaning/cardioresp.py`` (subject to the flat rule of §5.5).
CARDIORESP_CHANNELS: Tuple[str, ...] = ("ECG", "PPG", "THX", "ABD")

_SHARD_RE = re.compile(
    r"^(?P<ch>[A-Z_]+)@(?P<fs>[0-9]+(?:p[0-9]+)?)\.f16(?:\.(?P<shard>[0-9]{3}))?\.npy$"
)


def v2_dataset_key(dataset) -> str:
    """Folder key of a dataset (§5.6): ``labels_cache_name`` (``LABELS_CACHE_NAME or CACHE_NAME or DATASET_NAME``).

    One folder per label source; variants sharing labels and signals (HSP site/cohort) share it and are
    told apart by ``index.json["variants"]``.

    Read from the class attributes, never from an overridden ``cache_name`` / ``labels_cache_name``
    property: alias datasets of downstream projects that only override the property (cardioresp
    ``*_wear``) map to the base folder and its default variant. Objects that are not physioex datasets
    (no ``CACHE_NAME`` attribute) fall back to their ``labels_cache_name``.
    """
    key = getattr(dataset, "LABELS_CACHE_NAME", None) or getattr(
        dataset, "CACHE_NAME", None
    )
    if key:
        return str(key)
    cls = dataset if isinstance(dataset, type) else type(dataset)
    if not hasattr(cls, "CACHE_NAME"):
        lcn = getattr(dataset, "labels_cache_name", None)
        if isinstance(lcn, str) and lcn:
            return lcn
    return str(dataset.DATASET_NAME)


def default_root() -> Path:
    """``$PHYSIOEX_CACHE_DIR/v2`` (``~/.cache/physioex/v2`` when the variable is unset)."""
    base = os.environ.get("PHYSIOEX_CACHE_DIR", os.path.expanduser("~/.cache/physioex"))
    return Path(base) / CACHE_VERSION_DIR


def profile_dir(
    root: Optional[os.PathLike], dataset: str, profile: str = DEFAULT_PROFILE
) -> Path:
    """Folder of one dataset profile."""
    return Path(root if root is not None else default_root()) / dataset / profile


def fs_token(fs: float) -> str:
    """``100.0 -> "100"``, ``128.5 -> "128p5"`` (§3)."""
    fs = float(fs)
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError(f"invalid sampling rate {fs!r}")
    if fs == int(fs):
        return str(int(fs))
    return repr(fs).replace(".", "p")


def parse_fs_token(tok: str) -> float:
    return float(tok.replace("p", "."))


def samples_per_epoch(fs: float, epoch_sec: float = EPOCH_SEC) -> int:
    """Samples in one stored row; ``round`` like ``BaseDataset._epoch_and_run_pipeline``."""
    return int(round(float(epoch_sec) * float(fs)))


def dataset_row_sec(ds) -> float:
    """Seconds of signal in one stored row of ``ds``.

    Equals ``epoch_length_sec`` except for datasets that pad shorter scoring epochs to a longer
    output window (MASS SS2/SS4/SS5: 20-s epochs, 30-s rows on a 20-s stride, ``OUTPUT_EPOCH_SEC``).
    The epoch stride used by the window arithmetic stays ``epoch_length_sec``.
    """
    ep = float(ds.epoch_length_sec)
    out = getattr(ds, "OUTPUT_EPOCH_SEC", None)
    return float(out) if out else ep


def provenance_row_sec(provenance: dict) -> float:
    """Row length of a profile: ``row_sec`` when stored (only when it differs), else ``epoch_sec``."""
    return float(provenance.get("row_sec") or provenance.get("epoch_sec", EPOCH_SEC))


def dataset_row_origin(ds) -> float:
    """Seconds from recording start to the scored epoch of row 0 (§5.1).

    0 for plain datasets. Padded-row datasets (MASS SS2/SS4/SS5) skip the first scoring epoch
    (``range(1, n-1)`` windows, ``labels[1:-1]``), so row ``r`` holds scoring epoch ``r+1``: the
    origin is one ``epoch_length_sec`` (20 s). Measured on all 85 v1 MASS 20-s nights (T7).
    """
    ep = float(ds.epoch_length_sec)
    return ep if dataset_row_sec(ds) != ep else 0.0


def provenance_row_origin(provenance: dict) -> float:
    """``row_origin_sec`` of a profile (stored only when non-zero)."""
    return float(provenance.get("row_origin_sec") or 0.0)


def rows_from_1d(
    x: np.ndarray,
    fs: float,
    epoch_sec: float,
    row_sec: Optional[float] = None,
    origin: float = 0.0,
) -> np.ndarray:
    """Cut a full-night 1-D signal into stored rows ``(n_rows, fs*row_sec)`` (§5.1).

    Plain rows (``row == ep``, ``origin == 0``): a reshape of consecutive epochs, the tail that does
    not fill a row dropped. Padded rows (MASS SS2/SS4/SS5): row ``r`` spans
    ``[o - p + r*ep, o - p + r*ep + row)`` with ``p = (row - ep)/2``, the same rows as the v1
    padded-window channels; only rows that fit entirely inside the signal are kept.
    """
    ep = float(epoch_sec)
    row = float(row_sec or ep)
    sps = samples_per_epoch(fs, row)
    x = np.asarray(x)
    if row == ep and not origin:
        return x[: (x.size // sps) * sps].reshape(-1, sps)
    start0 = float(origin) - (row - ep) / 2.0
    if start0 < 0:
        raise ValueError(f"padded rows start before the recording ({start0} s)")
    step = ep * float(fs)
    first = start0 * float(fs)
    if abs(step - round(step)) > 1e-6 or abs(first - round(first)) > 1e-6:
        raise ValueError(f"row grid not on the sample grid at fs={fs}")
    step, first = int(round(step)), int(round(first))
    n = (x.size - first - sps) // step + 1 if x.size >= first + sps else 0
    if n <= 0:
        return np.empty((0, sps), dtype=x.dtype)
    starts = first + step * np.arange(n)
    return np.lib.stride_tricks.sliding_window_view(x, sps)[starts]


def window_rows(
    window_s, epoch_sec: float, row_sec: Optional[float] = None, origin: float = 0.0
) -> Tuple[int, int]:
    """Unclipped row range ``[lo, hi)`` whose signal span overlaps ``window_s`` (§5.1).

    Row ``r`` holds scoring epoch ``[o + r*ep, o + (r+1)*ep)`` padded by ``p = (row - ep)/2`` on
    each side. ``lo`` = first row ending after ``w0``, ``hi`` = one past the last row starting
    before ``w1``. With ``o = p = 0`` this is ``floor(w0/ep)``, ``ceil(w1/ep)``.
    """
    ep = float(epoch_sec)
    row = float(row_sec) if row_sec else ep
    w0, w1 = float(window_s[0]), float(window_s[1])
    if origin == 0.0 and row == ep:
        return int(math.floor(w0 / ep)), int(math.ceil(w1 / ep))
    pad = (row - ep) / 2.0
    lo = int(math.floor((w0 - origin - ep - pad) / ep)) + 1
    hi = int(math.ceil((w1 - origin + pad) / ep))
    return lo, hi


def shard_name(channel: str, fs: float, shard: int = 0) -> str:
    """``("EMG", 200, 0) -> "EMG@200.f16.npy"``, ``("EMG", 200, 1) -> "EMG@200.f16.001.npy"``."""
    if channel not in CHANNELS:
        raise ValueError(f"unknown v2 channel {channel!r}; expected one of {CHANNELS}")
    base = f"{channel}@{fs_token(fs)}.f16"
    if shard == 0:
        return base + ".npy"
    if not 0 < shard < 1000:
        raise ValueError(f"shard number out of range: {shard}")
    return f"{base}.{shard:03d}.npy"


def parse_shard_name(name: str) -> Optional[Tuple[str, float, int]]:
    """Inverse of :func:`shard_name`; None when ``name`` is not a shard file."""
    m = _SHARD_RE.match(name)
    if m is None or m.group("ch") not in CHANNELS:
        return None
    return m.group("ch"), parse_fs_token(m.group("fs")), int(m.group("shard") or 0)


def partial_name(name: str) -> str:
    return f".{name}{PARTIAL_SUFFIX}"


def profile_hash(
    items: Iterable[Tuple[str, str, Iterable[str]]],
    epoch_sec: float = EPOCH_SEC,
    night_margin_sec: float = 1800.0,
) -> str:
    """``p-<hash12>`` of a user profile (§5.3).

    ``items`` = ``(channel, source channel request, pipeline.spec())`` triples.
    """
    payload = {
        "items": sorted([c, str(r), list(s)] for c, r, s in items),
        "epoch_sec": float(epoch_sec),
        "night_margin_sec": float(night_margin_sec),
    }
    h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return f"p-{h[:12]}"
