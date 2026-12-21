"""``index.json`` of a cache v2 profile (``docs/CACHE_V2_SPEC.md`` §4): types, atomic I/O, validation."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from physioex.data.cache_v2.layout import (
    INDEX_FILE,
    is_stored_channel,
    parse_shard_name,
)

SCHEMA = "physioex-cache-v2"
SCHEMA_VERSION = 1


class IndexSchemaError(ValueError):
    """``index.json`` does not follow the v2 schema."""


class ChannelEntry(TypedDict):
    file: str
    offset: int
    n: int
    fs: float


class WindowEntry(TypedDict):
    rec_first_epoch: int
    n_epochs: int
    window_s: List[float]


class LabelsEntry(TypedDict):
    offset: int
    n: int


class SubjectEntry(TypedDict, total=False):
    id: str
    excluded: Optional[str]
    external_meta: Dict[str, Any]
    header: Dict[str, Any]
    window: WindowEntry
    labels: LabelsEntry
    channels: Dict[str, ChannelEntry]
    clean_level: Optional[str]
    events_line: int
    absent: Dict[str, str]


class Provenance(TypedDict, total=False):
    physioex_version: str
    physioex_sha: Optional[str]
    cleaner_spec: Optional[str]
    pipe_hash: Optional[str]
    pipe_spec: List[str]
    dtype: str
    labels_revision: int
    epoch_sec: float
    night_margin_sec: float
    source: str
    cardioresp_spec: Optional[Dict[str, Any]]
    channel_spec: Dict[str, str]


class CacheIndex(TypedDict):
    schema: str
    schema_version: int
    dataset: str
    profile: str
    created_utc: str
    provenance: Provenance
    raw_fingerprint: Dict[str, int]
    subjects: List[SubjectEntry]
    splits: Dict[str, Dict[str, List[str]]]
    n_folds: int


_TOP_KEYS = (
    "schema",
    "schema_version",
    "dataset",
    "profile",
    "created_utc",
    "provenance",
    "raw_fingerprint",
    "subjects",
    "splits",
    "n_folds",
)


def _fail(msg: str) -> None:
    raise IndexSchemaError(msg)


def validate_index(idx: Dict[str, Any], root: Optional[Path] = None) -> None:
    """Raise :class:`IndexSchemaError` when ``idx`` breaks the §4 rules.

    With ``root`` (the profile folder) also checks that every referenced shard exists and that
    the referenced rows lie inside it (reads only the ``.npy`` headers).
    """
    for k in _TOP_KEYS:
        if k not in idx:
            _fail(f"missing top-level key {k!r}")
    if idx["schema"] != SCHEMA:
        _fail(f"schema {idx['schema']!r} != {SCHEMA!r}")
    if int(idx["schema_version"]) != SCHEMA_VERSION:
        _fail(f"unsupported schema_version {idx['schema_version']!r}")
    if not isinstance(idx["subjects"], list):
        _fail("subjects must be a list")
    cs = (idx.get("provenance") or {}).get("channel_spec")
    if cs is not None:
        if not isinstance(cs, dict) or not all(
            isinstance(v, str)
            and (is_stored_channel(k, idx.get("profile")) or k == "labels")
            for k, v in cs.items()
        ):
            _fail(
                f"provenance.channel_spec must map channel names to strings: {cs!r:.200}"
            )
    seen = set()
    lines = set()
    label_spans = []
    shard_rows: Dict[str, int] = {}
    for s in idx["subjects"]:
        sid = s.get("id")
        if not isinstance(sid, str) or not sid:
            _fail(f"subject without id: {s!r:.200}")
        if sid in seen:
            _fail(f"duplicate subject id {sid!r}")
        seen.add(sid)
        if "excluded" not in s:
            _fail(f"{sid}: missing 'excluded'")
        if s["excluded"] is not None:
            if not isinstance(s["excluded"], str):
                _fail(f"{sid}: excluded must be a string or null")
            for k in ("window", "labels", "channels", "events_line"):
                if k in s:
                    _fail(f"{sid}: excluded subject must not carry {k!r}")
            continue
        for k in ("window", "labels", "channels", "events_line"):
            if k not in s:
                _fail(f"{sid}: kept subject without {k!r}")
        w, lab = s["window"], s["labels"]
        n = int(w["n_epochs"])
        if n <= 0 or int(w["rec_first_epoch"]) < 0 or len(w["window_s"]) != 2:
            _fail(f"{sid}: invalid window {w!r}")
        if int(lab["n"]) != n or int(lab["offset"]) < 0:
            _fail(f"{sid}: labels {lab!r} do not match n_epochs={n}")
        label_spans.append((int(lab["offset"]), n))
        if s["events_line"] in lines:
            _fail(f"{sid}: duplicate events_line {s['events_line']}")
        lines.add(s["events_line"])
        for ch, e in s["channels"].items():
            if not is_stored_channel(ch, idx.get("profile")):
                _fail(f"{sid}: unknown channel {ch!r}")
            parsed = parse_shard_name(e["file"])
            if parsed is None or parsed[0] != ch or parsed[1] != float(e["fs"]):
                _fail(
                    f"{sid}: channel {ch} file {e['file']!r} does not match fs={e['fs']}"
                )
            if int(e["n"]) != n or int(e["offset"]) < 0:
                _fail(f"{sid}: channel {ch} n/offset {e!r} invalid")
            end = int(e["offset"]) + n
            shard_rows[e["file"]] = max(shard_rows.get(e["file"], 0), end)
        for ch in s.get("absent", {}):
            if ch in s["channels"]:
                _fail(f"{sid}: channel {ch} both stored and absent")
    if sorted(lines) != list(range(len(lines))):
        _fail("events_line values must be 0..n_kept-1")
    label_spans.sort()
    for (o1, n1), (o2, _n2) in zip(label_spans, label_spans[1:]):
        if o1 + n1 > o2:
            _fail("overlapping label spans")
    for f, sp in idx["splits"].items():
        int(f)
        for part in ("train", "valid", "test"):
            if part not in sp:
                _fail(f"split {f} without {part!r}")
    for name, v in idx.get("variants", {}).items():
        missing = [x for x in v.get("subjects", []) if x not in seen]
        if missing or "splits" not in v:
            _fail(f"variant {name!r}: unknown subjects {missing[:3]} or no splits")
    if root is not None:
        import numpy as np

        root = Path(root)
        for f, rows in shard_rows.items():
            p = root / f
            if not p.exists():
                _fail(f"missing shard {f}")
            arr = np.load(p, mmap_mode="r")
            if arr.dtype != np.float16 or arr.ndim != 2 or arr.shape[0] < rows:
                _fail(
                    f"shard {f}: dtype/shape {arr.dtype}{arr.shape} cannot hold {rows} rows"
                )
            del arr


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` through a temporary file, ``fsync`` and ``os.replace``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        um = os.umask(0)
        os.umask(um)
        os.fchmod(fd, 0o666 & ~um)  # mkstemp creates 0600: give the usual permissions
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def save_index(profile_root: Path, idx: Dict[str, Any]) -> Path:
    """Validate and atomically write ``<profile_root>/index.json``."""
    validate_index(idx)
    path = Path(profile_root) / INDEX_FILE
    atomic_write_text(
        path, json.dumps(idx, indent=1, sort_keys=False, default=_json_default)
    )
    return path


def load_index(profile_root: Path, validate: bool = True) -> CacheIndex:
    path = Path(profile_root) / INDEX_FILE
    with open(path) as f:
        idx = json.load(f)
    if validate:
        validate_index(idx)
    return idx


def _json_default(o: Any) -> Any:
    import numpy as np

    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o).__name__}")
