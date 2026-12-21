"""Reader of a cache v2 profile (``docs/CACHE_V2_SPEC.md`` §4, §5.1, §7).

``CacheV2`` reads one ``<root>/<dataset>/<profile>/`` folder without any raw data:

- ``subjects``: kept subject ids (excluded ones dropped), in the canonical order of the selected
  variant;
- ``signal(subject, channel)``: read-only float16 memmap view ``(n_epochs, fs*30)`` plus ``fs``;
- ``labels(subject)``: int8 view ``(n_epochs,)`` (on-disk labels, no runtime trim);
- ``events(subject)``: event dicts with times relative to the window start;
- ``splits(fold)``, ``header(subject)``, ``external_meta(subject)``, ``has_channel``.

Handles: one memmap per shard file per process, opened lazily; a process id check reopens them
after ``fork`` and they are dropped on pickling (spawned workers reopen them).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from physioex.data.cache_v2.index import IndexSchemaError, load_index, validate_index
from physioex.data.cache_v2.layout import (
    CHANNELS,
    DEFAULT_PROFILE,
    EPOCH_SEC,
    EVENTS_FILE,
    INDEX_FILE,
    LABELS_FILE,
    REQUEST_TO_CHANNEL,
    profile_dir,
)


class CacheOnlyError(RuntimeError):
    """An item needed in cache-only mode is not in the v2 cache (or the raw data was touched).

    ``item`` names what is missing: ``"profile"``, ``"index"``, ``"header"``, ``"labels"``,
    ``"channel EEG"``, ``"raw access (_read_subject_channel)"``, ...
    """

    def __init__(
        self,
        dataset: Optional[str],
        subject: Optional[str],
        item: str,
        detail: str = "",
    ):
        self.dataset = dataset
        self.subject = subject
        self.item = item
        self.detail = detail
        where = f"dataset={dataset!r}"
        if subject is not None:
            where += f", subject={subject!r}"
        msg = f"cache-only: {item} not available from the v2 cache ({where})"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)

    def __reduce__(self):  # picklable across DataLoader workers
        return (
            CacheOnlyError,
            (self.dataset, self.subject, self.item, self.detail),
        )


def _canonical_channel(channel: str) -> str:
    """``"EEG_clean" -> "EEG"``; stored names pass through."""
    return REQUEST_TO_CHANNEL.get(channel, channel)


def _ordered(names) -> List[str]:
    """Fixed channels in :data:`CHANNELS` order, then ``eeg_multi`` derivations sorted by name."""
    names = set(names)
    return [c for c in CHANNELS if c in names] + sorted(
        n for n in names if n not in CHANNELS
    )


class CacheV2:
    """One v2 profile folder, opened read-only.

    Args:
        dataset: v2 folder key (``v2_dataset_key``).
        profile: ``"clean"``, ``"eeg_multi"`` or ``"p-<hash12>"``.
        root: v2 root (default ``$PHYSIOEX_CACHE_DIR/v2``).
        variant: ``DATASET_NAME`` of a variant listed in ``index["variants"]``; None or the folder
            key selects the default variant (every subject of the folder).
        strict_variant: raise when ``variant`` is not listed; otherwise fall back to the default
            variant (alias datasets such as cardioresp ``*_wear`` that only rename the cache).
        labels_revision: ``LABELS_REVISION`` of the dataset class; a higher value than the index's
            makes the whole profile stale (§4) and raises.
    """

    def __init__(
        self,
        dataset: str,
        profile: str = DEFAULT_PROFILE,
        root: Optional[os.PathLike] = None,
        variant: Optional[str] = None,
        strict_variant: bool = True,
        labels_revision: Optional[int] = None,
    ):
        self.dataset = str(dataset)
        self.profile = str(profile)
        self.root = profile_dir(root, self.dataset, self.profile)
        if not (self.root / INDEX_FILE).exists():
            what = "profile" if not self.root.exists() else "index"
            raise CacheOnlyError(
                self.dataset,
                None,
                f"{what} {self.profile!r}",
                f"{self.root / INDEX_FILE} does not exist",
            )
        try:
            idx = load_index(self.root, validate=False)
            validate_index(idx, self.root)
        except (IndexSchemaError, ValueError, KeyError, OSError) as exc:
            raise CacheOnlyError(
                self.dataset,
                None,
                "index",
                f"{self.root / INDEX_FILE} is invalid ({type(exc).__name__}: {exc})",
            ) from exc
        self.index = idx
        self.provenance: Dict[str, Any] = dict(idx.get("provenance", {}))
        #: ``{channel: recipe hash, "labels": hash}`` (§4.1); None for an index written before 2.2
        #: (add it with ``python -m physioex.data.cache_v2.reindex --root <profile>``).
        self.channel_spec: Optional[Dict[str, str]] = self.provenance.get(
            "channel_spec"
        )
        self.epoch_sec = float(self.provenance.get("epoch_sec", EPOCH_SEC))
        self.labels_revision = int(self.provenance.get("labels_revision", 1))
        if labels_revision is not None and int(labels_revision) > self.labels_revision:
            raise CacheOnlyError(
                self.dataset,
                None,
                f"labels at revision {int(labels_revision)}",
                f"the profile was built with labels_revision={self.labels_revision} "
                f"(stale: rebuild it)",
            )

        self._entries: Dict[str, Dict[str, Any]] = {s["id"]: s for s in idx["subjects"]}
        kept = {sid for sid, s in self._entries.items() if s.get("excluded") is None}
        variants = idx.get("variants", {}) or {}
        if variant is None or variant == idx.get("dataset", self.dataset):
            self.variant = idx.get("dataset", self.dataset)
            order = [s["id"] for s in idx["subjects"]]
            self._splits = idx["splits"]
            self.variant_fallback = False
        elif variant in variants:
            self.variant = variant
            order = list(variants[variant]["subjects"])
            self._splits = variants[variant]["splits"]
            self.variant_fallback = False
        elif strict_variant:
            raise CacheOnlyError(
                self.dataset,
                None,
                f"variant {variant!r}",
                f"index lists variants {sorted(variants)}",
            )
        else:
            self.variant = idx.get("dataset", self.dataset)
            order = [s["id"] for s in idx["subjects"]]
            self._splits = idx["splits"]
            self.variant_fallback = True
        #: Kept subject ids, canonical order of the selected variant.
        self.subjects: List[str] = [sid for sid in order if sid in kept]
        self._in_variant = set(self.subjects)
        #: Every subject id of the variant, excluded ones included.
        self.all_subjects: List[str] = list(order)

        self._pid: Optional[int] = None
        self._mm: Dict[str, np.ndarray] = {}
        self._events: Optional[List[List[Dict[str, Any]]]] = None

    # ------------------------------------------------------------------
    # pickling / fork
    # ------------------------------------------------------------------

    def __getstate__(self):
        st = dict(self.__dict__)
        st["_mm"] = {}
        st["_pid"] = None
        return st

    def _handles(self) -> Dict[str, np.ndarray]:
        pid = os.getpid()
        if self._pid != pid:
            self._mm = {}
            self._pid = pid
        return self._mm

    def _memmap(self, name: str) -> np.ndarray:
        mm = self._handles()
        arr = mm.get(name)
        if arr is None:
            path = self.root / name
            try:
                arr = np.load(path, mmap_mode="r")
            except OSError as exc:
                raise CacheOnlyError(
                    self.dataset, None, f"file {name}", str(exc)
                ) from exc
            mm[name] = arr
        return arr

    # ------------------------------------------------------------------
    # subjects
    # ------------------------------------------------------------------

    def entry(self, subject: str) -> Dict[str, Any]:
        """Index entry of a kept subject of the selected variant."""
        e = self._entries.get(subject)
        if e is None or subject not in self._in_variant:
            if e is not None and e.get("excluded") is not None:
                raise CacheOnlyError(
                    self.dataset, subject, "subject", f"excluded: {e['excluded']}"
                )
            raise CacheOnlyError(
                self.dataset,
                subject,
                "subject",
                "not in the index (variant " f"{self.variant!r})",
            )
        return e

    def excluded(self) -> Dict[str, str]:
        """``{subject: reason}`` of the excluded subjects of the selected variant."""
        return {
            sid: self._entries[sid]["excluded"]
            for sid in self.all_subjects
            if self._entries[sid].get("excluded") is not None
        }

    def header(self, subject: str) -> Dict[str, Any]:
        h = self.entry(subject).get("header") or {}
        if not h:
            raise CacheOnlyError(self.dataset, subject, "header")
        return dict(h)

    def external_meta(self, subject: str) -> Dict[str, Any]:
        return dict(self.entry(subject).get("external_meta") or {})

    def window(self, subject: str) -> Dict[str, Any]:
        """``{"rec_first_epoch", "n_epochs", "window_s"}``."""
        return dict(self.entry(subject)["window"])

    def n_epochs(self, subject: str) -> int:
        return int(self.entry(subject)["window"]["n_epochs"])

    def clean_level(self, subject: str) -> Optional[str]:
        return self.entry(subject).get("clean_level")

    # ------------------------------------------------------------------
    # splits
    # ------------------------------------------------------------------

    @property
    def folds(self) -> List[int]:
        return sorted(int(f) for f in self._splits)

    def splits(self, fold: int = 0) -> Tuple[List[str], List[str], List[str]]:
        """``(train, valid, test)`` stored at build time, restricted to kept subjects."""
        sp = self._splits.get(str(int(fold)))
        if sp is None:
            raise CacheOnlyError(
                self.dataset,
                None,
                f"splits of fold {int(fold)}",
                f"index stores folds {self.folds}",
            )
        keep = self._in_variant
        return tuple([sid for sid in sp[k] if sid in keep] for k in ("train", "valid", "test"))  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # channels
    # ------------------------------------------------------------------

    def channels(self, subject: Optional[str] = None) -> List[str]:
        """Stored channel names of one subject, or of the whole profile (any subject)."""
        if subject is not None:
            return _ordered(self.entry(subject)["channels"])
        seen = set()
        for sid in self.subjects:
            seen.update(self._entries[sid]["channels"])
        return _ordered(seen)

    def profile_channels(self) -> List[str]:
        """Channels the profile was built with: stored for a subject or recorded as absent."""
        seen = set()
        for sid in self.subjects:
            e = self._entries[sid]
            seen.update(e["channels"])
            seen.update(e.get("absent", {}) or {})
        return _ordered(seen)

    def has_channel(self, subject: str, channel: str) -> bool:
        return _canonical_channel(channel) in self.entry(subject)["channels"]

    def channel_fs(self, subject: str, channel: str) -> float:
        ch = _canonical_channel(channel)
        e = self.entry(subject)["channels"].get(ch)
        if e is None:
            raise CacheOnlyError(
                self.dataset, subject, f"channel {ch}", self._absent_why(subject, ch)
            )
        return float(e["fs"])

    def _absent_why(self, subject: str, ch: str) -> str:
        reason = (self._entries[subject].get("absent") or {}).get(ch)
        if reason:
            return f"absent ({reason})"
        if ch not in self.profile_channels():
            return f"profile {self.profile!r} was not built with it"
        return "not produced for this subject"

    def signal(self, subject: str, channel: str) -> Tuple[np.ndarray, float]:
        """Read-only float16 memmap view ``(n_epochs, fs*30)`` and its sampling rate."""
        ch = _canonical_channel(channel)
        e = self.entry(subject)["channels"].get(ch)
        if e is None:
            raise CacheOnlyError(
                self.dataset, subject, f"channel {ch}", self._absent_why(subject, ch)
            )
        arr = self._memmap(e["file"])
        off, n = int(e["offset"]), int(e["n"])
        return arr[off : off + n], float(e["fs"])

    # ------------------------------------------------------------------
    # labels / events
    # ------------------------------------------------------------------

    def labels(self, subject: str) -> np.ndarray:
        """int8 view ``(n_epochs,)`` of the stored labels (no runtime trim)."""
        lab = self.entry(subject)["labels"]
        arr = self._memmap(LABELS_FILE)
        off, n = int(lab["offset"]), int(lab["n"])
        return arr[off : off + n]

    def _event_lines(self) -> List[List[Dict[str, Any]]]:
        if self._events is None:
            path = self.root / EVENTS_FILE
            try:
                lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
            except OSError as exc:
                raise CacheOnlyError(self.dataset, None, "events", str(exc)) from exc
            self._events = [json.loads(ln).get("events", []) for ln in lines]
        return self._events

    def events_original(self, subject: str) -> List[Dict[str, Any]]:
        """Event dicts with their original times (seconds from the recording start)."""
        e = self.entry(subject)
        lines = self._event_lines()
        i = int(e["events_line"])
        if i >= len(lines):
            raise CacheOnlyError(self.dataset, subject, "events", f"line {i} missing")
        return [dict(d) for d in lines[i]]

    def events(self, subject: str) -> List[Dict[str, Any]]:
        """Event dicts with ``onset_sec`` relative to ``rec_first_epoch * epoch_sec`` (v1 convention).

        ``row_origin_sec`` is not added: v1 maps events to rows from t=0 on the stride, and the
        cache-only path reproduces v1. On padded-row datasets (MASS 20-s) that attaches an event one
        row before the row holding its scoring epoch (a v1 property, reported by T7, not changed).

        Events entirely outside the window are kept (negative onsets, or onsets past the window
        end), as in ``events.jsonl``; ``map_events_to_epochs`` drops them per epoch.
        """
        shift = int(self.entry(subject)["window"]["rec_first_epoch"]) * self.epoch_sec
        out = []
        for d in self.events_original(subject):
            d["onset_sec"] = float(d["onset_sec"]) - shift
            out.append(d)
        return out

    def events_source(self, subject: str) -> Optional[bool]:
        """Whether the event annotation file existed at build time (None when not recorded)."""
        v = self.entry(subject).get("events_source")
        return None if v is None else bool(v)

    def __repr__(self) -> str:
        return (
            f"CacheV2({self.dataset!r}, profile={self.profile!r}, variant={self.variant!r}, "
            f"subjects={len(self.subjects)}, root={str(self.root)!r})"
        )
