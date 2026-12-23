"""Writer of the physioex cache v2 (``docs/CACHE_V2_SPEC.md`` §5-§6).

Three pieces, usable separately (the v1 converter reuses the last two):

* :func:`plan_dataset` -- cheap pass over a ``BaseDataset``: per subject the night window (§5.1),
  the labels sliced to it, the sampling rate of every channel, header, external metadata, raw
  fingerprint, and the splits of every fold. :func:`make_subject_plan` is the §5.1 arithmetic on its
  own, for callers that bring their own window (the converter uses the stored v1 ``window_s``).
* :class:`SubjectSource` -- produces the **full-night, already scaled** float32 signals of one subject.
  :class:`DatasetSource` computes them through the dataset's clean path (NightCleaner night +
  ``clean_pipelines()``, exactly as v1). Slicing, the float16 cast and the absent rule are done by the
  writer, never by a source.
* :func:`write_dataset` -- preallocates every shard (``np.lib.format.open_memmap`` under a temporary
  name), lets workers write disjoint slices in place, then renames the shards and writes
  ``events.jsonl``, ``index.json`` and ``MANIFEST.sha256``. ``append=True`` adds new subjects in
  ``.<NNN>`` shards without touching the existing ones.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import multiprocessing as mp
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from physioex.data.cache_v2.channel_spec import merge_on_append, plan_channel_spec
from physioex.data.cache_v2.index import (
    SCHEMA,
    SCHEMA_VERSION,
    _json_default,
    atomic_write_text,
    load_index,
    save_index,
    validate_index,
)
from physioex.data.cache_v2.layout import (
    CARDIORESP_CHANNELS,
    CHANNEL_TO_REQUEST,
    DEFAULT_PROFILE,
    EPOCH_SEC,
    EVENTS_FILE,
    INDEX_FILE,
    LABELS_FILE,
    MANIFEST_FILE,
    NIGHT_CLEANER_CHANNELS,
    PARTIAL_SUFFIX,
    REQUEST_TO_CHANNEL,
    parse_shard_name,
    partial_name,
    profile_dir,
    profile_hash,
    v2_dataset_key,
    samples_per_epoch,
    dataset_row_origin,
    dataset_row_sec,
    provenance_row_origin,
    provenance_row_sec,
    rows_from_1d,
    shard_name,
    window_rows,
)

logger = logging.getLogger(__name__)

#: §5.5 flat rule thresholds.
FLAT_STD = 1e-3
FLAT_EPOCH_FRAC = 0.20
#: Flat threshold in quantisation steps of the source signal (see :func:`flat_check`). Half a
#: step: a signal confined to two neighbouring levels has std sqrt(p(1-p)) steps, below 0.5
#: unless it splits its time exactly evenly; noise over three or more levels can exceed it.
#: One step drops coarsely quantised belts that still carry breathing (8-bit SHHS belts).
FLAT_LSB = 0.5
#: Name of the flat rule, recorded in the index provenance.
FLAT_RULE = "lsb-0.5-header+content-resp0.2-pulse2"
#: ``excluded`` prefixes of entries that ``write_dataset(append=True)`` fills in place.
FILLABLE_PREFIXES = ("rebuild:", "failed:")
#: ``excluded`` prefix of a night whose every planned channel came out absent (flat or not produced).
NO_SIGNAL = "no_signal"


#: ``brain_absent`` value of a kept night whose recording has no EEG/EOG/EMG label the montage lists.
NO_MONTAGE_MATCH = "no_montage_match"
BRAIN_CHANNELS = ("EEG", "EOG", "EMG")


def mark_unresolved(sp: "SubjectPlan", wanted: Sequence[str]) -> "SubjectPlan":
    """Make a kept night with nothing to store explicit (2.2.3).

    No planned channel at all: excluded as ``no_signal`` (it used to be kept with no channels).
    Brain channels requested but none planned while other channels are: kept, with
    ``brain_absent = "no_montage_match"`` in its index entry (cardio-only night).
    """
    if sp.excluded is not None:
        return sp
    if not sp.channels:
        sp.excluded = f"{NO_SIGNAL}: no channel resolved from the recording"
        return sp
    want_brain = [c for c in BRAIN_CHANNELS if c in wanted]
    if want_brain and not any(c in sp.channels for c in want_brain):
        sp.extra["brain_absent"] = NO_MONTAGE_MATCH
    return sp


def no_signal_reason(absent: Mapping[str, str]) -> str:
    """``excluded`` value of a night with no written channel, from its absent reasons."""
    why = ", ".join(f"{ch} {r}" for ch, r in sorted(absent.items()))
    return f"{NO_SIGNAL}: {why or 'no channel'}"[:300]


class LimitExceededError(RuntimeError):
    """The estimated size or file count of a write exceeds the caller's limits (§6.5)."""


# ----------------------------------------------------------------------------------------------
# Sources
# ----------------------------------------------------------------------------------------------


@dataclass
class ChannelSignal:
    """One full-night channel produced by a :class:`SubjectSource`.

    ``data``: float32 ``(n_rec_epochs, fs*30)`` (or 1-D, cut to whole epochs by the writer), already
    scaled over the whole night (§5.2). ``unscaled``: optional 1-D signal before scaling, at ``fs``;
    when given (cardiorespiratory channels) the writer applies the §5.5 flat rule to it.
    ``absent``: the source already decided the channel is absent (reason string).
    """

    data: Optional[np.ndarray]
    fs: float
    unscaled: Optional[np.ndarray] = None
    absent: Optional[str] = None
    #: quantisation step of the source signal in the units of ``unscaled`` (None: unknown)
    quantum: Optional[float] = None


SignalLike = Union[ChannelSignal, Tuple[np.ndarray, float]]


class SubjectSource:
    """Producer of one subject's full-night scaled signals (abstract)."""

    def channel_fs(self, subject_id: str) -> Dict[str, float]:
        """Stored channel name -> stored fs, for the plan pass (cheap: no signal read)."""
        raise NotImplementedError

    def signals(self, subject_id: str) -> Mapping[str, SignalLike]:
        """Stored channel name -> full-night scaled signal (:class:`ChannelSignal` or ``(x, fs)``)."""
        raise NotImplementedError

    def events(self, subject_id: str) -> List[Dict[str, Any]]:
        """Events as dicts (``physioex.data.events.event_to_dict``), original times."""
        return []

    def events_source(self, subject_id: str) -> Optional[bool]:
        """``True``: the event source existed; ``False``: the dataset has an event reader but the source
        was missing; ``None``: the dataset has no event reader. Stored as is in the index."""
        return None

    def window_s(self, subject_id: str) -> Optional[Tuple[float, float]]:
        """Window the signals were cleaned with, when it is fixed by stored data (v1 NIGHT cache).

        None: the signals are cleaned now, with the dataset's current ``_night_window``.
        """
        return None

    def subject_info(self, subject_id: str) -> Dict[str, Any]:
        """Extra per-subject fields known after :meth:`signals` (e.g. ``clean_level``)."""
        return {}


def cardioresp_clean_outputs(
    dataset, spec, requests: Sequence[str]
) -> Dict[str, ChannelSignal]:
    """Hook for ``ECG_clean``/``PPG_clean``/``THX_clean``/``ABD_clean`` (§5.4).

    See :func:`physioex.data.cleaning.cardioresp.cardioresp_clean_outputs` (imported lazily: that
    module imports :class:`ChannelSignal` from here).
    """
    from physioex.data.cleaning import cardioresp

    return cardioresp.cardioresp_clean_outputs(dataset, spec, requests)


def cardioresp_channel_fs(dataset, spec, requests: Sequence[str]) -> Dict[str, float]:
    """Plan-pass companion of :func:`cardioresp_clean_outputs`: stored (native) fs, header only."""
    from physioex.data.cleaning import cardioresp

    return cardioresp.cardioresp_channel_fs(dataset, spec, requests)


class DatasetSource(SubjectSource):
    """Default source: the dataset's clean path, bit-identical to the v1 clean cache.

    For the NightCleaner channels: ``dataset._clean_night(spec)`` (reads the v1 ``NIGHT_<tag>`` cache
    when present), then the channel pipeline (``clean_pipelines()`` by default) through
    ``dataset._epoch_and_run_pipeline`` on the full night -- the same calls ``_load_or_compute_channel``
    makes, without its cache read/write.

    The dataset must have been built with the requested clean channels in ``channels`` (so that
    ``_resolved`` holds them), e.g. ``channels=list(CLEAN_CHANNELS)``.
    """

    def __init__(
        self,
        dataset,
        requests: Optional[Sequence[str]] = None,
        pipelines: Optional[Dict] = None,
    ):
        from physioex.data.steps.normalize import clean_pipelines

        self.ds = dataset
        if requests is None:
            requests = [CHANNEL_TO_REQUEST[c] for c in NIGHT_CLEANER_CHANNELS]
        for r in requests:
            if r not in REQUEST_TO_CHANNEL:
                raise ValueError(f"unsupported v2 channel request {r!r}")
        self.requests = list(requests)
        self.pipelines = dict(clean_pipelines())
        if pipelines:
            self.pipelines.update(pipelines)
        self._specs = {s.subject_id: s for s in dataset._subjects}
        self._info: Dict[str, Dict[str, Any]] = {}

    def _night_requests(self):
        return [
            r for r in self.requests if REQUEST_TO_CHANNEL[r] in NIGHT_CLEANER_CHANNELS
        ]

    def _cardio_requests(self):
        return [
            r for r in self.requests if REQUEST_TO_CHANNEL[r] in CARDIORESP_CHANNELS
        ]

    def _resolved_for(self, sid: str, request: str):
        try:
            i = list(self.ds.channels).index(request)
        except ValueError:
            return None
        res = self.ds._resolved.get(sid)
        return None if res is None else res[i]

    def channel_fs(self, subject_id: str) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for r in self._night_requests():
            rc = self._resolved_for(subject_id, r)
            if rc is None:
                continue
            fs_out = self.pipelines[r].compile(rc.fs_in).fs_out
            out[REQUEST_TO_CHANNEL[r]] = float(fs_out or rc.fs_in)
        cr = self._cardio_requests()
        if cr:
            out.update(cardioresp_channel_fs(self.ds, self._specs[subject_id], cr))
        return out

    def signals(self, subject_id: str) -> Dict[str, ChannelSignal]:
        ds, spec = self.ds, self._specs[subject_id]
        out: Dict[str, ChannelSignal] = {}
        reqs = [(r, self._resolved_for(subject_id, r)) for r in self._night_requests()]
        reqs = [(r, rc) for r, rc in reqs if rc is not None]
        if reqs:
            night = ds._clean_night(spec)
            # night_window_s: checked by the writer against the planned window, never stored
            self._info[subject_id] = {
                "clean_level": night.level,
                "night_window_s": (night.diagnostics or {}).get("window_s"),
            }
            for r, rc in reqs:
                if r not in night.outputs:
                    continue
                raw, fs = night.outputs[r]
                compiled = self.pipelines[r].compile(
                    rc.fs_in, header=ds._channel_header(spec, rc)
                )
                x = ds._epoch_and_run_pipeline(raw, fs, compiled, rc)
                out[REQUEST_TO_CHANNEL[r]] = ChannelSignal(
                    x, float(compiled.fs_out or fs)
                )
        cr = self._cardio_requests()
        if cr:
            out.update(cardioresp_clean_outputs(ds, spec, cr))
        return out

    def events(self, subject_id: str) -> List[Dict[str, Any]]:
        from physioex.data.events import events_to_dicts

        return events_to_dicts(self.ds._load_or_compute_events(self._specs[subject_id]))

    def events_source(self, subject_id: str) -> Optional[bool]:
        from physioex.data.base import BasePhysioDataset

        if type(self.ds)._read_subject_events is BasePhysioDataset._read_subject_events:
            return None  # the dataset class has no event reader
        # Heuristic: the events are read from the annotation file = label_path. Wrong where the events
        # live in another file (WSC ``.sco``, MASS extra event files): a per-dataset hook is needed there.
        lp = self._specs[subject_id].label_path
        return bool(lp is not None and Path(lp).exists())

    def window_s(self, subject_id: str) -> Optional[Tuple[float, float]]:
        """``diagnostics.window_s`` of the v1 NIGHT cache the clean night will be read from, if any."""
        ds = self.ds
        cleaner = ds.night_cleaner
        if not ds.cache_enabled or cleaner is None or not self._night_requests():
            return None
        tag = cleaner.spec().split(":")[1]
        key = getattr(ds, "clean_night_cache_name", None) or ds.DATASET_NAME
        mpath = ds.cache.signal_meta_path(key, subject_id, f"NIGHT_{tag}", "night")
        meta = ds.cache.load_json(mpath) if mpath.exists() else None
        if not meta or not meta.get("outputs"):
            return None
        w = (meta.get("diagnostics") or {}).get("window_s")
        return None if w is None else (float(w[0]), float(w[1]))

    def subject_info(self, subject_id: str) -> Dict[str, Any]:
        return dict(self._info.pop(subject_id, {}))


@contextlib.contextmanager
def readonly_v1_cache():
    """Make every v1 ``ChannelCache`` write a no-op (class level, inherited by forked workers).

    Used by the builder so that reading a dataset through its v1 cache (headers, labels, clean
    nights) never writes into ``cache/v1``.
    """
    from physioex.data.cache import ChannelCache

    saved = (ChannelCache.atomic_save_array, ChannelCache.save_json)
    _apply_readonly()
    try:
        yield
    finally:
        ChannelCache.atomic_save_array, ChannelCache.save_json = saved


def _no_save_array(self, path, data, meta):  # noqa: ARG001
    logger.debug("v1 write suppressed: %s", path)


def _no_save_json(self, path, obj):  # noqa: ARG001
    logger.debug("v1 write suppressed: %s", path)


def _apply_readonly() -> None:
    from physioex.data.cache import ChannelCache

    ChannelCache.atomic_save_array, ChannelCache.save_json = (
        _no_save_array,
        _no_save_json,
    )


def _readonly_active() -> bool:
    from physioex.data.cache import ChannelCache

    return ChannelCache.save_json is _no_save_json


# ----------------------------------------------------------------------------------------------
# Plan
# ----------------------------------------------------------------------------------------------


@dataclass
class SubjectPlan:
    id: str
    excluded: Optional[str] = None
    external_meta: Dict[str, Any] = field(default_factory=dict)
    header: Dict[str, Any] = field(default_factory=dict)
    rec_first_epoch: int = 0
    n_epochs: int = 0
    window_s: Optional[Tuple[float, float]] = None
    labels: Optional[np.ndarray] = None  # int8, sliced to the window
    channels: Dict[str, float] = field(default_factory=dict)  # channel -> fs
    raw_fingerprint: Dict[str, int] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)  # merged into the index entry

    @property
    def rec_end_epoch(self) -> int:
        return self.rec_first_epoch + self.n_epochs


@dataclass
class DatasetPlan:
    dataset: str
    profile: str
    subjects: List[SubjectPlan]
    splits: Dict[str, Dict[str, List[str]]]
    n_folds: int
    provenance: Dict[str, Any]
    source: Optional[SubjectSource] = None
    #: instance ``DATASET_NAME``; differs from ``dataset`` (the folder key) for HSP site/cohort variants
    variant: Optional[str] = None

    @property
    def kept(self) -> List[SubjectPlan]:
        return [s for s in self.subjects if s.excluded is None]

    def estimate_bytes(self) -> int:
        """§6.5 estimate: ``n_epochs x fs x 30 x 2`` bytes summed, plus the labels."""
        row = provenance_row_sec(self.provenance)
        total = 0
        for s in self.kept:
            total += s.n_epochs
            for fs in s.channels.values():
                total += s.n_epochs * samples_per_epoch(fs, row) * 2
        return total


def make_subject_plan(
    subject_id: str,
    labels: Optional[np.ndarray],
    window_s: Optional[Tuple[float, float]],
    n_signal_epochs: int,
    channels: Dict[str, float],
    epoch_sec: float = EPOCH_SEC,
    row_sec: Optional[float] = None,
    row_origin: float = 0.0,
    **fields,
) -> SubjectPlan:
    """§5.1 for one subject: epoch range of ``window_s``, clipped to signal and labels; exclusions."""
    sp = SubjectPlan(id=subject_id, **fields)
    if labels is None or len(labels) == 0:
        sp.excluded = "no_labels"
        return sp
    labels = np.asarray(labels)
    if window_s is None or not np.any(labels > 0):
        sp.excluded = "no_sleep"
        return sp
    lo_w, hi_w = window_rows(window_s, epoch_sec, row_sec, row_origin)
    lo = max(0, lo_w)
    hi = min(
        hi_w,
        int(n_signal_epochs),
        int(len(labels)),
    )
    if hi <= lo:
        sp.excluded = "no_sleep"
        return sp
    sp.window_s = (float(window_s[0]), float(window_s[1]))
    sp.rec_first_epoch, sp.n_epochs = lo, hi - lo
    sp.labels = labels[lo:hi].astype(np.int8)
    # first / last non-wake (label > 0) epoch of the whole recording: the runtime
    # ``trim_excess_wake`` is anchored on them, and they can lie outside the window
    # (Sleep-EDF sleep before lights-off); cache-only trimming needs them to reproduce v1.
    nz = np.flatnonzero(labels > 0)
    sp.extra["nonwake_span"] = [int(nz[0]), int(nz[-1])]
    sp.channels = {c: float(f) for c, f in channels.items()}
    return sp


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, Path):
        return str(o)
    return o


def _raw_fingerprint(root: str, spec) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for p in (spec.edf_path, spec.label_path):
        if p is None:
            continue
        p = Path(p)
        try:
            size = p.stat().st_size
        except OSError:
            continue
        try:
            key = str(p.relative_to(root))
        except ValueError:
            key = str(p)
        out[key] = int(size)
    return out


def _physioex_sha() -> Optional[str]:
    here = Path(__file__).resolve().parent
    try:
        r = subprocess.run(
            ["git", "-C", str(here), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return (r.stdout.strip() or None) if r.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def plan_dataset(
    dataset,
    profile: str = DEFAULT_PROFILE,
    channels: Optional[Sequence[str]] = None,
    source: Optional[SubjectSource] = None,
    n_folds: Optional[int] = None,
    pipelines: Optional[Dict] = None,
) -> DatasetPlan:
    """Plan pass over ``dataset`` (a ``BasePhysioDataset`` built with the clean channel requests).

    ``channels``: requests (``"EEG_clean"``, ...) or stored names (``"EEG"``); default the six
    NightCleaner channels. ``pipelines``: ``{request: PreprocessingPipeline}`` overriding
    ``clean_pipelines()``; any override turns the profile into ``p-<hash12>`` (§5.3).
    """
    import physioex
    from physioex.data.steps.normalize import clean_pipelines

    ds = dataset
    ep = float(ds.epoch_length_sec)
    row_origin = dataset_row_origin(ds)
    if str(ds.DATASET_NAME).endswith("_wearwin") or str(
        getattr(ds, "cache_name", "")
    ).endswith("_wearwin"):
        raise ValueError(
            f"{ds.DATASET_NAME}: *_wearwin shifts the time origin and is not a v2 alias (§5.6)"
        )
    if channels is None:
        requests = [CHANNEL_TO_REQUEST[c] for c in NIGHT_CLEANER_CHANNELS]
    else:
        requests = [
            c if c in REQUEST_TO_CHANNEL else CHANNEL_TO_REQUEST[c] for c in channels
        ]
    if source is None:
        source = DatasetSource(ds, requests, pipelines)
    pipes = dict(clean_pipelines())
    if pipelines:
        pipes.update(pipelines)
        profile = profile_hash(
            [
                (REQUEST_TO_CHANNEL[r], r, pipes[r].spec())
                for r in requests
                if r in pipes
            ],
            ep,
            float(ds.NIGHT_MARGIN_SEC),
        )

    subjects: List[SubjectPlan] = []
    for spec in ds._subjects:
        sid = spec.subject_id
        header = ds._headers.get(sid)
        common = dict(
            external_meta=_jsonable(dict(spec.external_meta or {})),
            header=_jsonable(header.to_dict()) if header is not None else {},
            raw_fingerprint=_raw_fingerprint(ds.root, spec),
        )
        try:
            labels = np.asarray(ds._load_or_compute_labels(spec))
        except Exception as exc:  # noqa: BLE001
            subjects.append(SubjectPlan(id=sid, excluded="no_labels", **common))
            logger.warning("[%s] %s: labels unreadable (%s)", ds.DATASET_NAME, sid, exc)
            continue
        try:
            window_now = ds._night_window(spec)
            stored = source.window_s(sid)
            ch_fs = source.channel_fs(sid)
        except Exception as exc:  # noqa: BLE001
            subjects.append(
                SubjectPlan(
                    id=sid,
                    excluded=f"failed:{type(exc).__name__}: {exc}"[:300],
                    **common,
                )
            )
            continue
        n_sig = int(header.duration_sec // ep) if header is not None else len(labels)
        if header is not None and row_origin:  # padded rows: range(1, n-1) windows
            n_sig = max(0, n_sig - 2)
        # §5.6: signals read from a stored v1 night were zeroed with its window: slice with that one;
        # flag it when the current labels would move a bound by more than one epoch.
        window = stored if stored is not None else window_now
        sp = make_subject_plan(
            sid,
            labels,
            window,
            n_sig,
            ch_fs,
            ep,
            dataset_row_sec(ds),
            row_origin,
            **common,
        )
        if stored is not None and (
            window_now is None
            or abs(stored[0] - window_now[0]) > ep
            or abs(stored[1] - window_now[1]) > ep
        ):
            sp.extra["window_stale"] = True
        subjects.append(mark_unresolved(sp, [REQUEST_TO_CHANNEL[r] for r in requests]))

    if n_folds is None:
        n_folds = int(getattr(ds, "N_FOLDS", 5))
    splits: Dict[str, Dict[str, List[str]]] = {}
    for f in range(n_folds):
        try:
            tr, va, te = ds.get_splits(f)
        except Exception as exc:  # noqa: BLE001
            if f == 0:
                raise
            logger.info(
                "[%s] get_splits(%d) failed (%s): %d folds stored",
                ds.DATASET_NAME,
                f,
                exc,
                f,
            )
            break
        splits[str(f)] = {"train": list(tr), "valid": list(va), "test": list(te)}

    night_reqs = [
        r for r in requests if REQUEST_TO_CHANNEL[r] in NIGHT_CLEANER_CHANNELS
    ]
    ref = pipes[night_reqs[0]] if night_reqs else None
    cleaner = getattr(ds, "night_cleaner", None)
    provenance = {
        "physioex_version": getattr(physioex, "__version__", None),
        "physioex_sha": _physioex_sha(),
        "cleaner_spec": cleaner.spec() if cleaner is not None else None,
        "pipe_hash": ref.hash() if ref is not None else None,
        "pipe_spec": list(ref.spec()) if ref is not None else [],
        "dtype": "float16",
        "labels_revision": int(getattr(ds, "LABELS_REVISION", 1)),
        "epoch_sec": ep,
        "night_margin_sec": float(ds.NIGHT_MARGIN_SEC),
        "cardioresp_spec": _cardioresp_spec(requests),
        "flat_rule": FLAT_RULE,
        "source": "built",
    }
    if dataset_row_sec(ds) != ep:
        provenance["row_sec"] = dataset_row_sec(ds)
    if row_origin:
        provenance["row_origin_sec"] = row_origin
    provenance["channel_spec"] = plan_channel_spec(
        v2_dataset_key(ds),
        [REQUEST_TO_CHANNEL[r] for r in requests],
        provenance,
        cleaner=cleaner,
        pipe_specs={
            REQUEST_TO_CHANNEL[r]: list(pipes[r].spec()) for r in requests if r in pipes
        },
    )
    return DatasetPlan(
        dataset=v2_dataset_key(ds),
        profile=profile,
        subjects=subjects,
        splits=splits,
        n_folds=len(splits),
        provenance=provenance,
        source=source,
        variant=str(ds.DATASET_NAME),
    )


# ----------------------------------------------------------------------------------------------
# Write
# ----------------------------------------------------------------------------------------------


@dataclass
class Limits:
    """Caller limits checked before anything is written (§6.5)."""

    max_bytes: Optional[int] = None  # estimate of this write
    max_files: Optional[int] = None  # files in the profile folder after the write
    min_free_bytes: int = (
        0  # free space that must remain on the filesystem after the write
    )


def _cardioresp_spec(requests: Sequence[str]) -> Optional[Dict[str, Any]]:
    """Provenance of the cardiorespiratory recipe when any such channel is requested, else None."""
    if not any(REQUEST_TO_CHANNEL[r] in CARDIORESP_CHANNELS for r in requests):
        return None
    from physioex.data.cleaning.cardioresp import recipe_spec

    return recipe_spec()


def flat_check(
    unscaled: np.ndarray,
    fs: float,
    rec_first: int,
    n_epochs: int,
    epoch_sec: float = EPOCH_SEC,
    quantum: Optional[float] = None,
) -> Optional[str]:
    """§5.5: reason string when the channel is flat (absent), else None.

    With ``quantum`` (the quantisation step of the source signal, in the units of ``unscaled``) a
    std below ``FLAT_LSB`` steps is flat: the rule then no longer depends on the header range or
    unit, only on how many recorder steps the signal moves. Without it the absolute ``FLAT_STD``
    applies.
    """
    thr = FLAT_LSB * quantum if quantum is not None and quantum > 0 else FLAT_STD
    x = np.asarray(unscaled, dtype=np.float64).reshape(-1)
    if x.size == 0 or float(np.std(x)) < thr:
        return "flat_night"
    sps = samples_per_epoch(fs, epoch_sec)
    lo, hi = rec_first * sps, (rec_first + n_epochs) * sps
    w = x[lo:hi]
    n = w.size // sps
    if n == 0:
        return "flat_frac=1.00"
    frac = float(np.mean(w[: n * sps].reshape(n, sps).std(axis=1) < thr))
    return f"flat_frac={frac:.2f}" if frac > FLAT_EPOCH_FRAC else None


# Per-process state of the write workers (set before fork, inherited by the children).
_W: Dict[str, Any] = {}


def _init_worker(
    subjects, source, epoch_sec, readonly, row_sec=None, row_origin=0.0
) -> None:
    """Pool initializer for ``forkserver``/``spawn`` workers (state does not come through fork)."""
    if readonly:
        _apply_readonly()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    _W.clear()
    _W.update(
        subjects=subjects,
        source=source,
        epoch_sec=epoch_sec,
        row_sec=row_sec,
        row_origin=row_origin,
    )


def _as_signal(s: SignalLike) -> ChannelSignal:
    if isinstance(s, ChannelSignal):
        return s
    x, fs = s
    return ChannelSignal(x, float(fs))


def _write_subject(task) -> Dict[str, Any]:
    """Worker: compute one subject's signals and write its slices into the preallocated shards."""
    i, assign = task  # assign: {channel: (partial_path, offset)}
    sp: SubjectPlan = _W["subjects"][i]
    source: SubjectSource = _W["source"]
    ep: float = _W["epoch_sec"]
    row: float = _W.get("row_sec") or ep
    origin: float = float(_W.get("row_origin") or 0.0)
    res: Dict[str, Any] = {"i": i, "written": [], "absent": {}}
    try:
        sig = source.signals(sp.id)
        res["info"] = dict(source.subject_info(sp.id))
        nw = res["info"].pop("night_window_s", None)
        if (
            nw is not None
            and sp.window_s is not None
            and (
                abs(float(nw[0]) - sp.window_s[0]) > 1e-6
                or abs(float(nw[1]) - sp.window_s[1]) > 1e-6
            )
        ):
            raise ValueError(
                f"clean night zeroed with window {list(nw)}, planned {list(sp.window_s)}"
            )
        res["events"] = _jsonable(list(source.events(sp.id)))
        es = source.events_source(sp.id)
        res["events_source"] = None if es is None else bool(es)
        for ch, (path, off) in assign.items():
            fs = sp.channels[ch]
            if ch not in sig:
                res["absent"][ch] = "not_produced"
                continue
            s = _as_signal(sig[ch])
            if s.absent:
                res["absent"][ch] = s.absent
                continue
            if abs(float(s.fs) - fs) > 1e-6:
                raise ValueError(f"{ch}: source fs {s.fs} != planned fs {fs}")
            sps = samples_per_epoch(fs, row)
            x = np.asarray(s.data)
            if x.ndim == 1:
                x = rows_from_1d(x, fs, ep, row, origin)
            if x.ndim != 2 or x.shape[1] != sps:
                raise ValueError(f"{ch}: rows of {x.shape[1:]} samples, expected {sps}")
            if x.shape[0] < sp.rec_end_epoch:
                raise ValueError(
                    f"{ch}: {x.shape[0]} signal epochs < window end {sp.rec_end_epoch} (header said more)"
                )
            if s.unscaled is not None:
                reason = flat_check(
                    s.unscaled,
                    fs,
                    sp.rec_first_epoch,
                    sp.n_epochs,
                    ep,
                    quantum=s.quantum,
                )
                if reason:
                    res["absent"][ch] = reason
                    continue
            # §5.2: cast the whole-night scaled signal to float16, then slice (elementwise: same bits).
            block = x[sp.rec_first_epoch : sp.rec_end_epoch].astype(np.float16)
            mm = np.load(path, mmap_mode="r+")
            mm[off : off + sp.n_epochs] = block
            mm.flush()
            del mm
            res["written"].append(ch)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[v2] %s failed: %s: %s", sp.id, type(exc).__name__, exc)
        res["failed"] = f"failed:{type(exc).__name__}: {exc}"[:300]
    return res


def _sha256(path: Path, bufsize: int = 16 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _fsync_file(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    with contextlib.suppress(OSError):
        _fsync_file(path)


def _read_manifest(root: Path) -> Dict[str, str]:
    p = root / MANIFEST_FILE
    out: Dict[str, str] = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                h, name = line.split(None, 1)
                out[name.strip()] = h
    return out


def verify_manifest(root: Path) -> List[str]:
    """Files whose sha256 does not match ``MANIFEST.sha256`` (or that are missing / unlisted)."""
    root = Path(root)
    listed = _read_manifest(root)
    bad = [
        n
        for n, h in listed.items()
        if not (root / n).exists() or _sha256(root / n) != h
    ]
    files = {
        p.name for p in root.iterdir() if p.is_file() and not p.name.startswith(".")
    }
    bad += sorted(files - set(listed) - {MANIFEST_FILE})
    return bad


def _next_shard(root: Path) -> int:
    n = 0
    for p in root.iterdir():
        parsed = parse_shard_name(p.name)
        if parsed is not None:
            n = max(n, parsed[2] + 1)
    return n


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.parent / partial_name(path.name)
    with open(tmp, "wb") as f:
        np.lib.format.write_array(f, np.ascontiguousarray(arr), allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_dataset(
    plan: DatasetPlan,
    out_root: Optional[os.PathLike] = None,
    source: Optional[SubjectSource] = None,
    *,
    n_workers: int = 1,
    limits: Optional[Limits] = None,
    append: bool = False,
    start_method: str = "forkserver",
) -> Path:
    """Write (or append to) ``<out_root>/<dataset>/<profile>/``; returns that folder.

    ``out_root`` defaults to ``$PHYSIOEX_CACHE_DIR/v2``. ``append=True`` requires an existing index
    and writes only the subjects of ``plan`` that it does not contain, plus those whose entry is
    excluded as ``rebuild:``/``failed:`` (filled in place, canonical order kept), in new ``.<NNN>`` shards;
    ``splits`` are replaced by ``plan.splits`` (recomputed over the full new listing, §5.6).
    """
    st = _prepare(plan, out_root, source, limits, append)
    results = _work(st, st["tasks"], n_workers, start_method)
    return _finalize(st, results)


def _prepare(plan, out_root, source, limits, append) -> Dict[str, Any]:
    """Plan offsets, run the §6.5 pre-check and preallocate the partial shards (no subject written)."""
    source = source or plan.source
    if not plan.subjects:
        raise ValueError(
            f"[{plan.dataset}] the plan has no subjects: nothing to write (wrong raw root?)"
        )
    if source is None:
        raise ValueError("write_dataset needs a SubjectSource (plan.source is None)")
    limits = limits or Limits()
    root = profile_dir(out_root, plan.dataset, plan.profile)
    ep = float(plan.provenance.get("epoch_sec", EPOCH_SEC))
    row = provenance_row_sec(plan.provenance)
    origin = provenance_row_origin(plan.provenance)

    old_idx = None
    if (root / INDEX_FILE).exists():
        if not append:
            raise FileExistsError(f"{root} already holds a v2 profile; use append=True")
        old_idx = load_index(root)
    elif append:
        logger.info("append requested but %s has no index: writing a new profile", root)
    root.mkdir(parents=True, exist_ok=True)
    for (
        p
    ) in (
        root.iterdir()
    ):  # leftovers of an interrupted write (never referenced by an index)
        if p.name.startswith(".") and p.name.endswith(PARTIAL_SUFFIX):
            p.unlink()

    if old_idx:
        for k in (
            "pipe_hash",
            "cleaner_spec",
            "labels_revision",
            "epoch_sec",
            "row_sec",
            "row_origin_sec",
            "night_margin_sec",
            "dtype",
            "cardioresp_spec",
        ):
            a, b = old_idx["provenance"].get(k), plan.provenance.get(k)
            if a != b:
                raise ValueError(
                    f"{root}: cannot append, provenance {k!r} differs ({a!r} in the index, {b!r} in the plan)"
                )
    is_default = plan.variant is None or plan.variant == plan.dataset
    old_ids = {s["id"] for s in old_idx["subjects"]} if old_idx else set()
    # entries an append may (re)write in place: subjects that need a rebuild or whose write failed
    fillable = {
        s["id"]
        for s in (old_idx["subjects"] if old_idx else [])
        if str(s.get("excluded") or "").startswith(FILLABLE_PREFIXES)
    }
    todo = [s for s in plan.subjects if s.id not in old_ids or s.id in fillable]
    shard = _next_shard(root) if old_idx else 0

    # Offsets: one group per (channel, fs); rows in canonical order of the subjects to write.
    labels_base = 0
    if old_idx:
        labels_base = int(np.load(root / LABELS_FILE, mmap_mode="r").shape[0])
    groups: Dict[Tuple[str, float], int] = {}
    assign: List[Dict[str, Tuple[str, int]]] = []
    label_off: List[int] = []
    n_lab = labels_base
    for s in todo:
        a: Dict[str, Tuple[str, int]] = {}
        if s.excluded is None:
            for ch, fs in s.channels.items():
                g = (ch, float(fs))
                a[ch] = (shard_name(ch, fs, shard), groups.get(g, 0))
                groups[g] = groups.get(g, 0) + s.n_epochs
            label_off.append(n_lab)
            n_lab += s.n_epochs
        else:
            label_off.append(-1)
        assign.append(a)

    # §6.5 pre-check.
    est = sum(
        rows * samples_per_epoch(fs, row) * 2 for (ch, fs), rows in groups.items()
    )
    est += n_lab
    n_files_after = len(groups) + 4
    if old_idx:
        n_files_after += sum(
            1 for p in root.iterdir() if parse_shard_name(p.name) is not None
        )
    free = shutil.disk_usage(root).free
    problems = []
    if limits.max_bytes is not None and est > limits.max_bytes:
        problems.append(
            f"estimate {est / 1e9:.2f} GB > max {limits.max_bytes / 1e9:.2f} GB"
        )
    if limits.max_files is not None and n_files_after > limits.max_files:
        problems.append(f"{n_files_after} files > max {limits.max_files}")
    if free - est < limits.min_free_bytes:
        problems.append(
            f"free {free / 1e9:.2f} GB - estimate {est / 1e9:.2f} GB < {limits.min_free_bytes / 1e9:.2f} GB"
        )
    if problems:
        raise LimitExceededError(f"refusing to write {root}: " + "; ".join(problems))
    logger.info(
        "[v2] %s: %d subjects to write, %d shards, estimate %.2f GB",
        root,
        len(todo),
        len(groups),
        est / 1e9,
    )

    # Preallocate (temporary names).
    partial: Dict[str, Path] = {}
    for (ch, fs), rows in groups.items():
        name = shard_name(ch, fs, shard)
        p = root / partial_name(name)
        mm = np.lib.format.open_memmap(
            p, mode="w+", dtype=np.float16, shape=(rows, samples_per_epoch(fs, row))
        )
        mm.flush()
        del mm
        partial[name] = p
    task_assign = [
        {ch: (str(partial[name]), off) for ch, (name, off) in a.items()} for a in assign
    ]

    tasks = [(i, task_assign[i]) for i, s in enumerate(todo) if s.excluded is None]
    return {
        "plan": plan,
        "source": source,
        "root": root,
        "ep": ep,
        "row": row,
        "origin": origin,
        "old_idx": old_idx,
        "is_default": is_default,
        "todo": todo,
        "shard": shard,
        "labels_base": labels_base,
        "n_lab": n_lab,
        "label_off": label_off,
        "assign": assign,
        "groups": groups,
        "partial": partial,
        "task_assign": task_assign,
        "tasks": tasks,
    }


def _work(st, tasks, n_workers: int, start_method: str) -> Dict[int, Dict[str, Any]]:
    """Write ``tasks`` (``(i, assign)`` pairs of ``st["tasks"]``) into the preallocated shards."""
    plan = st["plan"]
    source = st["source"]
    root = st["root"]
    ep = st["ep"]
    row = st["row"]
    origin = st["origin"]
    old_idx = st["old_idx"]
    is_default = st["is_default"]
    todo = st["todo"]
    shard = st["shard"]
    labels_base = st["labels_base"]
    n_lab = st["n_lab"]
    label_off = st["label_off"]
    assign = st["assign"]
    groups = st["groups"]
    partial = st["partial"]
    task_assign = st["task_assign"]
    # Workers: one task per kept subject of ``tasks`` (a part of a staged write, or all of them). ``forkserver`` (default) gets the state through the pool
    # initializer (source pickled once per worker); ``fork`` inherits _W and the class-level patches.
    # Either way each worker reopens the shards by path: no file handle crosses a process boundary.
    _W.clear()
    _W.update(
        subjects=todo, source=source, epoch_sec=ep, row_sec=row, row_origin=origin
    )
    results: Dict[int, Dict[str, Any]] = {}
    try:
        if n_workers <= 1 or len(tasks) <= 1:
            for t in tasks:
                r = _write_subject(t)
                results[r["i"]] = r
        else:
            ctx = mp.get_context(start_method)
            kw: Dict[str, Any] = {}
            if start_method != "fork":
                # the readonly patch is class state: re-applied in each fresh worker
                kw = dict(
                    initializer=_init_worker,
                    initargs=(todo, source, ep, _readonly_active(), row, origin),
                )
            with ctx.Pool(processes=int(n_workers), maxtasksperchild=50, **kw) as pool:
                for k, r in enumerate(
                    pool.imap_unordered(_write_subject, tasks, chunksize=1)
                ):
                    results[r["i"]] = r
                    if (k + 1) % 10 == 0 or k + 1 == len(tasks):
                        logger.info(
                            "[v2] %s: %d/%d subjects written",
                            plan.dataset,
                            k + 1,
                            len(tasks),
                        )
    finally:
        _W.clear()

    return results


def _merged_provenance(
    prov: Dict[str, Any], old_idx: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    """Plan provenance; on append the old ``source`` and the union of the ``channel_spec``s."""
    out = dict(prov)
    if old_idx:
        out["source"] = old_idx["provenance"].get("source")
        cs = merge_on_append(old_idx, prov.get("channel_spec"))
        out.pop("channel_spec", None)
        if cs is not None:
            out["channel_spec"] = cs
    return out


def _finalize(st, results: Dict[int, Dict[str, Any]]) -> Path:
    """Rename the shards and write labels, events, index and MANIFEST from the subject results."""
    plan = st["plan"]
    source = st["source"]
    root = st["root"]
    ep = st["ep"]
    row = st["row"]
    origin = st["origin"]
    old_idx = st["old_idx"]
    is_default = st["is_default"]
    todo = st["todo"]
    shard = st["shard"]
    labels_base = st["labels_base"]
    n_lab = st["n_lab"]
    label_off = st["label_off"]
    assign = st["assign"]
    groups = st["groups"]
    partial = st["partial"]
    task_assign = st["task_assign"]
    tasks = st["tasks"]
    # Finalize: flush + rename shards.
    for name, p in partial.items():
        _fsync_file(p)
        os.replace(p, root / name)

    # Labels (whole file rewritten atomically: old rows unchanged, new rows appended).
    new_labels = np.zeros(n_lab - labels_base, dtype=np.int8)
    for s, off in zip(todo, label_off):
        if off >= 0:
            new_labels[off - labels_base : off - labels_base + s.n_epochs] = s.labels
    if old_idx:
        new_labels = np.concatenate([np.load(root / LABELS_FILE), new_labels])
    _atomic_save_npy(root / LABELS_FILE, new_labels.astype(np.int8))

    # Subject entries + events.
    entries = list(old_idx["subjects"]) if old_idx else []
    pos = {e["id"]: k for k, e in enumerate(entries)}
    ev_lines: List[str] = []
    if old_idx and (root / EVENTS_FILE).exists():
        ev_lines = [
            ln for ln in (root / EVENTS_FILE).read_text().splitlines() if ln.strip()
        ]
    n_kept = sum(1 for e in entries if e.get("excluded") is None)
    if len(ev_lines) != n_kept:
        raise RuntimeError(
            f"{root}: events.jsonl has {len(ev_lines)} lines, index has {n_kept} kept subjects"
        )
    for i, s in enumerate(todo):
        e: Dict[str, Any] = {
            "id": s.id,
            "excluded": s.excluded,
            "external_meta": s.external_meta,
            "header": s.header,
        }
        r = results.get(i)
        if s.excluded is None and r is not None and "failed" in r:
            e["excluded"] = r["failed"]
        elif s.excluded is None and r is not None and s.channels and not r["written"]:
            e["excluded"] = no_signal_reason(r["absent"])
        if e["excluded"] is None:
            e["window"] = {
                "rec_first_epoch": int(s.rec_first_epoch),
                "n_epochs": int(s.n_epochs),
                "window_s": [float(s.window_s[0]), float(s.window_s[1])],
            }
            e["labels"] = {"offset": int(label_off[i]), "n": int(s.n_epochs)}
            e["channels"] = {
                ch: {
                    "file": shard_name(ch, s.channels[ch], shard),
                    "offset": int(assign[i][ch][1]),
                    "n": int(s.n_epochs),
                    "fs": float(s.channels[ch]),
                }
                for ch in s.channels
                if ch in r["written"]
            }
            if r["absent"]:
                e["absent"] = dict(r["absent"])
            e["clean_level"] = (r.get("info") or {}).get("clean_level")
            for k, v in (r.get("info") or {}).items():
                if k != "clean_level":
                    e[k] = _jsonable(v)
            e["events_line"] = len(ev_lines)
            e["events_source"] = r.get("events_source")
            ev_lines.append(
                json.dumps(
                    {"id": s.id, "events": r.get("events", [])}, default=_json_default
                )
            )
        for k, v in s.extra.items():
            e[k] = _jsonable(v)
        if s.id in pos:  # filled excluded entry: keeps its canonical position
            entries[pos[s.id]] = e
        else:
            entries.append(e)

    atomic_write_text(root / EVENTS_FILE, "".join(ln + "\n" for ln in ev_lines))

    fp: Dict[str, int] = dict(old_idx["raw_fingerprint"]) if old_idx else {}
    for s in todo:
        fp.update(s.raw_fingerprint)
    idx = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "dataset": plan.dataset,
        "profile": plan.profile,
        "created_utc": old_idx["created_utc"]
        if old_idx
        else datetime.now(timezone.utc).isoformat(),
        "provenance": _merged_provenance(plan.provenance, old_idx),
        "raw_fingerprint": fp,
        "subjects": entries,
        "splits": plan.splits if is_default or not old_idx else old_idx["splits"],
        "n_folds": int(plan.n_folds),
    }
    variants = dict(old_idx.get("variants", {})) if old_idx else {}
    if not is_default:
        variants[plan.variant] = {
            "subjects": [s.id for s in plan.subjects],
            "splits": plan.splits,
        }
    if variants:
        idx["variants"] = variants
    if old_idx:
        idx["updated_utc"] = datetime.now(timezone.utc).isoformat()
    validate_index(idx, root)
    save_index(root, idx)

    # MANIFEST: shards are immutable, so hashes of untouched shards are reused on append.
    old_man = _read_manifest(root) if old_idx else {}
    rewritten = set(partial) | {LABELS_FILE, EVENTS_FILE, INDEX_FILE}
    lines = []
    for p in sorted(root.iterdir()):
        if not p.is_file() or p.name.startswith(".") or p.name == MANIFEST_FILE:
            continue
        h = old_man.get(p.name) if p.name not in rewritten else None
        lines.append(f"{h or _sha256(p)}  {p.name}")
    atomic_write_text(root / MANIFEST_FILE, "".join(ln + "\n" for ln in lines))
    _fsync_dir(root)
    n_fail = sum(1 for r in results.values() if "failed" in r)
    logger.info(
        "[v2] %s: done (%d written, %d failed)", root, len(tasks) - n_fail, n_fail
    )
    return root


def exclude_entries(
    root: Union[str, Path], reasons: Mapping[str, str], replace_excluded: bool = False
) -> List[str]:
    """Turn kept subjects of an existing profile into excluded ones, with the given reasons.

    For nights already written that turn out to carry no usable data (e.g. a kept night whose
    every channel is absent). Their shard and label rows stay in place, unreferenced; their
    events line is removed. ``index.json``, ``events.jsonl`` and ``MANIFEST.sha256`` are
    rewritten. Returns the ids changed (unknown subjects are skipped; already excluded ones too,
    unless ``replace_excluded``: then their reason is replaced, e.g. by a ``rebuild:`` reason
    so that the next append writes them again).
    """
    root = Path(root)
    idx = load_index(root, validate=False)
    lines = [ln for ln in (root / EVENTS_FILE).read_text().splitlines() if ln.strip()]
    drop, changed = set(), []
    for k, e in enumerate(idx["subjects"]):
        if e["id"] not in reasons:
            continue
        if e.get("excluded") is not None:
            if replace_excluded and e["excluded"] != str(reasons[e["id"]]):
                e["excluded"] = str(reasons[e["id"]])
                changed.append(e["id"])
            continue
        drop.add(int(e["events_line"]))
        idx["subjects"][k] = {
            "id": e["id"],
            "excluded": str(reasons[e["id"]]),
            "external_meta": e.get("external_meta", {}),
            "header": e.get("header", {}),
        }
        changed.append(e["id"])
    if not changed:
        return []
    new_line = {}
    for i in range(len(lines)):
        if i not in drop:
            new_line[i] = len(new_line)
    for e in idx["subjects"]:
        if e.get("excluded") is None:
            e["events_line"] = new_line[int(e["events_line"])]
    idx["updated_utc"] = datetime.now(timezone.utc).isoformat()
    validate_index(idx, root)
    atomic_write_text(
        root / EVENTS_FILE,
        "".join(ln + "\n" for i, ln in enumerate(lines) if i not in drop),
    )
    save_index(root, idx)
    old_man = _read_manifest(root)
    man = []
    for p in sorted(root.iterdir()):
        if not p.is_file() or p.name.startswith(".") or p.name == MANIFEST_FILE:
            continue
        h = old_man.get(p.name) if p.name not in (EVENTS_FILE, INDEX_FILE) else None
        man.append(f"{h or _sha256(p)}  {p.name}")
    atomic_write_text(root / MANIFEST_FILE, "".join(ln + "\n" for ln in man))
    _fsync_dir(root)
    return changed


# ----------------------------------------------------------------------
# Staged write: one plan, subject parts written by separate jobs, one finalize
# ----------------------------------------------------------------------

#: Folder (inside the profile) holding the state of a staged write; skipped by the MANIFEST and the
#: reader (dot name), removed by :func:`finalize_dataset`.
STAGE_DIR = ".stage"


def _stage_state(root: Path) -> Dict[str, Any]:
    import pickle

    p = Path(root) / STAGE_DIR / "state.pkl"
    if not p.exists():
        raise FileNotFoundError(
            f"{root}: no staged write ({p} missing); run prepare first"
        )
    with open(p, "rb") as f:
        return pickle.load(f)


def prepare_dataset(
    plan: DatasetPlan,
    out_root: Optional[os.PathLike] = None,
    source: Optional[SubjectSource] = None,
    limits: Optional[Limits] = None,
    append: bool = False,
    n_parts: int = 1,
) -> Path:
    """First stage of a staged write: the same plan, offsets and preallocated shards as
    :func:`write_dataset`, saved under ``<profile>/.stage/`` for :func:`work_dataset` parts.

    The kept subjects are split into ``n_parts`` contiguous parts in canonical order. The result of
    prepare + every part + finalize is the profile that :func:`write_dataset` writes in one process.
    """
    import pickle

    if int(n_parts) < 1:
        raise ValueError(f"n_parts must be >= 1, got {n_parts}")
    st = _prepare(plan, out_root, source, limits, append)
    st["n_parts"] = int(n_parts)
    d = st["root"] / STAGE_DIR
    if d.exists():
        shutil.rmtree(d)
    d.mkdir()
    tmp = d / "state.pkl.partial"
    with open(tmp, "wb") as f:
        pickle.dump(st, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, d / "state.pkl")
    logger.info(
        "[v2] %s: staged, %d subjects in %d parts",
        st["root"],
        len(st["tasks"]),
        st["n_parts"],
    )
    return st["root"]


def part_tasks(tasks: List[Any], part: int, n_parts: int) -> List[Any]:
    """Contiguous part ``part`` of ``n_parts`` (canonical order) of ``tasks``."""
    n = len(tasks)
    return tasks[part * n // n_parts : (part + 1) * n // n_parts]


def work_dataset(
    root: os.PathLike,
    part: int,
    n_workers: int = 1,
    start_method: str = "forkserver",
) -> int:
    """Write part ``part`` of a staged profile into its preallocated shards; returns the number of
    subjects written (failed ones included). Parts touch disjoint rows and may run concurrently on
    different hosts; a part rerun overwrites its own rows and result only."""
    import pickle

    root = Path(root)
    st = _stage_state(root)
    n_parts = st["n_parts"]
    if not 0 <= int(part) < n_parts:
        raise ValueError(f"part {part} not in [0, {n_parts})")
    tasks = part_tasks(st["tasks"], int(part), n_parts)
    results = _work(st, tasks, n_workers, start_method)
    d = root / STAGE_DIR
    tmp = d / f"results_{int(part):04d}.pkl.partial"
    with open(tmp, "wb") as f:
        pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, d / f"results_{int(part):04d}.pkl")
    return len(results)


def finalize_dataset(root: os.PathLike) -> Path:
    """Last stage of a staged write: needs the result of every part, then renames the shards and
    writes labels, events, index and MANIFEST exactly as :func:`write_dataset`."""
    import pickle

    root = Path(root)
    st = _stage_state(root)
    d = root / STAGE_DIR
    missing = [
        k for k in range(st["n_parts"]) if not (d / f"results_{k:04d}.pkl").exists()
    ]
    if missing:
        raise RuntimeError(f"{root}: parts {missing} have no result yet")
    results: Dict[int, Dict[str, Any]] = {}
    for k in range(st["n_parts"]):
        with open(d / f"results_{k:04d}.pkl", "rb") as f:
            got = pickle.load(f)
        own = {i for i, _ in part_tasks(st["tasks"], k, st["n_parts"])}
        if set(got) != own:
            raise RuntimeError(
                f"{root}: part {k} holds {len(got)} results, its slice has {len(own)}"
            )
        results.update(got)
    want = {i for i, _ in st["tasks"]}
    if set(results) != want:
        raise RuntimeError(
            f"{root}: results cover {len(results)} of {len(want)} subjects"
        )
    out = _finalize(st, results)
    shutil.rmtree(d)
    return out
