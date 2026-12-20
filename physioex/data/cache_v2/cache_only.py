"""Cache-only mode of ``BasePhysioDataset`` (``docs/CACHE_V2_SPEC.md`` §7).

``BasePhysioDataset(..., cache_only=True)`` (or ``PHYSIOEX_CACHE_ONLY=1``, or CLI ``--cache_only``)
reads subjects, splits, headers, labels, events and the clean channels only from a v2 profile.
``base.py`` keeps short guards that call the functions below; every raw hook (``_list_subjects``,
``_read_subject_*``, ``_read_edf_header``, ``_channel_header``, ``read_raw``, the cleaner) raises
:class:`CacheOnlyError` in this mode, including the overrides of dataset subclasses (wrapped at
class creation by ``BasePhysioDataset.__init_subclass__``).

What the dataset sees in cache-only mode:

- one subject per kept index entry of the instance's variant, in the stored order;
- each night is the stored **window** only: ``n_epochs`` = window length, epoch 0 = the first
  stored epoch (``rec_first_epoch`` of the recording), so ``epoch_indices`` are window-relative;
- labels = stored labels, then the runtime options ``trim_mode`` / ``trim_excess_wake`` through
  the unchanged ``_get_labels``;
- events shifted to the window start;
- the clean channels as stored (float16 memmap views), when the requested pipeline is the
  profile's pipeline or the identity.
"""

from __future__ import annotations

import functools
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from physioex.data.cache_v2.layout import (
    CARDIORESP_CHANNELS,
    CHANNEL_TO_REQUEST,
    CACHE_VERSION_DIR,
    DEFAULT_PROFILE,
    REQUEST_TO_CHANNEL,
    v2_dataset_key,
)
from physioex.data.cache_v2.reader import CacheOnlyError, CacheV2

logger = logging.getLogger(__name__)

ENV_FLAG = "PHYSIOEX_CACHE_ONLY"

#: Root of a raw tree that does not exist, used when cache-only runs without ``PHYSIOEX_DATA``.
NO_RAW_ROOT = "/nonexistent/physioex-cache-only-no-raw"


def env_cache_only() -> bool:
    return os.environ.get(ENV_FLAG, "").strip().lower() in ("1", "true", "yes", "on")


def v2_root_for(cache_dir: Optional[str]) -> Path:
    """v2 root of a dataset: ``<cache_dir>/v2`` (``cache_dir`` default ``$PHYSIOEX_CACHE_DIR``)."""
    base = cache_dir or os.environ.get(
        "PHYSIOEX_CACHE_DIR", os.path.expanduser("~/.cache/physioex")
    )
    return Path(base) / CACHE_VERSION_DIR


#: ``pipelines`` value that means "the pipelines the v2 profile was built with" (cache-only only).
STORED = "stored"


def resolve_pipelines(pipelines, cache_only: bool):
    """``"stored"`` -> the clean-profile pipelines; anything else unchanged."""
    if isinstance(pipelines, str) and pipelines == STORED:
        if not cache_only:
            raise ValueError("pipelines='stored' is only valid in cache-only mode")
        from physioex.data.steps.normalize import clean_pipelines

        return clean_pipelines()
    return pipelines


# ----------------------------------------------------------------------------------------------
# no raw root while a dataset is built in cache-only mode
# ----------------------------------------------------------------------------------------------

import contextvars

_NO_RAW: contextvars.ContextVar = contextvars.ContextVar(
    "physioex_cache_only_no_raw", default=False
)


def no_raw_active() -> bool:
    """True while a dataset is being built in cache-only mode (``get_data_root`` returns no root)."""
    return bool(_NO_RAW.get())


class _NotFoundFilter(logging.Filter):
    """Drop the "metadata ... not found" warnings constructors log when they find no raw root."""

    def filter(self, record):  # noqa: A003
        return not (
            record.name.startswith("physioex.data")
            and "not found" in record.getMessage()
        )


def wrap_init(init):
    """Wrap a dataset subclass ``__init__``: in cache-only mode its raw root becomes a path that does
    not exist, so the metadata CSVs some constructors read before ``super().__init__`` are never
    opened (external_meta comes from the index)."""
    if getattr(init, "__cache_only_guard__", False):
        return init

    @functools.wraps(init)
    def __init__(self, *args, **kwargs):
        if _NO_RAW.get() or not (kwargs.get("cache_only") or env_cache_only()):
            return init(self, *args, **kwargs)
        if args:
            args = (NO_RAW_ROOT,) + tuple(args[1:])
        else:
            kwargs["root"] = NO_RAW_ROOT
        tok = _NO_RAW.set(True)
        flt = _NotFoundFilter()
        lg = logging.getLogger("physioex.data")
        handlers = [h for h in logging.getLogger().handlers]
        for n in ("physioex", "physioex.data", "physioex.data.datasets"):
            handlers += logging.getLogger(n).handlers
        if logging.lastResort is not None:
            handlers.append(logging.lastResort)  # used when no handler is configured
        for h in handlers:
            h.addFilter(flt)
        lg.addFilter(flt)
        try:
            return init(self, *args, **kwargs)
        finally:
            lg.removeFilter(flt)
            for h in handlers:
                h.removeFilter(flt)
            _NO_RAW.reset(tok)

    __init__.__cache_only_guard__ = True
    return __init__


def _identity_like(pipe) -> bool:
    spec = list(pipe.spec())
    return len(spec) == 0 or all(s.startswith("Identity") for s in spec)


# ----------------------------------------------------------------------------------------------
# __init__ / headers / resolution
# ----------------------------------------------------------------------------------------------


def variant_is_strict(ds) -> bool:
    """A dataset that declares ``CACHE_NAME`` / ``LABELS_CACHE_NAME`` shares a folder as a subject
    subset (HSP site/cohort): its variant must be in the index, never replaced by the whole folder.
    Only aliases that just override the ``cache_name`` property (cardioresp ``*_wear``) fall back to
    the default variant."""
    cls = ds if isinstance(ds, type) else type(ds)
    return bool(
        getattr(cls, "CACHE_NAME", None) or getattr(cls, "LABELS_CACHE_NAME", None)
    )


def open_for(ds, profile: str = DEFAULT_PROFILE) -> CacheV2:
    """Open the v2 profile of a dataset instance (folder key, variant, labels revision)."""
    for n in (str(ds.DATASET_NAME), str(getattr(ds, "cache_name", "") or "")):
        if n.endswith("_wearwin"):
            raise CacheOnlyError(
                ds.DATASET_NAME,
                None,
                f"profile for {n!r}",
                "*_wearwin shifts the time origin of signals and labels: it is not an alias of "
                "the base dataset in v2 (spec §5.6)",
            )
    return CacheV2(
        v2_dataset_key(ds),
        profile,
        v2_root_for(ds.cache.cache_root if ds.cache is not None else None),
        variant=str(ds.DATASET_NAME),
        strict_variant=variant_is_strict(ds),
        labels_revision=int(getattr(ds, "LABELS_REVISION", 1)),
    )


def list_subjects(ds) -> list:
    """Subject specs from the index (``edf_path`` is a sentinel, never opened)."""
    from physioex.data.base import SubjectSpec

    c: CacheV2 = ds._v2
    if c.variant_fallback:
        logger.info(
            "[%s] cache-only: no variant %r in %s; using the default variant %r",
            ds.DATASET_NAME,
            ds.DATASET_NAME,
            c.root,
            c.variant,
        )
    if ds.subset is not None:
        raise CacheOnlyError(
            ds.DATASET_NAME,
            None,
            f"subset filter {ds.subset!r}",
            "subset filters read the raw listing; use a v2 variant instead",
        )
    return [
        SubjectSpec(
            subject_id=sid,
            edf_path=Path(f"<cache-only:{sid}>"),
            label_path=None,
            external_meta=c.external_meta(sid),
        )
        for sid in c.subjects
    ]


def init_headers_and_resolution(ds) -> None:
    """Headers from the index, clean channel requests resolved against the stored channels."""
    from physioex.data.readers.edf import EDFHeader
    from physioex.data.readers.edf import ResolvedChannel
    from physioex.data.steps.normalize import clean_pipelines

    c: CacheV2 = ds._v2
    name = ds.DATASET_NAME
    if ds._channels_request is None:
        ds.channels = [CHANNEL_TO_REQUEST[ch] for ch in c.profile_channels()]
    built = set(c.profile_channels())
    stored: List[str] = []
    for req in ds.channels:
        if not isinstance(req, str) or req not in REQUEST_TO_CHANNEL:
            raise CacheOnlyError(
                name,
                None,
                f"channel {req!r}",
                "only the clean channels (EEG_clean, ..., ECG_clean, ...) are in the v2 cache",
            )
        ch = REQUEST_TO_CHANNEL[req]
        if ch not in built:
            raise CacheOnlyError(
                name,
                None,
                f"channel {ch}",
                f"profile {c.profile!r} was not built with it (built: {sorted(built)})",
            )
        stored.append(ch)

    tag = (c.provenance.get("cleaner_spec") or "NightCleaner:v2").split(":", 1)[-1]
    profile_hash = c.provenance.get("pipe_hash")
    channel_pipes = c.provenance.get("channel_pipes") or {}
    cp = clean_pipelines()
    for req, ch in zip(ds.channels, stored):
        probe_rc = ResolvedChannel(
            request=req,
            physical=f"{req}_{tag}",
            modality=_modality(ch),
            fs_in=100.0,
            is_differential=False,
        )
        pipe = ds._pipeline_for_channel(probe_rc)
        want = channel_pipes.get(ch) or (
            profile_hash if ch not in CARDIORESP_CHANNELS else None
        )
        if want is not None and pipe.hash() == want:
            continue
        if want is None and _identity_like(pipe):
            # no pipeline recorded for this channel (new cardio-respiratory channels): served as stored
            continue
        hint = (
            "'identity' would mean the unscaled clean signal, as on the v1 path, but the profile "
            "stores it scaled; "
            if _identity_like(pipe)
            else ""
        )
        raise CacheOnlyError(
            name,
            None,
            f"profile for channel {req} with pipeline {pipe.hash()}",
            f"{hint}profile {c.profile!r} stores pipeline {want}; pass pipelines='stored' or "
            "pipelines=physioex.data.steps.normalize.clean_pipelines()",
        )

    for spec in ds._subjects:
        sid = spec.subject_id
        try:
            ds._headers[sid] = EDFHeader.from_dict(c.header(sid))
        except CacheOnlyError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CacheOnlyError(
                name, sid, "header", f"{type(exc).__name__}: {exc}"
            ) from exc
        resolved = []
        for req, ch in zip(ds.channels, stored):
            if not c.has_channel(sid, ch):
                resolved.append(None)  # absent for this subject: zero-filled, as in v1
                continue
            resolved.append(
                ResolvedChannel(
                    request=req,
                    physical=f"{req}_{tag}",
                    modality=_modality(ch),
                    fs_in=c.channel_fs(sid, ch),
                    is_differential=False,
                )
            )
        if ds.channels and all(r is None for r in resolved):
            logger.warning(
                "[%s] %s: none of the requested channels is stored; its signals will be all zeros",
                name,
                sid,
            )
        ds._resolved[sid] = resolved


def _modality(ch: str) -> Optional[str]:
    # as BasePhysioDataset._resolve_clean: the envelope has no modality
    return {
        "EEG": "EEG",
        "EOG": "EOG",
        "EMG_ENV": None,
        "ECG": "ECG",
        "PPG": "PPG",
        "THX": "RESP",
        "ABD": "RESP",
    }.get(ch, "EMG")


# ----------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------


def labels(ds, spec) -> np.ndarray:
    return np.asarray(ds._v2.labels(spec.subject_id)).astype(np.int64)


def trim_excess_wake(
    ds, spec, labels: np.ndarray, keep_minutes: float = 30.0
) -> np.ndarray:
    """``BasePhysioDataset._trim_excess_wake`` on the stored (window) labels, anchored like v1.

    v1 trims the whole-night array around its first / last non-wake epoch, which can lie outside
    the stored window (Sleep-EDF: sleep before lights-off). The index keeps that span
    (``nonwake_span``, recording epochs); without it this falls back to trimming the window alone.
    Same defaults as v1 (``epoch_sec`` 30 in the keep count).
    """
    e = ds._v2.entry(spec.subject_id)
    span = e.get("nonwake_span")
    if span is None:
        if not getattr(ds, "_v2_warned_nonwake", False):
            logger.warning(
                "[v2] %s: index entries lack 'nonwake_span' (cache written before it existed); "
                "excess-wake trim falls back to the stored window and can differ from v1 when "
                "sleep lies outside the window. Rebuild or reconvert the profile.",
                type(ds).__name__,
            )
            ds._v2_warned_nonwake = True
        return ds._trim_excess_wake(labels)
    labels = np.asarray(labels, dtype=np.int16).copy()
    keep = int(keep_minutes * 60 / 30.0)
    lo = int(e["window"]["rec_first_epoch"])
    start = int(span[0]) - keep - lo  # window index of v1's trim_start
    if int(span[0]) - keep > 0 and start > 0:
        labels[: min(start, len(labels))] = -1
    end = int(span[1]) + 1 + keep - lo  # window index of v1's trim_end
    if end < len(labels):
        labels[max(end, 0) :] = -1
    return labels


def events(ds, spec) -> list:
    from physioex.data.events import dicts_to_events

    sid = spec.subject_id
    if sid not in ds._events_cache:
        ds._events_cache[sid] = dicts_to_events(ds._v2.events(sid))
    return ds._events_cache[sid]


def channel(ds, spec, resolved) -> np.ndarray:
    req = resolved.request
    if not isinstance(req, str) or req not in REQUEST_TO_CHANNEL:
        raise CacheOnlyError(ds.DATASET_NAME, spec.subject_id, f"channel {req!r}")
    x, _fs = ds._v2.signal(spec.subject_id, REQUEST_TO_CHANNEL[req])
    return x


def night_window(ds, spec) -> Optional[Tuple[float, float]]:
    """The stored window in recording seconds (``window_s``)."""
    w = ds._v2.window(spec.subject_id)["window_s"]
    return float(w[0]), float(w[1])


def clean_diagnostics(ds, subject_id: str) -> Dict[str, Any]:
    c: CacheV2 = ds._v2
    return {
        "level": c.clean_level(subject_id),
        "window_s": list(c.window(subject_id)["window_s"]),
    }


def get_splits(ds, fold: int = 0):
    return ds._v2.splits(fold)


# ----------------------------------------------------------------------------------------------
# guards of the raw hooks (installed at class level by BasePhysioDataset.__init_subclass__)
# ----------------------------------------------------------------------------------------------

#: Hooks that read the raw data; in cache-only mode they raise. ``get_splits`` is served instead.
RAW_HOOKS = (
    "_list_subjects",
    "_read_subject_labels",
    "_read_edf_header",
    "_read_subject_channel",
    "_read_subject_events",
    "_channel_header",
    "_lights_off_on",
    "_channel_preferences_for",
    "_filter_subset",
    "read_raw",
)
SERVED_HOOKS = {"get_splits": get_splits}


def _subject_of(args) -> Optional[str]:
    for a in args:
        sid = getattr(a, "subject_id", None)
        if sid is not None:
            return str(sid)
        if isinstance(a, str):
            return a
    return None


def guard(name: str, fn):
    """Wrap a dataset method so that it raises / is served from v2 in cache-only mode."""
    if getattr(fn, "__cache_only_guard__", False):
        return fn
    served = SERVED_HOOKS.get(name)

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        if self.__dict__.get("_cache_only", False):
            if served is not None:
                return served(self, *args, **kwargs)
            raise CacheOnlyError(
                getattr(self, "DATASET_NAME", None),
                _subject_of(args),
                f"raw access ({name})",
                "the dataset is in cache-only mode",
            )
        return fn(self, *args, **kwargs)

    wrapper.__cache_only_guard__ = True
    return wrapper


def install_guards(cls) -> None:
    init = cls.__dict__.get("__init__")
    if init is not None and cls.__name__ != "BasePhysioDataset":
        setattr(cls, "__init__", wrap_init(init))
    for name in RAW_HOOKS + tuple(SERVED_HOOKS):
        fn = cls.__dict__.get(name)
        if fn is None or isinstance(fn, (staticmethod, classmethod, property)):
            continue
        setattr(cls, name, guard(name, fn))
