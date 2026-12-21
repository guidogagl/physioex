"""Convert a v1 clean cache (pipe ``702cb90947921189``) to cache v2 without recomputing it.

    python -m physioex.data.cache_v2.convert --dataset dcsm [--out ROOT] [--workers N] [--with-cardioresp]

``docs/CACHE_V2_SPEC.md`` §5.6 ("Converter window") and §6. The brain channels (EEG, EOG, EMG, EMG_ENV,
LEG_L, LEG_R) are **byte copies** of the v1 arrays: the v1 ``signal.npy`` is already RobustScaled over the
whole night and stored as float16, and the writer's ``x[lo:hi].astype(np.float16)`` on a float16 memmap is
a plain copy of the window rows (no float32 round trip, NaN payloads included). Only float16 v1 arrays are
converted; any other dtype, a missing ``NIGHT_<tag>`` meta, a channel the cleaner resolved
(``diagnostics.resolved``) without its scaled array, or arrays whose zeroed region does not match the stored
window mark the subject "rebuild needed": it keeps its canonical place in the index as
``"excluded": "rebuild:<reason>"`` (``write_dataset(append=True)`` fills it later) and is listed in the
conversion report.

The slice is the **stored** ``diagnostics.window_s`` of ``NIGHT_<tag>/night/signal.meta.json``, never a
recomputed window. ``BaseDataset._night_window`` is recomputed only to flag ``window_stale`` (difference
> 1 epoch at either end). Labels are the dataset's current revision (``_load_or_compute_labels``) sliced to
the stored window. Nothing is written into the v1 cache (``readonly_v1_cache``).

``--with-cardioresp`` adds ECG / PPG / THX / ABD computed from the raw by the hook
``physioex.data.cleaning.cardioresp.cardioresp_clean_outputs`` with the **same stored window**, in the
same write.

The conversion report is written next to the profile folder, ``<out>/<dataset>/<profile>.convert_report.json``,
so it is neither in ``MANIFEST.sha256`` nor in the folder's file count.
"""

from __future__ import annotations

import argparse
import collections
import inspect
import json
import logging
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from physioex.data.cache_v2.layout import (
    CARDIORESP_CHANNELS,
    CHANNEL_TO_REQUEST,
    DEFAULT_PROFILE,
    NIGHT_CLEANER_CHANNELS,
    REQUEST_TO_CHANNEL,
    fs_token,
    profile_dir,
    samples_per_epoch,
    dataset_row_origin,
    dataset_row_sec,
    v2_dataset_key,
    window_rows,
)
from physioex.data.cache_v2.writer import (
    FLAT_RULE,
    ChannelSignal,
    DatasetPlan,
    DatasetSource,
    SubjectPlan,
    _jsonable,
    _physioex_sha,
    _raw_fingerprint,
    make_subject_plan,
)

logger = logging.getLogger(__name__)

#: The only v1 pipe converted (§5.6).
V1_PIPE_HASH = "702cb90947921189"
#: NightCleaner derivation key (``diagnostics.resolved``) -> stored channels it yields.
RESOLVED_TO_CHANNELS = {
    "eeg": ("EEG",),
    "eog": ("EOG",),
    "chin": ("EMG", "EMG_ENV"),
    "leg_l": ("LEG_L",),
    "leg_r": ("LEG_R",),
}
REPORT_SUFFIX = ".convert_report.json"

CardioHook = Callable[..., Dict[str, Any]]
CardioFs = Callable[[Any, Any], Dict[str, float]]


# ----------------------------------------------------------------------------------------------
# v1 tree
# ----------------------------------------------------------------------------------------------


@dataclass
class V1Subject:
    """What the plan pass learnt about one subject's v1 clean cache (metas and ``.npy`` headers only)."""

    night_meta: Optional[Dict[str, Any]] = None
    window_s: Optional[Tuple[float, float]] = None
    level: Optional[str] = None
    cleaner: Optional[str] = None
    channels: Dict[str, Tuple[str, float, int]] = field(
        default_factory=dict
    )  # ch -> (npy, fs, n_epochs)
    dtypes: Dict[str, str] = field(default_factory=dict)  # ch -> dtype of the meta
    pipe_spec: Optional[List[str]] = None
    rebuild: Optional[str] = None  # reason the subject cannot be byte-copied


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def npy_header(path: Path) -> Tuple[Tuple[int, ...], np.dtype]:
    """Shape and dtype from a ``.npy`` header (reads a few hundred bytes)."""
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(f)
        else:
            shape, _, dtype = np.lib.format.read_array_header_2_0(f)
    return tuple(shape), np.dtype(dtype)


def night_cache_name(ds) -> str:
    """Cache folder holding ``NIGHT_<tag>`` (T1's ``clean_night_cache_name`` when present)."""
    return str(getattr(ds, "clean_night_cache_name", None) or ds.DATASET_NAME)


def detect_tag(ds, sids: Sequence[str]) -> str:
    """NightCleaner tag of the v1 tree: the dataset's current one if present, else the first ``NIGHT_*`` found."""
    cur = ds.night_cleaner.spec().split(":")[1]
    roots = {
        ds.cache.dataset_root(night_cache_name(ds)),
        ds.cache.dataset_root(ds.DATASET_NAME),
    }
    for sid in list(sids)[:20]:
        for r in roots:
            d = r / "signals" / sid
            if (d / f"NIGHT_{cur}").exists():
                return cur
            if d.is_dir():
                found = sorted(
                    p.name[len("NIGHT_") :]
                    for p in d.iterdir()
                    if p.name.startswith("NIGHT_")
                )
                if found:
                    if found[0] != cur:
                        logger.warning(
                            "v1 NIGHT tag %s differs from the current cleaner tag %s",
                            found[0],
                            cur,
                        )
                    return found[0]
    return cur


def read_v1_subject(ds, sid: str, tag: str, epoch_sec: float) -> V1Subject:
    """Read the NIGHT meta and the six ``702cb909`` channel metas of ``sid`` (known paths, no walk).

    ``epoch_sec`` is the stored row length (``dataset_row_sec``: 30 s also for 20-s MASS cohorts).
    """
    v = V1Subject()
    cache = ds.cache
    meta = None
    for name in dict.fromkeys((night_cache_name(ds), ds.DATASET_NAME)):
        p = cache.signal_meta_path(name, sid, f"NIGHT_{tag}", "night")
        meta = _load_json(p) if p.exists() else None
        if meta is not None:
            break
    if meta is None:
        v.rebuild = "no_night_meta"
        return v
    v.night_meta = meta
    v.level = meta.get("level")
    v.cleaner = meta.get("cleaner")
    w = (meta.get("diagnostics") or {}).get("window_s")
    if w is None or len(w) != 2:
        v.rebuild = "no_window_s"
        return v
    v.window_s = (float(w[0]), float(w[1]))
    produced = set((meta.get("outputs") or {}).keys())
    # cleaner derivation -> outputs it yields (NightCleaner v3); base.py stores the resolved labels
    resolved = (meta.get("diagnostics") or {}).get("resolved") or {}
    chin_note = str(((meta.get("diagnostics") or {}).get("chin") or {}).get("note", ""))
    for key, label in resolved.items():
        if label:
            chs = RESOLVED_TO_CHANNELS.get(key, ())
            if key == "chin" and chin_note.startswith("envelope"):
                # chin already an envelope (Sleep-EDF, fs < 25): the cleaner passes it through as
                # EMG_ENV only and produces no EMG (cleaning/night.py, step 7)
                chs = ("EMG_ENV",)
            produced.update(CHANNEL_TO_REQUEST[c] for c in chs)
    for ch in NIGHT_CLEANER_CHANNELS:
        req = CHANNEL_TO_REQUEST[ch]
        phys = f"{req}_{tag}"
        mp = cache.signal_meta_path(ds.cache_name, sid, phys, V1_PIPE_HASH)
        npy = cache.signal_path(ds.cache_name, sid, phys, V1_PIPE_HASH)
        cm = _load_json(mp) if mp.exists() else None
        if cm is None:
            if (
                req in produced
            ):  # the cleaner resolved/produced it, the scaled array is missing
                v.rebuild = v.rebuild or f"missing:{ch}"
            continue
        dtype = str(cm.get("dtype", "float32"))
        v.dtypes[ch] = dtype
        if dtype != "float16":
            v.rebuild = v.rebuild or f"dtype={dtype}:{ch}"
            continue
        if v.pipe_spec is None:
            v.pipe_spec = list(cm.get("pipeline_spec") or [])
        fs = cm.get("fs_out") or cm.get("fs_in") or (meta.get("outputs") or {}).get(req)
        try:
            shape, dt = npy_header(npy)
        except (OSError, ValueError) as exc:
            v.rebuild = v.rebuild or f"unreadable:{ch}:{type(exc).__name__}"
            continue
        if dt != np.float16:
            v.rebuild = v.rebuild or f"npy_dtype={dt}:{ch}"
            continue
        if (
            fs is None
            or len(shape) != 2
            or shape[1] != samples_per_epoch(float(fs), epoch_sec)
        ):
            v.rebuild = v.rebuild or f"shape={list(shape)}@fs={fs}:{ch}"
            continue
        v.channels[ch] = (str(npy), float(fs), int(shape[0]))
    if not v.channels and v.rebuild is None:
        v.rebuild = "no_clean_channel"
    return v


def window_check(
    mm: np.ndarray,
    window_s: Tuple[float, float],
    rec_first: int,
    rec_end: int,
    epoch_sec: float,
    clip: Optional[float] = None,
    row_sec: Optional[float] = None,
    row_origin: float = 0.0,
) -> Optional[str]:
    """Is the array consistent with the stored window? None if yes, else the reason.

    The cleaner writes 0 outside the window it was run with and RobustScale maps those zeros to one
    constant, so the rows entirely outside the stored window (``lo-1`` and ``hi`` of ``window_rows``:
    ``floor(w0/ep)-1`` and ``ceil(w1/ep)`` for plain rows, when inside the array) must each hold a single value, the same on both sides; the first and last
    kept rows must not be single-valued, unless that value is ``±clip`` (RobustScale saturation, seen
    on 10 Hz EMG envelopes) and not the outside constant. Compared as uint16 bits.
    """
    n = mm.shape[0]
    lo_full, hi_full = window_rows(window_s, epoch_sec, row_sec, row_origin)
    consts = set()
    for r in (lo_full - 1, hi_full):
        if 0 <= r < n:
            row = np.asarray(mm[r]).view(np.uint16)
            if (row != row[0]).any():
                return f"outside_not_constant:row{r}"
            consts.add(int(row[0]))
    if len(consts) > 1:
        return "outside_values_differ"
    for r in sorted({rec_first, rec_end - 1}):
        row = np.asarray(mm[r]).view(np.uint16)
        if (row == row[0]).all():
            v = float(row[:1].view(np.float16)[0])
            saturated = clip is not None and abs(v) == float(np.float16(clip))
            if not saturated or int(row[0]) in consts:
                return f"inside_constant:row{r}"
    return None


def pipe_clip(pipe_spec: Optional[Sequence[str]]) -> Optional[float]:
    """``clip`` of the RobustScale step of a v1 pipe spec (``RobustScale(clip=20,...)`` -> 20.0)."""
    for step in pipe_spec or ():
        m = re.search(r"RobustScale\(.*?clip=([0-9.eE+-]+)", str(step))
        if m:
            return float(m.group(1))
    return None


def dtype_census(
    v1_dataset_dir: Path, manifest: Optional[Path] = None
) -> Dict[str, Dict[str, int]]:
    """``{channel: {dtype: n}}`` over the ``702cb909`` metas of one v1 dataset folder.

    ``manifest``: P0 inventory TSV (``f<TAB>relative path<TAB>size<TAB>mtime``) listing the files, so
    GPFS is not walked; without it the folder is globbed.
    """
    v1_dataset_dir = Path(v1_dataset_dir)
    suffix = f"/{V1_PIPE_HASH}/signal.meta.json"
    if manifest is not None:
        rels = []
        with open(manifest) as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2 and parts[1].endswith(suffix):
                    rels.append(parts[1])
        paths = [v1_dataset_dir / r for r in rels]
    else:
        paths = list(
            v1_dataset_dir.glob(f"signals/*/*/{V1_PIPE_HASH}/signal.meta.json")
        )
    out: Dict[str, Dict[str, int]] = collections.defaultdict(
        lambda: collections.Counter()
    )
    for p in paths:
        m = _load_json(p)
        ch = p.parent.parent.name.split("_clean_")[0]
        out[ch][str(m.get("dtype", "float32")) if m else "unreadable"] += 1
    return {k: dict(v) for k, v in sorted(out.items())}


# ----------------------------------------------------------------------------------------------
# Cardiorespiratory composite
# ----------------------------------------------------------------------------------------------


class _StoredWindow:
    """Dataset proxy whose ``_night_window`` returns the stored v1 window (everything else delegated)."""

    def __init__(self, ds, window):
        self._ds = ds
        self._window = window

    def _night_window(self, spec):  # noqa: ARG002
        return self._window

    def __getattr__(self, name):
        return getattr(self._ds, name)


def _default_cardio_hook() -> CardioHook:
    try:
        from physioex.data.cleaning.cardioresp import cardioresp_clean_outputs
    except ImportError as exc:  # T3 not merged yet
        raise RuntimeError(
            "--with-cardioresp needs physioex.data.cleaning.cardioresp.cardioresp_clean_outputs (T3)"
        ) from exc
    return cardioresp_clean_outputs


def default_cardio_fs(ds, spec) -> Dict[str, float]:
    """Plan-pass fs of ECG/PPG/THX/ABD: resolved from the header as the T3 hook resolves them."""
    from physioex.data.cleaning.cardioresp import CARDIORESP_REQUESTS
    from physioex.data.readers.edf import header_signal_index, resolve_channels

    header = ds._header_for(spec)
    names = list(CARDIORESP_REQUESTS)
    resolved = resolve_channels(
        [CARDIORESP_REQUESTS[ch] for ch in names],
        header.available_channels,
        header.channel_fs,
        preferences=ds._channel_preferences_for(spec),
        allow_missing=True,
        signal_index=header_signal_index(header),
    )
    return {ch: float(rc.fs_in) for ch, rc in zip(names, resolved) if rc is not None}


def call_cardio_hook(
    hook: CardioHook, ds, spec, window
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Run the hook with ``window`` as the night window; returns (outputs, absent reasons)."""
    absent: Dict[str, str] = {}
    params = inspect.signature(hook).parameters
    takes_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    # the T3 hook ``cardioresp_clean_outputs(dataset, spec, requests=None, clip=None)`` reports
    # absent channels as ``ChannelSignal(None, fs, absent=...)``, not through an ``absent`` dict
    kw = {"absent": absent} if ("absent" in params or takes_kw) else {}
    if "window" in params:
        out = hook(ds, spec, window=window, **kw)
    else:
        out = hook(_StoredWindow(ds, window), spec, **kw)
    out = dict(out or {})
    for ch, s in out.items():
        if isinstance(s, ChannelSignal) and s.absent and ch not in absent:
            absent[ch] = s.absent
    return out, absent


# ----------------------------------------------------------------------------------------------
# Source
# ----------------------------------------------------------------------------------------------


class V1CacheSource(DatasetSource):
    """Brain channels from the v1 ``702cb909`` arrays (float16 memmaps, byte copy); optional cardioresp.

    Events and ``events_source`` are inherited from :class:`DatasetSource` (dataset event cache, read-only).
    """

    def __init__(
        self,
        dataset,
        v1: Dict[str, V1Subject],
        cardio: bool = False,
        cardio_hook: Optional[CardioHook] = None,
        cardio_fs: Optional[CardioFs] = None,
    ):
        super().__init__(
            dataset, [CHANNEL_TO_REQUEST[c] for c in NIGHT_CLEANER_CHANNELS]
        )
        self.v1 = v1
        self.cardio = bool(cardio)
        self.cardio_hook = cardio_hook
        self.cardio_fs = cardio_fs or default_cardio_fs
        self._cardio_fs_memo: Dict[str, Dict[str, float]] = {}
        if self.cardio and self.cardio_hook is None:
            self.cardio_hook = _default_cardio_hook()

    def _cfs(self, sid: str) -> Dict[str, float]:
        if sid not in self._cardio_fs_memo:
            fs = self.cardio_fs(self.ds, self._specs[sid])
            self._cardio_fs_memo[sid] = {
                c: float(f) for c, f in fs.items() if c in CARDIORESP_CHANNELS
            }
        return self._cardio_fs_memo[sid]

    def channel_fs(self, subject_id: str) -> Dict[str, float]:
        out = {ch: fs for ch, (_, fs, _) in self.v1[subject_id].channels.items()}
        if self.cardio:
            out.update(self._cfs(subject_id))
        return out

    def signals(self, subject_id: str) -> Dict[str, ChannelSignal]:
        v = self.v1[subject_id]
        out: Dict[str, ChannelSignal] = {}
        for ch, (path, fs, n) in v.channels.items():
            mm = np.load(path, mmap_mode="r")
            if mm.dtype != np.float16 or mm.ndim != 2 or mm.shape[0] != n:
                raise ValueError(
                    f"{ch}: v1 array {mm.dtype}{mm.shape} differs from its header/meta"
                )
            out[ch] = ChannelSignal(mm, fs)
        if self.cardio:
            planned = self._cfs(subject_id)
            try:
                res, absent = call_cardio_hook(
                    self.cardio_hook, self.ds, self._specs[subject_id], v.window_s
                )
            except Exception as exc:  # noqa: BLE001  brain channels are still written
                logger.warning(
                    "[v2-convert] %s: cardioresp hook failed: %s", subject_id, exc
                )
                why = f"failed:{type(exc).__name__}: {exc}"[:200]
                res, absent = {}, {ch: why for ch in planned}
            for ch, fs in planned.items():
                if ch in res:
                    s = res[ch]
                    out[ch] = (
                        s
                        if isinstance(s, ChannelSignal)
                        else ChannelSignal(np.asarray(s[0]), float(s[1]))
                    )
                else:
                    out[ch] = ChannelSignal(
                        None, fs, absent=absent.get(ch, "not_produced")
                    )
        return out

    def window_s(self, subject_id: str) -> Optional[Tuple[float, float]]:
        return self.v1[subject_id].window_s

    def subject_info(self, subject_id: str) -> Dict[str, Any]:
        return {"clean_level": self.v1[subject_id].level}


# ----------------------------------------------------------------------------------------------
# Plan
# ----------------------------------------------------------------------------------------------


@dataclass
class ConvertPlan:
    plan: DatasetPlan
    v1: Dict[str, V1Subject]
    tag: str
    rebuild: Dict[
        str, str
    ]  # sid -> reason (index entry "excluded": "rebuild:<reason>")
    stale: List[str]
    dtype_counts: Dict[str, Dict[str, int]]


def _stale(stored, now, ep: float) -> bool:
    if stored is None:
        return False
    if now is None:
        return True
    return abs(float(stored[0]) - now[0]) > ep or abs(float(stored[1]) - now[1]) > ep


def _cardioresp_recipe():
    from physioex.data.cleaning.cardioresp import recipe_spec

    return recipe_spec()


def plan_conversion(
    dataset,
    tag: Optional[str] = None,
    cardio: bool = False,
    cardio_hook: Optional[CardioHook] = None,
    cardio_fs: Optional[CardioFs] = None,
    profile: str = DEFAULT_PROFILE,
    n_folds: Optional[int] = None,
) -> ConvertPlan:
    """Plan pass of the converter: stored windows, v1 channel metas, current labels, splits."""
    import physioex
    from physioex.data.steps.normalize import clean_pipelines

    ds = dataset
    ep = float(ds.epoch_length_sec)
    if str(ds.DATASET_NAME).endswith("_wearwin") or str(
        getattr(ds, "cache_name", "")
    ).endswith("_wearwin"):
        raise ValueError(f"{ds.DATASET_NAME}: *_wearwin is not a v2 alias (§5.6)")
    sids = [s.subject_id for s in ds._subjects]
    tag = tag or detect_tag(ds, sids)
    v1: Dict[str, V1Subject] = {}
    rebuild: Dict[str, str] = {}
    stale: List[str] = []
    dtype_counts: Dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    cleaners: collections.Counter = collections.Counter()
    pipe_specs: collections.Counter = collections.Counter()
    source = V1CacheSource(
        ds, v1, cardio=cardio, cardio_hook=cardio_hook, cardio_fs=cardio_fs
    )

    subjects: List[SubjectPlan] = []
    for k, spec in enumerate(ds._subjects):
        sid = spec.subject_id
        header = ds._headers.get(sid)
        common = dict(
            external_meta=_jsonable(dict(spec.external_meta or {})),
            header=_jsonable(header.to_dict()) if header is not None else {},
            raw_fingerprint=_raw_fingerprint(ds.root, spec),
        )
        v = read_v1_subject(ds, sid, tag, dataset_row_sec(ds))
        v1[sid] = v
        for ch, dt in v.dtypes.items():
            dtype_counts[ch][dt] += 1
        if v.rebuild is not None:
            rebuild[sid] = v.rebuild
            subjects.append(
                SubjectPlan(id=sid, excluded=f"rebuild:{v.rebuild}", **common)
            )
            continue
        cleaners[v.cleaner] += 1
        pipe_specs[json.dumps(v.pipe_spec)] += 1
        try:
            labels = np.asarray(ds._load_or_compute_labels(spec))
        except Exception as exc:  # noqa: BLE001
            subjects.append(SubjectPlan(id=sid, excluded="no_labels", **common))
            logger.warning("[%s] %s: labels unreadable (%s)", ds.DATASET_NAME, sid, exc)
            continue
        try:
            now = ds._night_window(spec)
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
        n_sig = min(n for (_, _, n) in v.channels.values())
        sp = make_subject_plan(
            sid,
            labels,
            v.window_s,
            n_sig,
            ch_fs,
            ep,
            dataset_row_sec(ds),
            dataset_row_origin(ds),
            **common,
        )
        if sp.excluded is None:
            for ch, (path, _, _) in v.channels.items():
                why = window_check(
                    np.load(path, mmap_mode="r"),
                    v.window_s,
                    sp.rec_first_epoch,
                    sp.rec_end_epoch,
                    ep,
                    clip=pipe_clip(v.pipe_spec),
                    row_sec=dataset_row_sec(ds),
                    row_origin=dataset_row_origin(ds),
                )
                if why:
                    rebuild[sid] = f"window:{ch}:{why}"
                    sp = SubjectPlan(
                        id=sid, excluded=f"rebuild:{rebuild[sid]}", **common
                    )
                    break
        if _stale(v.window_s, now, ep):
            stale.append(sid)
            if sp.excluded is None:
                sp.extra["window_stale"] = True
        subjects.append(sp)
        if (k + 1) % 50 == 0:
            logger.info("[%s] plan %d/%d", ds.DATASET_NAME, k + 1, len(ds._subjects))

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

    ref = clean_pipelines()["EEG_clean"]
    if ref.hash() != V1_PIPE_HASH:
        logger.warning(
            "clean_pipelines() hash %s != converted v1 pipe %s",
            ref.hash(),
            V1_PIPE_HASH,
        )
    if len(cleaners) > 1 or len(pipe_specs) > 1:
        raise ValueError(
            f"mixed v1 provenance: cleaners {dict(cleaners)}, pipe specs {dict(pipe_specs)}"
        )
    cleaner_spec = next(iter(cleaners), None) or f"NightCleaner:{tag}"
    pipe_spec = json.loads(next(iter(pipe_specs))) if pipe_specs else list(ref.spec())
    provenance = {
        "physioex_version": getattr(physioex, "__version__", None),
        "physioex_sha": _physioex_sha(),
        "cleaner_spec": cleaner_spec,
        "pipe_hash": V1_PIPE_HASH,
        "pipe_spec": pipe_spec,
        "dtype": "float16",
        "labels_revision": int(getattr(ds, "LABELS_REVISION", 1)),
        "epoch_sec": ep,
        **({"row_sec": dataset_row_sec(ds)} if dataset_row_sec(ds) != ep else {}),
        **(
            {"row_origin_sec": dataset_row_origin(ds)} if dataset_row_origin(ds) else {}
        ),
        "night_margin_sec": float(ds.NIGHT_MARGIN_SEC),
        "cardioresp_spec": (
            None
            if not cardio
            else ("custom-hook" if cardio_hook is not None else _cardioresp_recipe())
        ),
        "flat_rule": FLAT_RULE,
        "source": "converted-v1",
    }
    plan = DatasetPlan(
        dataset=v2_dataset_key(ds),
        profile=profile,
        subjects=subjects,
        splits=splits,
        n_folds=len(splits),
        provenance=provenance,
        source=source,
        variant=str(ds.DATASET_NAME),
    )
    return ConvertPlan(
        plan=plan,
        v1=v1,
        tag=tag,
        rebuild=rebuild,
        stale=stale,
        dtype_counts={c: dict(n) for c, n in sorted(dtype_counts.items())},
    )


# ----------------------------------------------------------------------------------------------
# Convert + report
# ----------------------------------------------------------------------------------------------


def report_path(out_root, dataset_key: str, profile: str = DEFAULT_PROFILE) -> Path:
    return (
        profile_dir(out_root, dataset_key, profile).parent / f"{profile}{REPORT_SUFFIX}"
    )


def convert_dataset(
    dataset,
    out_root=None,
    *,
    tag: Optional[str] = None,
    n_workers: int = 1,
    limits=None,
    cardio: bool = False,
    cardio_hook: Optional[CardioHook] = None,
    cardio_fs: Optional[CardioFs] = None,
    extra_report: Optional[Dict[str, Any]] = None,
    append: bool = False,
    n_parts: Optional[int] = None,
) -> Tuple[Path, Optional[Dict[str, Any]]]:
    """Plan + write + report, always under ``readonly_v1_cache()``. Returns (profile folder, report).

    ``append=True`` adds new subjects and fills the ``rebuild:``/``failed:`` entries of an existing
    profile (e.g. after the v1 arrays of those subjects were rebuilt).

    ``n_parts``: staged write (``writer.prepare_dataset``): only plan + preallocate here, the report
    inputs are saved in the stage folder and the report is written by ``stage finalize``; returns
    (profile folder, None).
    """
    from physioex.data.cache_v2.writer import (
        STAGE_DIR,
        prepare_dataset,
        readonly_v1_cache,
        write_dataset,
    )

    t0 = time.time()
    with readonly_v1_cache():  # label recomputation must never rewrite stale v1 labels
        cp = plan_conversion(
            dataset,
            tag=tag,
            cardio=cardio,
            cardio_hook=cardio_hook,
            cardio_fs=cardio_fs,
        )
        t1 = time.time()
        if n_parts:
            root = prepare_dataset(
                cp.plan, out_root, limits=limits, append=append, n_parts=n_parts
            )
        else:
            root = write_dataset(
                cp.plan, out_root, n_workers=n_workers, limits=limits, append=append
            )
    t2 = time.time()
    meta = {
        "dataset_class": f"{type(dataset).__module__}:{type(dataset).__qualname__}",
        "dataset": cp.plan.dataset,
        "variant": cp.plan.variant,
        "profile": cp.plan.profile,
        "out_root": None if out_root is None else str(out_root),
        "tag": cp.tag,
        "cardio": bool(cardio),
        "n_listed": len(dataset._subjects),
        "stale": cp.stale,
        "rebuild": cp.rebuild,
        "dtype_counts": cp.dtype_counts,
        "extra_report": extra_report or {},
        "t_plan": round(t1 - t0, 1),
        "t_write": round(t2 - t1, 1),
    }
    if n_parts:
        from physioex.data.cache_v2.index import atomic_write_text

        atomic_write_text(
            root / STAGE_DIR / "convert_meta.json", json.dumps(_jsonable(meta)) + "\n"
        )
        return root, None
    return root, write_report(root, meta)


def _resolve_class(path: Optional[str]):
    """``"module:Qual.Name"`` -> the class, or None when it cannot be imported."""
    if not path:
        return None
    import importlib

    mod_name, _, qual = path.partition(":")
    try:
        obj = sys.modules.get(mod_name) or importlib.import_module(mod_name)
        for part in qual.split("."):
            obj = getattr(obj, part)
    except Exception:  # noqa: BLE001 - fall back to the registry search of reindex
        return None
    return obj if isinstance(obj, type) else None


def _stamp_channel_spec(
    root: Path, dataset_class: Optional[str] = None
) -> Optional[str]:
    """Write ``provenance.channel_spec`` into a converted index; return the error text if it cannot.

    The converter copies v1 arrays and knows the NightCleaner only by its ``cleaner_spec``; the
    reindex path finds the cleaner with that spec and hashes each stored channel, exactly as the
    ``physioex.data.cache_v2.reindex`` CLI does for a pre-2.2 cache.
    """
    from physioex.data.cache_v2.reindex import ReindexError, reindex

    try:
        reindex(root, dataset_class=_resolve_class(dataset_class))
    except ReindexError as exc:
        logger.warning("%s: channel_spec not written (%s)", root, exc)
        return str(exc)
    return None


def write_report(root: Path, meta: Dict[str, Any]) -> Dict[str, Any]:
    """Conversion report of a written profile (``meta``: the plan facts saved by convert_dataset).

    Also stamps ``provenance.channel_spec`` (contract C4) into the converted index, as a build does:
    both write paths (single process and staged ``stage finalize``) end here.
    """
    from physioex.data.cache_v2.index import atomic_write_text, load_index

    out_root = meta["out_root"]
    channel_spec_error = _stamp_channel_spec(root, meta.get("dataset_class"))
    idx = load_index(root)
    kept = [s for s in idx["subjects"] if s.get("excluded") is None]
    excluded: Dict[str, List[str]] = collections.defaultdict(list)
    failed: Dict[str, str] = {}
    for s in idx["subjects"]:
        e = s.get("excluded")
        if e is None:
            continue
        if e.startswith("failed:"):
            failed[s["id"]] = e
        elif not e.startswith("rebuild:"):  # rebuild entries are reported below
            excluded[e].append(s["id"])
    groups: collections.Counter = collections.Counter()
    absent: collections.Counter = collections.Counter()
    for s in kept:
        for ch, e in s["channels"].items():
            groups[f"{ch}@{fs_token(e['fs'])}"] += 1
        for ch in s.get("absent", {}):
            absent[ch] += 1
    # NIGHT metas with empty ``outputs`` (most of WSC) cannot tell a missing scaled channel from one the
    # cleaner never produced: list kept subjects with fewer channels than the commonest set for review.
    sets = collections.Counter(frozenset(s["channels"]) for s in kept)
    common = max(sets, key=sets.get) if sets else frozenset()
    fewer = {
        s["id"]: sorted(common - set(s["channels"]))
        for s in kept
        if not common <= set(s["channels"])
    }
    files = {p.name: p.stat().st_size for p in sorted(root.iterdir()) if p.is_file()}
    rebuild_by: Dict[str, List[str]] = collections.defaultdict(list)
    for sid, why in meta["rebuild"].items():
        rebuild_by[why.split(":")[0]].append(sid)
    report = {
        "dataset": meta["dataset"],
        "variant": meta["variant"],
        "profile": meta["profile"],
        "out": str(root),
        "v1_tag": meta["tag"],
        "v1_pipe_hash": V1_PIPE_HASH,
        "with_cardioresp": bool(meta["cardio"]),
        "n_listed": meta["n_listed"],
        "n_converted": len(kept),
        "n_window_stale": len(meta["stale"]),
        "n_rebuild_needed": sum(
            1
            for s in idx["subjects"]
            if (s.get("excluded") or "").startswith("rebuild:")
        ),
        "n_excluded": {k: len(v) for k, v in excluded.items()},
        "n_failed": len(failed),
        "window_stale": meta["stale"],
        "rebuild_needed": {k: sorted(v) for k, v in rebuild_by.items()},
        "rebuild_reasons": meta["rebuild"],
        "excluded": {k: v for k, v in excluded.items()},
        "failed": failed,
        "v1_meta_dtypes": meta["dtype_counts"],
        "channel_groups": dict(sorted(groups.items())),
        "absent": dict(absent),
        "common_channel_set": sorted(common),
        "fewer_channels_than_common": fewer,
        "files": files,
        "n_files": len(files),
        "bytes": int(sum(files.values())),
        "time_s": {"plan": meta["t_plan"], "write": meta["t_write"]},
        "channel_spec_error": channel_spec_error,
        **(meta.get("extra_report") or {}),
    }
    rp = report_path(out_root, meta["dataset"], meta["profile"])
    atomic_write_text(rp, json.dumps(_jsonable(report), indent=1) + "\n")
    logger.info(
        "[v2-convert] %s: %d converted, %d stale, %d rebuild, %d failed; report %s",
        meta["dataset"],
        len(kept),
        len(meta["stale"]),
        len(meta["rebuild"]),
        len(failed),
        rp,
    )
    return report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m physioex.data.cache_v2.convert",
        description=__doc__.split("\n\n")[0],
    )
    ap.add_argument(
        "--dataset",
        required=True,
        help="registry name (physioex.data.datasets.REGISTRY)",
    )
    ap.add_argument(
        "--out", default=None, help="v2 root (default $PHYSIOEX_CACHE_DIR/v2)"
    )
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument(
        "--with-cardioresp",
        action="store_true",
        help="add ECG/PPG/THX/ABD from raw (T3 hook)",
    )
    ap.add_argument(
        "--root", default=None, help="raw dataset folder (default: the dataset's own)"
    )
    ap.add_argument(
        "--cache-dir", default=None, help="v1 cache root (default $PHYSIOEX_CACHE_DIR)"
    )
    ap.add_argument(
        "--tag", default=None, help="v1 NightCleaner tag (default: detected)"
    )
    ap.add_argument(
        "--dataset-kwargs", default="{}", help="JSON kwargs for the dataset constructor"
    )
    ap.add_argument(
        "--subjects-file",
        default=None,
        help="convert only these subject ids (one per line; tests)",
    )
    ap.add_argument(
        "--append",
        action="store_true",
        help="add new subjects and fill rebuild:/failed: entries of an existing profile",
    )
    ap.add_argument("--max-gb", type=float, default=None)
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--min-free-gb", type=float, default=0.0)
    ap.add_argument(
        "--parts",
        type=int,
        default=None,
        help="staged write: plan + preallocate only, then `stage work --part k` for k < N and `stage finalize`",
    )
    ap.add_argument(
        "--census-manifest",
        default=None,
        help="only print the v1 702cb909 meta dtype counts of the dataset, from this P0 manifest TSV",
    )
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    from physioex.data.datasets import get_dataset

    requests = [CHANNEL_TO_REQUEST[c] for c in NIGHT_CLEANER_CHANNELS]
    t0 = time.time()
    cls = get_dataset(args.dataset)
    orig = cls.__dict__.get("_list_subjects")
    if args.subjects_file:
        # class-level patch (restored at exit): the instance keeps an importable class, which
        # forkserver workers unpickle by reference; they never list subjects again
        keep_set = {
            ln.strip()
            for ln in Path(args.subjects_file).read_text().splitlines()
            if ln.strip()
        }
        base_list = cls._list_subjects

        def _list(self):
            return [s for s in base_list(self) if s.subject_id in keep_set]

        cls._list_subjects = _list
    try:
        return _run(args, cls, requests, t0)
    finally:
        if args.subjects_file:
            if orig is None:
                del cls._list_subjects
            else:
                cls._list_subjects = orig


def _run(args, cls, requests, t0) -> int:
    from physioex.data.cache_v2.writer import Limits, readonly_v1_cache
    from physioex.data.steps.normalize import clean_pipelines

    with readonly_v1_cache():
        ds = cls(
            root=args.root,
            channels=requests,
            pipelines={r: p for r, p in clean_pipelines().items() if r in requests},
            sequence_length=1,
            cache_dir=args.cache_dir,
            cache_enabled=True,
            **json.loads(args.dataset_kwargs),
        )
        if args.census_manifest:
            print(
                json.dumps(
                    dtype_census(
                        ds.cache.dataset_root(ds.cache_name), Path(args.census_manifest)
                    )
                )
            )
            return 0
        t1 = time.time()
        limits = Limits(
            max_bytes=int(args.max_gb * 1e9) if args.max_gb else None,
            max_files=args.max_files,
            min_free_bytes=int(args.min_free_gb * 1e9),
        )
        root, report = convert_dataset(
            ds,
            args.out,
            tag=args.tag,
            n_workers=args.workers,
            limits=limits,
            cardio=args.with_cardioresp,
            append=args.append,
            extra_report={"t_dataset_s": round(t1 - t0, 1)},
            n_parts=args.parts,
        )
    if report is None:
        print(json.dumps({"out": str(root), "staged_parts": args.parts}))
        return 0
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "out",
                    "n_listed",
                    "n_converted",
                    "n_window_stale",
                    "n_rebuild_needed",
                    "n_excluded",
                    "n_failed",
                    "channel_groups",
                    "n_files",
                    "bytes",
                    "time_s",
                    "v1_meta_dtypes",
                )
            }
        )
    )
    return 0


if __name__ == "__main__":
    # run the importable module, not ``__main__``: classes pickled by a staged write (``--parts``)
    # must resolve by their package path in the ``stage`` processes
    from physioex.data.cache_v2.convert import main as _main

    sys.exit(_main())
