"""BasePhysioDataset: abstract lazy-loading PyTorch Dataset with on-disk caching."""
from __future__ import annotations

import logging
import os
import random
import warnings
from abc import abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from physioex.data.pipeline import PreprocessingPipeline, CompiledPipeline
from physioex.data.steps import Identity
from physioex.data.cache import (
    ChannelCache,
    recommended_dtype,
    cast_to_cache_dtype,
    _encode_physical,
)
from physioex.data.readers.edf import (
    EDFHeader,
    ResolvedChannel,
    ChannelNotAvailableError,
    DEFAULT_PREFERENCES,
    edf_open_path,
    header_signal_index,
    probe_edf_header,
    resolve_channels,
    read_channel,
    _unit_scale_to_uv,
)
from physioex.data.presets import get_preset
from physioex.data.events import (
    SleepEvent,
    map_events_to_epochs,
    events_to_dicts,
    dicts_to_events,
)
from physioex.data.labels import get_label_transform
from physioex.data.modality import infer_channel_modality, ModalityType, MODALITY_TYPES
from physioex.data.cleaning.montage import ResolvedMontage, resolve_montage
from physioex.data.cleaning.night import CLEAN_CHANNELS, CleanNight, NightCleaner

logger = logging.getLogger("physioex.data")


# AASM 5-class sleep staging: W=0, N1=1, N2=2, N3=3, REM=4. -1 marks
# unscored / corrupt / missing epochs. Any label value outside this set
# is considered invalid and will be coerced to -1 by ``_sanitize_labels``.
AASM_VALID_LABELS = (-1, 0, 1, 2, 3, 4)


def _reported_unit(unit: str) -> str:
    """Unit of a channel as returned by the readers: mV/V are converted to µV
    on read (``readers.edf._unit_scale_to_uv``), so they are reported as "uV"."""
    return "uV" if _unit_scale_to_uv(str(unit)) != 1.0 else str(unit)


def get_data_root() -> Path:
    """Return the base data directory from PHYSIOEX_DATA env var.

    Raises:
        ValueError: If PHYSIOEX_DATA is not set.
    """
    from physioex.data.cache_v2.cache_only import NO_RAW_ROOT as _NRR, no_raw_active

    if (
        no_raw_active()
    ):  # a dataset is being built in cache-only mode: no raw root at all
        return Path(_NRR)
    env_root = os.environ.get("PHYSIOEX_DATA")
    if env_root is None:
        from physioex.data.cache_v2.cache_only import NO_RAW_ROOT, env_cache_only

        if env_cache_only():  # cache-only mode never reads the raw tree
            return Path(NO_RAW_ROOT)
        raise ValueError(
            "PHYSIOEX_DATA environment variable is not set. "
            "Set it to the root directory containing all datasets, "
            "or pass the 'root' parameter explicitly."
        )
    return Path(env_root)


@dataclass
class SubjectSpec:
    """Metadata describing how to locate a single subject's raw data.

    Returned by ``BasePhysioDataset._list_subjects()``.  Lightweight -- must
    not itself load signal data.
    """

    subject_id: str
    edf_path: Path
    label_path: Optional[Path] = None
    external_meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RawChannel:
    """One channel read at its native rate, before any pipeline (``read_raw``).

    ``name`` is the resolved physical channel (``"C4-M1"``, or ``"F4-M1"`` for a
    differential pair built from two EDF signals); ``request`` is what was asked
    for (``"EEG"``); ``unit`` is the header's physical dimension.
    """

    name: str
    data: np.ndarray
    fs: float
    unit: str
    modality: str
    request: str


class BasePhysioDataset(Dataset):
    """Abstract base class for lazy-loading EDF-based sleep datasets.

    Subclasses must implement:
      - ``_list_subjects()`` -> list[SubjectSpec]
      - ``_read_subject_labels(spec)`` -> np.ndarray of int per-epoch labels

    Subclasses typically override:
      - ``DATASET_NAME`` (class attribute, used as cache directory name)
      - ``CHANNEL_PREFERENCES`` (class attribute, per-modality preference lists)

    Optional overrides:
      - ``_read_edf_header(spec)`` to inject external metadata
      - ``_read_subject_channel(spec, resolved)`` for non-EDF formats
    """

    # Subclasses must set this
    DATASET_NAME: str = "base"

    # Default preferences (can be overridden per-subclass)
    CHANNEL_PREFERENCES: Dict[str, List] = DEFAULT_PREFERENCES

    #: Recipe of the clean channels (physioex.data.cleaning.montage.CleanMontage), None when the
    #: dataset has none. Independent of CHANNEL_PREFERENCES, which it does not change.
    CLEAN_MONTAGE = None

    #: Wake kept around the sleep period in the night window of the clean channels (seconds).
    NIGHT_MARGIN_SEC: float = 1800.0

    #: Keep the cleaned night itself (all outputs, float32) in the cache, besides the per-channel
    #: arrays. False halves the disk of a cache fill that requests every clean channel of a
    #: subject at once; the diagnostics are cached either way.
    CACHE_CLEAN_NIGHT: bool = True

    # Epoch length in seconds (30 for humans, 4 for mouse)
    DEFAULT_EPOCH_LENGTH_SEC: float = 30.0

    #: Revision of the label reader. Cached labels store the revision they were computed with; a cache with a
    #: LOWER revision is stale (the reader changed how labels are built) and is recomputed. Caches without the
    #: key count as revision 1. Bump it in a subclass whenever a fix changes the labels it returns.
    LABELS_REVISION: int = 1

    #: Cache directory for headers and preprocessed signals. ``None`` (default) uses ``DATASET_NAME``. Set it
    #: when several variants of one release (group, site or cohort filters) read the same files: they then
    #: share one cache instead of preprocessing every night again under each variant name.
    CACHE_NAME: Optional[str] = None

    #: Cache directory for labels and events. ``None`` (default) uses the signal cache name. Set it when a
    #: variant reads different annotations of the same signals.
    LABELS_CACHE_NAME: Optional[str] = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # cache-only mode (physioex.data.cache_v2.cache_only): raw hooks of every subclass raise,
        # an overridden get_splits is served from the v2 index
        from physioex.data.cache_v2.cache_only import install_guards

        install_guards(cls)

    @property
    def cache_only(self) -> bool:
        """True when the dataset reads only the v2 cache (no raw access)."""
        return bool(self.__dict__.get("_cache_only", False))

    @property
    def cache_name(self) -> str:
        """Directory name of the header and signal cache."""
        return self.CACHE_NAME or self.DATASET_NAME

    @property
    def labels_cache_name(self) -> str:
        """Directory name of the label and event cache."""
        return self.LABELS_CACHE_NAME or self.cache_name

    @property
    def clean_night_cache_name(self) -> str:
        """Directory name of the cleaned night (``NIGHT_<tag>`` and its outputs).

        Keyed on the class attributes, not on the overridable properties: variants that set ``CACHE_NAME``
        (site, group or cohort filters of one release) share the night of that cache; aliases that only
        override the ``cache_name`` property (e.g. the ``*_wear`` / ``*_wearwin`` readers of downstream
        repos) keep ``DATASET_NAME`` and so read the night of the dataset they extend. A plain dataset uses
        ``DATASET_NAME``, as before.

        Known issue: the night window comes from the labels, so a variant on other annotations
        (``LABELS_CACHE_NAME``, e.g. ``hsp_challenge`` caisr) should have its own night. It does not, on
        purpose: the processed clean channels are still keyed by ``cache_name``, so splitting only the night
        would re-clean every night into a new folder while still reading the old channels. Split both
        together, or neither.
        """
        return self.CACHE_NAME or self.DATASET_NAME

    def __init__(
        self,
        root: Optional[str] = None,
        channels: Optional[List[Union[str, Dict]]] = None,
        pipelines: Union[
            PreprocessingPipeline, str, Dict[str, Union[PreprocessingPipeline, str]]
        ] = "raw",
        sequence_length: int = 21,
        subset: Optional[str] = None,
        cache_dir: Optional[str] = None,
        cache_enabled: bool = True,
        epoch_length_sec: Optional[float] = None,
        label_transform: Union[str, Callable, None] = None,
        skip_corrupt: bool = True,
        skip_subjects_without_channels: bool = True,
        stage_map: Optional[Dict] = None,
        trim_excess_wake: bool = True,
        trim_mode: str = "excess_wake",
        memmap_cache_size: int = 1000,
        cache_only: bool = False,
    ):
        super().__init__()
        from physioex.data.cache_v2 import cache_only as _v2co

        cache_only = bool(cache_only) or _v2co.env_cache_only()
        if root is None and cache_only:
            root = _v2co.NO_RAW_ROOT
        if root is None:
            raise TypeError(
                f"{self.__class__.__name__}.__init__() missing required argument: 'root'. "
                "Set the PHYSIOEX_DATA environment variable or pass 'root' explicitly."
            )
        self.root = str(root)
        # channels=None means "load ALL channels found across the dataset".
        # Resolved after header probing in _init_headers_and_resolution.
        self._channels_request = channels  # raw user input (may be None)
        self.channels = list(channels) if channels is not None else []
        self.sequence_length = int(sequence_length)
        self.subset = subset
        self.epoch_length_sec = (
            float(epoch_length_sec)
            if epoch_length_sec is not None
            else self.DEFAULT_EPOCH_LENGTH_SEC
        )
        # ``label_transform`` accepts a named label scheme (e.g. ``"aasm4"``)
        # as well as a callable: string names are resolved through
        # ``physioex.data.labels.get_label_transform``.
        self.label_transform = (
            get_label_transform(label_transform)
            if isinstance(label_transform, str)
            else label_transform
        )
        self.skip_corrupt = bool(skip_corrupt)
        self.skip_subjects_without_channels = bool(skip_subjects_without_channels)
        self.stage_map = stage_map
        # If True (default), excess pre-/post-sleep wake epochs are marked as -1
        # so they are ignored by the loss without being dropped from the index.
        self.trim_excess_wake = bool(trim_excess_wake)
        # "excess_wake" (default): only the rule above. "main_period": keep the
        # main sleep period (``_main_sleep_period``): labels outside it become -1
        # and sequence windows whose centre falls outside it leave the index.
        # Meant for recordings with naps or 18-20 h of wake (DCSM).
        if trim_mode not in ("excess_wake", "main_period"):
            raise ValueError(
                f"trim_mode must be 'excess_wake' or 'main_period'; got {trim_mode!r}"
            )
        self.trim_mode = trim_mode
        self._main_period: Dict[str, Tuple[int, int]] = {}
        self._window_offset: Dict[str, int] = {}
        # When False, all disk I/O for headers, labels, and signals is bypassed.
        # Data is computed on-the-fly and returned in-memory without reading or
        # writing to the cache directory.
        self.cache_enabled = bool(cache_enabled)
        # In-memory cache for label arrays AFTER runtime transforms (trim, etc.).
        # Keeps disk cache stable while allowing runtime flags to change without
        # invalidation.
        self._labels_cache: Dict[str, np.ndarray] = {}
        self._events_cache: Dict[str, List[SleepEvent]] = {}
        # LRU cache for open memmap file handles. Avoids repeated mmap() calls
        # which are expensive on NFS (~0.16ms per call on network filesystems).
        # Cache key is (subject_id, physical_channel, pipeline_hash).
        self._memmap_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._memmap_cache_size = int(memmap_cache_size)
        self._memmap_cache_hits = 0
        self._memmap_cache_misses = 0

        self.cache = ChannelCache(cache_dir)

        # Normalize pipelines into either a single pipeline (applied to all
        # channels) or a dict[request_key -> pipeline].  Request keys can be
        # modality names or physical channel strings; resolution is attempted
        # first by modality/request, then by physical name after channel
        # resolution.
        self._pipelines_spec = self._normalize_pipelines(
            _v2co.resolve_pipelines(pipelines, cache_only)
        )

        # Cache-only mode: everything from the v2 cache, nothing from the raw or the v1 cache
        self._cache_only = cache_only
        if cache_only:
            self.cache_enabled = False
            self._v2 = _v2co.open_for(self)

        # Discover subjects
        if cache_only:
            self._subjects: List[SubjectSpec] = _v2co.list_subjects(self)
        else:
            self._subjects: List[SubjectSpec] = self._list_subjects()
        if subset is not None and not cache_only:
            self._subjects = self._filter_subset(self._subjects, subset)

        if not self._subjects:
            warnings.warn(
                f"[{self.DATASET_NAME}] No subjects found under root={self.root!r} "
                f"(subset={subset!r})"
            )

        # Probe all headers (uses disk cache) and pre-resolve channels per
        # subject.
        self._headers: Dict[str, EDFHeader] = {}
        self._resolved: Dict[str, List[ResolvedChannel]] = {}
        self._compiled_pipelines: Dict[Tuple[str, float, str], CompiledPipeline] = {}
        # Per-subject label arrays (loaded lazily)
        self._n_epochs: Dict[str, int] = {}

        # Clean channels (EEG_clean, ...): recipe resolved per subject, last nights cleaned kept in memory
        self._clean: Dict[str, ResolvedMontage] = {}
        self._clean_memo: "OrderedDict[str, CleanNight]" = OrderedDict()
        self._night_cleaner: Optional[NightCleaner] = None

        self._init_headers_and_resolution()

        # Build flat index mapping for sequence mode
        self._build_index()

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------

    @abstractmethod
    def _list_subjects(self) -> List[SubjectSpec]:
        """Return the subject manifest.  Lightweight: must NOT load signal data."""
        raise NotImplementedError

    @abstractmethod
    def _read_subject_labels(self, spec: SubjectSpec) -> np.ndarray:
        """Return per-epoch label array (int, -1 for unscored)."""
        raise NotImplementedError

    def _read_edf_header(self, spec: SubjectSpec) -> EDFHeader:
        """Default EDF header probe.  Subclasses may override to add external
        metadata."""
        return probe_edf_header(spec.edf_path)

    def _open_edf(self, spec: SubjectSpec):
        """Open the subject's EDF (pyedflib on :func:`edf_open_path`).

        Every EDF read of the pipeline (header, channels, clean inputs,
        cardiorespiratory channels) goes through here, so a dataset whose files
        need another reader (e.g. :class:`~physioex.data.readers.edf.GapAwareEdfReader`
        for ``EDF+D``) overrides this one method.
        """
        import pyedflib

        return pyedflib.EdfReader(str(edf_open_path(spec.edf_path)))

    def _read_subject_channel(
        self, spec: SubjectSpec, resolved: ResolvedChannel
    ) -> Tuple[np.ndarray, float]:
        """Default: open EDF via pyedflib and read the channel.  Override for
        non-EDF formats."""
        with self._open_edf(spec) as f:
            return read_channel(f, resolved)

    def _channel_header(self, spec: SubjectSpec, resolved: ResolvedChannel) -> Dict:
        """Per-channel header metadata for header-aware pipeline steps.

        Returns a dict with ``physical_dimension`` and, for differential
        pairs, the combined ``physical_min`` / ``physical_max`` (the
        min/max of the wider channel, since ``|A - B| <= max_range``).
        Subclasses reading non-EDF sources should override this to provide
        their own header fields; on any failure it returns ``{}`` so that
        header-aware steps (``PhysicalScale``) degrade to passthrough with
        a warning.
        """
        indices = resolved._indices
        if not indices:
            return {}
        try:
            with self._open_edf(spec) as f:
                if resolved.is_differential:
                    if len(indices) != 2:
                        return {}
                    i0, i1 = indices
                    unit0 = f.getPhysicalDimension(i0)
                    unit1 = f.getPhysicalDimension(i1)
                    min0, max0 = f.getPhysicalMinimum(i0), f.getPhysicalMaximum(i0)
                    min1, max1 = f.getPhysicalMinimum(i1), f.getPhysicalMaximum(i1)
                    pmin = min(float(min0), float(min1))
                    pmax = max(float(max0), float(max1))
                    return {
                        "physical_dimension": str(unit0).strip(),
                        "physical_min": pmin,
                        "physical_max": pmax,
                    }
                i0 = indices[0]
                return {
                    "physical_dimension": str(f.getPhysicalDimension(i0)).strip(),
                    "physical_min": float(f.getPhysicalMinimum(i0)),
                    "physical_max": float(f.getPhysicalMaximum(i0)),
                }
        except Exception as exc:
            logger.warning(
                f"[{self.DATASET_NAME}] {spec.subject_id}: could not read the "
                f"channel header ({type(exc).__name__}: {exc}); header-aware "
                f"steps (PhysicalScale) will pass the signal through"
            )
            return {}

    def _filter_subset(
        self, subjects: List[SubjectSpec], subset: str
    ) -> List[SubjectSpec]:
        """Default: return subjects unchanged.  Dataset subclasses can override
        for subsetting."""
        return subjects

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if idx < 0 or idx >= self._length:
            raise IndexError(f"Index {idx} out of range [0, {self._length})")

        if self.sequence_length > 0:
            return self._get_sequence_item(idx)
        else:
            return self._get_recording_item(idx)

    def split(
        self, fold: int = 0
    ) -> Tuple[np.ndarray, List[Tuple[int, str]], List[Tuple[int, str]]]:
        """Return train/valid/test indices compatible with
        ``physioex/data/dataset.py:PhysioExDataset.split``.

        Training: flat integer indices into the sequence-mode ``__getitem__``.
        Valid/Test: list of ``(dataset_idx, subject_id)`` tuples matching the
        legacy API.  The convention is: one dataset here -> ``dataset_idx=0``
        for all subjects.
        """
        train_ids, valid_ids, test_ids = self.get_splits(fold=fold)
        train_flat = self._subject_ids_to_flat_indices(train_ids)
        valid_subjects = [(0, sid) for sid in valid_ids]
        test_subjects = [(0, sid) for sid in test_ids]
        return np.asarray(train_flat, dtype=np.int64), valid_subjects, test_subjects

    def get_splits(self, fold: int = 0) -> Tuple[List[str], List[str], List[str]]:
        """Return ``(train, valid, test)`` subject_id lists.

        Default: random 70/15/15 split with seed ``42 + fold``.
        Subclasses can override to provide custom benchmark folds.
        """
        rng = random.Random(42 + int(fold))
        ids = [s.subject_id for s in self._subjects]
        rng.shuffle(ids)
        n = len(ids)
        n_train = int(0.70 * n)
        n_valid = int(0.15 * n)
        train = ids[:n_train]
        valid = ids[n_train : n_train + n_valid]
        test = ids[n_train + n_valid :]
        return train, valid, test

    def probe(self, subject: Union[int, str, None] = None) -> Dict[str, Any]:
        """Return discovered channels + metadata for a subject (int index,
        string id, or ``None`` = first)."""
        spec = self._spec_for(subject)
        header = self._header_for(spec)
        return {
            "subject_id": spec.subject_id,
            "available_channels": list(header.available_channels),
            "channel_fs": dict(header.channel_fs),
            "channel_units": dict(header.channel_units),
            "patient_meta": dict(header.patient_meta),
            "duration_sec": header.duration_sec,
        }

    def _channel_preferences_for(self, spec: SubjectSpec) -> Dict[str, List]:
        """Channel preferences used to resolve ``spec``'s channels.

        Default: the class attribute ``CHANNEL_PREFERENCES`` for every subject.
        Datasets override this to choose per recording (e.g. the better-graded
        electrode of a night).
        """
        return self.CHANNEL_PREFERENCES

    def _spec_for(self, subject: Union[int, str, None]) -> SubjectSpec:
        """Subject by flat index, by id, or the first one (``None``)."""
        if subject is None:
            return self._subjects[0]
        if isinstance(subject, (int, np.integer)):
            return self._subjects[int(subject)]
        matches = [s for s in self._subjects if s.subject_id == subject]
        if not matches:
            raise KeyError(f"Subject {subject!r} not found")
        return matches[0]

    def _header_for(self, spec: SubjectSpec) -> EDFHeader:
        header = self._headers.get(spec.subject_id)
        if header is None:
            header = self._load_or_probe_header(spec)
        return header

    def read_raw(
        self,
        subject: Union[int, str, None] = None,
        channels: Optional[List[Union[str, Tuple[str, str]]]] = None,
    ) -> Dict[str, RawChannel]:
        """Read whole-recording channels at their native rate, without any pipeline.

        Unlike ``__getitem__``, nothing is filtered, resampled, normalised,
        epoched or cached: this is the signal as stored, in its physical unit,
        from sample 0 of the recording (the same origin as epoch 0 of the
        labels). Use it for display (``physioex.viz.raw_night``) or for export.

        Args:
            subject: flat subject index, subject id, or ``None`` for the first.
            channels: channel requests, resolved like the constructor's
                ``channels`` (modality names, physical names or
                ``(a, b)`` differential pairs). Default: the dataset's own
                requests, with the resolution already made for this subject.

        Returns:
            Ordered dict ``{physical name: RawChannel}``; requests that cannot
            be resolved for this subject are left out.
        """
        spec = self._spec_for(subject)
        header = self._header_for(spec)
        if channels is None:
            requests = list(self.channels)
            resolved = self._resolved.get(spec.subject_id)
            if resolved is None:
                resolved = resolve_channels(
                    requests,
                    header.available_channels,
                    header.channel_fs,
                    preferences=self._channel_preferences_for(spec),
                    allow_missing=True,
                    signal_index=header_signal_index(header),
                )
        else:
            requests = list(channels)
            resolved = resolve_channels(
                requests,
                header.available_channels,
                header.channel_fs,
                preferences=self._channel_preferences_for(spec),
                allow_missing=True,
                signal_index=header_signal_index(header),
            )
        out: Dict[str, RawChannel] = OrderedDict()
        for req, rc in zip(requests, resolved):
            if rc is None:
                continue
            data, fs = self._read_subject_channel(spec, rc)
            phys = rc.physical
            name = "-".join(map(str, phys)) if isinstance(phys, tuple) else str(phys)
            unit = _reported_unit(
                header.channel_units.get(
                    header.label_of(rc._indices[0]) if rc._indices else "", ""
                )
            )
            out[name] = RawChannel(
                name=name,
                data=np.asarray(data),
                fs=float(fs),
                unit=str(unit),
                modality=infer_channel_modality(str(req)).name,
                request=str(req),
            )
        return out

    def available_channels(self) -> Dict[str, int]:
        """Return all unique channel names found across the dataset with their
        occurrence count. Useful for discovering what channels to request.

        Returns:
            dict mapping ``physical_channel_name`` -> number of subjects
            that have it.
        """
        from collections import Counter

        counts: Counter = Counter()
        for spec in self._subjects:
            header = self._headers.get(spec.subject_id)
            if header is not None:
                counts.update(header.available_channels)
        return dict(counts.most_common())

    def get_n_subjects(self) -> int:
        """Return the number of subjects in this dataset."""
        return len(self._subjects)

    # ------------------------------------------------------------------
    # Internal: label sanitization + safe slicing
    # ------------------------------------------------------------------

    @staticmethod
    def _sanitize_labels(labels: np.ndarray) -> np.ndarray:
        """Coerce a per-epoch label array to AASM 5-class + ``-1``.

        Any value not in ``AASM_VALID_LABELS`` (i.e. outside ``{-1, 0..4}``)
        is replaced with ``-1``. This is the contract consumers rely on:
        every epoch in the dataset either has a valid AASM stage or is
        marked as unscored (``-1``) -- never a foreign value.
        """
        labels = np.asarray(labels, dtype=np.int16)
        if labels.size == 0:
            return labels
        valid_mask = np.isin(labels, AASM_VALID_LABELS)
        if valid_mask.all():
            return labels
        n_invalid = int((~valid_mask).sum())
        logger.warning(
            f"_sanitize_labels: {n_invalid}/{labels.size} labels out of "
            f"AASM 5-class range; coercing to -1"
        )
        return np.where(valid_mask, labels, -1).astype(np.int16)

    @staticmethod
    def _safe_slice(arr, start: int, end: int, fill_value):
        """Slice ``arr[start:end]``; pad with ``fill_value`` if the source is
        shorter than the requested range.

        Guarantees the returned array has exactly ``end - start`` entries on
        the leading axis. Used to keep labels and signals aligned even when
        an EDF is truncated or a label array is shorter than expected.

        NOTE: Avoids np.asarray() to preserve memmap lazy loading from cache.
        """
        length = int(end - start)
        if length <= 0:
            raise ValueError(f"_safe_slice requires end > start, got {start}..{end}")
        # arr is already np.ndarray or memmap from cache - no conversion needed
        # Clamp start and end to valid array bounds
        actual_start = max(0, min(start, arr.shape[0]))
        actual_end = max(actual_start, min(end, arr.shape[0]))
        taken = arr[actual_start:actual_end]
        missing = length - taken.shape[0]
        if missing <= 0:
            return taken[:length]  # extra safety: truncate if somehow too long
        # Infer trailing shape from array (not from taken, which may be empty)
        trailing = tuple(arr.shape[1:]) if arr.ndim > 1 else ()
        pad_shape = (missing,) + trailing
        pad = np.full(pad_shape, fill_value, dtype=arr.dtype)
        if taken.shape[0] > 0:
            return np.concatenate([taken, pad], axis=0)
        return pad

    @staticmethod
    def _trim_excess_wake(
        labels: np.ndarray,
        wake_value: int = 0,
        keep_minutes: float = 30.0,
        epoch_sec: float = 30.0,
    ) -> np.ndarray:
        """Mark excess pre-/post-sleep wake epochs as ``-1``.

        Keeps up to *keep_minutes* of contiguous wake before the first
        non-wake epoch and after the last non-wake epoch.  Everything
        beyond that window is set to ``-1`` so that
        ``CrossEntropyLoss(ignore_index=-1)`` ignores it during training.

        Epochs are **not** dropped -- they stay in the index so that
        sequence indices remain stable.

        Args:
            labels: 1D integer array with values in ``{-1, 0, 1, 2, 3, 4}``.
            wake_value: the label integer for Wake (default ``0``).
            keep_minutes: minutes of wake to keep at each boundary (default 30).
            epoch_sec: duration of a single epoch in seconds (default 30).
        Returns:
            A new array (copy) with excess wake positions set to ``-1``.
        """
        labels = np.asarray(labels, dtype=np.int16).copy()
        n = labels.shape[0]
        if n == 0:
            return labels

        keep_epochs = int(keep_minutes * 60 / epoch_sec)

        # Find the first and last non-wake, non-ignored epoch
        non_wake = np.where((labels != wake_value) & (labels >= 0))[0]
        if len(non_wake) == 0:
            return labels  # all wake or all ignored -- nothing to trim

        first_sleep = non_wake[0]
        last_sleep = non_wake[-1]

        # Mark leading wake beyond the keep window
        trim_start = max(0, first_sleep - keep_epochs)
        if trim_start > 0:
            labels[:trim_start] = -1

        # Mark trailing wake beyond the keep window
        trim_end = min(n, last_sleep + 1 + keep_epochs)
        if trim_end < n:
            labels[trim_end:] = -1

        return labels

    @staticmethod
    def _main_sleep_period(
        labels: np.ndarray,
        max_gap: int = 120,
        margin: int = 60,
        wake_value: int = 0,
    ) -> Tuple[int, int]:
        """Epoch range ``[lo, hi)`` of the main sleep period.

        Sleep epochs (scored, not wake) are grouped into blocks split by runs
        of more than *max_gap* epochs without sleep; the block with the most
        sleep epochs is kept and widened by *margin* epochs on each side.
        Naps and long wake stretches far from the night fall outside.

        Args:
            labels: 1D integer array with values in ``{-1, 0, 1, 2, 3, 4}``.
            max_gap: largest run of non-sleep epochs inside one block (default
                120 = 1 h).
            margin: epochs kept before and after the block (default 60 = 30 min).
            wake_value: the label integer for Wake (default ``0``).
        Returns:
            ``(lo, hi)``; ``(0, len(labels))`` when nothing is scored as sleep.
        """
        labels = np.asarray(labels)
        n = int(labels.shape[0])
        sleep = np.where((labels != wake_value) & (labels >= 0))[0]
        if len(sleep) == 0:
            return 0, n
        cuts = np.where(np.diff(sleep) > max_gap)[0]
        blocks = np.split(sleep, cuts + 1)
        best = max(blocks, key=len)
        return max(0, int(best[0]) - margin), min(n, int(best[-1]) + 1 + margin)

    def _get_labels(self, spec: SubjectSpec) -> np.ndarray:
        """Return labels for a subject with all runtime transforms applied.

        Order: disk-load (sanitized) -> ``_trim_excess_wake`` if enabled.
        Result is cached in memory for the lifetime of the dataset instance.
        """
        if spec.subject_id in self._labels_cache:
            return self._labels_cache[spec.subject_id]
        labels = self._load_or_compute_labels(spec)
        if self.trim_mode == "main_period":
            lo, hi = self._main_sleep_period(labels)
            self._main_period[spec.subject_id] = (lo, hi)
            labels = np.asarray(labels, dtype=np.int16).copy()
            labels[:lo] = -1
            labels[hi:] = -1
        if self.trim_excess_wake:
            if self.cache_only:  # anchored on the whole-night non-wake span, as v1
                from physioex.data.cache_v2 import cache_only as _v2co

                labels = _v2co.trim_excess_wake(self, spec, labels)
            else:
                labels = self._trim_excess_wake(labels)
        self._labels_cache[spec.subject_id] = labels
        return labels

    # ------------------------------------------------------------------
    # Events: per-epoch temporal event metadata
    # ------------------------------------------------------------------

    def _read_subject_events(self, spec: SubjectSpec) -> List[SleepEvent]:
        """Return temporal events for a subject. Override in subclasses that have event data."""
        return []

    def _load_or_compute_events(self, spec: SubjectSpec) -> List[SleepEvent]:
        """Load events from cache or parse from source."""
        if self.cache_only:
            from physioex.data.cache_v2 import cache_only as _v2co

            return _v2co.events(self, spec)
        if spec.subject_id in self._events_cache:
            return self._events_cache[spec.subject_id]
        if self.cache_enabled:
            ep = self.cache.events_path(self.labels_cache_name, spec.subject_id)
            if ep.exists():
                try:
                    import json

                    with open(ep) as f:
                        cached = json.load(f)
                    events = dicts_to_events(cached)
                    self._events_cache[spec.subject_id] = events
                    return events
                except Exception:
                    pass
        events = self._read_subject_events(spec)
        # An empty list is cached too: "no events" is an answer, not a miss to re-read from raw.
        if self.cache_enabled:
            try:
                self.cache.save_json(
                    self.cache.events_path(self.labels_cache_name, spec.subject_id),
                    events_to_dicts(events),
                )
            except Exception as exc:
                logger.warning(
                    "Could not cache events for %s: %s", spec.subject_id, exc
                )
        self._events_cache[spec.subject_id] = events
        return events

    # ------------------------------------------------------------------
    # Public metadata API
    # ------------------------------------------------------------------

    def get_subjects(self) -> List[str]:
        """Return list of all subject IDs."""
        return [s.subject_id for s in self._subjects]

    def get_subject_metadata(self, subject_id: str) -> Dict[str, Any]:
        """Return subject-level metadata without loading signals."""
        matches = [s for s in self._subjects if s.subject_id == subject_id]
        if not matches:
            raise KeyError(f"Subject {subject_id!r} not found")
        spec = matches[0]
        header = self._headers.get(spec.subject_id)
        meta: Dict[str, Any] = {"id": spec.subject_id, "dataset": self.DATASET_NAME}
        if header is not None:
            meta.update({k: v for k, v in header.patient_meta.items() if v is not None})
        meta.update(spec.external_meta)
        if spec.subject_id in self._clean:
            meta["clean_level"] = self._clean[spec.subject_id].level
        elif self.cache_only:
            meta["clean_level"] = self._v2.clean_level(spec.subject_id)
        return meta

    def get_all_subject_metadata(self) -> Dict[str, Dict[str, Any]]:
        """Return metadata for all subjects keyed by subject_id."""
        return {
            s.subject_id: self.get_subject_metadata(s.subject_id)
            for s in self._subjects
        }

    def get_subject_events(self, subject_id: str) -> List[SleepEvent]:
        """Return all temporal events for a subject without loading signals."""
        matches = [s for s in self._subjects if s.subject_id == subject_id]
        if not matches:
            raise KeyError(f"Subject {subject_id!r} not found")
        return self._load_or_compute_events(matches[0])

    # ------------------------------------------------------------------
    # Internal: pipelines
    # ------------------------------------------------------------------

    def _normalize_pipelines(self, p) -> Dict[str, PreprocessingPipeline]:
        """Normalize the user's ``pipelines`` arg into a
        ``dict[request_key -> PreprocessingPipeline]``.

        Accepts:
          - ``PreprocessingPipeline`` -- stored under ``'__default__'``
          - ``str`` preset name -- resolved via ``get_preset``; if the preset
            returns a dict (bundle preset like ``"time_domain"``), that dict
            is used directly, otherwise stored under ``'__default__'``
          - ``dict`` -- each value resolved to a ``PreprocessingPipeline``
        """
        # Resolve string presets first -- may expand to a dict bundle
        if isinstance(p, str):
            p = get_preset(p)

        if isinstance(p, dict):
            return {k: self._to_pipeline(v) for k, v in p.items()}
        return {"__default__": self._to_pipeline(p)}

    def _to_pipeline(self, p) -> PreprocessingPipeline:
        if isinstance(p, PreprocessingPipeline):
            return p
        if isinstance(p, str):
            resolved = get_preset(p)
            if isinstance(resolved, PreprocessingPipeline):
                return resolved
            raise TypeError(
                f"preset {p!r} returned a {type(resolved).__name__}; "
                f"dict presets cannot be nested inside a dict entry"
            )
        raise TypeError(
            f"pipelines entry must be a PreprocessingPipeline or preset name; "
            f"got {type(p)}"
        )

    def _pipeline_for_channel(self, resolved: ResolvedChannel) -> PreprocessingPipeline:
        """Pick the right pipeline for a resolved channel.

        Priority: physical name > modality name > ``__default__``.
        """
        physical_key = _encode_physical(resolved.physical)
        if physical_key in self._pipelines_spec:
            return self._pipelines_spec[physical_key]
        # Also try without encoding (for user-friendly names like "C4-M2")
        if (
            isinstance(resolved.physical, str)
            and resolved.physical in self._pipelines_spec
        ):
            return self._pipelines_spec[resolved.physical]
        if (
            resolved.request in CLEAN_CHANNELS
            and resolved.request in self._pipelines_spec
        ):
            return self._pipelines_spec[resolved.request]
        if resolved.modality and resolved.modality in self._pipelines_spec:
            return self._pipelines_spec[resolved.modality]
        if "__default__" in self._pipelines_spec:
            return self._pipelines_spec["__default__"]
        # Fall back to identity if no explicit default was provided
        return PreprocessingPipeline([Identity()])

    # ------------------------------------------------------------------
    # Clean channels (physioex.data.cleaning)
    # ------------------------------------------------------------------

    @property
    def night_cleaner(self) -> Optional[NightCleaner]:
        """The NightCleaner built from ``CLEAN_MONTAGE`` (None if the dataset has no recipe)."""
        if self._night_cleaner is None and self.CLEAN_MONTAGE is not None:
            self._night_cleaner = NightCleaner(self.CLEAN_MONTAGE)
        return self._night_cleaner

    def _resolve_clean(
        self, spec: SubjectSpec, header: EDFHeader, name: str
    ) -> Optional[ResolvedChannel]:
        """Resolve a clean channel request; None (zero-filled) when the recipe cannot produce it."""
        cleaner = self.night_cleaner
        if cleaner is None:
            return None
        rm = self._clean.get(spec.subject_id)
        if rm is None:
            rm = resolve_montage(
                self.CLEAN_MONTAGE,
                header.available_channels,
                header.channel_fs,
                signal_index=header_signal_index(header),
            )
            self._clean[spec.subject_id] = rm
        if rm.level == "missing":
            return None
        d = rm.derivations
        chin_fs = d["chin"].fs if d["chin"] is not None else None
        fs = {
            "EEG_clean": cleaner.fs,
            "EOG_clean": cleaner.fs,
            "EMG_clean": chin_fs if chin_fs and chin_fs >= 25 else None,
            "EMG_ENV_clean": (
                None
                if chin_fs is None
                else cleaner.env_fs
                if chin_fs >= 25
                else chin_fs
            ),
            "LEG_L_clean": d["leg_l"].fs if d["leg_l"] is not None else None,
            "LEG_R_clean": d["leg_r"].fs if d["leg_r"] is not None else None,
        }[name]
        if fs is None or (name.startswith("LEG") and 0.45 * fs <= 11.0):
            return None
        # The envelope is not a signal: no modality, so an EMG pipeline never band-passes it.
        modality = {"EEG": "EEG", "EOG": "EOG", "EMG_ENV": None}.get(
            name.rsplit("_", 1)[0], "EMG"
        )
        tag = cleaner.spec().split(":")[1]
        return ResolvedChannel(
            request=name,
            physical=f"{name}_{tag}",
            modality=modality,
            fs_in=float(fs),
            is_differential=False,
        )

    def _read_clean_inputs(self, spec: SubjectSpec, rm: ResolvedMontage):
        """Read every derivation of the recipe through the dataset reader (µV, native rate)."""
        self._raise_if_cache_only(spec, "raw access (clean inputs)")

        def read(d):
            xs = []
            for lab, w, j in d.terms:
                rc = ResolvedChannel(
                    request=lab,
                    physical=lab,
                    modality=None,
                    fs_in=d.fs,
                    is_differential=False,
                    _indices=(j,),
                )
                x, _ = self._read_subject_channel(spec, rc)
                xs.append(w * np.asarray(x, dtype=np.float64))
            n = min(len(x) for x in xs)
            return np.sum([x[:n] for x in xs], axis=0), d.fs

        sig = {o: read(d) for o, d in rm.derivations.items() if d is not None}
        extra = {k: read(d) for k, d in rm.extra.items()}
        return sig, extra

    def _clean_night(self, spec: SubjectSpec) -> CleanNight:
        """Clean a night once: all outputs together, in memory and (if enabled) in the disk cache."""
        self._raise_if_cache_only(spec, "raw access (clean night)")
        sid = spec.subject_id
        if sid in self._clean_memo:
            self._clean_memo.move_to_end(sid)
            return self._clean_memo[sid]
        cleaner = self.night_cleaner
        tag = cleaner.spec().split(":")[1]
        night = None
        if self.cache_enabled:
            mpath = self.cache.signal_meta_path(
                self.clean_night_cache_name, sid, f"NIGHT_{tag}", "night"
            )
            meta = self.cache.load_json(mpath) if mpath.exists() else None
            if meta is not None and meta.get("outputs"):
                try:
                    outs = {}
                    for name, fs in meta["outputs"].items():
                        arr, _ = self.cache.load_memmap(
                            self.cache.signal_path(
                                self.clean_night_cache_name,
                                sid,
                                f"{name}_{tag}",
                                "night",
                            )
                        )
                        outs[name] = (np.asarray(arr, dtype=np.float64), float(fs))
                    night = CleanNight(outs, meta["level"], meta["diagnostics"])
                except Exception as exc:
                    logger.warning(f"Corrupt clean-night cache for {sid}: {exc}")
        if night is None:
            rm = self._clean[sid]
            sig, extra = self._read_clean_inputs(spec, rm)
            # label-free: only the night window (lights-off/on, else scoring bounds) is used
            night = cleaner.clean(
                sig, extra, level=rm.level, window=self._night_window(spec)
            )
            night.diagnostics["resolved"] = {
                o: (d.label if d else None) for o, d in rm.derivations.items()
            }
            night.diagnostics["level_reasons"] = rm.reasons
            if self.cache_enabled:
                try:
                    for name, (x, fs) in (
                        night.outputs.items() if self.CACHE_CLEAN_NIGHT else ()
                    ):
                        self.cache.atomic_save_array(
                            self.cache.signal_path(
                                self.clean_night_cache_name,
                                sid,
                                f"{name}_{tag}",
                                "night",
                            ),
                            np.asarray(x, dtype=np.float32),
                            {"fs": fs, "cleaner": cleaner.spec()},
                        )
                    self.cache.save_json(
                        mpath,
                        {
                            "outputs": {k: v[1] for k, v in night.outputs.items()}
                            if self.CACHE_CLEAN_NIGHT
                            else {},
                            "level": night.level,
                            "diagnostics": night.diagnostics,
                            "cleaner": cleaner.spec(),
                        },
                    )
                except Exception as exc:
                    logger.warning(f"Could not cache the clean night of {sid}: {exc}")
        self._clean_memo[sid] = night
        if len(self._clean_memo) > 2:
            self._clean_memo.popitem(last=False)
        return night

    def _lights_off_on(
        self, spec: SubjectSpec
    ) -> Tuple[Optional[float], Optional[float]]:
        """Lights-off and lights-on in seconds from the recording start (None if not recorded).

        Override in datasets whose annotations carry the markers.
        """
        return None, None

    def _night_window(self, spec: SubjectSpec) -> Optional[Tuple[float, float]]:
        """Seconds of the recording that make up the night, for the clean channels.

        Lights-off/on where recorded, otherwise the scoring window (first to last
        scored epoch, whatever the stage); then cut to ``NIGHT_MARGIN_SEC`` before
        the first and after the last sleep epoch, because many recordings score
        hours of wake before lights-off and after waking (MrOS, DCSM, Sleep-EDF).
        Only the bounds come from the stages: the cleaning inside the window is
        the same for every night. None if no bound is available.
        """
        if self.cache_only:
            from physioex.data.cache_v2 import cache_only as _v2co

            return _v2co.night_window(self, spec)
        off, on = self._lights_off_on(spec)
        try:
            labels = np.asarray(self._load_or_compute_labels(spec))
        except Exception:  # noqa: BLE001
            labels = np.array([], dtype=int)
        scored, sleep = np.where(labels >= 0)[0], np.where(labels > 0)[0]
        ep = float(self.epoch_length_sec)
        if len(scored):
            off = scored[0] * ep if off is None else off
            on = (scored[-1] + 1) * ep if on is None else on
        if off is None or on is None or on <= off:
            return None
        if len(sleep):
            lo = sleep[0] * ep - self.NIGHT_MARGIN_SEC
            hi = (sleep[-1] + 1) * ep + self.NIGHT_MARGIN_SEC
            if min(on, hi) > max(off, lo):
                off, on = max(off, lo), min(on, hi)
        return float(off), float(on)

    def get_clean_diagnostics(self, subject_id: str) -> Dict[str, Any]:
        """Level and diagnostics of the clean channels of a subject (cleans the night if needed)."""
        if self.cache_only:
            from physioex.data.cache_v2 import cache_only as _v2co

            return _v2co.clean_diagnostics(self, subject_id)
        spec = next(s for s in self._subjects if s.subject_id == subject_id)
        if subject_id not in self._clean:
            raise KeyError(f"{subject_id!r}: no clean channel was requested")
        night = self._clean_night(spec)
        return {"level": night.level, **night.diagnostics}

    # ------------------------------------------------------------------
    # Internal: headers, resolution, cache compilation
    # ------------------------------------------------------------------

    def _load_or_probe_header(self, spec: SubjectSpec) -> EDFHeader:
        """Return the EDF header for a subject, using on-disk cache when
        valid.  When ``self.cache_enabled`` is False, the header is always
        probed from the source file and no disk I/O is performed."""
        if self.cache_only:
            from physioex.data.readers.edf import EDFHeader as _H

            return _H.from_dict(self._v2.header(spec.subject_id))
        stale_header = None
        if self.cache_enabled:
            hpath = self.cache.header_path(self.cache_name, spec.subject_id)
            src_mtime = None
            try:
                src_mtime = spec.edf_path.stat().st_mtime
            except Exception:
                pass

            if hpath.exists():
                cached = self.cache.load_json(hpath)
                if cached is not None:
                    try:
                        if (
                            src_mtime is None
                            or abs(float(cached.get("source_mtime", 0)) - src_mtime)
                            < 1e-3
                        ):
                            if (
                                "start_sec" in cached
                                and "dead_channels" in cached
                                and (
                                    not cached["dead_channels"]
                                    or "signal_index" in cached
                                )
                            ):
                                return EDFHeader.from_dict(cached)
                            # Written before ``start_sec`` existed (label readers such as STAGES need it
                            # to align the hypnogram to the EDF start) or before dead channels were left
                            # out of ``available_channels``, or a header with dead channels written
                            # before ``signal_index`` existed (its positions are not EDF signal
                            # indices): probe the header again.
                            stale_header = cached
                    except Exception:
                        pass

        try:
            header = self._read_edf_header(spec)
        except Exception as exc:
            if stale_header is None:
                raise
            logger.warning(
                f"[{self.DATASET_NAME}] {spec.subject_id}: cached header predates the 'start_sec'/'dead_channels' fields and "
                f"cannot be refreshed ({type(exc).__name__}: {exc}); using the cached header"
            )
            return EDFHeader.from_dict(stale_header)

        if self.cache_enabled:
            try:
                self.cache.save_json(hpath, header.to_dict())
            except Exception as exc:
                logger.warning(f"Could not cache header for {spec.subject_id}: {exc}")
        return header

    def _init_headers_and_resolution(self) -> None:
        """Probe all subjects and resolve channels.

        If ``channels`` was ``None`` at construction time, ALL unique
        physical channel names across every subject are collected and
        used as explicit channel requests (each is a specific-name
        request, not a modality shortcut). This makes every channel
        unconditionally available; subjects missing a channel get it
        zero-filled at access time.

        Subjects are **never dropped** due to missing channels (missing
        channels are zero-filled with the shape the pipeline produces; a
        subject with none of the requested channels gets a warning and all
        zeros). Only genuinely corrupt EDFs (header unreadable) are skipped
        when ``skip_corrupt=True``.
        """
        if self.cache_only:
            from physioex.data.cache_v2 import cache_only as _v2co

            return _v2co.init_headers_and_resolution(self)
        # Phase 1: probe all headers
        kept = []
        for spec in self._subjects:
            try:
                header = self._load_or_probe_header(spec)
            except Exception as exc:
                if self.skip_corrupt:
                    warnings.warn(
                        f"[{self.DATASET_NAME}] Skipping corrupt subject "
                        f"{spec.subject_id}: {exc}"
                    )
                    continue
                raise
            self._headers[spec.subject_id] = header
            kept.append(spec)
        self._subjects = kept

        # Phase 1b: if channels=None ("all"), collect the union of every
        # physical channel across the dataset and use those as requests.
        if self._channels_request is None:
            from collections import Counter

            counts: Counter = Counter()
            for spec in self._subjects:
                h = self._headers[spec.subject_id]
                counts.update(h.available_channels)
            # Order by frequency (most common first) for determinism
            self.channels = [ch for ch, _ in counts.most_common()]
            logger.info(
                f"[{self.DATASET_NAME}] channels=None -> auto-discovered "
                f"{len(self.channels)} channels across {len(self._subjects)} "
                f"subjects"
            )

        # Phase 2: resolve channels per subject
        for spec in self._subjects:
            header = self._headers[spec.subject_id]

            # Clean channels are resolved through CLEAN_MONTAGE, all the others exactly as before.
            is_clean = [
                isinstance(ch, str) and ch in CLEAN_CHANNELS for ch in self.channels
            ]
            others = [ch for ch, c in zip(self.channels, is_clean) if not c]
            resolved_others = iter(
                resolve_channels(
                    others,
                    header.available_channels,
                    header.channel_fs,
                    preferences=self._channel_preferences_for(spec),
                    allow_missing=True,
                    signal_index=header_signal_index(header),
                )
                if others or not any(is_clean)
                else []
            )
            resolved = [
                self._resolve_clean(spec, header, ch) if c else next(resolved_others)
                for ch, c in zip(self.channels, is_clean)
            ]

            # Log missing channels (informational, not fatal)
            missing = [self.channels[i] for i, rc in enumerate(resolved) if rc is None]
            if missing:
                logger.info(
                    f"[{self.DATASET_NAME}] {spec.subject_id}: channels "
                    f"{missing} not available (will be zero-filled)"
                )

            if self.channels and all(rc is None for rc in resolved):
                warnings.warn(
                    f"[{self.DATASET_NAME}] Subject {spec.subject_id}: none of the requested channels "
                    f"{list(self.channels)} is available (EDF channels: {list(header.available_channels)}); "
                    f"its signals will be all zeros"
                )

            self._resolved[spec.subject_id] = resolved

    # ------------------------------------------------------------------
    # Internal: labels + cache
    # ------------------------------------------------------------------

    def _load_or_compute_labels(self, spec: SubjectSpec) -> np.ndarray:
        """Load labels from cache if present, otherwise parse and cache.

        When ``self.cache_enabled`` is False, always computes labels from the
        source and returns them in-memory without any disk read or write.
        """
        if self.cache_only:
            from physioex.data.cache_v2 import cache_only as _v2co

            return _v2co.labels(self, spec)
        if self.cache_enabled:
            lp = self.cache.labels_path(self.labels_cache_name, spec.subject_id)
            lmeta = self.cache.labels_meta_path(self.labels_cache_name, spec.subject_id)

            if lp.exists() and lmeta.exists():
                try:
                    memmap, meta = self.cache.load_memmap(lp)
                    cached = np.asarray(memmap).astype(np.int64, copy=False)
                    cached_rev = int((meta or {}).get("labels_revision", 1))
                    if cached_rev >= self.LABELS_REVISION:
                        return cached
                    stale_rev = cached_rev
                except Exception as exc:
                    logger.warning(
                        f"Corrupt label cache for {spec.subject_id}: {exc}; "
                        f"rebuilding"
                    )
                    stale_rev = None
                if stale_rev is not None:
                    # cache written by an older label reader: recompute if the source is available
                    try:
                        fresh = self._sanitize_labels(
                            np.asarray(self._read_subject_labels(spec), dtype=np.int16)
                        )
                    except Exception as exc:
                        logger.warning(
                            f"[{self.DATASET_NAME}] {spec.subject_id}: cached labels have revision "
                            f"{stale_rev} < {self.LABELS_REVISION} (stale) and cannot be recomputed "
                            f"({type(exc).__name__}: {exc}); using the cached labels"
                        )
                        return cached
                    if not getattr(self, "_warned_stale_labels", False):
                        logger.warning(
                            f"[{self.DATASET_NAME}] cached labels have revision {stale_rev} < "
                            f"{self.LABELS_REVISION} (the label reader changed): recomputing them"
                        )
                        self._warned_stale_labels = True
                    self._save_labels_cache(lp, spec, fresh)
                    return fresh.astype(np.int64, copy=False)

        labels = self._read_subject_labels(spec)
        labels = self._sanitize_labels(np.asarray(labels, dtype=np.int16))

        if self.cache_enabled:
            self._save_labels_cache(lp, spec, labels)

        return labels.astype(np.int64, copy=False)

    def _pipeline_output_shape(self) -> Tuple[int, ...]:
        """Per-epoch output shape of the pipeline (e.g. ``(29, 129)`` for the spectrogram presets).

        Used to zero-fill a subject for which no requested channel could be resolved: its zeros must have the
        same trailing shape as the signals of the other subjects, or batches mixing them cannot be stacked.
        """
        cached = getattr(self, "_fallback_out_shape", None)
        if cached is not None:
            return cached
        shape: Tuple[int, ...] = ()
        try:
            fs = 100.0
            req = self.channels[0] if self.channels else "EEG"
            stub = ResolvedChannel(
                request=req,
                physical=req,
                modality=infer_channel_modality(str(req)).name,
                fs_in=fs,
                is_differential=False,
            )
            compiled = self._pipeline_for_channel(stub).compile(fs)
            n = int(round(self.epoch_length_sec * fs))
            out = self._epoch_and_run_pipeline(
                np.zeros(n, dtype=np.float32), fs, compiled, stub
            )
            shape = tuple(out.shape[1:])
        except Exception as exc:  # fall back to the historical 1-D zeros
            logger.warning(
                f"[{self.DATASET_NAME}] could not infer the pipeline output shape: {exc}"
            )
        self._fallback_out_shape = shape
        return shape

    def _save_labels_cache(self, lp, spec: SubjectSpec, labels: np.ndarray) -> None:
        meta = {
            "dataset": self.DATASET_NAME,
            "subject_id": spec.subject_id,
            "n_epochs": int(labels.shape[0]),
            "sanitized_to": "AASM_5_class",
            "labels_revision": int(self.LABELS_REVISION),
        }
        try:
            self.cache.atomic_save_array(lp, labels, meta)
        except Exception as exc:
            logger.warning(f"Could not cache labels for {spec.subject_id}: {exc}")

    def _load_or_compute_channel(
        self, spec: SubjectSpec, resolved: ResolvedChannel
    ) -> np.ndarray:
        """Load a cached preprocessed channel, or compute + cache it.

        When ``self.cache_enabled`` is False, always computes the signal from
        the source and returns it in-memory (float32) without any disk I/O.
        """
        if self.cache_only:
            from physioex.data.cache_v2 import cache_only as _v2co

            return _v2co.channel(self, spec, resolved)
        pipeline = self._pipeline_for_channel(resolved)
        pipeline_hash = pipeline.hash()

        if self.cache_enabled:
            signal_path = self.cache.signal_path(
                self.cache_name,
                spec.subject_id,
                resolved.physical,
                pipeline_hash,
            )

            # If cache file exists, try to use it.
            if signal_path.exists():
                try:
                    # Check LRU cache first
                    cache_key = f"{spec.subject_id}:{resolved.physical}:{pipeline_hash}"
                    if cache_key in self._memmap_cache:
                        # Move to end (most recently used)
                        self._memmap_cache.move_to_end(cache_key)
                        self._memmap_cache_hits += 1
                        return self._memmap_cache[cache_key]

                    # Cache miss - load from disk
                    memmap, meta = self.cache.load_memmap(signal_path)
                    self._memmap_cache_misses += 1

                    # Add to cache with LRU eviction
                    self._memmap_cache[cache_key] = memmap
                    if len(self._memmap_cache) > self._memmap_cache_size:
                        # Remove oldest entry
                        self._memmap_cache.popitem(last=False)

                    return memmap
                except Exception as exc:
                    logger.warning(
                        f"Corrupt signal cache {signal_path}: {exc}; recomputing"
                    )

        # Compile pipeline for this subject's channel fs. The per-channel
        # header (physical dimension / range) reaches header-aware steps
        # (PhysicalScale) through ``compile(header=...)``.
        fs_in = resolved.fs_in
        header = self._channel_header(spec, resolved)
        compile_key = (pipeline_hash, fs_in, spec.subject_id)
        compiled = self._compiled_pipelines.get(compile_key)
        if compiled is None:
            compiled = pipeline.compile(fs_in, header=header)
            self._compiled_pipelines[compile_key] = compiled

        # Read raw signal (clean channels: the cleaned night)
        if resolved.request in CLEAN_CHANNELS:
            raw, fs = self._clean_night(spec).outputs[resolved.request]
        else:
            raw, fs = self._read_subject_channel(spec, resolved)

        # Epoch the signal and run through the pipeline
        processed = self._epoch_and_run_pipeline(raw, fs, compiled, resolved)

        if self.cache_enabled:
            # Cast to cache dtype and atomic save
            dtype_name = recommended_dtype()
            casted = cast_to_cache_dtype(processed, dtype_name)
            meta = {
                "dataset": self.DATASET_NAME,
                "subject_id": spec.subject_id,
                "channel_request": repr(resolved.request),
                "channel_physical": repr(resolved.physical),
                "modality": resolved.modality,
                "pipeline_hash": pipeline_hash,
                "pipeline_spec": pipeline.spec(),
                "fs_in": fs_in,
                "fs_out": compiled.fs_out,
            }
            try:
                self.cache.atomic_save_array(signal_path, casted, meta)
            except Exception as exc:
                logger.warning(f"Could not cache signal {signal_path}: {exc}")

            # Reopen via memmap for consistency
            try:
                memmap, _ = self.cache.load_memmap(signal_path)
                return memmap
            except Exception:
                # Fallback: return in-memory array
                return casted
        else:
            # Return in-memory array directly (float32, not cast to cache dtype)
            return processed.astype(np.float32)

    def _raise_if_cache_only(self, spec: Optional[SubjectSpec], item: str) -> None:
        if self.cache_only:
            from physioex.data.cache_v2.reader import CacheOnlyError

            raise CacheOnlyError(
                self.DATASET_NAME,
                getattr(spec, "subject_id", None),
                item,
                "the dataset is in cache-only mode",
            )

    def close(self) -> None:
        """Explicitly close all open memmap file handles.

        This clears the LRU memmap cache and closes all file descriptors.
        Normally not needed as Python's garbage collector will handle this,
        but useful for explicit cleanup or when reusing the same dataset object.
        """
        self._memmap_cache.clear()

    def __del__(self) -> None:
        """Cleanup when dataset is destroyed."""
        try:
            self.close()
        except Exception:
            pass  # Ignore errors during cleanup

    def memmap_cache_stats(self) -> Dict[str, Any]:
        """Return LRU memmap cache statistics.

        Returns:
            Dict with:
                - size: current number of cached memmaps
                - max_size: maximum cache size
                - hits: number of cache hits
                - misses: number of cache misses
                - hit_rate: hit rate as percentage
        """
        hits = self._memmap_cache_hits
        misses = self._memmap_cache_misses
        total = hits + misses
        hit_rate = (hits / total * 100) if total > 0 else 0.0

        return {
            "size": len(self._memmap_cache),
            "max_size": self._memmap_cache_size,
            "hits": hits,
            "misses": misses,
            "total_requests": total,
            "hit_rate": hit_rate,
        }

    def _epoch_and_run_pipeline(
        self,
        raw: np.ndarray,
        fs_in: float,
        compiled: CompiledPipeline,
        resolved: ResolvedChannel,
    ) -> np.ndarray:
        """Epoch-segment the raw signal, then run the compiled pipeline per
        epoch.

        Strategy per compiled step:
          - Non-zero ``fs_out``: apply to full 1D signal; update working fs.
          - Zero ``fs_out`` (domain-changing, e.g. spectrogram): epoch the
            signal first (if not already epoched), then apply.

        After all steps, if the signal is still 1D it is reshaped to
        ``(n_epochs, samples_per_epoch)``.

        The samples-per-epoch count is ``int(round(epoch_length_sec * fs))``
        (never a bare ``int()`` cast): for fractional rates such as
        ``fs = 1024 / 30`` (30-s epochs of 1024 samples) a truncating
        ``int(30 * (1024/30))`` rounds down and silently shifts every
        epoch boundary.
        """
        x = np.asarray(raw, dtype=np.float32)
        fs = fs_in
        epoched = False

        for step in compiled.steps:
            fs_out_step = step.fs_out
            if fs_out_step == 0:
                # Domain-changing step (e.g., spectrogram) -- epoch first if
                # not already
                if not epoched:
                    sps = int(round(self.epoch_length_sec * fs))
                    if sps <= 0:
                        raise ValueError(
                            f"epoch_length_sec={self.epoch_length_sec} at fs={fs} "
                            f"yields 0 samples per epoch"
                        )
                    n_full = (x.shape[-1] // sps) * sps
                    x = x[..., :n_full].reshape(-1, sps)
                    epoched = True
                x = step.apply(x)
            else:
                x = step.apply(x)
                fs = fs_out_step

        if not epoched:
            # No domain-changing step; epoch at the end
            sps = int(round(self.epoch_length_sec * fs))
            if sps <= 0:
                raise ValueError(
                    f"epoch_length_sec={self.epoch_length_sec} at fs={fs} "
                    f"yields 0 samples per epoch"
                )
            n_full = (x.shape[-1] // sps) * sps
            x = x[..., :n_full].reshape(-1, sps)

        return np.ascontiguousarray(x)

    # ------------------------------------------------------------------
    # Internal: index building
    # ------------------------------------------------------------------

    def _build_index(self) -> None:
        """Populate ``n_epochs`` per subject and compute ``self._length``.

        The authoritative epoch count is ``n_epochs = max(labels_len,
        signal_epochs_from_header)``: we index every physical epoch of
        the recording. Gaps between the two are handled at access time
        by ``_safe_slice`` -- missing label positions return ``-1`` and
        missing signal positions return zeros, so nothing is ever
        dropped.
        """
        # Load labels for all subjects (cached after first call; runtime
        # transforms like trim_excess_wake applied via _get_labels).
        for spec in self._subjects:
            try:
                labels = self._get_labels(spec)
            except Exception as exc:
                if self.cache_only:
                    raise  # never drop a subject silently in cache-only mode
                if self.skip_corrupt:
                    warnings.warn(
                        f"[{self.DATASET_NAME}] Cannot read labels for "
                        f"{spec.subject_id}: {exc}; skipping"
                    )
                    continue
                raise

            header = self._headers.get(spec.subject_id)
            n_from_header = (
                int(header.duration_sec // self.epoch_length_sec)
                if header is not None
                and not self.cache_only  # cache-only: window = labels
                else 0
            )
            n_from_labels = int(labels.shape[0])
            # Authoritative: largest consistent count. Takes every physical
            # epoch into account. _safe_slice fills gaps at access time.
            n_epochs = max(n_from_header, n_from_labels)

            if (
                n_from_labels != n_from_header
                and n_from_header > 0
                and n_from_labels > 0
            ):
                logger.info(
                    f"[{self.DATASET_NAME}] {spec.subject_id}: "
                    f"labels_len={n_from_labels} vs signal_epochs={n_from_header}; "
                    f"using n_epochs={n_epochs} (gaps padded with -1 / zeros)"
                )

            self._n_epochs[spec.subject_id] = n_epochs

        # Drop subjects with 0 epochs or too few for sequence_length
        kept = []
        for spec in self._subjects:
            n = self._n_epochs.get(spec.subject_id, 0)
            if n <= 0:
                continue
            if self.sequence_length > 0 and n < self.sequence_length:
                warnings.warn(
                    f"[{self.DATASET_NAME}] Subject {spec.subject_id} has "
                    f"{n} epochs < sequence_length={self.sequence_length}; "
                    f"skipping"
                )
                continue
            kept.append(spec)
        self._subjects = kept

        # Compute flat index
        self._subject_ranges: List[Tuple[str, int, int]] = []
        running = 0
        for spec in self._subjects:
            n = self._n_epochs[spec.subject_id]
            if self.sequence_length > 0 and spec.subject_id in self._main_period:
                # Windows whose centre lies in the main sleep period only.
                lo, hi = self._main_period[spec.subject_id]
                half = self.sequence_length // 2
                first = min(max(0, lo - half), n - self.sequence_length)
                last = max(first, min(n - self.sequence_length, hi - 1 - half))
                self._window_offset[spec.subject_id] = first
                count = last - first + 1
            elif self.sequence_length > 0:
                count = n - self.sequence_length + 1
            else:
                count = 1  # one recording per subject
            self._subject_ranges.append((spec.subject_id, running, running + count))
            running += count
        self._length = running

    def _find_subject_for_flat_idx(self, idx: int) -> Tuple[SubjectSpec, int]:
        """Map a flat index into ``(subject, local_offset_within_subject)``."""
        for sid, start, end in self._subject_ranges:
            if start <= idx < end:
                spec = next(s for s in self._subjects if s.subject_id == sid)
                return spec, idx - start + self._window_offset.get(sid, 0)
        raise IndexError(f"Flat index {idx} not in any subject range")

    def _subject_ids_to_flat_indices(self, ids: List[str]) -> List[int]:
        """Convert a list of ``subject_id`` values to all the flat training
        indices that belong to them."""
        id_set = set(ids)
        out: List[int] = []
        for sid, start, end in self._subject_ranges:
            if sid in id_set:
                out.extend(range(start, end))
        return out

    # ------------------------------------------------------------------
    # Internal: dict assembly
    # ------------------------------------------------------------------

    def _get_sequence_item(self, flat_idx: int) -> Dict[str, Any]:
        spec, epoch_start = self._find_subject_for_flat_idx(flat_idx)
        epoch_end = epoch_start + self.sequence_length
        return self._build_item(spec, epoch_start, epoch_end)

    def _get_recording_item(self, flat_idx: int) -> Dict[str, Any]:
        # flat_idx is directly a subject index in recording mode
        spec = self._subjects[flat_idx]
        n = self._n_epochs[spec.subject_id]
        return self._build_item(spec, 0, n)

    def _build_item(
        self,
        spec: SubjectSpec,
        epoch_start: int,
        epoch_end: int,
    ) -> Dict[str, Any]:
        resolved_list = self._resolved[spec.subject_id]
        header = self._headers[spec.subject_id]

        # Labels -- safe slice pads with -1 if the label array is shorter
        # than the requested range (subject has more physical epochs than
        # scored ones). After _sanitize_labels every value is in AASM 5-class
        # range or -1. _get_labels additionally applies trim_excess_wake.
        labels_full = self._get_labels(spec)
        labels_slice = self._safe_slice(
            labels_full,
            epoch_start,
            epoch_end,
            fill_value=-1,
        )
        # Sanitize labels before cross-channel normalization.
        # label_transform is applied AFTER normalization (see below)
        # so it can safely reduce the label dimension without being
        # re-padded by the cross-channel length alignment step.
        labels_slice = self._sanitize_labels(np.asarray(labels_slice, dtype=np.int16))
        labels_tensor = torch.from_numpy(np.asarray(labels_slice, dtype=np.int64))

        # Signals (per channel) -- safe slice pads with 0.0 if the cached
        # signal is shorter than the requested range (e.g. truncated EDF).
        # After slicing, all channels are normalized to the SAME epoch count
        # (the maximum across channels and labels). Shorter channels get
        # zero-padded; labels for padded positions are set to -1.
        requested_len = int(epoch_end - epoch_start)
        signals_raw: Dict[str, np.ndarray] = {}
        channel_info: Dict[str, Dict[str, Any]] = {}
        channel_order: List[str] = []

        # Modality counter for renaming channels as MODALITY_INDEX
        modality_counters: Dict[ModalityType, int] = {}

        # Reference shape: needed to zero-fill channels that are missing
        # for this subject. We get the shape from the FIRST resolved channel,
        # or fall back to a sensible default.
        _ref_shape: Optional[Tuple[int, ...]] = None

        for i, rc in enumerate(resolved_list):
            req = self.channels[i] if i < len(self.channels) else f"ch{i}"
            req_str = str(req)  # Original request as string

            if rc is None:
                # Channel not available for this subject — zero-fill later
                # Use modality-based naming for consistency
                modality = infer_channel_modality(req_str)
                if modality not in modality_counters:
                    modality_counters[modality] = 0
                idx = modality_counters[modality]
                modality_counters[modality] += 1

                key = f"{modality.name}_{idx}"
                channel_order.append(key)
                channel_info[key] = {
                    "original_name": req,
                    "modality": modality.name,
                    "index": idx,
                    "request": req,
                    "physical": None,
                    "fs_in": 0,
                    "fs_out": 0,
                    "is_differential": False,
                    "unit": "",
                    "pipeline_hash": "",
                    "available": False,
                }
                continue

            # ── NEW: Modality-based channel naming ──
            # Infer modality from request name and create MODALITY_INDEX key
            modality = infer_channel_modality(req_str)
            if modality not in modality_counters:
                modality_counters[modality] = 0
            idx = modality_counters[modality]
            modality_counters[modality] += 1

            key = f"{modality.name}_{idx}"  # "EEG_0", "EEG_1", "EOG_0", etc.
            channel_order.append(key)

            signal_data = self._load_or_compute_channel(spec, rc)
            sig_slice = self._safe_slice(
                signal_data,
                epoch_start,
                epoch_end,
                fill_value=0.0,
            )
            signals_raw[key] = np.asarray(sig_slice, dtype=np.float32)
            if _ref_shape is None:
                _ref_shape = tuple(signals_raw[key].shape)

            pipeline = self._pipeline_for_channel(rc)
            # Try to get fs_out from cache metadata to avoid recompiling
            fs_out = None
            if self.cache_enabled:
                signal_path = self.cache.signal_path(
                    self.cache_name, spec.subject_id, rc.physical, pipeline.hash()
                )
                if signal_path.exists():
                    meta = self.cache.load_json(
                        self.cache.signal_meta_path(
                            self.cache_name,
                            spec.subject_id,
                            rc.physical,
                            pipeline.hash(),
                        )
                    )
                    if meta:
                        fs_out = meta.get("fs_out")

            if fs_out is None and self.cache_only:
                fs_out = rc.fs_in  # the stored (post-pipeline) rate of the v2 shard
            # Only compile if not found in cache metadata
            if fs_out is None:
                compile_key = (pipeline.hash(), rc.fs_in, spec.subject_id)
                compiled = self._compiled_pipelines.get(compile_key)
                if compiled is None:
                    compiled = pipeline.compile(rc.fs_in)
                    self._compiled_pipelines[compile_key] = compiled
                fs_out = compiled.fs_out
            channel_info[key] = {
                "original_name": req_str,  # Keep original for debugging
                "modality": modality.name,  # Use inferred modality
                "index": idx,  # Index within this modality
                "request": (
                    rc.request
                    if not isinstance(rc.request, tuple)
                    else list(rc.request)
                ),
                "physical": (
                    rc.physical
                    if not isinstance(rc.physical, tuple)
                    else list(rc.physical)
                ),
                "fs_in": rc.fs_in,
                "fs_out": fs_out,  # From cache metadata or compilation
                "is_differential": rc.is_differential,
                "unit": _reported_unit(
                    header.channel_units.get(
                        header.label_of(rc._indices[0]) if rc._indices else "",
                        "",
                    )
                ),
                "pipeline_hash": pipeline.hash(),
                "available": True,
            }

        # ── Sort channels by (modality_type, index) for consistent ordering ──
        def _sort_key(ch: str) -> tuple:
            """Sort key: (modality_type_index, channel_index)."""
            parts = ch.rsplit("_", 1)
            if len(parts) == 2:
                modality_name = parts[0]
                modality_idx = MODALITY_TYPES.get(modality_name, 14)  # OTHER=14
                try:
                    return (modality_idx, int(parts[1]))
                except ValueError:
                    return (modality_idx, 0)
            return (14, 0)

        channel_order = sorted(channel_order, key=_sort_key)

        # Reorder channel_info to match sorted channel_order
        channel_info = OrderedDict((k, channel_info[k]) for k in channel_order)

        # Fill in missing channels with zeros (same shape as resolved ones)
        if _ref_shape is None:
            _ref_shape = (requested_len,) + self._pipeline_output_shape()
        for key in channel_order:
            if key not in signals_raw:
                signals_raw[key] = np.zeros(_ref_shape, dtype=np.float32)

        # ---- Cross-channel length normalization ----
        # Different channels may produce different epoch counts (e.g. due to
        # different native fs + resampling rounding). Normalize ALL channels
        # and labels to the SAME length (max across all). Zero-pad shorter
        # signals; set labels to -1 for padded positions.
        actual_lengths = [s.shape[0] for s in signals_raw.values()]
        actual_lengths.append(labels_tensor.shape[0])
        max_len = max(actual_lengths) if actual_lengths else requested_len

        signals: Dict[str, torch.Tensor] = {}
        for key in channel_order:
            arr = signals_raw[key]
            if arr.shape[0] < max_len:
                trailing = tuple(arr.shape[1:])
                pad_arr = np.zeros(
                    (max_len - arr.shape[0],) + trailing, dtype=arr.dtype
                )
                arr = np.concatenate([arr, pad_arr], axis=0)
            elif arr.shape[0] > max_len:
                arr = arr[:max_len]
            signals[key] = torch.from_numpy(arr.copy())

        if labels_tensor.shape[0] < max_len:
            pad_lbl = torch.full(
                (max_len - labels_tensor.shape[0],), -1, dtype=labels_tensor.dtype
            )
            labels_tensor = torch.cat([labels_tensor, pad_lbl])
        elif labels_tensor.shape[0] > max_len:
            labels_tensor = labels_tensor[:max_len]

        # Apply label_transform AFTER cross-channel normalization so it
        # can reduce the label dimension (e.g. extract central epoch)
        # without being undone by the padding step above.
        if self.label_transform is not None:
            labels_np = self.label_transform(labels_tensor.numpy())
            labels_tensor = torch.from_numpy(np.asarray(labels_np, dtype=np.int64))

        subject_meta = {
            "id": spec.subject_id,
            "dataset": self.DATASET_NAME,
            "dataset_idx": 0,
            **spec.external_meta,
            **{k: v for k, v in header.patient_meta.items() if v is not None},
        }

        # Events -- map to epochs, slice to match window
        all_events = self._load_or_compute_events(spec)
        if all_events:
            n_total = self._n_epochs.get(spec.subject_id, max_len)
            epoch_events_full = map_events_to_epochs(
                all_events, n_total, self.epoch_length_sec
            )
            events_slice = epoch_events_full[epoch_start : epoch_start + max_len]
            while len(events_slice) < max_len:
                events_slice.append([])
        else:
            events_slice = [[] for _ in range(max_len)]

        return {
            "signals": signals,
            "channel_order": channel_order,
            "channel_info": channel_info,
            "labels": labels_tensor,
            "subject": subject_meta,
            "epoch_indices": torch.arange(
                epoch_start, epoch_start + max_len, dtype=torch.long
            ),
            "recording_length": max_len,
            "events": events_slice,
        }


def _install_base_guards() -> None:
    from physioex.data.cache_v2.cache_only import install_guards

    install_guards(BasePhysioDataset)


_install_base_guards()
