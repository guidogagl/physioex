"""physioex cache v2: packed float16 memmaps of the clean channels, night window only.

Specification: ``docs/CACHE_V2_SPEC.md``. This package holds the layout, the ``index.json`` schema and
the writer; the reader / public API (``open_cache``, ``load_night``, ``resample_night``,
``CacheOnlyError``) live in ``reader.py`` / ``api.py``; the cache-only mode of ``BaseDataset`` in
``cache_only.py``.
"""

from physioex.data.cache_v2.adapters import wav2sleep_input
from physioex.data.cache_v2.api import load_night, open_cache, resample_night
from physioex.data.cache_v2.index import (
    SCHEMA,
    SCHEMA_VERSION,
    IndexSchemaError,
    load_index,
    save_index,
    validate_index,
)
from physioex.data.cache_v2.layout import (
    CHANNELS,
    DEFAULT_PROFILE,
    REQUEST_TO_CHANNEL,
    default_root,
    fs_token,
    profile_dir,
    shard_name,
    v2_dataset_key,
)
from physioex.data.cache_v2.reader import CacheOnlyError, CacheV2
from physioex.data.cache_v2.writer import (
    ChannelSignal,
    DatasetPlan,
    DatasetSource,
    LimitExceededError,
    Limits,
    SubjectPlan,
    SubjectSource,
    make_subject_plan,
    plan_dataset,
    readonly_v1_cache,
    verify_manifest,
    write_dataset,
)

__all__ = [
    "CacheOnlyError",
    "CacheV2",
    "load_night",
    "open_cache",
    "CHANNELS",
    "DEFAULT_PROFILE",
    "REQUEST_TO_CHANNEL",
    "SCHEMA",
    "SCHEMA_VERSION",
    "ChannelSignal",
    "DatasetPlan",
    "DatasetSource",
    "IndexSchemaError",
    "LimitExceededError",
    "Limits",
    "SubjectPlan",
    "SubjectSource",
    "default_root",
    "fs_token",
    "load_index",
    "make_subject_plan",
    "plan_dataset",
    "profile_dir",
    "readonly_v1_cache",
    "resample_night",
    "save_index",
    "shard_name",
    "v2_dataset_key",
    "validate_index",
    "verify_manifest",
    "wav2sleep_input",
    "write_dataset",
]
