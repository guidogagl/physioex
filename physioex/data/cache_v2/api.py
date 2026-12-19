"""Public API of the cache v2 (``docs/CACHE_V2_SPEC.md`` §7).

.. code-block:: python

    from physioex.data.cache_v2 import open_cache, load_night, CacheOnlyError

    c = open_cache("hmc")                 # root default $PHYSIOEX_CACHE_DIR/v2
    x, fs = c.signal(c.subjects[0], "EEG")   # float16 memmap (n_epochs, fs*30), read-only
    y = c.labels(c.subjects[0])              # int8 (n_epochs,)
"""

from __future__ import annotations

import os
from typing import Optional, Tuple, Union

import numpy as np

from physioex.data.cache_v2.layout import DEFAULT_PROFILE
from physioex.data.cache_v2.reader import CacheOnlyError, CacheV2

__all__ = ["CacheOnlyError", "CacheV2", "open_cache", "load_night", "resample_night"]


def _resolve_dataset(dataset) -> Tuple[str, Optional[str], Optional[int]]:
    """``(folder key, variant, LABELS_REVISION)`` of a registry name, dataset class or instance."""
    if isinstance(dataset, str):
        try:
            from physioex.data.datasets import REGISTRY
        except Exception:  # noqa: BLE001
            REGISTRY = {}
        cls = REGISTRY.get(dataset)
        if cls is None:
            return dataset, None, None
        dataset = cls
    if isinstance(dataset, type):
        name = str(getattr(dataset, "DATASET_NAME", dataset.__name__))
        key = (
            getattr(dataset, "LABELS_CACHE_NAME", None)
            or getattr(dataset, "CACHE_NAME", None)
            or name
        )
    else:
        from physioex.data.cache_v2.layout import v2_dataset_key

        name = str(dataset.DATASET_NAME)
        key = v2_dataset_key(dataset)
    rev = getattr(dataset, "LABELS_REVISION", None)
    return str(key), name, (int(rev) if rev is not None else None)


def open_cache(
    dataset,
    profile: str = DEFAULT_PROFILE,
    root: Optional[Union[str, os.PathLike]] = None,
    variant: Optional[str] = None,
) -> CacheV2:
    """Open a v2 profile read-only.

    ``dataset``: a registry name (``"hmc"``), a dataset class or a dataset instance; a class or
    instance gives the folder key (``v2_dataset_key``), the variant (its ``DATASET_NAME``) and the
    ``LABELS_REVISION`` checked against the index (stale -> :class:`CacheOnlyError`). A plain
    folder key that is not a registry name opens the folder with no revision check.

    ``variant``: explicit variant name (must be listed in the index); by default the dataset's own
    ``DATASET_NAME``. A dataset that declares ``CACHE_NAME`` / ``LABELS_CACHE_NAME`` (a subject
    subset sharing the folder) must find its variant listed; a property-only alias falls back to
    the folder's default variant.
    """
    from physioex.data.cache_v2.cache_only import variant_is_strict

    key, name, rev = _resolve_dataset(dataset)
    if variant is not None:
        return CacheV2(key, profile, root, variant=variant, labels_revision=rev)
    if isinstance(dataset, str):
        from physioex.data.datasets import REGISTRY

        dataset = REGISTRY.get(dataset, dataset)
    strict = not isinstance(dataset, str) and variant_is_strict(dataset)
    return CacheV2(
        key, profile, root, variant=name, strict_variant=strict, labels_revision=rev
    )


def load_night(
    dataset,
    subject: str,
    channel: str,
    profile: str = DEFAULT_PROFILE,
    root: Optional[Union[str, os.PathLike]] = None,
    variant: Optional[str] = None,
) -> Tuple[np.ndarray, float]:
    """``(x, fs)`` of one stored night channel (read-only float16 view ``(n_epochs, fs*30)``)."""
    return open_cache(dataset, profile, root, variant).signal(subject, channel)


def resample_night(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Resample a night channel from ``fs_in`` to ``fs_out`` (``cleaning.night.resample``, polyphase).

    ``x``: 1-D whole-night signal or 2-D epoched ``(n_epochs, fs_in*epoch)``; a 2-D input is
    resampled as one continuous signal (no edge effects at epoch borders) and returned epoched at
    ``fs_out``. Returns float32.
    """
    from physioex.data.cleaning.night import resample

    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        return resample(a, float(fs_in), float(fs_out)).astype(np.float32)
    if a.ndim != 2:
        raise ValueError(f"expected 1-D or 2-D input, got shape {a.shape}")
    n_ep, sps_in = a.shape
    epoch_sec = sps_in / float(fs_in)
    sps_out = int(round(epoch_sec * float(fs_out)))
    y = resample(a.reshape(-1), float(fs_in), float(fs_out))
    n = n_ep * sps_out
    if y.shape[0] < n:
        y = np.concatenate([y, np.zeros(n - y.shape[0])])
    return y[:n].reshape(n_ep, sps_out).astype(np.float32)
