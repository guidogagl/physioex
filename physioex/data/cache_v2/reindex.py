"""Add ``provenance.channel_spec`` (§4.1) to an existing cache v2 ``index.json``.

Shards, labels and events are not touched: only ``index.json`` is rewritten (atomically) and its
line in ``MANIFEST.sha256`` updated. Indexes written by physioex >= 2.2 already carry the field.

The NightCleaner parameters are not stored in the index (only the hash ``cleaner_spec``), so the
command rebuilds the cleaner of the dataset class from this physioex and refuses unless its
``spec()`` equals the stored ``cleaner_spec``: a cache built by another cleaner version is never
labelled with the current recipe.

Usage::

    python -m physioex.data.cache_v2.reindex --root $PHYSIOEX_CACHE_DIR/v2/hmc/clean
    python -m physioex.data.cache_v2.reindex --root <profile> --dataset-class pkg.module:MyDataset
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from physioex.data.cache_v2.channel_spec import (
    cleaner_params,
    compute_channel_spec,
    stored_channels,
)
from physioex.data.cache_v2.index import atomic_write_text, load_index, save_index
from physioex.data.cache_v2.layout import (
    CARDIORESP_CHANNELS,
    INDEX_FILE,
    MANIFEST_FILE,
    v2_dataset_key,
)

__all__ = ["ReindexError", "find_night_cleaner", "reindex"]


class ReindexError(RuntimeError):
    """The channel recipe of a profile cannot be established."""


def _night_cleaners_of(cls):
    """NightCleaners of every ``CleanMontage`` class attribute of ``cls``.

    ``CLEAN_MONTAGE`` first, then the others (for example ``CLEAN_MONTAGE_VISIT2``, which a
    dataset assigns to the instance for one visit).
    """
    from physioex.data.cleaning.montage import CleanMontage
    from physioex.data.cleaning.night import NightCleaner

    names = ["CLEAN_MONTAGE"] + sorted(
        n for n in dir(cls) if n.startswith("CLEAN_MONTAGE") and n != "CLEAN_MONTAGE"
    )
    out = []
    for n in names:
        montage = getattr(cls, n, None)
        if isinstance(montage, CleanMontage):
            out.append(NightCleaner(montage))
    return out


def _all_dataset_classes():
    from physioex.data.datasets import REGISTRY

    out, todo = [], list(REGISTRY.values())
    while todo:
        cls = todo.pop(0)
        if cls not in out:
            out.append(cls)
            todo.extend(cls.__subclasses__())
    return out


def find_night_cleaner(index: Dict[str, Any], dataset_class=None):
    """The NightCleaner whose ``spec()`` equals the index's ``cleaner_spec``.

    Looks at ``dataset_class`` when given. Otherwise it tries the dataset classes with the same
    v2 key first, then every class of :data:`physioex.data.datasets.REGISTRY` and their
    subclasses (visits, sites): ``spec()`` hashes the montage and every cleaner parameter, so an
    equal spec proves the recipe whatever class gives it.
    """
    stored = (index.get("provenance") or {}).get("cleaner_spec")
    if not stored:
        raise ReindexError(
            "provenance.cleaner_spec is empty: the brain channels have no recipe"
        )
    if dataset_class is not None:
        candidates = [dataset_class]
    else:
        every = _all_dataset_classes()
        same = [c for c in every if v2_dataset_key(c) == index["dataset"]]
        candidates = same + [c for c in every if c not in same]
    seen: List[str] = []
    for cls in candidates:
        try:
            cleaners = _night_cleaners_of(cls)
        except Exception:  # noqa: BLE001 - a class whose montage cannot be built is not it
            continue
        for cleaner in cleaners:
            spec = cleaner.spec()
            if spec == stored:
                return cleaner
            if dataset_class is not None or cls in candidates[:3]:
                seen.append(f"{cls.__name__}={spec}")
    raise ReindexError(
        f"cleaner_spec {stored!r} of the index matches no NightCleaner of this physioex "
        f"({', '.join(seen) or 'no class with a CLEAN_MONTAGE'}): the cache was built by "
        "another cleaner version; rebuild it, reindex with the physioex that built it, or "
        "pass --dataset-class"
    )


def reindex(
    root, dataset_class=None, cleaner=None, force: bool = False
) -> Dict[str, str]:
    """Write ``provenance.channel_spec`` into ``<root>/index.json``; return it.

    Args:
        root: profile folder (``.../v2/<dataset>/<profile>``).
        dataset_class: dataset class used to rebuild the NightCleaner (default: by v2 key).
        cleaner: the NightCleaner itself (tests, external datasets); still checked against
            ``cleaner_spec``.
        force: overwrite a different ``channel_spec`` already in the index.
    """
    root = Path(root)
    idx = load_index(root)
    prov = idx["provenance"]
    if idx["profile"] != "clean":
        raise ReindexError(
            f"profile {idx['profile']!r}: only 'clean' profiles can be reindexed (a user profile "
            "does not store its pipeline per channel); rebuild it with physioex >= 2.2"
        )
    chans = stored_channels(idx)
    params = None
    if any(c not in CARDIORESP_CHANNELS for c in chans):
        if cleaner is not None:
            if cleaner.spec() != prov.get("cleaner_spec"):
                raise ReindexError(
                    f"cleaner {cleaner.spec()} != index cleaner_spec {prov.get('cleaner_spec')!r}"
                )
        else:
            cleaner = find_night_cleaner(idx, dataset_class)
        params = cleaner_params(cleaner)
    spec = compute_channel_spec(idx["dataset"], chans, prov, cleaner_params=params)
    old = prov.get("channel_spec")
    if old == spec:
        return spec
    if old is not None and all(old.get(k) == v for k, v in spec.items()):
        # The writer hashes every requested channel; a channel that no subject stores or declares
        # absent (not recorded at a site) cannot be recomputed here. Equal on every channel with
        # data: already indexed, left as written.
        return dict(old)
    if old is not None and not force:
        raise ReindexError(
            f"{root}: index already has a different channel_spec; use --force to overwrite"
        )
    prov["channel_spec"] = spec
    save_index(root, idx)
    _update_manifest(root)
    return spec


def _update_manifest(root: Path) -> None:
    from physioex.data.cache_v2.writer import _read_manifest, _sha256

    man = _read_manifest(root)
    if not man:
        return
    man[INDEX_FILE] = _sha256(root / INDEX_FILE)
    lines = [f"{h}  {name}" for name, h in sorted(man.items())]
    atomic_write_text(root / MANIFEST_FILE, "".join(ln + "\n" for ln in lines))


def _load_class(spec: str):
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m physioex.data.cache_v2.reindex",
        description=__doc__.splitlines()[0],
    )
    ap.add_argument("--root", required=True, nargs="+", help="profile folder(s)")
    ap.add_argument("--dataset-class", default=None, help="module:Class of the dataset")
    ap.add_argument(
        "--force", action="store_true", help="overwrite a different channel_spec"
    )
    a = ap.parse_args(argv)
    cls = _load_class(a.dataset_class) if a.dataset_class else None
    rc = 0
    for r in a.root:
        try:
            spec = reindex(r, dataset_class=cls, force=a.force)
            print(f"{r}: {json.dumps(spec)}")
        except Exception as exc:  # noqa: BLE001 - report every root, fail at the end
            print(f"{r}: ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
