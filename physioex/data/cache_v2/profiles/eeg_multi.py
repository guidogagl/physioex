"""The ``eeg_multi`` profile of the cache v2: every EEG derivation at native rate (§4.2).

For foundation models, which read all available EEG derivations under their 10-20 names.
One folder per dataset, ``v2/<key>/eeg_multi/``, built on demand (``build --profile eeg_multi``).

- **Channels**: the derivations of :mod:`.eeg_multi_channels` for the dataset, resolved per
  recording and stored as ``<electrode>-<reference>`` (``"C4-M1"``, ``"Fpz-Cz"``,
  ``"C3-CLE"``); a derivation without a declared reference is stored under the electrode.
  The source EDF label, electrode and reference of each stored channel are in the subject
  entry (``eeg_multi``).
- **Signal**: the raw derivation in µV, as ``BasePhysioDataset._read_subject_channel`` returns
  it. No filter, no scaling, no source separation. Above :data:`FS_CAP` it is resampled to
  :data:`FS_CAP` with :func:`physioex.data.cache_v2.api.resample_night` (``resample_poly``,
  ratio ``limit_denominator(4096)``, float32); at or below it the native rate is kept.
  Non-finite samples become 0 and values beyond the float16 range are clipped to it (counts
  in the subject entry).
- **Rows, labels, ids**: copied from the ``clean`` profile of the same key: the same subjects,
  exclusions, window (``rec_first_epoch``, ``n_epochs``, ``window_s``), labels and splits, so a
  night joins across the two profiles by subject id and row. Events stay in ``clean``.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from physioex.data.cache_v2.layout import (
    DEFAULT_PROFILE,
    EEG_MULTI_PROFILE,
    INDEX_FILE,
    DERIVATION_RE,
    dataset_row_origin,
    dataset_row_sec,
    profile_dir,
    v2_dataset_key,
)
from physioex.data.cache_v2.writer import (
    ChannelSignal,
    DatasetPlan,
    SubjectPlan,
    SubjectSource,
    _jsonable,
    _physioex_sha,
    _raw_fingerprint,
)

logger = logging.getLogger(__name__)

#: Highest stored sampling rate (Hz): faster derivations are resampled to it.
FS_CAP = 256.0
#: Largest finite float16 magnitude: stored values are clipped to it.
F16_MAX = 65504.0
#: Version of the recipe below; enters every channel hash.
RECIPE_VERSION = 1
#: Prefix of the profile spec hash.
PROFILE_SPEC_PREFIX = "em1:"

_EEG_PREFIX = re.compile(r"^\s*EEG[\s_:]+", re.IGNORECASE)
_SEP = re.compile(r"\s*(?:-|__|:)\s*")


class EegMultiError(RuntimeError):
    """The ``eeg_multi`` profile cannot be planned as requested."""


def recipe(epoch_sec: float, night_margin_sec: float) -> Dict[str, Any]:
    """The (unhashed) signal recipe shared by every channel of the profile."""
    return {
        "profile": EEG_MULTI_PROFILE,
        "version": RECIPE_VERSION,
        "source": "BasePhysioDataset._read_subject_channel (raw derivation)",
        "units": "uV",
        "fs_cap": FS_CAP,
        "resample": "resample_poly, Fraction(fs_out/fs_in).limit_denominator(4096), float32",
        "filter": None,
        "nonfinite": "zero",
        "clip": F16_MAX,
        "dtype": "float16",
        "epoch_sec": float(epoch_sec),
        "night_margin_sec": float(night_margin_sec),
        "rows": "copied from the clean profile",
    }


def _digest(prefix: str, payload: Mapping[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return prefix + hashlib.sha256(text.encode()).hexdigest()[:16]


def profile_spec(rec: Mapping[str, Any]) -> str:
    """``"em1:<16 hex>"`` of the profile recipe."""
    return _digest(PROFILE_SPEC_PREFIX, rec)


def channel_hash(
    dataset: str, name: str, electrode: str, reference: Optional[str], rec
) -> str:
    """``cs1:<16 hex>`` of one stored derivation (C4 compat check, per channel)."""
    from physioex.data.cache_v2.channel_spec import SPEC_PREFIX

    return _digest(
        SPEC_PREFIX,
        {
            "profile": EEG_MULTI_PROFILE,
            "dataset": dataset,
            "channel": name,
            "electrode": electrode,
            "reference": reference,
            "recipe": dict(rec),
        },
    )


def stored_fs(fs_in: float) -> float:
    """Stored rate of a derivation recorded at ``fs_in``."""
    fs_in = float(fs_in)
    return FS_CAP if fs_in > FS_CAP else fs_in


def _token(t: str) -> str:
    t = re.sub(r"[^A-Za-z0-9]", "", str(t))
    if not t:
        return t
    return t[0].upper() + t[1:]


def derivation_name(
    physical, channel_map: Optional[Mapping[str, str]] = None
) -> Tuple[str, str, Optional[str], str]:
    """``(stored name, electrode, reference, source label)`` of one resolved EEG channel.

    ``physical``: :attr:`ResolvedChannel.physical`, a label (``"EEG C4-M1"``, ``"F4-M1"``,
    ``"C3__M2"``) or an ``(a, b)`` pair recorded as two signals. The electrode comes from
    ``channel_map`` (the table of :mod:`.eeg_multi_channels`) when the label is listed, else
    from the label itself; the reference is the part after the separator, as declared.
    """
    cmap = dict(channel_map or {})
    if isinstance(physical, (tuple, list)):
        a, b = str(physical[0]), str(physical[1])
        label = f"{a}-{b}"
        elec = cmap.get(a) or _token(_EEG_PREFIX.sub("", a))
        ref: Optional[str] = _token(_EEG_PREFIX.sub("", b))
    else:
        label = str(physical)
        bare = _EEG_PREFIX.sub("", label)
        parts = _SEP.split(bare, maxsplit=1)
        ref = _token(parts[1]) if len(parts) == 2 and parts[1].strip() else None
        elec = cmap.get(label) or cmap.get(bare) or _token(parts[0])
    elec = _token(elec)
    if ref is not None and ref.upper() in {"M1", "M2", "A1", "A2", "CLE", "LER"}:
        ref = ref.upper()
    name = f"{elec}-{ref}" if ref else elec
    if not DERIVATION_RE.match(name):
        raise EegMultiError(f"cannot name derivation {label!r} (got {name!r})")
    return name, elec, ref, label


class EegMultiSource(SubjectSource):
    """Raw EEG derivations of ``dataset`` (built with the table's ``channels`` requests)."""

    def __init__(self, dataset, channel_map: Optional[Mapping[str, str]] = None):
        self.ds = dataset
        self.channel_map = dict(channel_map or {})
        self._specs = {s.subject_id: s for s in dataset._subjects}
        self._info: Dict[str, Dict[str, Any]] = {}

    def derivations(
        self, subject_id: str
    ) -> Dict[str, Tuple[Any, str, Optional[str], str]]:
        """``{stored name: (resolved channel, electrode, reference, source label)}``.

        Several requests resolving to the same derivation (``["EEG"] * 18``) keep the first.
        """
        out: Dict[str, Tuple[Any, str, Optional[str], str]] = {}
        for rc in self.ds._resolved.get(subject_id) or []:
            if rc is None:
                continue
            name, elec, ref, label = derivation_name(rc.physical, self.channel_map)
            out.setdefault(name, (rc, elec, ref, label))
        return out

    def channel_fs(self, subject_id: str) -> Dict[str, float]:
        return {
            n: stored_fs(d[0].fs_in) for n, d in self.derivations(subject_id).items()
        }

    def signals(self, subject_id: str) -> Dict[str, ChannelSignal]:
        from physioex.data.cache_v2.api import resample_night

        spec = self._specs[subject_id]
        out: Dict[str, ChannelSignal] = {}
        info: Dict[str, Any] = {}
        for name, (rc, elec, ref, label) in self.derivations(subject_id).items():
            x, fs = self.ds._read_subject_channel(spec, rc)
            x = np.asarray(x, dtype=np.float32).reshape(-1)
            fs_out = stored_fs(fs)
            if fs_out != float(fs):
                x = resample_night(x, float(fs), fs_out)
            bad = ~np.isfinite(x)
            n_bad = int(bad.sum())
            if n_bad:
                x = np.where(bad, np.float32(0.0), x)
            n_clip = int((np.abs(x) > F16_MAX).sum())
            if n_clip:
                x = np.clip(x, -F16_MAX, F16_MAX)
            out[name] = ChannelSignal(x, fs_out)
            info[name] = {
                "label": label,
                "electrode": elec,
                "reference": ref,
                "fs_native": float(fs),
                "n_nonfinite": n_bad,
                "n_clipped": n_clip,
            }
        self._info[subject_id] = {"eeg_multi": info}
        return out

    def subject_info(self, subject_id: str) -> Dict[str, Any]:
        return dict(self._info.pop(subject_id, {}))


def _clean_index(clean_root: Path) -> Optional[Dict[str, Any]]:
    from physioex.data.cache_v2.index import load_index

    if not (Path(clean_root) / INDEX_FILE).exists():
        return None
    return dict(load_index(Path(clean_root)))


def plan_eeg_multi(
    dataset,
    channel_map: Optional[Mapping[str, str]] = None,
    clean_root: Optional[Path] = None,
    v2_root: Optional[Path] = None,
) -> DatasetPlan:
    """Plan the ``eeg_multi`` profile of ``dataset`` from its ``clean`` profile.

    ``dataset`` is built with the derivation requests of :mod:`.eeg_multi_channels` (any
    pipelines: only the raw read is used). ``clean_root`` (default ``<v2_root>/<key>/clean``)
    must hold a ``clean`` index: subjects, exclusions, windows, labels and splits come from it.
    """
    import physioex

    from physioex.data.cache_v2.channel_spec import _digest as _cs_digest
    from physioex.data.cache_v2.channel_spec import labels_recipe

    ds = dataset
    key = v2_dataset_key(ds)
    if not ds._subjects:
        raise EegMultiError(
            f"{key}: the dataset lists no subjects (raw root {ds.root!r}?)"
        )
    if clean_root is None:
        clean_root = profile_dir(v2_root, key, DEFAULT_PROFILE)
    clean = _clean_index(Path(clean_root))
    if clean is None:
        raise EegMultiError(
            f"{key}: no clean profile at {clean_root}; build it first (eeg_multi copies its "
            "subjects, windows, labels and splits)"
        )
    cprov = clean.get("provenance") or {}
    ep = float(ds.epoch_length_sec)
    if abs(float(cprov.get("epoch_sec", ep)) - ep) > 1e-9:
        raise EegMultiError(f"{key}: clean epoch_sec {cprov.get('epoch_sec')} != {ep}")
    if dataset_row_sec(ds) != float(cprov.get("row_sec", ep)) or float(
        dataset_row_origin(ds)
    ) != float(cprov.get("row_origin_sec", 0.0)):
        raise EegMultiError(f"{key}: row layout differs from the clean profile")

    from physioex.data.cache_v2.layout import LABELS_FILE

    labels_all = np.load(Path(clean_root) / LABELS_FILE, mmap_mode="r")
    entries = {e["id"]: e for e in clean["subjects"]}
    source = EegMultiSource(ds, channel_map)

    subjects: List[SubjectPlan] = []
    names: Dict[str, Tuple[str, Optional[str]]] = {}
    for spec in ds._subjects:
        sid = spec.subject_id
        header = ds._headers.get(sid)
        common = dict(
            external_meta=_jsonable(dict(spec.external_meta or {})),
            header=_jsonable(header.to_dict()) if header is not None else {},
            raw_fingerprint=_raw_fingerprint(ds.root, spec),
        )
        e = entries.get(sid)
        if e is None:
            subjects.append(SubjectPlan(id=sid, excluded="not_in_clean", **common))
            continue
        if e.get("excluded") is not None:
            subjects.append(SubjectPlan(id=sid, excluded=e["excluded"], **common))
            continue
        try:
            der = source.derivations(sid)
        except Exception as exc:  # noqa: BLE001
            subjects.append(
                SubjectPlan(
                    id=sid,
                    excluded=f"failed:{type(exc).__name__}: {exc}"[:300],
                    **common,
                )
            )
            continue
        w = e["window"]
        lab = e["labels"]
        sp = SubjectPlan(
            id=sid,
            rec_first_epoch=int(w["rec_first_epoch"]),
            n_epochs=int(w["n_epochs"]),
            window_s=(float(w["window_s"][0]), float(w["window_s"][1])),
            labels=np.array(
                labels_all[int(lab["offset"]) : int(lab["offset"]) + int(lab["n"])],
                dtype=np.int8,
            ),
            channels={n: stored_fs(d[0].fs_in) for n, d in der.items()},
            **common,
        )
        if "nonwake_span" in e:
            sp.extra["nonwake_span"] = list(e["nonwake_span"])
        if not sp.channels:
            sp.excluded = "no_signal:no EEG derivation resolved"
        for n, d in der.items():
            names.setdefault(n, (d[1], d[2]))
        subjects.append(sp)

    rec = recipe(ep, float(cprov.get("night_margin_sec", ds.NIGHT_MARGIN_SEC)))
    provenance: Dict[str, Any] = {
        "physioex_version": getattr(physioex, "__version__", None),
        "physioex_sha": _physioex_sha(),
        "cleaner_spec": None,
        "pipe_hash": None,
        "pipe_spec": [],
        "dtype": "float16",
        "labels_revision": int(
            cprov.get("labels_revision", getattr(ds, "LABELS_REVISION", 1))
        ),
        "epoch_sec": ep,
        "night_margin_sec": rec["night_margin_sec"],
        "cardioresp_spec": None,
        "source": "built",
        "profile_spec": profile_spec(rec),
        "eeg_multi": rec,
        "clean_ref": {
            "cleaner_spec": cprov.get("cleaner_spec"),
            "created_utc": clean.get("created_utc"),
            "labels_hash": (cprov.get("channel_spec") or {}).get("labels"),
        },
    }
    for k in ("row_sec", "row_origin_sec"):
        if k in cprov:
            provenance[k] = cprov[k]
    cs: Dict[str, str] = {
        n: channel_hash(key, n, el, rf, rec) for n, (el, rf) in sorted(names.items())
    }
    cs["labels"] = (cprov.get("channel_spec") or {}).get("labels") or _cs_digest(
        labels_recipe(key, provenance)
    )
    provenance["channel_spec"] = cs
    return DatasetPlan(
        dataset=key,
        profile=EEG_MULTI_PROFILE,
        subjects=subjects,
        splits={
            k: {s: list(v) for s, v in f.items()} for k, f in clean["splits"].items()
        },
        n_folds=int(clean.get("n_folds", len(clean["splits"]))),
        provenance=provenance,
        source=source,
        variant=str(ds.DATASET_NAME),
    )


def size_report(plan: DatasetPlan) -> Dict[str, Any]:
    """Nights x channels x fs x seconds x bytes of a plan, before anything is written."""
    kept = plan.kept
    n_ch = [len(s.channels) for s in kept]
    fss = sorted({fs for s in kept for fs in s.channels.values()})
    sec = sum(s.n_epochs for s in kept) * float(plan.provenance["epoch_sec"])
    return {
        "dataset": plan.dataset,
        "profile": plan.profile,
        "nights": len(kept),
        "excluded": len(plan.subjects) - len(kept),
        "channels_per_night": [min(n_ch), max(n_ch)] if n_ch else [0, 0],
        "channels": sorted({c for s in kept for c in s.channels}),
        "fs": fss,
        "hours": sec / 3600.0,
        "bytes_per_sample": 2,
        "estimate_bytes": int(plan.estimate_bytes()),
        "estimate_gb": plan.estimate_bytes() / 1e9,
    }


def build_dataset_for(name: str, **kwargs):
    """Dataset of the table entry ``name``, built with its derivation requests (raw path).

    The construction of the physioex 2.1 ``FoundationEncoder.get_dataset`` (the encoders now
    live in ``physioex_zoo``) without a model pipeline, with one
    difference: the raw root is the dataset class's own (as for the ``clean`` profile, so both
    profiles read the same recordings), not the table's ``default_root``, which follows the
    EEGBenchmarks layout. Pass ``root=`` to override.
    """
    from physioex.data.cache_v2.profiles.eeg_multi_channels import get_dataset_config

    config = get_dataset_config(name)
    mod = __import__(config.module_path, fromlist=[config.class_name])
    cls = getattr(mod, config.class_name)
    ds_kwargs = dict(config.extra_kwargs)
    ds_kwargs.update(kwargs)
    ds_kwargs.setdefault("channels", list(config.channels))
    ds_kwargs.setdefault("sequence_length", 1)
    return cls(**ds_kwargs), dict(config.channel_map)


__all__ = [
    "EegMultiError",
    "EegMultiSource",
    "F16_MAX",
    "FS_CAP",
    "build_dataset_for",
    "channel_hash",
    "derivation_name",
    "plan_eeg_multi",
    "profile_spec",
    "recipe",
    "size_report",
    "stored_fs",
]
