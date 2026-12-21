"""Per-channel recipe hash ``channel_spec`` of a cache v2 profile (``docs/CACHE_V2_SPEC.md`` §4.1).

``provenance.cleaner_spec`` hashes the whole NightCleaner, montage included: adding a derivation
for one channel (for example the leg channels) changes it for every channel. A model reads only
some channels, so the compatibility check of a trained model against a cache
(:func:`physioex.models.checkpoint.check_cache_compat`) compares a hash *per channel*:
``provenance.channel_spec = {"EEG": "cs1:<16 hex>", ..., "labels": "cs1:<16 hex>"}``.

The hash covers what turns a raw signal into the stored array, independent of the dataset:

- NightCleaner channels (EEG, EOG, EMG, EMG_ENV): every NightCleaner parameter except the montage
  (the montage says which electrodes a dataset has, not how they are cleaned); LEG_L / LEG_R:
  only the cleaner ``version`` (their cleaning, ``clean_emg``, has no cleaner parameter);
- cardiorespiratory channels (ECG, PPG, THX, ABD): the parts of ``cardioresp.recipe_spec()`` that
  apply to that channel;
- the stored-rate rule (``100`` for EEG/EOG, ``"env"`` for EMG_ENV, ``"native"`` otherwise), the
  scaling pipeline spec, ``dtype`` and ``night_margin_sec`` (the window, which sets the scaling
  statistics). The row layout (``epoch_sec``, ``row_sec``, ``row_origin_sec``) is not part of it:
  it is how the dataset is scored (MASS SS2/SS4/SS5 store 30-s rows at a 20-s stride), not how a
  channel is processed, and it goes in the ``labels`` hash;
- ``labels``: ``labels_revision``, ``epoch_sec``, ``row_sec``, ``row_origin_sec`` and the dataset key
  (a revision number only means something within its dataset).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from physioex.data.cache_v2.layout import CARDIORESP_CHANNELS, CHANNELS

#: Prefix and version of the hash; bump when the recipe content below changes meaning.
SPEC_PREFIX = "cs1:"
#: Key of the labels entry in ``channel_spec``.
LABELS_KEY = "labels"

_BRAIN = ("EEG", "EOG", "EMG", "EMG_ENV")
_LEGS = ("LEG_L", "LEG_R")


def _digest(payload: Mapping[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return SPEC_PREFIX + hashlib.sha256(text.encode()).hexdigest()[:16]


def cleaner_params(cleaner) -> Dict[str, Any]:
    """NightCleaner parameters without the montage (JSON-ready)."""
    p = asdict(cleaner)
    p.pop("montage", None)
    return json.loads(json.dumps(p, default=str))


def _fs_rule(ch: str) -> Any:
    if ch in ("EEG", "EOG"):
        return "cleaner.fs"
    if ch == "EMG_ENV":
        return "cleaner.env_fs-or-native-envelope"
    return "native"


def _cardioresp_part(ch: str, recipe: Any) -> Dict[str, Any]:
    if not isinstance(recipe, Mapping):
        # An opaque recipe (e.g. "custom-hook" from a converter cardio hook) is hashed as-is:
        # the channel still gets a spec, which changes whenever that label changes.
        return {"recipe": recipe}
    part = {
        k: v for k, v in recipe.items() if k not in ("highpass_hz", "clip", "ecg_notch")
    }
    part["highpass_hz"] = (recipe.get("highpass_hz") or {}).get(ch)
    part["clip"] = (recipe.get("clip") or {}).get(ch)
    if ch == "ECG":
        part["ecg_notch"] = recipe.get("ecg_notch")
    return part


def channel_recipe(
    ch: str,
    *,
    cleaner_params: Optional[Mapping[str, Any]] = None,
    cardioresp_recipe: Optional[Mapping[str, Any]] = None,
    pipe_spec: Optional[Sequence[str]] = None,
    dtype: str = "float16",
    night_margin_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """The (unhashed) recipe of one stored channel."""
    if ch not in CHANNELS:
        raise ValueError(f"unknown channel {ch!r}")
    if ch in CARDIORESP_CHANNELS:
        if cardioresp_recipe is None:
            raise ValueError(
                f"{ch}: no cardiorespiratory recipe (provenance.cardioresp_spec)"
            )
        producer: Dict[str, Any] = {
            "cardioresp": _cardioresp_part(ch, cardioresp_recipe)
        }
    else:
        if cleaner_params is None:
            raise ValueError(f"{ch}: no NightCleaner parameters")
        if ch in _LEGS:
            producer = {"night_cleaner": {"version": cleaner_params.get("version")}}
        else:
            producer = {"night_cleaner": dict(cleaner_params)}
    return {
        "channel": ch,
        "producer": producer,
        "fs": _fs_rule(ch),
        "pipe_spec": list(pipe_spec or []),
        "dtype": str(dtype),
        "night_margin_sec": (
            None if night_margin_sec is None else float(night_margin_sec)
        ),
    }


def labels_recipe(dataset: str, provenance: Mapping[str, Any]) -> Dict[str, Any]:
    ep = float(provenance.get("epoch_sec", 30.0))
    return {
        "channel": LABELS_KEY,
        "dataset": str(dataset),
        "labels_revision": int(provenance.get("labels_revision", 1)),
        "epoch_sec": ep,
        "row_sec": float(provenance.get("row_sec", ep)),
        "row_origin_sec": float(provenance.get("row_origin_sec", 0.0)),
    }


def compute_channel_spec(
    dataset: str,
    channels: Iterable[str],
    provenance: Mapping[str, Any],
    *,
    cleaner_params: Optional[Mapping[str, Any]] = None,
    pipe_specs: Optional[Mapping[str, Sequence[str]]] = None,
) -> Dict[str, str]:
    """``{channel: hash, "labels": hash}`` for the channels of a profile.

    Args:
        dataset: v2 dataset key (``index["dataset"]``).
        channels: channels the profile stores (requested at build time).
        provenance: the profile provenance (``epoch_sec``, ``dtype``, ``night_margin_sec``,
            ``row_sec``, ``labels_revision``, ``cardioresp_spec``, ``pipe_spec``).
        cleaner_params: :func:`cleaner_params` of the NightCleaner that built the brain channels.
        pipe_specs: scaling pipeline spec per channel; channels not listed use
            ``provenance["pipe_spec"]`` when they are NightCleaner channels, none otherwise.
    """
    out: Dict[str, str] = {}
    for ch in sorted(set(channels), key=CHANNELS.index):
        if pipe_specs and ch in pipe_specs:
            pipe = pipe_specs[ch]
        elif ch in CARDIORESP_CHANNELS:
            pipe = []
        else:
            pipe = provenance.get("pipe_spec") or []
        out[ch] = _digest(
            channel_recipe(
                ch,
                cleaner_params=cleaner_params,
                cardioresp_recipe=provenance.get("cardioresp_spec"),
                pipe_spec=pipe,
                dtype=provenance.get("dtype", "float16"),
                night_margin_sec=provenance.get("night_margin_sec"),
            )
        )
    out[LABELS_KEY] = _digest(labels_recipe(dataset, provenance))
    return out


def stored_channels(index: Mapping[str, Any]) -> set:
    """Channels any subject of the index stores or declares absent."""
    chans: set = set()
    for s in index.get("subjects", []):
        chans.update(s.get("channels", {}))
        chans.update(s.get("absent", {}))
    return chans


def plan_channel_spec(
    dataset: str,
    channels: Iterable[str],
    provenance: Mapping[str, Any],
    cleaner=None,
    pipe_specs: Optional[Mapping[str, Sequence[str]]] = None,
) -> Dict[str, str]:
    """``channel_spec`` for a new build (called by the writer's plan).

    NightCleaner channels are hashed only when ``cleaner`` is given (without a cleaner the
    writer cannot produce them).
    """
    params = cleaner_params(cleaner) if cleaner is not None else None
    chans = [c for c in channels if c in CARDIORESP_CHANNELS or params is not None]
    return compute_channel_spec(
        dataset, chans, provenance, cleaner_params=params, pipe_specs=pipe_specs
    )


def merge_on_append(
    old_index: Mapping[str, Any], new_spec: Optional[Mapping[str, str]]
) -> Optional[Dict[str, str]]:
    """``channel_spec`` of a profile after an append (None = leave the field out).

    The old entries stay and the new plan's are added (an append that changes a recipe is refused
    earlier by the provenance check). An old index without the field keeps none unless the new
    plan covers every channel it stores: a partial ``channel_spec`` would misreport channels.
    """
    old_spec = (old_index.get("provenance") or {}).get("channel_spec")
    if new_spec is None:
        return None if old_spec is None else dict(old_spec)
    if old_spec is not None:
        return {**old_spec, **new_spec}
    if stored_channels(old_index) <= set(new_spec):
        return dict(new_spec)
    return None
