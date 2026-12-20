"""Checkpoint config and cache compatibility (C4).

A model package ships, next to the weights, a ``config.json`` written from
:class:`ModelConfig`: the model class and its constructor kwargs, the
:class:`~physioex.models.protocol.InputSpec`, the per-channel recipe hashes of
the cache it was trained on (``cache_spec``), the minimum physioex version and
the pinned weights revision. (The historical ``4rooms/physioex`` configs keep
their own format; this module does not read them.)

:func:`check_cache_compat` compares ``cache_spec`` with the cache's
``provenance.channel_spec`` (``docs/CACHE_V2_SPEC.md`` §4.1), **only for the
channels of the model's input_spec**: a change to the recipe of a channel the
model does not read never invalidates it.

Example::

    from physioex.data.cache_v2 import open_cache
    from physioex.models.checkpoint import ModelConfig, check_cache_compat

    cfg = ModelConfig.load("config.json")
    check_cache_compat(cfg, open_cache("hmc"))   # raises CacheCompatError on a mismatch
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

from physioex.models.protocol import InputSpec

__all__ = [
    "CacheCompatError",
    "CacheNotIndexedError",
    "ModelConfig",
    "cache_channel_spec",
    "check_cache_compat",
]

CONFIG_FORMAT = "physioex-model-config"
CONFIG_VERSION = 1

_REINDEX = "python -m physioex.data.cache_v2.reindex --root {root}"


class CacheCompatError(ValueError):
    """The cache does not hold the channels the model was trained on."""


class CacheNotIndexedError(CacheCompatError):
    """The cache index has no ``channel_spec`` (written before physioex 2.2)."""


@dataclass
class ModelConfig:
    """Everything needed to rebuild a trained model and check its input data.

    Args:
        model_class: ``"package.module:ClassName"``.
        model_kwargs: constructor kwargs (JSON-serialisable).
        input_spec: what the model reads.
        cache_spec: ``{channel: recipe hash}`` of the training cache for the channels of
            ``input_spec``; a value may be a list when the model accepts several recipes.
        physioex_min: minimum physioex version (``"2.2.0"``).
        hf_revision: pinned revision (commit) of the weights.
        extra: free-form fields (training info, metrics, ...), kept on round trip.
    """

    model_class: str
    model_kwargs: Dict[str, Any] = field(default_factory=dict)
    input_spec: Optional[InputSpec] = None
    cache_spec: Dict[str, Union[str, List[str]]] = field(default_factory=dict)
    physioex_min: str = "2.2.0"
    hf_revision: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if ":" not in self.model_class:
            raise ValueError(
                f"model_class must be 'module:Class', got {self.model_class!r}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": CONFIG_FORMAT,
            "format_version": CONFIG_VERSION,
            "model_class": self.model_class,
            "model_kwargs": dict(self.model_kwargs),
            "input_spec": None
            if self.input_spec is None
            else self.input_spec.to_dict(),
            "cache_spec": dict(self.cache_spec),
            "physioex_min": self.physioex_min,
            "hf_revision": self.hf_revision,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ModelConfig":
        if d.get("format") != CONFIG_FORMAT:
            raise ValueError(
                f"not a {CONFIG_FORMAT} config (format={d.get('format')!r})"
            )
        if int(d.get("format_version", 0)) > CONFIG_VERSION:
            raise ValueError(
                f"config format_version {d['format_version']} is newer than this physioex "
                f"({CONFIG_VERSION}): upgrade physioex"
            )
        spec = d.get("input_spec")
        return cls(
            model_class=d["model_class"],
            model_kwargs=dict(d.get("model_kwargs") or {}),
            input_spec=None if spec is None else InputSpec.from_dict(spec),
            cache_spec=dict(d.get("cache_spec") or {}),
            physioex_min=d.get("physioex_min", "2.2.0"),
            hf_revision=d.get("hf_revision"),
            extra=dict(d.get("extra") or {}),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=False)

    @classmethod
    def from_json(cls, text: str) -> "ModelConfig":
        return cls.from_dict(json.loads(text))

    def save(self, path) -> Path:
        path = Path(path)
        path.write_text(self.to_json() + "\n")
        return path

    @classmethod
    def load(cls, path) -> "ModelConfig":
        return cls.from_json(Path(path).read_text())

    def build(self):
        """Instantiate ``model_class(**model_kwargs)`` (no weights)."""
        import importlib

        module, _, name = self.model_class.partition(":")
        return getattr(importlib.import_module(module), name)(**self.model_kwargs)


def cache_channel_spec(cache) -> tuple:
    """``(channel_spec or None, where)`` of a cache.

    ``cache`` is an opened :class:`~physioex.data.cache_v2.reader.CacheV2`, a profile folder,
    or an ``index.json`` dict.
    """
    if isinstance(cache, Mapping):
        return (cache.get("provenance") or {}).get("channel_spec"), cache.get(
            "dataset", "<index>"
        )
    if isinstance(cache, (str, Path)):
        from physioex.data.cache_v2.index import load_index

        idx = load_index(Path(cache), validate=False)
        return (idx.get("provenance") or {}).get("channel_spec"), str(cache)
    prov = getattr(cache, "provenance", None)
    if prov is None:
        raise TypeError(f"cannot read a channel_spec from {type(cache).__name__}")
    return prov.get("channel_spec"), str(getattr(cache, "root", cache))


def check_cache_compat(model_config: ModelConfig, cache) -> None:
    """Raise :class:`CacheCompatError` unless the cache matches the model on its input channels.

    Only the channels of ``model_config.input_spec`` are compared. A cache without
    ``channel_spec`` raises :class:`CacheNotIndexedError`, which names the reindex command.
    """
    if model_config.input_spec is None:
        raise CacheCompatError(
            f"{model_config.model_class}: the config has no input_spec"
        )
    have, where = cache_channel_spec(cache)
    if have is None:
        raise CacheNotIndexedError(
            f"cache {where} has no provenance.channel_spec (index written before physioex 2.2); "
            f"run: {_REINDEX.format(root=where)}"
        )
    problems = []
    for ch in model_config.input_spec.channels:
        want = model_config.cache_spec.get(ch)
        if want is None:
            problems.append(f"{ch}: the model config has no cache_spec for it")
            continue
        accepted = [want] if isinstance(want, str) else list(want)
        got = have.get(ch)
        if got is None:
            problems.append(f"{ch}: the cache does not store this channel")
        elif got not in accepted:
            problems.append(f"{ch}: cache recipe {got} != model {' | '.join(accepted)}")
    if problems:
        raise CacheCompatError(
            f"cache {where} is not compatible with {model_config.model_class}:\n  "
            + "\n  ".join(problems)
            + "\nThe channel was produced by a different recipe (cleaner, rate, scaling or dtype) "
            "than the one the model was trained on."
        )
