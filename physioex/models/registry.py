"""Plugin discovery for model packages (C3).

physioex never imports a model package. A package registers its models with an
entry point in the group ``physioex.models``; physioex finds it at run time.
The entry point resolves to a callable that returns ``{model_name: ModelEntry}``::

    # pyproject.toml of the model package
    [project.entry-points."physioex.models"]
    zoo = "physioex_zoo.registry:entries"

    # physioex_zoo/registry.py
    from physioex.models.registry import ModelEntry

    def entries():
        return {"lstm-gru": ModelEntry(name="lstm-gru", build=..., from_pretrained=..., ...)}

The entry point name (``zoo`` above) is the *plugin name*:
``load_from_pretrained("zoo/lstm-gru")`` addresses the model explicitly,
``load_from_pretrained("lstm-gru")`` finds it when exactly one plugin has it.

LRP adapters of a package's custom blocks use the group ``physioex.lrp_adapters``
(see :mod:`physioex.explain.lrp.model`).

A plugin that fails to load is skipped with a warning: a broken model package
never breaks physioex.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Any, Callable, Dict, Optional, Tuple

from physioex.models.protocol import InputSpec

logger = logging.getLogger("physioex.models")

__all__ = [
    "ENTRY_POINT_GROUP",
    "ModelEntry",
    "PluginAmbiguityError",
    "PluginNotFoundError",
    "plugins",
    "refresh",
    "resolve",
]

#: Entry point group of the model plugins.
ENTRY_POINT_GROUP = "physioex.models"


class PluginAmbiguityError(LookupError):
    """A bare model name is provided by more than one plugin."""


class PluginNotFoundError(LookupError):
    """A ``"<plugin>/<model>"`` name whose plugin is not installed."""


@dataclass(frozen=True)
class ModelEntry:
    """One model a plugin offers.

    Exactly one way to obtain a trained model must be given: either
    ``from_pretrained(device=...)`` (downloads and builds in one step), or
    ``build()`` plus ``load_weights(model)``. ``build`` alone gives an untrained
    model and is accepted (``load_from_pretrained`` then warns).

    Args:
        name: model name inside the plugin.
        build: ``() -> nn.Module``, an untrained model.
        load_weights: ``(model) -> nn.Module``, loads the trained weights into ``model``.
        from_pretrained: ``(device="cpu") -> nn.Module``, a trained model.
        input_spec: what the model reads (:class:`~physioex.models.protocol.InputSpec`).
        license: licence of the weights (SPDX id or free text).
        source: where the weights live (for example ``"hf: org/repo@<revision>"``).
        card_url: URL of the model card.
        n_classes: number of output classes, if known.
        reference: citation of the model.
    """

    name: str
    build: Optional[Callable[[], Any]] = None
    load_weights: Optional[Callable[[Any], Any]] = None
    from_pretrained: Optional[Callable[..., Any]] = None
    input_spec: Optional[InputSpec] = None
    license: str = "unknown"
    source: str = ""
    card_url: Optional[str] = None
    n_classes: Optional[int] = None
    reference: str = ""

    def __post_init__(self):
        if self.build is None and self.from_pretrained is None:
            raise ValueError(
                f"ModelEntry {self.name!r}: give build() or from_pretrained()"
            )


_PLUGINS: Optional[Dict[str, Dict[str, ModelEntry]]] = None


def refresh() -> None:
    """Forget the discovered plugins; the next call reads the entry points again."""
    global _PLUGINS
    _PLUGINS = None


def _load_plugin(ep) -> Dict[str, ModelEntry]:
    fn = ep.load()
    raw = fn() if callable(fn) else fn
    if not isinstance(raw, dict):
        raise TypeError(f"returned {type(raw).__name__}, expected dict")
    out: Dict[str, ModelEntry] = {}
    for name, entry in raw.items():
        if not isinstance(entry, ModelEntry):
            raise TypeError(
                f"entry {name!r} is {type(entry).__name__}, expected ModelEntry"
            )
        out[str(name)] = entry
    return out


def plugins() -> Dict[str, Dict[str, ModelEntry]]:
    """``{plugin_name: {model_name: ModelEntry}}`` of the installed plugins (cached)."""
    global _PLUGINS
    if _PLUGINS is None:
        found: Dict[str, Dict[str, ModelEntry]] = {}
        for ep in entry_points(group=ENTRY_POINT_GROUP):
            if ep.name in found:
                warnings.warn(
                    f"physioex.models plugin {ep.name!r} is registered twice; keeping the first",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            try:
                found[ep.name] = _load_plugin(ep)
            except Exception as exc:  # noqa: BLE001 - a broken plugin must not break physioex
                warnings.warn(
                    f"physioex.models plugin {ep.name!r} ({ep.value}) failed to load and is "
                    f"skipped: {type(exc).__name__}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        _PLUGINS = found
    return _PLUGINS


def resolve(name: str) -> Optional[Tuple[str, ModelEntry]]:
    """``(plugin_name, entry)`` for ``name``, or None when no plugin has it.

    ``"<plugin>/<model>"`` addresses one plugin and raises :class:`PluginNotFoundError` when
    that plugin is not installed (4rooms names have no slash); a bare name is looked up in every
    plugin and raises :class:`PluginAmbiguityError` when more than one has it.
    """
    found = plugins()
    if "/" in name:
        plugin, _, model = name.partition("/")
        if plugin in found:
            if model not in found[plugin]:
                raise KeyError(
                    f"plugin {plugin!r} has no model {model!r}; it offers: "
                    f"{sorted(found[plugin])}"
                )
            return plugin, found[plugin][model]
        raise PluginNotFoundError(
            f"{name!r}: no physioex.models plugin named {plugin!r} is installed "
            f"(installed: {sorted(found) or 'none'}); install the package that provides it"
        )
    hits = [(p, models[name]) for p, models in found.items() if name in models]
    if len(hits) > 1:
        raise PluginAmbiguityError(
            f"model {name!r} is offered by plugins {[p for p, _ in hits]}; "
            f"use '<plugin>/{name}'"
        )
    return hits[0] if hits else None
