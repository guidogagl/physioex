"""Load pretrained PhysioEx models from HuggingFace Hub.

Models are stored in the ``4rooms/physioex`` HF repo as sub-folders::

    4rooms/physioex/
      seqsleepnet-huy/
        config.json      # model_class, model_kwargs, training info
        model.pt         # torch state_dict
        metrics.json     # per-dataset evaluation results

The ``config.json`` carries everything needed to reconstruct the model
(class path, constructor kwargs) so the caller does not need to know
the architecture in advance.

Cached locally under the standard HuggingFace cache directory.

Models of other packages are found through the ``physioex.models`` entry
point (:mod:`physioex.models.registry`); ``load_from_pretrained`` asks them
first, then falls through to the 4rooms/physioex behaviour. The third-party
cardiorespiratory models served up to physioex 2.1.0 (wav2sleep, SleepPPG-Net,
Jones ECG) are no longer part of physioex: their names raise
:class:`ModelRemovedError`, which points to the "Bring your own model" tutorial.
"""
from __future__ import annotations

import importlib
import json
import logging
from pathlib import Path

import torch

from physioex.models import registry

logger = logging.getLogger("physioex.models")

HF_REPO_ID = "4rooms/physioex"

#: Licenses that carry no known usage restriction and need no warning.
_PERMISSIVE_LICENSES = frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"})


def _resolve_class(spec: str):
    """Import a class from a ``'module.path:ClassName'`` string."""
    module_path, class_name = spec.rsplit(":", 1)
    return getattr(importlib.import_module(module_path), class_name)


#: Names served by physioex <= 2.1.0 through its third-party registry; the models now live in
#: user packages (see the "Bring your own model" tutorial).
REMOVED_THIRD_PARTY = (
    "wav2sleep",
    "wav2sleep-eog",
    "sleepppgnet-replica",
    "jones-ecg",
    "jones-ecg-primary",
    "jones-ecg-realtime",
    "jones-ecg-no-demographics",
    "jones-ecg-no-time",
    "jones-ecg-only-ecg",
    "jones-ecg-cyclic",
    "jones-ecg-cyclic-realtime",
)

TUTORIAL_URL = (
    "https://guidogagl.github.io/physioex/pages/tutorials/bring_your_own_model.html"
)


class ModelRemovedError(KeyError):
    """A pretrained name that physioex no longer serves."""

    def __str__(self) -> str:  # KeyError would quote the message
        return str(self.args[0])


def _license_is_restrictive(license_: str) -> bool:
    """True unless the license is in :data:`_PERMISSIVE_LICENSES`."""
    return license_.strip().lower() not in {l.lower() for l in _PERMISSIVE_LICENSES}


# (name, reference). License is "physioex" (permissive, Apache-2.0) for the
# 4rooms family; n_classes=None means the model takes it from config.json.
_4ROOMS_PRETRAINED = (
    ("seqsleepnet-huy", "Huy et al. (2022)"),
    ("seqsleepnet-phan", "Phan et al. (2021)"),
    ("lseqsleepnet-phan", "Phan et al. (2022)"),
    ("sleeptransformer-phan", "Phan et al. (2021)"),
    ("tinysleepnet-supratak", "Supratak et al. (2017)"),
    ("chambon2018", "Chambon et al. (2018)"),
    ("tsinalis-2016", "Tsinalis et al. (2016)"),
    ("coresleep-kontras", "Kontras et al. (2024)"),
    ("protosleepnet-gagliardi", "Gagliardi et al. (2026)"),
    ("protosleeptransformer-gagliardi", "Gagliardi et al. (2026)"),
)


def list_pretrained() -> list[dict]:
    """List the pretrained models available through ``load_from_pretrained``.

    Covers the models of installed ``physioex.models`` plugins (named
    ``"<plugin>/<model>"``, with ``card_url`` and ``plugin``) and a static list of
    the 4rooms/physioex models; no network access.

    Returns:
        One dict per model with keys ``name``, ``source``, ``license``,
        ``reference``, ``n_classes`` and ``class_names``.
    """
    entries: list[dict] = []
    for plugin, models in registry.plugins().items():
        for name, entry in models.items():
            entries.append(
                {
                    "name": f"{plugin}/{name}",
                    "source": entry.source,
                    "license": entry.license,
                    "reference": entry.reference,
                    "n_classes": entry.n_classes,
                    "class_names": None,
                    "card_url": entry.card_url,
                    "plugin": plugin,
                }
            )
    for name, reference in _4ROOMS_PRETRAINED:
        entries.append(
            {
                "name": name,
                "source": f"hf: {HF_REPO_ID}/{name}",
                "license": "Apache-2.0",
                "reference": reference,
                "n_classes": None,
                "class_names": None,
            }
        )
    return entries


def _load_plugin_entry(
    plugin: str, entry, device: str, verbose: bool
) -> torch.nn.Module:
    """Build a model offered by a ``physioex.models`` plugin (C3)."""
    if entry.from_pretrained is not None:
        model = entry.from_pretrained(device=device)
    else:
        model = entry.build()
        if entry.load_weights is not None:
            model = entry.load_weights(model) or model
        else:
            logger.warning(
                "%s/%s: the plugin gives no weights; the model is untrained",
                plugin,
                entry.name,
            )
    if _license_is_restrictive(entry.license):
        logger.warning("%s/%s: weights under %s", plugin, entry.name, entry.license)
    model = model.to(device).eval()
    if verbose:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"Model:     {plugin}/{entry.name}")
        print(f"Class:     {type(model).__module__}.{type(model).__qualname__}")
        print(f"Params:    {n_params:,}")
        if entry.reference:
            print(f"Reference: {entry.reference}")
        print(f"License:   {entry.license}")
        if entry.source:
            print(f"Source:    {entry.source}")
        if entry.card_url:
            print(f"Card:      {entry.card_url}")
        if entry.input_spec is not None:
            print(f"Input:     {entry.input_spec.to_dict()}")
    return model


# (key in metrics.json, column header, width). A column is printed only if at
# least one dataset reports it, so a metrics.json without precision/recall does
# not show made-up zeros.
_METRIC_COLUMNS = (
    ("accuracy", "Acc", 7),
    ("f1_score", "F1", 7),
    ("cohen_kappa", "Kappa", 7),
    ("precision", "Prec", 7),
    ("recall", "Rec", 7),
    ("n_subjects", "N", 5),
)


def _format_dataset_metrics(metrics: dict) -> list:
    """Table lines for a per-dataset ``metrics.json`` (``{dataset: {metric: value}}``)."""
    cols = [c for c in _METRIC_COLUMNS if any(c[0] in m for m in metrics.values())]
    name_w = max([15] + [len(k) for k in metrics])
    header = f"{'Dataset':{name_w}s}" + "".join(f" {h:>{w}s}" for _, h, w in cols)
    lines = [header, "-" * max(60, len(header))]
    for name, m in sorted(metrics.items()):
        cells = []
        for key, _, w in cols:
            v = m.get(key)
            if v is None:
                cells.append(f" {'-':>{w}s}")
            elif key == "n_subjects":
                cells.append(f" {int(v):>{w}d}")
            else:
                cells.append(f" {v:{w}.4f}")
        lines.append(f"{name:{name_w}s}" + "".join(cells))
    return lines


def load_from_pretrained(
    name: str,
    device: str = "cpu",
    verbose: bool = False,
    repo_id: str = None,
) -> torch.nn.Module:
    """Load a pretrained model, downloading the weights if needed.

    Models of installed ``physioex.models`` plugins (C3, see
    :mod:`physioex.models.registry`) come first: ``"<plugin>/<model>"``, or a
    bare name that exactly one plugin offers, is built by that plugin.

    The names of the third-party models removed in 2.2.0 (wav2sleep,
    wav2sleep-eog, sleepppgnet-replica, ``jones-ecg*``) raise
    :class:`ModelRemovedError` unless a plugin provides them.

    Otherwise the 4rooms/physioex behaviour applies: the model class and
    constructor kwargs are read from the ``config.json`` stored in the HF
    repo (e.g. ``"seqsleepnet-huy"``).

    Args:
        name: Model identifier — ``"<plugin>/<model>"``, a model name of an
            installed plugin, or a sub-folder in the HF repo.
        device: Device to load the model onto (default ``"cpu"``).
        verbose: If True, print model info (plugins: also reference, license,
            source, card and input spec).
        repo_id: Override the HF repo for the 4rooms-style load.

    Returns:
        The pretrained ``nn.Module`` in eval mode on *device*.

    Example::

        from physioex.models import load_from_pretrained

        model = load_from_pretrained("seqsleepnet-huy", verbose=True)
    """
    if repo_id is None:
        hit = registry.resolve(name)
        if hit is not None:
            return _load_plugin_entry(hit[0], hit[1], device, verbose)
    if name in REMOVED_THIRD_PARTY and repo_id is None:
        raise ModelRemovedError(
            f"{name!r} was removed from physioex in 2.2.0 (last served by physioex 2.1.0). "
            f"Install a package that registers it as a physioex.models plugin, as shown in "
            f"the tutorial {TUTORIAL_URL}, or pin physioex==2.1.0."
        )

    from huggingface_hub import hf_hub_download

    repo = repo_id or HF_REPO_ID

    # 1. Download and read config
    config_path = hf_hub_download(
        repo_id=repo,
        filename=f"{name}/config.json",
    )
    with open(config_path) as f:
        config = json.load(f)

    # 2. Resolve model class
    model_cls = _resolve_class(config["model_class"])

    # 3. Download weights
    weights_path = hf_hub_download(
        repo_id=repo,
        filename=f"{name}/model.pt",
    )

    # 4. Instantiate: via a factory classmethod if the config specifies one
    #    (e.g. ProtoSleepNet.from_sleep_transformer), else plain constructor.
    if "factory" in config:
        model = getattr(model_cls, config["factory"])(
            **config.get("factory_kwargs", {})
        )
    else:
        model = model_cls(**config.get("model_kwargs", {}))
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device).eval()

    # 5. Verbose: print model info and stored metrics
    if verbose:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"Model:     {name}")
        print(f"Class:     {config['model_class']}")
        print(f"Params:    {n_params:,}")
        if "reference" in config:
            print(f"Reference: {config['reference']}")
        if "training" in config:
            t = config["training"]
            print(
                f"Trained on: {t.get('dataset', '?')}, "
                f"channels={t.get('channels', '?')}, "
                f"L={t.get('sequence_length', '?')}, "
                f"epochs={t.get('max_epochs', '?')}"
            )

        # Download and display per-dataset metrics
        try:
            metrics_path = hf_hub_download(
                repo_id=repo,
                filename=f"{name}/metrics.json",
            )
            with open(metrics_path) as f:
                metrics = json.load(f)

            # Detect format: per-dataset dict or flat (legacy)
            first_val = next(iter(metrics.values()), None)
            if isinstance(first_val, dict):
                # Per-dataset format
                print("\n" + "\n".join(_format_dataset_metrics(metrics)))
            else:
                # Legacy flat format
                print(
                    f"\nAccuracy: {metrics.get('accuracy', 0):.4f}, "
                    f"F1: {metrics.get('f1_score', 0):.4f}, "
                    f"Kappa: {metrics.get('cohen_kappa', 0):.4f}"
                )
        except Exception as exc:
            # metrics.json is optional; note the reason at debug level.
            logger.debug("No metrics.json for %s (%s)", name, exc)

    return model
