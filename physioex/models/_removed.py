"""Names removed from ``physioex.models`` in 2.2.0: the foundation-model encoders.

The encoders (CBraMod, BENDR, LaBraM, BIOT, SleepFM, TF-C, REVE, S-JEPA, NeuroLM) and their
helpers moved to the model package ``physioex_zoo`` (``physioex_zoo.foundation``), which loads
their weights from the original sources. physioex never imports the zoo: the old names only
raise :class:`~physioex.models.pretrained.ModelRemovedError` with a pointer to the new home.

Two access paths are covered:

* ``from physioex.models import CBraModEncoder`` (module ``__getattr__`` of ``physioex.models``);
* ``import physioex.models.cbramod`` (a meta-path finder installed by ``physioex.models``).
"""

from __future__ import annotations

import sys
from typing import Optional

from physioex.models._deprecation import ZOO_URL
from physioex.models.pretrained import ModelRemovedError

ZOO_FM_URL = f"{ZOO_URL}/foundation.html"

#: Encoder module stem -> class name, as in physioex 2.1 and in ``physioex_zoo.foundation``.
REMOVED_FM_ENCODERS = {
    "cbramod": "CBraModEncoder",
    "bendr": "BENDREncoder",
    "labram": "LaBraMEncoder",
    "biot": "BIOTEncoder",
    "sleepfm": "SleepFMEncoder",
    "tfc": "TFCEncoder",
    "reve": "REVEEncoder",
    "sjepa": "SJEEncoder",
    "neurolm": "NeuroLMEncoder",
}

#: ``physioex.models`` attribute -> new home.
REMOVED_FM_CLASSES = {
    "FoundationEncoder": "physioex_zoo.foundation.FoundationEncoder",
    **{cls: f"physioex_zoo.foundation.{cls}" for cls in REMOVED_FM_ENCODERS.values()},
}

#: ``physioex.models.<module>`` -> new home.
REMOVED_FM_MODULES = {
    **{m: f"physioex_zoo.foundation.{m}" for m in REMOVED_FM_ENCODERS},
    "foundation_base": "physioex_zoo.foundation.base",
    "foundation_channel_mapping": "physioex_zoo.foundation.channel_mapping",
    "foundation_checkpoints": "physioex_zoo.foundation.checkpoints",
    "foundation_preproc": "physioex_zoo.foundation.preproc",
    # Not an encoder: the per-dataset EEG derivation table is cache-v2 data, it stays in physioex.
    "foundation_datasets": "physioex.data.cache_v2.profiles.eeg_multi_channels",
}


def removed_message(old: str, new: str) -> str:
    if new.startswith("physioex."):
        return f"{old} was removed in physioex 2.2.0; use {new} (same names)."
    return (
        f"{old} was removed from physioex in 2.2.0: the foundation-model encoders live in the "
        f"model package physioex_zoo (pip install physioex-zoo), as {new}; see {ZOO_FM_URL}. "
        f"Or pin physioex==2.1.0."
    )


def class_removed(name: str) -> Optional[ModelRemovedError]:
    new = REMOVED_FM_CLASSES.get(name)
    if new is None:
        return None
    return ModelRemovedError(removed_message(f"physioex.models.{name}", new))


class _RemovedModuleFinder:
    """Meta-path finder that turns imports of removed ``physioex.models`` modules into errors."""

    PREFIX = "physioex.models."

    def find_spec(self, fullname, path=None, target=None):  # noqa: ARG002
        if not fullname.startswith(self.PREFIX):
            return None
        stem = fullname[len(self.PREFIX) :]
        new = REMOVED_FM_MODULES.get(stem)
        if new is None:
            return None
        raise ModelRemovedError(removed_message(fullname, new))


def install_finder() -> None:
    if not any(isinstance(f, _RemovedModuleFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _RemovedModuleFinder())
