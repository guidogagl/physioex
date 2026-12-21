"""The foundation-model encoders left physioex in 2.2.0 (now in physioex_zoo.foundation).

Their old names must fail loudly with ModelRemovedError and a pointer, never silently.
"""

import importlib
import sys

import pytest

import physioex.models as m
from physioex.models import ModelRemovedError
from physioex.models._removed import (
    REMOVED_FM_CLASSES,
    REMOVED_FM_MODULES,
    ZOO_FM_URL,
)

ENCODERS = [
    "CBraModEncoder",
    "BENDREncoder",
    "LaBraMEncoder",
    "BIOTEncoder",
    "SleepFMEncoder",
    "TFCEncoder",
    "REVEEncoder",
    "SJEEncoder",
    "NeuroLMEncoder",
    "FoundationEncoder",
]
MODULES = [
    "cbramod",
    "bendr",
    "labram",
    "biot",
    "sleepfm",
    "tfc",
    "reve",
    "sjepa",
    "neurolm",
    "foundation_base",
    "foundation_channel_mapping",
    "foundation_checkpoints",
    "foundation_preproc",
    "foundation_datasets",
]


def test_tables_cover_every_removed_name():
    assert sorted(REMOVED_FM_CLASSES) == sorted(ENCODERS)
    assert sorted(REMOVED_FM_MODULES) == sorted(MODULES)


@pytest.mark.parametrize("name", ENCODERS)
def test_from_import_raises_with_zoo_pointer(name):
    with pytest.raises(ModelRemovedError) as exc:
        exec(f"from physioex.models import {name}", {})
    msg = str(exc.value)
    assert f"physioex_zoo.foundation.{name}" in msg
    assert ZOO_FM_URL in msg and "2.2.0" in msg


@pytest.mark.parametrize("name", ENCODERS)
def test_attribute_access_raises(name):
    with pytest.raises(ModelRemovedError):
        getattr(m, name)


@pytest.mark.parametrize("stem", MODULES)
def test_module_import_raises(stem):
    full = f"physioex.models.{stem}"
    sys.modules.pop(full, None)
    with pytest.raises(ModelRemovedError) as exc:
        importlib.import_module(full)
    assert REMOVED_FM_MODULES[stem] in str(exc.value)


def test_dataset_table_points_back_into_physioex():
    with pytest.raises(ModelRemovedError) as exc:
        importlib.import_module("physioex.models.foundation_datasets")
    assert "physioex.data.cache_v2.profiles.eeg_multi_channels" in str(exc.value)
    assert "physioex_zoo" not in str(exc.value)


def test_unknown_attribute_is_still_attribute_error():
    with pytest.raises(AttributeError):
        m.NoSuchThing  # noqa: B018
    assert not hasattr(m, "NoSuchThing")


def test_kept_modules_still_import():
    for stem in ("tinysleepnet", "seqsleepnet", "embed", "pretrained", "checkpoint"):
        importlib.import_module(f"physioex.models.{stem}")


def test_physioex_never_imports_the_zoo():
    assert not any(
        k == "physioex_zoo" or k.startswith("physioex_zoo.") for k in sys.modules
    )
