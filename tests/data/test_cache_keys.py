"""Cache keys shared by dataset variants: the cleaned night, and empty event lists (cache v2 spec §5.6, §8)."""

import json

import pytest

from physioex.data.cleaning.night import NightCleaner
from tests.data.test_clean_channels import (
    STAGES,
    CleanFake,
    make,  # noqa: F401  (pytest fixture)
)
from tests.factories.edf import (
    FakeEDFDataset,
    write_fake_annotations_edf,
    write_fake_edf,
)

SID = "sub01"
CHANS = ["EEG_clean", "EOG_clean"]


class WearAlias(CleanFake):
    """Downstream alias (``*_wear`` / ``*_wearwin``): own signal folder through the property only."""

    @property
    def cache_name(self) -> str:
        return f"{self.DATASET_NAME}_wear"


class SiteVariant(CleanFake):
    """In-repo variant (HSP site/cohort filters): shared ``CACHE_NAME``, own instance ``DATASET_NAME``."""

    CACHE_NAME = CleanFake.DATASET_NAME

    def __init__(self, *args, **kwargs):
        self.DATASET_NAME = f"{CleanFake.DATASET_NAME}_site"
        super().__init__(*args, **kwargs)


class OtherLabels(SiteVariant):
    """Variant on other annotations: shares the night for now (known issue, see ``clean_night_cache_name``)."""

    LABELS_CACHE_NAME = f"{CleanFake.DATASET_NAME}_caisr"


def _night_meta(ds, name):
    tag = ds.night_cleaner.spec().split(":")[1]
    return ds.cache.signal_meta_path(name, SID, f"NIGHT_{tag}", "night")


def _forbid_cleaning(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError(
            "the night was cleaned again instead of read from the cache"
        )

    monkeypatch.setattr(NightCleaner, "clean", boom)


def test_plain_dataset_key_unchanged(make):
    """Existing v1 NIGHT paths resolve exactly as before for a plain dataset."""
    ds = make(CleanFake, CHANS)
    assert ds.clean_night_cache_name == ds.DATASET_NAME == ds.cache_name
    ds.get_clean_diagnostics(SID)
    assert _night_meta(ds, CleanFake.DATASET_NAME).exists()


@pytest.mark.parametrize("alias", [WearAlias, SiteVariant])
def test_alias_reads_the_shared_clean_night(make, monkeypatch, alias):
    base = make(CleanFake, CHANS)
    diag = base.get_clean_diagnostics(SID)
    assert _night_meta(base, CleanFake.DATASET_NAME).exists()

    _forbid_cleaning(monkeypatch)
    ds = make(alias, CHANS)
    assert ds.cache_name != ds.DATASET_NAME
    assert ds.clean_night_cache_name == CleanFake.DATASET_NAME
    assert ds.get_clean_diagnostics(SID)["window_s"] == diag["window_s"]
    for name in {ds.DATASET_NAME, ds.cache_name} - {CleanFake.DATASET_NAME}:
        assert not _night_meta(ds, name).exists()
    # the signals of the alias still come out, from the shared night
    assert len(ds) == len(STAGES) and ds[0]["signals"]


def test_other_annotations_share_the_night_for_now(make, monkeypatch):
    """Not split yet: the processed clean channels are still keyed by ``cache_name``."""
    make(CleanFake, CHANS).get_clean_diagnostics(SID)
    _forbid_cleaning(monkeypatch)
    ds = make(OtherLabels, CHANS)
    assert ds.clean_night_cache_name == CleanFake.DATASET_NAME
    ds.get_clean_diagnostics(SID)
    assert not _night_meta(ds, OtherLabels.LABELS_CACHE_NAME).exists()


# ---------------------------------------------------------------------------
# empty event lists
# ---------------------------------------------------------------------------


class NoEvents(FakeEDFDataset):
    DATASET_NAME = "fake_no_events"
    calls = 0

    def _read_subject_events(self, spec):
        type(self).calls += 1
        return []


def test_empty_events_are_cached(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    write_fake_edf(data / f"{SID}.edf", duration_sec=300)
    write_fake_annotations_edf(data / f"{SID}_sleepscoring.edf", ["W"] * 10)

    def build():
        return NoEvents(
            root=str(data),
            subject_id=SID,
            channels=["EEG"],
            pipelines="raw",
            sequence_length=1,
            cache_dir=str(tmp_path / "cache"),
        )

    NoEvents.calls = 0
    ds = build()
    assert ds.get_subject_events(SID) == []
    assert NoEvents.calls == 1
    path = ds.cache.events_path(ds.labels_cache_name, SID)
    assert path.exists() and json.loads(path.read_text()) == []

    # a new instance (empty memo) reads the empty list back, it does not parse the raw again
    again = build()
    assert again.get_subject_events(SID) == []
    _ = again[0]
    assert NoEvents.calls == 1
