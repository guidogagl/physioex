"""Cache keys shared by dataset variants: the cleaned night (cache v2 spec §5.6, §8)."""

import pytest

from physioex.data.cleaning.night import NightCleaner
from tests.data.test_clean_channels import (
    STAGES,
    CleanFake,
    make,
)  # noqa: F401  (fixture)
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
    """Variant on other annotations: the night window may differ, so the night is not shared."""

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


def test_other_annotations_get_their_own_night(make):
    make(CleanFake, CHANS).get_clean_diagnostics(SID)
    ds = make(OtherLabels, CHANS)
    assert ds.clean_night_cache_name == OtherLabels.LABELS_CACHE_NAME
    ds.get_clean_diagnostics(SID)
    assert _night_meta(ds, OtherLabels.LABELS_CACHE_NAME).exists()
