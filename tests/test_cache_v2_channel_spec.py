"""C4: per-channel recipe ``channel_spec`` in the v2 index, the reindex CLI and the
compatibility check of a model config against a cache."""

import dataclasses
import json

import pytest

from physioex.data.cache_v2 import plan_dataset, write_dataset
from physioex.data.cache_v2.channel_spec import compute_channel_spec
from physioex.data.cache_v2.index import atomic_write_text
from physioex.data.cache_v2.reindex import ReindexError, main, reindex
from physioex.data.cache_v2.writer import _read_manifest, _sha256, verify_manifest
from physioex.models.checkpoint import (
    CacheCompatError,
    CacheNotIndexedError,
    ModelConfig,
    check_cache_compat,
)
from physioex.models.protocol import InputSpec
from tests.test_cache_v2_writer import _syn


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cs")
    ds = _syn(tmp)
    root = write_dataset(plan_dataset(ds), tmp / "v2", n_workers=1)
    return ds, root


def _strip(root):
    """Turn a 2.2 index into a pre-2.2 one (no channel_spec), MANIFEST kept consistent."""
    idx = json.loads((root / "index.json").read_text())
    spec = idx["provenance"].pop("channel_spec")
    atomic_write_text(root / "index.json", json.dumps(idx, indent=1))
    man = _read_manifest(root)
    man["index.json"] = _sha256(root / "index.json")
    atomic_write_text(
        root / "MANIFEST.sha256", "".join(f"{h}  {n}\n" for n, h in sorted(man.items()))
    )
    return spec


def _bytes(root):
    return {
        p.name: p.read_bytes()
        for p in root.iterdir()
        if p.name not in ("index.json", "MANIFEST.sha256")
    }


def test_writer_stores_channel_spec(built):
    _ds, root = built
    spec = json.loads((root / "index.json").read_text())["provenance"]["channel_spec"]
    assert {"EEG", "EOG", "EMG", "labels"} <= set(spec)
    assert all(v.startswith("cs1:") and len(v) == 20 for v in spec.values())
    assert verify_manifest(root) == []


def test_reindex_round_trip_keeps_shards(built, tmp_path):
    import shutil

    ds, src = built
    root = tmp_path / "clean"
    shutil.copytree(src, root)
    written = _strip(root)
    before = _bytes(root)
    spec = reindex(root, cleaner=ds.night_cleaner)
    assert _bytes(root) == before  # shards, labels, events byte-identical
    assert verify_manifest(root) == []
    assert {k: written[k] for k in spec} == spec  # same hashes as the writer
    assert reindex(root, cleaner=ds.night_cleaner) == spec  # idempotent


def test_reindex_cli_and_refusals(built, tmp_path):
    import shutil

    ds, src = built
    root = tmp_path / "clean"
    shutil.copytree(src, root)
    _strip(root)
    other = dataclasses.replace(ds.night_cleaner, version=99)
    with pytest.raises(ReindexError, match="cleaner"):
        reindex(root, cleaner=other)
    # the CLI finds the cleaner through the dataset class
    assert (
        main(
            [
                "--root",
                str(root),
                "--dataset-class",
                "tests.test_cache_v2_writer:SynDataset",
            ]
        )
        == 0
    )
    assert "channel_spec" in json.loads((root / "index.json").read_text())["provenance"]
    assert verify_manifest(root) == []


def test_brain_spec_ignores_montage_and_other_channels():
    prov = {
        "epoch_sec": 30.0,
        "dtype": "float16",
        "night_margin_sec": 1800.0,
        "labels_revision": 3,
        "pipe_spec": ["NanToZero()", "RobustScale(clip=20,eps=1e-06,k=1.349)"],
    }
    params = {"version": 3, "fs": 100.0}
    a = compute_channel_spec("hmc", ["EEG", "LEG_L"], prov, cleaner_params=params)
    b = compute_channel_spec("shhs", ["EEG"], prov, cleaner_params=params)
    assert a["EEG"] == b["EEG"]  # dataset (montage) does not enter the channel recipe
    assert a["labels"] != b["labels"]  # labels revision is per dataset
    c = compute_channel_spec(
        "hmc", ["EEG"], prov, cleaner_params={**params, "fs": 128.0}
    )
    assert c["EEG"] != a["EEG"]


def _cfg(root_spec, channels=("EEG", "EOG")):
    return ModelConfig(
        model_class="pkg.mod:Net",
        model_kwargs={"a": 1},
        input_spec=InputSpec(
            channels=channels, fs={c: 100.0 for c in channels}, seq_len=21
        ),
        cache_spec={c: root_spec[c] for c in channels if c in root_spec},
        hf_revision="abc123",
        extra={"kappa": 0.8},
    )


def test_model_config_json_roundtrip(tmp_path):
    cfg = _cfg({"EEG": "cs1:x", "EOG": "cs1:y"})
    p = cfg.save(tmp_path / "config.json")
    assert ModelConfig.load(p) == cfg
    with pytest.raises(ValueError):
        ModelConfig.from_dict({"model_class": "a:b"})
    with pytest.raises(ValueError):
        ModelConfig(model_class="no_colon")


def test_check_cache_compat(built, tmp_path):
    import shutil

    from physioex.data.cache_v2.reader import CacheV2

    _ds, root = built
    idx = json.loads((root / "index.json").read_text())
    spec = idx["provenance"]["channel_spec"]
    cfg = _cfg(spec)
    check_cache_compat(cfg, root)
    check_cache_compat(cfg, idx)
    cache = CacheV2(idx["dataset"], root=root.parent.parent)
    assert cache.channel_spec == spec
    check_cache_compat(cfg, cache)
    # a mismatch on a channel the model does not read is ignored
    check_cache_compat(
        cfg, {"provenance": {"channel_spec": {**spec, "EMG": "cs1:other"}}}
    )
    # a mismatch on an input channel is refused
    with pytest.raises(CacheCompatError, match="EEG"):
        check_cache_compat(
            cfg, {"provenance": {"channel_spec": {**spec, "EEG": "cs1:other"}}}
        )
    # a list of accepted recipes
    cfg2 = dataclasses.replace(
        cfg, cache_spec={**cfg.cache_spec, "EEG": ["cs1:other", spec["EEG"]]}
    )
    check_cache_compat(cfg2, root)
    # channel missing from the cache
    cfg3 = _cfg({**spec, "ECG": "cs1:e"}, channels=("EEG", "ECG"))
    with pytest.raises(CacheCompatError, match="ECG: the cache does not store"):
        check_cache_compat(cfg3, root)
    # a pre-2.2 index: the error names the reindex command
    old = tmp_path / "clean"
    shutil.copytree(root, old)
    _strip(old)
    with pytest.raises(
        CacheNotIndexedError, match="physioex.data.cache_v2.reindex --root"
    ):
        check_cache_compat(cfg, old)


def test_append_merges_channel_spec(tmp_path):
    from tests.test_cache_v2_writer import NIGHTS, FakeSource, _fake_plan

    src = FakeSource(NIGHTS)
    p1 = _fake_plan(NIGHTS, ids=["s1", "wake1"])
    p1.provenance["channel_spec"] = {"EEG": "cs1:a", "EMG": "cs1:m", "labels": "cs1:l"}
    root = write_dataset(p1, tmp_path, src, n_workers=1)
    p2 = _fake_plan(NIGHTS, ids=["s1", "wake1", "s2"])
    p2.provenance["channel_spec"] = {"EEG": "cs1:a", "ECG": "cs1:e", "labels": "cs1:l"}
    write_dataset(p2, tmp_path, src, n_workers=1, append=True)
    spec = json.loads((root / "index.json").read_text())["provenance"]["channel_spec"]
    assert spec == {"EEG": "cs1:a", "EMG": "cs1:m", "ECG": "cs1:e", "labels": "cs1:l"}
    assert verify_manifest(root) == []


def test_merge_on_append_pre22_index():
    from physioex.data.cache_v2.channel_spec import merge_on_append

    old = {"provenance": {}, "subjects": [{"channels": {"EEG": {}, "EMG": {}}}]}
    assert (
        merge_on_append(old, {"EEG": "x", "labels": "l"}) is None
    )  # partial: left out
    assert merge_on_append(old, {"EEG": "x", "EMG": "y", "labels": "l"}) == {
        "EEG": "x",
        "EMG": "y",
        "labels": "l",
    }
    assert merge_on_append(old, None) is None


def test_find_night_cleaner_sees_every_clean_montage_attribute():
    """A per-visit montage (``CLEAN_MONTAGE_VISIT2``, assigned to the instance) is found too."""
    from physioex.data.cache_v2.reindex import find_night_cleaner
    from physioex.data.cleaning.night import NightCleaner
    from physioex.data.datasets.hmc import HMCDataset

    base = HMCDataset.CLEAN_MONTAGE
    other = dataclasses.replace(base, mains=60.0 if base.mains != 60.0 else 50.0)

    class _Visits:
        CLEAN_MONTAGE = base
        CLEAN_MONTAGE_VISIT2 = other

    index = {"dataset": "x", "provenance": {"cleaner_spec": NightCleaner(other).spec()}}
    assert NightCleaner(other).spec() != NightCleaner(base).spec()
    assert find_night_cleaner(index, _Visits).spec() == NightCleaner(other).spec()
    index["provenance"]["cleaner_spec"] = "NightCleaner:000000000000"
    with pytest.raises(ReindexError):
        find_night_cleaner(index, _Visits)


def test_reindex_accepts_hashes_of_channels_without_data(built, tmp_path):
    """The writer hashes every requested channel; one that no subject stores or declares absent
    (not recorded at a site) cannot be recomputed and must not count as a conflict."""
    import shutil

    ds, src = built
    root = tmp_path / "clean"
    shutil.copytree(src, root)
    idx = json.loads((root / "index.json").read_text())
    cs = idx["provenance"]["channel_spec"]
    assert "PPG" not in cs
    cs["PPG"] = "cs1:0123456789abcdef"  # no entry stores or declares PPG
    atomic_write_text(root / "index.json", json.dumps(idx))
    text = (root / "index.json").read_text()
    assert reindex(root, cleaner=ds.night_cleaner) == cs
    assert (root / "index.json").read_text() == text  # left as written
    # a different hash on a channel with data is still a conflict
    cs["EEG"] = "cs1:0000000000000000"
    atomic_write_text(root / "index.json", json.dumps(idx))
    with pytest.raises(ReindexError, match="different channel_spec"):
        reindex(root, cleaner=ds.night_cleaner)
