"""Cache v2 ``eeg_multi`` profile (§4.2): every EEG derivation at native rate, rows of ``clean``."""

import numpy as np
import pytest

from physioex.data.cache_v2 import load_night, open_cache, plan_dataset, write_dataset
from physioex.data.cache_v2.api import resample_night
from physioex.data.cache_v2.index import IndexSchemaError, load_index, validate_index
from physioex.data.cache_v2.layout import is_stored_channel, profile_dir, shard_name
from physioex.data.cache_v2.profiles.eeg_multi import (
    FS_CAP,
    EegMultiError,
    derivation_name,
    plan_eeg_multi,
    size_report,
    stored_fs,
)
from physioex.data.cache_v2.writer import readonly_v1_cache
from physioex.data.steps.normalize import clean_pipelines
from tests.test_cache_v2_writer import SYN, SynDataset, _syn


class SynMulti(SynDataset):
    """Same recordings and key as ``SynDataset``; EEG derivations at 250 Hz, one at 512 Hz."""

    def _fs(self, sid, lab):
        if lab == "C3-M2" and sid == "a":
            return 512.0
        if lab in ("C4-M1", "C3-M2"):
            return 250.0
        return super()._fs(sid, lab)


def _multi(tmp_path):
    return SynMulti(
        root=str(tmp_path / "raw"),
        channels=["C4-M1", "C3-M2"],
        sequence_length=1,
        cache_dir=str(tmp_path / "v1"),
        cache_enabled=False,
    )


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("em")
    with readonly_v1_cache():
        clean_root = write_dataset(plan_dataset(_syn(tmp)), tmp / "v2")
        ds = _multi(tmp)
        plan = plan_eeg_multi(ds, v2_root=tmp / "v2")
        root = write_dataset(plan, tmp / "v2")
    return tmp, ds, plan, clean_root, root


@pytest.mark.parametrize(
    "physical,cmap,expected",
    [
        ("EEG C4-M1", None, ("C4-M1", "C4", "M1")),
        ("F4-M1", {"F4-M1": "F4"}, ("F4-M1", "F4", "M1")),
        ("C3__M2", {"C3__M2": "C3"}, ("C3-M2", "C3", "M2")),
        (("C3", "A2"), None, ("C3-A2", "C3", "A2")),
        ("EEG Fpz-Cz", {"EEG Fpz-Cz": "Fpz"}, ("Fpz-Cz", "Fpz", "Cz")),
        ("EEG C3-CLE", {"EEG C3-CLE": "C3"}, ("C3-CLE", "C3", "CLE")),
        ("EEG C3-LER", {"EEG C3-LER": "C3"}, ("C3-LER", "C3", "LER")),
        ("Cz", None, ("Cz", "Cz", None)),
    ],
)
def test_derivation_names(physical, cmap, expected):
    name, elec, ref, _ = derivation_name(physical, cmap)
    assert (name, elec, ref) == expected
    assert is_stored_channel(name, "eeg_multi") and not is_stored_channel(name, "clean")


def test_fs_cap_rule():
    assert stored_fs(512.0) == FS_CAP == 256.0
    assert stored_fs(1023.5) == 256.0 and stored_fs(256.016) == 256.0
    assert stored_fs(256.0) == 256.0 and stored_fs(200.0) == 200.0


def test_rows_labels_ids_equal_clean(built):
    tmp, ds, plan, clean_root, root = built
    validate_index(load_index(root), root)
    clean = open_cache("syn_v2", "clean", tmp / "v2")
    multi = open_cache("syn_v2", "eeg_multi", tmp / "v2")
    ci, mi = load_index(clean_root), load_index(root)
    assert [(s["id"], s["excluded"]) for s in ci["subjects"]] == [
        (s["id"], s["excluded"]) for s in mi["subjects"]
    ]
    assert mi["splits"] == ci["splits"] and mi["n_folds"] == ci["n_folds"]
    assert multi.subjects == clean.subjects and len(multi.subjects) == 2
    for sid in multi.subjects:
        assert multi.window(sid) == clean.window(sid)
        np.testing.assert_array_equal(multi.labels(sid), clean.labels(sid))


def test_names_fs_cap_and_signal(built):
    tmp, ds, plan, clean_root, root = built
    multi = open_cache("syn_v2", "eeg_multi", tmp / "v2")
    assert multi.channels() == ["C3-M2", "C4-M1"]
    spec = {s.subject_id: s for s in ds._subjects}
    for sid in multi.subjects:
        w = multi.window(sid)
        lo, n = w["rec_first_epoch"], w["n_epochs"]
        for ch in ("C4-M1", "C3-M2"):
            x, fs = multi.signal(sid, ch)
            native = 512.0 if (sid, ch) == ("a", "C3-M2") else 250.0
            assert fs == min(native, FS_CAP)
            assert x.dtype == np.float16 and x.shape == (n, int(round(30 * fs)))
            rc = next(r for r in ds._resolved[sid] if r.physical == ch)
            raw, fs_raw = ds._read_subject_channel(spec[sid], rc)
            assert fs_raw == native
            ref = np.asarray(raw, dtype=np.float32)
            if fs != native:
                ref = resample_night(ref, native, fs)
            sps = int(round(30 * fs))
            ref = ref[lo * sps : (lo + n) * sps].reshape(n, sps)
            bound = np.abs(ref).max() * 2.0**-11
            assert np.abs(x.astype(np.float32) - ref).max() <= bound
            # pairing: the other derivation is a different signal
            other = "C3-M2" if ch == "C4-M1" else "C4-M1"
            y, fs_y = multi.signal(sid, other)
            if fs_y == fs:
                assert np.abs(y.astype(np.float32) - ref).max() > 10 * bound
    e = {s["id"]: s for s in load_index(root)["subjects"]}["a"]
    assert e["eeg_multi"]["C3-M2"]["fs_native"] == 512.0
    assert e["eeg_multi"]["C4-M1"]["reference"] == "M1"
    x, fs = load_night("syn_v2", "a", "C3-M2", profile="eeg_multi", root=tmp / "v2")
    assert fs == 256.0


def test_provenance_and_channel_spec(built):
    tmp, ds, plan, clean_root, root = built
    prov = load_index(root)["provenance"]
    cprov = load_index(clean_root)["provenance"]
    assert prov["profile_spec"].startswith("em1:")
    assert prov["eeg_multi"]["fs_cap"] == 256.0 and prov["eeg_multi"]["units"] == "uV"
    cs = prov["channel_spec"]
    assert set(cs) == {"C4-M1", "C3-M2", "labels"}
    assert all(v.startswith("cs1:") for v in cs.values())
    assert cs["C4-M1"] != cs["C3-M2"]
    assert cs["labels"] == cprov["channel_spec"]["labels"]
    assert (
        prov["cleaner_spec"] is None
        and prov["clean_ref"]["cleaner_spec"] == cprov["cleaner_spec"]
    )
    multi = open_cache("syn_v2", "eeg_multi", tmp / "v2")
    assert multi.channel_spec == cs


def test_size_report_matches_plan(built):
    _, _, plan, _, _ = built
    r = size_report(plan)
    assert r["nights"] == 2 and r["excluded"] == 1
    assert r["channels"] == ["C3-M2", "C4-M1"] and r["fs"] == [250.0, 256.0]
    expected = sum(
        s.n_epochs * (1 + sum(int(round(30 * f)) * 2 for f in s.channels.values()))
        for s in plan.kept
    )
    assert r["estimate_bytes"] == expected


def test_needs_clean_profile(tmp_path):
    (tmp_path / "raw").mkdir()
    with readonly_v1_cache():
        ds = _multi(tmp_path)
        with pytest.raises(EegMultiError, match="no clean profile"):
            plan_eeg_multi(ds, v2_root=tmp_path / "v2")


def test_clean_index_still_rejects_derivation_names(built):
    tmp, _, _, clean_root, _ = built
    idx = dict(load_index(clean_root))
    idx["subjects"] = [dict(s) for s in idx["subjects"]]
    kept = next(s for s in idx["subjects"] if not s["excluded"])
    kept["channels"] = dict(kept["channels"])
    fs = kept["channels"]["EEG"]["fs"]
    kept["channels"]["C4-M1"] = dict(
        kept["channels"]["EEG"], file=shard_name("C4-M1", fs)
    )
    with pytest.raises(IndexSchemaError, match="unknown channel 'C4-M1'"):
        validate_index(idx)
    idx["profile"] = "eeg_multi"  # the same entry is a valid name in eeg_multi
    with pytest.raises(IndexSchemaError, match="channel_spec|unknown channel 'EEG'"):
        validate_index(idx)
    assert (
        not profile_dir(tmp / "v2", "syn_v2", "clean")
        .joinpath("C4-M1@250.f16.npy")
        .exists()
    )
    assert set(SYN) == {"a", "b", "c"}
    assert clean_pipelines()  # the clean recipe is untouched by the profile


def test_refuses_empty_dataset(tmp_path, monkeypatch):
    (tmp_path / "raw").mkdir()
    monkeypatch.setattr(SynMulti, "_list_subjects", lambda self: [])
    with readonly_v1_cache():
        ds = _multi(tmp_path)
        with pytest.raises(EegMultiError, match="no subjects"):
            plan_eeg_multi(ds, v2_root=tmp_path / "v2")
