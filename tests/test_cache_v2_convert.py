"""v1 -> v2 converter (``physioex/data/cache_v2/convert.py``) on a synthetic v1 tree."""

import json

import numpy as np
import pytest

from physioex.data.cache_v2 import load_index, validate_index
from physioex.data.cache_v2.convert import (
    V1_PIPE_HASH,
    convert_dataset,
    dtype_census,
    npy_header,
    report_path,
)
from physioex.data.cache_v2.writer import readonly_v1_cache, verify_manifest
from physioex.data.cleaning.night import CLEAN_CHANNELS
from physioex.data.steps.normalize import clean_pipelines
from tests.test_cache_v2_writer import SYN, SynDataset

EP = 30.0
# sid -> stored NIGHT window_s (None: no NIGHT meta). "a": non-epoch-aligned, within one epoch of the
# recomputed [300, 6000]; "b": far from the recomputed [300, 5700] -> window_stale.
STORED = {
    "a": [305.5, 5990.25],
    "b": [1000.0, 5000.0],
    "c": [0.0, 4500.0],
    "d": [300.0, 6600.0],
    "e": None,
}
EXTRA = {"d": (190, 190, 100.0, True), "e": (190, 190, 100.0, True)}


def _ds(tmp_path):
    (tmp_path / "raw").mkdir(exist_ok=True)
    return SynDataset(
        root=str(tmp_path / "raw"),
        channels=list(CLEAN_CHANNELS),
        pipelines=clean_pipelines(),
        sequence_length=1,
        cache_dir=str(tmp_path / "v1"),
        cache_enabled=True,
    )


def _rand_f16(rng, shape):
    """Random bit patterns viewed as float16: NaN payloads, infinities, -0.0, subnormals."""
    return rng.integers(0, 1 << 16, size=shape, dtype=np.uint16).view(np.float16)


def _fake_v1(ds, tmp_path):
    """Write NIGHT metas and 702cb909 channel arrays + metas the way v1 lays them out."""
    tag = ds.night_cleaner.spec().split(":")[1]
    rng = np.random.default_rng(0)
    arrays = {}
    for sid, (_, n_sig, chin_fs, _) in SYN.items():
        if STORED[sid] is None:
            continue
        outs = {
            "EEG_clean": 100.0,
            "EOG_clean": 100.0,
            "EMG_clean": chin_fs,
            "EMG_ENV_clean": 10.0,
        }
        night = ds.cache.signal_meta_path(ds.DATASET_NAME, sid, f"NIGHT_{tag}", "night")
        night.parent.mkdir(parents=True)
        night.write_text(
            json.dumps(
                {
                    "outputs": outs,
                    "level": "poor",
                    "cleaner": f"NightCleaner:{tag}",
                    "diagnostics": {"window_s": STORED[sid]},
                }
            )
        )
        for req, fs in outs.items():
            dtype = "float32" if (sid == "d" and req == "EMG_clean") else "float16"
            x = _rand_f16(rng, (n_sig, int(fs * EP)))
            if dtype == "float32":
                x = x.astype(np.float32)
            p = ds.cache.signal_path(ds.cache_name, sid, f"{req}_{tag}", V1_PIPE_HASH)
            p.parent.mkdir(parents=True)
            np.save(p, x)
            (p.parent / "signal.meta.json").write_text(
                json.dumps(
                    {
                        "channel_physical": repr(f"{req}_{tag}"),
                        "pipeline_hash": V1_PIPE_HASH,
                        "pipeline_spec": list(clean_pipelines()[req].spec()),
                        "fs_in": fs,
                        "fs_out": fs,
                        "shape": list(x.shape),
                        "dtype": dtype,
                        "schema_version": "v1",
                    }
                )
            )
            arrays[(sid, req.replace("_clean", ""))] = x
    return arrays


def _v1_files(tmp_path):
    return {
        p: p.stat().st_mtime_ns for p in (tmp_path / "v1").rglob("*") if p.is_file()
    }


@pytest.fixture
def syn(tmp_path, monkeypatch):
    for k, v in EXTRA.items():
        monkeypatch.setitem(SYN, k, v)
    ds = _ds(tmp_path)
    arrays = _fake_v1(ds, tmp_path)
    return ds, arrays


def test_convert_byte_copy_window_stale_rebuild(tmp_path, syn):
    ds, arrays = syn
    before = _v1_files(tmp_path)
    with readonly_v1_cache():
        root, rep = convert_dataset(ds, tmp_path / "v2", n_workers=2)
    assert _v1_files(tmp_path) == before  # v1 untouched, nothing added
    idx = load_index(root)
    validate_index(idx, root)
    assert verify_manifest(root) == []
    assert idx["provenance"]["source"] == "converted-v1"
    assert idx["provenance"]["pipe_hash"] == V1_PIPE_HASH
    by = {s["id"]: s for s in idx["subjects"]}

    # rebuild-needed subjects are left out of the index, listed in the report
    assert set(by) == {"a", "b", "c"}
    assert rep["rebuild_reasons"] == {"d": "dtype=float32:EMG", "e": "no_night_meta"}
    assert rep["v1_meta_dtypes"]["EMG"] == {"float16": 3, "float32": 1}
    assert by["c"]["excluded"] == "no_sleep"

    # stored window, not the recomputed one; extra signal epoch of "a" clipped to the labels
    wa, wb = by["a"]["window"], by["b"]["window"]
    assert wa["window_s"] == STORED["a"] and (
        wa["rec_first_epoch"],
        wa["n_epochs"],
    ) == (10, 190)
    assert wb["window_s"] == STORED["b"] and (
        wb["rec_first_epoch"],
        wb["n_epochs"],
    ) == (33, 134)
    assert "window_stale" not in by["a"] and by["b"]["window_stale"] is True
    assert rep["window_stale"] == ["b"]

    # mixed EMG rate -> two groups; EMG_ENV keeps 10 Hz
    assert by["a"]["channels"]["EMG"]["file"] == "EMG@200.f16.npy"
    assert by["b"]["channels"]["EMG"]["file"] == "EMG@100.f16.npy"
    assert rep["channel_groups"] == {
        "EEG@100": 2,
        "EMG@100": 1,
        "EMG@200": 1,
        "EMG_ENV@10": 2,
        "EOG@100": 2,
    }

    # bytes inside the window identical (uint16 views), every channel of every kept night
    lab = np.load(root / "labels.i8.npy")
    for sid in ("a", "b"):
        e = by[sid]
        lo, n = e["window"]["rec_first_epoch"], e["window"]["n_epochs"]
        for ch, ce in e["channels"].items():
            got = np.load(root / ce["file"], mmap_mode="r")[
                ce["offset"] : ce["offset"] + n
            ]
            want = arrays[(sid, ch)][lo : lo + n]
            assert got.dtype == np.float16
            np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))
        # labels = current revision sliced to the stored window
        full = np.asarray(ds._load_or_compute_labels(ds._spec_for(sid)))
        np.testing.assert_array_equal(
            lab[e["labels"]["offset"] : e["labels"]["offset"] + n], full[lo : lo + n]
        )
    assert np.isnan(arrays[("a", "EEG")]).any()  # the fixture does carry NaN payloads

    # report next to the profile folder, not inside it
    rp = report_path(tmp_path / "v2", idx["dataset"])
    assert rp.exists() and rp.parent == root.parent
    assert json.loads(rp.read_text())["n_converted"] == 2


def test_composite_cardioresp_uses_stored_window(tmp_path, syn):
    ds, arrays = syn
    seen = {}
    full = {}

    def fake_hook(dataset, spec, absent=None, clip=None, scale=True):  # T3 signature
        sid = spec.subject_id
        seen[sid] = dataset._night_window(spec)
        n = SYN[sid][1]
        x = np.random.default_rng(len(sid)).normal(size=n * 200 * 30).astype(np.float32)
        full[sid] = x
        absent["THX"] = "flat_frac=0.63"
        return {"ECG": (x, 200.0)}

    def fake_fs(dataset, spec):
        return {"ECG": 200.0, "THX": 25.0}

    with readonly_v1_cache():
        root, rep = convert_dataset(
            ds, tmp_path / "v2", cardio=True, cardio_hook=fake_hook, cardio_fs=fake_fs
        )
    assert seen["b"] == tuple(STORED["b"]) and seen["a"] == tuple(STORED["a"])
    idx = load_index(root)
    validate_index(idx, root)
    by = {s["id"]: s for s in idx["subjects"]}
    for sid in ("a", "b"):
        e = by[sid]
        assert e["absent"] == {"THX": "flat_frac=0.63"} and "THX" not in e["channels"]
        lo, n = e["window"]["rec_first_epoch"], e["window"]["n_epochs"]
        ce = e["channels"]["ECG"]
        got = np.load(root / ce["file"], mmap_mode="r")[ce["offset"] : ce["offset"] + n]
        want = full[sid].reshape(-1, 6000).astype(np.float16)[lo : lo + n]
        np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))
        # brain channels still byte copies in the same write
        ee = e["channels"]["EEG"]
        got = np.load(root / ee["file"], mmap_mode="r")[ee["offset"] : ee["offset"] + n]
        np.testing.assert_array_equal(
            got.view(np.uint16), arrays[(sid, "EEG")][lo : lo + n].view(np.uint16)
        )
    assert rep["channel_groups"]["ECG@200"] == 2 and rep["absent"] == {"THX": 2}
    assert rep["fewer_channels_than_common"] == {}


def test_census_and_npy_header(tmp_path, syn):
    ds, _ = syn
    d = ds.cache.dataset_root(ds.cache_name)
    c = dtype_census(d)
    assert c["EMG"] == {"float16": 3, "float32": 1} and c["EEG"] == {"float16": 4}
    # manifest-driven census lists the same files
    rows = [f"f\t{p.relative_to(d)}\t0\t0" for p in d.rglob("signal.meta.json")]
    (tmp_path / "m.tsv").write_text("\n".join(rows) + "\n")
    assert dtype_census(d, tmp_path / "m.tsv") == c
    p = next(d.rglob(f"EEG_clean_*/{V1_PIPE_HASH}/signal.npy"))
    shape, dt = npy_header(p)
    assert dt == np.float16 and shape == np.load(p, mmap_mode="r").shape
