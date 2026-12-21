"""v1 -> v2 converter (``physioex/data/cache_v2/convert.py``) on a synthetic v1 tree."""

import json
import math

import numpy as np
import pytest

from physioex.data.cache_v2 import load_index, validate_index
from physioex.data.cache_v2.convert import (
    V1_PIPE_HASH,
    convert_dataset,
    dtype_census,
    npy_header,
    pipe_clip,
    report_path,
    window_check,
)
from physioex.data.cache_v2.writer import readonly_v1_cache, verify_manifest
from physioex.data.cleaning.night import CLEAN_CHANNELS
from physioex.data.steps.normalize import clean_pipelines
from tests.test_cache_v2_writer import SYN, SynDataset

EP = 30.0
# sid -> stored NIGHT window_s (None: no NIGHT meta). "a": non-epoch-aligned, within one epoch of the
# recomputed [300, 6000]; "b": far from the recomputed [300, 5700] -> window_stale. "f": arrays zeroed
# with another window (outside rows not constant); "g": chin resolved but no EMG_ENV array, empty
# ``outputs`` (as most WSC NIGHT metas).
STORED = {
    "a": [305.5, 5990.25],
    "b": [1000.0, 5000.0],
    "c": [0.0, 4500.0],
    "d": [300.0, 5700.0],
    "e": None,
    "f": [1200.0, 4200.0],
    "g": [300.0, 5700.0],
}
EXTRA = {
    "d": (190, 190, 100.0, True),
    "e": (190, 190, 100.0, True),
    "f": (190, 190, 100.0, True),
    "g": (190, 190, 100.0, True),
}
RESOLVED = {"eeg": "C4-M1", "eog": "E1", "chin": "Chin1", "leg_l": None, "leg_r": None}
OUTSIDE = np.float16(-0.375)  # what RobustScale maps the cleaner's zeros to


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


def _tag(ds):
    return ds.night_cleaner.spec().split(":")[1]


def _v1_array(rng, sid, n_sig, fs):
    """Random bits inside the stored window, one constant outside (rows entirely outside it)."""
    x = _rand_f16(rng, (n_sig, int(fs * EP)))
    if sid != "f":
        w = STORED[sid]
        lo, hi = int(np.floor(w[0] / EP)), int(np.ceil(w[1] / EP))
        x[:lo] = OUTSIDE
        x[hi:] = OUTSIDE
    return x


def _write_channel(ds, sid, req, x, dtype="float16"):
    tag = _tag(ds)
    p = ds.cache.signal_path(ds.cache_name, sid, f"{req}_{tag}", V1_PIPE_HASH)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, x.astype(np.float32) if dtype == "float32" else x)
    fs = x.shape[1] / EP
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


def _fake_v1(ds, tmp_path):
    """Write NIGHT metas and 702cb909 channel arrays + metas the way v1 lays them out."""
    tag = _tag(ds)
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
                    "outputs": {} if sid == "g" else outs,
                    "level": "poor",
                    "cleaner": f"NightCleaner:{tag}",
                    "diagnostics": {"window_s": STORED[sid], "resolved": RESOLVED},
                }
            )
        )
        for req, fs in outs.items():
            if sid == "g" and req == "EMG_ENV_clean":
                continue
            x = _v1_array(rng, sid, n_sig, fs)
            if sid == "a" and req == "EMG_ENV_clean":
                x[199] = np.float16(
                    20.0
                )  # last kept row saturated at the clip: still valid
            dtype = "float32" if (sid == "d" and req == "EMG_clean") else "float16"
            _write_channel(ds, sid, req, x, dtype)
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

    # rebuild-needed subjects keep their canonical place as excluded "rebuild:<reason>"
    assert [s["id"] for s in idx["subjects"]] == list(SYN)
    assert rep["rebuild_reasons"] == {
        "d": "dtype=float32:EMG",
        "e": "no_night_meta",
        "f": "window:EEG:outside_not_constant:row39",
        "g": "missing:EMG_ENV",
    }
    for sid, why in rep["rebuild_reasons"].items():
        assert by[sid]["excluded"] == f"rebuild:{why}"
    assert rep["n_rebuild_needed"] == 4 and rep["n_converted"] == 2
    assert rep["v1_meta_dtypes"]["EMG"] == {"float16": 5, "float32": 1}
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
    assert rep["window_stale"] == ["b", "f"]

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


def test_append_fills_rebuild_entry_in_place(tmp_path, syn):
    ds, arrays = syn
    root, _ = convert_dataset(ds, tmp_path / "v2")
    first = load_index(root)
    # the v1 EMG of "d" is rebuilt as float16: an append fills its excluded entry, nothing else moves
    x = _v1_array(np.random.default_rng(1), "d", SYN["d"][1], 100.0)
    _write_channel(ds, "d", "EMG_clean", x)
    root2, rep = convert_dataset(ds, tmp_path / "v2", append=True)
    assert root2 == root
    idx = load_index(root)
    validate_index(idx, root)
    assert verify_manifest(root) == []
    assert [s["id"] for s in idx["subjects"]] == list(SYN)
    old = {s["id"]: s for s in first["subjects"]}
    by = {s["id"]: s for s in idx["subjects"]}
    for sid in ("a", "b", "c", "e", "f", "g"):
        assert by[sid] == old[sid]
    d = by["d"]
    assert (
        d["excluded"] is None and d["channels"]["EMG"]["file"] == "EMG@100.f16.001.npy"
    )
    lo, n = d["window"]["rec_first_epoch"], d["window"]["n_epochs"]
    ce = d["channels"]["EMG"]
    got = np.load(root / ce["file"], mmap_mode="r")[ce["offset"] : ce["offset"] + n]
    np.testing.assert_array_equal(got.view(np.uint16), x[lo : lo + n].view(np.uint16))
    assert sorted(rep["rebuild_reasons"]) == ["e", "f", "g"]


def test_cardioresp_hook_failure_keeps_brain_channels(tmp_path, syn):
    ds, arrays = syn

    def bad_hook(dataset, spec, absent=None, clip=None, scale=True):
        raise RuntimeError("boom")

    root, rep = convert_dataset(
        ds,
        tmp_path / "v2",
        cardio=True,
        cardio_hook=bad_hook,
        cardio_fs=lambda d, s: {"ECG": 200.0, "THX": 25.0},
    )
    by = {s["id"]: s for s in load_index(root)["subjects"]}
    for sid in ("a", "b"):
        e = by[sid]
        assert e["excluded"] is None
        assert e["absent"] == {
            "ECG": "failed:RuntimeError: boom",
            "THX": "failed:RuntimeError: boom",
        }
        assert {"EEG", "EOG", "EMG", "EMG_ENV"} <= set(e["channels"])
    assert rep["n_failed"] == 0


def test_census_and_npy_header(tmp_path, syn):
    ds, _ = syn
    d = ds.cache.dataset_root(ds.cache_name)
    c = dtype_census(d)
    assert c["EMG"] == {"float16": 5, "float32": 1} and c["EEG"] == {"float16": 6}
    # manifest-driven census lists the same files
    rows = [f"f\t{p.relative_to(d)}\t0\t0" for p in d.rglob("signal.meta.json")]
    (tmp_path / "m.tsv").write_text("\n".join(rows) + "\n")
    assert dtype_census(d, tmp_path / "m.tsv") == c
    p = next(d.rglob(f"EEG_clean_*/{V1_PIPE_HASH}/signal.npy"))
    shape, dt = npy_header(p)
    assert dt == np.float16 and shape == np.load(p, mmap_mode="r").shape


def test_window_check_rule():
    x = np.random.default_rng(3).normal(size=(10, 30)).astype(np.float16)
    x[:2] = np.float16(-0.5)
    x[8:] = np.float16(-0.5)
    w = (60.0, 240.0)  # rows 2..7 kept, rows 1 and 8 fully outside
    assert window_check(x, w, 2, 8, 30.0) is None
    y = x.copy()
    y[1, 3] = 1.0
    assert window_check(y, w, 2, 8, 30.0) == "outside_not_constant:row1"
    y = x.copy()
    y[8:] = np.float16(-0.25)
    assert window_check(y, w, 2, 8, 30.0) == "outside_values_differ"
    y = x.copy()
    y[7] = np.float16(-0.5)  # zero-filled inside the window
    assert window_check(y, w, 2, 8, 30.0, clip=20.0) == "inside_constant:row7"
    y[7] = np.float16(20.0)  # saturated at the clip
    assert window_check(y, w, 2, 8, 30.0) == "inside_constant:row7"
    assert window_check(y, w, 2, 8, 30.0, clip=20.0) is None
    assert pipe_clip(["NanToZero()", "RobustScale(clip=20,eps=1e-06,k=1.349)"]) == 20.0
    assert pipe_clip(["NanToZero()"]) is None


def test_convert_20s_epochs_30s_rows(tmp_path, monkeypatch):
    """MASS SS2/SS4/SS5 layout: 20-s scoring epochs, 30-s rows (Phan padding) on a 20-s stride.

    The row width is ``OUTPUT_EPOCH_SEC`` (30 s), the window arithmetic uses the 20-s stride; before
    the fix every such night was refused as ``rebuild:shape=[n, 3000]``. Row ``r`` holds scoring
    epoch ``r+1`` padded by 5 s (``range(1, n-1)`` windows, ``labels[1:-1]``): row ``r`` spans
    ``[20r+15, 20r+45]`` s, measured on all 85 v1 MASS 20-s nights. Rows that straddle the window
    edge are kept (partly flat), as the zoo loader keeps them.
    """
    import tests.test_cache_v2_writer as W
    from physioex.data.cache_v2.layout import (
        dataset_row_origin,
        dataset_row_sec,
        provenance_row_origin,
        provenance_row_sec,
    )

    monkeypatch.setattr(W, "SYN", {"b": (190, 190, 100.0, True)})

    class Syn20(SynDataset):
        OUTPUT_EPOCH_SEC = 30.0

    (tmp_path / "raw").mkdir()
    ds = Syn20(
        root=str(tmp_path / "raw"),
        channels=list(CLEAN_CHANNELS),
        pipelines=clean_pipelines(),
        sequence_length=1,
        cache_dir=str(tmp_path / "v1"),
        cache_enabled=True,
        epoch_length_sec=20.0,
    )
    assert float(ds.epoch_length_sec) == 20.0 and dataset_row_sec(ds) == 30.0
    assert dataset_row_origin(ds) == 20.0
    tag = _tag(ds)
    w = [400.0, 3000.0]  # rows 18 (spans 375-405 s) .. 149 (spans 2995-3025 s)
    night = ds.cache.signal_meta_path(ds.DATASET_NAME, "b", f"NIGHT_{tag}", "night")
    night.parent.mkdir(parents=True)
    outs = {
        "EEG_clean": 100.0,
        "EOG_clean": 100.0,
        "EMG_clean": 100.0,
        "EMG_ENV_clean": 10.0,
    }
    night.write_text(
        json.dumps(
            {
                "outputs": outs,
                "level": "poor",
                "cleaner": f"NightCleaner:{tag}",
                "diagnostics": {"window_s": w, "resolved": RESOLVED},
            }
        )
    )
    rng = np.random.default_rng(1)
    arrays = {}
    for req, fs in outs.items():
        x = _rand_f16(rng, (190, int(fs * 30)))  # 30-s rows
        x[:18] = OUTSIDE
        x[150:] = OUTSIDE
        k = int(fs)
        x[18, : 25 * k] = OUTSIDE  # 375-400 s outside the window
        x[19, : 5 * k] = OUTSIDE
        x[149, 5 * k :] = OUTSIDE  # 3000-3025 s
        _write_channel(ds, "b", req, x)
        arrays[req.replace("_clean", "")] = x
    # cardio hook: 1-D full-night ECG (192 scoring epochs of 20 s) cut into the padded rows
    ecg = np.random.default_rng(7).normal(size=192 * 20 * 200).astype(np.float32)

    def fake_hook(dataset, spec, absent=None, clip=None, scale=True):  # T3 signature
        return {"ECG": (ecg, 200.0)}

    with readonly_v1_cache():
        root, rep = convert_dataset(
            ds,
            tmp_path / "v2",
            n_workers=1,
            cardio=True,
            cardio_hook=fake_hook,
            cardio_fs=lambda dataset, spec: {"ECG": 200.0},
        )
    assert rep["n_converted"] == 1 and rep["n_rebuild_needed"] == 0, rep[
        "rebuild_reasons"
    ]
    assert rep["n_failed"] == 0, rep["failed"]
    idx = load_index(root)
    validate_index(idx, root)
    assert (
        idx["provenance"]["epoch_sec"] == 20.0 and idx["provenance"]["row_sec"] == 30.0
    )
    ce = idx["subjects"][0]["channels"]["ECG"]
    got = np.load(root / ce["file"], mmap_mode="r")[ce["offset"] : ce["offset"] + 132]
    # row r spans [20r+15, 20r+45] s: rows 18..149
    want = np.stack(
        [ecg[(20 * r + 15) * 200 : (20 * r + 45) * 200] for r in range(18, 150)]
    )
    np.testing.assert_array_equal(
        got.view(np.uint16), want.astype(np.float16).view(np.uint16)
    )
    assert provenance_row_sec(idx["provenance"]) == 30.0
    assert idx["provenance"]["row_origin_sec"] == 20.0
    e = idx["subjects"][0]
    assert (e["window"]["rec_first_epoch"], e["window"]["n_epochs"]) == (18, 132)
    for ch, ce in e["channels"].items():
        if ch == "ECG":
            continue
        got = np.load(root / ce["file"], mmap_mode="r")[
            ce["offset"] : ce["offset"] + 132
        ]
        assert got.shape[1] == arrays[ch].shape[1]
        np.testing.assert_array_equal(
            got.view(np.uint16), arrays[ch][18:150].view(np.uint16)
        )
    # a 30-s dataset keeps no row_sec / row_origin_sec key (existing indexes unchanged)
    assert provenance_row_sec({"epoch_sec": 30.0}) == 30.0
    assert provenance_row_origin({"epoch_sec": 30.0}) == 0.0


def test_rows_from_1d():
    from physioex.data.cache_v2.layout import rows_from_1d

    x = np.arange(100 * 95, dtype=np.float32)  # 95 s at 100 Hz
    np.testing.assert_array_equal(
        rows_from_1d(x, 100.0, 30.0), x[:9000].reshape(3, 3000)
    )
    r = rows_from_1d(x, 100.0, 20.0, 30.0, 20.0)  # rows span [15+20r, 45+20r] s
    assert r.shape == (3, 3000)  # 15-45, 35-65, 55-85 (75-105 does not fit)
    np.testing.assert_array_equal(r[1], x[3500:6500])
    fs = 256.0163850486431  # MASS native ECG rate: starts rounded to the nearest sample
    y = np.arange(int(fs * 95), dtype=np.float32)
    r = rows_from_1d(y, fs, 20.0, 30.0, 20.0)
    sps = int(round(fs * 30))
    assert r.shape == (3, sps)
    np.testing.assert_array_equal(
        r[2], y[int(round(55 * fs)) : int(round(55 * fs)) + sps]
    )


def test_window_rows_rule():
    """§5.1 row range: plain rows reduce to floor/ceil; padded 20-s rows match the v1 MASS layout."""
    from physioex.data.cache_v2.layout import window_rows

    rng = np.random.default_rng(0)
    for w0, w1 in rng.uniform(0, 40000, (500, 2)):
        w0, w1 = sorted((round(w0, 1), round(w1, 1)))
        assert window_rows((w0, w1), 30.0) == (math.floor(w0 / 30), math.ceil(w1 / 30))
        # padded rule written out with origin 0 / no pad agrees with floor/ceil off the grid too
        lo, hi = window_rows((w0, w1), 20.0, 30.0, 20.0)
        assert (
            20 * lo + 45 > w0 >= 20 * (lo - 1) + 45
            and 20 * (hi - 1) + 15 < w1 <= 20 * hi + 15
        )
    # v1 MASS SS4 01-04-0001: window [2040, 33900] -> first/last non-constant rows 100 / 1694
    assert window_rows((2040.0, 33900.0), 20.0, 30.0, 20.0) == (100, 1695)


def test_events_shift_ignores_row_origin():
    """Cache-only event onsets follow v1: shifted by ``rec_first_epoch * epoch_sec`` only."""
    from physioex.data.cache_v2.reader import CacheV2

    c = CacheV2.__new__(CacheV2)
    c.provenance, c.epoch_sec = {"epoch_sec": 20.0, "row_origin_sec": 20.0}, 20.0
    c.entry = lambda s: {"window": {"rec_first_epoch": 18}}
    c.events_original = lambda s: [{"onset_sec": 400.0, "duration_sec": 1.0}]
    assert c.events("x")[0]["onset_sec"] == 400.0 - 18 * 20


def test_cardio_hook_real_t3_signature(tmp_path, syn):
    """The shipped hook is ``cardioresp_clean_outputs(dataset, spec, requests=None, clip=None)``: no
    ``absent`` keyword, absent channels come back as ``ChannelSignal(None, fs, absent=...)``.
    Before the fix every night lost its cardio channels as ``failed:TypeError``."""
    from physioex.data.cache_v2.writer import ChannelSignal

    ds, _arrays = syn
    seen = {}

    def t3_hook(dataset, spec, requests=None, clip=None):
        sid = spec.subject_id
        seen[sid] = dataset._night_window(spec)
        x = (
            np.random.default_rng(len(sid))
            .normal(size=SYN[sid][1] * 200 * 30)
            .astype(np.float32)
        )
        return {
            "ECG": ChannelSignal(x, 200.0),
            "THX": ChannelSignal(None, 25.0, absent="flat_frac=0.63"),
        }

    with readonly_v1_cache():
        root, rep = convert_dataset(
            ds,
            tmp_path / "v2",
            cardio=True,
            cardio_hook=t3_hook,
            cardio_fs=lambda d, s: {"ECG": 200.0, "THX": 25.0},
        )
    assert seen["a"] == tuple(STORED["a"])
    by = {s["id"]: s for s in load_index(root)["subjects"]}
    for sid in ("a", "b"):
        assert "ECG" in by[sid]["channels"], by[sid].get("absent")
        assert by[sid]["absent"] == {"THX": "flat_frac=0.63"}


def test_envelope_chin_needs_no_emg(tmp_path, syn):
    """Sleep-EDF: chin already an envelope -> the cleaner writes EMG_ENV only (note 'envelope at
    ... Hz, not cleaned'); the converter must not ask for an EMG array."""
    from physioex.data.cache_v2.convert import read_v1_subject

    ds, _arrays = syn
    tag = _tag(ds)
    p = ds.cache.signal_meta_path(ds.DATASET_NAME, "b", f"NIGHT_{tag}", "night")
    meta = json.loads(p.read_text())
    emg = ds.cache.signal_path(ds.cache_name, "b", f"EMG_clean_{tag}", V1_PIPE_HASH)
    for f in emg.parent.iterdir():
        f.unlink()
    meta["outputs"] = {}
    assert read_v1_subject(ds, "b", tag, EP).rebuild == "missing:EMG"
    meta["diagnostics"]["chin"] = {"note": "envelope at 1.0 Hz, not cleaned"}
    p.write_text(json.dumps(meta))
    v = read_v1_subject(ds, "b", tag, EP)
    assert v.rebuild is None and "EMG" not in v.channels and "EMG_ENV" in v.channels


def test_call_cardio_hook_with_shipped_hook(tmp_path):
    """``call_cardio_hook`` with the real ``cardioresp_clean_outputs`` (no fake): it runs with the
    stored window, returns the four channels as ``ChannelSignal``, and a missing raw channel is
    left out rather than failing the call."""
    from physioex.data.cache_v2.convert import call_cardio_hook
    from physioex.data.cache_v2.writer import ChannelSignal
    from physioex.data.cleaning.cardioresp import cardioresp_clean_outputs
    from tests.test_cache_v2_writer import SynCardioDataset, SynDataset

    (tmp_path / "raw").mkdir()
    kw = dict(
        root=str(tmp_path / "raw"),
        channels=list(CLEAN_CHANNELS),
        pipelines=clean_pipelines(),
        sequence_length=1,
        cache_dir=str(tmp_path / "v1"),
        cache_enabled=False,
    )
    ds = SynCardioDataset(**kw)
    spec = ds._subjects[0]
    window = (1500.0, 4800.0)
    out, absent = call_cardio_hook(cardioresp_clean_outputs, ds, spec, window)
    assert set(out) == {"ECG", "PPG", "THX", "ABD"} and absent == {}
    for ch, s in out.items():
        assert isinstance(s, ChannelSignal) and s.data is not None and s.fs == 100.0
        x = np.asarray(s.data)
        # zero (one constant after RobustScale) outside the stored window, signal inside
        assert np.unique(x[: int(1400 * s.fs)]).size == 1
        assert np.unique(x[int(4900 * s.fs) :]).size == 1
        assert np.std(x[int(2000 * s.fs) : int(4000 * s.fs)]) > 0
    # plain SynDataset: no cardio preference resolves, so nothing comes back and nothing fails
    out2, absent2 = call_cardio_hook(
        cardioresp_clean_outputs, SynDataset(**kw), spec, window
    )
    assert out2 == {} and absent2 == {}


def test_cache_only_trim_matches_whole_night_trim():
    """Runtime ``trim_excess_wake`` in cache-only mode equals v1's whole-night trim sliced to the
    window, also when sleep lies before the window (Sleep-EDF lights-off: SC4342F0 and 6 more).
    """
    from types import SimpleNamespace

    from physioex.data.base import BasePhysioDataset as B
    from physioex.data.cache_v2 import cache_only as co

    rng = np.random.default_rng(3)
    for _ in range(300):
        n = int(rng.integers(200, 900))
        full = np.zeros(n, dtype=np.int16)
        a, b = sorted(rng.integers(0, n, 2))
        full[a : b + 1] = rng.integers(0, 5, b - a + 1)
        if rng.random() < 0.5:  # isolated sleep far from the main block
            full[int(rng.integers(0, n))] = 2
        full[rng.random(n) < 0.02] = -1
        if not (full > 0).any():
            continue
        lo, hi = sorted(int(x) for x in rng.integers(0, n, 2))
        if hi - lo < 2:
            continue
        nz = np.flatnonzero(full > 0)
        entry = {
            "window": {"rec_first_epoch": lo},
            "nonwake_span": [int(nz[0]), int(nz[-1])],
        }
        ds = SimpleNamespace(
            _v2=SimpleNamespace(entry=lambda s, e=entry: e),
            _trim_excess_wake=B._trim_excess_wake,
        )
        got = co.trim_excess_wake(ds, SimpleNamespace(subject_id="x"), full[lo:hi])
        np.testing.assert_array_equal(got, B._trim_excess_wake(full)[lo:hi])


def test_staged_convert_matches_single(tmp_path, syn):
    from physioex.data.cache_v2 import stage
    from tests.test_cache_v2_writer import _profile_bytes

    ds, arrays = syn
    with readonly_v1_cache():
        a, rep_a = convert_dataset(ds, tmp_path / "a")
        b, rep_b = convert_dataset(ds, tmp_path / "b", n_parts=2)
    assert rep_b is None and not (b / "index.json").exists()
    assert stage.main(["work", "--root", str(b), "--part", "1"]) == 0
    assert stage.main(["work", "--root", str(b), "--part", "0", "--workers", "2"]) == 0
    assert stage.main(["finalize", "--root", str(b)]) == 0
    assert _profile_bytes(a) == _profile_bytes(b)
    rep = json.loads(
        (tmp_path / "b" / b.parent.name / "clean.convert_report.json").read_text()
    )
    for k in (
        "n_listed",
        "n_converted",
        "n_rebuild_needed",
        "n_failed",
        "channel_groups",
    ):
        assert rep[k] == rep_a[k]


def test_convert_stamps_flat_rule_and_channel_spec(tmp_path, syn):
    """A converted index carries the same C4 provenance as a build: flat_rule and channel_spec
    (single-process and staged write), and reindex agrees with it."""
    from physioex.data.cache_v2 import stage
    from physioex.data.cache_v2.reindex import reindex
    from physioex.data.cache_v2.writer import FLAT_RULE

    ds, arrays = syn
    with readonly_v1_cache():
        a, rep_a = convert_dataset(ds, tmp_path / "a")
        b, _ = convert_dataset(ds, tmp_path / "b", n_parts=2)
    for k in (0, 1):
        assert stage.main(["work", "--root", str(b), "--part", str(k)]) == 0
    assert stage.main(["finalize", "--root", str(b)]) == 0
    assert rep_a["channel_spec_error"] is None
    for root in (a, b):
        prov = load_index(root)["provenance"]
        assert prov["flat_rule"] == FLAT_RULE
        spec = prov["channel_spec"]
        stored = {
            c for s in load_index(root)["subjects"] for c in (s.get("channels") or {})
        }
        assert stored and stored <= set(spec)
        assert verify_manifest(root) == []
        assert (
            reindex(root, dataset_class=type(ds)) == spec
        )  # idempotent, nothing rewritten
    assert (
        load_index(a)["provenance"]["channel_spec"]
        == load_index(b)["provenance"]["channel_spec"]
    )
