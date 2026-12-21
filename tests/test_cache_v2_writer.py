"""Cache v2 writer (docs/CACHE_V2_SPEC.md §3-§6): layout, index, trim, scale-then-slice, append, limits."""

import json
import zlib
from pathlib import Path

import numpy as np
import pytest

from physioex.data.base import BasePhysioDataset, SubjectSpec
from physioex.data.cache_v2 import (
    ChannelSignal,
    DatasetPlan,
    LimitExceededError,
    Limits,
    SubjectSource,
    load_index,
    make_subject_plan,
    plan_dataset,
    readonly_v1_cache,
    validate_index,
    verify_manifest,
    write_dataset,
)
from physioex.data.cache_v2.index import IndexSchemaError
from physioex.data.cache_v2.layout import fs_token, parse_shard_name, shard_name
from physioex.data.cleaning import CleanMontage
from physioex.data.cleaning.night import CLEAN_CHANNELS
from physioex.data.readers.edf import EDFHeader
from physioex.data.steps.normalize import clean_pipelines

EP = 30.0


# ----------------------------------------------------------------------------------------------
# layout
# ----------------------------------------------------------------------------------------------


def test_layout_names():
    assert fs_token(100.0) == "100" and fs_token(128.5) == "128p5"
    assert shard_name("EMG", 200) == "EMG@200.f16.npy"
    assert shard_name("EMG", 200, 1) == "EMG@200.f16.001.npy"
    assert shard_name("EEG", 128.5) == "EEG@128p5.f16.npy"
    assert parse_shard_name("EMG@200.f16.001.npy") == ("EMG", 200.0, 1)
    assert parse_shard_name("EEG@128p5.f16.npy") == ("EEG", 128.5, 0)
    assert parse_shard_name("labels.i8.npy") is None
    with pytest.raises(ValueError):
        shard_name("SPO2", 1)


def test_make_subject_plan_trim():
    labels = np.array([0] * 100 + [2] * 50 + [0] * 100)
    # window from _night_window: first sleep - 1800 s .. last sleep end + 1800 s
    w = (100 * EP - 1800, 150 * EP + 1800)
    sp = make_subject_plan("a", labels, w, n_signal_epochs=251, channels={"EEG": 100.0})
    assert (sp.rec_first_epoch, sp.n_epochs) == (40, 170)  # 60 epochs either side
    # signal shorter than the window end -> clipped to the signal
    sp = make_subject_plan("a", labels, w, n_signal_epochs=180, channels={})
    assert sp.rec_end_epoch == 180
    # fractional lights markers: floor / ceil
    sp = make_subject_plan(
        "a", labels, (41.81, 7000.5), n_signal_epochs=251, channels={}
    )
    assert (sp.rec_first_epoch, sp.rec_end_epoch) == (1, 234)
    assert (
        make_subject_plan("a", np.zeros(10, int), (0, 300), 10, {}).excluded
        == "no_sleep"
    )
    assert make_subject_plan("a", labels, None, 251, {}).excluded == "no_sleep"
    assert make_subject_plan("a", np.array([]), (0, 1), 1, {}).excluded == "no_labels"


# ----------------------------------------------------------------------------------------------
# Writer with a fake source
# ----------------------------------------------------------------------------------------------


def _night(sid: str, ch: str, n: int, fs: float) -> np.ndarray:
    rng = np.random.default_rng(zlib.crc32(f"{sid}/{ch}".encode()))
    return rng.normal(size=(n, int(round(EP * fs)))).astype(np.float32)


class FakeSource(SubjectSource):
    def __init__(self, nights, events=None, short=(), flat=()):
        self.nights = nights  # sid -> (n_rec_epochs, {ch: fs})
        self.ev = events or {}
        self.short, self.flat = set(short), set(flat)

    def channel_fs(self, sid):
        return dict(self.nights[sid][1])

    def signals(self, sid):
        n, chans = self.nights[sid]
        out = {}
        for ch, fs in chans.items():
            m = n - 50 if sid in self.short else n
            x = _night(sid, ch, m, fs)
            un = np.zeros(m * int(EP * fs)) if (sid, ch) in self.flat else None
            out[ch] = ChannelSignal(x, fs, unscaled=un) if un is not None else (x, fs)
        return out

    def events(self, sid):
        return self.ev.get(sid, [])

    def events_source(self, sid):
        return sid in self.ev

    def subject_info(self, sid):
        return {"clean_level": "rich"}


def _fake_plan(nights, ids=None, profile="clean"):
    subs = []
    for sid in ids or nights:
        n, chans = nights[sid]
        labels = np.array([0] * 80 + [2] * (n - 160) + [0] * 80)
        if sid.startswith("wake"):
            labels[:] = 0
        w = (80 * EP - 1800, (n - 80) * EP + 1800)
        subs.append(
            make_subject_plan(sid, labels, w, n, chans, header={"duration_sec": n * EP})
        )
    splits = {
        str(f): {"train": list(nights)[:-1], "valid": [], "test": list(nights)[-1:]}
        for f in range(5)
    }
    prov = {
        "epoch_sec": EP,
        "dtype": "float16",
        "labels_revision": 1,
        "source": "built",
    }
    return DatasetPlan("fake", profile, subs, splits, 5, prov)


NIGHTS = {
    "s1": (300, {"EEG": 100.0, "EMG": 200.0}),
    "s2": (260, {"EEG": 100.0, "EMG": 100.0}),
    "wake1": (200, {"EEG": 100.0}),
    "s3": (240, {"EEG": 100.0, "EMG": 200.0}),
}


def test_write_layout_offsets_index(tmp_path):
    src = FakeSource(
        NIGHTS,
        events={
            "s1": [
                {
                    "type": "arousal",
                    "concept": "arousal",
                    "onset_sec": 1.0,
                    "duration_sec": 3.0,
                }
            ]
        },
    )
    plan = _fake_plan(NIGHTS)
    root = write_dataset(plan, tmp_path, src, n_workers=1)
    assert root == tmp_path / "fake" / "clean"
    files = sorted(p.name for p in root.iterdir())
    assert files == sorted(
        [
            "index.json",
            "labels.i8.npy",
            "events.jsonl",
            "MANIFEST.sha256",
            "EEG@100.f16.npy",
            "EMG@200.f16.npy",
            "EMG@100.f16.npy",
        ]
    )
    idx = load_index(root)
    validate_index(idx, root)
    ids = [s["id"] for s in idx["subjects"]]
    assert ids == list(NIGHTS)  # canonical order, excluded kept
    by = {s["id"]: s for s in idx["subjects"]}
    assert by["wake1"]["excluded"] == "no_sleep" and "channels" not in by["wake1"]
    # offsets: EMG@200 holds s1 then s3; EMG@100 only s2
    n1, n3 = by["s1"]["window"]["n_epochs"], by["s3"]["window"]["n_epochs"]
    assert by["s1"]["channels"]["EMG"] == {
        "file": "EMG@200.f16.npy",
        "offset": 0,
        "n": n1,
        "fs": 200.0,
    }
    assert by["s3"]["channels"]["EMG"]["offset"] == n1
    assert by["s2"]["channels"]["EMG"]["file"] == "EMG@100.f16.npy"
    assert by["s3"]["labels"]["offset"] == n1 + by["s2"]["window"]["n_epochs"]
    # trim: 60 epochs around sleep
    assert by["s1"]["window"]["rec_first_epoch"] == 20 and n1 == 300 - 40
    # data: float16 slice of the full night
    emg = np.load(root / "EMG@200.f16.npy", mmap_mode="r")
    want = _night("s3", "EMG", 240, 200.0).astype(np.float16)[20:220]
    np.testing.assert_array_equal(
        emg[n1 : n1 + n3].view(np.uint16), want.view(np.uint16)
    )
    lab = np.load(root / "labels.i8.npy")
    assert (
        lab.dtype == np.int8
        and lab.shape[0] == n1 + n3 + by["s2"]["window"]["n_epochs"]
    )
    # events: one line per kept subject, also empty
    lines = (root / "events.jsonl").read_text().splitlines()
    assert len(lines) == 3
    assert by["s1"]["events_line"] == 0 and '"onset_sec": 1.0' in lines[0]
    assert '"events": []' in lines[by["s2"]["events_line"]]
    assert by["s1"]["clean_level"] == "rich"
    assert by["s1"]["events_source"] is True and by["s2"]["events_source"] is False
    assert "variants" not in idx
    assert verify_manifest(root) == []
    modes = {(p.stat().st_mode & 0o777) for p in root.iterdir()}
    assert len(modes) == 1  # index/events/MANIFEST not left at mkstemp's 0600
    (root / "events.jsonl").write_text("tampered\n")
    assert verify_manifest(root) == ["events.jsonl"]


def test_parallel_write_matches_serial(tmp_path):
    a = write_dataset(
        _fake_plan(NIGHTS), tmp_path / "a", FakeSource(NIGHTS), n_workers=1
    )
    b = write_dataset(
        _fake_plan(NIGHTS), tmp_path / "b", FakeSource(NIGHTS), n_workers=3
    )
    c = write_dataset(
        _fake_plan(NIGHTS),
        tmp_path / "c",
        FakeSource(NIGHTS),
        n_workers=2,
        start_method="fork",
    )
    for f in ("EEG@100.f16.npy", "EMG@200.f16.npy", "EMG@100.f16.npy", "labels.i8.npy"):
        assert (a / f).read_bytes() == (b / f).read_bytes() == (c / f).read_bytes()


def test_failed_and_flat_subjects(tmp_path):
    src = FakeSource(NIGHTS, short={"s2"}, flat={("s3", "EMG")})
    root = write_dataset(_fake_plan(NIGHTS), tmp_path, src)
    by = {s["id"]: s for s in load_index(root)["subjects"]}
    assert by["s2"]["excluded"].startswith("failed:") and "window" not in by["s2"]
    assert (
        "EMG" not in by["s3"]["channels"] and by["s3"]["absent"]["EMG"] == "flat_night"
    )
    assert "EEG" in by["s3"]["channels"]
    assert len((root / "events.jsonl").read_text().splitlines()) == 2


def test_append_adds_shards_keeps_offsets(tmp_path):
    first = {k: NIGHTS[k] for k in ("s1", "s2")}
    root = write_dataset(_fake_plan(first), tmp_path, FakeSource(first))
    before = load_index(root)
    eeg0 = (root / "EEG@100.f16.npy").read_bytes()
    with pytest.raises(FileExistsError):
        write_dataset(_fake_plan(first), tmp_path, FakeSource(first))
    root2 = write_dataset(_fake_plan(NIGHTS), tmp_path, FakeSource(NIGHTS), append=True)
    after = load_index(root2)
    assert (root / "EEG@100.f16.npy").read_bytes() == eeg0
    assert (root / "EEG@100.f16.001.npy").exists() and (
        root / "EMG@200.f16.001.npy"
    ).exists()
    assert after["subjects"][:2] == before["subjects"]
    by = {s["id"]: s for s in after["subjects"]}
    assert [s["id"] for s in after["subjects"]] == ["s1", "s2", "wake1", "s3"]
    assert by["s3"]["channels"]["EEG"] == {
        "file": "EEG@100.f16.001.npy",
        "offset": 0,
        "n": 200,
        "fs": 100.0,
    }
    lab = np.load(root / "labels.i8.npy")
    np.testing.assert_array_equal(
        lab[by["s3"]["labels"]["offset"] :][:200],
        np.array([0] * 60 + [2] * 80 + [0] * 60),
    )
    assert len((root / "events.jsonl").read_text().splitlines()) == 3
    assert after["splits"]["0"]["test"] == ["s3"]
    validate_index(after, root)
    assert verify_manifest(root) == []
    bad = _fake_plan(NIGHTS)
    bad.provenance["labels_revision"] = 2
    with pytest.raises(ValueError, match="labels_revision"):
        write_dataset(bad, tmp_path, FakeSource(NIGHTS), append=True)


def test_variant_shares_folder(tmp_path):
    first = {k: NIGHTS[k] for k in ("s1", "s2")}
    root = write_dataset(_fake_plan(first), tmp_path, FakeSource(first))
    base_splits = load_index(root)["splits"]
    sub = {k: NIGHTS[k] for k in ("s2", "s3")}
    vp = _fake_plan(sub)
    vp.variant = "fake_site_b"
    write_dataset(vp, tmp_path, FakeSource(sub), append=True)
    idx = load_index(root)
    assert [s["id"] for s in idx["subjects"]] == ["s1", "s2", "s3"]
    assert idx["splits"] == base_splits  # default variant untouched
    assert idx["variants"]["fake_site_b"]["subjects"] == ["s2", "s3"]
    assert idx["variants"]["fake_site_b"]["splits"]["0"]["test"] == ["s3"]
    validate_index(idx, root)


def test_v2_dataset_key():
    from physioex.data.cache_v2 import v2_dataset_key

    class A:
        DATASET_NAME = "hsp_site_x"
        labels_cache_name = "hsp_challenge"

    class B:
        DATASET_NAME = "hmc"

    assert v2_dataset_key(A) == "hsp_challenge" and v2_dataset_key(B) == "hmc"


def test_worker_refuses_other_night_window(tmp_path):
    from physioex.data.cache_v2.writer import _W, _write_subject

    plan = _fake_plan(NIGHTS)

    class Mismatch(FakeSource):
        def subject_info(self, sid):
            return {"clean_level": "rich", "night_window_s": [1.0, 2.0]}

    _W.update(subjects=plan.subjects, source=Mismatch(NIGHTS), epoch_sec=EP)
    try:
        r = _write_subject((0, {}))
    finally:
        _W.clear()
    assert r["failed"].startswith("failed:ValueError: clean night zeroed with window")


def test_readonly_context_restores(tmp_path):
    from physioex.data.cache import ChannelCache

    c = ChannelCache(str(tmp_path))
    with readonly_v1_cache():
        c.save_json(tmp_path / "a.json", {"x": 1})
        c.atomic_save_array(tmp_path / "a.npy", np.zeros(3), {})
    assert not any(tmp_path.iterdir())
    with pytest.raises(RuntimeError):
        with readonly_v1_cache():
            raise RuntimeError("boom")
    c.save_json(tmp_path / "b.json", {"x": 1})
    c.atomic_save_array(tmp_path / "b.npy", np.zeros(3), {})
    assert (tmp_path / "b.json").exists() and (tmp_path / "b.npy").exists()


def test_limits_refuse_before_writing(tmp_path):
    with pytest.raises(LimitExceededError):
        write_dataset(
            _fake_plan(NIGHTS),
            tmp_path,
            FakeSource(NIGHTS),
            limits=Limits(max_bytes=1000),
        )
    with pytest.raises(LimitExceededError):
        write_dataset(
            _fake_plan(NIGHTS), tmp_path, FakeSource(NIGHTS), limits=Limits(max_files=3)
        )
    with pytest.raises(LimitExceededError):
        write_dataset(
            _fake_plan(NIGHTS),
            tmp_path,
            FakeSource(NIGHTS),
            limits=Limits(min_free_bytes=10**18),
        )
    d = tmp_path / "fake" / "clean"
    assert not d.exists() or not any(d.iterdir())


def test_validate_rejects_bad_index(tmp_path):
    root = write_dataset(_fake_plan(NIGHTS), tmp_path, FakeSource(NIGHTS))
    idx = load_index(root)
    idx["subjects"][0]["channels"]["EEG"]["file"] = "EEG@200.f16.npy"
    with pytest.raises(IndexSchemaError):
        validate_index(idx)
    idx = load_index(root)
    idx["subjects"][0]["labels"]["n"] += 1
    with pytest.raises(IndexSchemaError):
        validate_index(idx)


# ----------------------------------------------------------------------------------------------
# End to end through a synthetic BaseDataset and the real NightCleaner
# ----------------------------------------------------------------------------------------------

LABS = ["C4-M1", "C3-M2", "E1", "E2", "Chin1", "Chin2", "ECG"]
# sid -> (n_label_epochs, n_signal_epochs, chin fs, has sleep)
SYN = {
    "a": (200, 201, 200.0, True),  # signal = labels + 1 epoch, EMG 200 Hz
    "b": (190, 190, 100.0, True),  # EMG 100 Hz (mixed rate in the dataset)
    "c": (150, 150, 200.0, False),  # all wake -> excluded
}


class SynDataset(BasePhysioDataset):
    DATASET_NAME = "syn_v2"
    CHANNEL_PREFERENCES = {
        "EEG": ["C4-M1"],
        "EOG": [("E1", "E2")],
        "EMG": [("Chin1", "Chin2")],
    }
    CLEAN_MONTAGE = CleanMontage(
        eeg=["C4-M1"],
        eog=[("E1", "E2")],
        chin=[("Chin1", "Chin2")],
        ecg=["ECG"],
        extra={"C3": ["C3-M2"]},
        extra_eeg=["C3"],
    )

    def _list_subjects(self):
        return [
            SubjectSpec(subject_id=s, edf_path=Path(self.root) / f"{s}.edf")
            for s in SYN
        ]

    def _read_subject_labels(self, spec):
        n, _, _, sleep = SYN[spec.subject_id]
        lab = np.zeros(n, dtype=np.int16)
        if sleep:
            lab[70 : n - 30] = 2
            lab[90:100] = 4
        return lab

    def _fs(self, sid, lab):
        return SYN[sid][2] if lab.startswith("Chin") else 100.0

    def _read_edf_header(self, spec):
        sid = spec.subject_id
        return EDFHeader(
            available_channels=list(LABS),
            channel_fs={c: self._fs(sid, c) for c in LABS},
            channel_units={c: "uV" for c in LABS},
            patient_meta={"age": "50", "sex": "F"},
            duration_sec=SYN[sid][1] * EP,
            source_mtime=0.0,
        )

    def _read_subject_channel(self, spec, resolved):
        sid = spec.subject_id
        lab = self._read_edf_header(spec).available_channels[resolved._indices[0]]
        fs = self._fs(sid, lab)
        n = int(SYN[sid][1] * EP * fs)
        rng = np.random.default_rng(zlib.crc32(f"{sid}/{lab}".encode()))
        t = np.arange(n) / fs
        x = 20 * np.sin(2 * np.pi * 1.5 * t) + rng.normal(scale=10, size=n)
        return x.astype(np.float64), fs


def _syn(tmp_path, cache_enabled=False):
    (tmp_path / "raw").mkdir(exist_ok=True)
    return SynDataset(
        root=str(tmp_path / "raw"),
        channels=list(CLEAN_CHANNELS),
        pipelines=clean_pipelines(),
        sequence_length=1,
        cache_dir=str(tmp_path / "v1"),
        cache_enabled=cache_enabled,
    )


def test_end_to_end_dataset_source(tmp_path):
    with readonly_v1_cache():
        ds = _syn(tmp_path, cache_enabled=True)
        plan = plan_dataset(ds)
        root = write_dataset(plan, tmp_path / "v2", n_workers=2)
    # nothing written into the v1 cache
    assert not (tmp_path / "v1").exists() or not any(
        p.is_file() for p in (tmp_path / "v1").rglob("*")
    )
    idx = load_index(root)
    validate_index(idx, root)
    by = {s["id"]: s for s in idx["subjects"]}
    assert by["c"]["excluded"] == "no_sleep"
    # built path stores the whole-night non-wake span used by the cache-only excess-wake trim
    for s in idx["subjects"]:
        if not s.get("excluded"):
            assert (
                isinstance(s.get("nonwake_span"), list) and len(s["nonwake_span"]) == 2
            )
            assert s["nonwake_span"][0] <= s["nonwake_span"][1]
    assert (
        by["a"]["channels"]["EMG"]["fs"] == 200.0
        and by["b"]["channels"]["EMG"]["fs"] == 100.0
    )
    assert by["a"]["channels"]["EEG"]["fs"] == 100.0
    assert idx["n_folds"] == 5 and set(idx["splits"]) == {"0", "1", "2", "3", "4"}
    assert idx["provenance"]["pipe_hash"] == clean_pipelines()["EEG_clean"].hash()
    assert idx["provenance"]["cleaner_spec"].startswith("NightCleaner:")
    assert by["a"]["header"]["patient_meta"] == {"age": "50", "sex": "F"}
    # trim: first/last sleep 60 epochs from the bounds; extra signal epoch dropped (clip to labels)
    wa = by["a"]["window"]
    assert (
        wa["rec_first_epoch"] == 70 - 60
        and wa["rec_first_epoch"] + wa["n_epochs"] == 200
    )
    assert (
        by["b"]["window"]["rec_first_epoch"] == 10
        and by["b"]["window"]["n_epochs"] == 180
    )
    assert len((root / "events.jsonl").read_text().splitlines()) == 2
    assert verify_manifest(root) == []

    # scale-then-slice: equals the independent v1 path (full night through the pipeline), cast, sliced
    (tmp_path / "ref").mkdir()
    ref = _syn(tmp_path / "ref")
    for sid in ("a", "b"):
        spec = ref._spec_for(sid)
        lab = np.load(root / "labels.i8.npy")
        e = by[sid]
        lo, n = e["window"]["rec_first_epoch"], e["window"]["n_epochs"]
        np.testing.assert_array_equal(
            lab[e["labels"]["offset"] : e["labels"]["offset"] + n],
            np.asarray(ref._load_or_compute_labels(spec))[lo : lo + n],
        )
        for ch, ce in e["channels"].items():
            i = ref.channels.index(f"{ch}_clean")
            full = ref._load_or_compute_channel(spec, ref._resolved[sid][i])
            want = np.asarray(full, dtype=np.float32).astype(np.float16)[lo : lo + n]
            got = np.load(root / ce["file"], mmap_mode="r")[
                ce["offset"] : ce["offset"] + n
            ]
            np.testing.assert_array_equal(
                got.view(np.uint16), want.view(np.uint16), err_msg=f"{sid}/{ch}"
            )


def test_stored_night_window_is_used(tmp_path):
    """A v1 NIGHT cache fixes the window: the plan slices with its diagnostics.window_s and flags drift."""
    ds = _syn(
        tmp_path, cache_enabled=True
    )  # writes v1 headers/labels/NIGHT into tmp v1
    for sid in ("a", "b"):
        ds._clean_night(ds._spec_for(sid))
    key = ds.DATASET_NAME
    tag = ds.night_cleaner.spec().split(":")[1]
    mpath = ds.cache.signal_meta_path(key, "a", f"NIGHT_{tag}", "night")
    meta = ds.cache.load_json(mpath)
    assert tuple(meta["diagnostics"]["window_s"]) == ds._night_window(ds._spec_for("a"))
    # pretend the labels moved after the night was cleaned: shift the stored window by 5 epochs
    meta["diagnostics"]["window_s"] = [
        meta["diagnostics"]["window_s"][0] + 150,
        meta["diagnostics"]["window_s"][1],
    ]
    ds.cache.save_json(mpath, meta)
    with readonly_v1_cache():
        ds2 = _syn(tmp_path, cache_enabled=True)
        plan = plan_dataset(ds2)
    by = {s.id: s for s in plan.subjects}
    assert by["a"].window_s[0] == meta["diagnostics"]["window_s"][0]
    assert by["a"].rec_first_epoch == 15 and by["a"].extra.get("window_stale") is True
    assert "window_stale" not in by["b"].extra
    with readonly_v1_cache():
        root = write_dataset(plan, tmp_path / "v2", n_workers=1)
    e = {s["id"]: s for s in load_index(root)["subjects"]}
    assert e["a"]["window_stale"] is True and e["a"]["events_source"] is None
    assert e["a"]["window"]["rec_first_epoch"] == 15


def test_cardioresp_hook_through_writer(tmp_path):
    """Cardio channels from the real cleaning go to disk as the hook scaled them (no clip-20 re-scale),
    the flat rule ignores the zeroed stretch outside the window, and the recipe is in the provenance."""
    from physioex.data.cache_v2.writer import _cardioresp_spec
    from physioex.data.cleaning.cardioresp import CARDIORESP_CLIP, clean_cardioresp

    fs, n = 128.0, 400
    labels = np.array([0] * 150 + [2] * 100 + [0] * 150)
    w = (150 * EP - 1800, 250 * EP + 1800)  # 45 % of the recording outside the window
    t = np.arange(int(n * EP * fs)) / fs
    raw = 0.05 * np.sin(2 * np.pi * 0.3 * t)
    raw[:: int(fs)] += 5.0  # R-peak-like spikes, far above clip 20 after RobustScale
    scaled = clean_cardioresp(raw, fs, "ECG", w, mains=60.0)
    unscaled = clean_cardioresp(raw, fs, "ECG", w, mains=60.0, scale=False)
    assert np.abs(scaled).max() > 20 and np.abs(scaled).max() <= CARDIORESP_CLIP["ECG"]

    class CardioSource(FakeSource):
        def signals(self, sid):
            return {"ECG": ChannelSignal(scaled, fs, unscaled=unscaled)}

    sp = make_subject_plan(
        "c1", labels, w, n, {"ECG": fs}, header={"duration_sec": n * EP}
    )
    prov = {
        "epoch_sec": EP,
        "dtype": "float16",
        "labels_revision": 1,
        "source": "built",
        "cardioresp_spec": _cardioresp_spec(["ECG_clean"]),
    }
    splits = {str(f): {"train": [], "valid": [], "test": ["c1"]} for f in range(5)}
    plan = DatasetPlan("cardio", "clean", [sp], splits, 5, prov)
    root = write_dataset(plan, tmp_path, CardioSource({"c1": (n, {"ECG": fs})}))
    idx = load_index(root)
    sub = idx["subjects"][0]
    assert "ECG" in sub["channels"], sub.get("absent")
    assert idx["provenance"]["cardioresp_spec"]["clip"]["ECG"] == CARDIORESP_CLIP["ECG"]
    assert _cardioresp_spec(["EEG_clean"]) is None
    c = sub["channels"]["ECG"]
    arr = np.load(root / c["file"], mmap_mode="r")[c["offset"] : c["offset"] + c["n"]]
    sps = int(EP * fs)
    first = sub["window"]["rec_first_epoch"]
    expect = (
        scaled[: n * sps].reshape(n, sps)[first : first + c["n"]].astype(np.float16)
    )
    assert np.array_equal(arr.view(np.uint16), expect.view(np.uint16))
    assert np.abs(arr.astype(np.float32)).max() > 20


CARDIO_LABS = LABS + ["PPG", "THX", "ABD"]


class SynCardioDataset(SynDataset):
    """``SynDataset`` with the four cardiorespiratory raw channels (ECG already in ``LABS``)."""

    DATASET_NAME = "syn_v2_cardio"
    CHANNEL_PREFERENCES = dict(
        SynDataset.CHANNEL_PREFERENCES,
        ECG=["ECG"],
        PPG=["PPG"],
        THX=["THX"],
        ABD=["ABD"],
    )

    def _read_edf_header(self, spec):
        h = super()._read_edf_header(spec)
        return EDFHeader(
            available_channels=list(CARDIO_LABS),
            channel_fs={c: self._fs(spec.subject_id, c) for c in CARDIO_LABS},
            channel_units={c: "uV" for c in CARDIO_LABS},
            patient_meta=h.patient_meta,
            duration_sec=h.duration_sec,
            source_mtime=0.0,
        )

    def _read_subject_channel(self, spec, resolved):
        x, fs = super()._read_subject_channel(spec, resolved)
        lab = self._read_edf_header(spec).available_channels[resolved._indices[0]]
        if lab in ("THX", "ABD"):  # belts breathe (content gate, §5.5)
            t = np.arange(len(x)) / fs
            x = x + 200 * np.sin(2 * np.pi * 0.25 * t)
        return x, fs


def test_build_with_cardioresp_dataset_source(tmp_path):
    """Built from raw with ECG / PPG / THX / ABD requests (``build --with-cardioresp``): the cardio
    rows are the T3 hook's full-night output, cast to float16 and sliced to the planned window."""
    from physioex.data.cache_v2.writer import cardioresp_clean_outputs

    (tmp_path / "raw").mkdir()
    brain = list(CLEAN_CHANNELS)
    with readonly_v1_cache():
        ds = SynCardioDataset(
            root=str(tmp_path / "raw"),
            channels=brain,
            pipelines=clean_pipelines(),
            sequence_length=1,
            cache_dir=str(tmp_path / "v1"),
            cache_enabled=False,
        )
        reqs = brain + ["ECG_clean", "PPG_clean", "THX_clean", "ABD_clean"]
        plan = plan_dataset(ds, channels=reqs)
        root = write_dataset(plan, tmp_path / "v2", n_workers=1)
    idx = load_index(root)
    validate_index(idx, root)
    assert idx["provenance"]["cardioresp_spec"] is not None
    specs = {s.subject_id: s for s in ds._subjects}
    for sub in idx["subjects"]:
        if sub["excluded"]:
            continue
        assert {"ECG", "PPG", "THX", "ABD"} <= set(sub["channels"]), sub.get("absent")
        full = cardioresp_clean_outputs(
            ds, specs[sub["id"]], ["ECG", "PPG", "THX", "ABD"]
        )
        first = sub["window"]["rec_first_epoch"]
        for ch in ("ECG", "PPG", "THX", "ABD"):
            c = sub["channels"][ch]
            assert c["fs"] == 100.0
            arr = np.load(root / c["file"], mmap_mode="r")[
                c["offset"] : c["offset"] + c["n"]
            ]
            sps = int(EP * c["fs"])
            x = np.asarray(full[ch].data)
            expect = x[: (len(x) // sps) * sps].reshape(-1, sps)[first : first + c["n"]]
            assert np.array_equal(
                arr.view(np.uint16), expect.astype(np.float16).view(np.uint16)
            )


def _profile_bytes(root):
    """All profile files; index without created/updated times, MANIFEST without the index line."""
    out = {}
    for p in sorted(root.iterdir()):
        if not p.is_file():
            continue
        if p.name == "index.json":
            idx = json.loads(p.read_text())
            idx.pop("created_utc", None)
            idx.pop("updated_utc", None)
            out[p.name] = json.dumps(idx, sort_keys=True).encode()
        elif p.name == "MANIFEST.sha256":
            out[p.name] = b"".join(
                ln + b"\n"
                for ln in p.read_bytes().splitlines()
                if b"index.json" not in ln
            )
        else:
            out[p.name] = p.read_bytes()
    return out


def test_staged_write_matches_single(tmp_path):
    from physioex.data.cache_v2.writer import (
        STAGE_DIR,
        finalize_dataset,
        prepare_dataset,
        work_dataset,
    )

    a = write_dataset(_fake_plan(NIGHTS), tmp_path / "a", FakeSource(NIGHTS))
    b = prepare_dataset(
        _fake_plan(NIGHTS), tmp_path / "b", FakeSource(NIGHTS), n_parts=3
    )
    assert not (b / "index.json").exists()
    from physioex.data.cache_v2.writer import _stage_state, part_tasks

    tasks = _stage_state(b)["tasks"]
    sizes = [len(part_tasks(tasks, k, 3)) for k in range(3)]
    assert sum(sizes) == len(tasks) and max(sizes) < len(tasks)
    # each part writes its own slice only
    assert work_dataset(b, 2, n_workers=2) == sizes[2]
    assert work_dataset(b, 0) == sizes[0]
    with pytest.raises(RuntimeError, match=r"parts \[1\]"):
        finalize_dataset(b)
    work_dataset(b, 1)
    work_dataset(b, 1)  # a rerun of a part overwrites its own rows only
    finalize_dataset(b)
    assert not (b / STAGE_DIR).exists()
    assert _profile_bytes(a) == _profile_bytes(b)
    assert verify_manifest(b) == []
    with pytest.raises(ValueError):
        prepare_dataset(
            _fake_plan(NIGHTS), tmp_path / "c", FakeSource(NIGHTS), n_parts=0
        )


def test_night_without_any_channel_is_excluded(tmp_path):
    # Every planned channel of s3 comes out flat: no kept night without data.
    src = FakeSource(NIGHTS, flat={("s3", "EEG"), ("s3", "EMG")})
    root = write_dataset(_fake_plan(NIGHTS), tmp_path, src)
    by = {s["id"]: s for s in load_index(root)["subjects"]}
    assert by["s3"]["excluded"].startswith("no_signal:")
    assert "EEG flat_night" in by["s3"]["excluded"] and "channels" not in by["s3"]
    assert by["s1"]["excluded"] is None


def test_exclude_entries_keeps_profile_consistent(tmp_path):
    from physioex.data.cache_v2.writer import exclude_entries, verify_manifest

    root = write_dataset(_fake_plan(NIGHTS), tmp_path, FakeSource(NIGHTS))
    before = load_index(root)
    ev = (root / "events.jsonl").read_text().splitlines()
    line_of = {
        s["id"]: s["events_line"] for s in before["subjects"] if not s["excluded"]
    }
    assert exclude_entries(root, {"s2": "no_signal: test", "nope": "x"}) == ["s2"]
    after = load_index(root)
    by = {s["id"]: s for s in after["subjects"]}
    assert by["s2"]["excluded"] == "no_signal: test" and "window" not in by["s2"]
    ev2 = (root / "events.jsonl").read_text().splitlines()
    assert len(ev2) == len(ev) - 1
    for sid in ("s1", "wake1", "s3"):
        if by[sid]["excluded"] is None:
            assert ev2[by[sid]["events_line"]] == ev[line_of[sid]]
    assert verify_manifest(root) == []
    assert exclude_entries(root, {"s2": "again"}) == []


def test_exclude_entries_reopens_an_excluded_subject_for_append(tmp_path):
    from physioex.data.cache_v2.writer import exclude_entries, verify_manifest

    root = write_dataset(_fake_plan(NIGHTS), tmp_path, FakeSource(NIGHTS))
    assert load_index(root)["subjects"][2]["excluded"] == "no_sleep"  # wake1
    assert exclude_entries(root, {"wake1": "rebuild:test"}) == []
    assert exclude_entries(root, {"wake1": "rebuild:test"}, replace_excluded=True) == [
        "wake1"
    ]
    by = {s["id"]: s for s in load_index(root)["subjects"]}
    assert by["wake1"]["excluded"] == "rebuild:test"
    assert verify_manifest(root) == []
    # the append writes it again (its labels have no sleep: excluded again, as no_sleep)
    write_dataset(_fake_plan(NIGHTS), tmp_path, FakeSource(NIGHTS), append=True)
    by = {s["id"]: s for s in load_index(root)["subjects"]}
    assert by["wake1"]["excluded"] == "no_sleep"
