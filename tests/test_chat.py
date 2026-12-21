"""NSRR CHAT: per-group layout, visit units, vnum metadata, dead-channel EDF repair."""
import tempfile
from pathlib import Path

import numpy as np
import pyedflib
import pytest

from physioex.data.datasets import REGISTRY
from physioex.data.datasets.chat import CHAT_VISITS, CHATDataset
from physioex.data.readers.edf import edf_open_path
from physioex.data.cache_v2.profiles.eeg_multi_channels import DATASET_CONFIGS

STAGES = ["Wake|0", "Stage 1 sleep|1", "Stage 2 sleep|2", "Stage 3 sleep|3"] + [
    "REM sleep|5"
] * 2
CODES = [0, 1, 2, 3, 4, 4]
CH = ("C3", "C4", "M1", "M2", "E1", "E2", "Lchin", "Rchin", "ECG1", "ECG2", "ABD")


def _xml(n_epochs):
    ev = [
        "<ScoredEvent><EventType/><EventConcept>Recording Start Time</EventConcept>"
        f"<Start>0</Start><Duration>{30.0 * n_epochs}</Duration>"
        "<ClockTime>00.00.00 21.00.00</ClockTime></ScoredEvent>"
    ]
    # Consecutive equal stages merged into one event, as in the NSRR files.
    i = 0
    while i < len(STAGES):
        j = i
        while j + 1 < len(STAGES) and STAGES[j + 1] == STAGES[i]:
            j += 1
        ev.append(
            "<ScoredEvent><EventType>Stages|Stages</EventType>"
            f"<EventConcept>{STAGES[i]}</EventConcept>"
            f"<Start>{30.0 * i}</Start><Duration>{30.0 * (j - i + 1)}</Duration>"
            "</ScoredEvent>"
        )
        i = j + 1
    ev.append(
        "<ScoredEvent><EventType>Arousals|Arousals</EventType>"
        "<EventConcept>Arousal|Arousal ()</EventConcept><Start>40</Start>"
        "<Duration>5</Duration></ScoredEvent>"
    )
    return (
        '<?xml version="1.0"?><PSGAnnotation><ScoredEvents>'
        + "".join(ev)
        + "</ScoredEvents></PSGAnnotation>"
    )


def _subject(root: Path, stem: str, ch=CH, flat=False):
    from tests.factories.edf import write_fake_edf

    sub = "" if flat else CHATDataset._visit_of(stem)
    edf_dir = root / "polysomnography" / "edfs" / sub
    xml_dir = root / "polysomnography" / "annotations-events-nsrr" / sub
    edf_dir.mkdir(parents=True, exist_ok=True)
    xml_dir.mkdir(parents=True, exist_ok=True)
    write_fake_edf(
        edf_dir / f"{stem}.edf",
        n_channels=len(ch),
        duration_sec=30 * len(STAGES),
        fs_per_channel=[128] * len(ch),
        channel_names=list(ch),
    )
    (xml_dir / f"{stem}-nsrr.xml").write_text(_xml(len(STAGES)))
    return edf_dir / f"{stem}.edf"


def _csvs(root: Path):
    d = root / "datasets"
    d.mkdir(parents=True, exist_ok=True)
    (d / "chat-harmonized-dataset-0.14.0.csv").write_text(
        "nsrrid,vnum,nsrr_age,nsrr_sex,nsrr_tst_f1\n"
        "300001,3,8.0,female,500\n"
        "300001,10,8.5,female,520\n"
    )
    (d / "chat-baseline-dataset-0.14.0.csv").write_text(
        "nsrrid,vnum,clusterid,arm,quc3,omahi3\n300001,3,2,1,5,4.2\n"
    )
    (d / "chat-followup-dataset-0.14.0.csv").write_text(
        "nsrrid,vnum,clusterid,arm,quc3,omahi3\n300001,10,2,1,4,1.1\n"
    )
    (d / "chat-nonrandomized-dataset-0.14.0.csv").write_text(
        "nsrrid,omahi3,omai0p,age_nr\n300003,0.5,1.0,6.25\n"
    )


def _all(root):
    _csvs(root)
    for stem in (
        "chat-baseline-300001",
        "chat-followup-300001",
        "chat-baseline-nonrandomized-300003",
    ):
        _subject(root, stem)


def test_registered():
    assert REGISTRY["chat"] is CHATDataset
    for v in CHAT_VISITS:
        cfg = DATASET_CONFIGS[f"chat_{v}"]
        assert cfg.extra_kwargs == {"visit": v}
        assert cfg.channel_map["C3__M2"] == "C3" and cfg.channel_map["C4-A1"] == "C4"


def test_unknown_visit_raises(tmp_path):
    with pytest.raises(ValueError, match="Unknown visit"):
        CHATDataset(root=str(tmp_path), visit="month07")


def test_visit_discovery(tmp_path):
    _all(tmp_path)
    kw = dict(root=str(tmp_path), channels=["EEG"], sequence_length=2)
    ids = {
        v: [s.subject_id for s in CHATDataset(visit=v, **kw)._subjects]
        for v in CHAT_VISITS
    }
    assert ids == {
        "baseline": ["chat-baseline-300001"],
        "followup": ["chat-followup-300001"],
        "nonrandomized": ["chat-baseline-nonrandomized-300003"],
    }
    every = CHATDataset(**kw)
    assert every.DATASET_NAME == "chat" and len(every._subjects) == 3
    assert CHATDataset(visit="followup", **kw).DATASET_NAME == "chat_followup"
    none = CHATDataset(exclude_subjects=["chat-followup-300001"], **kw)
    assert len(none._subjects) == 2


def test_metadata_by_visit(tmp_path):
    _all(tmp_path)
    ds = CHATDataset(root=str(tmp_path), channels=["EEG"], sequence_length=2)
    b = ds.get_subject_metadata("chat-baseline-300001")
    f = ds.get_subject_metadata("chat-followup-300001")
    # Same child, two visits: harmonized rows of vnum 3 and 10, not one row.
    assert b["nsrr_tst_f1"] == 500 and f["nsrr_tst_f1"] == 520
    assert b["quc3"] == 5 and f["quc3"] == 4 and b["arm"] == 1
    assert ds.subject_metadata("chat-followup-300001")["age"] == 8.5
    assert ds.subject_metadata("chat-baseline-300001")["sex"] == "F"
    n = ds.subject_metadata("chat-baseline-nonrandomized-300003")
    assert n["age"] == 6.25 and n["sex"] is None
    assert (
        ds.get_subject_metadata("chat-baseline-nonrandomized-300003")["omahi3"] == 0.5
    )


def test_flat_layout_still_read(tmp_path):
    _subject(tmp_path, "chat-baseline-300001", flat=True)
    _subject(tmp_path, "chat-followup-300001", flat=True)
    ds = CHATDataset(
        root=str(tmp_path), visit="baseline", channels=["EEG"], sequence_length=2
    )
    assert [s.subject_id for s in ds._subjects] == ["chat-baseline-300001"]


def test_channel_pairs(tmp_path):
    _subject(tmp_path, "chat-baseline-300001")
    ds = CHATDataset(
        root=str(tmp_path),
        visit="baseline",
        channels=["EEG", "EOG", "EMG", "ECG", "ABD"],
        sequence_length=2,
    )
    r = ds._resolved["chat-baseline-300001"]
    assert [x.physical for x in r] == [
        ("C3", "M2"),
        ("E1", "M2"),
        ("Lchin", "Rchin"),
        "ECG1",
        "ABD",
    ]


def test_ecg_pair_by_name(tmp_path):
    _subject(tmp_path, "chat-baseline-300001")
    ds = CHATDataset(
        root=str(tmp_path),
        visit="baseline",
        channels=[{"name": ("ECG1", "ECG2")}],
        sequence_length=2,
    )
    (r,) = ds._resolved["chat-baseline-300001"]
    assert r.physical == ("ECG1", "ECG2") and r.is_differential


def test_end_to_end_labels(tmp_path):
    _subject(tmp_path, "chat-baseline-300001")
    with tempfile.TemporaryDirectory() as cache:
        ds = CHATDataset(
            root=str(tmp_path),
            visit="baseline",
            channels=["EEG"],
            pipelines="seqsleepnet",
            sequence_length=3,
            cache_dir=cache,
        )
        assert ds[0]["labels"].tolist() == CODES[:3]
        assert ds[len(ds) - 1]["labels"].tolist() == CODES[-3:]
        assert ds[0]["subject"]["dataset"] == "chat_baseline"


def _kill_range(edf: Path, label: str):
    """Set physical min = max = 0.00 on ``label`` (as in 343 CHAT EDFs)."""
    raw = bytearray(edf.read_bytes())
    n = int(raw[252:256])
    labels = [raw[256 + 16 * i : 256 + 16 * i + 16].decode().strip() for i in range(n)]
    i = labels.index(label)
    o = 256 + 104 * n
    raw[o + 8 * i : o + 8 * i + 8] = b"-0.00".ljust(8)
    raw[o + 8 * n + 8 * i : o + 8 * n + 8 * i + 8] = b"0.00".ljust(8)
    edf.write_bytes(bytes(raw))


def test_dead_range_channel_repaired(tmp_path, monkeypatch):
    monkeypatch.setenv("PHYSIOEX_CACHE_DIR", str(tmp_path / "cache"))
    edf = _subject(tmp_path / "data", "chat-baseline-300001")
    with pyedflib.EdfReader(str(edf)) as f:
        c3 = f.readSignal(0)
    assert edf_open_path(edf) == edf  # healthy file: untouched path
    _kill_range(edf, "ECG1")
    before = edf.read_bytes()
    with pytest.raises(OSError):
        pyedflib.EdfReader(str(edf)).close()
    fixed = edf_open_path(edf)
    assert fixed != edf and fixed.parent.name == "edf_repaired"
    assert edf.read_bytes() == before  # raw file untouched
    with pyedflib.EdfReader(str(fixed)) as f:
        np.testing.assert_array_equal(f.readSignal(0), c3)
        i = f.getSignalLabels().index("ECG1")
        assert (f.getPhysicalMinimum(i), f.getPhysicalMaximum(i)) == (-1.0, 1.0)
    assert edf_open_path(edf) == fixed  # reused, not rewritten
    # Through the dataset: the night loads.
    with tempfile.TemporaryDirectory() as cache:
        ds = CHATDataset(
            root=str(tmp_path / "data"),
            visit="baseline",
            channels=["EEG"],
            pipelines="seqsleepnet",
            sequence_length=3,
            cache_dir=cache,
        )
        assert ds[0]["labels"].tolist() == CODES[:3]


def test_dead_channel_not_resolved(tmp_path):
    # A dead Rchin (physical min == max) is left out of the available channels:
    # the chin EMG falls back to Lchin-Cchin, and a request by name finds nothing.
    stem = "chat-baseline-300001"
    _subject(tmp_path, stem, ch=CH + ("Cchin",))
    edf = tmp_path / "polysomnography" / "edfs" / "baseline" / f"{stem}.edf"
    _kill_range(edf, "Rchin")
    with tempfile.TemporaryDirectory() as cache:
        ds = CHATDataset(
            root=str(tmp_path),
            visit="baseline",
            channels=["EMG", "ECG"],
            sequence_length=2,
            cache_dir=cache,
        )
        header = ds._headers[stem]
        assert header.dead_channels == ["Rchin"]
        assert "Rchin" not in header.available_channels
        assert [x.physical for x in ds._resolved[stem]] == [("Lchin", "Cchin"), "ECG1"]
        assert "Rchin" not in ds.read_raw(stem, channels=["Rchin", "ECG1"])


def _signals_by_label(edf: Path):
    with pyedflib.EdfReader(str(edf)) as f:
        return {lab: f.readSignal(i) for i, lab in enumerate(f.getSignalLabels())}


def test_channels_after_a_dead_channel_read_their_own_signal(tmp_path):
    # A dead signal in the middle of the file is left out of available_channels;
    # every channel after it must still be read from its own EDF signal, not from
    # its neighbour (positions in available_channels are not EDF positions).
    from physioex.data.cleaning.cardioresp import _resolve
    from physioex.data.cleaning.montage import resolve_montage

    stem = "chat-baseline-300001"
    ch = ("C3", "C4", "XDEAD") + CH[2:] + ("THX",)
    edf = _subject(tmp_path, stem, ch=ch)
    orig = _signals_by_label(edf)
    _kill_range(edf, "XDEAD")
    with tempfile.TemporaryDirectory() as cache:
        ds = CHATDataset(
            root=str(tmp_path),
            visit="baseline",
            channels=["EEG", "EMG", "ECG"],
            sequence_length=2,
            cache_dir=cache,
        )
        header = ds._headers[stem]
        assert header.dead_channels == ["XDEAD"]
        assert header.signal_index["M1"] == ch.index("M1")
        spec = ds._spec_for(stem)

        # Raw reads by name, single channels and differential pairs.
        names = [x for x in ch if x != "XDEAD"]
        raw = ds.read_raw(stem, channels=names)
        for lab in names:
            np.testing.assert_allclose(raw[lab].data, orig[lab], atol=1e-2)
        pairs = ds.read_raw(stem)
        np.testing.assert_allclose(
            pairs["C3-M2"].data, orig["C3"] - orig["M2"], atol=1e-2
        )
        np.testing.assert_allclose(
            pairs["Lchin-Rchin"].data, orig["Lchin"] - orig["Rchin"], atol=1e-2
        )
        np.testing.assert_allclose(pairs["ECG1"].data, orig["ECG1"], atol=1e-2)

        # Clean-channel derivations of the recipe.
        rm = resolve_montage(
            ds.CLEAN_MONTAGE,
            header.available_channels,
            header.channel_fs,
            signal_index=header.edf_index(),
        )
        sig, extra = ds._read_clean_inputs(spec, rm)
        np.testing.assert_allclose(sig["eeg"][0], orig["C4"] - orig["M1"], atol=1e-2)
        np.testing.assert_allclose(sig["eog"][0], orig["E1"] - orig["E2"], atol=1e-2)
        np.testing.assert_allclose(
            sig["chin"][0], orig["Lchin"] - orig["Rchin"], atol=1e-2
        )
        np.testing.assert_allclose(sig["ecg"][0], orig["ECG1"], atol=1e-2)
        np.testing.assert_allclose(extra["C3"][0], orig["C3"] - orig["M2"], atol=1e-2)

        # Cardiorespiratory channels, resolved as the cache_v2 hook resolves them.
        got = {
            name: ds._read_subject_channel(spec, rc)[0]
            for name, rc in _resolve(ds, spec, ["ECG", "THX", "ABD"])
            if rc is not None
        }
        assert set(got) == {"ECG", "THX", "ABD"}
        for name in ("THX", "ABD"):
            np.testing.assert_allclose(got[name], orig[name], atol=1e-2)
        ecg = got["ECG"]
        assert np.allclose(ecg, orig["ECG1"], atol=1e-2) or np.allclose(
            ecg, orig["ECG1"] - orig["ECG2"], atol=1e-2
        )


def test_cached_header_without_signal_index_is_probed_again(tmp_path):
    # A header cached before signal_index existed, with dead channels, has
    # available_channels positions that are not EDF positions: probe it again.
    stem = "chat-baseline-300001"
    ch = ("C3", "C4", "XDEAD") + CH[2:]
    edf = _subject(tmp_path, stem, ch=ch)
    _kill_range(edf, "XDEAD")
    with tempfile.TemporaryDirectory() as cache:
        kw = dict(
            root=str(tmp_path),
            visit="baseline",
            channels=["ECG"],
            sequence_length=2,
            cache_dir=cache,
        )
        ds = CHATDataset(**kw)
        spec = ds._spec_for(stem)
        hpath = ds.cache.header_path(ds.cache_name, stem)
        old = ds.cache.load_json(hpath)
        assert old["signal_index"]["ECG1"] == ch.index("ECG1")
        del old["signal_index"]
        ds.cache.save_json(hpath, old)
        header = CHATDataset(**kw)._header_for(spec)
        assert header.signal_index["ECG1"] == ch.index("ECG1")
