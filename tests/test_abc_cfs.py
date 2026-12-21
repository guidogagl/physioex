"""Unit tests for the NSRR ABC and CFS readers (synthetic EDF + NSRR XML, no raw data)."""
import tempfile
from pathlib import Path

import pytest

from physioex.data.datasets import REGISTRY, get_dataset
from physioex.data.datasets._nsrr import parse_nsrr_stages_strict
from physioex.data.datasets.abc import ABC_VISITS, ABCDataset
from physioex.data.datasets.cfs import CFSDataset
from physioex.data.readers.edf import resolve_channels
from physioex.data.cache_v2.profiles.eeg_multi_channels import DATASET_CONFIGS


def _ev(concept, start, dur, etype="Stages|Stages"):
    return (f"<ScoredEvent><EventType>{etype}</EventType><EventConcept>{concept}"
            f"</EventConcept><Start>{start}</Start><Duration>{dur}</Duration></ScoredEvent>")


def _xml(events, rec_dur=300.0):
    head = ("<ScoredEvent><EventType/><EventConcept>Recording Start Time</EventConcept>"
            f"<Start>0</Start><Duration>{rec_dur}</Duration>"
            "<ClockTime>00.00.00 22.10.00</ClockTime></ScoredEvent>")
    return ("<?xml version='1.0'?><PSGAnnotation><EpochLength>30</EpochLength><ScoredEvents>"
            + head + "".join(events) + "</ScoredEvents></PSGAnnotation>")


STAGES = [0, 0, 1, 2, 2, 3, 3, 2, 4, 4, 2, 0]  # 12 epochs = 360 s
_CONCEPT = {0: "Wake|0", 1: "Stage 1 sleep|1", 2: "Stage 2 sleep|2", 3: "Stage 3 sleep|3", 4: "REM sleep|5"}

# Channel sets as in the real EDF headers (subset)
ABC_CH = ["C3", "C4", "M1", "M2", "E1", "E2", "Chin1", "Chin2", "ECG1", "Pleth", "Abdo", "Thor"]
ABC_FS = [256] * 10 + [32, 32]
CFS_CH = ["C3", "C4", "M1", "M2", "LOC", "ROC", "EMG1", "EMG2", "ECG1", "PlethWV", "ABDO EFFORT", "THOR EFFORT"]
CFS_FS = [128] * 6 + [256, 256, 256, 128, 32, 32]


def _make(edf_dir: Path, xml_dir: Path, stem: str, ch, fs, stages=STAGES):
    from tests.factories.edf import write_fake_edf

    edf_dir.mkdir(parents=True, exist_ok=True)
    xml_dir.mkdir(parents=True, exist_ok=True)
    write_fake_edf(edf_dir / f"{stem}.edf", n_channels=len(ch), duration_sec=30 * len(stages),
                   fs_per_channel=fs, channel_names=ch)
    evs = [_ev(_CONCEPT[s], 30 * i, 30) for i, s in enumerate(stages)]
    (xml_dir / f"{stem}-nsrr.xml").write_text(_xml(evs, rec_dur=30.0 * len(stages)))


def _abc_subject(root: Path, visit: str, nsrrid: int):
    p = root / "polysomnography"
    _make(p / "edfs" / visit, p / "annotations-events-nsrr" / visit, f"abc-{visit}-{nsrrid}", ABC_CH, ABC_FS)


def _cfs_subject(root: Path, nsrrid: int):
    p = root / "polysomnography"
    _make(p / "edfs", p / "annotations-events-nsrr", f"cfs-visit5-{nsrrid}", CFS_CH, CFS_FS)


# ── registry ────────────────────────────────────────────────────────────────────────────────


def test_registered():
    assert REGISTRY["abc"] is ABCDataset and get_dataset("abc") is ABCDataset
    assert REGISTRY["cfs"] is CFSDataset
    for v in ABC_VISITS:
        assert f"abc_{v}" in DATASET_CONFIGS
    assert "cfs" in DATASET_CONFIGS


def test_default_exclusions():
    assert len(CFSDataset.EXCLUDED_SUBJECTS) == 8  # sleep/wake-only scoring
    assert all(s.startswith("cfs-visit5-80") for s in CFSDataset.EXCLUDED_SUBJECTS)
    assert "cfs-visit5-802125" not in CFSDataset.EXCLUDED_SUBJECTS  # CSV-discordant, kept
    assert ABCDataset.EXCLUDED_SUBJECTS == frozenset()


def test_abc_unknown_visit_raises(tmp_path):
    with pytest.raises(ValueError):
        ABCDataset(root=str(tmp_path), visit="month12")


# ── strict parser ───────────────────────────────────────────────────────────────────────────


def test_strict_parser_unknown_concept_raises(tmp_path):
    p = tmp_path / "s-nsrr.xml"
    p.write_text(_xml([_ev("Stage 9 sleep|9", 0, 30)]))
    with pytest.raises(ValueError):
        parse_nsrr_stages_strict(p)


def test_strict_parser_length_from_recording_duration(tmp_path):
    p = tmp_path / "s-nsrr.xml"
    # stages end at 60 s, the recording lasts 155 s -> 5 epochs, tail unscored
    p.write_text(_xml([_ev("Wake|0", 0, 30), _ev("Stage 4 sleep|4", 30, 30)], rec_dur=155.0))
    out = parse_nsrr_stages_strict(p)
    assert out["labels"].tolist() == [0, 3, -1, -1, -1]
    assert out["duration_sec"] == 155.0


# ── channel resolution ──────────────────────────────────────────────────────────────────────


def test_abc_channel_resolution():
    res = resolve_channels(["EEG", "EEG", "EOG", "EMG", "ECG", "PPG", "ABD", "THX"], ABC_CH,
                           dict(zip(ABC_CH, map(float, ABC_FS))), ABCDataset.CHANNEL_PREFERENCES)
    assert [r.physical for r in res] == [("C3", "M2"), ("C4", "M1"), ("E1", "M2"), ("Chin1", "Chin2"),
                                          "ECG1", "Pleth", "Abdo", "Thor"]


def test_cfs_channel_resolution():
    res = resolve_channels(["EEG", "EEG", "EOG", "EOG", "EMG", "ECG", "PPG", "ABD", "THX"], CFS_CH,
                           dict(zip(CFS_CH, map(float, CFS_FS))), CFSDataset.CHANNEL_PREFERENCES)
    assert [r.physical for r in res] == [("C3", "M2"), ("C4", "M1"), ("LOC", "M2"), ("ROC", "M1"),
                                          ("EMG1", "EMG2"), "ECG1", "PlethWV", "ABDO EFFORT", "THOR EFFORT"]


@pytest.mark.parametrize("cls,ch,fs", [(CFSDataset, CFS_CH, CFS_FS), (ABCDataset, ABC_CH, ABC_FS)])
def test_single_and_bipolar_requests(cls, ch, fs):
    """Singles by name, any pair by {"name": (a, b)}, a custom preference by modality dict."""
    eye_l, eye_r = ("LOC", "ROC") if cls is CFSDataset else ("E1", "E2")
    reqs = ["EOG", eye_l, {"name": (eye_l, eye_r)}, {"modality": "EEG", "preference": [("C4", "M1")]}, "C3"]
    res = resolve_channels(reqs, ch, dict(zip(ch, map(float, fs))), cls.CHANNEL_PREFERENCES)
    assert [r.physical for r in res] == [(eye_l, "M2"), eye_l, (eye_l, eye_r), ("C4", "M1"), "C3"]


def test_cfs_eeg_selection_quality(tmp_path):
    for n in (800002, 800010):
        _cfs_subject(tmp_path, n)
    d = tmp_path / "datasets"
    d.mkdir()
    (d / "cfs-visit5-dataset-0.7.0.csv").write_text("nsrrid,queeg1,queeg2\n800002,5,5\n800010,2,5\n")
    with tempfile.TemporaryDirectory() as cache:
        kw = dict(root=str(tmp_path), channels=["EEG"], pipelines="raw", sequence_length=4, cache_dir=cache)
        fixed = CFSDataset(**kw)
        assert {s: r[0].physical for s, r in fixed._resolved.items()} == {
            "cfs-visit5-800002": ("C3", "M2"), "cfs-visit5-800010": ("C3", "M2")}
        q = CFSDataset(eeg_selection="quality", **kw)
        assert {s: r[0].physical for s, r in q._resolved.items()} == {
            "cfs-visit5-800002": ("C3", "M2"),   # equal grades -> C3-M2
            "cfs-visit5-800010": ("C4", "M1")}   # queeg2 > queeg1 -> C4-M1
    with pytest.raises(ValueError):
        CFSDataset(eeg_selection="best", **kw)


# ── subjects, visits, metadata ──────────────────────────────────────────────────────────────


def test_abc_visit_dirs_and_metadata(tmp_path):
    _abc_subject(tmp_path, "baseline", 900001)
    _abc_subject(tmp_path, "baseline", 900002)
    _abc_subject(tmp_path, "month09", 900001)
    d = tmp_path / "datasets"
    d.mkdir()
    (d / "abc-baseline-dataset-0.4.0.csv").write_text("nsrrid,age\n900001,45\n900002,50\n")
    (d / "abc-month09-dataset-0.4.0.csv").write_text("nsrrid,age\n900001,46\n")
    (d / "abc-baseline-harmonized-0.4.0.csv").write_text("nsrrid,nsrr_age,nsrr_sex\n900001,45,female\n900002,50,male\n")
    with tempfile.TemporaryDirectory() as cache:
        b = ABCDataset(root=str(tmp_path), visit="baseline", channels=["EEG"], pipelines="raw",
                       sequence_length=4, cache_dir=cache)
        assert b.DATASET_NAME == "abc_baseline"
        assert sorted(b.get_subjects()) == ["abc-baseline-900001", "abc-baseline-900002"]
        assert b._metadata["900002"]["nsrr_sex"] == "male"
        m = ABCDataset(root=str(tmp_path), visit="month09", channels=["EEG"], pipelines="raw",
                       sequence_length=4, cache_dir=cache)
        assert m.DATASET_NAME == "abc_month09"
        assert m.get_subjects() == ["abc-month09-900001"]
        assert m._metadata["900001"]["age"] == 46
        assert m._metadata["900001"]["nsrr_sex"] == "female"
        assert "nsrr_age" not in m._metadata["900001"]  # baseline age is not this visit's age
        only = ABCDataset(root=str(tmp_path), visit="baseline", channels=["EEG"], pipelines="raw",
                          sequence_length=4, cache_dir=cache, exclude_subjects=["abc-baseline-900001"])
        assert only.get_subjects() == ["abc-baseline-900002"]


def test_cfs_csv_glob_new_and_old_names(tmp_path):
    d = tmp_path / "datasets"
    d.mkdir()
    (d / "cfs-visit5-harmonized-dataset-0.7.0.csv").write_text("nsrrid,nsrr_age\n800002,40\n")
    assert CFSDataset.load_harmonized_csv(str(tmp_path))  # NSRR >= 0.7.0 name
    (d / "cfs-visit5-harmonized-dataset-0.7.0.csv").unlink()
    (d / "cfs-harmonized-dataset-0.2.0.csv").write_text("nsrrid,nsrr_age\n800002,40\n")
    assert CFSDataset.load_harmonized_csv(str(tmp_path))  # older name


def test_cfs_exclusion(tmp_path):
    _cfs_subject(tmp_path, 800002)
    _cfs_subject(tmp_path, 800010)
    with tempfile.TemporaryDirectory() as cache:
        ds = CFSDataset(root=str(tmp_path), channels=["EEG"], pipelines="raw", sequence_length=4,
                        cache_dir=cache, exclude_subjects=["cfs-visit5-800010"])
        assert ds.get_subjects() == ["cfs-visit5-800002"]


# ── end to end through BasePhysioDataset ────────────────────────────────────────────────────


@pytest.mark.parametrize("which", ["abc", "cfs"])
def test_end_to_end_labels(tmp_path, which):
    if which == "abc":
        _abc_subject(tmp_path, "month18", 900003)
        kw = dict(visit="month18")
        cls, sid, pair = ABCDataset, "abc-month18-900003", ("C3", "M2")
    else:
        _cfs_subject(tmp_path, 800002)
        kw = {}
        cls, sid, pair = CFSDataset, "cfs-visit5-800002", ("C3", "M2")
    with tempfile.TemporaryDirectory() as cache:
        ds = cls(root=str(tmp_path), channels=["EEG"], pipelines="seqsleepnet", sequence_length=4,
                 cache_dir=cache, exclude_subjects=[], **kw)
        assert ds._resolved[sid][0].physical == pair
        item = ds[0]
        assert item["labels"].tolist() == STAGES[:4]
        assert ds[len(ds) - 1]["labels"].tolist() == STAGES[-4:]
        assert item["subject"]["dataset"] == ds.DATASET_NAME
