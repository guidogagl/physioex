"""HSP adapters: Moody Challenge 2026 (EDF) and I0003 pediatric (Zarr v3 in zips).

Synthetic fixtures only; the real-data checks run on Sofia.
"""
from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import numpy as np
import pyedflib
import pytest

from physioex.data.datasets import get_dataset
from physioex.data.datasets._hsp import parse_bids_id, patient_grouped_splits, runs_to_events
from physioex.data.datasets.hsp_challenge import HSPChallengeDataset
from tests.factories.edf import write_fake_edf

EDF_CHANNELS = ["C4-M1", "C3-M2", "E1-M2", "E2-M1", "CHIN1-CHIN2", "EKG"]


# ---------------------------------------------------------------------------
# Challenge fixtures
# ---------------------------------------------------------------------------

def _write_annotation_edf(path: Path, kind: str, stages, resp, arousal, limb):
    """Annotation EDF with 30 s records, as in the Challenge release."""
    n = len(stages)
    sigs = [
        (f"stage_{kind}", 1, np.asarray(stages, float)),
        (f"resp_{kind}", 30, np.asarray(resp, float)),
        (f"arousal_{kind}", 60, np.asarray(arousal, float)),
        (f"limb_{kind}", 30, np.asarray(limb, float)),
    ]
    w = pyedflib.EdfWriter(str(path), len(sigs), file_type=pyedflib.FILETYPE_EDFPLUS)
    try:
        w.setDatarecordDuration(30)
        headers = []
        for label, per_record, x in sigs:
            assert x.size == per_record * n
            headers.append({
                "label": label, "dimension": "idx", "sample_frequency": per_record / 30.0,
                "physical_min": 0.0, "physical_max": 12.0, "digital_min": 0, "digital_max": 12,
                "transducer": "", "prefilter": "",
            })
        w.setSignalHeaders(headers)
        w.writeSamples([x for _, _, x in sigs])
    finally:
        w.close()


CHALLENGE_SUBJECTS = [
    # site, patient, ci, duration_sec, has_expert
    ("S0001", "100", True, 300, True),
    ("S0001", "101", False, 300, True),
    ("I0002", "200", False, 300, True),
    ("I0002", "201", True, 300, False),  # no expert annotations
    ("S0001", "102", False, 120, True),  # short night
]


@pytest.fixture
def challenge_root(tmp_path):
    root = tmp_path / "hsp-challenge2026-large"
    rows = []
    for site, pid, ci, dur, has_expert in CHALLENGE_SUBJECTS:
        stem = f"sub-{site}{pid}_ses-1"
        sig = root / "physiological_data" / site / f"{stem}.edf"
        sig.parent.mkdir(parents=True, exist_ok=True)
        write_fake_edf(sig, n_channels=len(EDF_CHANNELS), duration_sec=dur,
                       fs_per_channel=[100] * len(EDF_CHANNELS), channel_names=EDF_CHANNELS)
        n = dur // 30 + 1  # scoring one epoch past the signal end
        stages = ([5, 3, 2, 1, 4, 9, 0] * 3)[:n]
        resp = np.zeros(30 * n); resp[40:55] = 4; resp[100:110] = 9
        arousal = np.zeros(60 * n); arousal[20:30] = 1
        limb = np.zeros(30 * n); limb[70:72] = 2
        for kind, exists in (("expert", has_expert), ("caisr", True)):
            if not exists:
                continue
            sub = "human_annotations" if kind == "expert" else "algorithmic_annotations"
            p = root / sub / site / f"{stem}_{kind}_annotations.edf"
            p.parent.mkdir(parents=True, exist_ok=True)
            _write_annotation_edf(p, kind, stages, resp, arousal, limb)
        rows.append({
            "SiteID": site, "BDSPPatientID": pid, "CreationTime": "2016-01-01 22:00:00",
            "BidsFolder": f"sub-{site}{pid}", "SessionID": "1", "Age": "70", "Sex": "Female",
            "Race": "White", "Ethnicity": "Not Hispanic", "BMI": "", "Time_to_Event": "",
            "Cognitive_Impairment": str(ci), "Last_Known_Visit_Date": "",
            "Time_to_Last_Visit": {"101": "3000", "200": "300"}.get(pid, ""),
        })
    with open(root / "demographics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with open(root / "ICD_codes_CI.csv", "w", newline="") as f:
        f.write("BDSPPatientID,SiteID,ICDDate,ICD10,ICD9\n100,S0001,2020-01-01,G30.1,\n")
    return root


def _challenge(root, tmp_path, **kw):
    kw.setdefault("min_duration_hours", 0.0)
    kw.setdefault("channels", ["EEG"])
    return HSPChallengeDataset(root=str(root), cache_dir=str(tmp_path / "cache"),
                               sequence_length=3, trim_excess_wake=False, **kw)


def test_challenge_groups_and_names(challenge_root, tmp_path):
    ds = _challenge(challenge_root, tmp_path)
    # 201 has no expert annotations
    assert sorted(ds.get_subjects()) == sorted(
        ["sub-S0001100_ses-1", "sub-S0001101_ses-1", "sub-I0002200_ses-1", "sub-S0001102_ses-1"])
    ci = _challenge(challenge_root, tmp_path, group="CI")
    assert ci.get_subjects() == ["sub-S0001100_ses-1"]
    assert ci.DATASET_NAME == "hsp_challenge_ci"
    meta = ci.get_subject_metadata("sub-S0001100_ses-1")
    assert meta["group"] == "CI" and meta["cognitive_impairment"] is True
    assert meta["icd_codes"] == ["G30.1"] and meta["patient_id"] == "100"
    nci = _challenge(challenge_root, tmp_path, group="NCI", site="I0002")
    assert nci.get_subjects() == ["sub-I0002200_ses-1"]
    assert nci.DATASET_NAME == "hsp_challenge_i0002_nci"
    caisr = _challenge(challenge_root, tmp_path, annotations="caisr")
    assert "sub-I0002201_ses-1" in caisr.get_subjects()
    assert caisr.DATASET_NAME == "hsp_challenge_caisr"


def test_challenge_duration_filter(challenge_root, tmp_path):
    ds = _challenge(challenge_root, tmp_path, min_duration_hours=200 / 3600)
    assert "sub-S0001102_ses-1" not in ds.get_subjects()


def test_challenge_invalid_args(challenge_root):
    for kw in ({"group": "HC"}, {"site": "I0003"}, {"annotations": "both"}):
        with pytest.raises(ValueError):
            HSPChallengeDataset(root=str(challenge_root), **kw)


def test_challenge_labels_and_events(challenge_root, tmp_path):
    ds = _challenge(challenge_root, tmp_path, group="CI")
    spec = ds._subjects[0]
    labels = ds._read_subject_labels(spec)
    # codes 5,3,2,1,4,9,0,5,3,2 (11th epoch is past the 300 s signal: dropped)
    assert labels.tolist() == [0, 1, 2, 3, 4, -1, -1, 0, 1, 2]
    ev = ds._read_subject_events(spec)
    kinds = {(e.type, e.concept, round(e.onset_sec, 2), round(e.duration_sec, 2)) for e in ev}
    assert ("respiratory", "Obstructive hypopnea", 40.0, 15.0) in kinds
    assert ("respiratory", "Hypopnea", 100.0, 10.0) in kinds
    assert ("arousal", "Arousal", 10.0, 5.0) in kinds
    assert ("limb_movement", "PLM", 70.0, 2.0) in kinds
    item = ds[0]
    assert item["subject"]["group"] == "CI"
    assert item["labels"].shape[0] == 3


def test_challenge_registry():
    assert get_dataset("hsp_challenge") is HSPChallengeDataset


# ---------------------------------------------------------------------------
# I0003 fixtures (Zarr v3 store inside a ZIP_STORED zip)
# ---------------------------------------------------------------------------

from physioex.data.datasets.hsp_pediatric import HSPPediatricDataset  # noqa: E402

FS = 256
STAGES = ["UNSCORED", "UNSCORED", "WAKE", "N1", "N2", "N3", "N4", "REM", "MOVEMENT", "UNSCORABLE", "N2"]


def _make_night(root: Path, pid: str, ses: int, dur_sec: int = 300, s0: int = 1000,
                stages=None, extra=None, grid_shift: int = 0):
    zarr = pytest.importorskip("zarr")
    stem = f"sub-I0003{pid}_ses-{ses}"
    build = root / f"_build_{stem}"
    psg = build / f"sub-I0003{pid}" / f"ses-{ses}" / "psg"
    psg.mkdir(parents=True)
    zroot = psg / f"{stem}_task-psg_eeg.zarr"
    g = zarr.open_group(str(zroot), mode="w", attributes={"tsz": {"version": "1.0"}})
    t = np.arange(dur_sec * FS) / FS
    chans = {
        "c4": (np.sin(2 * np.pi * 2 * t) * 50, "uV"),
        "m1": (np.zeros_like(t), "uV"),
        "e1-m2": (np.cos(2 * np.pi * 1 * t) * 30, "uV"),
        "spo2": (np.full_like(t, 97.0), "%"),
    }
    chans = {k: (x, u, FS) for k, (x, u) in chans.items()}
    chans.update(extra or {})
    for i, (name, (x, unit, fs)) in enumerate(chans.items()):
        sub = g.create_group(str(i), attributes={"tsz": {
            "kind": "continuous", "name": name, "unit": unit, "rate_hz": float(fs), "offset_us": 0}})
        sub.create_array("raw", data=x.astype(np.float32))
    (psg / f"{stem}_task-psg_eeg.json").write_text(json.dumps(
        {"RecordingDuration": f"{dur_sec * 10**9} nanoseconds"}))
    step = FS * 30
    lines = ["epoch,sleep_stage,sample_stamp_start,sample_stamp_end,utc_time_start,utc_time_end,local_time_start,local_time_end"]
    wrap = lambda v: v + 2**32 if v < 0 else v  # unsigned 32-bit stamps, as in I0003
    for i, st in enumerate(STAGES if stages is None else stages):
        a = s0 + grid_shift + i * step
        lines.append(f"{i - 2 if i < 2 else i - 1},{st},{wrap(a)}.0,{wrap(a + step - 1)}.0,x,x,x,x")
    (psg / f"{stem}_task-psg_sleepstage.csv").write_text("\n".join(lines) + "\n")
    ev = ["Comment,Origin,Stamp,StampTimeUtc,Text,Standardised Event,Type,StampTimeLocal,DataIndex,Duration",
          f"note,Acquisition,{s0 + 10},x, ,x,Annotation,x,10,",
          f",Acquisition,{s0 + 65 * FS},x,arousal,arousal,Annotation,x,{65 * FS},3.0",
          f",Acquisition,{s0 + 120 * FS},x,hyp,hypopneaobstructive,Annotation,x,{120 * FS},12.5"]
    (psg / f"{stem}_task-psg_eventannotations.csv").write_text("\n".join(ev) + "\n")
    zpath = root / f"{stem}.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in sorted(build.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(build).as_posix())
    import shutil
    shutil.rmtree(build)
    return stem


@pytest.fixture
def i0003_root(tmp_path):
    root = tmp_path / "hsp-i0003"
    root.mkdir()
    _make_night(root, "000000001", 1)
    _make_night(root, "000000001", 2)
    _make_night(root, "000000002", 1)
    _make_night(root, "000000003", 1, dur_sec=120)
    with open(root / "I0003_psg_metadata_2025_10_30.csv", "w") as f:
        f.write("SiteID,BDSPPatientID,CreationTime,BIDSFolder,SessionID,StudyType,AgeAtVisit,AgeInDaysAtVisit,SexDSC\n")
        f.write("I0003,000000001,2016-01-01,sub-I0003000000001,1,PSG,4,1500,M\n")
        f.write("I0003,000000001,2017-01-01,sub-I0003000000001,2,PSG,5,1865,M\n")
        f.write("I0003,000000002,2016-01-01,sub-I0003000000002,1,PSG,12,4400,F\n")
        f.write("I0003,000000003,2016-01-01,sub-I0003000000003,1,PSG,25,9200,F\n")
    return root


def _ped(root, tmp_path, **kw):
    kw.setdefault("min_duration_hours", 0.0)
    kw.setdefault("channels", ["EEG", "EOG"])
    return HSPPediatricDataset(root=str(root), cache_dir=str(tmp_path / "cache"),
                               sequence_length=3, trim_excess_wake=False, **kw)


def test_i0003_discovery_and_meta(i0003_root, tmp_path):
    ds = _ped(i0003_root, tmp_path)
    assert len(ds.get_subjects()) == 4
    meta = ds.get_subject_metadata("sub-I0003000000002_ses-1")
    assert meta["group"] == "clinical" and meta["age"] == 12.0 and meta["sex"] == "F"
    assert meta["patient_id"] == "000000002" and meta["session"] == 1
    assert get_dataset("hsp_i0003") is HSPPediatricDataset


def test_i0003_filters(i0003_root, tmp_path):
    ds = _ped(i0003_root, tmp_path, min_duration_hours=200 / 3600)
    assert "sub-I0003000000003_ses-1" not in ds.get_subjects()
    young = _ped(i0003_root, tmp_path, age_range=(0, 6))
    assert sorted(young.get_subjects()) == ["sub-I0003000000001_ses-1", "sub-I0003000000001_ses-2"]
    # 7 scored epochs: 210 s of a 300-s night = 0.7; the 120-s night is capped at 1.0.
    ds = _ped(i0003_root, tmp_path / "c2")
    assert ds.get_subject_metadata("sub-I0003000000002_ses-1")["scored_fraction"] == pytest.approx(0.7)
    strict = _ped(i0003_root, tmp_path / "c3", min_scored_fraction=0.8)
    assert strict.get_subjects() == ["sub-I0003000000003_ses-1"]
    with pytest.raises(ValueError):
        _ped(i0003_root, tmp_path, min_scored_fraction=1.5)


def test_i0003_labels_events_signal(i0003_root, tmp_path):
    ds = _ped(i0003_root, tmp_path)
    spec = next(s for s in ds._subjects if s.subject_id == "sub-I0003000000002_ses-1")
    labels = ds._read_subject_labels(spec)
    # 11 scored epochs, signal has 10: the last one is dropped
    assert labels.tolist() == [-1, -1, 0, 1, 2, 3, 3, 4, -1, -1]
    ev = ds._read_subject_events(spec)
    assert [(e.type, e.concept, e.onset_sec, e.duration_sec) for e in ev] == [
        ("arousal", "Arousal", 65.0, 3.0),
        ("respiratory", "Obstructive hypopnea", 120.0, 12.5),
    ]
    rc = next(r for r in ds._resolved[spec.subject_id] if r.modality == "EEG")
    assert rc.is_differential
    sig, fs = ds._read_subject_channel(spec, rc)
    assert fs == FS and sig.shape[0] == 300 * FS
    assert abs(float(np.max(sig)) - 50.0) < 0.5
    item = ds[0]
    assert item["subject"]["group"] == "clinical"
    assert item["labels"].shape[0] == 3 and len(item["signals"]) == 2


def test_i0003_patient_grouped_splits(i0003_root, tmp_path):
    ds = _ped(i0003_root, tmp_path)
    for fold in range(5):
        parts = ds.get_splits(fold)
        where = {}
        for k, part in enumerate(parts):
            for sid in part:
                where.setdefault(parse_bids_id(sid)[1], set()).add(k)
        assert all(len(v) == 1 for v in where.values())
        assert sorted(sum(map(list, parts), [])) == sorted(ds.get_subjects())


def test_i0003_missing_zarr(monkeypatch, i0003_root, tmp_path):
    import physioex.data.datasets.hsp_pediatric as mod

    def boom():
        raise ImportError("physioex[hsp]")
    ds = _ped(i0003_root, tmp_path)
    monkeypatch.setattr(mod, "_import_zarr", boom)
    spec = ds._subjects[0]
    with pytest.raises(ImportError, match="physioex"):
        ds._read_subject_channel(spec, ds._resolved[spec.subject_id][0])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def test_helpers():
    assert parse_bids_id("sub-I0003175000242_ses-1") == ("I0003", "175000242", 1)
    with pytest.raises(ValueError):
        parse_bids_id("ccshs-trec-1800001")
    ev = runs_to_events(np.array([0, 2, 2, 0, 3, 3, 3]), 1.0, "respiratory", {2: "CA"})
    assert [(e.concept, e.onset_sec, e.duration_sec) for e in ev] == [("CA", 1.0, 2.0), ("code 3", 4.0, 3.0)]
    tr, va, te = patient_grouped_splits([("a1", "a"), ("a2", "a"), ("b1", "b")], ["a", "b", "c"], 0)
    assert {"a1", "a2"} <= set(tr) or {"a1", "a2"} <= set(va) or {"a1", "a2"} <= set(te)


def test_i0003_partial_scoring_mixed_rates(tmp_path):
    """Stage clock comes from the row length, not from the scored span."""
    root = tmp_path / "hsp-i0003"
    root.mkdir()
    # 200 Hz side channel (longer than the EEG span would suggest) and scoring of 4 of 20 epochs.
    t200 = np.zeros(600 * 200, dtype=np.float32)
    _make_night(root, "000000009", 1, dur_sec=600, stages=["WAKE", "N1", "N2", "REM"],
                extra={"pleth": (t200, "%", 200.0)})
    ds = _ped(root, tmp_path, min_scored_fraction=0.0)
    spec = ds._subjects[0]
    assert ds._time_base(spec, ds._stage_rows(spec))[1] == FS
    labels = ds._read_subject_labels(spec)
    assert len(labels) == 20 and labels[:4].tolist() == [0, 1, 2, 4] and (labels[4:] == -1).all()


def test_i0003_unknown_stage_nan_and_epoch_guard(tmp_path):
    root = tmp_path / "hsp-i0003"
    root.mkdir()
    t = np.arange(300 * FS) / FS
    c4 = (np.sin(2 * np.pi * 2 * t) * 0.05).astype(np.float32)  # millivolts
    c4[:FS] = np.nan
    _make_night(root, "000000010", 1, stages=["WAKE", "ARTIFACT", "N2"],
                extra={"c4": (c4, "mV", FS)})
    ds = _ped(root, tmp_path, min_scored_fraction=0.0)
    spec = ds._subjects[0]
    assert ds._read_subject_labels(spec)[:3].tolist() == [0, -1, 2]
    eeg = next(r for r in ds._resolved[spec.subject_id] if r and r.modality == "EEG")
    sig, fs = ds._read_subject_channel(spec, eeg)
    assert np.isfinite(sig).all() and sig[:FS].max() == 0.0
    assert 40 < np.abs(sig[FS:]).max() <= 50.01  # 0.05 mV -> 50 uV
    with pytest.raises(ValueError, match="30-s"):
        _ped(root, tmp_path, epoch_length_sec=20)


def test_challenge_followup_and_missing_channels(challenge_root, tmp_path):
    full = _challenge(challenge_root, tmp_path)
    fu = _challenge(challenge_root, tmp_path / "fu", min_followup_years=2)
    # NCI 200 (300 days) and NCI 102 (follow-up unknown) are out; CI 100 and NCI 101 (3000 days) stay.
    assert set(full.get_subjects()) - set(fu.get_subjects()) == {"sub-I0002200_ses-1", "sub-S0001102_ses-1"}
    ds = _challenge(challenge_root, tmp_path / "mc", channels=["EEG", "PPG"])
    meta = ds.get_subject_metadata("sub-S0001100_ses-1")
    assert meta["missing_channels"] == ["PPG"]
    assert ds[0]["subject"]["missing_channels"] == ["PPG"]


def test_i0003_cohorts(i0003_root, tmp_path):
    ds = _ped(i0003_root, tmp_path)
    assert ds.get_subject_metadata("sub-I0003000000003_ses-1")["cohort"] == "adult"
    assert ds.get_subject_metadata("sub-I0003000000002_ses-1")["cohort"] == "pediatric"
    ped = _ped(i0003_root, tmp_path / "p", cohort="pediatric")
    adult = _ped(i0003_root, tmp_path / "a", cohort="adult")
    assert len(ped.get_subjects()) == 3 and adult.get_subjects() == ["sub-I0003000000003_ses-1"]
    assert (ped.DATASET_NAME, adult.DATASET_NAME) == ("hsp_i0003_pediatric", "hsp_i0003_adult")
    assert ds.get_subject_metadata("sub-I0003000000002_ses-1")["missing_channels"] == []
    with pytest.raises(ValueError):
        _ped(i0003_root, tmp_path, cohort="elderly")


def test_variants_share_one_cache(challenge_root, i0003_root, tmp_path):
    cache = tmp_path / "shared"
    mk = lambda **kw: HSPChallengeDataset(root=str(challenge_root), cache_dir=str(cache), channels=["EEG"],
                                          sequence_length=3, trim_excess_wake=False, min_duration_hours=0.0, **kw)
    full, ci, caisr = mk(), mk(group="CI"), mk(annotations="caisr")
    assert (ci.DATASET_NAME, ci.cache_name, ci.labels_cache_name) == ("hsp_challenge_ci", "hsp_challenge", "hsp_challenge")
    assert (caisr.cache_name, caisr.labels_cache_name) == ("hsp_challenge", "hsp_challenge_caisr")
    full[0]; ci[0]; caisr[0]
    roots = sorted(p.name for p in (cache / "v1").iterdir())
    assert roots == ["hsp_challenge", "hsp_challenge_caisr"]
    assert not (cache / "v1" / "hsp_challenge_caisr" / "signals").exists()
    ped = _ped(i0003_root, cache, cohort="pediatric")
    assert ped.cache_name == "hsp_i0003" and ped.DATASET_NAME == "hsp_i0003_pediatric"


def test_i0003_wrapped_stamps_and_shifted_grid(tmp_path):
    """Rows before the clock origin are 2**32 - n; the signal origin comes from the events."""
    root = tmp_path / "hsp-i0003"
    root.mkdir()
    step = FS * 30
    _make_night(root, "000000011", 1, grid_shift=-2 * step + 7 * FS)  # grid 7 s after signal start
    ds = _ped(root, tmp_path, min_scored_fraction=0.0)
    spec = ds._subjects[0]
    assert ds._time_base(spec, ds._stage_rows(spec)) == (1000.0, FS)
    assert ds._read_subject_labels(spec).tolist() == [0, 1, 2, 3, 3, 4, -1, -1, 2, -1]
    arousal = next(e for e in ds._read_subject_events(spec) if e.type == "arousal")
    assert arousal.onset_sec == pytest.approx(65.0)


def test_read_raw_hsp(challenge_root, i0003_root, tmp_path):
    ped = _ped(i0003_root, tmp_path)
    sid = "sub-I0003000000002_ses-1"
    raw = ped.read_raw(sid)
    eeg = next(c for c in raw.values() if c.modality == "EEG")
    assert eeg.fs == FS and eeg.data.shape[0] == 300 * FS and "-" in eeg.name
    assert abs(float(np.max(eeg.data)) - 50.0) < 0.5  # µV, untouched by any pipeline
    only = ped.read_raw(sid, channels=["EOG"])
    assert [c.modality for c in only.values()] == ["EOG"]
    ch = _challenge(challenge_root, tmp_path)
    r = ch.read_raw(0)
    assert len(r) == 1 and next(iter(r.values())).request == "EEG"
