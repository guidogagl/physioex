"""NSRR PATS: Luna .annot parser, visit discovery, CSV metadata, end to end."""
import tempfile
from pathlib import Path

import pyedflib
import pytest

from physioex.data.datasets import REGISTRY
from physioex.data.datasets.pats import PATS_VISITS, PATSDataset
from physioex.data.readers.annotations import parse_luna_annot
from physioex.data.cache_v2.profiles.eeg_multi_channels import DATASET_CONFIGS

STAGES = [0, 1, 2, 3, 4, 2, 0, 4]
_CLASS = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "R", -1: "?"}
HEADER = "class\tinstance\tchannel\tstart\tstop\tmeta\n"


def _hms(sec):
    sec %= 86400
    s = sec % 60
    return f"{int(sec // 3600):02d}:{int(sec % 3600 // 60):02d}:{s:04.1f}"


def _annot(path: Path, start_sec, stages, events=True, offset=0.0):
    rows = []
    for i, s in enumerate(stages):
        t = start_sec + offset + 30 * i
        rows.append(f"{_CLASS[s]}\t{_CLASS[s]}\t.\t{_hms(t)}\t{_hms(t + 30)}\t.\n")
        if events and i == 1:
            rows.append(f"arousal\t.\t.\t{_hms(t + 3.3)}\t{_hms(t + 8)}\t.\n")
            rows.append(f"desat\t.\t.\t{_hms(t + 12)}\t{_hms(t + 40)}\t.\n")
    rows.insert(0, f"lights_off\t.\t.\t{_hms(start_sec)}\t{_hms(start_sec)}\t.\n")
    path.write_text(HEADER + "".join(rows))


def _subject(root: Path, sid: str, visit: str, ch=("C3_M2", "C4_M1", "LOC", "EMG")):
    from tests.factories.edf import write_fake_edf

    psg = root / "polysomnography"
    psg.mkdir(parents=True, exist_ok=True)
    edf = psg / f"pats-{sid}-{visit}.edf"
    write_fake_edf(
        edf,
        n_channels=len(ch),
        duration_sec=30 * len(STAGES),
        fs_per_channel=[200] * len(ch),
        channel_names=list(ch),
    )
    with pyedflib.EdfReader(str(edf)) as f:
        dt = f.getStartdatetime()
    _annot(
        edf.with_suffix(".annot"), dt.hour * 3600 + dt.minute * 60 + dt.second, STAGES
    )


def _csvs(root: Path):
    d = root / "datasets"
    d.mkdir(parents=True, exist_ok=True)
    (d / "pats-harmonized-dataset-0.1.0.csv").write_text(
        "nsrrid,timepoint,nsrr_age,nsrr_sex,nsrr_ahi_hp3r_aasm15\n"
        "800003,0,,male,3.5\n"
        "800003,1,5,male,\n"
        "800003,3,6,male,1.2\n"
        "800022,0,9,female,7.0\n"
    )
    (d / "pats-dataset-0.1.0.csv").write_text(
        "public_subject_id,public_site_id,timepoint,studyinfo_randomized_arm,"
        "psg_reliable_stage23\n"
        "800003,2,0,,0\n"
        "800003,2,1,1,\n"
        "800003,2,3,,1\n"
        "800022,4,0,,1\n"
    )


def test_registered():
    assert REGISTRY["pats"] is PATSDataset
    for v in PATS_VISITS:
        assert DATASET_CONFIGS[f"pats_{v}"].extra_kwargs == {"visit": v}


def test_unknown_visit_raises(tmp_path):
    with pytest.raises(ValueError, match="Unknown visit"):
        PATSDataset(root=str(tmp_path), visit="month06")


def test_annot_parser_midnight_and_gaps(tmp_path):
    p = tmp_path / "a.annot"
    start = 23 * 3600 + 59 * 60  # 23:59:00, night crosses midnight
    _annot(p, start, [0, 2, -1, 4])
    assert parse_luna_annot(p, start).tolist() == [0, 2, -1, 4]
    # EDF longer than the scored part: trailing epochs stay -1.
    assert parse_luna_annot(p, start, duration_sec=185).tolist() == [
        0,
        2,
        -1,
        4,
        -1,
        -1,
    ]
    # Scoring starting one epoch after the EDF start.
    _annot(p, start, [0, 2, 4], offset=30)
    assert parse_luna_annot(p, start, duration_sec=120).tolist() == [-1, 0, 2, 4]
    # Gap: a missing row leaves -1.
    p.write_text(
        HEADER + "W\tW\t.\t00:00:00\t00:00:30\t.\nR\tR\t.\t00:01:00\t00:01:30\t.\n"
    )
    assert parse_luna_annot(p, 0.0).tolist() == [0, -1, 4]


def test_annot_parser_rejects_unknown_class(tmp_path):
    p = tmp_path / "a.annot"
    p.write_text(HEADER + "N4\tN4\t.\t00:00:00\t00:00:30\t.\n")
    with pytest.raises(ValueError, match="unknown class 'N4'"):
        parse_luna_annot(p, 0.0)
    p.write_text("start\tstop\n")
    with pytest.raises(ValueError, match="not a Luna"):
        parse_luna_annot(p, 0.0)


def test_discovery_and_metadata(tmp_path):
    _csvs(tmp_path)
    _subject(tmp_path, "800003", "baseline")
    _subject(tmp_path, "800022", "baseline")
    _subject(tmp_path, "800003", "followup")
    # EDF without .annot is skipped.
    (tmp_path / "polysomnography" / "pats-800022-followup.edf").write_bytes(b"")

    base = PATSDataset(root=str(tmp_path), channels=["EEG"], sequence_length=4)
    assert base.DATASET_NAME == "pats_baseline"
    assert [s.subject_id for s in base._subjects] == [
        "pats-800003-baseline",
        "pats-800022-baseline",
    ]
    m = base.get_subject_metadata("pats-800003-baseline")
    assert m["nsrr_ahi_hp3r_aasm15"] == 3.5 and m["public_site_id"] == 2
    assert m["studyinfo_randomized_arm"] == 1
    # Screening PSG has no age: taken from timepoint 1 (baseline visit).
    assert m["age_timepoint"] == 1 and m["psg_reliable_stage23"] == 0
    assert base.subject_metadata("pats-800003-baseline")["age"] == 5
    assert base.subject_metadata("pats-800022-baseline")["sex"] == "F"

    fu = PATSDataset(
        root=str(tmp_path), visit="followup", channels=["EEG"], sequence_length=4
    )
    assert [s.subject_id for s in fu._subjects] == ["pats-800003-followup"]
    m = fu.subject_metadata("pats-800003-followup")
    assert m["age"] == 6 and m["sex"] == "M"
    mf = fu.get_subject_metadata("pats-800003-followup")
    assert mf["age_timepoint"] == 3 and mf["psg_reliable_stage23"] == 1
    assert (
        fu.get_subject_metadata("pats-800003-followup")["nsrr_ahi_hp3r_aasm15"] == 1.2
    )

    only = PATSDataset(
        root=str(tmp_path),
        channels=["EEG"],
        sequence_length=4,
        exclude_subjects=["pats-800022-baseline"],
    )
    assert [s.subject_id for s in only._subjects] == ["pats-800003-baseline"]


def test_channel_resolution(tmp_path):
    _subject(
        tmp_path,
        "800105",
        "baseline",
        ch=("C4_M1", "ROC", "EMG", "ECG", "pleth", "thorax", "abdomen"),
    )
    ds = PATSDataset(
        root=str(tmp_path),
        channels=["EEG", "EOG", "EMG", "ECG", "PPG", "THX", "ABD"],
        sequence_length=4,
    )
    names = [r.physical for r in ds._resolved["pats-800105-baseline"]]
    assert names == ["C4_M1", "ROC", "EMG", "ECG", "pleth", "thorax", "abdomen"]


def test_end_to_end_labels(tmp_path):
    _subject(tmp_path, "800003", "baseline")
    with tempfile.TemporaryDirectory() as cache:
        ds = PATSDataset(
            root=str(tmp_path),
            channels=["EEG"],
            pipelines="seqsleepnet",
            sequence_length=4,
            cache_dir=cache,
        )
        assert ds._resolved["pats-800003-baseline"][0].physical == "C3_M2"
        assert ds[0]["labels"].tolist() == STAGES[:4]
        assert ds[len(ds) - 1]["labels"].tolist() == STAGES[-4:]
        assert ds[0]["subject"]["dataset"] == "pats_baseline"


def test_unit_scaling_of_pats_dimensions():
    from physioex.data.readers.edf import _unit_scale_to_uv

    # PATS EDFs declare "MV" (millivolts, upper case) or "UV".
    assert _unit_scale_to_uv("MV") == 1000.0
    assert _unit_scale_to_uv("UV") == 1.0
