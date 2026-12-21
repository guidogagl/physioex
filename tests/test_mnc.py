"""NSRR MNC: Luna XML parser, cohort discovery, xlsx metadata, named split."""
import tempfile
import zipfile
from pathlib import Path

import pytest

from physioex.data.datasets import REGISTRY
from physioex.data.datasets.mnc import (
    MNC_COHORTS,
    MNCDataset,
    load_mnc_metadata,
    normalise_id,
)
from physioex.data.readers.annotations import parse_luna_xml
from physioex.data.cache_v2.profiles.eeg_multi_channels import DATASET_CONFIGS

STAGES = [0, 1, 2, 3, 4, 2, 0, 4]
_CLASS = {0: "wake", 1: "NREM1", 2: "NREM2", 3: "NREM3", 4: "REM"}


def _luna(instances, dur):
    body = "".join(
        f'<Instance class="{c}"><Name>x</Name><Start>{s}</Start><Duration>{d}</Duration></Instance>'
        for s, d, c in instances
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?><Annotations><SoftwareVersion>luna</SoftwareVersion>'
        f"<StartTime>22.00.00</StartTime><DurationSeconds>{dur}</DurationSeconds>"
        f"<EpochLength>30</EpochLength><Instances>{body}</Instances></Annotations>"
    )


def _subject(
    cdir: Path, stem: str, ch=("C3", "C4", "E1", "cchin"), xml=True, stages=STAGES
):
    from tests.factories.edf import write_fake_edf

    cdir.mkdir(parents=True, exist_ok=True)
    write_fake_edf(
        cdir / f"{stem}-nsrr.edf",
        n_channels=len(ch),
        duration_sec=30 * len(stages),
        fs_per_channel=[128] * len(ch),
        channel_names=list(ch),
    )
    if xml:
        inst = [(30 * i, 30, _CLASS[s]) for i, s in enumerate(stages)]
        (cdir / f"{stem}-nsrr.xml").write_text(_luna(inst, 30 * len(stages)))


def _xlsx(path: Path, rows):
    """Minimal xlsx with inline strings (what load_mnc_metadata must read)."""

    def cell(ci, ri, v):
        col = chr(65 + ci)
        return f'<c r="{col}{ri}" t="inlineStr"><is><t>{v}</t></is></c>'

    sheet = "".join(
        f'<row r="{ri}">'
        + "".join(cell(ci, ri, v) for ci, v in enumerate(r))
        + "</row>"
        for ri, r in enumerate(rows, start=1)
    )
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "xl/worksheets/sheet1.xml",
            f'<worksheet xmlns="{ns}"><sheetData>{sheet}</sheetData></worksheet>',
        )


HEADER = [
    "ID",
    "Cohort",
    "Diagnosis",
    "Label",
    "Used for sleep scoring training",
    "Used for sleep scoring test",
    "Used for narco training",
    "Used for narco testing sample 1",
    "used for narolepsy testing sample 2",
    "CSF hypocretin-1",
    "DQ0602",
]


def test_registered():
    assert REGISTRY["mnc"] is MNCDataset
    for c in MNC_COHORTS:
        assert DATASET_CONFIGS[f"mnc_{c}"].extra_kwargs == {"cohort": c}


def test_unknown_cohort_raises(tmp_path):
    with pytest.raises(ValueError, match="cohort"):
        MNCDataset(root=str(tmp_path), cohort="khc")


def test_luna_parser(tmp_path):
    p = tmp_path / "a.xml"
    # onset-indexed, NREM4 -> N3, blank/9/NaN -> -1, gap stays -1, length from DurationSeconds
    inst = [
        (0, 30, "wake"),
        (60, 30, "NREM4"),
        (90, 60, "REM"),
        (150, 30, " "),
        (180, 30, "9"),
        (210, 30, "NaN"),
    ]
    p.write_text(_luna(inst, 270))
    assert parse_luna_xml(p).tolist() == [0, -1, 3, 4, 4, -1, -1, -1, -1]
    p.write_text(_luna([(0, 30, "Movement")], 30))
    with pytest.raises(ValueError, match="unknown stage class"):
        parse_luna_xml(p)


def test_normalise_id():
    assert normalise_id("Sub004") == normalise_id("Sub04-nsrr") == "sub4"
    assert normalise_id("SSC_4708_1") == "ssc_4708_1"
    assert normalise_id("CHC001") == "chc001"


def test_discovery_and_metadata(tmp_path):
    _subject(tmp_path / "ssc", "ssc_1000_1")
    _subject(tmp_path / "ssc", "ssc_1001_1", xml=False)  # no hypnogram -> not listed
    _subject(tmp_path / "dhc" / "test" / "controls", "Sub04")
    _subject(tmp_path / "dhc" / "training", "N0020")
    _xlsx(
        tmp_path / "cohorts_deid.xlsx",
        [
            HEADER,
            [
                "SSC_1000_1",
                "SSC",
                "'T1 NARCOLEPSY'",
                "1",
                "0",
                "1",
                "1",
                "0",
                "0",
                "12.5",
                "1",
            ],
            [
                "Sub004",
                "DHC",
                "'NON-NARCOLEPSY CONTROL'",
                "0",
                "0",
                "0",
                "1",
                "0",
                "0",
                ".",
                ".",
            ],
            [
                "WSC",
                "WSC",
                "'OTHER HYPERSOMNIA'",
                "0",
                "0",
                "0",
                "1",
                "0",
                "0",
                ".",
                ".",
            ],
            [
                "WSC",
                "WSC",
                "'OTHER HYPERSOMNIA'",
                "0",
                "0",
                "0",
                "1",
                "0",
                "0",
                ".",
                ".",
            ],
        ],
    )
    meta = load_mnc_metadata(tmp_path / "cohorts_deid.xlsx")
    assert set(meta) == {("ssc", "ssc_1000_1"), ("dhc", "sub4")}

    ssc = MNCDataset(
        root=str(tmp_path), cohort="ssc", channels=["EEG"], sequence_length=4
    )
    assert [s.subject_id for s in ssc._subjects] == ["ssc_1000_1"]
    m = ssc.get_subject_metadata("ssc_1000_1")
    assert (
        m["diagnosis"] == "T1 NARCOLEPSY"
        and m["csf_hypocretin"] == 12.5
        and m["dq0602"] == 1
    )
    assert ssc.get_splits(split="stephansen2018") == ([], [], ["ssc_1000_1"])

    dhc = MNCDataset(
        root=str(tmp_path), cohort="dhc", channels=["EEG"], sequence_length=4
    )
    assert sorted(s.subject_id for s in dhc._subjects) == ["N0020", "Sub04"]
    m = dhc.get_subject_metadata("Sub04")
    assert m["group"] == "test/controls" and m["csf_hypocretin"] is None
    assert "diagnosis" not in dhc.get_subject_metadata("N0020")
    with pytest.raises(ValueError, match="only the SSC"):
        dhc.get_splits(split="stephansen2018")


def test_channel_resolution(tmp_path):
    _subject(
        tmp_path / "cnc",
        "chp001",
        ch=("C4", "E2", "cchin_l", "ECG1_2", "thorax", "abdomen"),
    )
    ds = MNCDataset(
        root=str(tmp_path),
        cohort="cnc",
        channels=["EEG", "EOG", "EMG", "ECG", "THX", "ABD", {"name": ("C4", "E2")}],
        sequence_length=4,
    )
    names = [r.physical for r in ds._resolved["chp001"]]
    assert names == ["C4", "E2", "cchin_l", "ECG1_2", "thorax", "abdomen", ("C4", "E2")]


def test_end_to_end_labels(tmp_path):
    _subject(tmp_path / "cnc", "chc001")
    with tempfile.TemporaryDirectory() as cache:
        ds = MNCDataset(
            root=str(tmp_path),
            cohort="cnc",
            channels=["EEG"],
            pipelines="seqsleepnet",
            sequence_length=4,
            cache_dir=cache,
        )
        assert ds._resolved["chc001"][0].physical == "C3"
        assert ds[0]["labels"].tolist() == STAGES[:4]
        assert ds[len(ds) - 1]["labels"].tolist() == STAGES[-4:]
        assert ds[0]["subject"]["dataset"] == "mnc_cnc"


def test_ssc_label_shift(tmp_path):
    from tests.factories.edf import write_fake_edf

    for cohort, stem in (("ssc", "ssc_2000_1"), ("cnc", "chp002")):
        _subject(tmp_path / cohort, stem)
        # duration 245 s: not a whole number of epochs -> SSC rule applies
        write_fake_edf(
            tmp_path / cohort / f"{stem}-nsrr.edf",
            n_channels=1,
            duration_sec=245,
            fs_per_channel=[128],
            channel_names=["C3"],
        )
    _subject(tmp_path / "ssc", "ssc_2001_1")  # 240 s: whole epochs, no shift
    ssc = MNCDataset(
        root=str(tmp_path), cohort="ssc", channels=["EEG"], sequence_length=4
    )
    by = {s.subject_id: s for s in ssc._subjects}
    assert ssc._read_subject_labels(by["ssc_2000_1"]).tolist() == [-1] + STAGES[:-1]
    assert ssc._read_subject_labels(by["ssc_2001_1"]).tolist() == STAGES
    raw = MNCDataset(
        root=str(tmp_path),
        cohort="ssc",
        ssc_label_shift="none",
        channels=["EEG"],
        sequence_length=4,
    )
    assert raw.DATASET_NAME == "mnc_ssc_unshifted"
    assert raw._read_subject_labels(by["ssc_2000_1"]).tolist() == STAGES
    cnc = MNCDataset(
        root=str(tmp_path), cohort="cnc", channels=["EEG"], sequence_length=4
    )
    assert cnc._read_subject_labels(cnc._subjects[0]).tolist() == STAGES


def test_edf_open_path_repairs_na_start_time(tmp_path, monkeypatch):
    import pyedflib

    from physioex.data.readers.edf import edf_open_path, probe_edf_header
    from tests.factories.edf import write_fake_edf

    monkeypatch.setenv("PHYSIOEX_CACHE_DIR", str(tmp_path / "cache"))
    good = tmp_path / "good.edf"
    write_fake_edf(
        good, n_channels=1, duration_sec=60, fs_per_channel=[100], channel_names=["C3"]
    )
    assert edf_open_path(good) == good
    bad = tmp_path / "bad.edf"
    data = bytearray(good.read_bytes())
    data[176:184] = b"NA      "
    bad.write_bytes(bytes(data))
    with pytest.raises(OSError):
        pyedflib.EdfReader(str(bad))
    fixed = edf_open_path(bad)
    assert fixed != bad and fixed.parent == tmp_path / "cache" / "edf_repaired"
    assert bad.read_bytes()[176:184] == b"NA      "  # raw untouched
    assert edf_open_path(bad) == fixed  # reused
    assert probe_edf_header(bad).duration_sec == 60
