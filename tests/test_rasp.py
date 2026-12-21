"""NSRR RASP: seconds-mode Luna parser, gap-aware EDF+D reader, flat channels, sites, splits."""
from pathlib import Path

import numpy as np
import pyedflib
import pytest

from physioex.data.datasets import REGISTRY
from physioex.data.datasets.rasp import RASP_SITES, RASPDataset, _join_key
from physioex.data.readers.annotations import (
    luna_annot_stage_phase,
    parse_luna_annot_seconds,
)
from physioex.data.readers.edf import (
    GapAwareEdfReader,
    flat_channel_labels,
    edf_open_path,
    open_edf,
    resolve_channels,
)
from physioex.data.cache_v2.profiles.eeg_multi_channels import DATASET_CONFIGS

HEADER = "class\tinstance\tchannel\tstart\tstop\tmeta\n"
_CLASS = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "R", -1: "?"}


# ---------------------------------------------------------------------------
# Fixtures: a minimal 16-bit EDF / EDF+ writer (EDF+D needs hand-made TALs)
# ---------------------------------------------------------------------------


def write_edf(path, signals, record_sec=1.0, onsets=None, plus=None):
    """signals: list of (label, fs, data[µV], pmin, pmax).  ``onsets`` (one per
    record) makes an EDF+ file with an annotation signal; ``plus`` is
    ``"EDF+C"`` or ``"EDF+D"``."""
    n_rec = int(round(len(signals[0][2]) / (signals[0][1] * record_sec)))
    sigs = [
        (lab, int(round(fs * record_sec)), np.asarray(x, float), lo, hi)
        for lab, fs, x, lo, hi in signals
    ]
    annot_spr = 30
    if onsets is not None:
        sigs.append(("EDF Annotations", annot_spr, None, -1.0, 1.0))
    ns = len(sigs)

    def f(v, w):
        return str(v)[:w].ljust(w).encode("latin-1")

    head = b"0       " + f("X X X X", 80) + f("Startdate X X X X", 80)
    head += b"01.01.20" + b"22.00.00" + f(256 + 256 * ns, 8)
    head += (
        f(plus or "", 44)
        + f(n_rec, 8)
        + f(record_sec if record_sec != int(record_sec) else int(record_sec), 8)
        + f(ns, 4)
    )
    head += b"".join(f(s[0], 16) for s in sigs)
    head += b"".join(f("", 80) for _ in sigs)
    head += b"".join(f("" if s[2] is None else "uV", 8) for s in sigs)
    head += b"".join(f(s[3], 8) for s in sigs)
    head += b"".join(f(s[4], 8) for s in sigs)
    head += b"".join(f(-32768, 8) for _ in sigs)
    head += b"".join(f(32767, 8) for _ in sigs)
    head += b"".join(f("", 80) for _ in sigs)
    head += b"".join(f(s[1], 8) for s in sigs)
    head += b"".join(f("", 32) for _ in sigs)
    body = []
    for k in range(n_rec):
        for lab, spr, x, lo, hi in sigs:
            if x is None:
                tal = f"+{onsets[k]:.6f}\x14\x14\x00".encode()
                body.append(np.frombuffer(tal.ljust(2 * spr, b"\x00"), "<i2"))
                continue
            seg = x[k * spr : (k + 1) * spr]
            d = (
                np.round((seg - lo) / (hi - lo) * 65535 - 32768)
                if hi != lo
                else np.zeros(spr)
            )
            body.append(np.clip(d, -32768, 32767).astype("<i2"))
    Path(path).write_bytes(head + np.concatenate(body).tobytes())


def write_annot(path, rows, notes=True):
    """rows: (class, onset_sec); every stage row is 30 s."""
    lines = [HEADER]
    if notes:
        lines.append("edf_annot\tStart_Recording\t.\t0.3\t0.3\t.\n")
        lines.append("edf_annot\tLights_off\t.\t.\t.\t.\n")
    for c, t in rows:
        lines.append(f"{c}\t{c}\t.\t{t:.3f}\t{t + 30:.3f}\t.\n")
    Path(path).write_text("".join(lines))


def ramp(n, fs, scale=50.0, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(0, scale, n), -400, 400)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def test_registered():
    assert REGISTRY["rasp"] is RASPDataset
    for s in RASP_SITES:
        assert DATASET_CONFIGS[f"rasp_{s}"].extra_kwargs == {"site": s}


def test_unknown_site_raises(tmp_path):
    with pytest.raises(ValueError, match="Unknown site"):
        RASPDataset(root=str(tmp_path), site="tch")


def test_join_key():
    assert _join_key("NIMH-9001-301BBB") == "NIMH-9001-301"
    assert _join_key("NIMH-9001-301B") == "NIMH-9001-301"
    assert _join_key("patinet90") == "patient90"
    assert _join_key("BCH900-z") == "BCH900-z"


# ---------------------------------------------------------------------------
# Seconds-mode Luna parser
# ---------------------------------------------------------------------------


def test_parser_unscored_classes_keep_their_slot(tmp_path):
    p = tmp_path / "a.annot"
    stages = ["W", "NR", "N2", "?", "N3", "N_A", "R"]
    write_annot(p, [(c, 30 * i) for i, c in enumerate(stages)])
    y = parse_luna_annot_seconds(p, duration_sec=30 * len(stages))
    assert y.tolist() == [0, -1, 2, -1, 3, -1, 4]


def test_parser_unknown_class_raises(tmp_path):
    p = tmp_path / "a.annot"
    write_annot(p, [("W", 0), ("S2", 30)])
    with pytest.raises(ValueError, match="unknown class"):
        parse_luna_annot_seconds(p, duration_sec=60)


def test_parser_offgrid_and_duplicate_rows(tmp_path):
    p = tmp_path / "a.annot"
    rows = [
        ("W", 0.3),
        ("N2", 30.3),
        ("R", 47.5),
        ("N2", 60.3),
        ("N3", 61.0),
        ("N2", 90.3),
    ]
    write_annot(p, rows)
    # origin 0.3: R at 47.5 is 17.2 s off the grid (dropped); N3 at 61.0 and N2 at
    # 60.3 share slot 2, the on-grid N2 wins.
    y = parse_luna_annot_seconds(p, duration_sec=150.3, origin_sec=0.3)
    assert y.tolist() == [0, 2, 2, 2, -1]
    # Without the origin every row is 0.3 s off: still within tolerance.
    assert parse_luna_annot_seconds(p, duration_sec=150)[:4].tolist() == [0, 2, 2, 2]


def test_stage_phase_uses_the_modal_grid(tmp_path):
    p = tmp_path / "a.annot"
    # first row off the grid; the rest at phase 22.7 s from ref 0.4
    rows = [("W", 5.0)] + [("W", 0.4 + 22.7 + 30 * i) for i in range(1, 6)]
    write_annot(p, rows)
    ph = luna_annot_stage_phase(p, ref_sec=0.4)
    assert ph == pytest.approx(22.7 - 30, abs=1e-6)


def test_parser_origin_shift_keeps_alignment(tmp_path):
    p = tmp_path / "a.annot"
    write_annot(p, [(c, 100.0 + 30 * i) for i, c in enumerate(["W", "N1", "N2"])])
    y = parse_luna_annot_seconds(p, duration_sec=90, origin_sec=100.0)
    assert y.tolist() == [0, 1, 2]


# ---------------------------------------------------------------------------
# Gap-aware reader
# ---------------------------------------------------------------------------


def _two_signals(n_sec, fs=(100, 50)):
    return [
        ("C3", fs[0], ramp(n_sec * fs[0], fs[0], seed=1), -500.0, 500.0),
        ("ECG", fs[1], ramp(n_sec * fs[1], fs[1], seed=2), -1000.0, 1000.0),
    ]


@pytest.mark.parametrize("plus", [None, "EDF+C"])
def test_gap_aware_equals_pyedflib_on_contiguous(tmp_path, plus):
    p = tmp_path / "c.edf"
    sigs = _two_signals(60)
    write_edf(
        p,
        sigs,
        record_sec=2.0,
        onsets=None if plus is None else [2.0 * k for k in range(30)],
        plus=plus,
    )
    with pyedflib.EdfReader(str(p)) as a, GapAwareEdfReader(p) as b:
        assert a.getSignalLabels() == b.getSignalLabels()
        assert b.gaps_sec == []
        for i in range(a.signals_in_file):
            assert a.getSampleFrequency(i) == b.getSampleFrequency(i)
            assert np.array_equal(a.readSignal(i), b.readSignal(i))
            assert np.array_equal(a.readSignal(i, 130, 77), b.readSignal(i, 130, 77))
        assert float(a.getFileDuration()) == pytest.approx(b.getFileDuration())


def test_gap_aware_places_records_on_the_clock(tmp_path):
    p = tmp_path / "d.edf"
    fs = 10
    # 6 records of 2 s; a 5 s pause after record 2, a 3.3 s pause after record 4
    onsets = [0.5, 2.5, 4.5, 11.5, 13.5, 18.8]
    x = np.repeat(np.arange(1, 7, dtype=float) * 10, 2 * fs)
    write_edf(
        p, [("C3", fs, x, -100.0, 100.0)], record_sec=2.0, onsets=onsets, plus="EDF+D"
    )
    with pytest.raises(OSError):
        pyedflib.EdfReader(str(p))
    with GapAwareEdfReader(p) as f:
        y = f.readSignal(0)
        assert f.getFileDuration() == pytest.approx(20.3)
        assert f.gaps_sec == [(6.0, 11.0), (15.0, 18.3)]
        assert len(y) == 203
        lvl = np.round(y).astype(int)
        assert np.all(lvl[0:20] == 10) and np.all(lvl[40:60] == 30)
        assert np.all(y[60:110] == 0)  # gap
        assert np.all(lvl[110:130] == 40) and np.all(lvl[150:183] == 0)
        assert np.all(lvl[183:203] == 60)
    # origin before the first record pads zeros, reported as a gap
    with GapAwareEdfReader(p, origin_sec=-1.5) as f:
        assert f.gaps_sec[0] == (0.0, 2.0)
        assert np.all(f.readSignal(0)[:20] == 0)
    assert isinstance(open_edf(p, gap_aware=True), GapAwareEdfReader)


def test_flat_channel_with_valid_range(tmp_path):
    p = tmp_path / "f.edf"
    n = 600
    write_edf(
        p,
        [
            ("Pleth", 10, np.zeros(n * 10), -100.0, 100.0),  # valid range, flat
            ("PWAVE", 10, ramp(n * 10, 10), -500.0, 500.0),
            ("CHEST", 10, ramp(n * 10, 10, seed=3), -500.0, 500.0),
        ],
    )
    with pyedflib.EdfReader(str(p)) as f:
        assert flat_channel_labels(f, window_sec=10) == ["Pleth"]


# ---------------------------------------------------------------------------
# Dataset: sites, metadata, channels, labels, splits
# ---------------------------------------------------------------------------

STAGES = ["W", "N1", "N2", "N3", "R", "N2", "W", "R"]


def _csv(root):
    d = root / "original"
    d.mkdir(parents=True, exist_ok=True)
    (d / "rasp-dataset-0.1.0.pre.csv").write_text(
        "nsrrid,encounter,edfid,siteid,typical,age_years,sex_mf,diagnosis_1,dx_asd,dx_trisomy21\n"
        "K1,1,NIMH-9001-301B.edf,nimh,0,5.5,m,x,1,0\n"
        "K1,2,NIMH-9001-302.edf,nimh,0,6.5,m,x,1,0\n"
        "K2,1,NIMH-9002-301BBB.edf,nimh,1,4.0,f,,0,0\n"
        "K3,1,NIMH-9003-301.edf,nimh,1,3.0,f,,0,0\n"
        "B1,1,BCH900-z.edf,bch,0,0.2,f,x,0,0\n"
        "P90,1,patient90.edf,nyu,0,7.0,m,x,0,0\n"
    )


def _nih(root, stem, eeg_only=False, stages=True):
    d = root / "original" / "nih"
    d.mkdir(parents=True, exist_ok=True)
    n = 30 * len(STAGES)
    if eeg_only:
        sigs = [
            (c, 50, ramp(n * 50, 50, seed=i), -500.0, 500.0)
            for i, c in enumerate(["F3", "F7", "F8", "C3", "C4", "O1"])
        ]
    else:
        sigs = [
            (c, 50, ramp(n * 50, 50, seed=i), -500.0, 500.0)
            for i, c in enumerate(
                ["C3_A2", "C4_A1", "LOC_A2", "ROC_A1", "Chin_1_Chin_2", "EKG"]
            )
        ]
    write_edf(d / f"{stem}.edf", sigs, record_sec=5.0)
    write_annot(
        d / f"{stem}.annot",
        [(c, 30 * i) for i, c in enumerate(STAGES)] if stages else [],
        notes=False,
    )


def _bch(root, stem="BCH900-z", phase=0.287):
    d = root / "original" / "bch"
    d.mkdir(parents=True, exist_ok=True)
    n = 30 * len(STAGES)
    fs = 20
    sigs = [
        (
            "DEADRANGE",
            fs,
            np.zeros(n * fs),
            0.0,
            0.0,
        ),  # pmin == pmax: dead in the header
        ("PPG", fs, np.zeros(n * fs), -100.0, 100.0),  # valid range, flat all night
        ("C3", fs, ramp(n * fs, fs, seed=1), -500.0, 500.0),
        ("C4", fs, ramp(n * fs, fs, seed=2), -500.0, 500.0),
        ("M1", fs, ramp(n * fs, fs, seed=3), -500.0, 500.0),
        ("M2", fs, ramp(n * fs, fs, seed=4), -500.0, 500.0),
        ("LOC", fs, ramp(n * fs, fs, seed=5), -500.0, 500.0),
        ("ROC", fs, ramp(n * fs, fs, seed=6), -500.0, 500.0),
        ("CHIN1", fs, ramp(n * fs, fs, seed=7), -500.0, 500.0),
        ("CHIN2", fs, ramp(n * fs, fs, seed=8), -500.0, 500.0),
        ("ECGL", fs, ramp(n * fs, fs, seed=20), -1000.0, 1000.0),
        ("ECGR", fs, ramp(n * fs, fs, seed=21), -1000.0, 1000.0),
        ("Pleth", fs, np.zeros(n * fs), -100.0, 100.0),  # flat on this night
        ("PWAVE", fs, ramp(n * fs, fs, seed=9), -500.0, 500.0),
        ("CHEST", fs, ramp(n * fs, fs, seed=10), -500.0, 500.0),
        ("ABD", fs, ramp(n * fs, fs, seed=11), -500.0, 500.0),
        ("RLEG", fs, ramp(n * fs, fs, seed=12), -500.0, 500.0),
        ("LLEG", fs, ramp(n * fs, fs, seed=13), -500.0, 500.0),
    ]
    write_edf(d / f"{stem}.edf", sigs, record_sec=0.5)
    rows = [(c, phase + 30 * i) for i, c in enumerate(STAGES[:-1])] + [
        ("NR", phase + 30 * 7)
    ]
    write_annot(d / f"{stem}.annot", rows)


def _nyu_discontinuous(root, stem="patinet90"):
    """EDF+D: records of 2 s at onsets 0.5 + 2k, with a 64-s pause after 60 s;
    stage grid on the first record (phase 0)."""
    d = root / "original" / "nyu"
    d.mkdir(parents=True, exist_ok=True)
    fs = 10
    rec = 2.0
    onsets = [0.5 + 2 * k for k in range(30)] + [0.5 + 124 + 2 * k for k in range(60)]
    n_rec = len(onsets)
    c3 = np.concatenate(
        [np.full(int(rec * fs), 10.0 * (1 + k % 5)) for k in range(n_rec)]
    )
    sigs = [
        ("C3", fs, c3, -500.0, 500.0),
        ("M2", fs, np.zeros(n_rec * int(rec * fs)), -500.0, 500.0),
        ("C4", fs, ramp(n_rec * 20, fs, seed=1), -500.0, 500.0),
        ("M1", fs, ramp(n_rec * 20, fs, seed=2), -500.0, 500.0),
        ("LOC", fs, ramp(n_rec * 20, fs, seed=3), -500.0, 500.0),
        ("ROC", fs, ramp(n_rec * 20, fs, seed=4), -500.0, 500.0),
        ("ECGL", fs, ramp(n_rec * 20, fs, seed=5), -500.0, 500.0),
        ("ECGR", fs, ramp(n_rec * 20, fs, seed=6), -500.0, 500.0),
        ("PLETH", fs, ramp(n_rec * 20, fs, seed=7), -500.0, 500.0),
    ]
    write_edf(d / f"{stem}.edf", sigs, record_sec=rec, onsets=onsets, plus="EDF+D")
    # clock: 0.5 .. 60.5 recorded, 60.5 .. 124.5 pause, 124.5 .. 244.5 recorded
    write_annot(d / f"{stem}.annot", [(_CLASS[i % 5], 0.5 + 30 * i) for i in range(8)])


@pytest.fixture
def rasp_root(tmp_path, monkeypatch):
    monkeypatch.setenv("PHYSIOEX_CACHE_DIR", str(tmp_path / "cache"))
    root = tmp_path / "rasp"
    _csv(root)
    _nih(root, "NIMH-9001-301")
    _nih(root, "NIMH-9001-302")
    _nih(root, "NIMH-9002-301")
    _nih(root, "NIMH-9003-301", eeg_only=True)
    _nih(root, "NIMH-9009-301", stages=False)
    _bch(root)
    _nyu_discontinuous(root)
    return root


def _ds(root, site, **kw):
    return RASPDataset(
        root=str(root),
        site=site,
        channels=["EEG"],
        sequence_length=4,
        cache_enabled=False,
        **kw,
    )


def test_discovery_per_site(rasp_root):
    nih = _ds(rasp_root, "nih")
    assert nih.DATASET_NAME == "rasp_nih"
    assert sorted(s.subject_id for s in nih._subjects) == [
        "NIMH-9001-301",
        "NIMH-9001-302",
        "NIMH-9002-301",
    ]
    with_eeg = _ds(rasp_root, "nih", eeg_only=True)
    assert "NIMH-9003-301" in {s.subject_id for s in with_eeg._subjects}
    assert [s.subject_id for s in _ds(rasp_root, "bch")._subjects] == ["BCH900-z"]
    assert [s.subject_id for s in _ds(rasp_root, "nyu")._subjects] == ["patinet90"]


def test_metadata_join(rasp_root):
    nih = _ds(rasp_root, "nih")
    m = nih.subject_metadata("NIMH-9002-301")  # CSV edfid carries "BBB"
    assert m["age"] == pytest.approx(4.0) and m["sex"] == "F"
    spec = {s.subject_id: s for s in nih._subjects}["NIMH-9001-302"]
    assert (
        spec.external_meta["nsrrid"] == "K1"
        and str(spec.external_meta["encounter"]) == "2"
    )
    nyu = _ds(rasp_root, "nyu")
    assert nyu.subject_metadata("patinet90")["age"] == pytest.approx(7.0)
    assert nyu.subject_metadata("patinet90")["sex"] == "M"


def test_nih_splits_group_by_child(rasp_root):
    nih = _ds(rasp_root, "nih")
    for fold in range(6):
        tr, va, te = nih.get_splits(fold)
        where = {sid: k for k, part in enumerate((tr, va, te)) for sid in part}
        assert where["NIMH-9001-301"] == where["NIMH-9001-302"]
        assert sorted(where) == sorted(s.subject_id for s in nih._subjects)


def test_bch_live_channels_and_index_by_label(rasp_root):
    bch = _ds(rasp_root, "bch")
    spec = bch._subjects[0]
    h = bch._header_for(spec)
    assert "DEADRANGE" in h.dead_channels
    assert {"PPG", "Pleth"} <= set(h.dead_channels)
    assert "Pleth" not in h.available_channels and "PWAVE" in h.available_channels
    rcs = resolve_channels(
        ["ECG", "PPG", "THX", "ABD"],
        h.available_channels,
        h.channel_fs,
        preferences=bch._channel_preferences_for(spec),
        allow_missing=True,
        signal_index=h.edf_index(),
    )
    with pyedflib.EdfReader(str(edf_open_path(spec.edf_path))) as f:
        file_labels = f.getSignalLabels()
    # resolve_channels returns file indices, not positions among the live labels
    assert rcs[0]._indices == (file_labels.index("ECGL"), file_labels.index("ECGR"))
    assert rcs[1]._indices == (file_labels.index("PWAVE"),)
    assert "Pleth" not in h.edf_index() and "DEADRANGE" not in h.edf_index()
    assert [rc.physical if rc else None for rc in rcs] == [
        ("ECGL", "ECGR"),
        "PWAVE",
        "CHEST",
        "ABD",
    ]
    # The pair is read from the right signals although dead ones precede them.
    x, fs = bch._read_subject_channel(spec, rcs[0])
    with pyedflib.EdfReader(str(edf_open_path(spec.edf_path))) as f:
        lab = f.getSignalLabels()
        want = f.readSignal(lab.index("ECGL")) - f.readSignal(lab.index("ECGR"))
    assert fs == 20 and np.allclose(x, want, atol=1e-3)
    rm = bch._clean.get(spec.subject_id) or __import__(
        "physioex.data.cleaning.montage", fromlist=["resolve_montage"]
    ).resolve_montage(bch.CLEAN_MONTAGE, h.available_channels, h.channel_fs)
    assert (
        rm.derivations["leg_r"].label == "RLEG"
        and rm.derivations["leg_l"].label == "LLEG"
    )
    assert rm.derivations["eeg"].label == "C4 - M1"


def test_bch_labels_on_the_fractional_grid(rasp_root):
    bch = _ds(rasp_root, "bch")
    spec = bch._subjects[0]
    assert bch._origin_sec(spec) == pytest.approx(0.287, abs=1e-6)
    # 240 s of signal starting at 0.287 s on the annot clock: 8 epochs, NR -> -1 in its slot
    assert bch._read_subject_labels(spec).tolist() == [0, 1, 2, 3, 4, 2, 0, -1]


def test_nih_eeg_only_night_is_poor(rasp_root):
    from physioex.data.cleaning.montage import resolve_montage

    ds = _ds(rasp_root, "nih", eeg_only=True)
    spec = {s.subject_id: s for s in ds._subjects}["NIMH-9003-301"]
    h = ds._header_for(spec)
    rm = resolve_montage(ds.CLEAN_MONTAGE, h.available_channels, h.channel_fs)
    assert rm.derivations["eeg"].label == "C4" and rm.level == "poor"
    assert rm.derivations["eog"].label == "F7 - F8"
    full = {s.subject_id: s for s in ds._subjects}["NIMH-9001-301"]
    h2 = ds._header_for(full)
    rm2 = resolve_montage(ds.CLEAN_MONTAGE, h2.available_channels, h2.channel_fs)
    assert rm2.derivations["eeg"].label == "C4_A1"
    assert rm2.derivations["chin"].label == "Chin_1_Chin_2"
    assert rm2.derivations["ecg"].label == "EKG"


def test_nyu_discontinuous_timeline(rasp_root):
    nyu = _ds(rasp_root, "nyu")
    spec = nyu._subjects[0]
    assert nyu._origin_sec(spec) == pytest.approx(0.5)
    h = nyu._header_for(spec)
    assert h.duration_sec == pytest.approx(244.0)  # clock length, pause included
    y = nyu._read_subject_labels(spec)
    # epochs 0-1 recorded, 2-4 overlap the pause [60, 124), 5-7 recorded
    assert y.tolist() == [0, 1, -1, -1, -1, 0, 1, 2]
    assert "M2" in h.dead_channels  # all zeros in this fixture: not a live reference
    rc = resolve_channels(
        ["C3"], h.available_channels, h.channel_fs, signal_index=h.edf_index()
    )[0]
    x, fs = nyu._read_subject_channel(spec, rc)
    assert len(x) == 2440
    assert np.all(x[600:1240] == 0)  # the pause reads as zeros
    # record 30 (first after the pause) sits at 124 s: value 10 * (1 + 30 % 5) = 10
    assert np.allclose(x[1240:1260], 10.0, atol=0.1) and np.allclose(
        x[1260:1280], 20.0, atol=0.1
    )
    # every consumer sees the same length: ECG via the cardioresp path too
    ecg = resolve_channels(
        ["ECG"],
        h.available_channels,
        h.channel_fs,
        preferences=nyu._channel_preferences_for(spec),
        signal_index=h.edf_index(),
    )[0]
    assert len(nyu._read_subject_channel(spec, ecg)[0]) == 2440


def test_nyu_grid_before_first_record_pads(tmp_path, monkeypatch):
    """Stage grid 7.3 s before the first record (phase -7.3): sample 0 moves to the grid."""
    monkeypatch.setenv("PHYSIOEX_CACHE_DIR", str(tmp_path / "cache"))
    root = tmp_path / "rasp"
    _csv(root)
    _nyu_discontinuous(root)
    annot = root / "original" / "nyu" / "patinet90.annot"
    write_annot(annot, [(_CLASS[i % 5], 0.5 + 22.7 + 30 * i) for i in range(7)])
    nyu = _ds(root, "nyu")
    spec = nyu._subjects[0]
    assert nyu._origin_sec(spec) == pytest.approx(0.5 - 7.3)
    with nyu._open_edf(spec) as f:
        assert f.gaps_sec[0] == pytest.approx((0.0, 7.3))
    y = nyu._read_subject_labels(spec)
    # slots 1-7 carry W N1 N2 N3 R W N1; epoch 0 overlaps the padding, epochs
    # 2-4 the pause [67.3, 131.3)
    assert y.tolist() == [-1, 0, -1, -1, -1, 4, 0, 1]


def test_bch_rail_saturated_pleth_with_exponent_header(tmp_path, monkeypatch):
    """BCH Pleth: physical minimum written as ``-4.3e+09`` and samples pinned
    at the digital rails.  The header parses, and the channel is dead, so PPG
    falls back to PWAVE."""
    monkeypatch.setenv("PHYSIOEX_CACHE_DIR", str(tmp_path / "cache"))
    root = tmp_path / "rasp"
    _csv(root)
    _bch(root)
    edf = root / "original" / "bch" / "BCH900-z.edf"
    raw = bytearray(edf.read_bytes())
    ns = int(raw[252:256])
    labels = [raw[256 + 16 * i : 272 + 16 * i].decode().strip() for i in range(ns)]
    i = labels.index("Pleth")
    o_pmin = 256 + ns * (16 + 80 + 8) + 8 * i
    o_pmax = o_pmin + 8 * ns
    raw[o_pmin : o_pmin + 8] = b"-4.3e+09"
    raw[o_pmax : o_pmax + 8] = b"-32767  "
    # samples: digital minimum, with a spike to the maximum every 37 s
    spr = [
        int(raw[256 + ns * 216 + 8 * k : 256 + ns * 216 + 8 * k + 8]) for k in range(ns)
    ]
    body = (
        np.frombuffer(bytes(raw[256 + 256 * ns :]), "<i2").reshape(-1, sum(spr)).copy()
    )
    off = sum(spr[:i])
    pl = np.full(body[:, off : off + spr[i]].shape, -32768, "<i2")
    pl.reshape(-1)[:: 37 * 20] = 32767
    body[:, off : off + spr[i]] = pl
    edf.write_bytes(bytes(raw[: 256 + 256 * ns]) + body.tobytes())

    bch = _ds(root, "bch")
    spec = bch._subjects[0]
    with pyedflib.EdfReader(str(edf_open_path(spec.edf_path))) as f:
        assert f.getPhysicalMinimum(i) == pytest.approx(-4.3e9)
        assert np.isfinite(f.readSignal(i)).all()
    h = bch._header_for(spec)
    assert "Pleth" in h.dead_channels and "Pleth" not in h.available_channels
    rc = resolve_channels(
        ["PPG"],
        h.available_channels,
        h.channel_fs,
        preferences=bch._channel_preferences_for(spec),
        allow_missing=True,
    )[0]
    assert rc.physical == "PWAVE"


def test_bch_clean_channels_build(tmp_path, monkeypatch):
    """Virtual clean channels carry no EDF index: the by-label remap must let
    them through to the clean-night reader (cache v2 build path)."""
    from physioex.data.cache_v2 import plan_dataset, readonly_v1_cache, write_dataset
    from physioex.data.cleaning.night import CLEAN_CHANNELS
    from physioex.data.steps.normalize import clean_pipelines

    monkeypatch.setenv("PHYSIOEX_CACHE_DIR", str(tmp_path / "cache"))
    root = tmp_path / "rasp"
    _csv(root)
    _bch(root)
    kw = dict(
        root=str(root),
        site="bch",
        channels=list(CLEAN_CHANNELS),
        pipelines=clean_pipelines(),
        sequence_length=1,
        cache_enabled=False,
    )
    ds = RASPDataset(**kw)
    spec = ds._subjects[0]
    live = [rc for rc in ds._resolved[spec.subject_id] if rc is not None]
    assert live
    for rc in live:
        assert not rc._indices  # virtual clean channels
        assert isinstance(ds._channel_header(spec, rc), dict)
    with readonly_v1_cache():
        out = write_dataset(plan_dataset(ds), tmp_path / "cache" / "v2", n_workers=1)
    # 20 Hz fixture: no EMG band, so the night is built without EMG.
    co = RASPDataset(
        root=str(tmp_path / "nope"),
        site="bch",
        channels=["EEG_clean", "EOG_clean", "EMG_ENV_clean"],
        pipelines=clean_pipelines(),
        sequence_length=1,
        cache_dir=str(tmp_path / "cache"),
        cache_only=True,
    )
    assert len(co) == 7 and out is not None  # 8 epochs, the NR one unscored
    assert co[0] is not None


def test_bch_clean_and_cardioresp_inputs_read_the_right_signals(rasp_root):
    """Dead signals precede the live ones in the fixture, so positions in the
    live-label list differ from EDF indices: the clean-montage inputs and the
    cardio-respiratory channels must still read the named signals."""
    from physioex.data.cleaning.cardioresp import _resolve
    from physioex.data.cleaning.montage import resolve_montage

    bch = _ds(rasp_root, "bch")
    spec = bch._subjects[0]
    h = bch._header_for(spec)
    # as BasePhysioDataset._resolve_clean does: file indices through signal_index
    rm = resolve_montage(
        bch.CLEAN_MONTAGE,
        h.available_channels,
        h.channel_fs,
        signal_index=h.edf_index(),
    )
    sig, _ = bch._read_clean_inputs(spec, rm)
    with pyedflib.EdfReader(str(edf_open_path(spec.edf_path))) as f:
        lab = f.getSignalLabels()

        def raw(name):
            return f.readSignal(lab.index(name))

        want = {
            "eeg": raw("C4") - raw("M1"),
            "eog": raw("LOC") - raw("ROC"),
            "chin": raw("CHIN1") - raw("CHIN2"),
            "leg_l": raw("LLEG"),
            "leg_r": raw("RLEG"),
            "ecg": raw("ECGL") - raw("ECGR"),
        }
        ppg = raw("PWAVE")
    for k, w in want.items():
        assert k in sig, k
        assert np.allclose(sig[k][0][: len(w)], w, atol=1e-3), k
    pairs = dict(_resolve(bch, spec, ["PPG"]))
    x, _ = bch._read_subject_channel(spec, pairs["PPG"])
    assert np.allclose(x, ppg, atol=1e-3)


def test_bch_dataset_resolution_reads_file_indices(rasp_root):
    """The dataset's own resolution (base class, M0 ``signal_index``) points at
    file indices: dead signals ahead of the requested ones do not shift reads."""
    bch = RASPDataset(
        root=str(rasp_root),
        site="bch",
        channels=["ECG", "PPG", "EEG"],
        sequence_length=4,
        cache_enabled=False,
    )
    spec = bch._subjects[0]
    rcs = bch._resolved[spec.subject_id]
    with pyedflib.EdfReader(str(edf_open_path(spec.edf_path))) as f:
        lab = f.getSignalLabels()
        want = {
            ("ECGL", "ECGR"): f.readSignal(lab.index("ECGL"))
            - f.readSignal(lab.index("ECGR")),
            "PWAVE": f.readSignal(lab.index("PWAVE")),
        }
    got = {rc.physical: rc for rc in rcs if rc is not None}
    for phys, w in want.items():
        rc = got[phys]
        names = phys if isinstance(phys, tuple) else (phys,)
        assert rc._indices == tuple(lab.index(n) for n in names)
        x, _ = bch._read_subject_channel(spec, rc)
        assert np.allclose(x, w, atol=1e-3)
