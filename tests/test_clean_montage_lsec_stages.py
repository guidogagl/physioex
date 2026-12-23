"""CLEAN_MONTAGE of LSEC and STAGES (2.2.3) and the writer's handling of nights with nothing to store.

Label sets are copied from real recording headers (one per site family); before 2.2.3 neither dataset
had a recipe and their cache v2 builds came out ECG-only.
"""

import pytest

from physioex.data.cache_v2.writer import (
    NO_MONTAGE_MATCH,
    NO_SIGNAL,
    SubjectPlan,
    mark_unresolved,
)
from physioex.data.cleaning.montage import resolve_montage
from physioex.data.datasets.lsec import LeuvenSleepEpilepsyChildrenDataset
from physioex.data.datasets.stages import CLEAN_MONTAGE, STAGESDataset

LSEC_LABELS = (
    "Fp1 Fp2 F3 F4 F7 F8 Fz C3 C4 Cz T3 T4 T5 T6 P3 P4 Pz O1 O2 A1 A2 ECG ROC LOC "
    "EMG Chin|EMG Li|EMG Re|Sig Buf|CPU|Mem"
)

STAGES_SITES = {
    "grael": [
        "EEG_F3-A2", "EEG_F4-A1", "EEG_A1-A2", "EEG_C3-A2", "EEG_C4-A1", "EEG_O1-A2",
        "EEG_O2-A1", "EOG_LOC-A2", "EOG_ROC-A2", "EMG_Chin", "Leg_1", "Leg_2", "ECG_II",
    ],
    "bare_pair": [
        "M2", "C4", "M1", "C3", "Chin", "Fp2", "F4", "O2", "F3", "O1", "Fp1", "ECG", "E1", "E2",
    ],
    "concatenated": ["E1M2", "E2M2", "C3M2", "C4M1", "O1M2", "O2M1", "F3M2", "F4M1", "EKG", "CHIN"],
    "swapped_ref": ["EEG_F3-A1", "EEG_F4-A2", "EEG_C3-A1", "EEG_C4-A2", "EOG_LOC-A2", "EOG_ROC-A2",
                    "EMG_Chin", "ECG_I"],
}


def _labels(s):
    head, *rest = s.split("|")
    return head.split() + rest


def _resolve(montage, labels):
    return resolve_montage(montage, labels, {lab: 200.0 for lab in labels})


def test_lsec_montage_resolves_eeg_eog_chin_and_legs():
    rm = _resolve(LeuvenSleepEpilepsyChildrenDataset.CLEAN_MONTAGE, _labels(LSEC_LABELS))
    d = rm.derivations
    assert rm.level == "poor"
    assert d["eeg"].label == "C4 - A1"
    assert d["eog"].label == "LOC - ROC"
    assert d["chin"].label == "EMG Chin"  # EMG Li/Re are legs, never chin
    assert d["leg_l"].label == "EMG Li" and d["leg_r"].label == "EMG Re"
    assert LeuvenSleepEpilepsyChildrenDataset.CLEAN_MONTAGE.mains == 50.0


@pytest.mark.parametrize("site", sorted(STAGES_SITES))
def test_stages_montage_resolves_every_site_family(site):
    rm = _resolve(CLEAN_MONTAGE, STAGES_SITES[site])
    assert rm.level != "missing", rm.reasons
    for out in ("eeg", "eog", "chin", "ecg"):
        assert rm.derivations[out] is not None, (site, out)
    assert STAGESDataset.CLEAN_MONTAGE is CLEAN_MONTAGE and CLEAN_MONTAGE.mains == 60.0


def test_stages_bipolar_only_montage_is_missing():
    labels = ["FP1-F7", "F7-T3", "T3-T5", "T5-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1"]
    assert _resolve(CLEAN_MONTAGE, labels).level == "missing"


def test_stages_cardioresp_preferences():
    prefs = STAGESDataset.CHANNEL_PREFERENCES
    assert prefs["PPG"][0] == "Pleth"
    assert "Effort_THO" in prefs["THX"] and "Effort_ABD" in prefs["ABD"]


def test_mark_unresolved_excludes_night_without_channels():
    sp = mark_unresolved(SubjectPlan(id="s"), ["EEG", "ECG"])
    assert sp.excluded.startswith(NO_SIGNAL)


def test_mark_unresolved_flags_cardio_only_night():
    sp = mark_unresolved(SubjectPlan(id="s", channels={"ECG": 200.0}), ["EEG", "EOG", "EMG", "ECG"])
    assert sp.excluded is None
    assert sp.extra["brain_absent"] == NO_MONTAGE_MATCH


def test_mark_unresolved_leaves_normal_and_excluded_nights_alone():
    ok = mark_unresolved(SubjectPlan(id="a", channels={"EEG": 100.0, "ECG": 200.0}), ["EEG", "ECG"])
    assert ok.excluded is None and "brain_absent" not in ok.extra
    cardio_only_request = mark_unresolved(SubjectPlan(id="b", channels={"ECG": 200.0}), ["ECG"])
    assert "brain_absent" not in cardio_only_request.extra
    gone = mark_unresolved(SubjectPlan(id="c", excluded="no_labels"), ["EEG"])
    assert gone.excluded == "no_labels"
