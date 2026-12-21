"""CCSHS (Cleveland Children's Sleep and Health Study, NSRR ``ccshs-trec``).

Layout on disk::

    <root>/
        polysomnography/
            edfs/ccshs-trec-1800001.edf
            annotations-events-nsrr/ccshs-trec-1800001-nsrr.xml
        datasets/ccshs-trec-dataset-0.8.0.csv

One recording per subject; subject ID = EDF stem (``ccshs-trec-<nsrrid>``).
EEG C3/C4 are recorded against the contralateral mastoid (A2/A1) and are
re-referenced by the differential-pair resolution (``("C3", "A2")``).
EDF is mixed-rate (EEG/EOG 128 Hz, chin EMG 256 Hz).

Eleven recordings are excluded by default (``CCSHSDataset.EXCLUDED_SUBJECTS``): nine whose
per-stage minutes in the NSRR XML disagree with the stage minutes of the NSRR summary
dataset CSV, and two that have no row in that CSV. Pass ``exclude_subjects=[]`` to keep them.

Stage vocabulary in the NSRR XML (``EventType`` ``Stages|Stages``): ``Wake|0``,
``Stage 1..4 sleep|1..4``, ``REM sleep|5``, ``Movement|6``. Stage 3 and 4 are
merged to N3. Movement/unscored -> -1.  Any *other* stage concept raises, so
a vocabulary change cannot silently become "unscored".
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from physioex.data.base import SubjectSpec, get_data_root
from physioex.data.datasets._nsrr import _NSRRBaseDataset, parse_nsrr_stages_strict
from physioex.data.cleaning.montage import CleanMontage

logger = logging.getLogger("physioex.data")

CCSHS_STAGE_MAP: Dict[str, int] = {
    "Wake|0": 0,
    "Stage 1 sleep|1": 1,
    "Stage 2 sleep|2": 2,
    "Stage 3 sleep|3": 3,
    "Stage 4 sleep|4": 3,  # S3 + S4 -> N3
    "REM sleep|5": 4,
    "Movement|6": -1,
    "Unscored|9": -1,
}


def parse_ccshs_xml(xml_path, epoch_length_sec: float = 30.0) -> Dict[str, Any]:
    """Parse a CCSHS NSRR XML.

    Returns dict with ``labels`` (int16, indexed by event ONSET, length
    ``floor(recording_duration / epoch)``), ``duration_sec`` (from the
    "Recording Start Time" event, else the end of the last stage event) and
    ``clock_time`` (string or None).  Thin wrapper of
    :func:`physioex.data.datasets._nsrr.parse_nsrr_stages_strict`.
    """
    return parse_nsrr_stages_strict(xml_path, CCSHS_STAGE_MAP, epoch_length_sec)


class CCSHSDataset(_NSRRBaseDataset):
    """Cleveland Children's Sleep and Health Study (~515 children/adolescents)."""

    DATASET_NAME = "ccshs"
    DATASET_SUBDIR = "ccshs"
    SESSION_PREFIX = "ccshs-trec-"
    DATASET_PREFIX = "ccshs-trec-"
    HARMONIZED_CSV_GLOB = "ccshs-trec-dataset-*.csv"
    CSV_ID_COLUMN = "nsrrid"

    #: Recordings left out by default. Nine: stage minutes in the XML differ from the NSRR
    #: summary CSV (``ccshs-trec-dataset-*.csv``); two: no CSV row, so the hypnogram cannot be
    #: cross-checked. Subject ids are EDF stems.
    EXCLUDED_SUBJECTS = frozenset(
        f"ccshs-trec-{n}"
        for n in (
            1800064,
            1800224,
            1800306,
            1800384,
            1800432,
            1800458,
            1800620,
            1800640,
            1800873,  # CSV-discordant
            1800109,
            1800489,  # no CSV row
        )
    )

    #: Clean-channel recipe (physioex.data.cleaning). Raw electrodes: the derivations are built here.
    CLEAN_MONTAGE = CleanMontage(
        eeg=[("C4", "A1"), ("C3", "A2")],
        eog=[("LOC", "ROC")],
        chin=[("EMG1", "EMG2"), ("EMG1", "EMG3"), ("EMG2", "EMG3")],
        leg_l=[("LEFT LEG1", "LEFT LEG2")],
        leg_r=[("RIGHT LEG1", "RIGHT LEG2")],
        ecg=[("ECG1", "ECG2")],
        extra={"C3": [("C3", "A2")]},
        extra_eeg=["C3"],
        level="poor",
        mains=60.0,
    )

    CHANNEL_PREFERENCES: Dict[str, List] = {
        "EEG": [
            ("C3", "A2"),
            ("C4", "A1"),
            "C3",
            "C4",
        ],
        "EOG": [
            ("LOC", "ROC"),
            "LOC",
            "ROC",
        ],
        "EMG": [
            ("EMG1", "EMG2"),
            ("EMG1", "EMG3"),
            "EMG1",
        ],
        "ECG": [
            "ECG",
            "EKG",
            "ECG1",
            "ECG L",
            "ECGL",
            "ECG L-ECG R",
        ],
        "PPG": [
            "Pleth",
            "PlethWV",
            "PWF",
            "PlethMasimo",
            "PletMasimo",
            "PlethMasino",
            "PLETHMASIMO",
        ],
        "ABD": [
            "ABD",
            "Abdo",
            "ABDO RES",
            "ABDO EFFORT",
            "Abdominal",
            "abdomen",
        ],
        "THX": [
            "THX",
            "Thor",
            "THOR RES",
            "THOR EFFORT",
            "Thoracic",
            "Chest",
            "thorax",
            "CHEST",
        ],
    }

    def __init__(
        self,
        root: Optional[str] = None,
        exclude_subjects: Optional[Iterable[str]] = None,
        **kwargs,
    ):
        """
        Args:
            root: dataset root (default ``<data_root>/ccshs``).
            exclude_subjects: subject ids (``ccshs-trec-<nsrrid>``) to leave out. ``None`` uses
                :attr:`EXCLUDED_SUBJECTS`; pass ``[]`` to keep every recording.
        """
        if root is None:
            root = str(get_data_root() / self.DATASET_SUBDIR)
        self._exclude = frozenset(
            self.EXCLUDED_SUBJECTS if exclude_subjects is None else exclude_subjects
        )
        self._metadata = self._load_metadata(root)
        super().__init__(root=root, **kwargs)

    @classmethod
    def _load_metadata(cls, root: str) -> Dict[str, Dict[str, Any]]:
        # version-independent: ccshs-trec-dataset-<version>.csv (newest version wins)
        meta = cls.load_harmonized_csv(root)
        return {str(int(k)): v for k, v in meta.items()}

    def _row_key_of(self, subject_id: str) -> Optional[str]:
        return str(int(self._nsrrid_of(subject_id)))

    def _list_subjects(self) -> List[SubjectSpec]:
        root = Path(self.root)
        specs = self._pair_edfs_with_xml(
            root / "polysomnography" / "edfs",
            root / "polysomnography" / "annotations-events-nsrr",
        )
        if self._exclude:
            kept = [s for s in specs if s.subject_id not in self._exclude]
            if len(kept) != len(specs):
                logger.info(
                    "CCSHS: %d recordings excluded by default list",
                    len(specs) - len(kept),
                )
            specs = kept
        for spec in specs:
            row = self._subject_row(spec.subject_id)
            if row is not None:
                spec.external_meta.update(row)
        return specs

    def _read_subject_labels(self, spec: SubjectSpec) -> np.ndarray:
        return parse_ccshs_xml(spec.label_path, self.epoch_length_sec)["labels"]
