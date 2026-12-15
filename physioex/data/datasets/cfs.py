"""CFS (Cleveland Family Study) sleep dataset, NSRR format.

Layout on disk::

    <root>/
        polysomnography/
            edfs/
                cfs-visit5-800002.edf
                ...
            annotations-events-nsrr/
                cfs-visit5-800002-nsrr.xml
                ...
        datasets/
            cfs-visit5-harmonized-dataset-0.7.0.csv

730 recordings (visit 5).  Session id = EDF stem (e.g. ``cfs-visit5-800002``).
Subject metadata is loaded from the NSRR harmonized CSV keyed by ``nsrrid``
(``cfs-visit5-harmonized-dataset-*`` since NSRR 0.7.0; the older
``cfs-harmonized-dataset-*`` name is still matched).

EEG ``C3``/``C4`` are recorded against a common reference with the mastoids
``M1``/``M2`` as separate channels; they are re-referenced by the
differential-pair resolution (``("C3", "M2")``).  EEG/EOG 128 Hz, chin EMG and
ECG 256 Hz, PlethWV 128 Hz, belts 32 Hz.

Nineteen recordings are excluded by default (``CFSDataset.EXCLUDED_SUBJECTS``): ten whose
per-stage minutes in the NSRR XML differ by more than 5 min from the NSRR dataset CSV,
eight scored sleep/wake only, one without stage minutes in the CSV.  711 remain.

Stage labels come from the NSRR XML through the strict parser
(:func:`~physioex.data.datasets._nsrr.parse_nsrr_stages_strict`): S3 and S4
merge to N3, Movement/Unscored -> -1, any other stage concept raises.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from physioex.data.base import SubjectSpec, get_data_root
from physioex.data.datasets._nsrr import (
    NSRR_STRICT_STAGE_MAP,
    _NSRRBaseDataset,
    parse_nsrr_stages_strict,
)

logger = logging.getLogger("physioex.data")


class CFSDataset(_NSRRBaseDataset):
    """CFS sleep dataset (visit 5, 730 recordings)."""

    DATASET_NAME = "cfs"
    DATASET_SUBDIR = "cfs"
    DATASET_PREFIX = "cfs-visit5-"
    HARMONIZED_CSV_GLOB = "cfs-*harmonized-dataset-*.csv"
    #: 2: strict NSRR stage parser, label length from the recording duration.
    LABELS_REVISION = 2

    #: Recordings left out by default (subject ids are EDF stems), from a cross-check of the
    #: per-stage minutes in the NSRR XML against ``cfs-visit5-dataset-*.csv``
    #: (``timest1/timest2/timest34/timerem``).  Ten: some stage differs by more than 5 min.
    #: Eight: scored sleep/wake only (every sleep epoch is ``Stage 2 sleep|2``; the CSV has no
    #: stage minutes).  One: the CSV has no stage minutes, so the hypnogram cannot be
    #: cross-checked.  Pass ``exclude_subjects=[]`` to keep them.
    EXCLUDED_SUBJECTS = frozenset(
        f"cfs-visit5-{n}"
        for n in (
            800170,
            800402,
            800718,
            800937,
            801078,
            801121,
            801147,
            802125,
            802368,
            802678,  # stage minutes differ from the CSV by > 5 min
            800272,
            800380,
            800393,
            801001,
            801432,
            801549,
            801805,
            802299,  # sleep/wake-only scoring
            801110,  # no stage minutes in the CSV
        )
    )
    CSV_ID_COLUMN = "nsrrid"

    #: Alternate channel names as distributed by NSRR (wav2sleep order):
    #: ECG, PPG (Masimo plethysmograph) and the ABD/THX respiratory-effort
    #: belts. ``ABD`` and ``THX`` are usable as channel requests.
    CHANNEL_PREFERENCES: Dict[str, List] = {
        "EEG": [
            ("C3", "M2"),
            ("C4", "M1"),
            "EEG",
            "EEG1",
            "EEG2",
        ],
        "EOG": [
            "EOG",
            "EOG(L)",
            "EOG(R)",
            "LOC",
            "ROC",
        ],
        "EMG": [
            "EMG",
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
            root: dataset root (default ``<data_root>/cfs``).
            exclude_subjects: subject ids (``cfs-visit5-<nsrrid>``) to leave out. ``None`` uses
                :attr:`EXCLUDED_SUBJECTS`; pass ``[]`` to keep every recording.
        """
        if root is None:
            root = str(get_data_root() / self.DATASET_SUBDIR)
        self._exclude = frozenset(
            self.EXCLUDED_SUBJECTS if exclude_subjects is None else exclude_subjects
        )
        self._metadata = self._load_metadata(root)
        super().__init__(root=root, **kwargs)

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    @classmethod
    def _load_metadata(cls, root: str) -> Dict[str, Dict[str, Any]]:
        """Load the harmonized CSV into a dict keyed by nsrrid (as string)."""
        meta = cls.load_harmonized_csv(root)
        return {str(int(k)): v for k, v in meta.items()}

    def _row_key_of(self, subject_id: str) -> Optional[str]:
        return str(int(self._nsrrid_of(subject_id)))

    def _list_subjects(self):
        root = Path(self.root)
        specs = self._pair_edfs_with_xml(
            root / "polysomnography" / "edfs",
            root / "polysomnography" / "annotations-events-nsrr",
        )
        if self._exclude:
            kept = [s for s in specs if s.subject_id not in self._exclude]
            if len(kept) != len(specs):
                logger.info(
                    "CFS: %d recordings excluded by default list",
                    len(specs) - len(kept),
                )
            specs = kept
        # Enrich with metadata from the harmonized CSV.
        # subject_id is e.g. "cfs-visit5-800002" -> nsrrid "800002"
        for spec in specs:
            row = self._subject_row(spec.subject_id)
            if row is not None:
                spec.external_meta.update(row)
        return specs

    def _read_subject_labels(self, spec: SubjectSpec) -> np.ndarray:
        return parse_nsrr_stages_strict(
            spec.label_path, NSRR_STRICT_STAGE_MAP, self.epoch_length_sec
        )["labels"]
