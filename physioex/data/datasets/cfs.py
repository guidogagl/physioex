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

EEG ``C3``/``C4`` and EOG ``LOC``/``ROC`` are recorded against a common reference
with the mastoids ``M1``/``M2`` as separate channels.  The default requests give
the AASM derivations through the differential-pair resolution: EEG ``C3-M2``
(then ``C4-M1``), EOG ``LOC-M2`` (then ``ROC-M1``), chin EMG ``EMG1-EMG2``.
Single electrodes stay requestable by name (``"LOC"``) and any other pair by
``{"name": ("LOC", "ROC")}``.  EEG/EOG 128 Hz, chin EMG and ECG 256 Hz,
PlethWV 128 Hz (only 324 of 730 recordings have it; the others carry only the
1 Hz ``PULSE`` rate), belts 32 Hz.

``eeg_selection="quality"`` picks, per recording, the central electrode with the
better NSRR technician grade (``queeg1`` for C3, ``queeg2`` for C4, in
``cfs-visit5-dataset-*.csv``): C4-M1 comes first when ``queeg2 > queeg1``.
Measured with a MASS-trained SeqSleepNet on the 730 recordings, it changes
the mean night kappa from 0.606 to 0.608 (74 recordings have different grades),
so the default stays the fixed C3-M2.

Eight recordings scored sleep/wake only (every sleep epoch is
``Stage 2 sleep|2``, no N1/N3/REM) are excluded by default
(``CFSDataset.EXCLUDED_SUBJECTS``); 722 remain.  Kept on purpose: ten recordings
whose per-stage minutes in the XML differ by more than 5 min from the NSRR
dataset CSV, and one without stage minutes in that CSV.  A MASS-trained
SeqSleepNet scores seven of them at kappa 0.41-0.74 and four at 0.26-0.37,
inside the range of the other recordings, so the XML agrees with the EEG and
the CSV summary is the outlier.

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
from physioex.data.cleaning.montage import CleanMontage

logger = logging.getLogger("physioex.data")


class CFSDataset(_NSRRBaseDataset):
    """CFS sleep dataset (visit 5, 730 recordings)."""

    DATASET_NAME = "cfs"
    DATASET_SUBDIR = "cfs"
    DATASET_PREFIX = "cfs-visit5-"
    HARMONIZED_CSV_GLOB = "cfs-*harmonized-dataset-*.csv"
    #: 2: strict NSRR stage parser, label length from the recording duration.
    LABELS_REVISION = 2

    #: Recordings left out by default (subject ids are EDF stems): scored sleep/wake only
    #: (every sleep epoch is ``Stage 2 sleep|2``; the NSRR dataset CSV has no stage minutes
    #: for them).  Pass ``exclude_subjects=[]`` to keep them.
    EXCLUDED_SUBJECTS = frozenset(
        f"cfs-visit5-{n}"
        for n in (800272, 800380, 800393, 801001, 801432, 801549, 801805, 802299)
    )
    #: Glob (under ``<root>/datasets``) of the CSV with the technician EEG grades.
    QUALITY_CSV_GLOB = "cfs-visit5-dataset-*.csv"
    CSV_ID_COLUMN = "nsrrid"

    #: Alternate channel names as distributed by NSRR (wav2sleep order):
    #: ECG, PPG (Masimo plethysmograph) and the ABD/THX respiratory-effort
    #: belts. ``ABD`` and ``THX`` are usable as channel requests.
    #: Clean-channel recipe (physioex.data.cleaning), as CCSHS: NSRR, 60 Hz.
    CLEAN_MONTAGE = CleanMontage(
        eeg=[("C4", "M1"), ("C3", "M2")],
        eog=[("LOC", "ROC")],
        chin=[("EMG1", "EMG2"), ("EMG1", "EMG3"), ("EMG2", "EMG3")],
        ecg=["ECG1", "ECG", "EKG"],
        extra={"C3": [("C3", "M2")]},
        extra_eeg=["C3"],
        level="poor",
        mains=60.0,
    )

    CHANNEL_PREFERENCES: Dict[str, List] = {
        "EEG": [
            ("C3", "M2"),
            ("C4", "M1"),
            "EEG",
            "EEG1",
            "EEG2",
        ],
        "EOG": [
            ("LOC", "M2"),
            ("ROC", "M1"),
            "EOG",
            "EOG(L)",
            "EOG(R)",
            "LOC",
            "ROC",
        ],
        "EMG": [
            ("EMG1", "EMG2"),
            ("EMG1", "EMG3"),
            ("EMG2", "EMG3"),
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
        eeg_selection: str = "fixed",
        **kwargs,
    ):
        """
        Args:
            root: dataset root (default ``<data_root>/cfs``).
            exclude_subjects: subject ids (``cfs-visit5-<nsrrid>``) to leave out. ``None`` uses
                :attr:`EXCLUDED_SUBJECTS`; pass ``[]`` to keep every recording.
            eeg_selection: ``"fixed"`` (C3-M2, then C4-M1) or ``"quality"`` (per recording,
                the central electrode with the better ``queeg1``/``queeg2`` grade first).
        """
        if eeg_selection not in ("fixed", "quality"):
            raise ValueError(
                f"eeg_selection must be 'fixed' or 'quality', got {eeg_selection!r}"
            )
        if root is None:
            root = str(get_data_root() / self.DATASET_SUBDIR)
        self._eeg_selection = eeg_selection
        self._eeg_grades = (
            self._load_eeg_grades(root) if eeg_selection == "quality" else {}
        )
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

    @classmethod
    def _load_eeg_grades(cls, root: str) -> Dict[str, tuple]:
        """``{nsrrid: (queeg1, queeg2)}`` from the newest ``cfs-visit5-dataset-*.csv``."""
        found = sorted((Path(root) / "datasets").glob(cls.QUALITY_CSV_GLOB))
        if not found:
            logger.warning(
                "CFS: %s not found under %s; eeg_selection='quality' falls back to C3-M2",
                cls.QUALITY_CSV_GLOB,
                Path(root) / "datasets",
            )
            return {}
        import pandas as pd

        df = pd.read_csv(found[-1], usecols=["nsrrid", "queeg1", "queeg2"])
        return {
            str(int(r.nsrrid)): (r.queeg1, r.queeg2) for r in df.itertuples(index=False)
        }

    def _channel_preferences_for(self, spec: SubjectSpec) -> Dict[str, List]:
        if self._eeg_selection != "quality":
            return self.CHANNEL_PREFERENCES
        g1, g2 = self._eeg_grades.get(self._row_key_of(spec.subject_id), (None, None))
        try:
            c4_better = float(g2) > float(g1)
        except (TypeError, ValueError):
            c4_better = False
        if not c4_better:
            return self.CHANNEL_PREFERENCES
        prefs = dict(self.CHANNEL_PREFERENCES)
        prefs["EEG"] = [("C4", "M1"), ("C3", "M2")] + [
            p for p in prefs["EEG"] if p not in (("C3", "M2"), ("C4", "M1"))
        ]
        return prefs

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
