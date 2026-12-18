"""ABC (Apnea, Bariatric surgery, and CPAP study), NSRR ``abc``.

Adults with severe obesity and moderate-to-severe obstructive sleep apnea,
randomized to bariatric surgery or CPAP; in-lab type I polysomnography at
three visits.  Each visit is a separate unit, selected with ``visit``:

==========  ===================  ===========
visit       unit name            recordings
==========  ===================  ===========
baseline    ``abc_baseline``     49
month09     ``abc_month09``      43
month18     ``abc_month18``      40
==========  ===================  ===========

The same participant appears in several visits under the same ``nsrrid``:
units are separate, so a model trained on one visit and tested on another
sees the same people.

Layout on disk::

    <root>/
        polysomnography/
            edfs/<visit>/abc-<visit>-900001.edf
            annotations-events-nsrr/<visit>/abc-<visit>-900001-nsrr.xml
        datasets/
            abc-<visit>-dataset-0.4.0.csv
            abc-baseline-harmonized-0.4.0.csv

Session id = EDF stem (``abc-<visit>-<nsrrid>``).  Subject metadata: the
visit's dataset CSV keyed by ``nsrrid`` (``age``), with ``nsrr_sex`` /
``nsrr_age`` from the baseline harmonized CSV when present.

All electrodes are recorded against a common reference with the mastoids
``M1``/``M2`` as separate channels; EEG and EOG are re-referenced by the
differential-pair resolution into the AASM derivations: EEG ``C3-M2`` (then
``C4-M1``), EOG ``E1-M2`` (then ``E2-M1``), chin EMG ``Chin1-Chin2``.  Single
electrodes stay requestable by name (``"E1"``) and any other pair by
``{"name": ("E1", "E2")}``.  EEG, EOG,
EMG, ECG and Pleth are 256 Hz; ``Abdo``/``Thor`` 32 Hz.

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

#: Visits distributed by NSRR (sub-folder names under ``polysomnography/*/``).
ABC_VISITS = ("baseline", "month09", "month18")


def _read_csv_keyed(path: Path, id_col: str = "nsrrid") -> Dict[str, Dict[str, Any]]:
    import pandas as pd

    df = pd.read_csv(path, low_memory=False)
    if id_col not in df.columns:
        logger.warning("ABC: column %r missing from %s", id_col, path)
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for row in df.to_dict(orient="records"):
        key = row.get(id_col)
        if key is None or (isinstance(key, float) and np.isnan(key)):
            continue
        out[str(int(key))] = row
    return out


class ABCDataset(_NSRRBaseDataset):
    """ABC study (NSRR), one visit per instance: ``abc_baseline``, ``abc_month09``, ``abc_month18``.

    Parameters
    ----------
    root : str
        Top-level ABC directory (contains ``polysomnography/`` and
        ``datasets/``).  Default ``<data_root>/abc``.
    visit : str
        ``"baseline"`` (default), ``"month09"`` or ``"month18"``.
    exclude_subjects : iterable of str
        Subject ids (``abc-<visit>-<nsrrid>``) to leave out.  ``None`` uses
        :attr:`EXCLUDED_SUBJECTS`; pass ``[]`` to keep every recording.
    **kwargs
        Forwarded to :class:`_NSRRBaseDataset` / :class:`BasePhysioDataset`.
    """

    DATASET_NAME = "abc_baseline"  # overridden in __init__
    DATASET_SUBDIR = "abc"
    DATASET_PREFIX = "abc-"
    CSV_ID_COLUMN = "nsrrid"

    #: Recordings left out by default (subject ids are EDF stems).  None: every night's
    #: hypnogram has all five stages.  ``abc-month09-900001`` has 22 REM minutes more in the
    #: XML than in the NSRR dataset CSV, but a MASS-trained SeqSleepNet scores it at kappa
    #: 0.77, so the XML is kept.
    EXCLUDED_SUBJECTS: frozenset = frozenset()

    #: Clean-channel recipe (physioex.data.cleaning). NSRR, 60 Hz; frontal electrodes for the night-level cleaning.
    CLEAN_MONTAGE = CleanMontage(
        eeg=[("C4", "M1"), ("C3", "M2")],
        eog=[("E1", "E2")],
        chin=[("Chin1", "Chin2"), ("Chin1", "Chin3"), ("Chin2", "Chin3")],
        ecg=["ECG", "EKG", "ECG1"],
        extra={"C3": [("C3", "M2")], "F3": [("F3", "M2")], "F4": [("F4", "M1")]},
        extra_eeg=["C3", "F3", "F4"],
        level="rich",
        mains=60.0,
    )

    CHANNEL_PREFERENCES: Dict[str, List] = {
        "EEG": [
            ("C3", "M2"),
            ("C4", "M1"),
            ("F3", "M2"),
            ("F4", "M1"),
            "C3",
            "C4",
        ],
        "EOG": [
            ("E1", "M2"),
            ("E2", "M1"),
            "E1",
            "E2",
        ],
        "EMG": [
            ("Chin1", "Chin2"),
            ("Chin1", "Chin3"),
            ("Chin2", "Chin3"),
            "Chin1",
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
        ],
        "ABD": [
            "Abdo",
            "ABD",
            "ABDO RES",
            "ABDO EFFORT",
            "Abdominal",
        ],
        "THX": [
            "Thor",
            "THX",
            "THOR RES",
            "THOR EFFORT",
            "Thoracic",
            "Chest",
        ],
    }

    def __init__(
        self,
        root: Optional[str] = None,
        visit: str = "baseline",
        exclude_subjects: Optional[Iterable[str]] = None,
        **kwargs,
    ):
        if visit not in ABC_VISITS:
            raise ValueError(f"Unknown visit {visit!r}. Available: {list(ABC_VISITS)}")
        if root is None:
            root = str(get_data_root() / self.DATASET_SUBDIR)
        self._visit = visit
        self.DATASET_NAME = f"abc_{visit}"
        self._exclude = frozenset(
            self.EXCLUDED_SUBJECTS if exclude_subjects is None else exclude_subjects
        )
        self._metadata = self._load_metadata(root, visit)
        super().__init__(root=root, **kwargs)

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    @classmethod
    def _load_metadata(cls, root: str, visit: str) -> Dict[str, Dict[str, Any]]:
        """Visit dataset CSV keyed by nsrrid, completed with ``nsrr_age``/``nsrr_sex``
        from the baseline harmonized CSV (newest version of each file wins)."""
        ddir = Path(root) / "datasets"
        found = sorted(ddir.glob(f"abc-{visit}-dataset-*.csv"))
        if not found:
            logger.warning("ABCDataset metadata CSV not found under %s", ddir)
            return {}
        meta = _read_csv_keyed(found[-1], cls.CSV_ID_COLUMN)
        harm = sorted(ddir.glob("abc-baseline-harmonized-*.csv"))
        if harm:
            h = _read_csv_keyed(harm[-1], cls.CSV_ID_COLUMN)
            for k, row in meta.items():
                hrow = h.get(k)
                if hrow is None:
                    continue
                if "nsrr_sex" in hrow:
                    row["nsrr_sex"] = hrow["nsrr_sex"]
                if visit == "baseline" and "nsrr_age" in hrow:
                    row["nsrr_age"] = hrow["nsrr_age"]
        return meta

    def _row_key_of(self, subject_id: str) -> Optional[str]:
        return str(int(self._nsrrid_of(subject_id)))

    # ------------------------------------------------------------------
    # Subjects and labels
    # ------------------------------------------------------------------

    def _list_subjects(self) -> List[SubjectSpec]:
        root = Path(self.root)
        specs = self._pair_edfs_with_xml(
            root / "polysomnography" / "edfs" / self._visit,
            root / "polysomnography" / "annotations-events-nsrr" / self._visit,
        )
        if self._exclude:
            kept = [s for s in specs if s.subject_id not in self._exclude]
            if len(kept) != len(specs):
                logger.info(
                    "ABC %s: %d recordings excluded by default list",
                    self._visit,
                    len(specs) - len(kept),
                )
            specs = kept
        for spec in specs:
            row = self._subject_row(spec.subject_id)
            if row is not None:
                spec.external_meta.update(row)
        return specs

    def _read_subject_labels(self, spec: SubjectSpec) -> np.ndarray:
        return parse_nsrr_stages_strict(
            spec.label_path, NSRR_STRICT_STAGE_MAP, self.epoch_length_sec
        )["labels"]
