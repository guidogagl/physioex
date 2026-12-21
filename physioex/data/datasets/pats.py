"""PATS (Pediatric Adenotonsillectomy Trial for Snoring), NSRR ``pats``.

Children aged 3-12 years with mild obstructive sleep-disordered breathing,
randomized to early adenotonsillectomy or watchful waiting.  Each child has a
screening polysomnogram and, for part of them, a month-12 endpoint study.  Each
visit is a separate unit, selected with ``visit``:

==========  ===================  ===========  ==================
visit       unit name            recordings   CSV ``timepoint``
==========  ===================  ===========  ==================
baseline    ``pats_baseline``    499          0 (screening)
followup    ``pats_followup``    232          3 (month 12)
==========  ===================  ===========  ==================

The same child appears in both visits under the same id: units are separate,
so a model trained on one visit and tested on the other sees the same
children.

Layout on disk::

    <root>/
        polysomnography/
            pats-<id>-<visit>.edf
            pats-<id>-<visit>.annot
        datasets/
            pats-dataset-<version>.csv             (public_subject_id, timepoint)
            pats-harmonized-dataset-<version>.csv  (nsrrid, timepoint)

Session id = EDF stem (``pats-<id>-<visit>``).  Subject metadata: the
harmonized CSV row of the visit's PSG timepoint (``nsrr_age``, ``nsrr_sex``,
AHI, ...) completed with the site and the randomized arm from the dataset CSV,
and with the reading-centre quality grades and scoring-reliability flags of
that polysomnogram (``psg_overall_study_quality``, ``psg_reliable_stage23``,
...).  The screening PSG row has no age: ``nsrr_age`` then comes from the
baseline visit (timepoint 1, randomized children only) and ``age_timepoint``
says which timepoint it is from.

The EEG is stored already referenced (``C3_M2``, ``C4_M1``, ``F3_M2``, ...);
EOG ``LOC``/``ROC``, chin ``EMG``.  Sampling rate 200, 250, 256, 300 or 512 Hz
depending on the site.  Most EDFs declare the physical dimension ``MV``, which
is millivolts (scaled x1000 to microvolts on read; median C3_M2 epoch std
about 35 uV), the others ``UV``.  About 30 % of the nights declare a negative
physical maximum for the EEG, i.e. the polarity is inverted in the header;
the signal is read as declared.

Paediatric EEG is about twice the adult amplitude (median whole-night C3_M2
std 74 uV, against about 40 uV in CFS/ABC).  Models trained on adults with a
log-power spectrogram and no per-night normalisation (the ``seqsleepnet``
preset) transfer poorly: a pretrained SeqSleepNet scores kappa 0.23 (baseline)
/ 0.32 (follow-up) as read, about as low as on CHAT children of the same age
(0.22), and 0.49 / 0.54 when each night is rescaled to 40 uV (CHAT: 0.49),
so amplitude explains about half of the gap to adolescents (CCSHS 0.71).  Labels and
signals are aligned: C3 delta-power AUC for N3 0.97, peak at lag 0 in 709 of
728 nights.

Stage labels come from the Luna ``.annot`` file
(:func:`~physioex.data.readers.annotations.parse_luna_annot`): one row per
30 s epoch with clock-time ``start``/``stop``; event rows (arousal,
respiratory, desaturation, limb, artifact, lights) are skipped here.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from physioex.data.base import SubjectSpec, get_data_root
from physioex.data.datasets._nsrr import _NSRRBaseDataset, _int_key, _read_csv_rows
from physioex.data.readers.annotations import parse_luna_annot
from physioex.data.cleaning.montage import CleanMontage

logger = logging.getLogger("physioex.data")

#: Visits (EDF stem suffix) and the CSV ``timepoint`` of their polysomnogram.
PATS_VISITS: Dict[str, int] = {"baseline": 0, "followup": 3}

#: Dataset-CSV columns copied into the subject metadata (first non-empty value
#: over the child's rows: randomization is recorded at the baseline visit).
_STUDY_COLUMNS = (
    "public_site_id",
    "studyinfo_randomized_arm",
    "studyinfo_strat_age",
    "studyinfo_strat_bmip",
    "studyinfo_strat_race",
)

#: Dataset-CSV columns of the polysomnogram itself, taken from the row of the
#: visit's PSG timepoint: reading-centre quality grades (1-5) and the
#: scorer's reliability flags (1 = reliable, 0 = not reliable).
_PSG_COLUMNS = (
    "psg_overall_study_quality",
    "psg_c3_signal_quality_grade",
    "psg_c4_signal_quality_grade",
    "psg_e1_signal_quality_grade",
    "psg_emg_sleep_quality_grade",
    "psg_reliable_wakesleep",
    "psg_reliable_stage12",
    "psg_reliable_stage23",
    "psg_reliable_remnrem",
)

#: Timepoint whose harmonized ``nsrr_age`` is used when the PSG timepoint has
#: none: the screening PSG (timepoint 0) carries no age, the baseline visit
#: (timepoint 1, weeks later, randomized children only) does.
_AGE_FALLBACK_TIMEPOINT = 1


class PATSDataset(_NSRRBaseDataset):
    """PATS (NSRR), one visit per instance: ``pats_baseline``, ``pats_followup``.

    Parameters
    ----------
    root : str
        Top-level PATS directory (contains ``polysomnography/`` and
        ``datasets/``).  Default ``<data_root>/pats``.
    visit : str
        ``"baseline"`` (default) or ``"followup"``.
    exclude_subjects : iterable of str
        Subject ids (``pats-<id>-<visit>``) to leave out.  ``None`` uses
        :attr:`EXCLUDED_SUBJECTS`; pass ``[]`` to keep every recording.
    **kwargs
        Forwarded to :class:`_NSRRBaseDataset` / :class:`BasePhysioDataset`.
    """

    DATASET_NAME = "pats_baseline"  # overridden in __init__
    DATASET_SUBDIR = "pats"
    DATASET_PREFIX = "pats-"
    CSV_ID_COLUMN = "nsrrid"
    LABELS_REVISION = 1

    #: Recordings left out by default (subject ids are EDF stems).
    EXCLUDED_SUBJECTS: frozenset = frozenset()

    #: Clean-channel recipe (physioex.data.cleaning). NSRR, 60 Hz; EEG stored pre-referenced.
    CLEAN_MONTAGE = CleanMontage(
        eeg=["C4_M1", "C3_M2"],
        eog=[("LOC", "ROC")],
        chin=["EMG"],
        ecg=["ECG"],
        extra={"C3": ["C3_M2"], "F3": ["F3_M2"], "F4": ["F4_M1"], "O1": ["O1_M2"], "O2": ["O2_M1"]},
        extra_eeg=["C3", "F3", "F4", "O1", "O2"],
        level="rich",
        mains=60.0,
    )

    CHANNEL_PREFERENCES: Dict[str, List] = {
        "EEG": ["C3_M2", "C4_M1", "F3_M2", "F4_M1", "O1_M2", "O2_M1"],
        "EOG": ["LOC", "ROC"],
        "EMG": ["EMG"],
        "ECG": ["ECG"],
        "PPG": ["pleth"],
        "ABD": ["abdomen"],
        "THX": ["thorax"],
    }

    def __init__(
        self,
        root: Optional[str] = None,
        visit: str = "baseline",
        exclude_subjects: Optional[Iterable[str]] = None,
        **kwargs,
    ):
        if visit not in PATS_VISITS:
            raise ValueError(f"Unknown visit {visit!r}. Available: {list(PATS_VISITS)}")
        if root is None:
            root = str(get_data_root() / self.DATASET_SUBDIR)
        self._visit = visit
        self.DATASET_NAME = f"pats_{visit}"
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
        """Harmonized-CSV rows of the visit's PSG timepoint keyed by id, completed
        with the study and PSG-quality columns of the dataset CSV (newest version
        of each file).  When the PSG timepoint has no ``nsrr_age`` (screening),
        the age of timepoint 1 is used and ``age_timepoint`` records it."""
        ddir = Path(root) / "datasets"
        timepoint = str(PATS_VISITS[visit])
        meta: Dict[str, Dict[str, Any]] = {}
        harm = sorted(ddir.glob("pats-harmonized-dataset-*.csv"))
        if not harm:
            logger.warning("PATSDataset harmonized CSV not found under %s", ddir)
        else:
            fallback_age: Dict[str, Any] = {}
            for row in _read_csv_rows(harm[-1]):
                key = _int_key(row.get("nsrrid"))
                tp = _int_key(row.get("timepoint"))
                if key is None:
                    continue
                if tp == timepoint:
                    meta[key] = row
                elif tp == str(_AGE_FALLBACK_TIMEPOINT):
                    fallback_age[key] = row.get("nsrr_age")
            for key, row in meta.items():
                if row.get("nsrr_age") is not None:
                    row["age_timepoint"] = int(timepoint)
                elif fallback_age.get(key) is not None:
                    row["nsrr_age"] = fallback_age[key]
                    row["age_timepoint"] = _AGE_FALLBACK_TIMEPOINT
        ds = sorted(ddir.glob("pats-dataset-*.csv"))
        if ds:
            study: Dict[str, Dict[str, Any]] = {}
            for row in _read_csv_rows(ds[-1]):
                key = _int_key(row.get("public_subject_id"))
                if key is None:
                    continue
                acc = study.setdefault(key, {})
                for col in _STUDY_COLUMNS:
                    if acc.get(col) is None and row.get(col) is not None:
                        acc[col] = row[col]
                if _int_key(row.get("timepoint")) == timepoint:
                    for col in _PSG_COLUMNS:
                        if col in row:
                            acc[col] = row[col]
            for key, row in meta.items():
                row.update(study.get(key, {}))
        return meta

    def _nsrrid_of(self, subject_id: str) -> str:
        # pats-<id>-<visit>
        return subject_id.split("-")[1]

    def _row_key_of(self, subject_id: str) -> Optional[str]:
        return _int_key(self._nsrrid_of(subject_id))

    # ------------------------------------------------------------------
    # Subjects and labels
    # ------------------------------------------------------------------

    def _list_subjects(self) -> List[SubjectSpec]:
        psg = Path(self.root) / "polysomnography"
        specs: List[SubjectSpec] = []
        for edf in sorted(psg.glob(f"pats-*-{self._visit}.edf")):
            annot = edf.with_suffix(".annot")
            if not annot.exists():
                continue
            if edf.stem in self._exclude:
                continue
            spec = SubjectSpec(subject_id=edf.stem, edf_path=edf, label_path=annot)
            row = self._subject_row(spec.subject_id)
            if row is not None:
                spec.external_meta.update(row)
            specs.append(spec)
        return specs

    def _read_subject_labels(self, spec: SubjectSpec) -> np.ndarray:
        from physioex.data.readers.edf import edf_open_path

        import pyedflib

        with pyedflib.EdfReader(str(edf_open_path(spec.edf_path))) as f:
            dt = f.getStartdatetime()
            duration = f.getFileDuration()
        start_sec = dt.hour * 3600 + dt.minute * 60 + dt.second + dt.microsecond / 1e6
        return parse_luna_annot(
            spec.label_path,
            start_sec=start_sec,
            duration_sec=duration,
            epoch_length_sec=self.epoch_length_sec,
        )

    def _read_subject_events(self, spec: SubjectSpec):
        # Stages only for now: the .annot events are not mapped yet.
        return []
