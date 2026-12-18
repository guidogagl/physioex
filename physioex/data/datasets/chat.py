"""CHAT (Childhood Adenotonsillectomy Trial) sleep dataset, NSRR format.

CHAT randomised children aged 5-9.9 years with mild-to-moderate obstructive
sleep apnea to early adenotonsillectomy or watchful waiting.  The NSRR release
has three session groups, one PSG per child in each:

- ``baseline``: screening PSG of the 453 randomised children;
- ``followup``: PSG of the randomised children about 7 months later (407);
- ``nonrandomized``: screening PSG of 779 children who were not enrolled
  (not eligible or declined).

Layout as distributed by NSRR (one subfolder per group)::

    <root>/
        polysomnography/
            edfs/{baseline,followup,nonrandomized}/
                chat-baseline-300001.edf
                chat-followup-300001.edf
                chat-baseline-nonrandomized-300003.edf
            annotations-events-nsrr/{baseline,followup,nonrandomized}/
                chat-baseline-300001-nsrr.xml
                ...
        datasets/
            chat-harmonized-dataset-<v>.csv      (nsrrid + vnum: 3 baseline, 10 followup)
            chat-baseline-dataset-<v>.csv        (study + PSG quality, randomised)
            chat-followup-dataset-<v>.csv
            chat-nonrandomized-dataset-<v>.csv   (age_nr, omahi3 only)

A flat ``polysomnography/edfs/`` (older layout) is still read.  Session id =
EDF stem.  Stages come from the NSRR XML through the strict parser (an unknown
stage concept raises).  EEG is referential (C3, C4, ..., M1, M2), so the
derivations are electrode pairs.  Units: ``mV`` in most EDFs, ``uV`` in the
rest; both are scaled to µV by the reader.

343 EDFs carry a dead ECG / chin / snore channel with physical minimum =
maximum = 0, which pyedflib refuses; they are read through a repaired copy
(:func:`~physioex.data.readers.edf.edf_open_path`), the raw file is untouched.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from physioex.data.base import SubjectSpec, get_data_root
from physioex.data.datasets._nsrr import (
    NSRR_STRICT_STAGE_MAP,
    _int_key,
    _NSRRBaseDataset,
    _read_csv_rows,
    parse_nsrr_stages_strict,
)
from physioex.data.cleaning.montage import CleanMontage

logger = logging.getLogger("physioex.data")

#: Session group -> (EDF subfolder, EDF stem prefix, harmonized ``vnum``).
CHAT_VISITS: Dict[str, tuple] = {
    "baseline": ("baseline", "chat-baseline-", 3),
    "followup": ("followup", "chat-followup-", 10),
    "nonrandomized": ("nonrandomized", "chat-baseline-nonrandomized-", None),
}

#: Columns taken from the per-visit study CSV (randomised groups): site,
#: randomised arm, obstructive AHI, sleep period and the PSG signal-quality
#: grades of the channels physioex reads.
_STUDY_COLUMNS = (
    "clusterid",
    "arm",
    "omahi3",
    "slpprdp",
    "overall",
    "quc3",
    "quc4",
    "qum1",
    "qum2",
    "queogl",
    "queogr",
    "quchin",
    "quhr",
    "qupwf",
    "quchest",
    "quabdo",
)

#: Columns of the nonrandomized CSV; ``age_nr`` also becomes ``nsrr_age``.
_NONRANDOMIZED_COLUMNS = ("age_nr", "omahi3", "omai0p")


class CHATDataset(_NSRRBaseDataset):
    """CHAT sleep dataset; one session group per instance, or all of them.

    Parameters
    ----------
    root : str
        Top-level CHAT directory.  Default ``<data_root>/chat``.
    visit : str or None
        ``"baseline"``, ``"followup"`` or ``"nonrandomized"`` (registered units
        ``chat_<visit>``); ``None`` (default) reads all three as ``chat``.
    exclude_subjects : iterable of str
        Subject ids (EDF stems) to leave out.  ``None`` uses
        :attr:`EXCLUDED_SUBJECTS`; pass ``[]`` to keep every recording.
    **kwargs
        Forwarded to :class:`_NSRRBaseDataset` / :class:`BasePhysioDataset`.
    """

    DATASET_NAME = "chat"  # chat_<visit> when a visit is given
    DATASET_SUBDIR = "chat"
    DATASET_PREFIX = "chat-"
    #: The wav2sleep split lists cover all groups under one key.
    DATASET_SPLIT_KEY = "chat"
    #: Longer stem variants, in order of priority for ``_nsrrid_of``.
    SESSION_STEM_PRIORITY = (
        "chat-baseline-nonrandomized-",
        "chat-baseline-",
        "chat-followup-",
    )
    HARMONIZED_CSV_GLOB = "chat-harmonized-dataset-*.csv"
    CSV_ID_COLUMN = "nsrrid"
    #: 1: strict NSRR stage parser, per-group layout (was the lenient parser).
    LABELS_REVISION = 1

    #: Recordings left out by default (subject ids are EDF stems); pass
    #: ``exclude_subjects=[]`` to keep them.  Found by the raw check of the
    #: NSRR 0.14.0 release (1639 nights):
    #:
    #: - scored Wake / Stage 2 only (no N1, N3 or REM): sleep/wake scoring,
    #:   as the 8 excluded CFS nights;
    #: - EEG, EOG and ECG flat (zero) in 72-84 % of the epochs.
    EXCLUDED_SUBJECTS: frozenset = frozenset(
        {
            "chat-baseline-nonrandomized-300329",  # W / N2 only
            "chat-baseline-nonrandomized-300732",  # W / N2 only
            "chat-followup-300853",  # flat signals, 72-83 % of epochs
            "chat-baseline-nonrandomized-300952",  # flat signals, 72 % of epochs
        }
    )

    #: Clean-channel recipe (physioex.data.cleaning). NSRR, 60 Hz; one night has pre-referenced labels.
    CLEAN_MONTAGE = CleanMontage(
        eeg=[("C4", "M1"), ("C3", "M2"), "C4-A1", "C3-A2"],
        eog=[("E1", "E2")],
        chin=[("Lchin", "Rchin"), ("LChin", "RChin"), ("Lchin", "Cchin"), ("LChin", "CChin")],
        ecg=["ECG1", "ECG", "EKG"],
        extra={
            "C3": [("C3", "M2"), "C3-A2"],
            "F3": [("F3", "M2"), "F3-A2"],
            "F4": [("F4", "M1"), "F4-A1"],
            "O1": [("O1", "M2"), "O1-A2"],
            "O2": [("O2", "M1"), "O2-A1"],
        },
        extra_eeg=["C3", "F3", "F4", "O1", "O2"],
        level="rich",
        mains=60.0,
    )

    CHANNEL_PREFERENCES: Dict[str, List] = {
        "EEG": [
            ("C3", "M2"),
            ("C4", "M1"),
            ("F3", "M2"),
            ("F4", "M1"),
            ("O1", "M2"),
            ("O2", "M1"),
            # One night (baseline-300927) has pre-referenced labels.
            "C3-A2",
            "C4-A1",
            "F3-A2",
            "F4-A1",
            "O1-A2",
            "O2-A1",
            "EEG",
            "EEG1",
            "EEG2",
        ],
        "EOG": [
            ("E1", "M2"),
            ("E2", "M1"),
            "EOG",
            "EOG(L)",
            "EOG(R)",
            "LOC",
            "ROC",
            "E1",
            "E2",
        ],
        "EMG": [
            ("Lchin", "Rchin"),
            ("LChin", "RChin"),
            ("Lchin", "Cchin"),
            ("Rchin", "Cchin"),
            ("LChin", "CChin"),
            ("RChin", "CChin"),
            "EMG",
            "EMG1",
        ],
        "ECG": [
            # ECG1 alone first: with it the pretrained wav2sleep matches or exceeds
            # its paper kappa on the CHAT test split; with the ECG1-ECG2 pair
            # first it scores 0.06-0.07 lower (ECG, ECG+THX). The previous physioex
            # order was ECG, EKG, ECG1, and 1271 of 1639 nights have no ECG
            # channel. The pair stays available by name and is the cleaner heart
            # signal on some nights: in 8 of 120 sampled nights ECG1 alone gives a
            # heart rate 1.3-1.6x the pulse rate, the pair within 3 bpm in 7 of them.
            # A channel named ECG is dead in 314 of the 360 nights that have one.
            "ECG1",
            ("ECG1", "ECG2"),
            "ECG2",
            "ECG",
            "EKG",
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
        visit: Optional[str] = None,
        exclude_subjects: Optional[Iterable[str]] = None,
        **kwargs,
    ):
        if visit is not None and visit not in CHAT_VISITS:
            raise ValueError(
                f"Unknown visit {visit!r}. Available: {list(CHAT_VISITS)} or None"
            )
        if root is None:
            root = str(get_data_root() / self.DATASET_SUBDIR)
        self._visit = visit
        if visit is not None:
            self.DATASET_NAME = f"chat_{visit}"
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
        """Metadata rows keyed by session id (EDF stem).

        The harmonized CSV row of ``vnum`` 3 goes to ``chat-baseline-<id>`` and
        that of ``vnum`` 10 to ``chat-followup-<id>``; the per-visit study CSV
        adds :data:`_STUDY_COLUMNS`.  Nonrandomized sessions take
        ``chat-nonrandomized-dataset`` (``age_nr`` becomes ``nsrr_age``; no
        sex).  A harmonized CSV without ``vnum`` (older releases) applies each
        row to every session of that child.
        """
        ddir = Path(root) / "datasets"
        meta: Dict[str, Dict[str, Any]] = {}
        by_vnum = {v[2]: v[1] for v in CHAT_VISITS.values() if v[2] is not None}
        harm = sorted(ddir.glob(cls.HARMONIZED_CSV_GLOB))
        if not harm:
            logger.warning("CHATDataset harmonized CSV not found under %s", ddir)
        else:
            for row in _read_csv_rows(harm[-1]):
                key = _int_key(row.get("nsrrid"))
                if key is None:
                    continue
                vnum = _int_key(row.get("vnum")) if "vnum" in row else None
                if vnum is None:
                    for _, prefix, _ in CHAT_VISITS.values():
                        meta.setdefault(prefix + key, dict(row))
                elif int(vnum) in by_vnum:
                    meta[by_vnum[int(vnum)] + key] = dict(row)
        for visit in ("baseline", "followup"):
            prefix = CHAT_VISITS[visit][1]
            found = sorted(ddir.glob(f"chat-{visit}-dataset-*.csv"))
            if not found:
                continue
            for row in _read_csv_rows(found[-1]):
                key = _int_key(row.get("nsrrid"))
                if key is None:
                    continue
                acc = meta.setdefault(prefix + key, {"nsrrid": int(key)})
                for col in _STUDY_COLUMNS:
                    if col in row:
                        acc[col] = row[col]
        found = sorted(ddir.glob("chat-nonrandomized-dataset-*.csv"))
        if found:
            prefix = CHAT_VISITS["nonrandomized"][1]
            for row in _read_csv_rows(found[-1]):
                key = _int_key(row.get("nsrrid"))
                if key is None:
                    continue
                acc = meta.setdefault(prefix + key, {"nsrrid": int(key)})
                for col in _NONRANDOMIZED_COLUMNS:
                    if col in row:
                        acc[col] = row[col]
                if acc.get("nsrr_age") is None and row.get("age_nr") is not None:
                    acc["nsrr_age"] = row["age_nr"]
        return meta

    def _row_key_of(self, subject_id: str) -> Optional[str]:
        return subject_id

    def _nsrrid_of(self, subject_id: str) -> str:
        """Extract the NSRR id from a subject_id by stripping the longest
        matching session stem (``chat-baseline-nonrandomized-`` first)."""
        for prefix in self.SESSION_STEM_PRIORITY:
            if subject_id.startswith(prefix):
                return subject_id[len(prefix) :]
        return super()._nsrrid_of(subject_id)

    # ------------------------------------------------------------------
    # Subjects and labels
    # ------------------------------------------------------------------

    @staticmethod
    def _visit_of(stem: str) -> Optional[str]:
        if stem.startswith("chat-baseline-nonrandomized-"):
            return "nonrandomized"
        if stem.startswith("chat-baseline-"):
            return "baseline"
        if stem.startswith("chat-followup-"):
            return "followup"
        return None

    def _list_subjects(self) -> List[SubjectSpec]:
        psg = Path(self.root) / "polysomnography"
        edf_root = psg / "edfs"
        xml_root = psg / "annotations-events-nsrr"
        visits = [self._visit] if self._visit else list(CHAT_VISITS)
        specs: List[SubjectSpec] = []
        for visit in visits:
            sub = CHAT_VISITS[visit][0]
            if (edf_root / sub).is_dir():
                specs += self._pair_edfs_with_xml(edf_root / sub, xml_root / sub)
        # Older flat layout: every EDF directly under edfs/.
        flat = [
            s
            for s in self._pair_edfs_with_xml(edf_root, xml_root)
            if self._visit is None or self._visit_of(s.subject_id) == self._visit
        ]
        seen = {s.subject_id for s in specs}
        specs += [s for s in flat if s.subject_id not in seen]
        if self._exclude:
            specs = [s for s in specs if s.subject_id not in self._exclude]
        specs.sort(key=lambda s: s.subject_id)
        for spec in specs:
            row = self._subject_row(spec.subject_id)
            if row is not None:
                spec.external_meta.update(row)
        return specs

    def _read_subject_labels(self, spec: SubjectSpec) -> np.ndarray:
        return parse_nsrr_stages_strict(
            spec.label_path, NSRR_STRICT_STAGE_MAP, self.epoch_length_sec
        )["labels"]
