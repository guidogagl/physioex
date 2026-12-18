"""HSP subset of the PhysioNet/Moody Challenge 2026 (Kaggle "large" release).

6,600 clinical PSG nights from three HSP sites, one night per patient:
``S0001`` (MGH, 5,139), ``I0006`` (1,142), ``I0002`` (319). Patients are
50-90 years old and were all referred to a sleep laboratory; the Challenge
label is cognitive impairment (``Cognitive_Impairment`` in
``demographics.csv``: 498 True / 6,102 False).

Layout on disk::

    <root>/
        demographics.csv                 SiteID, BDSPPatientID, BidsFolder, SessionID,
                                         Age, Sex, Race, Ethnicity, BMI, Time_to_Event,
                                         Cognitive_Impairment, ...
        ICD_codes_CI.csv                 dementia ICD codes of the CI patients
        physiological_data/<SITE>/sub-<SITE><PID>_ses-<N>.edf
        human_annotations/<SITE>/<stem>_expert_annotations.edf
        algorithmic_annotations/<SITE>/<stem>_caisr_annotations.edf

Signal EDFs: 200 Hz, already re-referenced (``C4-M1``, ``E1-M2``,
``CHIN1-CHIN2``, ...). Annotation EDFs use 30 s records, so sample *i* of the
1-per-record ``stage_*`` channel is epoch *i* from the signal start.

Codes (https://moody-challenge.physionet.org/2026/):

- stage (expert and CAISR): 1 = N3, 2 = N2, 3 = N1, 4 = REM, 5 = Wake,
  9 = unavailable. Expert files also hold a few 0 samples (not documented):
  read as unscored.
- arousal (expert 2 Hz, CAISR 2 Hz): 0 / 1.
- resp expert (1 Hz): 1 OA, 2 CA, 3 MA, 4 obstructive hypopnea, 5 central
  hypopnea, 6 mixed hypopnea, 7 RERA, 8 apnea (unspecified), 9 hypopnea
  (unspecified). resp CAISR: 1 OA, 2 CA, 3 MA, 4 hypopnea, 5 RERA.
- limb expert (1 Hz): 1 limb movement, 2 PLM, 3-12 leg/foot sub-types.
  limb CAISR: 1 isolated LM, 2 PLM.

Health groups follow the Alzheimer/Parkinson adapters: ``group="CI"``
(cognitive impairment) or ``group="NCI"`` (no cognitive impairment), stored
per subject in ``external_meta["group"]``. Both groups are clinical patients.
"""
from __future__ import annotations

import csv
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from physioex.data.base import BasePhysioDataset, SubjectSpec, get_data_root
from physioex.data.datasets._hsp import (
    flag_missing_channels,
    edf_duration_sec,
    parse_bids_id,
    patient_grouped_splits,
    runs_to_events,
)
from physioex.data.events import SleepEvent
from physioex.data.cleaning.montage import CleanMontage, Fallback

logger = logging.getLogger("physioex.data")

SITES = ("S0001", "I0002", "I0006")
GROUPS = ("CI", "NCI")
ANNOTATIONS = ("expert", "caisr")

# Challenge stage code -> AASM label (W=0, N1=1, N2=2, N3=3, REM=4).
STAGE_MAP: Dict[int, int] = {1: 3, 2: 2, 3: 1, 4: 4, 5: 0}

RESP_CONCEPTS: Dict[str, Dict[int, str]] = {
    "expert": {
        1: "Obstructive apnea",
        2: "Central apnea",
        3: "Mixed apnea",
        4: "Obstructive hypopnea",
        5: "Central hypopnea",
        6: "Mixed hypopnea",
        7: "RERA",
        8: "Apnea",
        9: "Hypopnea",
    },
    "caisr": {
        1: "Obstructive apnea",
        2: "Central apnea",
        3: "Mixed apnea",
        4: "Hypopnea",
        5: "RERA",
    },
}
LIMB_CONCEPTS: Dict[str, Dict[int, str]] = {
    "expert": {
        1: "Limb movement",
        2: "PLM",
        3: "Left leg",
        4: "Right leg",
        5: "Left leg flex",
        6: "Right leg flex",
        7: "Both legs",
        8: "Left leg with arousal",
        9: "Right leg with arousal",
        10: "Generic movement",
        11: "Left foot pointing/flexing",
        12: "Right foot pointing/flexing",
    },
    "caisr": {1: "Isolated limb movement", 2: "PLM"},
}

# Montages differ per site (labels counted over all 6,600 EDF headers, 05.12.2026):
# S0001 mostly re-referenced (C4-M1, E1-M2, CHIN1-CHIN2; some CHIN1-CHIN3, E2-M2, *-AVG);
# I0006 monopolar (C4, M1, E1, ChinL/ChinR); I0002 mixed (C4-M1, E1, E2, CHIN).
# Matching is case-insensitive. Monopolar/average-reference fallbacks come last.
HSP_EDF_CHANNEL_PREFERENCES: Dict[str, List] = {
    "EEG": [
        "C4-M1", "C3-M2", "F4-M1", "F3-M2", "O2-M1", "O1-M2",
        ("C4", "M1"), ("C3", "M2"), ("F4", "M1"), ("F3", "M2"), ("O2", "M1"), ("O1", "M2"),
        "C4-AVG", "C3-AVG", "C4", "C3",
    ],
    "EOG": [
        "E1-M2", "E2-M1", "E2-M2", ("E1", "M2"), ("E2", "M1"), "E1-AVG", "E2-AVG", "E1", "E2",
    ],
    "EMG": [
        "CHIN1-CHIN2", "CHIN1-CHIN3", ("ChinL", "ChinR"), ("CHIN1", "CHIN2"), ("ChinA", "ChinL"),
        "CHIN", "EMG",
    ],
    "ECG": ["EKG", "ECG", ("ECG-LA", "ECG-RA"), "ECG-LL"],
    "RESP": ["AIRFLOW", "PTAF", "THERM", "Thermistor", "Nasal Pressure", "NPT", "Flow", "CFLOW"],
    "THX": ["CHEST", "THORACIC", "Thorax"],
    "ABD": ["ABD", "ABDOMINAL", "Abdomen"],
}


def _to_bool(v: Any) -> Optional[bool]:
    s = str(v).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return None


def _to_float(v: Any) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(x) else x


class HSPChallengeDataset(BasePhysioDataset):
    """HSP nights of the Moody Challenge 2026 (Kaggle EDF release).

    Args:
        group: ``"CI"`` (cognitive impairment), ``"NCI"`` (none) or ``None``
            for both.
        site: ``"S0001"``, ``"I0002"``, ``"I0006"`` or ``None`` for all.
        annotations: ``"expert"`` (human scoring, default) or ``"caisr"``
            (CAISR automated scoring). Nights without the chosen annotation
            file are left out.
        min_duration_hours: nights shorter than this (EDF header) are left out.
        min_followup_years: if set, NCI nights are kept only when the patient
            was followed for at least this long after the PSG
            (``Time_to_Last_Visit``, days). NCI is "no diagnosis seen during
            follow-up", so a short follow-up is a weak negative. CI nights are
            never dropped. Default ``None`` keeps the whole release.
        root: path to the release directory (default
            ``<PHYSIOEX_DATA>/hsp-challenge2026-large``).
    """

    DATASET_NAME = "hsp_challenge"
    # Every variant (site, group) shares one header/signal cache; labels and
    # events get their own directory only for the CAISR annotations.
    CACHE_NAME = "hsp_challenge"
    DATASET_SUBDIR = "hsp-challenge2026-large"
    DEFAULT_EPOCH_LENGTH_SEC = 30.0
    #: Clean-channel recipe (physioex.data.cleaning). US sites, 60 Hz; most EDFs store referenced labels.
    CLEAN_MONTAGE = CleanMontage(
        eeg=["C4-M1", "C3-M2", ("C4", "M1"), ("C3", "M2")],
        eog=[("E1-M2", "E2-M2"), ("E1", "E2"), Fallback(("E1-M2", "E2-M1"), note="mixed mastoid reference")],
        chin=["CHIN1-CHIN2", "CHIN1-CHIN3", ("ChinL", "ChinR"), ("CHIN1", "CHIN2"), "CHIN", "EMG"],
        ecg=["EKG", "ECG", ("ECG-LA", "ECG-RA")],
        extra={
            "C3": ["C3-M2", ("C3", "M2")],
            "F3": ["F3-M2", ("F3", "M2")],
            "F4": ["F4-M1", ("F4", "M1")],
            "O1": ["O1-M2", ("O1", "M2")],
            "O2": ["O2-M1", ("O2", "M1")],
        },
        extra_eeg=["C3", "F3", "F4", "O1", "O2"],
        level="rich",
        mains=60.0,
    )

    CHANNEL_PREFERENCES = HSP_EDF_CHANNEL_PREFERENCES

    def __init__(
        self,
        group: Optional[str] = None,
        site: Optional[str] = None,
        annotations: str = "expert",
        min_duration_hours: float = 4.0,
        min_followup_years: Optional[float] = None,
        root: Optional[str] = None,
        **kwargs,
    ):
        if kwargs.get("epoch_length_sec") not in (None, 30, 30.0):
            raise ValueError(
                f"HSP stage files are scored in 30-s epochs; got epoch_length_sec={kwargs['epoch_length_sec']!r}"
            )
        if group is not None and group not in GROUPS:
            raise ValueError(f"group must be 'CI', 'NCI', or None; got {group!r}")
        if site is not None and site not in SITES:
            raise ValueError(f"site must be one of {SITES} or None; got {site!r}")
        if annotations not in ANNOTATIONS:
            raise ValueError(
                f"annotations must be 'expert' or 'caisr'; got {annotations!r}"
            )
        if min_followup_years is not None and float(min_followup_years) < 0:
            raise ValueError(f"min_followup_years must be >= 0; got {min_followup_years!r}")
        if root is None:
            root = str(get_data_root() / self.DATASET_SUBDIR)
        self.min_followup_years = None if min_followup_years is None else float(min_followup_years)
        self.group = group
        self.site = site
        self.annotations = annotations
        self.min_duration_hours = float(min_duration_hours)

        name = "hsp_challenge"
        if site:
            name += f"_{site.lower()}"
        if group:
            name += f"_{group.lower()}"
        if annotations != "expert":
            name += f"_{annotations}"
        self.DATASET_NAME = name
        self.LABELS_CACHE_NAME = "hsp_challenge" if annotations == "expert" else f"hsp_challenge_{annotations}"

        self._demographics = self._load_demographics(root)
        self._icd = self._load_icd(root)
        self._all_patients = sorted(
            {m["patient_id"] for m in self._demographics.values()}
        )
        super().__init__(root=root, **kwargs)

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    @staticmethod
    def _load_demographics(root: str) -> Dict[str, Dict[str, Any]]:
        """``demographics.csv`` keyed by session stem ``sub-..._ses-N``."""
        path = Path(root) / "demographics.csv"
        out: Dict[str, Dict[str, Any]] = {}
        if not path.exists():
            logger.warning("HSP Challenge demographics not found: %s", path)
            return out
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                stem = f"{row['BidsFolder']}_ses-{int(row['SessionID'])}"
                ci = _to_bool(row.get("Cognitive_Impairment"))
                out[stem] = {
                    "site": row.get("SiteID"),
                    "patient_id": str(row.get("BDSPPatientID")),
                    "session": int(row["SessionID"]),
                    "creation_time": row.get("CreationTime") or None,
                    "age": _to_float(row.get("Age")),
                    "sex": row.get("Sex") or None,
                    "race": row.get("Race") or None,
                    "ethnicity": row.get("Ethnicity") or None,
                    "bmi": _to_float(row.get("BMI")),
                    "cognitive_impairment": ci,
                    "group": None if ci is None else ("CI" if ci else "NCI"),
                    "time_to_event": _to_float(row.get("Time_to_Event")),
                    "time_to_last_visit": _to_float(row.get("Time_to_Last_Visit")),
                }
        return out

    @staticmethod
    def _load_icd(root: str) -> Dict[str, List[str]]:
        """``ICD_codes_CI.csv``: patient id -> sorted unique ICD-10/9 codes."""
        path = Path(root) / "ICD_codes_CI.csv"
        out: Dict[str, set] = defaultdict(set)
        if path.exists():
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    code = (row.get("ICD10") or row.get("ICD9") or "").strip()
                    if code:
                        out[str(row["BDSPPatientID"])].add(code)
        return {k: sorted(v) for k, v in out.items()}

    def _init_headers_and_resolution(self) -> None:
        super()._init_headers_and_resolution()
        flag_missing_channels(self)

    # ------------------------------------------------------------------
    # Subject discovery
    # ------------------------------------------------------------------

    def _annotation_path(self, edf: Path) -> Path:
        root = Path(self.root)
        site = edf.parent.name
        if self.annotations == "expert":
            return root / "human_annotations" / site / f"{edf.stem}_expert_annotations.edf"
        return root / "algorithmic_annotations" / site / f"{edf.stem}_caisr_annotations.edf"

    def _list_subjects(self) -> List[SubjectSpec]:
        base = Path(self.root) / "physiological_data"
        if not base.exists():
            return []
        sites = [self.site] if self.site else list(SITES)
        min_sec = self.min_duration_hours * 3600.0
        dropped = defaultdict(int)
        subjects: List[SubjectSpec] = []
        for site in sites:
            for edf in sorted((base / site).glob("*.edf")):
                stem = edf.stem
                meta = dict(self._demographics.get(stem, {}))
                if not meta:
                    try:
                        s, pid, ses = parse_bids_id(stem)
                    except ValueError:
                        dropped["bad_name"] += 1
                        continue
                    meta = {"site": s, "patient_id": pid, "session": ses, "group": None}
                    dropped["no_demographics" if self.group else "kept_without_demographics"] += 1
                    if self.group is not None:
                        continue
                if self.group is not None and meta.get("group") != self.group:
                    if meta.get("group") is None:
                        dropped["no_ci_label"] += 1
                    continue
                if self.min_followup_years is not None and meta.get("group") == "NCI":
                    fu = meta.get("time_to_last_visit")
                    if fu is None or fu < self.min_followup_years * 365.25:
                        dropped["short_followup"] += 1
                        continue
                ann = self._annotation_path(edf)
                if not ann.exists():
                    dropped["no_annotations"] += 1
                    continue
                if min_sec > 0:
                    try:
                        too_short = edf_duration_sec(edf) < min_sec
                    except (OSError, ValueError) as exc:
                        logger.warning("[%s] unreadable EDF header %s: %s", self.DATASET_NAME, edf.name, exc)
                        dropped["bad_header"] += 1
                        continue
                    if too_short:
                        dropped["short"] += 1
                        continue
                meta["icd_codes"] = self._icd.get(meta.get("patient_id"), [])
                subjects.append(
                    SubjectSpec(
                        subject_id=stem,
                        edf_path=edf,
                        label_path=ann,
                        external_meta=meta,
                    )
                )
        logger.info(
            "[%s] %d nights (site=%s, group=%s, annotations=%s); left out: %s",
            self.DATASET_NAME,
            len(subjects),
            self.site,
            self.group,
            self.annotations,
            dict(dropped),
        )
        return subjects

    # ------------------------------------------------------------------
    # Labels and events
    # ------------------------------------------------------------------

    def _read_annotation_channel(self, spec: SubjectSpec, kind: str):
        """Return ``(samples, fs)`` of ``<kind>_<annotations>`` or None."""
        import pyedflib

        label = f"{kind}_{self.annotations}"
        with pyedflib.EdfReader(str(spec.label_path)) as f:
            labels = [s.strip() for s in f.getSignalLabels()]
            if label not in labels:
                return None
            i = labels.index(label)
            return f.readSignal(i), float(f.getSampleFrequency(i))

    def _read_subject_labels(self, spec: SubjectSpec) -> np.ndarray:
        got = self._read_annotation_channel(spec, "stage")
        if got is None:
            raise ValueError(f"no stage_{self.annotations} channel in {spec.label_path}")
        samples, fs = got
        if abs(fs * 30.0 - 1.0) > 1e-3:
            raise ValueError(
                f"{spec.subject_id}: stage channel at {fs} Hz, expected one sample per 30-s epoch"
            )
        samples = np.nan_to_num(np.asarray(samples, dtype=np.float64), nan=-1.0)
        codes = np.rint(samples).astype(np.int64)
        labels = np.full(codes.shape[0], -1, dtype=np.int16)
        for code, stage in STAGE_MAP.items():
            labels[codes == code] = stage
        unknown = sorted(set(np.unique(codes).tolist()) - set(STAGE_MAP) - {0, 9, -1})
        if unknown:
            logger.warning(
                "[%s] %s: unknown stage codes set to -1: %s", self.DATASET_NAME, spec.subject_id, unknown
            )
        n_signal = int(edf_duration_sec(spec.edf_path) // self.epoch_length_sec)
        return labels[:n_signal]

    def _read_subject_events(self, spec: SubjectSpec) -> List[SleepEvent]:
        events: List[SleepEvent] = []
        for kind, etype, concepts in (
            ("arousal", "arousal", {1: "Arousal"}),
            ("resp", "respiratory", RESP_CONCEPTS[self.annotations]),
            ("limb", "limb_movement", LIMB_CONCEPTS[self.annotations]),
        ):
            got = self._read_annotation_channel(spec, kind)
            if got is not None:
                events.extend(runs_to_events(got[0], got[1], etype, concepts))
        events.sort(key=lambda e: e.onset_sec)
        return events

    # ------------------------------------------------------------------
    # Splits
    # ------------------------------------------------------------------

    def get_splits(self, fold: int = 0):
        """70/15/15 by patient over the whole release (seed ``42 + fold``).

        The shuffle covers every patient in ``demographics.csv``, so a patient
        is in the same split whatever ``group``/``site``/``annotations`` filter
        this instance uses.
        """
        pairs = [
            (s.subject_id, s.external_meta.get("patient_id", s.subject_id))
            for s in self._subjects
        ]
        return patient_grouped_splits(pairs, self._all_patients or [p for _, p in pairs], fold)
