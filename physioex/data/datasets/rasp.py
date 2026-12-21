"""RASP (Retrospective Analysis of Sleep in Pediatric populations), NSRR ``rasp``.

Clinical paediatric polysomnograms from several US sleep centres.  Each site
is a separate unit, selected with ``site``; only the sites with a hypnogram
are read:

=====  ==============  ==========  ==========  ======================
site   unit name       recordings  children    sampling
=====  ==============  ==========  ==========  ======================
nih    ``rasp_nih``    320 (410)   156 (212)   200 Hz, pre-referenced
bch    ``rasp_bch``    150         150         512 / 256 Hz
nyu    ``rasp_nyu``    49          49          256 Hz, mostly EDF+D
=====  ==============  ==========  ==========  ======================

At NIH most children have several nights (up to 5; 133 of 212 children):
:meth:`RASPDataset.get_splits` keeps all nights of a child in one split.
90 NIH recordings are EEG-only (16 channels of the 10-20 system against an
unstated reference, no EOG, chin or ECG); they are listed only with
``eeg_only=True`` (the counts in brackets above; default off), and their
clean night is the C4 (else C3) electrode as recorded, with F7-F8 standing in
for the horizontal EOG (frontal electrodes pick up lateral eye movements, but
this is not an EOG recording), at the ``poor`` level.  4 NIH recordings have
no stage rows and are never listed.  Two recordings are excluded by default
(:attr:`RASPDataset.EXCLUDED_SUBJECTS`; ``exclude_subjects=[]`` keeps them):
a 0.9 h NIH recording (111 epochs, Wake/N1/N2 only) and an NYU night scored
Wake / N3 only.

Layout on disk::

    <root>/
        original/
            <site>/<stem>.edf
            <site>/<stem>.annot
            rasp-dataset-<version>.csv   (nsrrid, encounter, edfid, siteid, age_years, sex_mf, ...)

Session id = EDF stem.  Metadata: the dataset CSV row of the recording.  Its
``edfid`` does not always match the file on disk (some NIH ids carry a
trailing ``B``/``BBB``, one NYU file name misspells ``patient``): rows are
joined on the stem with those differences removed, which matches every
recording one to one.  CSV ``siteid`` is ``nimh`` for the ``nih`` folder.
Age is ``age_years``, sex ``sex_mf``.

Channels (every signal is declared in uV):

- nih: EEG ``C4_A1`` / ``C3_A2`` (and F, O, P, T against the contralateral
  mastoid), EOG ``LOC_A2`` / ``ROC_A1``, chin ``CHIN_1_CHIN_2`` (4 spellings),
  ECG ``EKG_1_EKG_2`` or ``EKG``.  No legs, belts or pulse oximetry.
- bch: common reference; C4-M1 / C3-M2 (A1/A2 on 11 nights), LOC/ROC (E1/E2
  on 6), CHIN1-CHIN2, ECGL-ECGR (else ECG_LL-ECGR, ECG_LA-ECG_RA), legs
  ``RLEG`` / ``LLEG`` (already bipolar; their ``.1`` twins are flat) or
  RAT1-RAT2 / LAT1-LAT2, belts ``CHEST`` and ``ABD`` (``ABDOMEN``), pleth
  ``PWAVE`` (``Pleth`` is dead, see below).
- nyu: C4-M1 / C3-M2 (A1/A2 on one night), LOC/ROC, CHIN1-CHIN2, ECGL-ECGR,
  RAT1-RAT2 / LAT1-LAT2, ``CHEST``, ``ABD``, ``PLETH``.

Several layouts carry channels that are flat for the whole night although
their header range is valid (``PPG``, ``Chest.1``, ``Abdomen``, ``SpO2``,
``Position``).  The BCH ``Pleth`` signal (98 nights) has its physical minimum
written as ``-4.3e+09`` and at least 99.9 % of its samples at the digital
rails on every night: it carries no waveform.  The header probe reads 12
one-minute windows spread over the night and treats a signal as dead when at
least half of them have a standard deviation below 1e-3 uV or at least 99 %
of their digital samples at the rails
(:func:`~physioex.data.readers.edf.flat_channel_labels`); dead signals are not
available to channel resolution, so the first *live* candidate wins.

Stage labels come from the Luna ``.annot`` file
(:func:`~physioex.data.readers.annotations.parse_luna_annot_seconds`): one
row per 30 s epoch, ``start`` in seconds.  W/N1/N2/N3/R map to 0-4; ``NR``
(NREM without substage, infants), ``?`` and ``N_A`` are unscored (-1) and keep
their slot; rows more than 1 s off the epoch grid (inserted by the scoring
software, 77 rows in 29 nights, each in a slot already covered by an on-grid
row) are dropped.  ``edf_annot`` rows (EDF+ notes) are skipped.

Time origin.  Most NYU files are ``EDF+D``: recording paused 1-9 times
(median 3 min, up to 78 min in all).  Their stage rows run on the clock, gaps
included.  They are read with
:class:`~physioex.data.readers.edf.GapAwareEdfReader`: every record at its own
onset, gaps as zeros, and every epoch that overlaps a gap is unscored.  Sample
0 of a recording is placed on the stage grid: for an ``EDF+D`` file at the
first record onset plus the grid phase (within 0.1 s for 44 of 47 files, one
file has its grid 7.3 s before the first record); for a contiguous EDF the
grid sits 0-1 s after the header start second, which is the fractional start
second the plain EDF header cannot store (the grid is 0.04 s after the
``Start_Recording`` note on every BCH night, as on the EDF+D files where the
first record onset is known), so the signal is not shifted.  The labels of a
contiguous file whose grid phase exceeds 1 s raise.

Every EDF read of the pipeline goes through :meth:`RASPDataset._open_edf`, so
the header, the raw channels, the clean inputs and the cardiorespiratory
channels all see the same timeline.

Validation (NSRR release read on 20.12.2026).  Raw check: 615 files at the
three sites, no read errors.  The 3 contiguous NYU files read with
:class:`~physioex.data.readers.edf.GapAwareEdfReader` equal pyedflib on every
signal.  The numbers below were computed before the two exclusions (321 NIH
PSG and 50 NYU nights).  Stage alignment: the AUC of EEG delta power for N3
against N2, per night, scanned over epoch lags -2..2, peaks at lag 0 for the
population of every site (mean AUC at lag 0: nih 0.96, bch 0.90, nyu 0.91);
wake chin EMG AUC 0.84 / 0.90 / 0.87.  BCH and NYU stay below 0.95 (149 of
150 BCH and 28 of 50 NYU children are under five); the lag peak is the
alignment evidence.  Median per-epoch EEG amplitude 26 / 40 / 47 uV (CHAT 29,
PATS 30, CFS 15 uV).  BCH heart rate from PWAVE matches ECG within 0.7 bpm
(median).  At NYU the PPG heart rate agrees with ECG on part of the nights
only (median difference 10 bpm), independent of the recording gaps: a
property of the signal, not of the reader.  BCH: PPG from ``PWAVE`` on 133
nights, none on 17.  Zero-shot SeqSleepNet (adult-trained) scores kappa 0.27
at NIH (CHAT: 0.19-0.22) and near chance at BCH and NYU (0.07, 0.06).  Age
alone does not explain the gap (children aged 2-5: median night kappa 0.24 at
NIH, 0.05 at BCH, 0.02 at NYU).  Per-night kappa falls with EEG amplitude
(Spearman -0.50 at NIH, -0.44 at BCH, -0.16 at NYU) and is unrelated to the
N3 delta AUC.  The cause is amplitude, not the labels: with each night's EEG
rescaled to a robust standard deviation (IQR / 1.349) of 16 uV, kappa is 0.50
/ 0.43 / 0.48 and the lag scan peaks at 0 at all three sites.
"""
from __future__ import annotations

import dataclasses
import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from physioex.data.base import SubjectSpec, get_data_root
from physioex.data.cleaning.montage import CleanMontage, Fallback
from physioex.data.datasets._nsrr import _NSRRBaseDataset, _read_csv_rows
from physioex.data.readers.annotations import (
    LUNA_ANNOT_SECONDS_STAGE_MAP,
    luna_annot_stage_phase,
    parse_luna_annot_seconds,
)
from physioex.data.readers.edf import (
    GapAwareEdfReader,
    edf_is_discontinuous,
    flat_channel_labels,
    open_edf,
    probe_edf_header,
)

logger = logging.getLogger("physioex.data")

#: Site folder -> CSV ``siteid``.
RASP_SITES: Dict[str, str] = {"nih": "nimh", "bch": "bch", "nyu": "nyu"}

#: EOG labels of the NIH full PSG; a NIH recording without any is EEG-only.
_NIH_EOG = ("LOC_A2", "ROC_A1", "LOC_A1")

#: Largest grid phase (s) accepted for a contiguous EDF (fractional start second).
_MAX_PLAIN_PHASE_SEC = 1.0

#: CSV columns kept in the subject metadata (no free-text diagnoses).
_CSV_COLUMNS = ("nsrrid", "encounter", "siteid", "typical", "dx_asd", "dx_trisomy21")


def _join_key(stem: str) -> str:
    """CSV ``edfid`` stem / EDF stem -> join key (trailing ``B`` runs and the
    ``patinet`` misspelling removed)."""
    return re.sub(r"B+$", "", stem.replace("patinet", "patient"))


def _has_stage_rows(annot: Path) -> bool:
    with open(annot) as f:
        f.readline()
        for line in f:
            if line.split("\t", 1)[0].strip() in LUNA_ANNOT_SECONDS_STAGE_MAP:
                return True
    return False


def _edf_labels(edf: Path) -> List[str]:
    with open(edf, "rb") as fh:
        head = fh.read(256)
        n = int(head[252:256])
        lab = fh.read(16 * n)
    return [lab[16 * i : 16 * (i + 1)].decode("latin-1").strip() for i in range(n)]


class RASPDataset(_NSRRBaseDataset):
    """RASP (NSRR), one site per instance: ``rasp_nih``, ``rasp_bch``, ``rasp_nyu``.

    Parameters
    ----------
    root : str
        RASP directory (contains ``original/``).  Default ``<data_root>/rasp``.
    site : str
        ``"nih"`` (default), ``"bch"`` or ``"nyu"``.
    eeg_only : bool
        NIH only: also list the 90 EEG-only recordings (default ``False``).
    exclude_subjects : iterable of str
        EDF stems to leave out.  ``None`` uses :attr:`EXCLUDED_SUBJECTS`; pass
        ``[]`` to keep every recording.
    **kwargs
        Forwarded to :class:`_NSRRBaseDataset` / :class:`BasePhysioDataset`.
    """

    DATASET_NAME = "rasp_nih"  # overridden in __init__
    DATASET_SUBDIR = "rasp"
    LABELS_REVISION = 1

    #: Recordings left out by default (EDF stems).  None so far: the nights
    #: whose scoring has no NREM substage (infants, ``NR``) are kept with -1.
    #: Recordings left out by default (subject ids are EDF stems); pass
    #: ``exclude_subjects=[]`` to keep them.  Found by the raw check of the
    #: NSRR release (615 nights at the three sites):
    #:
    #: - a 0.9 h recording with 111 scored epochs (Wake, N1 and N2 only);
    #: - a night scored Wake / N3 only (no N1, N2 or REM): not a usable
    #:   five-class scoring.
    EXCLUDED_SUBJECTS: frozenset = frozenset(
        {
            "Record209_EDF",  # nih: 0.9 h recording, W / N1 / N2 only
            "patient17",  # nyu: scored W / N3 only
        }
    )

    #: Clean-channel recipe (physioex.data.cleaning).  US sites, 60 Hz.  NIH is
    #: pre-referenced (``C4_A1``), BCH/NYU use a common reference.
    CLEAN_MONTAGE = CleanMontage(
        eeg=[
            "C4_A1",
            ("C4", "M1"),
            ("C4", "A1"),
            "C3_A2",
            ("C3", "M2"),
            ("C3", "A2"),
            Fallback("C4", "poor", "EEG-only night: C4 against an unstated reference"),
            Fallback("C3", "poor", "EEG-only night: C3 against an unstated reference"),
        ],
        eog=[
            ("LOC_A2", "ROC_A1"),
            ("LOC", "ROC"),
            ("E1", "E2"),
            Fallback(
                ("F7", "F8"), "poor", "EEG-only night: F7-F8 as horizontal EOG proxy"
            ),
        ],
        chin=[
            "CHIN_1_CHIN_2",
            "Chin_1_Chin_2",
            "Chin1_Chin2",
            "Chin1_Chin_2",
            ("CHIN1", "CHIN2"),
            ("CHIN1", "CHIN3"),
            ("CHIN2", "CHIN3"),
        ],
        leg_l=["LLEG", ("LAT1", "LAT2")],
        leg_r=["RLEG", ("RAT1", "RAT2")],
        ecg=[
            "EKG_1_EKG_2",
            "EKG",
            "ECG_1_ECG2",
            ("ECGL", "ECGR"),
            ("ECG_LL", "ECGR"),
            ("ECG_LA", "ECG_RA"),
        ],
        extra={
            "C3": ["C3_A2", ("C3", "M2"), ("C3", "A2")],
            "F3": ["F3_A2", ("F3", "M2"), ("F3", "A2")],
            "F4": ["F4_A1", ("F4", "M1"), ("F4", "A1")],
            "O1": ["O1_A2", ("O1", "M2"), ("O1", "A2")],
            "O2": ["O2_A1", ("O2", "M1"), ("O2", "A1")],
        },
        extra_eeg=["C3", "F3", "F4", "O1", "O2"],
        level="rich",
        mains=60.0,
    )

    CHANNEL_PREFERENCES: Dict[str, List] = {
        "EEG": [
            ("C3", "M2"),
            ("C4", "M1"),
            ("C3", "A2"),
            ("C4", "A1"),
            ("F3", "M2"),
            ("F4", "M1"),
            ("O1", "M2"),
            ("O2", "M1"),
            "C3_A2",
            "C4_A1",
            "F3_A2",
            "F4_A1",
            "O1_A2",
            "O2_A1",
            "C3",
            "C4",
        ],
        "EOG": [
            ("LOC", "M2"),
            ("ROC", "M1"),
            ("E1", "M2"),
            ("E2", "M1"),
            "LOC_A2",
            "ROC_A1",
        ],
        "EMG": [
            ("CHIN1", "CHIN2"),
            ("CHIN1", "CHIN3"),
            ("CHIN2", "CHIN3"),
            "CHIN_1_CHIN_2",
            "Chin_1_Chin_2",
            "Chin1_Chin2",
            "Chin1_Chin_2",
        ],
        "ECG": [
            ("ECGL", "ECGR"),
            ("ECG_LL", "ECGR"),
            ("ECG_LA", "ECG_RA"),
            "EKG_1_EKG_2",
            "EKG",
            "ECG_1_ECG2",
        ],
        "PPG": ["Pleth", "PWAVE"],
        "THX": ["CHEST"],
        "ABD": ["ABD", "ABDOMEN"],
    }

    def __init__(
        self,
        root: Optional[str] = None,
        site: str = "nih",
        eeg_only: bool = False,
        exclude_subjects: Optional[Iterable[str]] = None,
        **kwargs,
    ):
        if site not in RASP_SITES:
            raise ValueError(f"Unknown site {site!r}. Available: {list(RASP_SITES)}")
        if root is None:
            root = str(get_data_root() / self.DATASET_SUBDIR)
        self._site = site
        self._eeg_only = bool(eeg_only) and site == "nih"
        self.DATASET_NAME = f"rasp_{site}"
        self._exclude = frozenset(
            self.EXCLUDED_SUBJECTS if exclude_subjects is None else exclude_subjects
        )
        self._origins: Dict[str, float] = {}
        self._metadata = self._load_metadata(root, site)
        super().__init__(root=root, **kwargs)

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    @classmethod
    def _load_metadata(cls, root: str, site: str) -> Dict[str, Dict[str, Any]]:
        """CSV rows of the site keyed by the join key of ``edfid`` (newest CSV)."""
        found = sorted((Path(root) / "original").glob("rasp-dataset-*.csv"))
        if not found:
            logger.warning(
                "RASPDataset CSV not found under %s", Path(root) / "original"
            )
            return {}
        meta: Dict[str, Dict[str, Any]] = {}
        for row in _read_csv_rows(found[-1]):
            if str(row.get("siteid")) != RASP_SITES[site] or not row.get("edfid"):
                continue
            key = _join_key(Path(str(row["edfid"])).stem)
            if key in meta:
                raise ValueError(
                    f"RASP CSV: two rows join to the same recording ({key})"
                )
            out = {c: row.get(c) for c in _CSV_COLUMNS}
            out["nsrrid"] = None if row.get("nsrrid") is None else str(row["nsrrid"])
            out["age"] = row.get("age_years")
            sex = str(row.get("sex_mf") or "").strip().lower()
            out["nsrr_sex"] = {"m": "male", "f": "female"}.get(sex)
            meta[key] = out
        return meta

    def _nsrrid_of(self, subject_id: str) -> str:
        row = self._metadata.get(_join_key(subject_id)) or {}
        return row.get("nsrrid") or subject_id

    def _row_key_of(self, subject_id: str) -> Optional[str]:
        return _join_key(subject_id)

    # ------------------------------------------------------------------
    # Subjects
    # ------------------------------------------------------------------

    def _list_subjects(self) -> List[SubjectSpec]:
        folder = Path(self.root) / "original" / self._site
        specs: List[SubjectSpec] = []
        for edf in sorted(folder.glob("*.edf")):
            annot = edf.with_suffix(".annot")
            if not annot.exists() or edf.stem in self._exclude:
                continue
            if not _has_stage_rows(annot):
                continue
            eeg_only = self._site == "nih" and not any(
                lab in _NIH_EOG for lab in _edf_labels(edf)
            )
            if eeg_only and not self._eeg_only:
                continue
            spec = SubjectSpec(subject_id=edf.stem, edf_path=edf, label_path=annot)
            spec.external_meta["eeg_only"] = eeg_only
            row = self._subject_row(spec.subject_id)
            if row is not None:
                spec.external_meta.update(row)
            specs.append(spec)
        return specs

    def get_splits(self, fold: int = 0, split: Optional[str] = None):
        """70/15/15 by child (``nsrrid``, seed ``42 + fold``) over the site's CSV.

        A child with several nights (NIH) stays in one split, whatever
        ``eeg_only`` or ``exclude_subjects`` this instance uses.  ``split``
        other than ``None`` is handled by :class:`_NSRRBaseDataset`.
        """
        if split is not None:
            return super().get_splits(fold=fold, split=split)
        from physioex.data.datasets._hsp import patient_grouped_splits

        pairs = [(s.subject_id, self._nsrrid_of(s.subject_id)) for s in self._subjects]
        everyone = sorted(
            {r["nsrrid"] for r in self._metadata.values() if r.get("nsrrid")}
        )
        return patient_grouped_splits(pairs, everyone, fold)

    # ------------------------------------------------------------------
    # EDF access: one timeline for every consumer
    # ------------------------------------------------------------------

    def _origin_sec(self, spec: SubjectSpec) -> float:
        """Time of signal sample 0 on the ``.annot`` clock (see module docstring)."""
        sid = spec.subject_id
        if sid not in self._origins:
            if edf_is_discontinuous(spec.edf_path):
                ref = float(GapAwareEdfReader(spec.edf_path).record_onsets[0])
            else:
                ref = 0.0
            phase = luna_annot_stage_phase(
                spec.label_path, ref_sec=ref, epoch_length_sec=self.epoch_length_sec
            )
            phase = 0.0 if phase is None else float(phase)
            if ref == 0.0 and abs(phase) > _MAX_PLAIN_PHASE_SEC:
                raise ValueError(
                    f"[{self.DATASET_NAME}] {sid}: stage grid {phase:.2f} s off the "
                    "start of a contiguous EDF"
                )
            self._origins[sid] = ref + phase
        return self._origins[sid]

    def _open_edf(self, spec: SubjectSpec):
        """pyedflib for a contiguous EDF; :class:`GapAwareEdfReader` for ``EDF+D``,
        with sample 0 on the stage grid."""
        if edf_is_discontinuous(spec.edf_path):
            return open_edf(
                spec.edf_path, gap_aware=True, origin_sec=self._origin_sec(spec)
            )
        return open_edf(spec.edf_path)

    def _read_edf_header(self, spec: SubjectSpec):
        """Header through :meth:`_open_edf`, with the flat signals marked dead."""
        header = probe_edf_header(spec.edf_path, opener=lambda: self._open_edf(spec))
        with self._open_edf(spec) as f:
            dt = f.getStartdatetime()
            flat = flat_channel_labels(f)
        if dt is not None:
            header.start_sec = float(dt.hour * 3600 + dt.minute * 60 + dt.second)
        dead = list(header.dead_channels) + [
            c for c in flat if c not in header.dead_channels
        ]
        header.dead_channels = dead
        header.available_channels = [
            c for c in header.available_channels if c not in dead
        ]
        return header

    def _edf_indices(self, spec: SubjectSpec, resolved):
        """``resolved`` with its indices taken from the EDF signal list by label.

        Channel resolution runs on the live labels only, so its indices count
        positions in that list; the reader needs the signal's position in the
        file.  The labels are unique in every RASP file.
        """
        if not resolved._indices:
            # Virtual channels (clean montage, cardio-respiratory) carry no
            # EDF index: the base class routes them to their own reader.
            return resolved
        header = self._header_for(spec)
        full = [c.upper().strip() for c in header.channel_fs]
        phys = (
            resolved.physical
            if isinstance(resolved.physical, tuple)
            else (resolved.physical,)
        )
        idx = tuple(full.index(str(p).upper().strip()) for p in phys)
        return dataclasses.replace(resolved, _indices=idx)

    def _read_subject_channel(self, spec: SubjectSpec, resolved):
        return super()._read_subject_channel(spec, self._edf_indices(spec, resolved))

    def _channel_header(self, spec: SubjectSpec, resolved) -> Dict:
        return super()._channel_header(spec, self._edf_indices(spec, resolved))

    # ------------------------------------------------------------------
    # Labels
    # ------------------------------------------------------------------

    def _read_subject_labels(self, spec: SubjectSpec) -> np.ndarray:
        origin = self._origin_sec(spec)
        with self._open_edf(spec) as f:
            duration = float(f.getFileDuration())
            gaps: List[Tuple[float, float]] = list(getattr(f, "gaps_sec", []))
        labels = parse_luna_annot_seconds(
            spec.label_path,
            duration_sec=duration,
            origin_sec=origin,
            epoch_length_sec=self.epoch_length_sec,
        )
        ep = float(self.epoch_length_sec)
        for a, b in gaps:  # no signal: unscored
            labels[int(a // ep) : int(np.ceil(b / ep))] = -1
        return labels

    def _read_subject_events(self, spec: SubjectSpec):
        # Stages only: the .annot files of RASP carry no scored events.
        return []
