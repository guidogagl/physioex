"""MNC (Mignot Nature Communications narcolepsy collection), NSRR ``mnc``.

Clinical and research PSG from the narcolepsy studies of Stephansen et al.
(2018, *Nat. Commun.* 9:5229).  NSRR ships seven cohorts; only three carry a
sleep-stage hypnogram, and each is a separate unit selected with ``cohort``:

======  ============  ===========  ==============================================
cohort  unit name     recordings   content
======  ============  ===========  ==============================================
ssc     ``mnc_ssc``   768          Stanford Sleep Cohort (clinical, 128 Hz EEG)
cnc     ``mnc_cnc``   78           Chinese narcolepsy cohort (T1 narcolepsy +
                                   controls; 200-512 Hz)
dhc     ``mnc_dhc``   83           Danish hypersomnia cohort (T1 narcolepsy,
                                   other hypersomnia, controls; ~18 h records)
======  ============  ===========  ==============================================

``khc``, ``ihc``, ``fhc``, ``is-rc`` and the ``chc2-*`` CNC recordings have no
hypnogram and are not listed (4 SSC EDFs without XML neither).

Layout on disk (flat per cohort; ``dhc`` has ``training/`` and
``test/{controls,nc-lh,nc-nh}/`` sub-folders)::

    <root>/
        cohorts_deid.xlsx
        ssc/ssc_4688_1-nsrr.{edf,xml,eannot}
        cnc/chp046-nsrr.{edf,xml,eannot}
        dhc/test/controls/Sub53-nsrr.{edf,xml,eannot}

Session id = EDF stem without ``-nsrr``.  Labels come from the Luna XML via
:func:`~physioex.data.readers.annotations.parse_luna_xml` (NREM3+NREM4 -> N3;
``unscored``/``8``/``9``/blank/``NaN`` -> -1; any other class raises).  The
``.eannot`` files agree with the XML epoch by epoch except ``ssc_7272_1``
(``NN1``/``NN2``/``NN3`` codes in the eannot) and ``dhc`` ``N0020``/``N0022``
(103 epochs ``Nwake`` in the eannot where the XML has NREM1); the XML is used.

SSC label offset.  In SSC recordings whose EDF duration is not a whole number
of 30 s epochs (651 of 772; remainder 5-25 s) the hypnogram is one epoch
early: label ``t`` describes signal epoch ``t + 1``.  A MASS-trained
SeqSleepNet, zero-shot, peaks at lag -1 on 95 % of those nights and at lag 0
on 94 % of the nights with a whole-epoch duration (and at lag 0 on CNC, DHC,
CFS, ABC, CCSHS); the kappa gain is the same (~+0.05) for every remainder, so
the shift is a whole epoch.  The XML always holds ``floor(duration / 30)``
epochs and its start time equals the EDF start, so the files do not show the
cause.  With ``ssc_label_shift="auto"`` (default) those nights' labels move
one epoch later (first epoch -1, last label dropped); the rule reads only
the EDF header.  ``"none"`` keeps the labels as published (unit
``mnc_ssc_unshifted``, its own cache).

62 SSC EDFs carry ``NA`` as the header start time, which pyedflib refuses;
they are read through a repaired copy
(:func:`~physioex.data.readers.edf.edf_open_path`), the raw file is untouched.

Channels are single labelled derivations (no separate mastoids): EEG ``C3``
(then ``C4``; C4 is missing in 46 SSC nights), EOG ``E1``/``E2``, chin EMG
``cchin``/``cchin_l``/``chin``, ECG ``ECG``/``ECG1_2`` (absent in 16 CNC
nights), ``thorax``/``abdomen`` (absent in DHC).  The ``cs_*`` 100 Hz signals
are the authors' preprocessed copies of the same channels and are not used as
fallbacks.  SSC headers declare no unit and a +-50 physical range that the
samples exceed; DHC declares ``n/a``.  Both read as microvolts (median
band-limited amplitude matches CNC, which declares uV).

Subject metadata, from ``cohorts_deid.xlsx`` when the night is listed there
(SSC 251 of 768, CNC 79, DHC 79 of 83): ``diagnosis`` (``T1 NARCOLEPSY``,
``OTHER HYPERSOMNIA``, ``NON-NARCOLEPSY CONTROL``), ``narcolepsy_label``,
``csf_hypocretin``, ``dq0602`` and the Stephansen 2018 flags
``sleep_scoring_test``, ``narco_train``, ``narco_test_1``, ``narco_test_2``.
``get_splits(split="stephansen2018")`` returns the published sleep-scoring
test nights (SSC only; the other cohorts have none and raise).
"""
from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from physioex.data.base import BasePhysioDataset, SubjectSpec, get_data_root
from physioex.data.readers.annotations import LUNA_STAGE_MAP, parse_luna_xml
from physioex.data.cleaning.montage import CleanMontage

logger = logging.getLogger("physioex.data")

#: Cohorts with a sleep-stage hypnogram (sub-folder names under the MNC root).
MNC_COHORTS = ("ssc", "cnc", "dhc")

METADATA_FILE = "cohorts_deid.xlsx"

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}

# xlsx column header -> metadata key
_META_COLUMNS = {
    "Diagnosis": "diagnosis",
    "Label": "narcolepsy_label",
    "Used for sleep scoring training": "sleep_scoring_train",
    "Used for sleep scoring test": "sleep_scoring_test",
    "Used for narco training": "narco_train",
    "Used for narco testing sample 1": "narco_test_1",
    "used for narolepsy testing sample 2": "narco_test_2",
    "CSF hypocretin-1": "csf_hypocretin",
    "DQ0602": "dq0602",
}


def _col_index(ref: str) -> int:
    letters = re.match(r"[A-Z]+", ref).group(0)
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def read_xlsx_rows(path: Path) -> List[List[str]]:
    """Read the first sheet of an ``.xlsx`` as rows of strings (stdlib only)."""
    with zipfile.ZipFile(path) as z:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            sroot = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in sroot.findall("m:si", _NS):
                shared.append(
                    "".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t"))
                )
        sheets = sorted(
            n for n in z.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml$", n)
        )
        root = ET.fromstring(z.read(sheets[0]))
    rows: List[List[str]] = []
    for row in root.iter(f"{{{_NS['m']}}}row"):
        cells: Dict[int, str] = {}
        for c in row.findall("m:c", _NS):
            v = c.find("m:v", _NS)
            if c.get("t") == "inlineStr":
                text = "".join(t.text or "" for t in c.iter(f"{{{_NS['m']}}}t"))
            elif v is None or v.text is None:
                text = ""
            elif c.get("t") == "s":
                text = shared[int(v.text)]
            else:
                text = v.text
            cells[_col_index(c.get("r"))] = text
        width = max(cells) + 1 if cells else 0
        rows.append([cells.get(i, "") for i in range(width)])
    return rows


def normalise_id(raw: str) -> str:
    """Case- and padding-insensitive id: ``Sub004``/``Sub04-nsrr`` -> ``sub4``."""
    s = raw.strip().lower()
    if s.endswith("-nsrr"):
        s = s[: -len("-nsrr")]
    m = re.fullmatch(r"sub0*(\d+)", s)
    return f"sub{m.group(1)}" if m else s


def _meta_value(key: str, raw: str) -> Any:
    raw = raw.strip()
    if raw in ("", "."):
        return None
    if key == "diagnosis":
        return raw.strip("'")
    if key == "csf_hypocretin":
        try:
            return float(raw)
        except ValueError:
            return None
    try:
        return int(float(raw))
    except ValueError:
        return raw


def load_mnc_metadata(path: Path) -> Dict[tuple, Dict[str, Any]]:
    """``{(cohort, normalised_id): metadata}`` from ``cohorts_deid.xlsx``."""
    rows = read_xlsx_rows(path)
    if not rows:
        return {}
    header = [h.strip() for h in rows[0]]
    idx = {h: i for i, h in enumerate(header)}
    out: Dict[tuple, Dict[str, Any]] = {}
    for r in rows[1:]:
        get = lambda h: r[idx[h]] if h in idx and idx[h] < len(r) else ""  # noqa: E731
        cohort, sid = get("Cohort").strip().lower(), get("ID")
        if cohort not in MNC_COHORTS or not sid.strip():
            continue
        key = (cohort, normalise_id(sid))
        if key in out:
            raise ValueError(f"{path}: duplicate row for {key}")
        out[key] = {k: _meta_value(k, get(col)) for col, k in _META_COLUMNS.items()}
    return out


def edf_duration_sec(edf_path: Path) -> float:
    """Recording duration from the EDF header (number of records x record duration)."""
    with open(edf_path, "rb") as fh:
        head = fh.read(256)
    return int(head[236:244]) * float(head[244:252])


def ssc_needs_shift(edf_path: Path, epoch_length_sec: float = 30.0) -> bool:
    """SSC rule: the hypnogram is one epoch early when the EDF duration is not a
    whole number of epochs (see the module docstring)."""
    rem = edf_duration_sec(edf_path) % epoch_length_sec
    return min(rem, epoch_length_sec - rem) > 1e-6


class MNCDataset(BasePhysioDataset):
    """NSRR MNC, one scored cohort per instance: ``mnc_ssc``, ``mnc_cnc``, ``mnc_dhc``.

    Parameters
    ----------
    root : str
        Top-level MNC directory (contains the cohort folders and
        ``cohorts_deid.xlsx``).  Default ``<data_root>/mnc``.
    cohort : str
        ``"ssc"`` (default), ``"cnc"`` or ``"dhc"``.
    ssc_label_shift : str
        ``"auto"`` (default): SSC nights whose EDF duration is not a multiple of
        30 s get their labels moved one epoch later.  ``"none"``: labels as
        published (unit ``mnc_ssc_unshifted``).  Ignored for CNC and DHC.
    **kwargs
        Forwarded to :class:`BasePhysioDataset`.
    """

    DATASET_NAME = "mnc_ssc"  # overridden in __init__
    DATASET_SUBDIR = "mnc"
    DEFAULT_EPOCH_LENGTH_SEC = 30.0
    #: 2: SSC one-epoch label shift (``ssc_label_shift='auto'``).
    LABELS_REVISION = 2

    #: Clean-channel recipe (physioex.data.cleaning). C3/C4 as stored (reference not in the label);
    #: mains 60 Hz (SSC/CNC, US); the DHC unit is Danish (50 Hz): to verify.
    CLEAN_MONTAGE = CleanMontage(
        eeg=["C4", "C3"],
        eog=[("E1", "E2")],
        chin=["cchin", "cchin_l", "chin", ("lchin", "rchin")],
        ecg=["ECG", "ECG1_2"],
        extra={"C3": ["C3"]},
        extra_eeg=["C3"],
        level="poor",
        mains=60.0,
        notes="DHC mains 50 Hz to verify",
    )

    CHANNEL_PREFERENCES: Dict[str, List] = {
        "EEG": ["C3", "C4"],
        "EOG": ["E1", "E2"],
        "EMG": ["cchin", "cchin_l", "chin", ("lchin", "rchin")],
        "ECG": ["ECG", "ECG1_2"],
        "ABD": ["abdomen"],
        "THX": ["thorax"],
    }

    def __init__(
        self,
        root: Optional[str] = None,
        cohort: str = "ssc",
        ssc_label_shift: str = "auto",
        **kwargs,
    ):
        if cohort not in MNC_COHORTS:
            raise ValueError(
                f"Unknown cohort {cohort!r}. Available: {list(MNC_COHORTS)}"
            )
        if ssc_label_shift not in ("auto", "none"):
            raise ValueError(
                f"ssc_label_shift must be 'auto' or 'none'; got {ssc_label_shift!r}"
            )
        if root is None:
            root = str(get_data_root() / self.DATASET_SUBDIR)
        self._cohort = cohort
        self._shift = cohort == "ssc" and ssc_label_shift == "auto"
        self.DATASET_NAME = f"mnc_{cohort}"
        if cohort == "ssc" and ssc_label_shift == "none":
            self.DATASET_NAME = "mnc_ssc_unshifted"
        meta_path = Path(root) / METADATA_FILE
        if meta_path.exists():
            self._metadata = load_mnc_metadata(meta_path)
        else:
            logger.warning("MNC metadata %s not found", meta_path)
            self._metadata = {}
        super().__init__(root=root, **kwargs)

    def _list_subjects(self) -> List[SubjectSpec]:
        cdir = Path(self.root) / self._cohort
        if not cdir.exists():
            return []
        subjects: List[SubjectSpec] = []
        for edf in sorted(cdir.rglob("*-nsrr.edf")):
            xml = edf.with_suffix(".xml")
            if not xml.exists():
                continue
            sid = edf.name[: -len("-nsrr.edf")]
            meta: Dict[str, Any] = {"cohort": self._cohort}
            group = edf.parent.relative_to(cdir).as_posix()
            if group != ".":
                meta["group"] = group
            meta.update(self._metadata.get((self._cohort, normalise_id(sid)), {}))
            subjects.append(
                SubjectSpec(
                    subject_id=sid, edf_path=edf, label_path=xml, external_meta=meta
                )
            )
        return subjects

    def _read_subject_labels(self, spec: SubjectSpec) -> np.ndarray:
        labels = parse_luna_xml(
            spec.label_path, LUNA_STAGE_MAP, self.DEFAULT_EPOCH_LENGTH_SEC
        )
        if self._shift and len(labels) and ssc_needs_shift(spec.edf_path):
            labels = np.concatenate([np.full(1, -1, dtype=labels.dtype), labels[:-1]])
        return labels

    def get_splits(self, fold: int = 0, split: Optional[str] = None):
        """``split="stephansen2018"``: the sleep-scoring test nights of
        Stephansen et al. (2018), test only (train/valid empty).  ``None``:
        default random 70/15/15."""
        if split is None:
            return super().get_splits(fold=fold)
        if split != "stephansen2018":
            raise ValueError(f"Unknown split {split!r}; expected 'stephansen2018'")
        test = [
            s.subject_id
            for s in self._subjects
            if s.external_meta.get("sleep_scoring_test") == 1
        ]
        if not test:
            raise ValueError(
                f"[{self.DATASET_NAME}] no Stephansen 2018 sleep-scoring test nights "
                "(only the SSC cohort has them)"
            )
        return [], [], test
