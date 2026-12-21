"""HSP site I0003: pediatric clinical PSG (BDSP Human Sleep Project v3.0).

Children and adolescents referred to a pediatric sleep laboratory. HSP ships
no diagnoses for this site, so the whole cohort is one clinical group
(``external_meta["group"] = "clinical"``); there is no healthy-control subset.

Layout on disk: one ``ZIP_STORED`` zip per night, holding the BIDS session
folder of the HSP release (a CCSHS-like channel subset)::

    <root>/
        I0003_psg_metadata_<date>.csv      optional: age, sex, study type
        sub-I0003<PID>_ses-<N>.zip
            sub-.../ses-N/sub-..._ses-N_scans.tsv
            sub-.../ses-N/psg/..._task-psg_channels.tsv
            sub-.../ses-N/psg/..._task-psg_eeg.json          RecordingDuration
            sub-.../ses-N/psg/..._task-psg_sleepstage.csv
            sub-.../ses-N/psg/..._task-psg_eventannotations.csv
            sub-.../ses-N/psg/..._task-psg_eeg.zarr/<idx>/raw   Zarr v3, float32

Each Zarr group ``<idx>`` carries ``attributes.tsz`` = name, unit,
``rate_hz``. Rates are 200, 256 or 512 Hz depending on the night. EEG is
monopolar (``c3``, ``c4``, ``m1``, ``m2``, ...) and is re-referenced through
differential pairs (``("c4", "m1")``).

Time base (checked on 60 nights, 05.12.2026): ``sample_stamp_*`` in
``sleepstage.csv`` and ``Stamp`` in ``eventannotations.csv`` count samples of
the night's acquisition clock (= the EEG rate) and signal sample 0 is the
first ``sleepstage.csv`` row. Epochs sit on an exact 30 s grid from there;
the ``epoch`` column skips 0 and is not used. Scoring may run up to ~90 s
past the end of the signal: those epochs are dropped.

Reading needs ``zarr>=3`` (``pip install physioex[hsp]``); the zips are read
in place, nothing is extracted.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from physioex.data.base import BasePhysioDataset, SubjectSpec, get_data_root
from physioex.data.datasets._hsp import (
    flag_missing_channels,
    parse_bids_id,
    patient_grouped_splits,
    standard_event,
)
from physioex.data.events import SleepEvent
from physioex.data.readers.edf import EDFHeader, ResolvedChannel, _unit_scale_to_uv
from physioex.data.cleaning.montage import CleanMontage, Fallback

logger = logging.getLogger("physioex.data")

def _stamp(value) -> float:
    """Acquisition-clock stamp as a signed number.

    Stamps are unsigned 32-bit counters: rows scored before the clock origin
    are written as ``2**32 - n`` (e.g. 4294962458 for -4838).
    """
    v = float(value)
    return v - 2.0**32 if v >= 2.0**31 else v


# Age (years, AgeAtVisit) from which a visit belongs to the adult cohort.
ADULT_AGE = 18.0

# Bump when the per-night stats (duration, scored fraction) are computed differently.
_STATS_VERSION = 2

# Threads used to index the per-night zips (I/O bound on network storage).
_INDEX_WORKERS = int(os.environ.get("PHYSIOEX_HSP_INDEX_WORKERS", "16"))

STAGE_MAP: Dict[str, int] = {
    "WAKE": 0,
    "W": 0,
    "N1": 1,
    "N2": 2,
    "N3": 3,
    "N4": 3,  # R&K stage 4 -> N3
    "REM": 4,
    "R": 4,
    "UNSCORED": -1,
    "UNSCORABLE": -1,
    "MOVEMENT": -1,  # R&K movement time: not a sleep stage
}

HSP_ZARR_CHANNEL_PREFERENCES: Dict[str, List] = {
    # EEG is re-referenced from the monopolar electrodes. Part of I0003 also
    # stores "c4-m1", "f3-m2", ... groups, but those hold only NaN.
    "EEG": [
        ("c4", "m1"),
        ("c3", "m2"),
        ("f4", "m1"),
        ("f3", "m2"),
        ("o2", "m1"),
        ("o1", "m2"),
    ],
    "EOG": ["e1-m2", ("e1", "m2"), "e2-m1", ("e2", "m1")],
    "EMG": ["chin1-chin2", ("chin 1", "chin 2")],
    "ECG": ["ecg"],
    "PPG": ["pwave"],
    "RESP": ["airflow", "ptaf", "cflow"],
    "THX": ["chest"],
    "ABD": ["abd"],
}


def _import_zarr():
    try:
        import zarr  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised via monkeypatch
        raise ImportError(
            "HSPPediatricDataset reads Zarr v3 stores: install it with "
            "`pip install 'physioex[hsp]'` (zarr>=3)."
        ) from exc
    import zarr

    return zarr


class _NightZip:
    """Index of one night's zip: member paths and Zarr channel table."""

    def __init__(self, path: Path):
        self.path = Path(path)
        with zipfile.ZipFile(self.path) as z:
            names = z.namelist()
            roots = [n for n in names if n.endswith(".zarr/zarr.json")]
            if not roots:
                raise ValueError(f"no Zarr store in {self.path}")
            self.zarr_root = roots[0][: -len("/zarr.json")]
            depth = self.zarr_root.count("/") + 2
            self.channels: Dict[str, Dict[str, Any]] = {}
            for n in names:
                if (
                    n.startswith(self.zarr_root + "/")
                    and n.endswith("/zarr.json")
                    and n.count("/") == depth
                ):
                    attrs = json.loads(z.read(n)).get("attributes", {}).get("tsz", {})
                    if attrs.get("kind", "continuous") != "continuous" or "name" not in attrs:
                        continue
                    group = n.split("/")[-2]
                    raw = f"{self.zarr_root}/{group}/raw/zarr.json"
                    shape = json.loads(z.read(raw)).get("shape", [0]) if raw in names else [0]
                    self.channels[str(attrs["name"])] = {
                        "group": group,
                        "fs": float(attrs.get("rate_hz", 0.0)),
                        "unit": str(attrs.get("unit", "")),
                        "n": int(shape[0]) if shape else 0,
                    }
            self.members = {
                key: next((n for n in names if n.endswith(suffix)), None)
                for key, suffix in (
                    ("eeg_json", "_eeg.json"),
                    ("stages", "_sleepstage.csv"),
                    ("events", "_eventannotations.csv"),
                )
            }

    def read_text(self, key: str) -> Optional[str]:
        member = self.members.get(key)
        if member is None:
            return None
        with zipfile.ZipFile(self.path) as z:
            return z.read(member).decode("utf-8", "replace")

    def recording_duration_sec(self) -> Optional[float]:
        txt = self.read_text("eeg_json")
        if txt is None:
            return None
        dur = json.loads(txt).get("RecordingDuration")
        if not dur:
            return None
        value, _, unit = str(dur).partition(" ")
        scale = {"nanoseconds": 1e-9, "microseconds": 1e-6, "milliseconds": 1e-3}.get(
            unit.strip(), 1.0
        )
        return float(value) * scale

    def signal_duration_sec(self) -> float:
        d = [c["n"] / c["fs"] for c in self.channels.values() if c["fs"] >= 100 and c["n"]]
        return max(d) if d else 0.0


def _scored_fraction(night: "_NightZip") -> Optional[float]:
    """Scored 30-s epochs (W/N1/N2/N3/REM) times 30 s over the signal length."""
    txt = night.read_text("stages")
    signal_sec = night.signal_duration_sec()
    if txt is None or signal_sec <= 0:
        return 0.0 if txt is None else None
    scored = sum(
        1
        for r in csv.DictReader(io.StringIO(txt))
        if STAGE_MAP.get(str(r.get("sleep_stage", "")).strip().upper(), -1) >= 0
    )
    return min(1.0, scored * 30.0 / signal_sec)


class HSPPediatricDataset(BasePhysioDataset):
    """HSP I0003 pediatric clinical PSG, read in place from per-night zips.

    Args:
        min_duration_hours: nights shorter than this are left out (from the
            BIDS ``RecordingDuration``; nights without it are kept and judged
            by their label length).
        min_scored_fraction: nights whose scored epochs (W/N1/N2/N3/REM)
            cover less than this fraction of the signal are left out: some
            stage files stop early or are mostly UNSCORED. 0 keeps all.
        cohort: ``"pediatric"`` (``AgeAtVisit`` < 18), ``"adult"`` (>= 18) or
            ``None`` (default, every visit). Each night also carries
            ``external_meta["cohort"]`` (None when the age is unknown). The
            cohort is per visit: a patient can have pediatric and adult nights.
        age_range: optional ``(min_years, max_years)`` on ``AgeAtVisit``,
            inclusive; needs the metadata CSV.
        root: directory with the zips (default ``<PHYSIOEX_DATA>/hsp-i0003``).
    """

    DATASET_NAME = "hsp_i0003"
    # The pediatric and adult variants share one cache.
    CACHE_NAME = "hsp_i0003"
    # 2: 32-bit stamp wraparound and event-based signal origin.
    LABELS_REVISION = 2
    DATASET_SUBDIR = "hsp-i0003"
    DEFAULT_EPOCH_LENGTH_SEC = 30.0
    #: Clean-channel recipe (physioex.data.cleaning). Monopolar electrodes re-referenced; US, 60 Hz.
    CLEAN_MONTAGE = CleanMontage(
        eeg=[("c4", "m1"), ("c3", "m2")],
        eog=[("e1", "e2"), Fallback(("e1-m2", "e2-m1"), note="mixed mastoid reference")],
        chin=["chin1-chin2", ("chin 1", "chin 2")],
        ecg=["ecg"],
        extra={"C3": [("c3", "m2")], "F3": [("f3", "m2")], "F4": [("f4", "m1")], "O1": [("o1", "m2")], "O2": [("o2", "m1")]},
        extra_eeg=["C3", "F3", "F4", "O1", "O2"],
        level="rich",
        mains=60.0,
    )

    CHANNEL_PREFERENCES = HSP_ZARR_CHANNEL_PREFERENCES

    def __init__(
        self,
        min_duration_hours: float = 4.0,
        min_scored_fraction: float = 0.5,
        cohort: Optional[str] = None,
        age_range: Optional[Tuple[float, float]] = None,
        root: Optional[str] = None,
        **kwargs,
    ):
        if kwargs.get("epoch_length_sec") not in (None, 30, 30.0):
            raise ValueError(
                f"HSP stage files are scored in 30-s epochs; got epoch_length_sec={kwargs['epoch_length_sec']!r}"
            )
        # Fail now, not in a DataLoader worker after a long init.
        _import_zarr()
        if cohort not in (None, "pediatric", "adult"):
            raise ValueError(f"cohort must be 'pediatric', 'adult' or None; got {cohort!r}")
        self.cohort = cohort
        if cohort is not None:
            self.DATASET_NAME = f"hsp_i0003_{cohort}"
        if age_range is not None and len(age_range) != 2:
            raise ValueError(f"age_range must be (min, max); got {age_range!r}")
        if root is None:
            root = str(get_data_root() / self.DATASET_SUBDIR)
        if not 0.0 <= float(min_scored_fraction) <= 1.0:
            raise ValueError(f"min_scored_fraction must be in [0, 1]; got {min_scored_fraction!r}")
        self.min_duration_hours = float(min_duration_hours)
        self.min_scored_fraction = float(min_scored_fraction)
        self.age_range = tuple(age_range) if age_range is not None else None
        self._metadata = self._load_metadata(root)
        self._nights: Dict[str, _NightZip] = {}
        self._all_patients: List[str] = []
        super().__init__(root=root, **kwargs)

    # ------------------------------------------------------------------
    # Metadata and night index
    # ------------------------------------------------------------------

    @staticmethod
    def _load_metadata(root: str) -> Dict[str, Dict[str, Any]]:
        """Newest ``I0003_psg_metadata*.csv`` in ``root``, keyed by session stem."""
        files = sorted(Path(root).glob("I0003_psg_metadata*.csv"))
        if not files:
            logger.warning("HSP I0003 metadata CSV not found in %s", root)
            return {}
        out: Dict[str, Dict[str, Any]] = {}
        with open(files[-1], newline="") as f:
            for row in csv.DictReader(f):
                stem = f"{row['BIDSFolder']}_ses-{int(row['SessionID'])}"

                def num(k):
                    try:
                        return float(row.get(k))
                    except (TypeError, ValueError):
                        return None

                out[stem] = {
                    "age": num("AgeAtVisit"),
                    "age_days": num("AgeInDaysAtVisit"),
                    "sex": row.get("SexDSC") or None,
                    "study_type": row.get("StudyType") or None,
                    "creation_time": row.get("CreationTime") or None,
                }
        return out

    def _night(self, spec: SubjectSpec) -> _NightZip:
        night = self._nights.get(spec.subject_id)
        if night is None:
            night = _NightZip(spec.edf_path)
            self._nights[spec.subject_id] = night
        return night

    def _night_stats(self, zips: List[Path]) -> Dict[str, Dict[str, Optional[float]]]:
        """Per-zip ``duration`` (``RecordingDuration``, s) and ``scored_fraction``.

        ``scored_fraction`` = scored 30-s epochs (W/N1/N2/N3/REM) over the signal
        length; None when the zip cannot be indexed. Memoised in the cache,
        keyed by zip mtime.
        """
        memo_path = None
        memo: Dict[str, Any] = {}
        if self.cache_enabled:
            memo_path = self.cache.dataset_root(self.cache_name) / "night_stats.json"
            if memo_path.exists():
                try:
                    memo = json.loads(memo_path.read_text())
                except Exception:
                    memo = {}
                if memo.get("_version") != _STATS_VERSION:
                    memo = {}
        memo["_version"] = _STATS_VERSION
        out: Dict[str, Dict[str, Optional[float]]] = {}
        todo: List[Tuple[Path, float]] = []
        for z in zips:
            mtime = os.path.getmtime(z)
            hit = memo.get(z.stem)
            if hit is not None and hit.get("mtime") == mtime and not hit.get("error"):
                out[z.stem] = {k: hit.get(k) for k in ("duration", "scored_fraction", "error")}
            else:
                todo.append((z, mtime))

        def save():
            if memo_path is None:
                return
            try:
                self.cache.save_json(memo_path, memo)
            except Exception as exc:
                logger.warning("Could not cache I0003 night stats: %s", exc)

        def index(z: Path) -> Dict[str, Optional[float]]:
            # The night index is kept: the header pass needs it right after.
            try:
                night = _NightZip(z)
            except Exception as exc:
                logger.warning("[%s] cannot index %s: %s", self.DATASET_NAME, z.name, exc)
                return {"duration": None, "scored_fraction": None, "error": str(exc)}
            self._nights[z.stem] = night
            return {
                "duration": night.recording_duration_sec(),
                "scored_fraction": _scored_fraction(night),
            }

        if todo:
            # Opening thousands of zips on a network file system is I/O bound:
            # index them in threads and checkpoint the memo as it grows.
            logger.info("[%s] indexing %d zips", self.DATASET_NAME, len(todo))
            with ThreadPoolExecutor(max_workers=_INDEX_WORKERS) as pool:
                futures = {pool.submit(index, z): (z, mtime) for z, mtime in todo}
                for i, fut in enumerate(as_completed(futures), 1):
                    z, mtime = futures[fut]
                    try:
                        stats = fut.result()
                    except Exception as exc:
                        logger.warning("[%s] cannot index %s: %s", self.DATASET_NAME, z.name, exc)
                        stats = {"duration": None, "scored_fraction": None, "error": str(exc)}
                    out[z.stem] = stats
                    memo[z.stem] = {"mtime": mtime, **stats}
                    if i % 500 == 0:
                        logger.info("[%s] indexed %d/%d zips", self.DATASET_NAME, i, len(todo))
                        save()
            save()
        return out

    def _init_headers_and_resolution(self) -> None:
        super()._init_headers_and_resolution()
        flag_missing_channels(self)

    # ------------------------------------------------------------------
    # Subject discovery
    # ------------------------------------------------------------------

    def _list_subjects(self) -> List[SubjectSpec]:
        root = Path(self.root)
        zips = sorted(p for p in root.glob("sub-*_ses-*.zip"))
        parsed = []
        for z in zips:
            try:
                parsed.append((z, *parse_bids_id(z.stem)))
            except ValueError:
                continue
        self._all_patients = sorted({pid for _, _, pid, _ in parsed})
        min_sec = self.min_duration_hours * 3600.0
        need_stats = min_sec > 0 or self.min_scored_fraction > 0
        stats = self._night_stats([z for z, *_ in parsed]) if need_stats else {}
        subjects: List[SubjectSpec] = []
        n_short = n_unscored = n_age = n_bad = n_cohort = 0
        for z, site, pid, ses in parsed:
            meta = {
                "site": site,
                "patient_id": pid,
                "session": ses,
                "group": "clinical",
                **self._metadata.get(z.stem, {}),
            }
            age = meta.get("age")
            meta["cohort"] = None if age is None else ("pediatric" if age < ADULT_AGE else "adult")
            if self.cohort is not None and meta["cohort"] != self.cohort:
                n_cohort += 1
                continue
            st = stats.get(z.stem, {})
            if st.get("error"):
                # Retried on the next instantiation (failures are not trusted from the memo).
                n_bad += 1
                continue
            dur = st.get("duration")
            if min_sec > 0 and dur is not None and dur < min_sec:
                n_short += 1
                continue
            frac = st.get("scored_fraction")
            if self.min_scored_fraction > 0 and frac is not None and frac < self.min_scored_fraction:
                n_unscored += 1
                continue
            meta["scored_fraction"] = frac
            if self.age_range is not None:
                age = meta.get("age")
                if age is None or not (self.age_range[0] <= age <= self.age_range[1]):
                    n_age += 1
                    continue
            subjects.append(
                SubjectSpec(subject_id=z.stem, edf_path=z, label_path=z, external_meta=meta)
            )
        logger.info(
            "[%s] %d nights; left out: %d shorter than %.1f h, %d scored < %.0f%%, "
            "%d outside age_range, %d unreadable, %d outside cohort %s",
            self.DATASET_NAME,
            len(subjects),
            n_short,
            self.min_duration_hours,
            n_unscored,
            100 * self.min_scored_fraction,
            n_age,
            n_bad,
            n_cohort,
            self.cohort,
        )
        return subjects

    # ------------------------------------------------------------------
    # Signals
    # ------------------------------------------------------------------

    def _read_edf_header(self, spec: SubjectSpec) -> EDFHeader:
        night = self._night(spec)
        names = sorted(night.channels)
        meta = spec.external_meta
        # Same duration the labels are truncated to, so header and label epochs agree.
        dur = night.signal_duration_sec() or (night.recording_duration_sec() or 0.0)
        return EDFHeader(
            available_channels=names,
            channel_fs={n: night.channels[n]["fs"] for n in names},
            channel_units={n: night.channels[n]["unit"] for n in names},
            patient_meta={
                "age": meta.get("age"),
                "sex": meta.get("sex"),
                "patient_code": meta.get("patient_id"),
                "birthdate": None,
            },
            duration_sec=float(dur),
            source_mtime=float(os.path.getmtime(spec.edf_path)),
        )

    @staticmethod
    def _physical_names(resolved: ResolvedChannel) -> List[str]:
        phys = resolved.physical
        return list(phys) if isinstance(phys, (tuple, list)) else [phys]

    def _read_zarr(self, spec: SubjectSpec, names: List[str]) -> List[Tuple[np.ndarray, float]]:
        zarr = _import_zarr()
        night = self._night(spec)
        store = zarr.storage.ZipStore(str(spec.edf_path), mode="r")
        try:
            group = zarr.open_group(store, path=night.zarr_root, mode="r")
            by_upper = {k.upper(): k for k in night.channels}
            out = []
            for name in names:
                ch = night.channels[by_upper.get(str(name).upper(), name)]
                x = np.asarray(group[f"{ch['group']}/raw"][:], dtype=np.float32)
                scale = _unit_scale_to_uv(ch["unit"])
                if scale != 1.0:
                    x = x * np.float32(scale)
                bad = ~np.isfinite(x)
                if bad.any():
                    # NaN would spread through every filter downstream: zero it and say so.
                    logger.warning(
                        "[%s] %s: channel %r is %.1f%% non-finite; set to 0",
                        self.DATASET_NAME, spec.subject_id, name, 100.0 * bad.mean(),
                    )
                    x[bad] = 0.0
                out.append((x, ch["fs"]))
            return out
        finally:
            store.close()

    def _read_subject_channel(
        self, spec: SubjectSpec, resolved: ResolvedChannel
    ) -> Tuple[np.ndarray, float]:
        names = self._physical_names(resolved)
        if resolved.is_differential:
            (sa, fa), (sb, fb) = self._read_zarr(spec, names)
            if fa != fb:
                raise ValueError(
                    f"{spec.subject_id}: differential pair {names} has rates {fa} != {fb}"
                )
            m = min(sa.shape[0], sb.shape[0])
            return sa[:m] - sb[:m], fa
        (sig, fs), = self._read_zarr(spec, names)
        return sig, fs

    def _channel_header(self, spec: SubjectSpec, resolved: ResolvedChannel) -> Dict:
        try:
            name = str(self._physical_names(resolved)[0]).upper()
            chans = self._night(spec).channels
            key = next(k for k in chans if k.upper() == name)
            # Signals are returned in microvolts when the unit is a voltage.
            unit = chans[key]["unit"]
            return {"physical_dimension": "uV" if _unit_scale_to_uv(unit) != 1.0 else unit}
        except Exception:
            return {}

    # ------------------------------------------------------------------
    # Labels and events
    # ------------------------------------------------------------------

    def _time_base(self, spec: SubjectSpec, rows: List[Dict[str, str]]) -> Tuple[float, float]:
        """``(s0, rate)``: stamp of signal sample 0 and the stamp clock rate.

        ``s0`` is ``Stamp - DataIndex`` of the event annotations (DataIndex is
        the signal sample index); it equals the first stage row's stamp on
        299 of 300 nights checked. Without usable events the first stage row
        is used.

        Every stage row spans one 30-s epoch, so the median row length in
        stamps / 30 is the clock rate whatever the scoring coverage. It is
        snapped to the nearest channel rate (it equals the EEG rate; checked
        on 300 nights).
        """
        night = self._night(spec)
        s0 = self._event_origin(spec)
        if s0 is None:
            s0 = _stamp(rows[0]["sample_stamp_start"])
        rates = sorted({c["fs"] for c in night.channels.values() if c["fs"] >= 100})
        if not rates:
            raise ValueError(f"{spec.subject_id}: no channel at >= 100 Hz")
        lengths = []
        for r in rows:
            try:
                lengths.append(_stamp(r["sample_stamp_end"]) - _stamp(r["sample_stamp_start"]) + 1.0)
            except (TypeError, ValueError, KeyError):
                continue
        if not lengths:
            raise ValueError(f"{spec.subject_id}: no usable stage stamps")
        est = float(np.median(lengths)) / 30.0
        rate = min(rates, key=lambda r: abs(r - est))
        if abs(rate - est) > 0.02 * rate:
            raise ValueError(
                f"{spec.subject_id}: stage clock {est:.1f} Hz matches no channel rate {rates}"
            )
        return s0, rate

    def _event_origin(self, spec: SubjectSpec) -> Optional[float]:
        """Stamp of signal sample 0 from ``Stamp - DataIndex``, or None."""
        txt = self._night(spec).read_text("events")
        if txt is None:
            return None
        offsets: Dict[float, int] = {}
        for r in csv.DictReader(io.StringIO(txt)):
            try:
                o = _stamp(r["Stamp"]) - float(r["DataIndex"])
            except (TypeError, ValueError, KeyError):
                continue
            if np.isfinite(o):
                offsets[o] = offsets.get(o, 0) + 1
        if not offsets:
            return None
        best, count = max(offsets.items(), key=lambda kv: kv[1])
        if count < 0.9 * sum(offsets.values()):
            logger.warning(
                "[%s] %s: event Stamp - DataIndex is not constant; using the first stage row",
                self.DATASET_NAME, spec.subject_id,
            )
            return None
        return best

    def _stage_rows(self, spec: SubjectSpec) -> List[Dict[str, str]]:
        txt = self._night(spec).read_text("stages")
        if txt is None:
            raise ValueError(f"{spec.subject_id}: no sleepstage.csv")
        rows = list(csv.DictReader(io.StringIO(txt)))
        if not rows:
            raise ValueError(f"{spec.subject_id}: empty sleepstage.csv")
        return rows

    def _read_subject_labels(self, spec: SubjectSpec) -> np.ndarray:
        rows = self._stage_rows(spec)
        s0, rate = self._time_base(spec, rows)
        epoch_samples = rate * self.epoch_length_sec
        n_signal = int(self._night(spec).signal_duration_sec() // self.epoch_length_sec)
        unknown: Dict[str, int] = {}
        idx = []
        n_out = 0
        phase = None
        for r in rows:
            stage = str(r.get("sleep_stage", "")).strip().upper()
            if stage not in STAGE_MAP:
                unknown[stage] = unknown.get(stage, 0) + 1
            try:
                pos = (_stamp(r["sample_stamp_start"]) - s0) / epoch_samples
                i = int(round(pos))
                if phase is None:
                    phase = abs(pos - i) * self.epoch_length_sec
            except (TypeError, ValueError, KeyError):
                n_out += 1
                continue
            # Rows outside the signal (scoring past the end, corrupt stamps) are dropped.
            if i < 0 or (n_signal > 0 and i >= n_signal):
                n_out += 1
                continue
            idx.append((i, STAGE_MAP.get(stage, -1)))
        if unknown:
            logger.warning(
                "[%s] %s: unknown sleep_stage values set to -1: %s",
                self.DATASET_NAME, spec.subject_id, unknown,
            )
        if phase is not None and phase > 1.0:
            # A few nights score on a grid that does not start at signal sample 0.
            logger.warning(
                "[%s] %s: stage epochs are offset %.1f s from the signal epoch grid "
                "(each label is placed on the nearest epoch)",
                self.DATASET_NAME, spec.subject_id, phase,
            )
        if n_out > 5:
            logger.warning(
                "[%s] %s: %d stage rows fall outside the signal",
                self.DATASET_NAME, spec.subject_id, n_out,
            )
        size = n_signal if n_signal > 0 else (max((i for i, _ in idx), default=-1) + 1)
        labels = np.full(size, -1, dtype=np.int16)
        for i, stage in idx:
            labels[i] = stage
        return labels

    def _read_subject_events(self, spec: SubjectSpec) -> List[SleepEvent]:
        txt = self._night(spec).read_text("events")
        if txt is None:
            return []
        s0, rate = self._time_base(spec, self._stage_rows(spec))
        signal_sec = self._night(spec).signal_duration_sec() or float("inf")
        events: List[SleepEvent] = []
        for r in csv.DictReader(io.StringIO(txt)):
            mapped = standard_event(r.get("Standardised Event", ""))
            if mapped is None:
                continue
            try:
                onset = (_stamp(r["Stamp"]) - s0) / rate
            except (TypeError, ValueError, KeyError):
                continue
            if not np.isfinite(onset) or onset < 0 or onset >= signal_sec:
                continue
            try:
                dur = float(r.get("Duration") or 0.0)
            except ValueError:
                dur = 0.0
            if not np.isfinite(dur) or dur < 0:
                dur = 0.0
            events.append(
                SleepEvent(
                    type=mapped[0],
                    concept=mapped[1],
                    onset_sec=onset,
                    duration_sec=dur,
                    extra={"label": r.get("Standardised Event")},
                )
            )
        events.sort(key=lambda e: e.onset_sec)
        return events

    # ------------------------------------------------------------------
    # Splits
    # ------------------------------------------------------------------

    def get_splits(self, fold: int = 0):
        """70/15/15 by patient over every zip in ``root`` (seed ``42 + fold``).

        Patients with several nights stay in one split, whatever duration or
        age filter this instance uses.
        """
        pairs = [(s.subject_id, s.external_meta["patient_id"]) for s in self._subjects]
        return patient_grouped_splits(pairs, self._all_patients or [p for _, p in pairs], fold)
