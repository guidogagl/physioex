"""T7 validation of physioex cache v2 on Sofia (``docs/CACHE_V2_SPEC.md`` §10).

One script, one subcommand per check group; every subcommand writes one JSON part file
``{"checks": {name: {"pass": bool | None, ...}}}`` and ``merge`` joins the parts into ``results.json``.

    ref          raw + v1 cache (read-only): reference of one dataset (subjects, splits, window labels,
                 events, external_meta, 200 sample hashes from plain ``np.load`` of v1 files) and the
                 checks that need the raw labels: trim (2), disk (2), saturation (5)
    co           cache-only side (run with PHYSIOEX_CACHE_ONLY=1, PHYSIOEX_DATA=<nonexistent>): compares
                 against ``ref`` (check 1), counts raw touches with an audit hook
    zoo-inputs   zoo loader inputs from v1 vs v2 (temporary adapter, check 3 part 1), WSC mixed EMG rate
                 (check 6), zoo model build smoke test
    zoo-kappa    lstm-gru / tf-tf MASS fold-0 test kappa from v1 and from v2 (GPU, check 3 part 2)
    cardio-gate  cardioresp ECG / PPG experts: v1 wav2sleep cache arm vs v2 reader + wav2sleep_input
                 arm on 100 MESA test nights; recount of the reference epoch set (GPU, check 4)
    negatives    CacheOnlyError on a modified copy (check 7)
    throughput   DataLoader samples/s v1 vs v2 (check 8)
    quota        mmlsquota snapshot (check 9)
    merge        parts -> results.json

The zoo loader functions and the evaluation protocol are copied from the zoo worktree
``$LAB_ROOT/wt/physioex-zoo`` at 5e2f1c2b (files named at each copy); the zoo model modules are read
with ``git show 5e2f1c2b:<path>`` into a folder of the T7 output and loaded by file path, the zoo
worktree is never imported nor put on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PIPE = "702cb90947921189"
BRAIN = ("EEG", "EOG", "EMG", "EMG_ENV", "LEG_L", "LEG_R")
CARDIO = ("ECG", "PPG", "THX", "ABD")
RAW_REAL = ("/sofia/projects/2026_101/raw_data", "/sofia/scratch/pilot")
ZOO_SHA = "5e2f1c2b"


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------


def write_part(path: str, checks: Dict, extra: Optional[Dict] = None) -> None:
    out = {"checks": checks, "t_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out["job_id"] = os.environ.get("SLURM_JOB_ID")
    if extra:
        out.update(extra)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out, indent=1, default=_jsonable))
    print(json.dumps({k: v.get("pass") for k, v in checks.items()}), flush=True)


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def sha(a) -> str:
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha1(a.view(np.uint8).tobytes()).hexdigest()


def norm_meta(d) -> str:
    return json.dumps(d, sort_keys=True, default=str)


def make_dataset(name: str, kw: Dict, subjects_file: Optional[str], **ctor):
    """Dataset instance; ``subjects_file`` restricts the listing (class-level patch, restored)."""
    from physioex.data.datasets import get_dataset

    cls = get_dataset(name)
    if not subjects_file:
        return cls(**kw, **ctor)
    keep = {ln.strip() for ln in Path(subjects_file).read_text().splitlines() if ln.strip()}
    orig = cls.__dict__.get("_list_subjects")
    base_list = cls._list_subjects

    def _list(self):
        return [s for s in base_list(self) if s.subject_id in keep]

    cls._list_subjects = _list
    try:
        return cls(**kw, **ctor)
    finally:
        if orig is None:
            del cls._list_subjects
        else:
            cls._list_subjects = orig


def load_index(v2root: Path, key: str) -> Tuple[Path, Dict]:
    prof = v2root / key / "clean"
    return prof, json.loads((prof / "index.json").read_text())


def ev_tuple(e) -> Tuple:
    if isinstance(e, dict):
        return (e.get("type"), e.get("concept"), float(e["onset_sec"]), float(e["duration_sec"]))
    return (e.type, e.concept, float(e.onset_sec), float(e.duration_sec))


# ------------------------------------------------------------------------------------------------
# ref: raw + v1 side, trim, disk, saturation
# ------------------------------------------------------------------------------------------------


def cmd_ref(a) -> None:
    from physioex.data.cache_v2.writer import readonly_v1_cache
    from physioex.data.cleaning.cardioresp import CARDIORESP_CLIP

    t0 = time.time()
    kw = json.loads(a.kw)
    v2root = Path(a.cache_dir) / "v2"
    with readonly_v1_cache():
        ds = make_dataset(
            a.dataset, kw, a.subjects_file, channels=["EEG_clean"], sequence_length=1,
            cache_enabled=True, cache_dir=a.v1_cache,
        )
        key = ds.labels_cache_name
        prof, idx = load_index(v2root, key)
        tag = idx["provenance"]["cleaner_spec"].split(":")[1]
        ep = float(idx["provenance"]["epoch_sec"])
        margin = float(idx["provenance"]["night_margin_sec"])
        M = int(round(margin / ep))
        v1 = Path(a.v1_cache) / "v1" / ds.cache_name
        kept = [s for s in idx["subjects"] if s.get("excluded") is None]
        rp = prof.parent / f"{prof.name}.convert_report.json"
        rep = json.loads(rp.read_text()) if rp.exists() else {}
        reasons = collections.Counter(
            ":".join(str(v).split(":")[:3]) for v in (rep.get("rebuild_reasons") or {}).values())
        coverage = {"n_index_subjects": len(idx["subjects"]), "n_kept": len(kept),
                    "n_excluded": len(idx["subjects"]) - len(kept),
                    "convert_n_listed": rep.get("n_listed"), "convert_n_converted": rep.get("n_converted"),
                    "rebuild_reasons": dict(reasons.most_common(5)), "source": idx["provenance"].get("source"),
                    "epoch_sec": idx["provenance"].get("epoch_sec"), "row_sec": idx["provenance"].get("row_sec")}
        if not kept:
            write_part(a.out, {f"1_cache_only[{key}]": {"pass": None, "blocked": "no kept subject in the v2 profile",
                                                       "coverage": coverage}})
            return
        subjects = [s.subject_id for s in ds._subjects]
        specs = {s.subject_id: s for s in ds._subjects}
        folds = sorted(int(f) for f in idx["splits"])
        splits = {str(f): list(map(list, ds.get_splits(f))) for f in folds}
        ref = {
            "dataset": a.dataset, "kw": kw, "key": key, "tag": tag, "epoch_sec": ep,
            "subjects_v1": subjects, "excluded_v2": {s["id"]: s["excluded"] for s in idx["subjects"] if s.get("excluded")},
            "splits_v1": splits, "subjects": {},
        }
        trim = collections.Counter()
        from physioex.data.cache_v2.layout import provenance_row_origin, provenance_row_sec, window_rows

        row_sec, row_origin = provenance_row_sec(idx["provenance"]), provenance_row_origin(idx["provenance"])
        trim_fail: List[str] = []
        outside = 0
        unscored_inside = 0
        for s in kept:
            sid = s["id"]
            spec = specs.get(sid)
            if spec is None:
                trim["not_in_v1_listing"] += 1
                continue
            lo, n = int(s["window"]["rec_first_epoch"]), int(s["window"]["n_epochs"])
            w = [float(x) for x in s["window"]["window_s"]]
            lab_file = v1 / "labels" / f"{sid}.npy"
            full_cur = np.asarray(ds._load_or_compute_labels(spec)).astype(np.int8)
            full_v1 = np.load(lab_file).astype(np.int8) if lab_file.exists() else None
            rt = np.asarray(ds._get_labels(spec))
            evs = [ev_tuple(e) for e in ds.get_subject_events(sid)]
            rec = {
                "lo": lo, "n": n,
                "labels_cur": sha(full_cur[lo:lo + n]),
                "labels_v1file": None if full_v1 is None else sha(full_v1[lo:lo + n]),
                "labels_runtime": sha(rt[lo:lo + n].astype(np.int64)) if len(rt) >= lo + n else None,
                "labels_runtime_arr": rt[lo:lo + n].astype(np.int8).tolist(),
                "full_cur_len": int(len(full_cur)),
                "full_first_last_nonwake": (lambda nz: [int(nz[0]), int(nz[-1])] if len(nz) else None)(
                    np.flatnonzero((full_cur != 0) & (full_cur >= 0))),
                "events": evs,
                "external_meta": norm_meta(spec.external_meta),
            }
            ref["subjects"][sid] = rec
            # trim (check 2)
            metas = {}
            for ch in BRAIN:
                mp = v1 / "signals" / sid / f"{ch}_clean_{tag}" / PIPE / "signal.meta.json"
                if mp.exists():
                    metas[ch] = json.loads(mp.read_text())
            n_sig = min(m["shape"][0] for m in metas.values()) if metas else len(full_cur)
            cap = min(n_sig, len(full_cur))
            sl = np.flatnonzero(full_cur > 0)
            hi = lo + n
            if len(sl) == 0:
                trim["no_sleep_kept"] += 1
                trim_fail.append(f"{sid}:no_sleep")
                continue
            first, last = int(sl[0]), int(sl[-1])
            # §5.1 general rule (row origin / padded rows); plain rows reduce to floor/ceil
            lo_w, hi_w = window_rows(w, ep, row_sec, row_origin)
            # v1 ``_night_window`` times sleep by label index * ep (no row origin): on MASS 20-s
            # cohorts its margin is one epoch short of the scoring-epoch time. Check v1's convention.
            first_t = first * ep  # start of the first sleep epoch as v1 times it, s
            tgt_t = (last + 1) * ep + M * ep  # end of the last sleep epoch + margin (v1 timing)
            if lo != max(0, lo_w):
                c0 = "FAIL"
            elif lo_w <= 0 and first_t - M * ep <= 0:
                c0 = "rec_edge"
            elif abs(w[0] - (first_t - M * ep)) < ep:
                c0 = "margin"
            elif w[0] > first_t - M * ep:
                c0 = "lights"
            else:
                c0 = "FAIL"
            if hi != min(hi_w, cap):
                c1 = "FAIL"
            elif hi_w >= cap and tgt_t >= cap * ep:
                c1 = "rec_edge"
            elif abs(w[1] - tgt_t) < ep:
                c1 = "margin"
            elif w[1] < tgt_t:
                c1 = "lights"
            else:
                c1 = "FAIL"
            trim[f"start_{c0}"] += 1
            trim[f"end_{c1}"] += 1
            if "FAIL" in (c0, c1):
                trim_fail.append(f"{sid}:lo={lo},hi={hi},first={first},last={last},w={w},cap={cap}")
            if lo < max(0, lo_w) or hi > hi_w:
                outside += 1
            unscored_inside += int((full_cur[lo:hi] < 0).sum())
        # 200 random (subject, channel, epoch) from plain np.load of the v1 files
        rng = np.random.default_rng(a.seed)
        # brain channels only: the cardiorespiratory ones have no v1 counterpart (checked by the gate)
        pool = [s for s in kept if s["id"] in specs and set(s["channels"]) & set(BRAIN)]
        samples = []
        for _ in range(a.n_samples):
            s = pool[int(rng.integers(len(pool)))]
            chs = sorted(set(s["channels"]) & set(BRAIN))
            ch = chs[int(rng.integers(len(chs)))]
            e = int(rng.integers(int(s["window"]["n_epochs"])))
            f = v1 / "signals" / s["id"] / f"{ch}_clean_{tag}" / PIPE / "signal.npy"
            row = np.load(f, mmap_mode="r")[int(s["window"]["rec_first_epoch"]) + e]
            samples.append({"sid": s["id"], "ch": ch, "e": e, "sha": sha(np.asarray(row).view(np.uint16)),
                            "dtype": str(row.dtype)})
        ref["samples"] = samples
    # disk (check 2): v1 footprint of the same kept nights vs the v2 profile
    c = collections.Counter()
    for s in kept:
        sd = v1 / "signals" / s["id"]
        for dp, _dn, fn in os.walk(sd):
            for f in fn:
                p = os.path.join(dp, f)
                k = "v1_pipe702" if f"/{PIPE}" in p else ("v1_night" if "/NIGHT_" in p or "/night" in p else "v1_other")
                c[k + "_files"] += 1
                c[k + "_bytes"] += os.path.getsize(p)
        for sub in ("labels", "headers", "events", "subjects"):
            for p in glob.glob(str(v1 / sub / f"{s['id']}.*")):
                c["v1_meta_files"] += 1
                c["v1_meta_bytes"] += os.path.getsize(p)
    files = [p for p in prof.iterdir() if p.is_file()]
    disk = dict(c)
    disk.update({"v2_files": len(files), "v2_bytes": sum(p.stat().st_size for p in files),
                 "v2_shard_files": sum(1 for p in files if p.name.endswith(".npy"))})
    # saturation (check 5): |x| == clip over the referenced rows
    sat = {}
    handles = {}
    for s in kept:
        for ch, e in s["channels"].items():
            clip = 20.0 if ch in BRAIN else float(CARDIORESP_CLIP[ch])
            if e["file"] not in handles:
                handles[e["file"]] = np.load(prof / e["file"], mmap_mode="r")
            arr = handles[e["file"]]
            off, n = int(e["offset"]), int(e["n"])
            d = sat.setdefault(ch, {"n_sat": 0, "n_total": 0, "clip": clip})
            for i in range(off, off + n, 4096):
                blk = np.asarray(arr[i:min(off + n, i + 4096)], dtype=np.float32)
                d["n_sat"] += int((np.abs(blk) == clip).sum())
                d["n_total"] += int(blk.size)
    for d in sat.values():
        d["frac"] = d["n_sat"] / max(1, d["n_total"])
    ref["window_epochs_total"] = int(sum(int(s["window"]["n_epochs"]) for s in kept))
    ref["coverage"] = coverage
    ref_path = Path(a.ref)
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    ref_path.write_text(json.dumps(ref, default=_jsonable))
    tf = sum(v for k, v in trim.items() if "FAIL" in k) + trim.get("no_sleep_kept", 0) + trim.get("not_in_v1_listing", 0)
    checks = {
        f"2_trim[{key}]": {"pass": tf == 0 and outside == 0, "M_epochs": M, "epoch_sec": ep,
                           "counts": dict(trim), "fail_examples": trim_fail[:10],
                           "stored_outside_window_gt_1_epoch": outside,
                           "unscored_labels_inside_window": unscored_inside,
                           "n_kept": len(kept), "n_excluded": len(ref["excluded_v2"]), "coverage": coverage},
        f"2_disk[{key}]": {"pass": disk["v2_files"] < 50, **disk},
        f"5_saturation[{key}]": {"pass": None, "per_channel": sat},
    }
    write_part(a.out, checks, {"t_s": round(time.time() - t0, 1)})


# ------------------------------------------------------------------------------------------------
# co: cache-only side
# ------------------------------------------------------------------------------------------------


class RawAudit:
    def __init__(self):
        self.real: collections.Counter = collections.Counter()
        self.attempt: collections.Counter = collections.Counter()
        self.examples: List[str] = []
        data = os.environ.get("PHYSIOEX_DATA", "")
        from physioex.data.cache_v2.cache_only import NO_RAW_ROOT

        self.nonexist = tuple(p for p in (data, NO_RAW_ROOT) if p)
        self.on = False

    def __call__(self, event, args):
        if not self.on or event not in ("open", "os.listdir", "os.scandir", "os.stat", "glob.glob"):
            return
        p = args[0] if args else None
        if isinstance(p, bytes):
            p = p.decode(errors="replace")
        if not isinstance(p, str):
            return
        if p.startswith(RAW_REAL):
            self.real[event] += 1
            if len(self.examples) < 10:
                self.examples.append(f"{event}:{p}")
        elif self.nonexist and p.startswith(self.nonexist):
            self.attempt[event] += 1


def cmd_co(a) -> None:
    assert os.environ.get("PHYSIOEX_CACHE_ONLY") == "1", "run with PHYSIOEX_CACHE_ONLY=1"
    assert not Path(os.environ.get("PHYSIOEX_DATA", "/")).exists(), "PHYSIOEX_DATA must not exist"
    t0 = time.time()
    audit = RawAudit()
    sys.addaudithook(audit)
    ref = json.loads(Path(a.ref).read_text())
    from physioex.data.cache_v2.layout import CHANNEL_TO_REQUEST
    from physioex.data.cache_v2.reader import CacheV2

    v2c = CacheV2(ref["key"], "clean", Path(a.cache_dir) / "v2")
    prof_chs = v2c.profile_channels()
    reqs = [CHANNEL_TO_REQUEST[c] for c in prof_chs]
    audit.on = True
    ds = make_dataset(ref["dataset"], ref["kw"], None, channels=reqs, pipelines="stored",
                      sequence_length=1, cache_dir=a.cache_dir)
    assert ds.cache_only
    excl = set(ref["excluded_v2"])
    subs_v2 = [s.subject_id for s in ds._subjects]
    subs_v1 = [s for s in ref["subjects_v1"] if s not in excl]
    specs = {s.subject_id: s for s in ds._subjects}
    split_bad = []
    for f, (tr, va, te) in ref["splits_v1"].items():
        got = ds.get_splits(int(f))
        want = [[x for x in part if x not in excl] for part in (tr, va, te)]
        if [list(g) for g in got] != want:
            split_bad.append(f)
    lab_bad, rt_bad, ev_bad, meta_bad, n_ev = [], [], [], [], 0
    ep = float(ref["epoch_sec"])
    for sid, r in ref["subjects"].items():
        spec = specs.get(sid)
        if spec is None:
            lab_bad.append(f"{sid}:missing")
            continue
        y = np.asarray(ds._load_or_compute_labels(spec)).astype(np.int8)
        if len(y) != r["n"] or sha(y) != r["labels_cur"] or (r["labels_v1file"] and sha(y) != r["labels_v1file"]):
            lab_bad.append(sid)
        rt = np.asarray(ds._get_labels(spec)).astype(np.int64)
        if r["labels_runtime"] is None or sha(rt) != r["labels_runtime"]:
            want_rt = np.asarray(r.get("labels_runtime_arr") or [], dtype=np.int64)
            d = {"sid": sid, "len_v2": int(len(rt)), "len_v1_slice": int(len(want_rt)),
                 "lo": r["lo"], "full_len": r.get("full_cur_len"),
                 "full_first_last_nonwake": r.get("full_first_last_nonwake")}
            if len(want_rt) == len(rt):
                idx_d = np.flatnonzero(rt != want_rt)
                d.update(n_diff=int(len(idx_d)), first=int(idx_d[0]), last=int(idx_d[-1]),
                         edge=bool(idx_d[0] == 0 or idx_d[-1] == len(rt) - 1),
                         pairs_v1_v2=dict(collections.Counter(
                             f"{int(want_rt[i])}->{int(rt[i])}" for i in idx_d)))
            rt_bad.append(d)
        got = [ev_tuple(e) for e in ds.get_subject_events(sid)]
        shift = r["lo"] * ep  # v1 convention (row_origin_sec is metadata only)
        want = [(t, c, on - shift, du) for t, c, on, du in r["events"]]
        n_ev += len(want)
        if len(got) != len(want) or any(
            g[:2] != tuple(w[:2]) or abs(g[2] - w[2]) > 1e-6 or abs(g[3] - w[3]) > 1e-6
            for g, w in zip(sorted(got, key=lambda t: (t[2], str(t[1]))), sorted(want, key=lambda t: (t[2], str(t[1]))))
        ):
            ev_bad.append(sid)
        if norm_meta(spec.external_meta) != r["external_meta"]:
            meta_bad.append(sid)
    samp_bad = []
    for smp in ref["samples"]:
        spec = specs[smp["sid"]]
        req = CHANNEL_TO_REQUEST[smp["ch"]]
        resolved = ds._resolved[smp["sid"]][ds.channels.index(req)]
        if resolved is None:
            samp_bad.append(f"{smp['sid']}:{smp['ch']}:unresolved")
            continue
        x = ds._load_or_compute_channel(spec, resolved)
        row = np.asarray(x[smp["e"]])
        if str(row.dtype) != smp["dtype"] or sha(row.view(np.uint16)) != smp["sha"]:
            samp_bad.append(f"{smp['sid']}:{smp['ch']}:{smp['e']}")
    # one item through the public __getitem__ path, and probe() from the stored header
    item_ok, probe_ok = True, True
    try:
        _ = ds[0]
    except Exception as exc:  # noqa: BLE001
        item_ok = f"{type(exc).__name__}: {exc}"
    try:
        ds.probe(subs_v2[0])
    except Exception as exc:  # noqa: BLE001
        probe_ok = f"{type(exc).__name__}: {exc}"
    audit.on = False
    ok = (subs_v2 == subs_v1 and not split_bad and not lab_bad and not rt_bad and not ev_bad and not meta_bad
          and not samp_bad and sum(audit.real.values()) == 0 and item_ok is True and probe_ok is True)
    checks = {f"1_cache_only[{ref['key']}]": {
        "pass": ok, "coverage": ref.get("coverage"),
        "n_subjects_v2": len(subs_v2), "n_subjects_v1_minus_excluded": len(subs_v1),
        "subjects_and_order_equal": subs_v2 == subs_v1, "folds_checked": sorted(ref["splits_v1"]),
        "folds_mismatch": split_bad, "labels_mismatch": lab_bad[:10], "n_labels_mismatch": len(lab_bad),
        "n_runtime_labels_mismatch": len(rt_bad), "runtime_labels_mismatch": rt_bad[:12], "events_checked": n_ev, "events_mismatch": ev_bad[:10],
        "n_events_mismatch": len(ev_bad), "external_meta_mismatch": meta_bad[:10],
        "samples_checked": len(ref["samples"]), "samples_mismatch": samp_bad[:10],
        "raw_touches_real": dict(audit.real), "raw_examples": audit.examples,
        "nonexistent_root_attempts(info)": dict(audit.attempt), "getitem_ok": item_ok, "probe_ok": probe_ok,
        "t_s": round(time.time() - t0, 1),
    }}
    write_part(a.out, checks)


# ------------------------------------------------------------------------------------------------
# zoo: loader copied from the zoo worktree, model modules loaded by file path
# ------------------------------------------------------------------------------------------------

# --- copied from $LAB_ROOT/wt/physioex-zoo physioex/data/clean_cache.py @ 5e2f1c2b (l. 33-66, 300-359) ---
EPOCH = 3000
FLAT_STD = 1e-3


def flat_epochs(x: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    full = x.std(1) < FLAT_STD
    seg = int(round(fs))
    n = (x.shape[1] // seg) * seg
    part = (x[:, :n].reshape(len(x), -1, seg).std(2) < FLAT_STD).any(1)
    return full, part & ~full


def to_100hz(x: np.ndarray, fs: float) -> np.ndarray:
    from scipy.signal import resample_poly

    if fs == 100.0:
        return x.astype(np.float32)
    fr = Fraction(100.0 / fs).limit_denominator(4096)
    y = resample_poly(x.astype(np.float32).reshape(-1), fr.numerator, fr.denominator)
    n = len(x)
    y = np.pad(y, (0, max(0, n * EPOCH - len(y))))[: n * EPOCH]
    return y.reshape(n, EPOCH).astype(np.float32)


class MultiNight:
    def __init__(self, dataset, subject, x, y, offset_db):
        self.dataset, self.subject, self.x, self.y, self.offset_db = dataset, subject, x, y, offset_db


def _mm_from_arrays(dataset, subject, y, xs, fss, modalities):
    """Body of zoo ``load_multimodal_night`` after the files are opened (unchanged logic)."""
    for m in modalities:
        if m != "EMG" and fss[m] != 100.0:
            return None, f"{m} fs {fss[m]}"
    n = min([len(y)] + [len(v) for v in xs.values()])
    if n == 0:
        return None, "empty"
    y = y[:n].copy()
    full = np.zeros(n, bool)
    part = np.zeros(n, bool)
    for m in modalities:
        xs[m] = np.asarray(xs[m][:n])
        f, p = flat_epochs(xs[m].astype(np.float32), fss[m])
        full |= f
        part |= p
    keep = np.where(~full)[0]
    if len(keep) == 0:
        return None, "all flat"
    a, b = keep[0], keep[-1] + 1
    y, full, part = y[a:b], full[a:b], part[a:b]
    y[(y < 0) | (y > 4) | full | part] = -1
    if (y >= 0).sum() == 0:
        return None, "no scored epoch"
    offs = {}
    for m in modalities:
        x = xs[m][a:b]
        if m == "EMG":
            xs[m] = to_100hz(x, fss[m]).astype(np.float16)
            offs[m] = float(10 * np.log10((min(100.0, fss[m] / 2) - 10.0) / 40.0))
        else:
            xs[m] = x
            offs[m] = 0.0
    return MultiNight(dataset, subject, xs, y, offs), "ok"


def load_multimodal_night_v1(root: Path, dataset: str, subject: str, modalities=("EEG", "EOG", "EMG"), pipe=PIPE):
    """zoo ``load_multimodal_night`` (file part unchanged): v1 layout."""
    lab = root / dataset / "labels" / f"{subject}.npy"
    if not lab.exists():
        return None, "no labels"
    y = np.load(lab).astype(np.int64)
    xs, fss = {}, {}
    for m in modalities:
        sig = [p for p in (root / dataset / "signals" / subject).glob(f"{m}_clean_*/*/signal.npy")
               if p.parent.name != "night"]
        if len(sig) > 1 and pipe is not None:
            sig = [p for p in sig if p.parent.name == pipe]
        if len(sig) != 1:
            return None, f"no {m}"
        fss[m] = float(json.loads((sig[0].parent / "signal.meta.json").read_text())["fs_out"])
        xs[m] = np.load(sig[0], mmap_mode="r")
    return _mm_from_arrays(dataset, subject, y, xs, fss, modalities)
# --- end of copy ---


def load_multimodal_night_v2(cache, dataset: str, subject: str, modalities=("EEG", "EOG", "EMG")):
    """Temporary T7 adapter: the same night from a v2 profile (window only, labels of the window)."""
    y = np.asarray(cache.labels(subject)).astype(np.int64)
    xs, fss = {}, {}
    for m in modalities:
        if not cache.has_channel(subject, m):
            return None, f"no {m}"
        xs[m], fss[m] = cache.signal(subject, m)
    return _mm_from_arrays(dataset, subject, y, xs, fss, modalities)


def zoo_modules(zoo_dir: Path):
    """Load the zoo model modules (``git show 5e2f1c2b:<path>`` copies) under their physioex names."""
    import importlib.util

    import physioex.models  # noqa: F401  (parent package: ours, unchanged)

    mods = {}
    for name in ("zoo_blocks", "seqsleepnet_clean", "zoo_channel", "channelnet_mm"):
        full = f"physioex.models.{name}"
        spec = importlib.util.spec_from_file_location(full, zoo_dir / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        mods[name] = mod
    return mods


def zoo_shared_classes_equal(zoo_dir: Path) -> Dict[str, bool]:
    """The zoo modules import AttentionLayer / PositionalEncoding from our physioex: same source as zoo?"""
    import inspect

    from physioex.models.seqsleepnet import AttentionLayer
    from physioex.models.sleeptransformer import PositionalEncoding

    out = {}
    for cls, f in ((AttentionLayer, "seqsleepnet.py"), (PositionalEncoding, "sleeptransformer.py")):
        out[cls.__name__] = inspect.getsource(cls) in (zoo_dir / f).read_text()
    return out


def zoo_build(run_dir: Path, device, mods):
    """``eval_ood.build`` + ``train_channelnet_mm.load_branches`` @ 5e2f1c2b (arch 'mm' with zoo branches)."""
    import torch

    cfg = json.loads((run_dir / "run.json").read_text())["config"]
    ms = cfg.get("modalities", ["EEG", "EOG", "EMG"])
    assert cfg.get("arch", "mm") == "mm", cfg.get("arch")
    branches = {}
    for m in ms:
        bd = Path(cfg["branches"]) / f"{cfg.get('branch_prefix', '')}{m}"
        bc = json.loads((bd / "run.json").read_text()).get("config", {})
        assert bc.get("arch") == "zoo", bc.get("arch")
        net = mods["zoo_channel"].ZooChannel(m, bc.get("epoch_enc", "lstm"), bc.get("seq_enc", "gru"),
                                             dropout=bc.get("resolved", {}).get("dropout", 0.0))
        net.load_state_dict(torch.load(bd / "best.pt", map_location="cpu"))
        branches[m] = net
    model = mods["channelnet_mm"].MultiChannelNet(branches, cfg.get("points", []), hook=cfg.get("hook", "identity"))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    return model.to(device).eval(), cfg.get("seq_len", 20), ms


def zoo_voting(model, nt, device, L, bs=64):
    """``train_channelnet_mm.voting`` @ 5e2f1c2b for one night, fused head, no occlusion: (y_true, y_pred)."""
    import torch

    with torch.no_grad():
        model.eval()
        model.disabled = set()
        n = len(nt.y)
        xs = {m: torch.from_numpy(np.asarray(v, dtype=np.float32)) for m, v in nt.x.items()}
        votes = torch.zeros(n, 5, device=device)
        counts = torch.zeros(n, device=device)
        for o in range(L):
            usable = (n - o) - (n - o) % L
            if usable == 0:
                continue
            xw = {m: v[o:o + usable].reshape(-1, L, v.shape[-1]) for m, v in xs.items()}
            nw = next(iter(xw.values())).shape[0]
            for i in range(0, nw, bs):
                xb = {m: v[i:i + bs].to(device) for m, v in xw.items()}
                b = next(iter(xb.values())).shape[0]
                off = {m: torch.full((b,), nt.offset_db[m], device=device) for m in xb}
                logits, _aux, _ = model(xb, off, None)
                a0 = o + i * L
                votes[a0:a0 + b * L] += logits.reshape(-1, 5).float()
                counts[a0:a0 + b * L] += 1
        yp = (votes / counts.clamp(min=1).unsqueeze(-1)).argmax(-1).cpu().numpy()
        msk = nt.y >= 0
        return nt.y[msk], yp[msk]


def nights_equal(n1, n2) -> Optional[str]:
    if (n1 is None) != (n2 is None):
        return "one side None"
    if n1 is None:
        return None
    if not np.array_equal(n1.y, n2.y):
        return "labels"
    for m in n1.x:
        a, b = np.asarray(n1.x[m]), np.asarray(n2.x[m])
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            return f"x {m}"
    if n1.offset_db != n2.offset_db:
        return "offset_db"
    return None


def cmd_zoo_inputs(a) -> None:
    from physioex.data.cache_v2.reader import CacheV2

    t0 = time.time()
    v1root = Path(a.v1_cache) / "v1"
    v2root = Path(a.cache_dir) / "v2"
    checks = {}
    for key in a.datasets:
        c = CacheV2(key, "clean", v2root)
        bad, why, n_ok = [], collections.Counter(), 0
        emg = collections.defaultdict(lambda: {"nights": 0, "x_equal": 0, "offset_db_equal": 0, "offset_db": set(),
                                               "raw_emg_window_equal": 0})
        for sid in c.subjects:
            n1, w1 = load_multimodal_night_v1(v1root, key, sid)
            n2, w2 = load_multimodal_night_v2(c, key, sid)
            d = nights_equal(n1, n2)
            if d:
                bad.append(f"{sid}:{d}:{w1}/{w2}")
            elif n1 is None:
                why[w1] += 1
            else:
                n_ok += 1
            if c.has_channel(sid, "EMG"):  # check 6: EMG rows of the window and zoo offset_db per rate
                x2, fs = c.signal(sid, "EMG")
                tag = c.provenance["cleaner_spec"].split(":")[1]
                x1 = np.load(v1root / key / "signals" / sid / f"EMG_clean_{tag}" / PIPE / "signal.npy", mmap_mode="r")
                lo = int(c.window(sid)["rec_first_epoch"])
                g = emg[f"EMG@{fs:g}"]
                g["nights"] += 1
                g["raw_emg_window_equal"] += int(np.asarray(x1[lo:lo + len(x2)]).tobytes() == np.asarray(x2).tobytes())
                if n1 is not None and n2 is not None:
                    g["x_equal"] += int(np.asarray(n1.x["EMG"]).tobytes() == np.asarray(n2.x["EMG"]).tobytes())
                    g["offset_db_equal"] += int(n1.offset_db["EMG"] == n2.offset_db["EMG"])
                    g["offset_db"].add(round(n2.offset_db["EMG"], 6))
        emg = {k: {**v, "offset_db": sorted(v["offset_db"])} for k, v in emg.items()}
        checks[f"3_zoo_inputs[{key}]"] = {"pass": (not bad and n_ok > 0) if c.subjects else None,
                                         "v2_nights": len(c.subjects), "v2_excluded": len(c.excluded()),
                                         "nights_equal": n_ok,
                                         "skipped_both_sides": dict(why), "mismatch": bad[:10],
                                         "n_mismatch": len(bad), "emg_groups": emg}
        if key.startswith("wsc"):
            ok6 = all(v["nights"] == v["raw_emg_window_equal"] == v["x_equal"] == v["offset_db_equal"]
                      for v in emg.values()) and {"EMG@100", "EMG@200"} <= set(emg)
            checks[f"6_emg_mixed_rate[{key}]"] = {"pass": ok6, "groups": emg}
    # model build smoke test (CPU)
    try:
        import torch

        zd = Path(a.zoo_copy)
        mods = zoo_modules(zd)
        same = zoo_shared_classes_equal(zd)
        res = {}
        for name in a.models:
            m, L, ms = zoo_build(Path(a.zoo_runs) / name / "S3_F", torch.device("cpu"), mods)
            res[name] = {"seq_len": L, "modalities": ms, "params": int(sum(p.numel() for p in m.parameters()))}
        checks["3_zoo_model_smoke"] = {"pass": all(same.values()), "shared_classes_same_source": same, "models": res}
    except Exception as exc:  # noqa: BLE001
        checks["3_zoo_model_smoke"] = {"pass": False, "error": f"{type(exc).__name__}: {exc}"}
    write_part(a.out, checks, {"t_s": round(time.time() - t0, 1)})


def cmd_zoo_kappa(a) -> None:
    import torch
    from sklearn.metrics import cohen_kappa_score

    from physioex.data.cache_v2.reader import CacheV2

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    zd = Path(a.zoo_copy)
    mods = zoo_modules(zd)
    split = json.loads(Path(a.split_file).read_text())
    v1root = Path(a.v1_cache) / "v1"
    v2root = Path(a.cache_dir) / "v2"
    checks = {}
    for name in a.models:
        run = Path(a.zoo_runs) / name
        model, L, ms = zoo_build(run / "S3_F", device, mods)
        per = {}
        all1, all2 = ([], []), ([], [])
        ok = True
        for key in a.datasets:
            c = CacheV2(key, "clean", v2root)
            subs = sorted(p.name for p in (v1root / key / "signals").iterdir())
            subs = [s for s in subs if s in set(split[key]["test"])]
            p1, p2, ident, used, only_v1 = [], [], 0, 0, []
            for sid in subs:
                n1, _ = load_multimodal_night_v1(v1root, key, sid, ms)
                if n1 is None or len(n1.y) < L:
                    continue
                n2, _ = load_multimodal_night_v2(c, key, sid, ms) if sid in c.subjects else (None, "absent")
                if n2 is None or len(n2.y) < L:  # not in v2 (rebuild/excluded): reported, not scored
                    only_v1.append(sid)
                    continue
                r1, r2 = zoo_voting(model, n1, device, L), zoo_voting(model, n2, device, L)
                p1.append(r1)
                p2.append(r2)
                ident += int(np.array_equal(r1[0], r2[0]) and np.array_equal(r1[1], r2[1]))
                used += 1
            stored = json.loads((run / "eval" / "indomain" / f"{key}.json").read_text())
            ent = {"test_nights_v1": used + len(only_v1), "paired_nights": used, "missing_in_v2": len(only_v1),
                   "nights_identical_preds": ident, "kappa_stored_eval": float(stored["models"][name]["kappa"]),
                   "stored_nights": stored["nights"], "stored_n_epochs": stored["models"][name]["n_epochs"]}
            if used:
                yt1, yp1 = np.concatenate([p[0] for p in p1]), np.concatenate([p[1] for p in p1])
                yt2, yp2 = np.concatenate([p[0] for p in p2]), np.concatenate([p[1] for p in p2])
                ent.update({"kappa_v1": float(cohen_kappa_score(yt1, yp1)), "kappa_v2": float(cohen_kappa_score(yt2, yp2)),
                            "n_epochs_v1": int(len(yt1)), "n_epochs_v2": int(len(yt2))})
                ok &= ent["kappa_v1"] == ent["kappa_v2"] and ident == used
                for acc, (yt, yp) in ((all1, (yt1, yp1)), (all2, (yt2, yp2))):
                    acc[0].append(yt)
                    acc[1].append(yp)
            per[key] = ent
        kp1 = float(cohen_kappa_score(np.concatenate(all1[0]), np.concatenate(all1[1])))
        kp2 = float(cohen_kappa_score(np.concatenate(all2[0]), np.concatenate(all2[1])))
        checks[f"3_zoo_kappa[{name}]"] = {"pass": bool(ok and kp1 == kp2), "pooled_kappa_v1": kp1,
                                         "pooled_kappa_v2": kp2, "per_dataset": per, "device": str(device),
                                         "harness_matches_stored(full cohorts only)": {
                                             k: abs(v["kappa_v1"] - v["kappa_stored_eval"]) < 1e-3
                                             for k, v in per.items() if v.get("kappa_v1") is not None and not v["missing_in_v2"]},
                                         "note": "kappa on test nights present in v1 and v2 (paired)"}
    write_part(a.out, checks, {"t_s": round(time.time() - t0, 1)})


# ------------------------------------------------------------------------------------------------
# cardio-gate (check 4)
# ------------------------------------------------------------------------------------------------

_G = {}


def _gate_night(sid):
    from physioex.train.replication import iter_nights

    g = _G["t3"]
    ((_, _sig, y, _),) = list(iter_nights(_G["ds"], [sid]))
    rec = {"sid": sid, "y": y.astype(np.int8), "cache": {}}
    for s in g.SIGNALS:
        if g.v1_path(sid, s):
            rec["cache"][s] = g._cache_arm(sid, s, len(y))
    if _G.get("dsT") is not None and g.v1_path(sid, "ECG"):
        ((_, _sig, yT, _),) = list(iter_nights(_G["dsT"], [sid]))
        rec["yT"] = yT.astype(np.int8)
        import types

        from physioex.data.cache import ChannelCache

        reader = types.SimpleNamespace(load_json=lambda p: json.load(open(p)))
        arr, _ = ChannelCache.load_memmap(reader, Path(g.v1_path(sid, "ECG")))
        rec["cache_full_ecg"] = np.asarray(arr).astype(np.float32).astype(np.float16)
    return rec


def cmd_cardio_gate(a) -> None:
    import importlib.util
    import multiprocessing as mp

    import torch

    from physioex.data.cache_v2.adapters import wav2sleep_input
    from physioex.data.cache_v2.reader import CacheV2
    from physioex.train.replication import has_scoring_issues

    t0 = time.time()
    spec = importlib.util.spec_from_file_location("t3gate", Path(__file__).parent / "t3_gate_wav2sleep.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    GRID = g.GRID
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _G["t3"] = g
    _G["ds"] = ds = g.build()
    t3 = {s: np.load(a.t3_preds.replace("ECG", s)) for s in g.SIGNALS}
    gate_ids = [str(x) for x in t3["ECG"]["ids"]]
    present = {s.subject_id for s in ds._subjects}
    test = [s for s in ds.get_splits(split="wav2sleep")[2] if s in present]
    test = [s for s in test if not has_scoring_issues(ds, s)]
    if a.recount:
        from physioex.data.datasets import get_dataset

        _G["dsT"] = get_dataset("mesa")(channels=["ECG"], pipelines="wav2sleep", sequence_length=0,
                                        label_transform="aasm4", trim_excess_wake=True, cache_enabled=False,
                                        memmap_cache_size=4)
    jobs = sorted(set(gate_ids) | (set(test) if a.recount else set()))
    print(f"gate {len(gate_ids)} test {len(test)} jobs {len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    with mp.get_context("fork").Pool(a.workers) as pool:
        recs = {r["sid"]: r for r in pool.imap_unordered(_gate_night, jobs, chunksize=1)}
    print(f"inputs ready ({time.time() - t0:.0f} s)", flush=True)
    c = CacheV2("mesa", "clean", Path(a.cache_dir) / "v2")
    ckpt = {"ECG": a.ckpt_ecg, "PPG": a.ckpt_ppg}
    checks = {}
    for s in g.SIGNALS:
        model, st = g.load_model(ckpt[s], device)
        ids = [i for i in gate_ids if s in recs[i]["cache"] and i in c.subjects and c.has_channel(i, s)]
        missing = [i for i in gate_ids if i not in ids]
        xs_c = [recs[i]["cache"][s] for i in ids]
        xs_v = []
        for i in ids:
            x, fs = c.signal(i, s)
            xs_v.append(wav2sleep_input(np.asarray(x).reshape(-1), fs, s).astype(np.float16))
        pc = g.predict(model, xs_c, device, 1)
        pv = g.predict(model, xs_v, device, 1)
        yc_v2, mc, mv = [], [], []
        y_t3, mc3, mv3 = [], [], []
        night_t3 = t3[s]["night"]
        t3ids = [str(x) for x in t3[s]["ids"]]
        agree = [0, 0]
        for i, p_c, p_v in zip(ids, pc, pv):
            y = recs[i]["y"].astype(np.int64)
            L = len(y)
            first = int(c.window(i)["rec_first_epoch"])
            nwin = int(c.n_epochs(i))
            e = np.arange(L)
            common = (e >= first) & (e < first + nwin) & (e < GRID) & (e - first < GRID)
            q = np.full(L, -1, np.int64)
            n = min(nwin, GRID, L - first)
            q[first:first + n] = p_v[:n]
            qc = np.full(L, -1, np.int64)
            qc[: min(L, len(p_c))] = p_c[:L]
            yc_v2.append(np.where(common, y, -1))
            mc.append(qc)
            mv.append(q)
            if i in t3ids:  # the T3 common-epoch set and its stored win_hook predictions
                k = t3ids.index(i)
                sel = night_t3 == k
                yy = t3[s]["y_common"][sel].astype(np.int64)
                m = min(len(yy), L)
                y_t3.append(yy[:m])
                mc3.append(qc[:m])
                mv3.append(q[:m])
                wh = t3[s]["win_hook"][sel].astype(np.int64)[:m]
                both = (yy[:m] >= 0) & (wh >= 0) & (q[:m] >= 0)
                agree[0] += int((wh[both] == q[:m][both]).sum())
                agree[1] += int(both.sum())
        kc, kv = g.kappa(yc_v2, mc), g.kappa(yc_v2, mv)
        kc3, kv3 = g.kappa(y_t3, mc3), g.kappa(y_t3, mv3)
        dmed = kv["median_record_kappa"] - kc["median_record_kappa"]
        dpool = kv["pooled_kappa"] - kc["pooled_kappa"]
        checks[f"4_cardio_gate[{s}]"] = {
            "pass": abs(dmed) <= 0.01 and abs(dpool) <= 0.01,  # paired on the nights v2 holds
            "nights": len(ids), "missing_in_v2": missing[:10], "cache_arm": kc, "v2_arm": kv,
            "delta_median": dmed, "delta_pooled": dpool,
            "on_t3_epoch_set": {"cache_arm": kc3, "v2_arm": kv3},
            "v2_vs_t3_win_hook_pred_agreement": agree[0] / max(1, agree[1]), "agreement_epochs": agree[1],
            "checkpoint": ckpt[s], "device": str(device),
        }
        print(json.dumps(checks[f"4_cardio_gate[{s}]"], default=_jsonable)[:800], flush=True)
        if s == "ECG" and a.recount:
            ref = json.loads(Path(a.ref_json).read_text())
            bn = int(st["config"]["train"]["batch_nights"])
            ids_r = [i for i in test if "yT" in recs[i]]
            xs, ys = [], []
            for i in ids_r:
                yT = recs[i]["yT"].astype(np.int64)
                sc = np.flatnonzero(yT >= 0)
                if len(sc) == 0:
                    continue
                lo_, hi_ = int(sc[0]), int(sc[-1]) + 1
                x = recs[i]["cache_full_ecg"][lo_:hi_][:GRID]
                xs.append(x)
                ys.append(yT[lo_:lo_ + len(x)])
            pr = g.predict(model, xs, device, bn)
            kr = g.kappa(ys, pr)
            rt = ref.get("test", {}).get("mesa", {})
            checks["4_cardio_recount"] = {
                "pass": None, "nights": len(xs), "n_scored_epochs": int(sum((y >= 0).sum() for y in ys)),
                "kappa": kr, "reference": {k: rt.get(k) for k in ("n_epochs", "kappa", "pooled_kappa", "median_record_kappa", "n_records") if k in rt},
                "reference_keys": sorted(rt)[:30], "matches_202871": int(sum((y >= 0).sum() for y in ys)) == 202871,
                "note": "one try: physioex labels trim_excess_wake=True + crop leading/trailing -1, v1 wav2sleep cache input cropped, <=1200 epochs",
            }
            print(json.dumps(checks["4_cardio_recount"], default=_jsonable)[:800], flush=True)
    write_part(a.out, checks, {"t_s": round(time.time() - t0, 1)})


# ------------------------------------------------------------------------------------------------
# negatives (check 7)
# ------------------------------------------------------------------------------------------------


def cmd_negatives(a) -> None:
    import shutil

    from physioex.data.cache_v2.reader import CacheOnlyError, CacheV2
    from physioex.data.datasets import get_dataset

    base = Path(a.neg_root)
    src = base / "src" / "v2" / "hmc" / "clean"
    idx0 = json.loads((src / "index.json").read_text())
    sid0 = next(s["id"] for s in idx0["subjects"] if s.get("excluded") is None)
    cls = get_dataset("hmc")
    rev = int(getattr(cls, "LABELS_REVISION", 1))

    def variant(name, mutate):
        d = base / name / "v2" / "hmc" / "clean"
        if d.parent.parent.parent.exists():
            shutil.rmtree(d.parent.parent.parent)
        d.mkdir(parents=True)
        for p in src.iterdir():
            if p.name != "index.json":
                (d / p.name).symlink_to(p)
        idx = json.loads(json.dumps(idx0))
        mutate(idx)
        (d / "index.json").write_text(json.dumps(idx))
        return str(base / name)

    def m_header(idx):
        next(s for s in idx["subjects"] if s["id"] == sid0).pop("header")

    def m_rev(idx):
        idx["provenance"]["labels_revision"] = rev - 1

    def m_chan(idx):
        next(s for s in idx["subjects"] if s["id"] == sid0)["channels"].pop("EMG")

    cases = {}

    def attempt(name, fn, want_item, want_subject):
        try:
            fn()
            cases[name] = {"pass": False, "raised": None}
        except CacheOnlyError as exc:
            msg = str(exc)
            cases[name] = {"pass": want_item in msg and (want_subject is None or want_subject in msg),
                           "raised": "CacheOnlyError", "message": msg[:300]}
        except Exception as exc:  # noqa: BLE001
            cases[name] = {"pass": False, "raised": f"{type(exc).__name__}", "message": str(exc)[:300]}

    req = ["EEG_clean", "EOG_clean", "EMG_clean"]

    def ds_for(cache_dir):
        return cls(channels=req, pipelines="stored", sequence_length=1, cache_only=True, cache_dir=cache_dir)

    d1 = variant("missing_header", m_header)
    attempt("missing_header", lambda: ds_for(d1).probe(sid0), "header", sid0)
    d2 = variant("old_labels_revision", m_rev)
    attempt("old_labels_revision", lambda: ds_for(d2), "labels", None)
    d3 = variant("missing_channel", m_chan)

    # a channel key missing for one subject = absent for that subject (§4): the dataset resolves it to
    # None (zero-filled, as v1 does for an unresolved channel); a direct read names the item
    ds3 = ds_for(d3)
    dataset_level = ds3._resolved[sid0][ds3.channels.index("EMG_clean")] is None
    attempt("missing_channel_read", lambda: CacheV2("hmc", "clean", Path(d3) / "v2").signal(sid0, "EMG"), "EMG", sid0)
    cases["missing_channel_read"]["dataset_resolves_None(info)"] = dataset_level
    # a channel the profile was not built with: refused at construction, naming the channel
    attempt("channel_not_in_profile",
            lambda: cls(channels=["EEG_clean", "LEG_L_clean"], pipelines="stored", sequence_length=1,
                        cache_only=True, cache_dir=str(base / "src")), "LEG_L", None)
    attempt("missing_profile", lambda: CacheV2("hmc", "p-000000000000", base / "src" / "v2"), "profile", None)
    write_part(a.out, {"7_negatives": {"pass": all(v["pass"] for v in cases.values()), "subject": sid0,
                                        "labels_revision_class": rev, "cases": cases}})


# ------------------------------------------------------------------------------------------------
# throughput (check 8)
# ------------------------------------------------------------------------------------------------


def cmd_throughput(a) -> None:
    import torch
    from torch.utils.data import DataLoader

    from physioex.data.cache_v2.writer import readonly_v1_cache
    from physioex.data.steps.normalize import clean_pipelines

    req = ["EEG_clean", "EOG_clean", "EMG_clean"]
    kw = json.loads(a.kw)

    def make(which):
        if which == "v1":
            return make_dataset(a.dataset, kw, None, channels=req,
                                pipelines={r: p for r, p in clean_pipelines().items() if r in req},
                                sequence_length=a.seq_len, cache_enabled=True, cache_dir=a.v1_cache)
        return make_dataset(a.dataset, kw, None, channels=req, pipelines="stored", sequence_length=a.seq_len,
                            cache_only=True, cache_dir=a.cache_dir)

    runs = []
    with readonly_v1_cache():
        dss = {"v1": make("v1"), "v2": make("v2")}
        for which in ("v1", "v2", "v2", "v1"):
            torch.manual_seed(len(runs))
            dl = DataLoader(dss[which], batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                            persistent_workers=True)
            n, t_start, passes = 0, None, 0
            while t_start is None or time.time() - t_start < a.seconds:  # several passes until >= a.seconds
                passes += 1
                for _b in dl:
                    if t_start is None:  # exclude worker start-up and the first batch
                        t_start = time.time()
                        continue
                    n += a.batch
                    if time.time() - t_start >= a.seconds:
                        break
            dt = time.time() - t_start
            runs.append({"cache": which, "samples": n, "seconds": round(dt, 1), "samples_per_s": n / dt, "passes": passes,
                         "len_dataset": len(dss[which])})
            print(runs[-1], flush=True)
            del dl
    sps = {w: float(np.mean([r["samples_per_s"] for r in runs if r["cache"] == w])) for w in ("v1", "v2")}
    write_part(a.out, {f"8_throughput[{a.dataset}]": {
        "pass": sps["v2"] >= sps["v1"], "mean_samples_per_s": sps, "runs": runs, "order": "v1,v2,v2,v1",
        "workers": a.workers, "batch": a.batch, "sequence_length": a.seq_len, "channels": req}})


# ------------------------------------------------------------------------------------------------
# quota, merge
# ------------------------------------------------------------------------------------------------


def cmd_quota(a) -> None:
    out = subprocess.run(["/usr/lpp/mmfs/bin/mmlsquota", "-j", "2026_101", "--block-size", "G", "gpfs"],
                         capture_output=True, text=True).stdout
    line = [ln for ln in out.splitlines() if ln.strip().startswith("gpfs")]
    rec = {"raw": line[0] if line else out[-300:]}
    if line:
        f = line[0].split()
        rec.update({"used_GB": int(f[2]), "quota_GB": int(f[3]), "free_GB": int(f[3]) - int(f[2]),
                    "files": int(f[9]) if len(f) > 9 and f[8] == "|" else None})
        try:
            k = f.index("|")
            rec.update({"files": int(f[k + 1]), "files_quota": int(f[k + 2]),
                        "files_free": int(f[k + 2]) - int(f[k + 1])})
        except (ValueError, IndexError):
            pass
    rec["ok_to_write"] = rec.get("free_GB", 0) >= 300 and rec.get("files_free", 0) >= 50000
    write_part(a.out, {f"9_quota[{a.label}]": {"pass": rec["ok_to_write"], **rec}})
    if a.require and not rec["ok_to_write"]:
        sys.exit(3)


def cmd_merge(a) -> None:
    res = {"checks": {}, "parts": []}
    for p in sorted(Path(a.parts).glob("*.json")):
        d = json.loads(p.read_text())
        res["parts"].append({"file": p.name, "job_id": d.get("job_id"), "t_utc": d.get("t_utc")})
        for k, v in d["checks"].items():
            res["checks"][k] = {**v, "_part": p.name}
    # pooled saturation over the datasets built by T7
    pooled = {}
    for k, v in res["checks"].items():
        if k.startswith("5_saturation[") and k[len("5_saturation["):-1] in a.built:
            for ch, d in v["per_channel"].items():
                q = pooled.setdefault(ch, {"n_sat": 0, "n_total": 0, "clip": d["clip"]})
                q["n_sat"] += d["n_sat"]
                q["n_total"] += d["n_total"]
    for ch, q in pooled.items():
        q["frac"] = q["n_sat"] / max(1, q["n_total"])
    new = {ch: q for ch, q in pooled.items() if ch in CARDIO}
    res["checks"]["5_saturation_pooled_built"] = {
        "pass": all(q["frac"] <= 1e-4 or (ch == "ECG" and q["frac"] <= 3e-4) for ch, q in new.items()) if new else None,
        "over_1e-4(accepted only for ECG <= 3e-4)": {ch: q["frac"] for ch, q in new.items() if q["frac"] > 1e-4},
        "new_modalities": new, "brain_channels(info)": {ch: q for ch, q in pooled.items() if ch in BRAIN},
        "datasets": a.built, "note": "gate <= 1e-4 per new modality; ECG from MESA alone ~2.7e-4 at clip 200 is known and accepted",
    }
    res["summary"] = {k: v.get("pass") for k, v in sorted(res["checks"].items())}
    Path(a.out).write_text(json.dumps(res, indent=1, default=_jsonable))
    for k, v in res["summary"].items():
        print(f"{k:45s} {v}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--out", required=True)
        p.add_argument("--cache-dir", default=None, help="T7 cache dir (contains v2/)")
        p.add_argument("--v1-cache", default="/sofia/projects/2026_101/cache")
        return p

    p = common(sp.add_parser("ref"))
    p.add_argument("--dataset", required=True)
    p.add_argument("--kw", default="{}")
    p.add_argument("--subjects-file", default=None)
    p.add_argument("--ref", required=True)
    p.add_argument("--n-samples", type=int, default=200)
    p.add_argument("--seed", type=int, default=7)
    p = common(sp.add_parser("co"))
    p.add_argument("--ref", required=True)
    for name in ("zoo-inputs", "zoo-kappa"):
        p = common(sp.add_parser(name))
        p.add_argument("--datasets", nargs="+", required=True)
        p.add_argument("--zoo-copy", required=True)
        p.add_argument("--zoo-runs", required=True)
        p.add_argument("--models", nargs="+", default=["lstm-gru-s42", "tf-tf-s42"])
        p.add_argument("--split-file", default=None)
    p = common(sp.add_parser("cardio-gate"))
    p.add_argument("--ckpt-ecg", required=True)
    p.add_argument("--ckpt-ppg", required=True)
    p.add_argument("--t3-preds", required=True, help="T3 gate_vis_ECG_preds.npz")
    p.add_argument("--ref-json", required=True, help="cardioresp ECG.json")
    p.add_argument("--recount", action="store_true")
    p.add_argument("--workers", type=int, default=24)
    p = common(sp.add_parser("negatives"))
    p.add_argument("--neg-root", required=True)
    p = common(sp.add_parser("throughput"))
    p.add_argument("--dataset", default="hmc")
    p.add_argument("--kw", default="{}")
    p.add_argument("--seq-len", type=int, default=21)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seconds", type=float, default=60.0)
    p = sp.add_parser("quota")
    p.add_argument("--out", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--require", action="store_true")
    p = sp.add_parser("merge")
    p.add_argument("--parts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--built", nargs="+", default=[])
    a = ap.parse_args(argv)
    {"ref": cmd_ref, "co": cmd_co, "zoo-inputs": cmd_zoo_inputs, "zoo-kappa": cmd_zoo_kappa,
     "cardio-gate": cmd_cardio_gate, "negatives": cmd_negatives, "throughput": cmd_throughput,
     "quota": cmd_quota, "merge": cmd_merge}[a.cmd](a)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    raise SystemExit(main())
