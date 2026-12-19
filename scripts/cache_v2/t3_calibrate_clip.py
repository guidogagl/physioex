"""T3: RobustScale clip calibration for the clean ECG / PPG / THX / ABD channels (cache v2 §5.4).

For ~N random nights per cohort: raw -> cleaning/cardioresp filters -> zero outside the night
window -> RobustScale without a clip; fraction of the inside-window samples with |z| >= clip, for
clip in {20, 50, 100}. Also the absent rule (§5.5) per channel and the whole-night std in the
wav2sleep physical scale. Raw is read only; datasets run with ``cache_enabled=False`` (no writes).

    python scripts/cache_v2/t3_calibrate_clip.py --n 60 --workers 32 --out calib.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

CLIPS = (20.0, 50.0, 100.0, 200.0, 500.0, 1000.0)
CHANNELS = ("ECG", "PPG", "THX", "ABD")
COHORTS = {"mesa": {}, "shhs": {"visit": 1}, "ccshs": {"exclude_subjects": []}, "wsc": {"visit": 1}}

_DS = {}


def build(name: str, kw: dict):
    from physioex.data.datasets import get_dataset

    return get_dataset(name)(
        channels=list(CHANNELS),
        pipelines="wav2sleep",  # not applied: only raw reads
        sequence_length=0,
        cache_enabled=False,
        trim_excess_wake=False,
        **kw,
    )


def one_night(args):
    from physioex.data.cleaning.cardioresp import (
        _physical_scale,
        clean_cardioresp,
        is_absent,
        robust_scale,
        window_bounds,
    )

    name, sid = args
    ds = _DS[name]
    spec = ds._spec_for(sid)
    out = {"cohort": name, "subject": sid, "ch": {}}
    try:
        window = ds._night_window(spec)
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"window:{type(exc).__name__}"
        return out
    if window is None:
        out["error"] = "no_window"
        return out
    montage = getattr(ds, "CLEAN_MONTAGE", None)
    mains = float(getattr(montage, "mains", 50.0) or 50.0)
    for ch, rc in zip(ds.channels, ds._resolved.get(sid) or [None] * len(CHANNELS)):
        if rc is None:
            out["ch"][ch] = {"absent": "not_resolved"}
            continue
        try:
            raw, fs = ds._read_subject_channel(spec, rc)
            raw = np.nan_to_num(np.asarray(raw, dtype=np.float64))
            fs = float(fs)
            phys = _physical_scale(raw, ch, ds._channel_header(spec, rc))
            gone, why = is_absent(phys, fs, window)
            rec = {"fs": fs, "phys_std": float(np.std(phys)), "absent": why if gone else ""}
            if not gone:
                y = clean_cardioresp(raw, fs, ch, window, mains, scale=False)
                z = robust_scale(y, np.inf)
                a, b = window_bounds(len(y), fs, window)
                zi = np.abs(z[a:b])
                rec["n_inside"] = int(zi.size)
                rec["sat"] = {str(int(c)): float(np.mean(zi >= c)) for c in CLIPS}
                rec["abs_max"] = float(zi.max())
                rec["p9999"] = float(np.quantile(zi, 0.9999))
                q1, q3 = np.percentile(y[a:b][y[a:b] != 0], [25, 75]) if np.any(y[a:b]) else (0.0, 0.0)
                rec["iqr"] = float(q3 - q1)
                rec["std_inside"] = float(np.std(y[a:b]))
            out["ch"][ch] = rec
        except Exception as exc:  # noqa: BLE001
            out["ch"][ch] = {"absent": f"error={type(exc).__name__}:{exc}"[:200]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    jobs = []
    for name, kw in COHORTS.items():
        t0 = time.time()
        ds = build(name, kw)
        _DS[name] = ds
        ids = sorted(s.subject_id for s in ds._subjects)
        pick = np.random.default_rng(args.seed).choice(len(ids), min(args.n, len(ids)), replace=False)
        jobs += [(name, ids[i]) for i in sorted(pick)]
        print(f"{name}: {len(ids)} subjects, {len(pick)} picked ({time.time() - t0:.0f} s)", flush=True)

    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        recs = list(pool.imap_unordered(one_night, jobs, chunksize=1))

    # summary: inside-window sample-weighted saturated fraction, per cohort and pooled
    summary = {}
    for ch in CHANNELS:
        summary[ch] = {}
        for cohort in list(COHORTS) + ["all"]:
            rr = [r["ch"].get(ch, {}) for r in recs if cohort in ("all", r["cohort"])]
            kept = [x for x in rr if "sat" in x]
            absent = [x.get("absent") for x in rr if x.get("absent")]
            if not rr:
                continue
            n = sum(x["n_inside"] for x in kept)
            row = {
                "nights": len(rr),
                "kept": len(kept),
                "absent": len(absent),
                "absent_reasons": sorted({str(a).split("=")[0] for a in absent}),
                "phys_std_median": float(np.median([x["phys_std"] for x in rr if "phys_std" in x]))
                if any("phys_std" in x for x in rr)
                else None,
            }
            if kept:
                for c in CLIPS:
                    k = str(int(c))
                    row[f"sat{k}"] = sum(x["sat"][k] * x["n_inside"] for x in kept) / max(n, 1)
                    row[f"sat{k}_worst_night"] = max(x["sat"][k] for x in kept)
            summary[ch][cohort] = row
    chosen = {}
    for ch in CHANNELS:
        allrow = summary[ch].get("all", {})
        chosen[ch] = next((c for c in CLIPS if allrow.get(f"sat{int(c)}", 1.0) <= 1e-4), None)
    res = {"clips": CLIPS, "summary": summary, "chosen": chosen, "nights": recs}
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    for ch in CHANNELS:
        for cohort, row in summary[ch].items():
            print(ch, cohort, {k: (round(v, 7) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    print("chosen clip:", chosen, flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    raise SystemExit(main())
