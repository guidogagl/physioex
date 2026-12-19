"""T3 acceptance gate: cardioresp-experts ECG / PPG U-Nets on wav2sleep cache vs clean channels + adapter.

Same MESA test nights, same epochs. Arms per signal (ablation ladder):

* ``cache``        v1 wav2sleep cache (6284c7ed ECG, 2b0cddc7 PPG), read-only, whole recording;
* ``preset``       raw -> wav2sleep preset on the fly (physioex, ``cache_enabled=False``);
* ``win_raw``      raw sliced to the night window -> adapter (no filter, no scale);
* ``win_filt``     + cardioresp filters (zero outside the window), no scale;
* ``win_nofilt_cC`` raw, zero outside -> RobustScale(clip C) -> float16 -> window -> adapter;
* ``win_hook``     hook output at the module's default clip (``CARDIORESP_CLIP``);
* ``win_full_cC``  hook ``cardioresp_clean_outputs`` (filters) -> RobustScale(C) -> float16 -> window
  -> adapter: the real v2 path.

Window arms predict on the 1200-epoch grid that starts at ``rec_first_epoch``; predictions are mapped
back to recording epochs. κ is computed on the *common* epochs: inside the window, inside both
1200-epoch grids, scored. ``cache`` is also scored on all epochs. ``--repro`` first reruns the cache arm
on all eligible MESA test nights with batches of ``batch_nights`` in index order, to check that the
harness reproduces the checkpoint's own MESA test κ.

No cache writes: datasets use ``cache_enabled=False`` and the v1 arrays are opened read-only.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

V1 = "/sofia/projects/2026_101/cache/v1/mesa/signals"
HASH = {"ECG": "6284c7ed", "PPG": "2b0cddc7"}
SIGNALS = ("ECG", "PPG")
CLIPS = (20.0, 50.0, 100.0, 200.0)
GRID = 1200
_DS = None


def v1_path(sid: str, sig: str):
    hits = glob.glob(f"{V1}/{sid}/*/{HASH[sig]}*/signal.npy")
    return hits[0] if hits else None


def build():
    from physioex.data.datasets import get_dataset

    return get_dataset("mesa")(
        channels=list(SIGNALS),
        pipelines="wav2sleep",
        sequence_length=0,
        label_transform="aasm4",
        trim_excess_wake=False,
        cache_enabled=False,
        memmap_cache_size=4,
    )


def _cache_arm(sid, sig, L):
    import types

    from physioex.data.cache import ChannelCache

    # v1 arrays may be bfloat16 (.npy with a void dtype): use the cache's own read-only opener
    reader = types.SimpleNamespace(load_json=lambda p: json.load(open(p)))
    a, _ = ChannelCache.load_memmap(reader, Path(v1_path(sid, sig)))
    # as stored: the 1200-epoch grid, no zero extension (cardioresp-experts trained and scored
    # at most 1200 epochs per night: reference MESA n_epochs 202871)
    return np.asarray(a).astype(np.float32)[: min(L, GRID)].astype(np.float16)


def night(args):
    """All arm inputs of one night (float16) + labels + window epochs."""
    from physioex.data.cache_v2.adapters import wav2sleep_input
    from physioex.data.cache_v2.writer import flat_check
    from physioex.data.cleaning.cardioresp import cardioresp_clean_outputs, robust_scale, zero_outside
    from physioex.train.replication import iter_nights

    sid, full = args
    ds = _DS
    spec = ds._spec_for(sid)
    rec = {"sid": sid}
    if not full:  # repro only: labels and the cache arm
        ((_, _sig, y, _),) = list(iter_nights(ds, [sid]))
        rec["y"] = y.astype(np.int8)
        rec["arms"] = {s: {"cache": _cache_arm(sid, s, len(y))} for s in SIGNALS if v1_path(sid, s)}
        return rec
    ((_, sig, y, _),) = list(iter_nights(ds, [sid]))
    L = len(y)
    rec["y"] = y.astype(np.int8)
    arms = {s: {"cache": _cache_arm(sid, s, L)} for s in SIGNALS if v1_path(sid, s)}
    rec["arms"] = arms
    window = ds._night_window(spec)
    if window is None:
        rec["absent"] = {s: "no_window" for s in SIGNALS}
        return rec
    raw_labels = np.asarray(ds._load_or_compute_labels(spec))
    clean = cardioresp_clean_outputs(ds, spec, [f"{x}_clean" for x in SIGNALS])
    rec["absent"] = {}
    for k in SIGNALS:
        cs = clean.get(k)
        why = "not_resolved" if cs is None else cs.absent
        if why is None:
            f0 = int(math.floor(window[0] / 30.0))
            why = flat_check(cs.unscaled, cs.fs, f0, max(0, int(math.ceil(window[1] / 30.0)) - f0))
        if why:
            rec["absent"][k] = why
            clean.pop(k, None)
    resolved = dict(zip(ds.channels, ds._resolved[sid]))
    for s in SIGNALS:
        if s not in clean or resolved.get(s) is None:
            continue
        raw, fs = ds._read_subject_channel(spec, resolved[s])
        raw = np.nan_to_num(np.asarray(raw, dtype=np.float64))
        fs = float(fs)
        n_sig = int(len(raw) // int(round(30 * fs)))
        first = int(math.floor(window[0] / 30.0))
        end = min(int(math.ceil(window[1] / 30.0)), n_sig, len(raw_labels))
        first = max(0, min(first, end))
        rec.setdefault("win", {})[s] = (first, end)
        a, b = int(round(first * 30 * fs)), int(round(end * 30 * fs))

        def ad(x):
            return wav2sleep_input(np.asarray(x)[a:b], fs, s).astype(np.float16)

        filt = clean[s].unscaled  # cleaned, window-zeroed, physical scale (RobustScale is scale-free)
        nofilt = zero_outside(raw, fs, window)
        A = {
            "preset": sig[s][:GRID].astype(np.float16),
            "win_raw": ad(raw),
            "win_filt": ad(filt),
        }
        A["win_hook"] = ad(clean[s].data.astype(np.float16))  # real v2 path, default clip

        def rec_grid(x):  # diagnostic: window at its recording offset (zeros before), grid from sample 0
            v = np.array(np.asarray(x, dtype=np.float32)[:b], copy=True)
            v[:a] = 0.0
            return wav2sleep_input(v, fs, s).astype(np.float16)

        A["rec_raw"] = rec_grid(raw)
        hook = clean[s].data.astype(np.float16).astype(np.float32)
        A["rec_hook"] = rec_grid(hook)
        for c in CLIPS:
            A[f"win_nofilt_c{int(c)}"] = ad(robust_scale(nofilt, c).astype(np.float16))
            A[f"win_full_c{int(c)}"] = ad(robust_scale(filt, c).astype(np.float16))
        arms.setdefault(s, {}).update(A)
    return rec


def predict(model, xs, device, batch: int):
    import torch

    out = []
    for i in range(0, len(xs), batch):
        chunk = xs[i : i + batch]
        n_max = max(len(x) for x in chunk)
        t = torch.zeros(len(chunk), n_max, chunk[0].shape[1])
        for k, x in enumerate(chunk):
            t[k, : len(x)] = torch.from_numpy(np.asarray(x, dtype=np.float32))
        em = torch.zeros(len(chunk), n_max, dtype=torch.bool)
        for k, x in enumerate(chunk):
            em[k, : len(x)] = True
        # the experts were trained and tested inside padding_mask (padding-invariant instance norm)
        from cardioresp_experts.models.padmask import padding_mask

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"), padding_mask(em.to(device)):
            p = model(t.to(device)).float().argmax(-1).cpu().numpy()
        out += [p[k, : len(x)] for k, x in enumerate(chunk)]
    return out


def kappa(trues, preds):
    from physioex.train.replication import evaluate

    ev = evaluate(trues, preds, 4)
    return {k: ev[k] for k in ("median_record_kappa", "pooled_kappa", "n_records", "n_epochs")}


def load_model(path, device):
    import torch
    from cardioresp_experts.train_single import build_model

    st = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(st["config"]["model"], st["signal"])
    m.load_state_dict(st["model"])
    return m.to(device).eval(), st


def main(argv=None) -> int:
    global _DS
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-ecg", required=True)
    ap.add_argument("--ckpt-ppg", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--repro", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    from physioex.train.replication import has_scoring_issues

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    _DS = ds = build()
    present = {s.subject_id for s in ds._subjects}
    test = [s for s in ds.get_splits(split="wav2sleep")[2] if s in present]
    test = [s for s in test if not has_scoring_issues(ds, s)]
    hm = {s: dict(zip(ds.channels, [rc is not None for rc in ds._resolved[s]])) for s in test}
    elig = {g: [s for s in test if hm[s][g] and v1_path(s, g)] for g in SIGNALS}
    gate = [s for s in test if all(hm[s][g] and v1_path(s, g) for g in SIGNALS)][: args.n]
    print(f"mesa test {len(test)} | eligible ECG {len(elig['ECG'])} PPG {len(elig['PPG'])} | gate {len(gate)} "
          f"({time.time() - t0:.0f} s)", flush=True)

    jobs = [(s, True) for s in gate]
    if args.repro:
        extra = sorted((set(elig["ECG"]) | set(elig["PPG"])) - set(gate))
        jobs += [(s, False) for s in extra]
    with mp.get_context("fork").Pool(args.workers) as pool:
        recs = {r["sid"]: r for r in pool.imap_unordered(night, jobs, chunksize=1)}
    print(f"inputs ready ({time.time() - t0:.0f} s)", flush=True)
    if device.type == "cpu":
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))

    ckpt = {"ECG": args.ckpt_ecg, "PPG": args.ckpt_ppg}
    res = {"checkpoints": ckpt, "gate_nights": len(gate), "repro": {}, "gate": {}, "absent": {}}
    for s in SIGNALS:
        model, st = load_model(ckpt[s], device)
        bn = int(st["config"]["train"]["batch_nights"])
        if args.repro:
            ids = [i for i in elig[s] if s in recs[i]["arms"]]
            p = predict(model, [recs[i]["arms"][s]["cache"] for i in ids], device, bn)
            res["repro"][s] = kappa([recs[i]["y"][:GRID].astype(np.int64) for i in ids], p)
            print(f"REPRO {s} cache all-epochs batch {bn}: {res['repro'][s]}", flush=True)
            p1 = predict(model, [recs[i]["arms"][s]["cache"] for i in ids], device, 1)
            res["repro"][s + "_batch1"] = kappa([recs[i]["y"][:GRID].astype(np.int64) for i in ids], p1)
            print(f"REPRO {s} cache all-epochs batch 1: {res['repro'][s + '_batch1']}", flush=True)
        ids = [i for i in gate if "win_raw" in recs[i]["arms"].get(s, {})]
        res["absent"][s] = {i: recs[i]["absent"][s] for i in gate if s in recs[i].get("absent", {})}
        arms = list(recs[ids[0]]["arms"][s])
        y_all, y_common, preds = {}, {}, {}
        for arm in arms:
            preds[arm] = predict(model, [recs[i]["arms"][s][arm] for i in ids], device, 1)
        for i, pa in zip(ids, preds["cache"]):
            y = recs[i]["y"].astype(np.int64)
            first, end = recs[i]["win"][s]
            e = np.arange(len(y))
            common = (e >= first) & (e < end) & (e < GRID) & (e - first < GRID)
            y_all[i] = y
            y_common[i] = np.where(common, y, -1)
        out = {"cache_all_epochs": kappa([y_all[i][:GRID] for i in ids], preds["cache"])}
        dump = {}
        for arm in arms:
            mapped = []
            for i, p in zip(ids, preds[arm]):
                L = len(recs[i]["y"])
                if arm.startswith("win_"):
                    first, end = recs[i]["win"][s]
                    q = np.full(L, -1, np.int64)
                    n = min(end - first, GRID, L - first)
                    q[first : first + n] = p[:n]
                else:
                    q = np.full(L, -1, np.int64)
                    q[: min(L, len(p))] = p[:L]
                mapped.append(q)
            dump[arm] = np.concatenate(mapped).astype(np.int8)
            out[arm] = kappa([y_common[i] for i in ids], mapped)
        base = out["cache"]["median_record_kappa"]
        for arm in arms:
            out[arm]["delta_median_vs_cache"] = out[arm]["median_record_kappa"] - base
            out[arm]["delta_pooled_vs_cache"] = out[arm]["pooled_kappa"] - out["cache"]["pooled_kappa"]
        res["gate"][s] = out
        np.savez_compressed(
            args.out.replace(".json", f"_{s}_preds.npz"),
            y_common=np.concatenate([y_common[i] for i in ids]).astype(np.int8),
            night=np.concatenate([np.full(len(y_common[i]), k, np.int32) for k, i in enumerate(ids)]),
            ids=np.array(ids),
            **dump,
        )
        for arm, v in out.items():
            print(f"GATE {s} {arm:16s} median {v['median_record_kappa']:.4f} pooled {v['pooled_kappa']:.4f} "
                  f"n={v['n_records']} ep={v['n_epochs']} "
                  f"d_med={v.get('delta_median_vs_cache', float('nan')):+.4f} "
                  f"d_pool={v.get('delta_pooled_vs_cache', float('nan')):+.4f}", flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    raise SystemExit(main())
