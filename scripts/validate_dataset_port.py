"""Check that a newly ported dataset reads correctly, with a pretrained SeqSleepNet as the probe.

The model (``seqsleepnet-phan``, trained on MASS only, one EEG channel, L=20) is applied zero-shot to
every night of each unit, with the sliding-window voting of ``Trainer.voting_evaluate``.  A port that
reads the wrong channel, shifts the labels or maps the stages wrongly shows up as a collapsed class, a
lag-scan peak away from 0, or a kappa far below the other NSRR units under the same model.

Units are names of ``physioex.data.cache_v2.profiles.eeg_multi_channels.DATASET_CONFIGS``.

    # fill the EEG cache of the new units on CPU (shard k of n, idempotent)
    python scripts/validate_dataset_port.py fill --units cfs abc_baseline --shard 0/16
    # evaluate (GPU); "unit:N" keeps the first N nights (sorted ids), "unit@test" the fold-0 test split
    python scripts/validate_dataset_port.py eval --units cfs abc_baseline ccshs shhs_v1:100 mass_ss03@test \\
        --out OUT --gpu_id 0

``eval`` writes OUT/metrics_<unit>.json, OUT/per_night.csv, OUT/lag_scan.csv, OUT/preds_<unit>.npz and
prints a summary table.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

CHANNELS = ["EEG"]
PIPELINE = "seqsleepnet"
SEQ_LEN = 20
MODEL_NAME = "seqsleepnet-phan"
STAGES = ["W", "N1", "N2", "N3", "REM"]
LAGS = range(-2, 3)


def parse_unit(spec: str):
    """'cfs' -> (cfs, None, all); 'shhs_v1:100' -> first 100; 'mass_ss03@test' -> fold-0 test."""
    split = "all"
    if "@" in spec:
        spec, split = spec.split("@", 1)
    limit = None
    if ":" in spec:
        spec, n = spec.split(":", 1)
        limit = int(n)
    return spec, limit, split


def channel_request(eeg):
    """``None`` -> the dataset's EEG preference; ``"C4,M1"`` -> that differential pair; ``"C4"`` -> that channel."""
    if not eeg:
        return CHANNELS
    parts = tuple(x.strip() for x in eeg.split(","))
    pref = parts if len(parts) == 2 else parts[0]
    return [{"modality": "EEG", "preference": [pref]}]


def make_dataset(unit: str, eeg=None, keep_excluded=False):
    from physioex.data.cache_v2.profiles.eeg_multi_channels import get_dataset_config

    cfg = get_dataset_config(unit)
    cls = getattr(importlib.import_module(cfg.module_path), cfg.class_name)
    kw = dict(cfg.extra_kwargs)
    if keep_excluded:
        kw["exclude_subjects"] = []
    return cls(
        channels=channel_request(eeg), pipelines=PIPELINE, sequence_length=SEQ_LEN, **kw
    )


def subject_ids(ds, limit, split):
    if split == "test":
        _, _, test = ds.split(fold=0)
        ids = [sid for _, sid in test]
    elif split == "all":
        ids = sorted(ds.get_subjects())
    else:
        raise ValueError(f"unknown split {split!r}")
    return ids[:limit] if limit else ids


class _RecordingLoader(DataLoader):
    """DataLoader that remembers the subject order and night lengths it served."""

    def __init__(self, *a, ids=None, **kw):
        super().__init__(*a, **kw)
        self.ids = ids
        self.lengths = []

    def __iter__(self):
        for batch in super().__iter__():
            self.lengths.append(int(batch["labels"].shape[1]))
            yield batch


def eval_loader(ds, ids):
    from physioex.data.collate import dict_collate_fn
    from physioex.train.trainer import _BasePhysioEvalDataset

    return _RecordingLoader(
        _BasePhysioEvalDataset(ds, ids),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=dict_collate_fn,
        ids=ids,
    )


def kappa(y, p, k=5):
    m = y >= 0
    y, p = y[m], p[m]
    if y.size == 0:
        return float("nan")
    cm = np.zeros((k, k))
    np.add.at(cm, (y, p), 1)
    n = cm.sum()
    po = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n**2
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def cmd_fill(a):
    k, n = (int(x) for x in a.shard.split("/"))
    for spec in a.units:
        unit, limit, split = parse_unit(spec)
        ds = make_dataset(unit, a.eeg, a.keep_excluded)
        ids = subject_ids(ds, limit, split)
        mine = ids[k::n]
        loader = eval_loader(ds, mine)
        t0 = time.time()
        for i, _ in enumerate(
            loader.dataset
        ):  # one full night per item: reads (and caches) every epoch
            print(
                f"fill {unit} {k}/{n} {i + 1}/{len(mine)} {mine[i]} {time.time() - t0:.0f}s",
                flush=True,
            )
    print("DONE fill", flush=True)


def cmd_eval(a):
    from physioex.models import load_from_pretrained
    from physioex.train.trainer import Trainer

    from physioex.train.metrics import (
        accuracy_score,
        cohen_kappa_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        support_score,
    )

    DEFAULT_METRICS = dict(
        accuracy=accuracy_score,
        f1_score=f1_score,
        precision=precision_score,
        recall=recall_score,
        cohen_kappa=cohen_kappa_score,
        confusion_matrix=confusion_matrix,
        support=support_score,
    )
    os.makedirs(a.out, exist_ok=True)
    model = load_from_pretrained(MODEL_NAME)
    captured = {}

    def capture(preds, targets, ignore_index=-1):
        captured["p"] = preds.argmax(-1).numpy()
        captured["y"] = targets.numpy()
        return 0.0

    per_night_rows, lag_rows, summary = [], [], []
    for spec in a.units:
        unit, limit, split = parse_unit(spec)
        ds = make_dataset(unit, a.eeg, a.keep_excluded)
        ids = subject_ids(ds, limit, split)
        loader = eval_loader(ds, ids)
        unit = unit + a.tag
        t0 = time.time()
        captured.clear()
        res = Trainer.voting_evaluate(
            model=model,
            dataset=loader,
            L=SEQ_LEN,
            gpu_id=a.gpu_id,
            per_subject=True,
            metrics={**DEFAULT_METRICS, "capture": capture},
        )
        p_all, y_all = captured.get("p"), captured.get("y")
        if p_all is None:
            raise RuntimeError("no predictions captured")
        lengths = loader.lengths
        if sum(lengths) != len(y_all):
            raise RuntimeError(
                f"{unit}: lengths {sum(lengths)} != predictions {len(y_all)} (a night was skipped)"
            )
        np.savez_compressed(
            f"{a.out}/preds_{unit}.npz",
            p=p_all,
            y=y_all,
            lengths=np.array(lengths),
            ids=np.array(ids),
        )
        off = np.cumsum([0] + lengths)
        night_k = []
        for i, sid in enumerate(ids):
            y, p = y_all[off[i] : off[i + 1]], p_all[off[i] : off[i + 1]]
            kk = kappa(y, p)
            night_k.append(kk)
            per_night_rows.append(
                dict(
                    unit=unit,
                    subject=sid,
                    n_epochs=len(y),
                    frac_unscored=float((y < 0).mean()),
                    kappa=kk,
                    acc=float((y[y >= 0] == p[y >= 0]).mean())
                    if (y >= 0).any()
                    else float("nan"),
                )
            )
        for lag in LAGS:
            ks = []
            for i in range(len(ids)):
                y, p = y_all[off[i] : off[i + 1]], p_all[off[i] : off[i + 1]]
                if lag > 0:
                    y, p = y[lag:], p[:-lag]
                elif lag < 0:
                    y, p = y[:lag], p[-lag:]
                ks.append(kappa(y, p))
            lag_rows.append(
                dict(unit=unit, lag=lag, mean_night_kappa=float(np.nanmean(ks)))
            )
        m = y_all >= 0
        cm = np.zeros((5, 5), dtype=int)
        np.add.at(cm, (y_all[m], p_all[m]), 1)
        support = cm.sum(1)
        recall = np.where(support > 0, np.diag(cm) / np.maximum(support, 1), np.nan)
        agg = res.get("aggregated", {})
        out = dict(
            unit=unit,
            split=split,
            n_nights=len(ids),
            n_epochs=int(m.sum()),
            kappa=kappa(y_all, p_all),
            accuracy=float((y_all[m] == p_all[m]).mean()),
            trainer_metrics={
                k: (v.tolist() if isinstance(v, torch.Tensor) else v)
                for k, v in res.items()
                if k not in ("aggregated", "capture")
            },
            aggregated=agg,
            confusion_matrix=cm.tolist(),
            support=dict(zip(STAGES, support.tolist())),
            recall=dict(zip(STAGES, [float(x) for x in recall])),
            nights_kappa_below_0_2=int(np.sum(np.array(night_k) < 0.2)),
            seconds=round(time.time() - t0),
        )
        with open(f"{a.out}/metrics_{unit}.json", "w") as f:
            json.dump(out, f, indent=1, default=str)
        best_lag = max(
            (r for r in lag_rows if r["unit"] == unit),
            key=lambda r: r["mean_night_kappa"],
        )["lag"]
        summary.append(
            (
                unit,
                len(ids),
                out["kappa"],
                out["accuracy"],
                float(np.nanmedian(night_k)),
                out["nights_kappa_below_0_2"],
                best_lag,
                min(out["recall"].values()),
            )
        )
        print(
            f"[{unit}] nights={len(ids)} kappa={out['kappa']:.3f} acc={out['accuracy']:.3f} "
            f"best_lag={best_lag} min_recall={min(out['recall'].values()):.2f}",
            flush=True,
        )
    for name, rows in (("per_night.csv", per_night_rows), ("lag_scan.csv", lag_rows)):
        with open(f"{a.out}/{name}", "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(
        f"\n{'unit':16s} {'nights':>6s} {'kappa':>6s} {'acc':>6s} {'med_k':>6s} {'k<0.2':>5s} {'lag*':>4s} {'minrec':>6s}"
    )
    for u, n, k, acc, mk, low, lag, mr in summary:
        print(
            f"{u:16s} {n:6d} {k:6.3f} {acc:6.3f} {mk:6.3f} {low:5d} {lag:4d} {mr:6.2f}"
        )
    print("DONE eval", flush=True)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fill")
    f.add_argument("--units", nargs="+", required=True)
    f.add_argument("--shard", default="0/1")
    e = sub.add_parser("eval")
    e.add_argument("--units", nargs="+", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--gpu_id", type=int, default=None)
    e.add_argument("--tag", default="", help="suffix for the output unit names")
    for p_ in (f, e):
        p_.add_argument(
            "--eeg", default=None, help='EEG override: "C4,M1" (pair) or "C4" (channel)'
        )
        p_.add_argument(
            "--keep-excluded",
            action="store_true",
            help="exclude_subjects=[] (default exclusions kept in)",
        )
    a = ap.parse_args()
    return cmd_fill(a) if a.cmd == "fill" else cmd_eval(a)


if __name__ == "__main__":
    sys.exit(main())
