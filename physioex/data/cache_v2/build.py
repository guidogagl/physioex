"""Build a cache v2 profile from a dataset.

    python -m physioex.data.cache_v2.build --dataset hmc [--profile clean] [--out ROOT] [--workers N]
        [--with-cardioresp]
    python -m physioex.data.cache_v2.build --dataset dcsm --profile eeg_multi [--dry-run]

``--profile eeg_multi`` stores every EEG derivation of the ``eeg_multi`` table at native rate
(capped at 256 Hz), with the subjects, windows, labels and splits of the dataset's ``clean``
profile, which must exist (``profiles/eeg_multi.py``). ``--dry-run`` plans and prints the size
estimate (nights x channels x fs x seconds x 2 bytes) without writing.

physioex has no ``physioex`` console script (only ``train``/``finetune``/``test_model``), so this module
entry stands in for ``physioex cache build --v2``. The dataset is read through its v1 cache when one
exists (headers, labels, clean nights), but nothing is ever written there (``readonly_v1_cache``).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m physioex.data.cache_v2.build",
        description=__doc__.split("\n\n")[0],
    )
    ap.add_argument(
        "--dataset",
        required=True,
        help="registry name (physioex.data.datasets.REGISTRY)",
    )
    ap.add_argument(
        "--profile",
        default="clean",
        choices=["clean", "eeg_multi"],
        help="'clean' (default) or 'eeg_multi' (every EEG derivation, needs the clean profile)",
    )
    ap.add_argument(
        "--eeg-multi-config",
        default=None,
        help="eeg_multi table entry (default: --dataset), e.g. mass_ss02",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="plan only: print the size estimate and exit without writing",
    )
    ap.add_argument(
        "--out", default=None, help="v2 root (default $PHYSIOEX_CACHE_DIR/v2)"
    )
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument(
        "--root",
        default=None,
        help="raw dataset folder (default: the dataset's own, $PHYSIOEX_DATA/<DATASET_SUBDIR>)",
    )
    ap.add_argument(
        "--cache-dir",
        default=None,
        help="v1 cache root read (default $PHYSIOEX_CACHE_DIR)",
    )
    ap.add_argument(
        "--no-v1-cache",
        action="store_true",
        help="do not read the v1 cache at all (recompute from raw)",
    )
    ap.add_argument(
        "--channels",
        default=None,
        help="comma-separated stored names (default: the 6 NightCleaner channels)",
    )
    ap.add_argument(
        "--with-cardioresp",
        action="store_true",
        help="also store ECG / PPG / THX / ABD (T3 recipe from the raw), as convert --with-cardioresp",
    )
    ap.add_argument(
        "--dataset-kwargs", default="{}", help="JSON kwargs for the dataset constructor"
    )
    ap.add_argument(
        "--append",
        action="store_true",
        help="add subjects missing from an existing profile",
    )
    ap.add_argument("--max-gb", type=float, default=None)
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--min-free-gb", type=float, default=0.0)
    ap.add_argument(
        "--parts",
        type=int,
        default=None,
        help="staged write: plan + preallocate only, then `stage work --part k` for k < N and `stage finalize`",
    )
    ap.add_argument(
        "--limit-subjects", type=int, default=None, help="first N subjects only (tests)"
    )
    ap.add_argument(
        "--subjects", default=None, help="comma-separated subject ids only (tests)"
    )
    ap.add_argument(
        "--start-method", default="forkserver", choices=["forkserver", "spawn", "fork"]
    )
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    from physioex.data.cache_v2.layout import (
        CARDIORESP_CHANNELS,
        CHANNEL_TO_REQUEST,
        NIGHT_CLEANER_CHANNELS,
    )
    from physioex.data.cache_v2.writer import (
        Limits,
        plan_dataset,
        prepare_dataset,
        readonly_v1_cache,
        write_dataset,
    )
    from physioex.data.datasets import get_dataset
    from physioex.data.steps.normalize import clean_pipelines

    names = args.channels.split(",") if args.channels else list(NIGHT_CLEANER_CHANNELS)
    requests = [CHANNEL_TO_REQUEST[c] for c in names]
    # the dataset is built with the brain requests only; cardio requests go to the plan, whose
    # DatasetSource computes them with the T3 hook (``cardioresp_clean_outputs``)
    ds_requests = [
        r for r in requests if r[: -len("_clean")] not in CARDIORESP_CHANNELS
    ]
    if args.with_cardioresp:
        requests += [
            CHANNEL_TO_REQUEST[c]
            for c in CARDIORESP_CHANNELS
            if CHANNEL_TO_REQUEST[c] not in requests
        ]
    root = args.root
    t0 = time.time()
    if args.profile == "eeg_multi":
        return _eeg_multi(args, t0)
    with readonly_v1_cache():
        cls = get_dataset(args.dataset)
        keep = set(args.subjects.split(",")) if args.subjects else None
        orig = cls.__dict__.get("_list_subjects")
        if args.limit_subjects or keep:
            # class-level patch during construction only: the instance keeps an importable class
            # (forkserver workers unpickle it by reference)
            base_list = cls._list_subjects

            def _list(self):
                subs = base_list(self)
                if keep:
                    subs = [s for s in subs if s.subject_id in keep]
                return subs[: args.limit_subjects] if args.limit_subjects else subs

            cls._list_subjects = _list
        ds = cls(
            root=root,
            channels=ds_requests,
            pipelines={r: p for r, p in clean_pipelines().items() if r in ds_requests},
            sequence_length=1,
            cache_dir=args.cache_dir,
            cache_enabled=not args.no_v1_cache,
            **json.loads(args.dataset_kwargs),
        )
        if args.limit_subjects or keep:
            if orig is None:
                del cls._list_subjects
            else:
                cls._list_subjects = orig
        t1 = time.time()
        plan = plan_dataset(ds, profile=args.profile, channels=requests)
        t2 = time.time()
        if args.dry_run:
            from physioex.data.cache_v2.profiles.eeg_multi import size_report

            print(json.dumps(size_report(plan)))
            return 0
        limits = Limits(
            max_bytes=int(args.max_gb * 1e9) if args.max_gb else None,
            max_files=args.max_files,
            min_free_bytes=int(args.min_free_gb * 1e9),
        )
        if args.parts:
            out = prepare_dataset(
                plan, args.out, limits=limits, append=args.append, n_parts=args.parts
            )
        else:
            out = write_dataset(
                plan,
                args.out,
                n_workers=args.workers,
                limits=limits,
                append=args.append,
                start_method=args.start_method,
            )
    t3 = time.time()
    n_ex = sum(1 for s in plan.subjects if s.excluded)
    print(
        json.dumps(
            {
                "out": str(out),
                "subjects": len(plan.subjects),
                "excluded_in_plan": n_ex,
                "estimate_gb": round(plan.estimate_bytes() / 1e9, 3),
                "t_dataset_s": round(t1 - t0, 1),
                "t_plan_s": round(t2 - t1, 1),
                "t_write_s": round(t3 - t2, 1),
            }
        )
    )
    return 0


def _eeg_multi(args, t0: float) -> int:
    """``--profile eeg_multi``: plan from the clean profile, then write (or print the estimate)."""
    from physioex.data.cache_v2.profiles.eeg_multi import (
        build_dataset_for,
        plan_eeg_multi,
        size_report,
    )
    from physioex.data.cache_v2.profiles.eeg_multi_channels import get_dataset_config
    from physioex.data.cache_v2.writer import (
        Limits,
        prepare_dataset,
        readonly_v1_cache,
        write_dataset,
    )

    name = args.eeg_multi_config or args.dataset
    config = get_dataset_config(name)
    mod = __import__(config.module_path, fromlist=[config.class_name])
    cls = getattr(mod, config.class_name)
    keep = set(args.subjects.split(",")) if args.subjects else None
    with readonly_v1_cache():
        orig = cls.__dict__.get("_list_subjects")
        if args.limit_subjects or keep:
            base_list = cls._list_subjects

            def _list(self):
                subs = base_list(self)
                if keep:
                    subs = [s for s in subs if s.subject_id in keep]
                return subs[: args.limit_subjects] if args.limit_subjects else subs

            cls._list_subjects = _list
        try:
            kw = dict(json.loads(args.dataset_kwargs))
            if args.root is not None:
                kw["root"] = args.root
            ds, cmap = build_dataset_for(
                name,
                cache_dir=args.cache_dir,
                cache_enabled=not args.no_v1_cache,
                **kw,
            )
        finally:
            if args.limit_subjects or keep:
                if orig is None:
                    del cls._list_subjects
                else:
                    cls._list_subjects = orig
        t1 = time.time()
        plan = plan_eeg_multi(ds, cmap, v2_root=args.out)
        t2 = time.time()
        report = size_report(plan)
        if args.dry_run:
            print(json.dumps(report))
            return 0
        limits = Limits(
            max_bytes=int(args.max_gb * 1e9) if args.max_gb else None,
            max_files=args.max_files,
            min_free_bytes=int(args.min_free_gb * 1e9),
        )
        if args.parts:
            out = prepare_dataset(
                plan, args.out, limits=limits, append=args.append, n_parts=args.parts
            )
        else:
            out = write_dataset(
                plan,
                args.out,
                n_workers=args.workers,
                limits=limits,
                append=args.append,
                start_method=args.start_method,
            )
    t3 = time.time()
    report.update(
        out=str(out),
        t_dataset_s=round(t1 - t0, 1),
        t_plan_s=round(t2 - t1, 1),
        t_write_s=round(t3 - t2, 1),
    )
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    # run the importable module, not ``__main__``: classes pickled by a staged write (``--parts``)
    # must resolve by their package path in the ``stage`` processes
    from physioex.data.cache_v2.build import main as _main

    sys.exit(_main())
