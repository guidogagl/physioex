"""Build a cache v2 profile from a dataset.

    python -m physioex.data.cache_v2.build --dataset hmc [--profile clean] [--out ROOT] [--workers N]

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
        choices=["clean"],
        help="only 'clean' from the CLI",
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
        "--limit-subjects", type=int, default=None, help="first N subjects only (tests)"
    )
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    from physioex.data.cache_v2.layout import CHANNEL_TO_REQUEST, NIGHT_CLEANER_CHANNELS
    from physioex.data.cache_v2.writer import (
        Limits,
        plan_dataset,
        readonly_v1_cache,
        write_dataset,
    )
    from physioex.data.datasets import get_dataset
    from physioex.data.steps.normalize import clean_pipelines

    names = args.channels.split(",") if args.channels else list(NIGHT_CLEANER_CHANNELS)
    requests = [CHANNEL_TO_REQUEST[c] for c in names]
    root = args.root
    t0 = time.time()
    with readonly_v1_cache():
        cls = get_dataset(args.dataset)
        if args.limit_subjects:
            orig = cls._list_subjects

            class _Limited(cls):  # type: ignore[misc, valid-type]
                def _list_subjects(self):
                    return orig(self)[: args.limit_subjects]

            _Limited.__name__ = cls.__name__
            cls = _Limited
        ds = cls(
            root=root,
            channels=requests,
            pipelines={r: p for r, p in clean_pipelines().items() if r in requests},
            sequence_length=1,
            cache_dir=args.cache_dir,
            cache_enabled=not args.no_v1_cache,
            **json.loads(args.dataset_kwargs),
        )
        t1 = time.time()
        plan = plan_dataset(ds, profile=args.profile, channels=requests)
        t2 = time.time()
        limits = Limits(
            max_bytes=int(args.max_gb * 1e9) if args.max_gb else None,
            max_files=args.max_files,
            min_free_bytes=int(args.min_free_gb * 1e9),
        )
        out = write_dataset(
            plan, args.out, n_workers=args.workers, limits=limits, append=args.append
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


if __name__ == "__main__":
    sys.exit(main())
