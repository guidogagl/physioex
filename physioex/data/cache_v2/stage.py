"""Parts and finalize of a staged cache v2 write.

    python -m physioex.data.cache_v2.convert --dataset mesa --with-cardioresp --parts 8   # or build
    python -m physioex.data.cache_v2.stage work --root <v2>/<dataset>/<profile> --part K --workers N
    python -m physioex.data.cache_v2.stage finalize --root <v2>/<dataset>/<profile>
    python -m physioex.data.cache_v2.stage status --root <v2>/<dataset>/<profile>

``convert``/``build --parts N`` plan the whole dataset once (subject order, splits, offsets) and
preallocate the shards; each ``work`` part writes a contiguous slice of the subjects into its own
rows, so parts can run as separate jobs on different hosts at the same time. ``finalize`` needs
every part and writes labels, events, index and MANIFEST: the profile is the one a single
``write_dataset`` call writes. v1 is read under ``readonly_v1_cache`` in every stage.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m physioex.data.cache_v2.stage")
    ap.add_argument("action", choices=["work", "finalize", "status"])
    ap.add_argument(
        "--root", required=True, help="profile folder <v2>/<dataset>/<profile>"
    )
    ap.add_argument("--part", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument(
        "--start-method", default="forkserver", choices=["forkserver", "spawn", "fork"]
    )
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    from physioex.data.cache_v2.writer import (
        STAGE_DIR,
        _stage_state,
        finalize_dataset,
        part_tasks,
        readonly_v1_cache,
        work_dataset,
    )

    root = Path(args.root)
    if args.action == "status":
        st = _stage_state(root)
        d = root / STAGE_DIR
        done = [
            k for k in range(st["n_parts"]) if (d / f"results_{k:04d}.pkl").exists()
        ]
        print(
            json.dumps(
                {
                    "root": str(root),
                    "n_parts": st["n_parts"],
                    "subjects": len(st["tasks"]),
                    "parts_done": done,
                    "part_sizes": [
                        len(part_tasks(st["tasks"], k, st["n_parts"]))
                        for k in range(st["n_parts"])
                    ],
                }
            )
        )
        return 0
    if args.action == "work":
        if args.part is None:
            ap.error("work needs --part")
        with readonly_v1_cache():
            n = work_dataset(root, args.part, args.workers, args.start_method)
        print(json.dumps({"root": str(root), "part": args.part, "subjects": n}))
        return 0
    meta_p = root / STAGE_DIR / "convert_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else None
    with readonly_v1_cache():
        out = finalize_dataset(root)
    res = {"out": str(out)}
    if meta is not None:
        from physioex.data.cache_v2.convert import write_report

        rep = write_report(out, meta)
        res.update(
            {
                k: rep[k]
                for k in (
                    "n_converted",
                    "n_rebuild_needed",
                    "n_failed",
                    "n_files",
                    "bytes",
                )
            }
        )
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
