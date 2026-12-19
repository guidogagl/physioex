"""T6 check of a converted v2 profile against the v1 clean cache (independent of ``convert.py``).

    python scripts/cache_v2/t6_verify.py --v2 <out>/<ds>/clean --v1 <cache>/v1/<ds> --dataset <name>
        [--manifest cache_v1__<ds>.tsv] [--tag TAG]

For every kept subject and every stored channel: the v2 rows equal ``v1 signal.npy[lo:lo+n]`` as uint16
views; ``window_s`` equals the stored NIGHT ``diagnostics.window_s``; the epoch range follows §5.1; the
channel set equals the v1 ``702cb909`` channels present; the shard fs equals the v1 ``fs_out``. Labels are
compared with the dataset's current labels sliced to the window (v1 cache read-only). With ``--manifest``
also the v1 size and file count of the same nights. Prints one JSON line.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import time
from pathlib import Path

import numpy as np

PIPE = "702cb90947921189"
CLIP = 20.0  # RobustScale(clip=20) of pipe 702cb909
CHS = ("EEG", "EOG", "EMG", "EMG_ENV", "LEG_L", "LEG_R")
RESOLVED = {
    "eeg": ("EEG",),
    "eog": ("EOG",),
    "chin": ("EMG", "EMG_ENV"),
    "leg_l": ("LEG_L",),
    "leg_r": ("LEG_R",),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", required=True)
    ap.add_argument(
        "--v1", required=True, help="v1 dataset folder (cache/v1/<cache_name>)"
    )
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no-labels", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    v2, v1 = Path(a.v2), Path(a.v1)
    idx = json.loads((v2 / "index.json").read_text())
    tag = a.tag or idx["provenance"]["cleaner_spec"].split(":")[1]
    kept = [s for s in idx["subjects"] if s.get("excluded") is None]
    lab_v2 = np.load(v2 / "labels.i8.npy", mmap_mode="r")
    shards = {}
    bad = collections.Counter()
    examples = []
    groups = collections.Counter()
    n_chan_nights = 0
    n_window_checked = 0
    n_inside_saturated = 0
    n_epochs_total = 0

    def fail(kind, sid, msg=""):
        bad[kind] += 1
        if len(examples) < 20:
            examples.append(f"{kind}:{sid}:{msg}")

    ds = None
    if not a.no_labels:
        from physioex.data.cache_v2.writer import readonly_v1_cache
        from physioex.data.datasets import get_dataset

        ro = readonly_v1_cache()
        ro.__enter__()
        cls = get_dataset(a.dataset)
        keep = {s["id"] for s in kept}
        orig = cls._list_subjects

        class _Sub(cls):  # type: ignore[misc, valid-type]
            def _list_subjects(self):
                return [s for s in orig(self) if s.subject_id in keep]

        _Sub.__name__ = cls.__name__
        ds = _Sub(
            channels=["EEG_clean"],
            sequence_length=1,
            cache_enabled=True,
            cache_dir=str(v1.parent.parent),
        )
        specs = {s.subject_id: s for s in ds._subjects}

    for s in kept:
        sid = s["id"]
        sd = v1 / "signals" / sid
        nm = json.loads(
            (sd / f"NIGHT_{tag}" / "night" / "signal.meta.json").read_text()
        )
        w = nm["diagnostics"]["window_s"]
        win = s["window"]
        lo, n = int(win["rec_first_epoch"]), int(win["n_epochs"])
        n_epochs_total += n
        if [float(x) for x in w] != [float(x) for x in win["window_s"]]:
            fail("window_s", sid, f"{w} vs {win['window_s']}")
        if lo != max(0, math.floor(float(w[0]) / 30.0)):
            fail("rec_first", sid)
        v1_chs = {}
        for ch in CHS:
            mp = sd / f"{ch}_clean_{tag}" / PIPE / "signal.meta.json"
            if mp.exists():
                v1_chs[ch] = json.loads(mp.read_text())
        # channels the cleaner resolved must all be stored
        res = nm["diagnostics"].get("resolved") or {}
        expected = {c for k, lab in res.items() if lab for c in RESOLVED.get(k, ())}
        if not expected <= set(s["channels"]):
            fail("expected_missing", sid, sorted(expected - set(s["channels"])))
        if set(v1_chs) != set(s["channels"]):
            fail("channel_set", sid, f"{sorted(v1_chs)} vs {sorted(s['channels'])}")
        n_sig = min(m["shape"][0] for m in v1_chs.values())
        if ds is not None:
            full = np.asarray(ds._load_or_compute_labels(specs[sid]))
            want_end = min(math.ceil(float(w[1]) / 30.0), n_sig, len(full))
            if lo + n != want_end:
                fail("rec_end", sid, f"{lo + n} vs {want_end}")
            lo_l = int(s["labels"]["offset"])
            if not np.array_equal(
                np.asarray(lab_v2[lo_l : lo_l + n]), full[lo : lo + n].astype(np.int8)
            ):
                fail("labels", sid)
        for ch, ce in s["channels"].items():
            m = v1_chs.get(ch)
            if m is None:
                continue
            fs = float(m.get("fs_out") or m["fs_in"])
            if float(ce["fs"]) != fs:
                fail("fs", sid, f"{ch} {ce['fs']} vs {fs}")
            groups[ce["file"].split(".f16")[0]] += 1
            if ce["file"] not in shards:
                shards[ce["file"]] = np.load(v2 / ce["file"], mmap_mode="r")
            got = shards[ce["file"]][int(ce["offset"]) : int(ce["offset"]) + n]
            ref = np.load(sd / f"{ch}_clean_{tag}" / PIPE / "signal.npy", mmap_mode="r")
            if ref.dtype != np.float16 or got.shape != ref[lo : lo + n].shape:
                fail(
                    "shape_dtype",
                    sid,
                    f"{ch} {ref.dtype} {got.shape} {ref[lo:lo+n].shape}",
                )
                continue
            if not np.array_equal(
                np.asarray(got).view(np.uint16),
                np.asarray(ref[lo : lo + n]).view(np.uint16),
            ):
                fail("bytes", sid, ch)
            n_chan_nights += 1
            # zeroed region of the v1 array = stored window: rows fully outside one value (both
            # sides equal), first/last kept rows not single-valued
            lo_full, hi_full = math.floor(float(w[0]) / 30.0), math.ceil(
                float(w[1]) / 30.0
            )
            vals = set()
            for r in (lo_full - 1, hi_full):
                if 0 <= r < ref.shape[0]:
                    u = np.unique(np.asarray(ref[r]).view(np.uint16))
                    if len(u) != 1:
                        fail(
                            "outside_not_constant",
                            sid,
                            f"{ch} row {r} ({len(u)} values)",
                        )
                    vals.add(int(u[0]))
            if len(vals) > 1:
                fail("outside_values_differ", sid, ch)
            for r in {lo, lo + n - 1}:
                u = np.unique(np.asarray(ref[r]).view(np.uint16))
                if len(u) == 1:
                    val = float(u.astype(np.uint16).view(np.float16)[0])
                    if abs(val) == CLIP and int(u[0]) not in vals:
                        n_inside_saturated += (
                            1  # RobustScale clip saturation, not zero-fill
                        )
                    else:
                        fail("inside_constant", sid, f"{ch} row {r}")
            n_window_checked += 1

    out = {
        "v2": str(v2),
        "n_kept": len(kept),
        "n_excluded": sum(1 for s in idx["subjects"] if s.get("excluded") is not None),
        "n_window_stale": sum(1 for s in kept if s.get("window_stale")),
        "channel_nights_bit_equal_checked": n_chan_nights,
        "epochs_total": n_epochs_total,
        "mismatches": dict(bad),
        "examples": examples,
        "groups": dict(sorted(groups.items())),
        "labels_checked": ds is not None,
        "channel_nights_window_checked": n_window_checked,
        "inside_rows_saturated_at_clip": n_inside_saturated,
        "n_rebuild_entries": sum(
            1
            for s in idx["subjects"]
            if str(s.get("excluded") or "").startswith("rebuild:")
        ),
    }
    files = [p for p in v2.iterdir() if p.is_file()]
    out["v2_files"] = len(files)
    out["v2_bytes"] = sum(p.stat().st_size for p in files)
    if a.manifest:
        ids = {s["id"] for s in kept}
        c = collections.Counter()
        with open(a.manifest) as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) < 3 or p[0] != "f":
                    continue
                parts = p[1].split("/")
                if parts[0] == "signals" and len(parts) > 2 and parts[1] in ids:
                    size = int(p[2])
                    key = (
                        "pipe_702cb"
                        if f"/{PIPE}/" in p[1]
                        else (
                            "clean_night"
                            if (f"_{tag}/night/" in p[1] or f"NIGHT_{tag}" in p[1])
                            else "other_signals"
                        )
                    )
                    c[key + "_files"] += 1
                    c[key + "_bytes"] += size
                elif (
                    parts[0] in ("labels", "headers", "events", "subjects")
                    and len(parts) == 2
                ):
                    if parts[1].split(".")[0] in ids:
                        c["meta_files"] += 1
                        c["meta_bytes"] += int(p[2])
        out["v1_same_nights"] = dict(c)
    out["t_s"] = round(time.time() - t0, 1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
