#!/bin/bash
#SBATCH --job-name=t7fix2
#SBATCH --partition=zen5_vis
#SBATCH --account=vsc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --output=/sofia/projects/2026_101/outputs/lab-infra/logs/%x_%j.out
# T7 fix pass 2 (planner review): cache_v2 tests; MASS 20-s reconvert with the row-origin rule;
# regression (WSC-60 reconvert + HMC rebuild, shard sha256 vs t6/run3 and the earlier T7 HMC);
# MESA 5 nights built from raw with --no-v1-cache --with-cardioresp vs the converted ones.
# Writes only under $T7. v1 and raw read-only.
source /sofia/projects/2026_101/WORK/wt/physioex-cachev2-t7/scripts/cache_v2/t7_common.sh
echo "== tests"
$PY -m pytest -q -p no:cacheprovider $WT/tests/test_cache_v2_convert.py $WT/tests/test_cache_v2_writer.py \
   $WT/tests/test_cache_v2_reader.py 2>&1 | tail -3
$V quota --label fix2_before --out $T7/parts/quota_fix2_before.json --require || { echo "QUOTA STOP"; echo DONE; exit 1; }
O=$T7/cache/v2
B="$PY -m physioex.data.cache_v2.build"; C="$PY -m physioex.data.cache_v2.convert"

echo "== MASS 20-s label pre-check (measure20.json): do labels clip the v1 non-constant rows?"
$PY - $T7/measure20.json <<'P2' | tee $T7/parts/mass20_labels_precheck.txt
import json, sys, collections
d = json.load(open(sys.argv[1])); bad = []; C = collections.Counter()
for r in d:
    if "err" in r: C["err"] += 1; continue
    hi = max(c["r1"] for c in r["ch"].values()) + 1; lo = min(c["r0"] for c in r["ch"].values())
    fs, ls = r["first_sleep"], r["last_sleep"]
    C["sleep_inside_rows" if fs is not None and lo <= fs and ls < hi else "sleep_outside_rows"] += 1
    if r["n_lab"] < hi: bad.append((r["coh"], r["sid"], lo, hi, r["n_lab"]))
print("nights", len(d), dict(C), "labels_clip_rows", len(bad))
for b in bad: print("CLIP", *b)
P2
if grep -q "labels_clip_rows 0" $T7/parts/mass20_labels_precheck.txt; then MASS_OK=1; else MASS_OK=0; fi
echo "== MASS 20-s reconvert (row origin), MASS_OK=$MASS_OK"
for n in 2 4 5; do
  [ "$MASS_OK" = 1 ] || { echo "skip: labels clip rows (see precheck)"; break; }
  d=mass_ss0$n
  case "$O/$d" in $T7/cache/v2/*) rm -rf "$O/$d" "$O/$d.convert_report.json" ;; esac
  $C --dataset mass --dataset-kwargs "{\"cohort\": $n}" --out $O --workers 16 --max-gb 200 --max-files 200 | tail -1
done

echo "== regression: WSC-60 reconvert + HMC rebuild"
R=$T7/regress/v2
case "$R" in $T7/regress/*) rm -rf "$R" ;; esac
mkdir -p $R
$C --dataset wsc --dataset-kwargs '{"visit": 1}' --subjects-file $CACHE/v2-test/t6/run3/wsc_subset.txt \
   --out $R --workers 16 --max-gb 200 --max-files 200 | tail -1
$B --dataset hmc --out $R --workers 16 --max-gb 200 --max-files 200 | tail -1
shards() { grep -E '\.npy$|events\.jsonl$' "$1" | sort; }  # index.json carries times and shas
for pair in "wsc_visit1:$CACHE/v2-test/t6/run3/wsc_visit1" "hmc:$O/hmc"; do
  k=${pair%%:*}; ref=${pair#*:}
  a=$(find $R/$k -name MANIFEST.sha256 | head -1); b=$(find -L $ref -name MANIFEST.sha256 | head -1)
  if diff <(shards $a) <(shards $b) > /dev/null; then echo "REGRESS $k EQUAL ($(shards $a | wc -l) files)";
  else echo "REGRESS $k DIFF"; diff <(shards $a) <(shards $b) | head -8; fi
done

echo "== MESA 5 nights from raw with cardio"
M=$T7/mesabuild/v2
case "$M" in $T7/mesabuild/*) rm -rf "$M" ;; esac
S5=$(grep -v '^mesa-sleep-2711$' $T7/mesa_ids.txt | head -5 | paste -sd,)  # 2711 = rebuild night
$B --dataset mesa --no-v1-cache --with-cardioresp --subjects $S5 --out $M --workers 5 --max-gb 50 --max-files 100 | tail -1
$PY - $M $O <<'P'
import sys, numpy as np
from pathlib import Path
from physioex.data.cache_v2 import load_index
def prof(root):
    p = next(Path(root).glob("mesa/clean"))
    return p, load_index(p)
(pb, ib), (pc, ic) = prof(sys.argv[1]), prof(sys.argv[2])
cs = {s["id"]: s for s in ic["subjects"]}
res = {}
for s in ib["subjects"]:
    if s.get("excluded"):
        res[s["id"]] = f"excluded:{s['excluded']}"; continue
    c = cs.get(s["id"])
    out = {}
    for ch in ("ECG", "PPG", "THX", "ABD"):
        if ch not in s["channels"] or c is None or ch not in c.get("channels", {}):
            out[ch] = "absent_one_side"; continue
        a, b = s["channels"][ch], c["channels"][ch]
        xa = np.load(pb / a["file"], mmap_mode="r")[a["offset"]:a["offset"] + a["n"]]
        xb = np.load(pc / b["file"], mmap_mode="r")[b["offset"]:b["offset"] + b["n"]]
        out[ch] = "equal" if xa.shape == xb.shape and np.array_equal(xa.view(np.uint16), xb.view(np.uint16)) \
            else f"diff shape {xa.shape} vs {xb.shape}"
    out["window_equal"] = c is not None and s["window"] == c["window"]
    res[s["id"]] = out
import json; print("MESA_RAW_VS_CONVERTED", json.dumps(res))
P
$V quota --label fix2_after --out $T7/parts/quota_fix2_after.json
echo "== v1 mass files/dirs newer than stamp (mtime or ctime)"
find $CACHE/v1/mass_ss0* \( -newer $T7/mtime_stamp -o -cnewer $T7/mtime_stamp \) | wc -l
echo "== t7 size"; du -sb $T7; find $T7 -type f | wc -l
echo DONE
