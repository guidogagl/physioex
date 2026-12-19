#!/bin/bash
#SBATCH --job-name=t7val
#SBATCH --partition=zen5_vis
#SBATCH --account=vsc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --output=/sofia/projects/2026_101/outputs/lab-infra/logs/%x_%j.out
# T7 CPU checks: 1, 2, 3 (inputs), 5, 6, 7, 8. Writes only small JSON into $T7 (and the negatives copy).
source /sofia/projects/2026_101/WORK/wt/physioex-cachev2-t7/scripts/cache_v2/t7_common.sh
NORAW=/nonexistent/t7-no-raw
run_ds() {  # key dataset kw [subjects_file]
  local key=$1 ds=$2 kw=$3 sf=${4:-}
  $V ref --dataset $ds --kw "$kw" ${sf:+--subjects-file $sf} --cache-dir $T7/cache --ref $T7/refs/$key.json \
     --out $T7/parts/ref_$key.json > $T7/logs_ref_$key.txt 2>&1
  echo "ref $key rc=$?"; tail -2 $T7/logs_ref_$key.txt
  PHYSIOEX_CACHE_ONLY=1 PHYSIOEX_DATA=$NORAW $V co --cache-dir $T7/cache --ref $T7/refs/$key.json \
     --out $T7/parts/co_$key.json > $T7/logs_co_$key.txt 2>&1
  echo "co $key rc=$?"; tail -2 $T7/logs_co_$key.txt
}
run_ds hmc hmc '{}' &
run_ds dcsm dcsm '{}' &
run_ds wsc_visit1 wsc '{"visit": 1}' $CACHE/v2-test/t6/run3/wsc_subset.txt &
run_ds sleepedf sleepedf '{}' &
run_ds mesa mesa '{}' $T7/mesa_ids.txt &
wait
for n in 1 2 3 4 5; do run_ds mass_ss0$n mass "{\"cohort\": $n}" & done
wait
echo "== zoo inputs + emg"
$V zoo-inputs --datasets mass_ss01 mass_ss02 mass_ss03 mass_ss04 mass_ss05 wsc_visit1 --zoo-copy $ZC --zoo-runs $ZRUNS \
   --cache-dir $T7/cache --out $T7/parts/zoo_inputs.json
echo "== negatives"
$V negatives --neg-root $T7/neg --out $T7/parts/negatives.json
echo "== throughput"
$V throughput --dataset hmc --cache-dir $T7/cache --workers 8 --seconds 60 --out $T7/parts/throughput.json
echo "== v1 mass files/dirs newer than stamp"
find $CACHE/v1/mass_ss0* \( -newer $T7/mtime_stamp -o -cnewer $T7/mtime_stamp \) | wc -l
echo DONE
