#!/bin/bash
#SBATCH --job-name=t7rerun
#SBATCH --partition=zen5_vis
#SBATCH --account=vsc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=03:00:00
#SBATCH --output=/sofia/projects/2026_101/outputs/lab-infra/logs/%x_%j.out
# T7 rerun after the revert of the padded-row window check: redo MASS SS5, then the MASS checks, zoo
# inputs, throughput (several passes, >= 60 s). Only T7 folders are written.
source /sofia/projects/2026_101/WORK/wt/physioex-cachev2-t7/scripts/cache_v2/t7_common.sh
$V quota --label rerun_before --out $T7/parts/quota_rerun_before.json --require || { echo "QUOTA STOP"; echo DONE; exit 1; }
O=$T7/cache/v2
case "$O/mass_ss05" in $T7/cache/v2/*) rm -rf "$O/mass_ss05" "$O/mass_ss05.convert_report.json" ;; esac
echo "== convert mass 5"
$PY -m physioex.data.cache_v2.convert --dataset mass --dataset-kwargs '{"cohort": 5}' --out $O --workers 16 --max-gb 200 --max-files 200 2>/dev/null | tail -1 | cut -c1-300
$V quota --label rerun_after_write --out $T7/parts/quota_rerun_after_write.json
NORAW=/nonexistent/t7-no-raw
rm -f $T7/parts/co_mass_ss0*.json $T7/parts/ref_mass_ss0*.json $T7/refs/mass_ss0*.json $T7/refs/mesa.json
run_ds() {
  local key=$1 ds=$2 kw=$3 sf=${4:-}
  $V ref --dataset $ds --kw "$kw" ${sf:+--subjects-file $sf} --cache-dir $T7/cache --ref $T7/refs/$key.json --out $T7/parts/ref_$key.json > $T7/logs_ref_$key.txt 2>&1
  echo "ref $key rc=$?"; tail -1 $T7/logs_ref_$key.txt
  if [ -f $T7/refs/$key.json ]; then
    PHYSIOEX_CACHE_ONLY=1 PHYSIOEX_DATA=$NORAW $V co --cache-dir $T7/cache --ref $T7/refs/$key.json --out $T7/parts/co_$key.json > $T7/logs_co_$key.txt 2>&1
    echo "co $key rc=$?"; tail -1 $T7/logs_co_$key.txt
  fi
}
for n in 1 2 3 4 5; do run_ds mass_ss0$n mass "{\"cohort\": $n}" & done
run_ds mesa mesa '{}' $T7/mesa_ids.txt &
wait
echo "== zoo inputs + emg"
$V zoo-inputs --datasets mass_ss01 mass_ss02 mass_ss03 mass_ss04 mass_ss05 wsc_visit1 --zoo-copy $ZC --zoo-runs $ZRUNS \
   --cache-dir $T7/cache --out $T7/parts/zoo_inputs.json
echo "== throughput"
$V throughput --dataset hmc --cache-dir $T7/cache --workers 8 --seconds 60 --out $T7/parts/throughput.json
echo "== v1 mass files/dirs newer than stamp"
find $CACHE/v1/mass_ss0* \( -newer $T7/mtime_stamp -o -cnewer $T7/mtime_stamp \) | wc -l
echo DONE
