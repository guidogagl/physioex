#!/bin/bash
#SBATCH --job-name=t7trim
#SBATCH --partition=zen5_vis
#SBATCH --account=vsc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:30:00
#SBATCH --output=/sofia/projects/2026_101/outputs/lab-infra/logs/%x_%j.out
# T7: check 2 (trim) with the §5.1 general rule on every dataset (ref only), then merge.
source /sofia/projects/2026_101/WORK/wt/physioex-cachev2-t7/scripts/cache_v2/t7_common.sh
r() { $V ref --dataset $2 --kw "$3" ${4:+--subjects-file $4} --cache-dir $T7/cache --ref $T7/refs/$1.json \
      --out $T7/parts/ref_$1.json > $T7/logs_ref_$1.txt 2>&1; echo "ref $1 rc=$?"; }
r hmc hmc '{}' & r dcsm dcsm '{}' & r wsc_visit1 wsc '{"visit": 1}' $CACHE/v2-test/t6/run3/wsc_subset.txt &
r sleepedf sleepedf '{}' & r mesa mesa '{}' $T7/mesa_ids.txt &
wait
for n in 1 2 3 4 5; do r mass_ss0$n mass "{\"cohort\": $n}" & done
wait
$V merge --parts $T7/parts --out $T7/results.json --built hmc mass_ss01 mass_ss02 mass_ss03 mass_ss04 mass_ss05 sleepedf mesa
echo DONE
