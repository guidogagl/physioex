#!/bin/bash
#SBATCH --job-name=t7sedf
#SBATCH --partition=zen5_vis
#SBATCH --account=vsc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=/sofia/projects/2026_101/outputs/lab-infra/logs/%x_%j.out
# T7: Sleep-EDF reconvert with nonwake_span, ref + co again, then merge results.json.
source /sofia/projects/2026_101/WORK/wt/physioex-cachev2-t7/scripts/cache_v2/t7_common.sh
$V quota --label sedf --out $T7/parts/quota_sedf.json --require || { echo "QUOTA STOP"; echo DONE; exit 1; }
O=$T7/cache/v2
case "$O/sleepedf" in $T7/cache/v2/*) rm -rf "$O/sleepedf" "$O/sleepedf.convert_report.json" ;; esac
$PY -m physioex.data.cache_v2.convert --dataset sleepedf --out $O --workers 16 --max-gb 200 --max-files 200 | tail -1
$V ref --dataset sleepedf --kw '{}' --cache-dir $T7/cache --ref $T7/refs/sleepedf.json --out $T7/parts/ref_sleepedf.json > $T7/logs_ref_sleepedf.txt 2>&1; echo "ref rc=$?"
PHYSIOEX_CACHE_ONLY=1 PHYSIOEX_DATA=/nonexistent/t7-no-raw $V co --cache-dir $T7/cache --ref $T7/refs/sleepedf.json \
   --out $T7/parts/co_sleepedf.json > $T7/logs_co_sleepedf.txt 2>&1; echo "co rc=$?"
$V merge --parts $T7/parts --out $T7/results.json --built hmc mass_ss01 mass_ss02 mass_ss03 mass_ss04 mass_ss05 sleepedf mesa
echo DONE
