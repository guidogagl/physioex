#!/bin/bash
#SBATCH --job-name=t7write2
#SBATCH --partition=zen5_vis
#SBATCH --account=vsc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --output=/sofia/projects/2026_101/outputs/lab-infra/logs/%x_%j.out
# T7 second write job, after the converter fixes: redo the profiles the first job could not convert
# (MASS SS2/SS4/SS5 20-s rows, Sleep-EDF envelope chin, MESA cardioresp hook). Only T7 folders are removed.
source /sofia/projects/2026_101/WORK/wt/physioex-cachev2-t7/scripts/cache_v2/t7_common.sh
$V quota --label write2_before --out $T7/parts/quota_write2_before.json --require || { echo "QUOTA STOP"; echo DONE; exit 1; }
O=$T7/cache/v2
for d in mass_ss02 mass_ss04 mass_ss05 sleepedf mesa; do
  case "$O/$d" in $T7/cache/v2/*) rm -rf "$O/$d" ;; esac
done
C="$PY -m physioex.data.cache_v2.convert"
for n in 2 4 5; do
  echo "== convert mass $n"; $C --dataset mass --dataset-kwargs "{\"cohort\": $n}" --out $O --workers 16 --max-gb 200 --max-files 200
done
echo "== convert sleepedf"; $C --dataset sleepedf --out $O --workers 16 --max-gb 200 --max-files 200
echo "== convert mesa + cardioresp"; $C --dataset mesa --with-cardioresp --subjects-file $T7/mesa_ids.txt --out $O --workers 16 --max-gb 200 --max-files 200
$V quota --label write2_after --out $T7/parts/quota_write2_after.json
echo "== v1 mass files/dirs newer than stamp (mtime or ctime)"
find $CACHE/v1/mass_ss0* \( -newer $T7/mtime_stamp -o -cnewer $T7/mtime_stamp \) | wc -l
echo "== t7 size"; du -sb $T7; find $T7 -type f | wc -l
echo DONE
