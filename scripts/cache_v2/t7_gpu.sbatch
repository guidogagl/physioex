#!/bin/bash
#SBATCH --job-name=t7gpu
#SBATCH --partition=zen5_vis
#SBATCH --account=vsc
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --time=02:00:00
#SBATCH --output=/sofia/projects/2026_101/outputs/lab-infra/logs/%x_%j.out
# T7 GPU checks: 3 (zoo kappa), 4 (cardioresp gate + recount); then merge. SKIP_CARDIO=1: zoo + merge only.
source /sofia/projects/2026_101/WORK/wt/physioex-cachev2-t7/scripts/cache_v2/t7_common.sh
export PYTHONPATH=$WT:/sofia/projects/2026_101/WORK/repos/cardioresp-experts/src
nvidia-smi --query-gpu=name --format=csv,noheader
echo "== zoo kappa"
$V zoo-kappa --datasets mass_ss01 mass_ss02 mass_ss03 mass_ss04 mass_ss05 --zoo-copy $ZC --zoo-runs $ZRUNS \
   --split-file $ZC/mass_fold0_split.json --cache-dir $T7/cache --out $T7/parts/zoo_kappa.json
O=/sofia/projects/2026_101/outputs/cardioresp-experts
if [ -z "${SKIP_CARDIO:-}" ]; then
  echo "== cardio gate"
  $V cardio-gate --ckpt-ecg $O/2026-12-09_32_s1-ecg/ECG.pt --ckpt-ppg $O/2026-12-10_32_s1-ppg/PPG.pt \
     --t3-preds $CACHE/v2-test/t3/out/gate_vis_ECG_preds.npz --ref-json $O/2026-12-09_32_s1-ecg/ECG.json --recount \
     --workers 24 --cache-dir $T7/cache --out $T7/parts/cardio_gate.json
fi
echo "== merge"
$V merge --parts $T7/parts --out $T7/results.json --built hmc mass_ss01 mass_ss02 mass_ss03 mass_ss04 mass_ss05 sleepedf mesa
echo DONE
