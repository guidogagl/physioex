# sourced by the T7 sbatch files
source /etc/profile; source ~/.bash_profile 2>/dev/null
set -u
WT=/sofia/projects/2026_101/WORK/wt/physioex-cachev2-t7
T7=/sofia/projects/2026_101/cache/v2-test/t7
CACHE=/sofia/projects/2026_101/cache
PY=/sofia/projects/2026_101/WORK/.venv/physioex-pip/bin/python
ZOO=/sofia/projects/2026_101/WORK/wt/physioex-zoo
ZSHA=5e2f1c2b
ZC=$T7/zoo_$ZSHA
ZRUNS=/sofia/projects/2026_101/outputs/sleep-mechinterp/2026-11-27_41_zoo-mass
cd $WT; git log --oneline -1
export PYTHONPATH=$WT OMP_NUM_THREADS=1 PHYSIOEX_CACHE_DIR=$CACHE PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
$PY -c 'import physioex;print("PHYSIOEX", physioex.__file__)'
V="$PY $WT/scripts/cache_v2/t7_validate.py"
mkdir -p $T7/parts $T7/refs
