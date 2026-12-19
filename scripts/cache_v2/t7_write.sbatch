#!/bin/bash
#SBATCH --job-name=t7write
#SBATCH --partition=zen5_vis
#SBATCH --account=vsc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --output=/sofia/projects/2026_101/outputs/lab-infra/logs/%x_%j.out
# T7 write job: all v2 profiles T7 builds, into $T7 only (v1 read-only).
source /sofia/projects/2026_101/WORK/wt/physioex-cachev2-t7/scripts/cache_v2/t7_common.sh
$V quota --label write_before --out $T7/parts/quota_write_before.json --require || { echo "QUOTA STOP"; echo DONE; exit 1; }
O=$T7/cache/v2; mkdir -p $O
ln -sfn $CACHE/v2-test/t6/run3/dcsm $O/dcsm
ln -sfn $CACHE/v2-test/t6/run3/wsc_visit1 $O/wsc_visit1
$PY -c "import numpy as np; z=np.load('$CACHE/v2-test/t3/out/gate_vis_ECG_preds.npz'); open('$T7/mesa_ids.txt','w').write('\n'.join(map(str, z['ids']))+'\n')"
wc -l $T7/mesa_ids.txt
mkdir -p $ZC
for f in physioex/models/zoo_blocks.py physioex/models/seqsleepnet_clean.py physioex/models/zoo_channel.py \
         physioex/models/channelnet_mm.py physioex/models/seqsleepnet.py physioex/models/sleeptransformer.py \
         examples/pretrained/channelnet-mass/mass_fold0_split.json; do
  git -C $ZOO show $ZSHA:$f > $ZC/$(basename $f)
done
ls -la $ZC
B="$PY -m physioex.data.cache_v2.build"; C="$PY -m physioex.data.cache_v2.convert"
echo "== build hmc"; $B --dataset hmc --out $O --workers 16 --max-gb 200 --max-files 200
for n in 1 2 3 4 5; do
  echo "== convert mass $n"; $C --dataset mass --dataset-kwargs "{\"cohort\": $n}" --out $O --workers 16 --max-gb 200 --max-files 200
done
echo "== convert sleepedf"; $C --dataset sleepedf --out $O --workers 16 --max-gb 200 --max-files 200
echo "== convert mesa + cardioresp"; $C --dataset mesa --with-cardioresp --subjects-file $T7/mesa_ids.txt --out $O --workers 16 --max-gb 200 --max-files 200
echo "== build neg src (hmc, 3 subjects)"; $B --dataset hmc --limit-subjects 3 --out $T7/neg/src/v2 --workers 3
$V quota --label write_after --out $T7/parts/quota_write_after.json
echo "== v1 mass files/dirs newer than stamp (mtime or ctime)"
find $CACHE/v1/mass_ss0* \( -newer $T7/mtime_stamp -o -cnewer $T7/mtime_stamp \) | wc -l
echo "== t7 size"; du -sb $T7; find $T7 -type f | wc -l
echo DONE
