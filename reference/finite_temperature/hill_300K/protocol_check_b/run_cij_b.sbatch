#!/bin/bash
#SBATCH -A toby_alloc
#SBATCH -p normal_q
#SBATCH --qos=owl_normal_short
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=120G
#SBATCH -t 0-03:30:00
#SBATCH -o /projects/klkumar_storage/parva/eam_reviewruns_20261117/r2_300K/logs/%x_%j.out
# usage: sbatch -M owl -J r2bcij_K --export=ALL,K=K run_cij_b.sbatch   (K = 0,1)
set -uo pipefail
module reset 2>/dev/null || true
unset PYTHONPATH LD_LIBRARY_PATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R2=/projects/klkumar_storage/parva/eam_reviewruns_20261117/r2_300K
: "${K:?set K}"
A0D=$R2/a0_b/chunk$K
echo "[r2b] chunk $K start $(date) on $(hostname)"
# step 1: 0 K relaxed a0 of the 3 potentials, serial, on the compute node
sed "s#A0DIR#$A0D#g" $R2/tasks_a0_b.txt | xargs -P 3 -I CMD bash -c 'CMD || echo "WARN a0 task failed: CMD"'
for f in $A0D/a0_*.txt; do echo "[r2b] $(basename $f .txt) = $(cat $f)"; done
# step 2: 4 concurrent 16-rank runs
RES=$R2/logs/tasks_cij_b${K}_resolved.txt
cp $R2/tasks_cij_b$K.txt $RES
for f in $A0D/a0_*.txt; do t=$(basename $f .txt); t=${t#a0_}; sed -i "s#@A0_${t}@#$(cat $f)#g" $RES; done
if grep -q '@A0_' $RES; then echo "[r2b] ERROR unresolved a0"; exit 2; fi
xargs -P 4 -I CMD bash -c 'CMD || echo "WARN task failed: CMD"' < $RES
echo "[r2b] chunk $K done $(date)"
