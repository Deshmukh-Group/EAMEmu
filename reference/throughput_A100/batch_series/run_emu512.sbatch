#!/bin/bash
# Emulator batch 512 on one A100 (2026-11-23): emu_gpu_series.py only (no LAMMPS), one array task per system
# (task N = Nth system of ALL19, 0-based):
#   sbatch --array=0,1,8,10,15,17 run_emu512.sbatch          (or: sbatch --export=ALL,S=<S> run_emu512.sbatch)
#SBATCH -A swarnadeep
#SBATCH -p a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 0-03:00:00
#SBATCH -J emu512
#SBATCH -o /projects/klkumar_storage/parva/PEUQSE_Runs/temp_dir_results/eam_emulator_family/campaign/sharedpool_20260923/perf1core_gpu512_20261123/logs/%x_%A_%a.out
set -uo pipefail
ALL19="ZFS_Cr ZFS_Fe ZFS_Ni Zhou_Ag Zhou_Al Zhou_Au Zhou_Co Zhou_Cu Zhou_Fe Zhou_Mg Zhou_Mo Zhou_Ni Zhou_Pb Zhou_Pd Zhou_Pt Zhou_Ta Zhou_Ti Zhou_W Zhou_Zr"
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then S_ARR=$(echo $ALL19 | tr " " "\n" | sed -n "$((SLURM_ARRAY_TASK_ID+1))p"); fi
[ -n "${SLURM_ARRAY_TASK_ID:-}" ] && S=${S_ARR:-}
: "${S:?set S, or submit with --array=0-18}"
ROOT=/projects/klkumar_storage/parva/PEUQSE_Runs/temp_dir_results/eam_emulator_family
SP=$ROOT/campaign/sharedpool_20260923; P=$SP/perf1core_gpu512_20261123
echo "[emu512] $S start $(date) on $(hostname); cpus $(nproc); $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

# ---- EAMEmu ----
module reset >/dev/null 2>&1 || true
unset PYTHONPATH LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export EAM_TARGET_SET=franken_v3 EAM_SURF_NEWTON=${EAM_SURF_NEWTON:-30,4,14}
# full 20-parameter Zhou form at start-up (14-column rows run with the extras at their neutral values)
export GPU_CALL_CAP_S=${GPU_CALL_CAP_S:-3600}
export CO_FF_SITE=1 PYTHONPATH=$SP/refit/Co/ffsite:$SP/pylib EAM_ROOT=$ROOT
PY=/home/parva1510/.conda/envs/${PY_ENV:-eam_b200}/bin/python
export GPU_BATCH=${GPU_BATCH:-512} GPU_BATCH_MAX=${GPU_BATCH_MAX:-512} GPU_CHUNK_FALLBACK=${GPU_CHUNK_FALLBACK:-1}
cd $SP
"$PY" -u $P/emu_gpu_series.py "$S"; rc_emu=$?
echo "[emu512] $S end rc_emu=$rc_emu $(date)"
exit $rc_emu
