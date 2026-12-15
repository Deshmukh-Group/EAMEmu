#!/bin/bash
# Batch-size series on one A100 (2026-11-23): LAMMPS (lmp_gpu_series.py, Kokkos-CUDA, 1..64 concurrent processes) then the
# emulator (emu_gpu_series.py, B = 1..64) on the same GPU in the same job, one array task per system
# (task N = Nth system of ALL19, 0-based):
#   sbatch --array=0-18 run_gpu_series.sbatch          (or: sbatch --export=ALL,S=<S> run_gpu_series.sbatch)
#SBATCH -A swarnadeep
#SBATCH -p a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 0-04:00:00
#SBATCH -J gser
#SBATCH -o /projects/klkumar_storage/parva/PEUQSE_Runs/temp_dir_results/eam_emulator_family/campaign/sharedpool_20260923/perf1core_gpu_20261123/logs/%x_%A_%a.out
set -uo pipefail
ALL19="ZFS_Cr ZFS_Fe ZFS_Ni Zhou_Ag Zhou_Al Zhou_Au Zhou_Co Zhou_Cu Zhou_Fe Zhou_Mg Zhou_Mo Zhou_Ni Zhou_Pb Zhou_Pd Zhou_Pt Zhou_Ta Zhou_Ti Zhou_W Zhou_Zr"
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then S_ARR=$(echo $ALL19 | tr " " "\n" | sed -n "$((SLURM_ARRAY_TASK_ID+1))p"); fi
[ -n "${SLURM_ARRAY_TASK_ID:-}" ] && S=${S_ARR:-}
: "${S:?set S, or submit with --array=0-18}"
ROOT=/projects/klkumar_storage/parva/PEUQSE_Runs/temp_dir_results/eam_emulator_family
SP=$ROOT/campaign/sharedpool_20260923; P=$SP/perf1core_gpu_20261123
TD=${TMPDIR:-/tmp}
echo "[gser] $S start $(date) on $(hostname); cpus $(nproc); $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader); TMPDIR=${TMPDIR:-}"

# ---- LAMMPS (Kokkos-CUDA module build) ----
type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1
# find a Kokkos build with the CUDA backend on this node's module tree
LMP_KK=""
for m in $(module -t spider LAMMPS 2>&1 | grep -i "^LAMMPS/.*kokkos"); do
  module reset >/dev/null 2>&1; module load $m >/dev/null 2>&1 || continue
  b=$(command -v lmp || command -v lmp_kokkos_cuda_ampere || true); [ -n "$b" ] || continue
  api=$($b -h 2>/dev/null | grep -i -m1 "KOKKOS package API")
  echo "[a100lmp] module $m: $b | $api"
  if echo "$api" | grep -qi cuda; then LMP_KK=$b; KKMOD=$m; break; fi
done
echo "[a100lmp] Kokkos-CUDA binary: ${LMP_KK:-none}"
[ -n "$LMP_KK" ] && $LMP_KK -h | grep -A12 "Installed packages" | sed 's/^/[a100lmp] pkgs /'
if [ -n "$LMP_KK" ]; then
# a wrapper so each lmp process gets the module environment of the Kokkos build
cat > $TD/lmp_kk_$SLURM_JOB_ID.sh <<EOF
#!/bin/bash
type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1
module reset >/dev/null 2>&1; module load $KKMOD >/dev/null 2>&1
export OMP_NUM_THREADS=1 OMP_PROC_BIND=spread OMP_PLACES=threads
exec $LMP_KK "\$@"
EOF
export LMP_KK=$TD/lmp_kk_$SLURM_JOB_ID.sh; chmod +x $LMP_KK
module reset >/dev/null 2>&1
/home/parva1510/.conda/envs/${PY_ENV:-eam_b200}/bin/python -u $P/lmp_gpu_series.py "$S"; rc_lmp=$?
else
echo "[gser] $S no Kokkos-CUDA LAMMPS module found: LAMMPS part not run"; rc_lmp=3
fi

# ---- EAMEmu (runs even if the LAMMPS part failed) ----
module reset >/dev/null 2>&1 || true
unset PYTHONPATH LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export EAM_TARGET_SET=franken_v3 EAM_SURF_NEWTON=${EAM_SURF_NEWTON:-30,4,14}
# full 20-parameter Zhou form at start-up (14-column rows run with the extras at their neutral values)
export GPU_CALL_CAP_S=${GPU_CALL_CAP_S:-1200}
export CO_FF_SITE=1 PYTHONPATH=$SP/refit/Co/ffsite:$SP/pylib EAM_ROOT=$ROOT
PY=/home/parva1510/.conda/envs/${PY_ENV:-eam_b200}/bin/python
cd $SP
"$PY" -u $P/emu_gpu_series.py "$S"; rc_emu=$?
echo "[gser] $S end rc_lmp=$rc_lmp rc_emu=$rc_emu $(date)"
exit $(( rc_lmp != 0 || rc_emu != 0 ))
