#!/bin/bash
# Batch-size series on one A100 (2026-11-23), all 19 systems one after another in ONE job: per system LAMMPS
# (lmp_gpu_series.py, Kokkos-CUDA) then the emulator (emu_gpu_series.py) on the same GPU. Each part runs in a subshell so
# no environment leaks between parts or systems; a part is skipped when the time left is below its need.
#   sbatch run_gpu_series_one.sbatch          (or: sbatch --export=ALL,SYSTEMS="Zhou_Mg ZFS_Fe" run_gpu_series_one.sbatch)
#SBATCH -A swarnadeep
#SBATCH -p a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 1-00:00:00
#SBATCH -J gser1
#SBATCH -o /projects/klkumar_storage/parva/PEUQSE_Runs/temp_dir_results/eam_emulator_family/campaign/sharedpool_20260923/perf1core_gpu1job_20261123/logs/%x_%j.out
set -uo pipefail
T0=$(date +%s); LIMIT_S=${LIMIT_S:-86400}
ALL19="ZFS_Cr ZFS_Fe ZFS_Ni Zhou_Ag Zhou_Al Zhou_Au Zhou_Co Zhou_Cu Zhou_Fe Zhou_Mg Zhou_Mo Zhou_Ni Zhou_Pb Zhou_Pd Zhou_Pt Zhou_Ta Zhou_Ti Zhou_W Zhou_Zr"
SYSTEMS=${SYSTEMS:-$ALL19}
export A100_VARIANTS=${A100_VARIANTS:-gpu1x1,gpu4x1,gpu16x1,gpu64x1}
export GPU_BATCH=${GPU_BATCH:-4,16,64}
ROOT=/projects/klkumar_storage/parva/PEUQSE_Runs/temp_dir_results/eam_emulator_family
SP=$ROOT/campaign/sharedpool_20260923; P=$SP/perf1core_gpu1job_20261123
TD=${TMPDIR:-/tmp}
echo "[gser1] start $(date) on $(hostname); cpus $(nproc); $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader); TMPDIR=${TMPDIR:-}; systems: $SYSTEMS"

# ---- LAMMPS (Kokkos-CUDA module build): discovery and wrapper once, before the loop ----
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
fi
module reset >/dev/null 2>&1

left() { echo $(( LIMIT_S - ($(date +%s) - T0) )); }
el() { echo $(( $(date +%s) - T0 )); }
n_ok=0; n_fail=0; n_skip=0
count() { case "$1" in 0) n_ok=$((n_ok+1));; skip) n_skip=$((n_skip+1));; *) n_fail=$((n_fail+1));; esac; }
for S in $SYSTEMS; do
  echo "[gser1] $S start $(date); elapsed $(el) s"
  # ---- LAMMPS part (subshell) ----
  if [ "$(left)" -lt "${LMP_NEED_S:-3300}" ]; then
    echo "[gser1] $S LAMMPS skipped: $(left) s left"; rc_lmp=skip
  elif [ -z "$LMP_KK" ]; then
    echo "[gser1] $S no Kokkos-CUDA LAMMPS module found: LAMMPS part not run"; rc_lmp=3
  else
    ( module reset >/dev/null 2>&1
      /home/parva1510/.conda/envs/${PY_ENV:-eam_b200}/bin/python -u $P/lmp_gpu_series.py "$S" ); rc_lmp=$?
  fi
  # ---- EAMEmu part (subshell; runs even if the LAMMPS part failed) ----
  if [ "$(left)" -lt "${EMU_NEED_S:-3600}" ]; then
    echo "[gser1] $S EAMEmu skipped: $(left) s left"; rc_emu=skip
  else
    ( module reset >/dev/null 2>&1 || true
      unset PYTHONPATH LD_LIBRARY_PATH
      export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
      export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
      export EAM_TARGET_SET=franken_v3 EAM_SURF_NEWTON=${EAM_SURF_NEWTON:-30,4,14}
      # full 20-parameter Zhou form at start-up (14-column rows run with the extras at their neutral values)
      export GPU_CALL_CAP_S=${GPU_CALL_CAP_S:-1200}
      export CO_FF_SITE=1 PYTHONPATH=$SP/refit/Co/ffsite:$SP/pylib EAM_ROOT=$ROOT
      PY=/home/parva1510/.conda/envs/${PY_ENV:-eam_b200}/bin/python
      cd $SP
      "$PY" -u $P/emu_gpu_series.py "$S" ); rc_emu=$?
  fi
  count $rc_lmp; count $rc_emu
  echo "[gser1] $S end rc_lmp=$rc_lmp rc_emu=$rc_emu $(date); elapsed $(el) s"
done
echo "[gser1] all done: $n_ok ok, $n_fail failed, $n_skip skipped; elapsed $(el) s $(date)"
exit $(( n_fail != 0 ))
