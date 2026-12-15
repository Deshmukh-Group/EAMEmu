#!/bin/bash
# sharedpool_20260923: one shared-pool round on T4s. One array task per line of $ROUND_DIR/tasks.txt:
#   <family> <metal> <spec_dir_name> <nsamp> <topk> <steps>   (TASKS env names the file; default tasks.txt)
# Seeded Sobol + Adam polish (same driver flags as litsfe_global_20260923/run_b200.sbatch) inside the
# seed-derived TEST box written by pool.py. Required env: ROUND (integer).
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --gres=gpu:t4:1
#SBATCH --partition=t4_normal_q
#SBATCH --qos=fal_t4_normal_base
#SBATCH --account=swarnadeep
#SBATCH -t 01:00:00
set -euo pipefail
module reset 2>/dev/null || true
unset PYTHONPATH LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"
export EAM_TARGET_SET=franken_v3 EAM_SURF_NEWTON=30,4,14
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

: "${ROUND:?}"
ROOT=/projects/klkumar_storage/parva/PEUQSE_Runs/temp_dir_results/eam_emulator_family
CAMP="$ROOT/campaign"; SP="$CAMP/sharedpool_20260923"; RD="$SP/round_${ROUND}"
PY=/home/parva1510/.conda/envs/eam_b200/bin/python
# Optional 7th column: Sobol/seed-scoring batch. The 15 GB T4 OOMs in seed scoring (no bisection there)
# at 256 for hcp with fault-fit (597016_0, Ti); default 128, use 64 for hcp and ZFS.
read -r FAMILY METAL SPECNAME NSAMP TOPK STEPS TBATCH < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$RD/${TASKS:-tasks.txt}")
TBATCH=${TBATCH:-128}
SPEC="$RD/$SPECNAME"
cd "$ROOT"

check_hash() {
    local actual; actual=$(sha256sum "$1" | awk '{print $1}')
    [ "$actual" = "$2" ] || { echo "ERROR hash drift path=$1 expected=$2 actual=$actual" >&2; exit 2; }
}
check_hash "$CAMP/driver.py" 7b746b922bf58912d12d286b5f7c87f9c72aee9de9e0f082ee733d57652961c9
check_hash "$CAMP/boxes.py" 433680be0f796747697905b9f12328c7e05d6a8e83688d975a0b58fbba0eddf9
check_hash "$CAMP/targets.py" 511aa813952b8a2a51e74abe2a770654f264600aae87bd6dab66b08e8b8c2e68
check_hash "$CAMP/targets_franken_v3.py" add23b24df34e42e0306a738a23f591d90d3a6f6826b9d60f8ae8066bbfd68a5
check_hash "$CAMP/gsfe_targets.py" f1cd90f212ff3d8fb5f84adb9cd15779a8459eeee064fb1d96b4d0f476afd757
check_hash "$CAMP/gsfe_objective.py" 073fe7cc7541b24831e2ca46208257e0a886c74f168ddbf30fdf0b0804c108c3
check_hash "$CAMP/phase_targets.py" f994933a2d1f24ea7f0b51ddb571749793284c60791eaf4c3891f899d03ff0bb
check_hash "$CAMP/sfe_lit_targets_20260922.py" 6e75a662e61461932ef2070a65e1de1a427fed56c54b5ed0541936fd303d3137
check_hash "$CAMP/litsfe_global_20260923/driver_litsfe.py" cbf26690cb52f9e9a061abd1a5345a3e388acddf219982ceccab1cd4106af9f9
check_hash "$ROOT/emulators/eam_common.py" b3c229e5521d5efa7174dc521c599821c692e5d8621b6bfa5a9fdaaa4adeaf5b
check_hash "$ROOT/emulators/eam_gsfe.py" ce656bb60c56af5f954acfa2671b0d73459f493f392605bd70a0ecf5944bca8f
check_hash "$ROOT/emulators/eam_emulator_Zhou.py" 75f61ae010b4b4377f99499f9518744d1f3254942f3bf6921234dc8a644e5447
check_hash "$ROOT/emulators/eam_emulator_ZhouFosterSills.py" f2db50c70601a8ee89d8e5a6fe33b51a8264523c3f2d2a5d32d47bed65cfa2a8

if [ "$FAMILY" = ZFS ] && [ ! -f "$SPEC/seed_elite.npz" ]; then "$PY" -u "$SP/zfs_prep.py" "${FAMILY}_${METAL}" "$SPEC"; fi

[ -f "$SPEC/src_config/config.json" ] || { echo "ERROR missing $SPEC/src_config/config.json" >&2; exit 1; }
[ -f "$SPEC/seed_elite.npz" ] || { echo "ERROR missing $SPEC/seed_elite.npz" >&2; exit 1; }
OUT="$SPEC/runs_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
[ ! -e "$OUT" ] || { echo "ERROR refusing to reuse $OUT" >&2; exit 3; }
echo "task $SLURM_ARRAY_TASK_ID: $FAMILY $METAL $SPECNAME nsamp=$NSAMP topk=$TOPK steps=$STEPS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# CPU+GPU split of the 32-core node: GPU lane = driver (8 threads); CPU lanes run concurrently and are
# time-capped so they never delay the GPU result. A CPU-lane failure is logged, not fatal.
TAG="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
CPU_THREADS=12; [ "$FAMILY" = ZFS ] && CPU_THREADS=24
OMP_NUM_THREADS=$CPU_THREADS MKL_NUM_THREADS=$CPU_THREADS timeout 2700 \
    "$PY" -u "$SP/sensitivity.py" "$FAMILY" "$METAL" "$SPEC" 4 cpu > "$SPEC/sensitivity_$TAG.log" 2>&1 &
PID_SENS=$!
PID_VER=
if [ "$FAMILY" = Zhou ]; then
    OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 timeout 2700 \
        "$PY" -u "$CAMP/merged_dimless_20260923/verify.py" "$METAL" "$(v=${SPECNAME#*_}; [ "$v" = narrow ] && v=free; echo $v)" 64 cpu > "$SPEC/verify_$TAG.log" 2>&1 &
    PID_VER=$!
fi
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8

"$PY" -u "$CAMP/litsfe_global_20260923/driver_litsfe.py" \
    --family "$FAMILY" --metal "$METAL" \
    --n-samples "$NSAMP" --batch "$TBATCH" --adam-batch "$TOPK" \
    --topk "$TOPK" --adam-steps "$STEPS" --seed $((20260923 + ROUND)) \
    --archive --allow-report-only-gsfe --fault-fit --fault-fit-sigma-floor 0.10 \
    --gsfe-search-points 5 --gsfe-final-points 17 --gsfe-relax-layers 8 \
    --sigma-surface 0.100 --sigma-vfe 0.100 \
    --box-from "$SPEC/src_config" \
    --seed-params "$SPEC/seed_elite.npz" --seed-params-n 256 \
    --out-root "$OUT" --device cuda \
    --sobol-reserve 1500 --max-seconds 2700 || DRV_RC=$?
# A driver failure must not kill the CPU lanes (597016_0 lost its verify lane that way).
wait $PID_SENS || echo "WARN sensitivity lane exit $?"
[ -z "$PID_VER" ] || wait $PID_VER || echo "WARN verify lane exit $?"
[ "${DRV_RC:-0}" = 0 ] || { echo "ERROR driver exit ${DRV_RC}" >&2; exit "$DRV_RC"; }
echo "sharedpool round $ROUND $FAMILY $METAL $SPECNAME complete -> $OUT"
