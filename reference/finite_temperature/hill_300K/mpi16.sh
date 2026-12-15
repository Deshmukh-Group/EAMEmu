#!/bin/bash
# LAMMPS on NR MPI ranks (default 16) inside a node shared by several concurrent runs (tier 5 single-crystal Cij at T).
# srun cannot start this OpenMPI build (no PMI, job 1136515), so use the foss/2023b mpirun; --bind-to none lets 4 runs share 64 cores.
type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1
module load foss/2023b >/dev/null 2>&1
exec mpirun -np "${NR:-16}" --bind-to none /projects/klkumar_storage/parva/PEUQSE_Runs/temp_dir_results/eam_emulator_family/campaign/sharedpool_20260923/lmp_wrap.sh "$@"
