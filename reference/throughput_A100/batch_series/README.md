# Table S5: time per evaluation for batch sizes 1 to 64 on one A100

These are the runs of 2026-11-23 and 2026-11-24, one A100 job per system (jobs 8955716 and 8955737). On each GPU, LAMMPS ran 1, 2, 4, 8, 16, 32, and 64 concurrent copies, and EAMEmu then ran batches of the same sizes. Job 8957728 ran EAMEmu at batch 512.

- **Scripts and job files:** `lmp_gpu_series.py`, `emu_gpu_series.py`, `run_gpu_series.sbatch`, `run_gpu_series_one.sbatch`, and `run_emu512.sbatch`.
- **`records/array/{lmp,emu}/<set>.json`:** the timing records of the series used in Table S5. `records/b512/emu/` holds the EAMEmu batch-512 records.
- **`records/single/`:** a second measurement from one job (8957536) at sizes 1, 4, 16, and 64. Table S5 does not use it.
- **`collate_gpu_series.py`:** writes `out/series_table.md`, `out/series_medians.csv` (the medians of Table S5), `out/series_per_system.csv`, `out/series_crossover.csv`, and `out/series_checks.md`.

The 256-evaluation values marked `*` in `series_table.md` are the stored values of Table S4, in `../perf1core/b256_summary.csv`.
