# Table 8: uniaxial tension at 300 K

There is one folder per optimized set and loading axis (`<row>/<axis>/`). Each is copied from `EAMEmu_JCTC_Final/05_LAMMPS_validation_optimized/valrep_final_1009/runs/<row>/m9/<axis>/`:

- `in.lmp`: the LAMMPS input, run with LAMMPS 2 Aug 2023, Update 3.
- `cell.data.gz`: the starting cell, built at the relaxed 0 K lattice parameter. Unzip it to `cell.data` before running.
- `log.lammps`: the LAMMPS log.
- `ss.txt`: the 1.2 ps block averages of strain and axial stress (GPa).

The row suffix (`__ship`, `__new`, `__ctrl`, `__U`) names the row of the validation run set. Each row's setfl table has the same values as the shipped table of that set. The archived comparison confirmed that the numerical contents match for all 19 sets. The CDHM release uses new comment headers.

To rerun a case, unpack `cell.data.gz` and launch LAMMPS from that case’s axis directory. The input points to the corresponding `cdhm_{metal}.eam.alloy` in the repository.

`workflow/finite_temperature/stageB.py` (function `m9`) and `vr.py` wrote these inputs and cells. The Young's moduli of Table 8 were fitted in `reference/finite_temperature/tension_300K`, by ordinary least squares with a free intercept over 0–1% strain. The cubic sets were loaded along [100], [110], and [111]. The HCP sets were loaded along [0001], which is the Table 8 value, and also along [01-10] and [2-1-10], which the paper does not report.
