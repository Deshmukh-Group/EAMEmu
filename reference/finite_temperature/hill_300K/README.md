# Table S79: polycrystalline (Hill) Young's moduli at 0 K and 300 K

These files are copied from `EAMEmu_JCTC_Final/06_Finite_temperature/cijT_300K/regress1013` and `.../protocol_check_r2_300K`. Keys ending in `__ship` are the optimized sets, and keys ending in `__pub` are the published sets.

- `ym_static.json` (from `ym_static.py`): the 0 K Hill moduli `E_hill`, from the static LAMMPS elastic constants. These are the 0 K columns of Table S79.
- `t5c_summary.json` (from `an_cijT.py`): the single-crystal elastic constants and the Hill modulus `E_hill_T` at 300 K. These are the 300 K columns of Table S79.
  - The runs used `in.cijT`, one 16-rank MPI run (`mpi16.sh`) per set.
  - `mk_t5c.py` writes the task lines. The cells are 17 × 17 × 17 for FCC, 21 × 21 × 21 for BCC, and 22 × 13 × 13 orthogonal for HCP.
- `manifest.json`: the setfl table, lattice parameter, and structure of each run.
- `protocol_check_b/`: the rerun of 2026-11-18 with the corrected published ZJW Al table (`Zhou_Al__pubB`) and the NIST 2004 ZJW Al and Cu files. It includes the input `in.cijT_eps`, the task lists, the job file, and the LAMMPS logs (`cijT_logs_b.tgz`).
  - The published-set Al entry of Table S79 at 300 K (26.2 GPa) comes from this rerun.
  - `t5c_summary.json` holds the earlier value of 16.0 GPa.

The published-set Pd and Pt entries at 300 K (115.2 and 133.3 GPa) differ from `t5c_summary.json` (114.3 and 130.8 GPa). Their source run is not in this package. The other 73 entries of Table S79 equal the values in these files to the printed precision (checked 2026-12-02).
