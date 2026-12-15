# ZFS Fe (bcc): emulator, LAMMPS and iprPy

Released potential `ZFS_Fe` (variant `ZFS_Fe_dopt`). Parameters: [`cdhm_ZFS_Fe.params.json`](../../../../../ZFS/parameters/cdhm_ZFS_Fe.params.json). Data: [`../per_system/ZFS_Fe.csv`](../per_system/ZFS_Fe.csv).

## Verdict

- **Stop rule:** the worst property uses 0.104 of its limit in LAMMPS, 0.104 in iprPy and 0.104 in the emulator. The binding property in LAMMPS is a₀ (+0.10 %, limit 1 %).
- **Emulator against LAMMPS:** the largest gap on a fitted property is γ(100), +0.510 %. That is 0.051 of its limit.
- **iprPy against LAMMPS:** the largest gap is 0.02 %.
- **Phase check:** the native bcc lattice is 69.0 meV/atom below the nearest competitor in LAMMPS; the emulator gives 69.0 meV/atom.

## Properties

| Property | Unit | Target | Emulator | LAMMPS | iprPy | Emulator err % | LAMMPS err % | iprPy err % | Emulator − LAMMPS % | iprPy − LAMMPS % | Limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a₀ | Å | 2.8554 | 2.8584 | 2.8584 | 2.8584 | +0.10 | +0.10 | +0.10 | -0.000 | +0.000 | 1 |
| E_coh | eV/atom | -4.2800 | -4.2786 | -4.2786 | -4.2786 | +0.03 | +0.03 | +0.03 | +0.000 | +0.000 | 3 |
| C₁₁ | GPa | 243.1 | 242.8 | 242.8 | 242.8 | -0.14 | -0.14 | -0.14 | -0.003 | -0.000 | 5 |
| C₁₂ | GPa | 138.1 | 138.2 | 138.2 | 138.2 | +0.04 | +0.04 | +0.04 | +0.000 | +0.000 | 5 |
| C₄₄ | GPa | 121.9 | 121.6 | 121.6 | 121.6 | -0.22 | -0.22 | -0.22 | +0.002 | -0.000 | 5 |
| γ(100) | J/m² | 2.3906 | 2.3925 | 2.3804 | 2.3804 | +0.08 | -0.42 | -0.42 | +0.510 | -0.000 | 10 |
| γ(110) | J/m² | 2.3406 | 2.3415 | 2.3390 | 2.3390 | +0.04 | -0.07 | -0.07 | +0.109 | -0.000 | 10 |
| γ(111) | J/m² | 2.6113 | 2.6148 | 2.6058 | 2.6058 | +0.14 | -0.21 | -0.21 | +0.347 | -0.000 | 10 |
| E_vac | eV | 1.8000 | 1.7980 | 1.7980 | 1.7983 | -0.11 | -0.11 | -0.09 | +0.000 | +0.016 | 10 |
| SFE | mJ/m² | 1013.3 | 1015.0 | 1015.0 | 1015.0 | +0.16 | +0.16 | +0.16 | +0.001 | -0.000 | 10 |

Errors are 100 (value − target)/|target|. The two difference columns are 100 (value − LAMMPS)/|LAMMPS|. Limits are the stop-rule limits; * marks a property outside the release stop rule, scored at 5 % from round 13.

## Gaps above 0.5 %

- **γ(100): emulator − LAMMPS +0.51 %; iprPy agrees with LAMMPS (-0.00 %).** Two independent LAMMPS codes agree, so the gap is on the emulator side, in its relaxed-surface calculation for this facet. It uses 0.05 of the 10 % limit.

## How each column was measured

- **Emulator:** `emulator/ZFS_Fe.json`, from `scripts/emu_eval.py` at the production settings of the fit.
- **LAMMPS:** `campaign/sharedpool_20260923/md_val/ZFS_Fe_dopt_dz1000504b_local/` (md_validate.py) on the released setfl table. Elastic constants come from ±0.2 % strains.
- **iprPy:** `iprpy/ZFS_Fe/`. The elastic constants use strain range 10⁻⁴. The SFE is the unstable stacking fault on {110}<111> from `stacking_fault_static` (maximum over shift 6/16, 7/16 and 8/16 of a/2⟨111⟩).
