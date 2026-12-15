# ZFS Ni (fcc): emulator, LAMMPS and iprPy

Released potential `ZFS_Ni` (variant `ZFS_Ni_dopt`). Parameters: [`cdhm_ZFS_Ni.params.json`](../../../../../ZFS/parameters/cdhm_ZFS_Ni.params.json). Data: [`../per_system/ZFS_Ni.csv`](../per_system/ZFS_Ni.csv).

## Verdict

- **Stop rule:** the worst property uses 0.747 of its limit in LAMMPS, 0.747 in iprPy and 0.747 in the emulator. The binding property in LAMMPS is C₄₄ (+3.74 %, limit 5 %).
- **Emulator against LAMMPS:** the largest gap on a fitted property is SFE, +0.339 %. That is 0.033 of its limit.
- **iprPy against LAMMPS:** the largest gap is 0.16 %.
- **Phase check:** the native fcc lattice is 18.1 meV/atom below the nearest competitor in LAMMPS; the emulator gives 18.1 meV/atom.

## Properties

| Property | Unit | Target | Emulator | LAMMPS | iprPy | Emulator err % | LAMMPS err % | iprPy err % | Emulator − LAMMPS % | iprPy − LAMMPS % | Limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a₀ | Å | 3.5099 | 3.5105 | 3.5105 | 3.5105 | +0.02 | +0.02 | +0.02 | -0.000 | +0.000 | 1 |
| E_coh | eV/atom | -4.4400 | -4.4717 | -4.4717 | -4.4717 | -0.71 | -0.71 | -0.71 | +0.000 | -0.000 | 3 |
| C₁₁ | GPa | 261.2 | 251.8 | 251.8 | 251.8 | -3.61 | -3.61 | -3.61 | -0.001 | -0.000 | 5 |
| C₁₂ | GPa | 150.8 | 155.9 | 155.9 | 155.9 | +3.39 | +3.39 | +3.39 | -0.002 | -0.000 | 5 |
| C₄₄ | GPa | 131.7 | 136.6 | 136.6 | 136.6 | +3.73 | +3.74 | +3.74 | -0.000 | -0.000 | 5 |
| γ(100) | J/m² | 2.5823 | 2.4902 | 2.4898 | 2.4898 | -3.57 | -3.58 | -3.58 | +0.013 | -0.000 | 10 |
| γ(110) | J/m² | 2.6733 | 2.6069 | 2.6056 | 2.6056 | -2.48 | -2.53 | -2.53 | +0.050 | -0.000 | 10 |
| γ(111) | J/m² | 2.2492 | 2.3299 | 2.3299 | 2.3299 | +3.59 | +3.59 | +3.59 | +0.003 | -0.000 | 10 |
| E_vac | eV | 1.7900 | 1.7748 | 1.7748 | 1.7749 | -0.85 | -0.85 | -0.84 | +0.000 | +0.006 | 10 |
| SFE | mJ/m² | 135.0 | 130.3 | 129.9 | 129.7 | -3.45 | -3.78 | -3.93 | +0.339 | -0.160 | 10 |

Errors are 100 (value − target)/|target|. The two difference columns are 100 (value − LAMMPS)/|LAMMPS|. Limits are the stop-rule limits; * marks a property outside the release stop rule, scored at 5 % from round 13.

## How each column was measured

- **Emulator:** `emulator/ZFS_Ni.json`, from `scripts/emu_eval.py` at the production settings of the fit.
- **LAMMPS:** `campaign/sharedpool_20260923/md_val/ZFS_Ni_dopt_dz1000478c_local/` (md_validate.py) on the released setfl table. Elastic constants come from ±0.2 % strains.
- **iprPy:** `iprpy/ZFS_Ni/`. The elastic constants use strain range 10⁻⁴. The SFE is the intrinsic stacking fault on {111} from `stacking_fault_static`.
