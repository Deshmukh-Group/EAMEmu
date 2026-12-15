# Zhou Ni (fcc): emulator, LAMMPS and iprPy

Released potential `Zhou_Ni` (variant `Ni_cauchy`). Parameters: [`cdhm_ZJW_Ni.params.json`](../../../../../parameters/cdhm_ZJW_Ni.params.json). Data: [`../per_system/Zhou_Ni.csv`](../per_system/Zhou_Ni.csv).

## Verdict

- **Stop rule:** the worst property uses 0.276 of its limit in LAMMPS, 0.285 in iprPy and 0.254 in the emulator. The binding property in LAMMPS is SFE (-2.76 %, limit 10 %).
- **Emulator against LAMMPS:** the largest gap on a fitted property is SFE, +0.223 %. That is 0.022 of its limit.
- **iprPy against LAMMPS:** the largest gap is 0.09 %.
- **Phase check:** the native fcc lattice is 19.1 meV/atom below the nearest competitor in LAMMPS; the emulator gives 19.1 meV/atom.

## Properties

| Property | Unit | Target | Emulator | LAMMPS | iprPy | Emulator err % | LAMMPS err % | iprPy err % | Emulator − LAMMPS % | iprPy − LAMMPS % | Limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a₀ | Å | 3.5099 | 3.5188 | 3.5188 | 3.5188 | +0.25 | +0.25 | +0.25 | +0.000 | -0.000 | 1 |
| E_coh | eV/atom | -4.4400 | -4.4290 | -4.4290 | -4.4290 | +0.25 | +0.25 | +0.25 | +0.000 | +0.000 | 3 |
| C₁₁ | GPa | 261.2 | 260.8 | 260.8 | 260.8 | -0.17 | -0.17 | -0.17 | -0.000 | -0.000 | 5 |
| C₁₂ | GPa | 150.8 | 152.0 | 152.0 | 152.0 | +0.79 | +0.79 | +0.79 | -0.000 | -0.000 | 5 |
| C₄₄ | GPa | 131.7 | 133.4 | 133.4 | 133.4 | +1.27 | +1.27 | +1.27 | +0.001 | -0.000 | 5 |
| γ(100) | J/m² | 2.5823 | 2.5166 | 2.5164 | 2.5164 | -2.54 | -2.55 | -2.55 | +0.006 | -0.000 | 10 |
| γ(110) | J/m² | 2.6733 | 2.7412 | 2.7412 | 2.7412 | +2.54 | +2.54 | +2.54 | +0.000 | -0.000 | 10 |
| γ(111) | J/m² | 2.2492 | 2.3064 | 2.3063 | 2.3063 | +2.54 | +2.54 | +2.54 | +0.003 | -0.000 | 10 |
| E_vac | eV | 1.7900 | 1.7672 | 1.7672 | 1.7673 | -1.27 | -1.27 | -1.27 | -0.000 | +0.004 | 10 |
| SFE | mJ/m² | 135.0 | 131.6 | 131.3 | 131.2 | -2.54 | -2.76 | -2.85 | +0.223 | -0.094 | 10 |

Errors are 100 (value − target)/|target|. The two difference columns are 100 (value − LAMMPS)/|LAMMPS|. Limits are the stop-rule limits; * marks a property outside the release stop rule, scored at 5 % from round 13.

## How each column was measured

- **Emulator:** `emulator/Zhou_Ni.json`, from `scripts/emu_eval.py` at the production settings of the fit.
- **LAMMPS:** `campaign/sharedpool_20260923/md_val/Ni_r960_cauchy/` (md_validate.py) on the released setfl table. Elastic constants come from ±0.2 % strains.
- **iprPy:** `iprpy/Zhou_Ni/`. The elastic constants use strain range 10⁻⁴. The SFE is the intrinsic stacking fault on {111} from `stacking_fault_static`.
