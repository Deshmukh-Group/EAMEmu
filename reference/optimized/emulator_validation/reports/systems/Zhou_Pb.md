# Zhou Pb (fcc): emulator, LAMMPS and iprPy

Released potential `Zhou_Pb` (variant `Pb_fullform2`). Parameters: [`cdhm_ZJW_Pb.params.json`](../../../../../parameters/cdhm_ZJW_Pb.params.json). Data: [`../per_system/Zhou_Pb.csv`](../per_system/Zhou_Pb.csv).

## Verdict

- **Stop rule:** the worst property uses 0.727 of its limit in LAMMPS, 0.733 in iprPy and 0.723 in the emulator. The binding property in LAMMPS is SFE (-7.27 %, limit 10 %).
- **Emulator against LAMMPS:** the largest gap on a fitted property is SFE, +0.047 %. That is 0.004 of its limit.
- **iprPy against LAMMPS:** the largest gap is 0.09 %.
- **Phase check:** the native fcc lattice is 13.9 meV/atom below the nearest competitor in LAMMPS; the emulator gives 13.9 meV/atom.

## Properties

| Property | Unit | Target | Emulator | LAMMPS | iprPy | Emulator err % | LAMMPS err % | iprPy err % | Emulator − LAMMPS % | iprPy − LAMMPS % | Limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a₀ | Å | 4.9505 | 4.9813 | 4.9813 | 4.9813 | +0.62 | +0.62 | +0.62 | +0.000 | -0.000 | 1 |
| E_coh | eV/atom | -2.0300 | -2.0300 | -2.0300 | -2.0300 | -0.00 | -0.00 | -0.00 | +0.000 | -0.000 | 3 |
| C₁₁ | GPa | 55.5 | 57.5 | 57.5 | 57.5 | +3.61 | +3.61 | +3.61 | -0.001 | -0.000 | 5 |
| C₁₂ | GPa | 45.4 | 43.8 | 43.8 | 43.8 | -3.61 | -3.61 | -3.61 | -0.001 | -0.000 | 5 |
| C₄₄ | GPa | 19.4 | 18.7 | 18.7 | 18.7 | -3.61 | -3.61 | -3.61 | -0.002 | +0.000 | 5 |
| γ(100) | J/m² | 0.6463 | 0.6814 | 0.6814 | 0.6814 | +5.44 | +5.43 | +5.43 | +0.007 | -0.000 | 10 |
| γ(110) | J/m² | 0.7512 | 0.7443 | 0.7443 | 0.7443 | -0.92 | -0.92 | -0.92 | +0.001 | -0.000 | 10 |
| γ(111) | J/m² | 0.5747 | 0.6135 | 0.6135 | 0.6135 | +6.76 | +6.76 | +6.76 | +0.004 | -0.000 | 10 |
| E_vac | eV | 0.5800 | 0.6219 | 0.6219 | 0.6225 | +7.23 | +7.23 | +7.33 | +0.000 | +0.094 | 10 |
| SFE | mJ/m² | 48.0 | 44.5 | 44.5 | 44.5 | -7.23 | -7.27 | -7.29 | +0.047 | -0.018 | 10 |

Errors are 100 (value − target)/|target|. The two difference columns are 100 (value − LAMMPS)/|LAMMPS|. Limits are the stop-rule limits; * marks a property outside the release stop rule, scored at 5 % from round 13.

## How each column was measured

- **Emulator:** `emulator/Zhou_Pb.json`, from `scripts/emu_eval.py` at the production settings of the fit.
- **LAMMPS:** `campaign/sharedpool_20260923/md_val/Pb_l2_pe2i41_7897979/` (md_validate.py) on the released setfl table. Elastic constants come from ±0.2 % strains.
- **iprPy:** `iprpy/Zhou_Pb/`. The elastic constants use strain range 10⁻⁴. The SFE is the intrinsic stacking fault on {111} from `stacking_fault_static`.
