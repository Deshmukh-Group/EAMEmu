# Zhou Mo (bcc): emulator, LAMMPS and iprPy

Released potential `Zhou_Mo` (variant `Mo_fullform`). Parameters: [`cdhm_ZJW_Mo.params.json`](../../../../../parameters/cdhm_ZJW_Mo.params.json). Data: [`../per_system/Zhou_Mo.csv`](../per_system/Zhou_Mo.csv).

## Verdict

- **Stop rule:** the worst property uses 0.493 of its limit in LAMMPS, 0.493 in iprPy and 0.493 in the emulator. The binding property in LAMMPS is C₄₄ (+2.46 %, limit 5 %).
- **Emulator against LAMMPS:** the largest gap on a fitted property is γ(111), +0.053 %. That is 0.005 of its limit.
- **iprPy against LAMMPS:** the largest gap is 0.04 %.
- **Phase check:** the native bcc lattice is 223.7 meV/atom below the nearest competitor in LAMMPS; the emulator gives 223.7 meV/atom.

## Properties

| Property | Unit | Target | Emulator | LAMMPS | iprPy | Emulator err % | LAMMPS err % | iprPy err % | Emulator − LAMMPS % | iprPy − LAMMPS % | Limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a₀ | Å | 3.1421 | 3.1557 | 3.1557 | 3.1557 | +0.43 | +0.43 | +0.43 | +0.000 | -0.000 | 1 |
| E_coh | eV/atom | -6.8200 | -6.7359 | -6.7359 | -6.7359 | +1.23 | +1.23 | +1.23 | +0.000 | -0.000 | 3 |
| C₁₁ | GPa | 450.0 | 459.5 | 459.5 | 459.5 | +2.10 | +2.10 | +2.10 | -0.001 | -0.000 | 5 |
| C₁₂ | GPa | 172.9 | 175.5 | 175.5 | 175.5 | +1.47 | +1.47 | +1.47 | +0.001 | -0.000 | 5 |
| C₄₄ | GPa | 125.0 | 128.1 | 128.1 | 128.1 | +2.46 | +2.46 | +2.46 | +0.002 | -0.000 | 5 |
| γ(100) | J/m² | 3.1630 | 3.0870 | 3.0870 | 3.0869 | -2.40 | -2.40 | -2.40 | +0.000 | -0.000 | 10 |
| γ(110) | J/m² | 2.7808 | 2.7657 | 2.7656 | 2.7656 | -0.54 | -0.55 | -0.55 | +0.002 | -0.000 | 10 |
| γ(111) | J/m² | 2.9446 | 3.0284 | 3.0269 | 3.0269 | +2.85 | +2.79 | +2.79 | +0.053 | -0.000 | 10 |
| E_vac | eV | 3.0000 | 2.9717 | 2.9717 | 2.9728 | -0.94 | -0.94 | -0.91 | +0.000 | +0.038 | 10 |
| SFE | mJ/m² | 1434.2 | 1400.3 | 1400.2 | 1400.2 | -2.37 | -2.37 | -2.37 | +0.002 | +0.000 | 10 |

Errors are 100 (value − target)/|target|. The two difference columns are 100 (value − LAMMPS)/|LAMMPS|. Limits are the stop-rule limits; * marks a property outside the release stop rule, scored at 5 % from round 13.

## How each column was measured

- **Emulator:** `emulator/Zhou_Mo.json`, from `scripts/emu_eval.py` at the production settings of the fit.
- **LAMMPS:** `campaign/sharedpool_20260923/md_val/Mo_l2_ma18_7880518/` (md_validate.py) on the released setfl table. Elastic constants come from ±0.2 % strains.
- **iprPy:** `iprpy/Zhou_Mo/`. The elastic constants use strain range 10⁻⁴. The SFE is the unstable stacking fault on {110}<111> from `stacking_fault_static` (maximum over shift 6/16, 7/16 and 8/16 of a/2⟨111⟩).
