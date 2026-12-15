# Zhou Co (hcp): emulator, LAMMPS and iprPy

Released potential `Zhou_Co` (variant `Co_fullform`). Parameters: [`cdhm_ZJW_Co.params.json`](../../../../../parameters/cdhm_ZJW_Co.params.json). Data: [`../per_system/Zhou_Co.csv`](../per_system/Zhou_Co.csv).

## Verdict

- **Stop rule:** the worst property uses 0.878 of its limit in LAMMPS, 0.878 in iprPy and 0.878 in the emulator. The binding property in LAMMPS is a₀ (-0.88 %, limit 1 %).
- **Emulator against LAMMPS:** the largest gap on a fitted property is E_vac, -0.011 %. That is 0.001 of its limit.
- **iprPy against LAMMPS:** the largest gap is 0.06 %.
- **Phase check:** the native hcp lattice is 4.7 meV/atom below the nearest competitor in LAMMPS; the emulator gives 4.7 meV/atom.
- **hcp elastics outside the release stop rule:** c/a +0.6 % (iprPy vs experiment), C₁₃ -1.3 % (iprPy vs experiment), C₃₃ +4.2 % (iprPy vs experiment). The emulator matches LAMMPS on these within 0.001 %.

## Properties

| Property | Unit | Target | Emulator | LAMMPS | iprPy | Emulator err % | LAMMPS err % | iprPy err % | Emulator − LAMMPS % | iprPy − LAMMPS % | Limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a₀ | Å | 2.4983 | 2.4764 | 2.4764 | 2.4764 | -0.88 | -0.88 | -0.88 | -0.000 | +0.000 | 1 |
| c/a | - | 1.6232 | 1.6332 | 1.6332 | 1.6332 | +0.62 | +0.62 | +0.62 | +0.000 | +0.000 | 5* |
| E_coh | eV/atom | -4.3900 | -4.5056 | -4.5056 | -4.5056 | -2.63 | -2.63 | -2.63 | +0.000 | -0.000 | 3 |
| C₁₁ | GPa | 306.0 | 305.4 | 305.4 | 305.4 | -0.20 | -0.20 | -0.20 | +0.001 | -0.000 | 5 |
| C₁₂ | GPa | 165.0 | 160.3 | 160.3 | 160.3 | -2.86 | -2.86 | -2.86 | +0.001 | -0.000 | 5 |
| C₁₃ | GPa | 102.0 | 100.6 | 100.6 | 100.6 | -1.33 | -1.33 | -1.33 | +0.001 | +0.000 | 5* |
| C₃₃ | GPa | 357.0 | 372.0 | 372.0 | 372.0 | +4.21 | +4.21 | +4.21 | +0.000 | +0.000 | 5* |
| C₄₄ | GPa | 75.0 | 71.7 | 71.7 | 71.7 | -4.39 | -4.39 | -4.39 | -0.003 | +0.000 | 5 |
| γ(0001) | J/m² | 2.2730 | 2.2224 | 2.2224 | 2.2224 | -2.22 | -2.22 | -2.22 | -0.000 | +0.000 | 10 |
| γ(10-10) | J/m² | 2.4338 | 2.4311 | 2.4309 | 2.4308 | -0.11 | -0.12 | -0.13 | +0.010 | -0.004 | 10 |
| E_vac | eV | 1.9300 | 2.0147 | 2.0149 | 2.0162 | +4.39 | +4.40 | +4.47 | -0.011 | +0.064 | 10 |
| SFE | mJ/m² | 27.0 | 28.2 | 28.2 | 28.2 | +4.37 | +4.37 | +4.37 | +0.000 | -0.000 | 10 |

Errors are 100 (value − target)/|target|. The two difference columns are 100 (value − LAMMPS)/|LAMMPS|. Limits are the stop-rule limits; * marks a property outside the release stop rule, scored at 5 % from round 13.

## How each column was measured

- **Emulator:** `emulator/Zhou_Co.json`, from `scripts/emu_eval.py` at the production settings of the fit.
- **LAMMPS:** `campaign/sharedpool_20260923/md_val/Co_refit_ff2_1031208/` (md_validate.py) on the released setfl table. Elastic constants come from ±0.2 % strains. C₁₃ and C₃₃ are recomputed from the same strain-mode energies (`scripts/build_tables.py:hcp_cij_lammps`), and c/a comes from the free box relaxation.
- **iprPy:** `iprpy/Zhou_Co/`. The elastic constants use strain range 10⁻⁴. The SFE is the basal I2 fault from `stacking_fault_static` (lower of the two basal cuts and shift senses). γ(10-10) is the lower of the two terminations.
