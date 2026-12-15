# Zhou Mg (hcp): emulator, LAMMPS and iprPy

Released potential `Zhou_Mg` (variant `Mg_fullform2`). Parameters: [`cdhm_ZJW_Mg.params.json`](../../../../../parameters/cdhm_ZJW_Mg.params.json). Data: [`../per_system/Zhou_Mg.csv`](../per_system/Zhou_Mg.csv).

## Verdict

- **Stop rule:** the worst property uses 2.898 of its limit in LAMMPS, 2.898 in iprPy and 2.898 in the emulator. The binding property in LAMMPS is a₀ (-2.90 %, limit 1 %).
- **Emulator against LAMMPS:** the largest gap on a fitted property is E_vac, -0.006 %. That is 0.001 of its limit.
- **iprPy against LAMMPS:** the largest gap is 0.04 %.
- **Phase check:** the native hcp lattice is 8.0 meV/atom below the nearest competitor in LAMMPS; the emulator gives 8.0 meV/atom.
- **hcp elastics outside the release stop rule:** c/a +0.2 % (iprPy vs experiment), C₁₃ -3.4 % (iprPy vs experiment), C₃₃ +7.4 % (iprPy vs experiment). The emulator matches LAMMPS on these within 0.002 %.

## Properties

| Property | Unit | Target | Emulator | LAMMPS | iprPy | Emulator err % | LAMMPS err % | iprPy err % | Emulator − LAMMPS % | iprPy − LAMMPS % | Limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a₀ | Å | 3.2094 | 3.1164 | 3.1164 | 3.1164 | -2.90 | -2.90 | -2.90 | -0.000 | -0.000 | 1 |
| c/a | - | 1.6235 | 1.6270 | 1.6270 | 1.6270 | +0.22 | +0.22 | +0.22 | -0.000 | +0.000 | 5* |
| E_coh | eV/atom | -1.5100 | -1.5197 | -1.5197 | -1.5197 | -0.64 | -0.65 | -0.65 | +0.002 | -0.000 | 3 |
| C₁₁ | GPa | 63.5 | 58.1 | 58.1 | 58.1 | -8.45 | -8.45 | -8.45 | -0.000 | -0.000 | 5 |
| C₁₂ | GPa | 25.9 | 25.0 | 25.0 | 25.0 | -3.71 | -3.71 | -3.71 | +0.001 | -0.000 | 5 |
| C₁₃ | GPa | 21.7 | 21.0 | 21.0 | 21.0 | -3.41 | -3.41 | -3.41 | -0.002 | -0.000 | 5* |
| C₃₃ | GPa | 66.5 | 71.4 | 71.4 | 71.4 | +7.45 | +7.45 | +7.45 | -0.001 | -0.000 | 5* |
| C₄₄ | GPa | 18.4 | 17.6 | 17.6 | 17.6 | -4.33 | -4.32 | -4.32 | -0.002 | +0.000 | 5 |
| γ(0001) | J/m² | 0.7115 | 0.7043 | 0.7043 | 0.7043 | -1.02 | -1.02 | -1.02 | +0.000 | -0.000 | 10 |
| γ(10-10) | J/m² | 0.7793 | 0.7758 | 0.7758 | 0.7758 | -0.45 | -0.45 | -0.45 | +0.004 | -0.001 | 10 |
| E_vac | eV | 0.7900 | 0.8488 | 0.8488 | 0.8492 | +7.44 | +7.45 | +7.49 | -0.006 | +0.043 | 10 |
| SFE | mJ/m² | 32.5 | 30.4 | 30.4 | 30.4 | -6.51 | -6.52 | -6.52 | +0.001 | -0.000 | 10 |

Errors are 100 (value − target)/|target|. The two difference columns are 100 (value − LAMMPS)/|LAMMPS|. Limits are the stop-rule limits; * marks a property outside the release stop rule, scored at 5 % from round 13.

## How each column was measured

- **Emulator:** `emulator/Zhou_Mg.json`, from `scripts/emu_eval.py` at the production settings of the fit.
- **LAMMPS:** `campaign/sharedpool_20260923/md_val/Mg_l2_nf02i172_7905802/` (md_validate.py) on the released setfl table. Elastic constants come from ±0.2 % strains. C₁₃ and C₃₃ are recomputed from the same strain-mode energies (`scripts/build_tables.py:hcp_cij_lammps`), and c/a comes from the free box relaxation.
- **iprPy:** `iprpy/Zhou_Mg/`. The elastic constants use strain range 10⁻⁴. The SFE is the basal I2 fault from `stacking_fault_static` (lower of the two basal cuts and shift senses). γ(10-10) is the lower of the two terminations.
