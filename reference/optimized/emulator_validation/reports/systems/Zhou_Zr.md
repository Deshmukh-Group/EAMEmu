# Zhou Zr (hcp): emulator, LAMMPS and iprPy

Released potential `Zhou_Zr` (variant `Zr_fullform`). Parameters: [`cdhm_ZJW_Zr.params.json`](../../../../../parameters/cdhm_ZJW_Zr.params.json). Data: [`../per_system/Zhou_Zr.csv`](../per_system/Zhou_Zr.csv).

## Verdict

- **Stop rule:** the worst property uses 2.007 of its limit in LAMMPS, 2.007 in iprPy and 2.007 in the emulator. The binding property in LAMMPS is C₄₄ (+10.04 %, limit 5 %).
- **Emulator against LAMMPS:** the largest gap on a fitted property is γ(10-10), +0.064 %. That is 0.006 of its limit.
- **iprPy against LAMMPS:** the largest gap is 0.76 %.
- **Phase check:** the native hcp lattice is 10.0 meV/atom below the nearest competitor in LAMMPS; the emulator gives 10.0 meV/atom.
- **hcp elastics outside the release stop rule:** c/a +0.5 % (iprPy vs experiment), C₁₃ +1.5 % (iprPy vs experiment), C₃₃ -10.0 % (iprPy vs experiment). The emulator matches LAMMPS on these within 0.001 %.

## Properties

| Property | Unit | Target | Emulator | LAMMPS | iprPy | Emulator err % | LAMMPS err % | iprPy err % | Emulator − LAMMPS % | iprPy − LAMMPS % | Limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a₀ | Å | 3.2273 | 3.1996 | 3.1996 | 3.1996 | -0.86 | -0.86 | -0.86 | -0.000 | -0.000 | 1 |
| c/a | - | 1.5925 | 1.6000 | 1.6000 | 1.6000 | +0.47 | +0.47 | +0.47 | +0.000 | -0.000 | 5* |
| E_coh | eV/atom | -6.2500 | -6.2500 | -6.2516 | -6.2516 | -0.00 | -0.03 | -0.03 | +0.026 | +0.000 | 3 |
| C₁₁ | GPa | 155.4 | 139.8 | 139.8 | 139.8 | -10.04 | -10.03 | -10.03 | -0.007 | -0.000 | 5 |
| C₁₂ | GPa | 67.2 | 66.2 | 66.2 | 66.2 | -1.53 | -1.52 | -1.52 | -0.006 | -0.000 | 5 |
| C₁₃ | GPa | 64.6 | 65.6 | 65.6 | 65.6 | +1.55 | +1.54 | +1.54 | +0.001 | -0.000 | 5* |
| C₃₃ | GPa | 172.5 | 155.2 | 155.2 | 155.2 | -10.04 | -10.04 | -10.04 | +0.000 | +0.000 | 5* |
| C₄₄ | GPa | 36.3 | 39.9 | 39.9 | 39.9 | +10.03 | +10.04 | +10.04 | -0.001 | -0.000 | 5 |
| γ(0001) | J/m² | 1.9018 | 2.0926 | 2.0926 | 2.0926 | +10.04 | +10.04 | +10.04 | -0.000 | -0.000 | 10 |
| γ(10-10) | J/m² | 1.9602 | 1.8809 | 1.8797 | 1.8797 | -4.05 | -4.11 | -4.11 | +0.064 | -0.000 | 10 |
| E_vac | eV | 1.9400 | 2.1347 | 2.1355 | 2.1518 | +10.03 | +10.08 | +10.92 | -0.038 | +0.764 | 10 |
| SFE | mJ/m² | 224.0 | 246.5 | 246.5 | 246.5 | +10.03 | +10.03 | +10.03 | +0.005 | -0.001 | 10 |

Errors are 100 (value − target)/|target|. The two difference columns are 100 (value − LAMMPS)/|LAMMPS|. Limits are the stop-rule limits; * marks a property outside the release stop rule, scored at 5 % from round 13.

## Gaps above 0.5 %

- **E_vac: emulator − LAMMPS -0.04 %, iprPy − LAMMPS +0.76 %.**

## How each column was measured

- **Emulator:** `emulator/Zhou_Zr.json`, from `scripts/emu_eval.py` at the production settings of the fit.
- **LAMMPS:** `campaign/sharedpool_20260923/md_val/Zr_l2_zj8i30_7887990/` (md_validate.py) on the released setfl table. Elastic constants come from ±0.2 % strains. C₁₃ and C₃₃ are recomputed from the same strain-mode energies (`scripts/build_tables.py:hcp_cij_lammps`), and c/a comes from the free box relaxation.
- **iprPy:** `iprpy/Zhou_Zr/`. The elastic constants use strain range 10⁻⁴. The SFE is the basal I2 fault from `stacking_fault_static` (lower of the two basal cuts and shift senses). γ(10-10) is the lower of the two terminations.
