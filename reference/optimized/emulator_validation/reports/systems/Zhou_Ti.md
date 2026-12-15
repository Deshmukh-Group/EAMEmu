# Zhou Ti (hcp): emulator, LAMMPS and iprPy

Released potential `Zhou_Ti` (variant `Ti_fullform`). Parameters: [`cdhm_ZJW_Ti.params.json`](../../../../../parameters/cdhm_ZJW_Ti.params.json). Data: [`../per_system/Zhou_Ti.csv`](../per_system/Zhou_Ti.csv).

## Verdict

- **Stop rule:** the worst property uses 1.404 of its limit in LAMMPS, 1.404 in iprPy and 1.373 in the emulator. The binding property in LAMMPS is E_coh (-4.21 %, limit 3 %).
- **Emulator against LAMMPS:** the largest gap on a fitted property is γ(10-10), +1.466 %. That is 0.136 of its limit.
- **iprPy against LAMMPS:** the largest gap is 1.77 %.
- **Phase check:** the native hcp lattice is 8.0 meV/atom below the nearest competitor in LAMMPS; the emulator gives 8.0 meV/atom.
- **hcp elastics outside the release stop rule:** c/a -0.7 % (iprPy vs experiment), C₁₃ -0.7 % (iprPy vs experiment), C₃₃ -5.9 % (iprPy vs experiment). The emulator matches LAMMPS on these within 0.001 %.

## Properties

| Property | Unit | Target | Emulator | LAMMPS | iprPy | Emulator err % | LAMMPS err % | iprPy err % | Emulator − LAMMPS % | iprPy − LAMMPS % | Limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a₀ | Å | 2.9412 | 2.9289 | 2.9289 | 2.9289 | -0.42 | -0.42 | -0.42 | +0.000 | +0.000 | 1 |
| c/a | - | 1.5885 | 1.5776 | 1.5776 | 1.5776 | -0.69 | -0.69 | -0.69 | +0.000 | -0.000 | 5* |
| E_coh | eV/atom | -4.8500 | -5.0498 | -5.0542 | -5.0542 | -4.12 | -4.21 | -4.21 | +0.088 | -0.000 | 3 |
| C₁₁ | GPa | 176.1 | 164.6 | 164.6 | 164.6 | -6.54 | -6.53 | -6.53 | -0.009 | -0.000 | 5 |
| C₁₂ | GPa | 86.9 | 80.9 | 80.9 | 80.9 | -6.87 | -6.86 | -6.86 | -0.006 | -0.000 | 5 |
| C₁₃ | GPa | 68.3 | 67.8 | 67.8 | 67.8 | -0.69 | -0.70 | -0.70 | +0.001 | +0.000 | 5* |
| C₃₃ | GPa | 190.5 | 179.2 | 179.2 | 179.2 | -5.93 | -5.93 | -5.93 | -0.000 | -0.000 | 5* |
| C₄₄ | GPa | 50.8 | 47.3 | 47.3 | 47.3 | -6.86 | -6.86 | -6.86 | -0.001 | -0.000 | 5 |
| γ(0001) | J/m² | 1.9937 | 2.1308 | 2.1308 | 2.1308 | +6.88 | +6.88 | +6.88 | -0.000 | +0.000 | 10 |
| γ(10-10) | J/m² | 2.0598 | 1.9372 | 1.9092 | 1.9091 | -5.96 | -7.31 | -7.32 | +1.466 | -0.001 | 10 |
| E_vac | eV | 2.0300 | 2.1166 | 2.1174 | 2.1550 | +4.27 | +4.31 | +6.16 | -0.039 | +1.774 | 10 |
| SFE | mJ/m² | 309.0 | 287.8 | 287.7 | 287.6 | -6.87 | -6.90 | -6.91 | +0.033 | -0.010 | 10 |

Errors are 100 (value − target)/|target|. The two difference columns are 100 (value − LAMMPS)/|LAMMPS|. Limits are the stop-rule limits; * marks a property outside the release stop rule, scored at 5 % from round 13.

## Gaps above 0.5 %

- **γ(10-10): emulator − LAMMPS +1.47 %; iprPy agrees with LAMMPS (-0.00 %).** Two independent LAMMPS codes agree, so the gap is on the emulator side, in its relaxed-surface calculation for this facet. It uses 0.14 of the 10 % limit.
- **E_vac: emulator − LAMMPS -0.04 %, iprPy − LAMMPS +1.77 %.**

## How each column was measured

- **Emulator:** `emulator/Zhou_Ti.json`, from `scripts/emu_eval.py` at the production settings of the fit.
- **LAMMPS:** `campaign/sharedpool_20260923/md_val/Ti_l2_tq1i23_7881225/` (md_validate.py) on the released setfl table. Elastic constants come from ±0.2 % strains. C₁₃ and C₃₃ are recomputed from the same strain-mode energies (`scripts/build_tables.py:hcp_cij_lammps`), and c/a comes from the free box relaxation.
- **iprPy:** `iprpy/Zhou_Ti/`. The elastic constants use strain range 10⁻⁴. The SFE is the basal I2 fault from `stacking_fault_static` (lower of the two basal cuts and shift senses). γ(10-10) is the lower of the two terminations.
