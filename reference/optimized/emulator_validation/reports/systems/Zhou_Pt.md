# Zhou Pt (fcc): emulator, LAMMPS and iprPy

Released potential `Zhou_Pt` (variant `Pt_fullform2`). Parameters: [`cdhm_ZJW_Pt.params.json`](../../../../../parameters/cdhm_ZJW_Pt.params.json). Data: [`../per_system/Zhou_Pt.csv`](../per_system/Zhou_Pt.csv).

## Verdict

- **Stop rule:** the worst property uses 0.641 of its limit in LAMMPS, 0.641 in iprPy and 0.641 in the emulator. The binding property in LAMMPS is C₁₁ (-3.21 %, limit 5 %).
- **Emulator against LAMMPS:** the largest gap on a fitted property is SFE, +0.281 %. That is 0.028 of its limit.
- **iprPy against LAMMPS:** the largest gap is 0.23 %.
- **Phase check:** the native fcc lattice is 39.0 meV/atom below the nearest competitor in LAMMPS; the emulator gives 39.0 meV/atom.

## Properties

| Property | Unit | Target | Emulator | LAMMPS | iprPy | Emulator err % | LAMMPS err % | iprPy err % | Emulator − LAMMPS % | iprPy − LAMMPS % | Limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a₀ | Å | 3.9166 | 3.9166 | 3.9166 | 3.9166 | +0.00 | +0.00 | +0.00 | +0.000 | -0.000 | 1 |
| E_coh | eV/atom | -5.8400 | -5.8400 | -5.8400 | -5.8400 | -0.00 | -0.00 | -0.00 | +0.000 | +0.000 | 3 |
| C₁₁ | GPa | 358.0 | 346.5 | 346.5 | 346.5 | -3.21 | -3.21 | -3.21 | +0.000 | -0.000 | 5 |
| C₁₂ | GPa | 254.0 | 261.4 | 261.4 | 261.4 | +2.92 | +2.92 | +2.92 | +0.000 | +0.000 | 5 |
| C₄₄ | GPa | 77.4 | 79.0 | 79.0 | 79.0 | +2.11 | +2.11 | +2.11 | -0.002 | -0.000 | 5 |
| γ(100) | J/m² | 2.8857 | 2.7007 | 2.7006 | 2.7006 | -6.41 | -6.41 | -6.41 | +0.001 | -0.000 | 10 |
| γ(110) | J/m² | 2.6335 | 2.8024 | 2.8016 | 2.8016 | +6.41 | +6.38 | +6.38 | +0.027 | -0.000 | 10 |
| γ(111) | J/m² | 2.3171 | 2.4657 | 2.4657 | 2.4657 | +6.41 | +6.41 | +6.41 | +0.001 | -0.000 | 10 |
| E_vac | eV | 1.3500 | 1.3500 | 1.3500 | 1.3525 | +0.00 | +0.00 | +0.19 | +0.000 | +0.187 | 10 |
| SFE | mJ/m² | 286.0 | 286.0 | 285.2 | 284.5 | +0.00 | -0.28 | -0.51 | +0.281 | -0.232 | 10 |

Errors are 100 (value − target)/|target|. The two difference columns are 100 (value − LAMMPS)/|LAMMPS|. Limits are the stop-rule limits; * marks a property outside the release stop rule, scored at 5 % from round 13.

## How each column was measured

- **Emulator:** `emulator/Zhou_Pt.json`, from `scripts/emu_eval.py` at the production settings of the fit.
- **LAMMPS:** `campaign/sharedpool_20260923/md_val/Pt_l2_pk1i124_7894786/` (md_validate.py) on the released setfl table. Elastic constants come from ±0.2 % strains.
- **iprPy:** `iprpy/Zhou_Pt/`. The elastic constants use strain range 10⁻⁴. The SFE is the intrinsic stacking fault on {111} from `stacking_fault_static`.
