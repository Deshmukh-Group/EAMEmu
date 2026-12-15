# Zhou Fe (bcc): emulator, LAMMPS and iprPy

Released potential `Zhou_Fe` (variant `Fe_cauchy`). Parameters: [`cdhm_ZJW_Fe.params.json`](../../../../../parameters/cdhm_ZJW_Fe.params.json). Data: [`../per_system/Zhou_Fe.csv`](../per_system/Zhou_Fe.csv).

## Verdict

- **Stop rule:** the worst property uses 0.188 of its limit in LAMMPS, 0.188 in iprPy and 0.184 in the emulator. The binding property in LAMMPS is γ(111) (-1.88 %, limit 10 %).
- **Emulator against LAMMPS:** the largest gap on a fitted property is γ(111), +0.045 %. That is 0.004 of its limit.
- **iprPy against LAMMPS:** the largest gap is 0.02 %.
- **Phase check:** the native bcc lattice is 76.8 meV/atom below the nearest competitor in LAMMPS; the emulator gives 76.8 meV/atom.

## Properties

| Property | Unit | Target | Emulator | LAMMPS | iprPy | Emulator err % | LAMMPS err % | iprPy err % | Emulator − LAMMPS % | iprPy − LAMMPS % | Limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a₀ | Å | 2.8554 | 2.8554 | 2.8553 | 2.8553 | -0.00 | -0.00 | -0.00 | +0.003 | -0.000 | 1 |
| E_coh | eV/atom | -4.2800 | -4.2800 | -4.2801 | -4.2801 | -0.00 | -0.00 | -0.00 | +0.002 | -0.000 | 3 |
| C₁₁ | GPa | 243.1 | 243.1 | 243.1 | 243.1 | -0.00 | -0.01 | -0.01 | +0.012 | +0.000 | 5 |
| C₁₂ | GPa | 138.1 | 138.1 | 138.1 | 138.1 | -0.00 | +0.01 | +0.01 | -0.014 | -0.000 | 5 |
| C₄₄ | GPa | 121.9 | 121.9 | 121.9 | 121.9 | -0.00 | -0.01 | -0.01 | +0.009 | -0.000 | 5 |
| γ(100) | J/m² | 2.3906 | 2.3906 | 2.3908 | 2.3908 | +0.00 | +0.01 | +0.01 | -0.010 | -0.000 | 10 |
| γ(110) | J/m² | 2.3406 | 2.3407 | 2.3411 | 2.3411 | +0.00 | +0.02 | +0.02 | -0.019 | -0.000 | 10 |
| γ(111) | J/m² | 2.6113 | 2.5633 | 2.5621 | 2.5621 | -1.84 | -1.88 | -1.88 | +0.045 | -0.000 | 10 |
| E_vac | eV | 1.8000 | 1.8000 | 1.7997 | 1.8001 | +0.00 | -0.01 | +0.01 | +0.015 | +0.019 | 10 |
| SFE | mJ/m² | 1013.3 | 1013.3 | 1013.3 | 1013.3 | -0.00 | -0.00 | -0.00 | +0.003 | -0.000 | 10 |

Errors are 100 (value − target)/|target|. The two difference columns are 100 (value − LAMMPS)/|LAMMPS|. Limits are the stop-rule limits; * marks a property outside the release stop rule, scored at 5 % from round 13.

## How each column was measured

- **Emulator:** `emulator/Zhou_Fe.json`, from `scripts/emu_eval.py` at the production settings of the fit.
- **LAMMPS:** `campaign/sharedpool_20260923/md_val/Fe_r962_cauchy/` (md_validate.py) on the released setfl table. Elastic constants come from ±0.2 % strains.
- **iprPy:** `iprpy/Zhou_Fe/`. The elastic constants use strain range 10⁻⁴. The SFE is the unstable stacking fault on {110}<111> from `stacking_fault_static` (maximum over shift 6/16, 7/16 and 8/16 of a/2⟨111⟩).
