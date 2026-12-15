# Zhou Ta (bcc): emulator, LAMMPS and iprPy

Released potential `Zhou_Ta` (variant `Ta_latx`). Parameters: [`cdhm_ZJW_Ta.params.json`](../../../../../parameters/cdhm_ZJW_Ta.params.json). Data: [`../per_system/Zhou_Ta.csv`](../per_system/Zhou_Ta.csv).

## Verdict

- **Stop rule:** the worst property uses 0.186 of its limit in LAMMPS, 0.186 in iprPy and 0.177 in the emulator. The binding property in LAMMPS is SFE (-1.86 %, limit 10 %).
- **Emulator against LAMMPS:** the largest gap on a fitted property is γ(111), +0.144 %. That is 0.015 of its limit.
- **iprPy against LAMMPS:** the largest gap is 0.02 %.
- **Phase check:** the native bcc lattice is 1.5 meV/atom below the nearest competitor in LAMMPS; the emulator gives 1.5 meV/atom.

## Properties

| Property | Unit | Target | Emulator | LAMMPS | iprPy | Emulator err % | LAMMPS err % | iprPy err % | Emulator − LAMMPS % | iprPy − LAMMPS % | Limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a₀ | Å | 3.2976 | 3.2917 | 3.2917 | 3.2917 | -0.18 | -0.18 | -0.18 | +0.000 | -0.000 | 1 |
| E_coh | eV/atom | -8.1000 | -8.0569 | -8.0569 | -8.0569 | +0.53 | +0.53 | +0.53 | +0.000 | -0.000 | 3 |
| C₁₁ | GPa | 266.3 | 268.7 | 268.7 | 268.7 | +0.89 | +0.89 | +0.89 | -0.002 | -0.000 | 5 |
| C₁₂ | GPa | 158.2 | 156.8 | 156.8 | 156.8 | -0.89 | -0.89 | -0.89 | -0.001 | -0.000 | 5 |
| C₄₄ | GPa | 87.4 | 88.1 | 88.1 | 88.1 | +0.89 | +0.88 | +0.88 | +0.005 | -0.000 | 5 |
| γ(100) | J/m² | 2.9587 | 2.9112 | 2.9112 | 2.9112 | -1.61 | -1.61 | -1.61 | -0.000 | -0.000 | 10 |
| γ(110) | J/m² | 2.8046 | 2.7548 | 2.7545 | 2.7545 | -1.77 | -1.78 | -1.78 | +0.010 | -0.000 | 10 |
| γ(111) | J/m² | 3.2334 | 3.2908 | 3.2861 | 3.2861 | +1.77 | +1.63 | +1.63 | +0.144 | -0.000 | 10 |
| E_vac | eV | 3.1000 | 3.1550 | 3.1550 | 3.1557 | +1.77 | +1.77 | +1.80 | +0.000 | +0.021 | 10 |
| SFE | mJ/m² | 718.1 | 705.4 | 704.8 | 704.8 | -1.77 | -1.86 | -1.86 | +0.086 | -0.000 | 10 |

Errors are 100 (value − target)/|target|. The two difference columns are 100 (value − LAMMPS)/|LAMMPS|. Limits are the stop-rule limits; * marks a property outside the release stop rule, scored at 5 % from round 13.

## How each column was measured

- **Emulator:** `emulator/Zhou_Ta.json`, from `scripts/emu_eval.py` at the production settings of the fit.
- **LAMMPS:** `campaign/sharedpool_20260923/md_val/Ta_latx_r15m_600450/` (md_validate.py) on the released setfl table. Elastic constants come from ±0.2 % strains.
- **iprPy:** `iprpy/Zhou_Ta/`. The elastic constants use strain range 10⁻⁴. The SFE is the unstable stacking fault on {110}<111> from `stacking_fault_static` (maximum over shift 6/16, 7/16 and 8/16 of a/2⟨111⟩).
