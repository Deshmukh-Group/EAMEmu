# Zhou Pd (fcc): emulator, LAMMPS and iprPy

Released potential `Zhou_Pd` (variant `Pd_latx`). Parameters: [`cdhm_ZJW_Pd.params.json`](../../../../../parameters/cdhm_ZJW_Pd.params.json). Data: [`../per_system/Zhou_Pd.csv`](../per_system/Zhou_Pd.csv).

## Verdict

- **Stop rule:** the worst property uses 0.261 of its limit in LAMMPS, 0.266 in iprPy and 0.248 in the emulator. The binding property in LAMMPS is SFE (-2.61 %, limit 10 %).
- **Emulator against LAMMPS:** the largest gap on a fitted property is SFE, +0.138 %. That is 0.013 of its limit.
- **iprPy against LAMMPS:** the largest gap is 0.06 %.
- **Phase check:** the native fcc lattice is 23.9 meV/atom below the nearest competitor in LAMMPS; the emulator gives 23.9 meV/atom.

## Properties

| Property | Unit | Target | Emulator | LAMMPS | iprPy | Emulator err % | LAMMPS err % | iprPy err % | Emulator − LAMMPS % | iprPy − LAMMPS % | Limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a₀ | Å | 3.8762 | 3.8858 | 3.8858 | 3.8858 | +0.25 | +0.25 | +0.25 | -0.000 | -0.000 | 1 |
| E_coh | eV/atom | -3.8900 | -3.9114 | -3.9114 | -3.9114 | -0.55 | -0.55 | -0.55 | +0.000 | +0.000 | 3 |
| C₁₁ | GPa | 234.1 | 231.2 | 231.2 | 231.2 | -1.24 | -1.24 | -1.24 | +0.001 | +0.000 | 5 |
| C₁₂ | GPa | 176.1 | 178.3 | 178.3 | 178.3 | +1.24 | +1.24 | +1.24 | +0.001 | +0.000 | 5 |
| C₄₄ | GPa | 71.2 | 72.1 | 72.1 | 72.1 | +1.24 | +1.24 | +1.24 | -0.000 | -0.000 | 5 |
| γ(100) | J/m² | 2.1396 | 2.0866 | 2.0866 | 2.0866 | -2.48 | -2.48 | -2.48 | +0.000 | -0.000 | 10 |
| γ(110) | J/m² | 2.2075 | 2.2489 | 2.2489 | 2.2489 | +1.88 | +1.88 | +1.88 | -0.000 | -0.000 | 10 |
| γ(111) | J/m² | 1.8767 | 1.9232 | 1.9232 | 1.9232 | +2.48 | +2.48 | +2.48 | +0.000 | -0.000 | 10 |
| E_vac | eV | 1.7000 | 1.6579 | 1.6579 | 1.6588 | -2.48 | -2.48 | -2.42 | -0.000 | +0.058 | 10 |
| SFE | mJ/m² | 136.0 | 132.6 | 132.4 | 132.4 | -2.48 | -2.61 | -2.66 | +0.138 | -0.050 | 10 |

Errors are 100 (value − target)/|target|. The two difference columns are 100 (value − LAMMPS)/|LAMMPS|. Limits are the stop-rule limits; * marks a property outside the release stop rule, scored at 5 % from round 13.

## How each column was measured

- **Emulator:** `emulator/Zhou_Pd.json`, from `scripts/emu_eval.py` at the production settings of the fit.
- **LAMMPS:** `campaign/sharedpool_20260923/md_val/Pd_latx_r15m_600455/` (md_validate.py) on the released setfl table. Elastic constants come from ±0.2 % strains.
- **iprPy:** `iprpy/Zhou_Pd/`. The elastic constants use strain range 10⁻⁴. The SFE is the intrinsic stacking fault on {111} from `stacking_fault_static`.
