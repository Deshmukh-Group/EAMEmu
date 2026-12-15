# Zhou Cu (fcc): emulator, LAMMPS and iprPy

Released potential `Zhou_Cu` (variant `Cu_latx`). Parameters: [`cdhm_ZJW_Cu.params.json`](../../../../../parameters/cdhm_ZJW_Cu.params.json). Data: [`../per_system/Zhou_Cu.csv`](../per_system/Zhou_Cu.csv).

## Verdict

- **Stop rule:** the worst property uses 0.037 of its limit in LAMMPS, 0.039 in iprPy and 0.035 in the emulator. The binding property in LAMMPS is γ(111) (-0.37 %, limit 10 %).
- **Emulator against LAMMPS:** the largest gap on a fitted property is SFE, +0.040 %. That is 0.004 of its limit.
- **iprPy against LAMMPS:** the largest gap is 0.04 %.
- **Phase check:** the native fcc lattice is 7.7 meV/atom below the nearest competitor in LAMMPS; the emulator gives 7.7 meV/atom.

## Properties

| Property | Unit | Target | Emulator | LAMMPS | iprPy | Emulator err % | LAMMPS err % | iprPy err % | Emulator − LAMMPS % | iprPy − LAMMPS % | Limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a₀ | Å | 3.5986 | 3.5973 | 3.5973 | 3.5973 | -0.04 | -0.04 | -0.04 | +0.000 | +0.000 | 1 |
| E_coh | eV/atom | -3.4900 | -3.4937 | -3.4937 | -3.4937 | -0.10 | -0.10 | -0.10 | +0.000 | +0.000 | 3 |
| C₁₁ | GPa | 176.2 | 176.5 | 176.5 | 176.5 | +0.17 | +0.18 | +0.18 | -0.001 | -0.000 | 5 |
| C₁₂ | GPa | 124.9 | 124.7 | 124.7 | 124.7 | -0.17 | -0.17 | -0.17 | -0.002 | -0.000 | 5 |
| C₄₄ | GPa | 81.8 | 81.6 | 81.6 | 81.6 | -0.17 | -0.18 | -0.18 | +0.001 | -0.000 | 5 |
| γ(100) | J/m² | 1.8920 | 1.8931 | 1.8930 | 1.8930 | +0.06 | +0.05 | +0.05 | +0.007 | -0.000 | 10 |
| γ(110) | J/m² | 2.0124 | 2.0194 | 2.0194 | 2.0194 | +0.35 | +0.35 | +0.35 | +0.001 | -0.000 | 10 |
| γ(111) | J/m² | 1.6941 | 1.6882 | 1.6879 | 1.6879 | -0.35 | -0.37 | -0.37 | +0.020 | -0.000 | 10 |
| E_vac | eV | 1.2800 | 1.2845 | 1.2845 | 1.2849 | +0.35 | +0.35 | +0.39 | -0.000 | +0.035 | 10 |
| SFE | mJ/m² | 45.0 | 45.2 | 45.1 | 45.1 | +0.35 | +0.31 | +0.30 | +0.040 | -0.010 | 10 |

Errors are 100 (value − target)/|target|. The two difference columns are 100 (value − LAMMPS)/|LAMMPS|. Limits are the stop-rule limits; * marks a property outside the release stop rule, scored at 5 % from round 13.

## How each column was measured

- **Emulator:** `emulator/Zhou_Cu.json`, from `scripts/emu_eval.py` at the production settings of the fit.
- **LAMMPS:** `campaign/sharedpool_20260923/md_val/Cu_latx_r15m_600449/` (md_validate.py) on the released setfl table. Elastic constants come from ±0.2 % strains.
- **iprPy:** `iprpy/Zhou_Cu/`. The elastic constants use strain range 10⁻⁴. The SFE is the intrinsic stacking fault on {111} from `stacking_fault_static`.
