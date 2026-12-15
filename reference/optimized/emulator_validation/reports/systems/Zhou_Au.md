# Zhou Au (fcc): emulator, LAMMPS and iprPy

Released potential `Zhou_Au` (variant `Au_latx`). Parameters: [`cdhm_ZJW_Au.params.json`](../../../../../parameters/cdhm_ZJW_Au.params.json). Data: [`../per_system/Zhou_Au.csv`](../per_system/Zhou_Au.csv).

## Verdict

- **Stop rule:** the worst property uses 0.313 of its limit in LAMMPS, 0.313 in iprPy and 0.306 in the emulator. The binding property in LAMMPS is γ(100) (-3.13 %, limit 10 %).
- **Emulator against LAMMPS:** the largest gap on a fitted property is γ(110), +0.276 %. That is 0.028 of its limit.
- **iprPy against LAMMPS:** the largest gap is 0.25 %.
- **Phase check:** the native fcc lattice is 5.2 meV/atom below the nearest competitor in LAMMPS; the emulator gives 5.2 meV/atom.

## Properties

| Property | Unit | Target | Emulator | LAMMPS | iprPy | Emulator err % | LAMMPS err % | iprPy err % | Emulator − LAMMPS % | iprPy − LAMMPS % | Limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a₀ | Å | 4.0672 | 4.0548 | 4.0548 | 4.0548 | -0.31 | -0.31 | -0.31 | +0.000 | +0.000 | 1 |
| E_coh | eV/atom | -3.8100 | -3.7758 | -3.7758 | -3.7758 | +0.90 | +0.90 | +0.90 | -0.000 | -0.000 | 3 |
| C₁₁ | GPa | 201.6 | 198.5 | 198.6 | 198.6 | -1.53 | -1.53 | -1.53 | -0.003 | -0.000 | 5 |
| C₁₂ | GPa | 169.7 | 172.3 | 172.3 | 172.3 | +1.53 | +1.53 | +1.53 | -0.005 | -0.000 | 5 |
| C₄₄ | GPa | 45.4 | 44.7 | 44.7 | 44.7 | -1.53 | -1.53 | -1.53 | -0.001 | +0.000 | 5 |
| γ(100) | J/m² | 1.7108 | 1.6585 | 1.6573 | 1.6573 | -3.06 | -3.13 | -3.13 | +0.068 | -0.000 | 10 |
| γ(110) | J/m² | 1.7892 | 1.8013 | 1.7964 | 1.7964 | +0.68 | +0.40 | +0.40 | +0.276 | -0.000 | 10 |
| γ(111) | J/m² | 1.4750 | 1.4982 | 1.4972 | 1.4972 | +1.58 | +1.51 | +1.51 | +0.065 | -0.000 | 10 |
| E_vac | eV | 0.9300 | 0.9442 | 0.9442 | 0.9466 | +1.53 | +1.53 | +1.78 | +0.000 | +0.247 | 10 |
| SFE | mJ/m² | 33.0 | 34.0 | 34.0 | 34.0 | +3.06 | +2.94 | +2.95 | +0.118 | +0.013 | 10 |

Errors are 100 (value − target)/|target|. The two difference columns are 100 (value − LAMMPS)/|LAMMPS|. Limits are the stop-rule limits; * marks a property outside the release stop rule, scored at 5 % from round 13.

## How each column was measured

- **Emulator:** `emulator/Zhou_Au.json`, from `scripts/emu_eval.py` at the production settings of the fit.
- **LAMMPS:** `campaign/sharedpool_20260923/md_val/Au_latx_r15m_600626/` (md_validate.py) on the released setfl table. Elastic constants come from ±0.2 % strains.
- **iprPy:** `iprpy/Zhou_Au/`. The elastic constants use strain range 10⁻⁴. The SFE is the intrinsic stacking fault on {111} from `stacking_fault_static`.
