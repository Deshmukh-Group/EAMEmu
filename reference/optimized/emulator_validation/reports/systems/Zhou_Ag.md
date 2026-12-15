# Zhou Ag (fcc): emulator, LAMMPS and iprPy

Released potential `Zhou_Ag` (variant `Ag_latx`). Parameters: [`cdhm_ZJW_Ag.params.json`](../../../../../parameters/cdhm_ZJW_Ag.params.json). Data: [`../per_system/Zhou_Ag.csv`](../per_system/Zhou_Ag.csv).

## Verdict

- **Stop rule:** the worst property uses 0.021 of its limit in LAMMPS, 0.025 in iprPy and 0.021 in the emulator. The binding property in LAMMPS is C₄₄ (-0.11 %, limit 5 %).
- **Emulator against LAMMPS:** the largest gap on a fitted property is SFE, +0.289 %. That is 0.029 of its limit.
- **iprPy against LAMMPS:** the largest gap is 0.05 %.
- **Phase check:** the native fcc lattice is 2.3 meV/atom below the nearest competitor in LAMMPS; the emulator gives 2.3 meV/atom.

## Properties

| Property | Unit | Target | Emulator | LAMMPS | iprPy | Emulator err % | LAMMPS err % | iprPy err % | Emulator − LAMMPS % | iprPy − LAMMPS % | Limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a₀ | Å | 4.0696 | 4.0688 | 4.0688 | 4.0688 | -0.02 | -0.02 | -0.02 | -0.000 | +0.000 | 1 |
| E_coh | eV/atom | -2.9500 | -2.9482 | -2.9482 | -2.9482 | +0.06 | +0.06 | +0.06 | +0.000 | +0.000 | 3 |
| C₁₁ | GPa | 131.5 | 131.6 | 131.6 | 131.6 | +0.10 | +0.10 | +0.10 | -0.001 | -0.000 | 5 |
| C₁₂ | GPa | 97.3 | 97.2 | 97.2 | 97.2 | -0.10 | -0.10 | -0.10 | -0.001 | -0.000 | 5 |
| C₄₄ | GPa | 51.1 | 51.0 | 51.0 | 51.0 | -0.10 | -0.11 | -0.11 | +0.003 | -0.000 | 5 |
| γ(100) | J/m² | 1.2854 | 1.2880 | 1.2876 | 1.2876 | +0.21 | +0.18 | +0.18 | +0.030 | -0.000 | 10 |
| γ(110) | J/m² | 1.3742 | 1.3714 | 1.3714 | 1.3714 | -0.21 | -0.21 | -0.21 | +0.001 | -0.000 | 10 |
| γ(111) | J/m² | 1.2257 | 1.2232 | 1.2232 | 1.2232 | -0.21 | -0.21 | -0.21 | +0.001 | -0.000 | 10 |
| E_vac | eV | 1.1100 | 1.1123 | 1.1123 | 1.1128 | +0.21 | +0.21 | +0.25 | -0.000 | +0.047 | 10 |
| SFE | mJ/m² | 16.0 | 16.0 | 16.0 | 16.0 | +0.21 | -0.08 | -0.03 | +0.289 | +0.053 | 10 |

Errors are 100 (value − target)/|target|. The two difference columns are 100 (value − LAMMPS)/|LAMMPS|. Limits are the stop-rule limits; * marks a property outside the release stop rule, scored at 5 % from round 13.

## How each column was measured

- **Emulator:** `emulator/Zhou_Ag.json`, from `scripts/emu_eval.py` at the production settings of the fit.
- **LAMMPS:** `campaign/sharedpool_20260923/md_val/Ag_latx_r15m_600453/` (md_validate.py) on the released setfl table. Elastic constants come from ±0.2 % strains.
- **iprPy:** `iprpy/Zhou_Ag/`. The elastic constants use strain range 10⁻⁴. The SFE is the intrinsic stacking fault on {111} from `stacking_fault_static`.
