# Zhou Al (fcc): emulator, LAMMPS and iprPy

Released potential `Zhou_Al` (variant `Al_latx`). Parameters: [`cdhm_ZJW_Al.params.json`](../../../../../parameters/cdhm_ZJW_Al.params.json). Data: [`../per_system/Zhou_Al.csv`](../per_system/Zhou_Al.csv).

## Verdict

- **Stop rule:** the worst property uses 0.454 of its limit in LAMMPS, 0.658 in iprPy and 0.440 in the emulator. The binding property in LAMMPS is SFE (-4.54 %, limit 10 %).
- **Emulator against LAMMPS:** the largest gap on a fitted property is SFE, +0.150 %. That is 0.014 of its limit.
- **iprPy against LAMMPS:** the largest gap is 2.14 %.
- **Phase check:** the native fcc lattice is 17.4 meV/atom below the nearest competitor in LAMMPS; the emulator gives 17.4 meV/atom.

## Properties

| Property | Unit | Target | Emulator | LAMMPS | iprPy | Emulator err % | LAMMPS err % | iprPy err % | Emulator − LAMMPS % | iprPy − LAMMPS % | Limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a₀ | Å | 4.0494 | 4.0316 | 4.0316 | 4.0316 | -0.44 | -0.44 | -0.44 | +0.000 | +0.000 | 1 |
| E_coh | eV/atom | -3.3900 | -3.4345 | -3.4345 | -3.4345 | -1.31 | -1.31 | -1.31 | +0.000 | +0.000 | 3 |
| C₁₁ | GPa | 114.3 | 111.8 | 111.8 | 111.8 | -2.20 | -2.20 | -2.20 | -0.002 | -0.000 | 5 |
| C₁₂ | GPa | 61.9 | 63.1 | 63.1 | 63.1 | +1.84 | +1.84 | +1.84 | -0.001 | -0.000 | 5 |
| C₄₄ | GPa | 31.6 | 32.3 | 32.3 | 32.3 | +2.20 | +2.20 | +2.20 | -0.003 | -0.000 | 5 |
| γ(100) | J/m² | 1.2674 | 1.2117 | 1.2115 | 1.2115 | -4.40 | -4.41 | -4.41 | +0.012 | -0.000 | 10 |
| γ(110) | J/m² | 1.3533 | 1.3008 | 1.3008 | 1.3008 | -3.88 | -3.88 | -3.88 | +0.001 | -0.000 | 10 |
| γ(111) | J/m² | 1.1014 | 1.1499 | 1.1498 | 1.1498 | +4.40 | +4.39 | +4.39 | +0.010 | -0.000 | 10 |
| E_vac | eV | 0.6700 | 0.6995 | 0.6995 | 0.6999 | +4.40 | +4.40 | +4.46 | -0.000 | +0.059 | 10 |
| SFE | mJ/m² | 127.0 | 121.4 | 121.2 | 118.6 | -4.40 | -4.54 | -6.58 | +0.150 | -2.139 | 10 |

Errors are 100 (value − target)/|target|. The two difference columns are 100 (value − LAMMPS)/|LAMMPS|. Limits are the stop-rule limits; * marks a property outside the release stop rule, scored at 5 % from round 13.

## Gaps above 0.5 %

- **SFE: emulator − LAMMPS +0.15 %, iprPy − LAMMPS -2.14 %.** The relaxed fault energy converges slowly with cell thickness. LAMMPS gives 121.65 and 121.44 mJ/m² at thicknesses z and 2z and reports the extrapolation 121.23. The emulator extrapolates from 8 and 16 relaxed layers. iprPy uses one slab with free surfaces (3 × 3 × 8 cells) and relaxes atoms normal to the fault only.

## How each column was measured

- **Emulator:** `emulator/Zhou_Al.json`, from `scripts/emu_eval.py` at the production settings of the fit.
- **LAMMPS:** `campaign/sharedpool_20260923/md_val/Al_latx_r15m_600454/` (md_validate.py) on the released setfl table. Elastic constants come from ±0.2 % strains.
- **iprPy:** `iprpy/Zhou_Al/`. The elastic constants use strain range 10⁻⁴. The SFE is the intrinsic stacking fault on {111} from `stacking_fault_static`.
