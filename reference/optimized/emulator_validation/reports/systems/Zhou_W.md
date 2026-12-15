# Zhou W (bcc): emulator, LAMMPS and iprPy

Released potential `Zhou_W` (variant `W_fullform`). Parameters: [`cdhm_ZJW_W.params.json`](../../../../../parameters/cdhm_ZJW_W.params.json). Data: [`../per_system/Zhou_W.csv`](../per_system/Zhou_W.csv).

## Verdict

- **Stop rule:** the worst property uses 0.868 of its limit in LAMMPS, 0.868 in iprPy and 0.868 in the emulator. The binding property in LAMMPS is a₀ (+0.87 %, limit 1 %).
- **Emulator against LAMMPS:** the largest gap on a fitted property is γ(111), +0.133 %. That is 0.014 of its limit.
- **iprPy against LAMMPS:** the largest gap is 0.02 %.
- **Phase check:** the native bcc lattice is 228.4 meV/atom below the nearest competitor in LAMMPS; the emulator gives 228.4 meV/atom.

## Properties

| Property | Unit | Target | Emulator | LAMMPS | iprPy | Emulator err % | LAMMPS err % | iprPy err % | Emulator − LAMMPS % | iprPy − LAMMPS % | Limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a₀ | Å | 3.1615 | 3.1889 | 3.1889 | 3.1889 | +0.87 | +0.87 | +0.87 | +0.000 | -0.000 | 1 |
| E_coh | eV/atom | -8.9000 | -8.6683 | -8.6683 | -8.6683 | +2.60 | +2.60 | +2.60 | +0.000 | -0.000 | 3 |
| C₁₁ | GPa | 532.5 | 509.4 | 509.4 | 509.4 | -4.34 | -4.34 | -4.34 | -0.001 | -0.000 | 5 |
| C₁₂ | GPa | 204.9 | 210.2 | 210.2 | 210.2 | +2.54 | +2.54 | +2.54 | +0.000 | +0.000 | 5 |
| C₄₄ | GPa | 163.1 | 156.6 | 156.6 | 156.6 | -3.98 | -3.98 | -3.98 | +0.000 | +0.000 | 5 |
| γ(100) | J/m² | 3.8604 | 3.6926 | 3.6926 | 3.6926 | -4.35 | -4.35 | -4.35 | +0.000 | -0.000 | 10 |
| γ(110) | J/m² | 3.1520 | 3.0152 | 3.0152 | 3.0152 | -4.34 | -4.34 | -4.34 | +0.001 | -0.000 | 10 |
| γ(111) | J/m² | 3.3835 | 3.5351 | 3.5305 | 3.5305 | +4.48 | +4.34 | +4.34 | +0.133 | -0.000 | 10 |
| E_vac | eV | 3.8500 | 3.6829 | 3.6829 | 3.6837 | -4.34 | -4.34 | -4.32 | +0.000 | +0.020 | 10 |
| SFE | mJ/m² | 1779.4 | 1736.2 | 1736.1 | 1736.0 | -2.42 | -2.43 | -2.44 | +0.009 | -0.002 | 10 |

Errors are 100 (value − target)/|target|. The two difference columns are 100 (value − LAMMPS)/|LAMMPS|. Limits are the stop-rule limits; * marks a property outside the release stop rule, scored at 5 % from round 13.

## How each column was measured

- **Emulator:** `emulator/Zhou_W.json`, from `scripts/emu_eval.py` at the production settings of the fit.
- **LAMMPS:** `campaign/sharedpool_20260923/md_val/W_l2_wa49_7880738/` (md_validate.py) on the released setfl table. Elastic constants come from ±0.2 % strains.
- **iprPy:** `iprpy/Zhou_W/`. The elastic constants use strain range 10⁻⁴. The SFE is the unstable stacking fault on {110}<111> from `stacking_fault_static` (maximum over shift 6/16, 7/16 and 8/16 of a/2⟨111⟩).
