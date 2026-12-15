# ZFS Cr (bcc): emulator, LAMMPS and iprPy

Released potential `ZFS_Cr` (variant `ZFS_Cr_xdens`). Parameters: [`cdhm_ZFS_Cr.params.json`](../../../../../ZFS/parameters/cdhm_ZFS_Cr.params.json). Data: [`../per_system/ZFS_Cr.csv`](../per_system/ZFS_Cr.csv).

## Verdict

- **Stop rule:** the worst property uses 0.967 of its limit in LAMMPS, 0.967 in iprPy and 0.968 in the emulator. The binding property in LAMMPS is C₁₂ (+4.84 %, limit 5 %).
- **Emulator against LAMMPS:** the largest gap on a fitted property is γ(111), +0.148 %. That is 0.016 of its limit.
- **iprPy against LAMMPS:** the largest gap is 0.53 %.
- **Phase check:** the native bcc lattice is 45.4 meV/atom below the nearest competitor in LAMMPS; the emulator gives 45.4 meV/atom.

## Properties

| Property | Unit | Target | Emulator | LAMMPS | iprPy | Emulator err % | LAMMPS err % | iprPy err % | Emulator − LAMMPS % | iprPy − LAMMPS % | Limit % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a₀ | Å | 2.8700 | 2.8926 | 2.8926 | 2.8926 | +0.79 | +0.79 | +0.79 | +0.000 | -0.000 | 1 |
| E_coh | eV/atom | -4.1000 | -4.0460 | -4.0460 | -4.0460 | +1.32 | +1.32 | +1.32 | -0.000 | +0.000 | 3 |
| C₁₁ | GPa | 350.0 | 353.4 | 353.4 | 353.4 | +0.96 | +0.96 | +0.96 | -0.000 | -0.000 | 5 |
| C₁₂ | GPa | 67.8 | 71.1 | 71.1 | 71.1 | +4.84 | +4.84 | +4.83 | +0.003 | -0.000 | 5 |
| C₄₄ | GPa | 100.8 | 95.9 | 95.9 | 95.9 | -4.84 | -4.83 | -4.83 | -0.010 | -0.000 | 5 |
| γ(100) | J/m² | 2.5640 | 2.3905 | 2.3905 | 2.3905 | -6.77 | -6.77 | -6.77 | +0.000 | -0.000 | 10 |
| γ(110) | J/m² | 2.2598 | 2.1069 | 2.1069 | 2.1069 | -6.76 | -6.77 | -6.77 | +0.000 | -0.000 | 10 |
| γ(111) | J/m² | 2.4252 | 2.5893 | 2.5855 | 2.5890 | +6.77 | +6.61 | +6.75 | +0.148 | +0.135 | 10 |
| E_vac | eV | 2.2700 | 2.2566 | 2.2566 | 2.2686 | -0.59 | -0.59 | -0.06 | +0.000 | +0.533 | 10 |
| SFE | mJ/m² | 1630.0 | 1569.5 | 1569.5 | 1569.5 | -3.71 | -3.71 | -3.71 | +0.001 | +0.001 | 10 |

Errors are 100 (value − target)/|target|. The two difference columns are 100 (value − LAMMPS)/|LAMMPS|. Limits are the stop-rule limits; * marks a property outside the release stop rule, scored at 5 % from round 13.

## Gaps above 0.5 %

- **E_vac: emulator − LAMMPS +0.00 %, iprPy − LAMMPS +0.53 %.**

## How each column was measured

- **Emulator:** `emulator/ZFS_Cr.json`, from `scripts/emu_eval.py` at the production settings of the fit.
- **LAMMPS:** `campaign/sharedpool_20260923/refit/Cr/md_val/cr3_0_owl/` (md_validate.py) on the released setfl table. Elastic constants come from ±0.2 % strains.
- **iprPy:** `iprpy/ZFS_Cr/`. The elastic constants use strain range 10⁻⁴. The SFE is the unstable stacking fault on {110}<111> from `stacking_fault_static` (maximum over shift 6/16, 7/16 and 8/16 of a/2⟨111⟩).
