# Zhou–Foster–Sills (ZFS): emulator, LAMMPS and iprPy

3 released potentials. Data: [`../../family_ZFS.csv`](../../family_ZFS.csv).

## Released potentials

| Potential | Lattice | Worst/limit: emulator | LAMMPS | iprPy | Largest emulator − LAMMPS % (property) | Largest iprPy − LAMMPS % | Report |
|---|---|---:|---:|---:|---|---:|---|
| ZFS_Cr | bcc | 0.968 | 0.967 | 0.967 | +0.148 (γ(111)) | 0.53 | [ZFS_Cr](../systems/ZFS_Cr.md) |
| ZFS_Fe | bcc | 0.104 | 0.104 | 0.104 | +0.510 (γ(100)) | 0.02 | [ZFS_Fe](../systems/ZFS_Fe.md) |
| ZFS_Ni | fcc | 0.747 | 0.747 | 0.747 | +0.339 (SFE) | 0.16 | [ZFS_Ni](../systems/ZFS_Ni.md) |

Worst/limit is the largest |error|/limit over the stop-rule properties; under 1 passes.

## Emulator − LAMMPS by property, released potentials

| Property | n | Median abs % | Max abs % | Max share of limit |
|---|---:|---:|---:|---:|
| a₀ | 3 | 0.000 | 0.000 | 0.000 |
| E_coh | 3 | 0.000 | 0.000 | 0.000 |
| C₁₁ | 3 | 0.001 | 0.003 | 0.001 |
| C₁₂ | 3 | 0.002 | 0.003 | 0.001 |
| C₄₄ | 3 | 0.002 | 0.010 | 0.002 |
| γ(100) | 3 | 0.013 | 0.510 | 0.051 |
| γ(110) | 3 | 0.050 | 0.109 | 0.011 |
| γ(111) | 3 | 0.148 | 0.347 | 0.035 |
| E_vac | 3 | 0.000 | 0.000 | 0.000 |
| SFE | 3 | 0.001 | 0.339 | 0.033 |

## All LAMMPS-validated candidates of this family (current harness)

26 candidates. The emulator and LAMMPS give the same pass/fail verdict for 21. The disagreements:

| Candidate | Worst/limit: emulator | LAMMPS | Phase margin meV: emulator | LAMMPS |
|---|---:|---:|---:|---:|
| ZFS_Cr_wide_s_r10b_r12m_599106 | 0.999 | 1.008 | 5.0 | 193.2 |
| ZFS_Cr_wide_s_r10b_row10_local | 0.999 | 1.008 | 5.0 | 193.2 |
| ZFS_Cr_wide_s_r10d_r12m_599168 | 0.409 | 1629.514 | 44.5 | 44.5 |
| ZFS_Ni_dopt_dz1000478_local | 0.962 | 1.005 | 15.1 | 15.1 |
| ZFS_Ni_dopt_dz1000481_local | 0.818 | 0.818 | 19.7 | -64.5 |

The top-level report explains each disagreement.
