# Zhou–Wadley–Johnson (Zhou): emulator, LAMMPS and iprPy

16 released potentials. Data: [`../../family_Zhou.csv`](../../family_Zhou.csv).

## Released potentials

| Potential | Lattice | Worst/limit: emulator | LAMMPS | iprPy | Largest emulator − LAMMPS % (property) | Largest iprPy − LAMMPS % | Report |
|---|---|---:|---:|---:|---|---:|---|
| Zhou_Ag | fcc | 0.021 | 0.021 | 0.025 | +0.289 (SFE) | 0.05 | [Zhou_Ag](../systems/Zhou_Ag.md) |
| Zhou_Al | fcc | 0.440 | 0.454 | 0.658 | +0.150 (SFE) | 2.14 | [Zhou_Al](../systems/Zhou_Al.md) |
| Zhou_Au | fcc | 0.306 | 0.313 | 0.313 | +0.276 (γ(110)) | 0.25 | [Zhou_Au](../systems/Zhou_Au.md) |
| Zhou_Co | hcp | 0.878 | 0.878 | 0.878 | -0.011 (E_vac) | 0.06 | [Zhou_Co](../systems/Zhou_Co.md) |
| Zhou_Cu | fcc | 0.035 | 0.037 | 0.039 | +0.040 (SFE) | 0.04 | [Zhou_Cu](../systems/Zhou_Cu.md) |
| Zhou_Fe | bcc | 0.184 | 0.188 | 0.188 | +0.045 (γ(111)) | 0.02 | [Zhou_Fe](../systems/Zhou_Fe.md) |
| Zhou_Mg | hcp | 2.898 | 2.898 | 2.898 | -0.006 (E_vac) | 0.04 | [Zhou_Mg](../systems/Zhou_Mg.md) |
| Zhou_Mo | bcc | 0.493 | 0.493 | 0.493 | +0.053 (γ(111)) | 0.04 | [Zhou_Mo](../systems/Zhou_Mo.md) |
| Zhou_Ni | fcc | 0.254 | 0.276 | 0.285 | +0.223 (SFE) | 0.09 | [Zhou_Ni](../systems/Zhou_Ni.md) |
| Zhou_Pb | fcc | 0.723 | 0.727 | 0.733 | +0.047 (SFE) | 0.09 | [Zhou_Pb](../systems/Zhou_Pb.md) |
| Zhou_Pd | fcc | 0.248 | 0.261 | 0.266 | +0.138 (SFE) | 0.06 | [Zhou_Pd](../systems/Zhou_Pd.md) |
| Zhou_Pt | fcc | 0.641 | 0.641 | 0.641 | +0.281 (SFE) | 0.23 | [Zhou_Pt](../systems/Zhou_Pt.md) |
| Zhou_Ta | bcc | 0.177 | 0.186 | 0.186 | +0.144 (γ(111)) | 0.02 | [Zhou_Ta](../systems/Zhou_Ta.md) |
| Zhou_Ti | hcp | 1.373 | 1.404 | 1.404 | +1.466 (γ(10-10)) | 1.77 | [Zhou_Ti](../systems/Zhou_Ti.md) |
| Zhou_W | bcc | 0.868 | 0.868 | 0.868 | +0.133 (γ(111)) | 0.02 | [Zhou_W](../systems/Zhou_W.md) |
| Zhou_Zr | hcp | 2.007 | 2.007 | 2.007 | +0.064 (γ(10-10)) | 0.76 | [Zhou_Zr](../systems/Zhou_Zr.md) |

Worst/limit is the largest |error|/limit over the stop-rule properties; under 1 passes.

## Emulator − LAMMPS by property, released potentials

| Property | n | Median abs % | Max abs % | Max share of limit |
|---|---:|---:|---:|---:|
| a₀ | 16 | 0.000 | 0.003 | 0.003 |
| c/a | 4 | 0.000 | 0.000 | 0.000 |
| E_coh | 16 | 0.000 | 0.088 | 0.030 |
| C₁₁ | 16 | 0.001 | 0.012 | 0.002 |
| C₁₂ | 16 | 0.001 | 0.014 | 0.003 |
| C₁₃ | 4 | 0.001 | 0.002 | 0.000 |
| C₃₃ | 4 | 0.000 | 0.001 | 0.000 |
| C₄₄ | 16 | 0.002 | 0.009 | 0.002 |
| γ(100) | 12 | 0.007 | 0.068 | 0.007 |
| γ(110) | 12 | 0.001 | 0.276 | 0.028 |
| γ(111) | 12 | 0.015 | 0.144 | 0.015 |
| γ(0001) | 4 | 0.000 | 0.000 | 0.000 |
| γ(10-10) | 4 | 0.037 | 1.466 | 0.136 |
| E_vac | 16 | 0.000 | 0.039 | 0.004 |
| SFE | 16 | 0.043 | 0.289 | 0.029 |

## All LAMMPS-validated candidates of this family (current harness)

296 candidates. The emulator and LAMMPS give the same pass/fail verdict for 283. The disagreements:

| Candidate | Worst/limit: emulator | LAMMPS | Phase margin meV: emulator | LAMMPS |
|---|---:|---:|---:|---:|
| Mg_t4_r24m6a_988856 | 0.903 | 2.732 | 8.2 | 8.2 |
| Mo_r964_cauchy | 0.716 | 1.414 | 131.1 | 131.1 |
| Pt_l2_sra9_7879486 | 0.584 | 1.450 | 51.3 | 51.3 |
| Ti_free_r4d_597536 | 0.643 | 1.019 | 1.5 | 1.5 |
| Ti_free_r6c_597569 | 0.643 | 1.019 | 1.5 | 1.5 |
| Ti_free_r6m_598503 | 0.658 | 1.109 | 1.5 | 1.5 |
| Ti_free_trim_r8m_598515 | 0.658 | 1.108 | 1.5 | 1.5 |
| Ti_free_trim_s2_r8m_598516 | 0.658 | 1.109 | 1.5 | 1.5 |
| Zr_free_cij13m_599494_2_local | 0.609 | 0.609 | 25.4 | -4.9 |
| Zr_free_cij13m_599494_7_local | 0.609 | 0.609 | 24.0 | -5.3 |
| Zr_free_cij13m_r13m_599494 | 0.609 | 0.609 | 25.4 | -4.9 |
| Zr_narrow_cij13m_r13m_599493 | 0.609 | 25.450 | 1.6 | -12.4 |
| Zr_rel_c13_r14m_local | 0.600 | 0.600 | 1.6 | -47.2 |

The top-level report explains each disagreement.
