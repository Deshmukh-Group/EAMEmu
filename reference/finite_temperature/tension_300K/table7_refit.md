# Table 8 refit, round 24 (2026-11-13)

**Decision (author, 2026-11-13):** refit all 19 systems with one consistent method.

**Source used:** `Y:\...\campaign\sharedpool_20260923\valrep_final_1009\runs\<row>\m9\<axis>\ss.txt`. This run set:
- has 300 K tension runs for all 19 shipped sets, Pb included;
- is the same run set as the optimized columns of Tables S57–S75;
- uses LAMMPS (2 Aug 2023, Update 3), the same version as the static tables.

Rows used:
- `__new`: Pb, Pt, Cr, Mo, W, Co, Ti, Zr;
- `__ctrl`: Cu, ZJW Fe;
- `__ship`: Ag, Al, Au, ZJW Ni, Pd, Ta, ZFS Fe, ZFS Ni;
- `Zhou_Mg__U`: Mg.

**Why:** the old Table 8 took 18 systems from `Best_of_Trails/validation_runs/*/tension` and Pb from `valrep_final_1009`. For Cu [100] the two methods gave 57.8 vs 71.2 GPa, although the two stress–strain curves overlap beyond about 1.5% strain and the peak stress is the same (9.40 vs 9.39 GPa). The cause is a start-up transient in the first ~0.3% strain of the Best_of_Trails runs:
- the thermostat damping switches from 0.1 to 1 ps when loading starts;
- the stress is printed raw, not averaged.

**Protocol (valrep m9, `stageB.py` l.272–302):**
- **Cells:** built at the relaxed 0 K lattice parameter, with no minimization. Atom counts are the same as Methods [367]: 32,000 / 31,360 / 32,256 (FCC), 16,000 / 15,680 / 16,128 (BCC), and about 62 Å HCP cells (Co 21,000, Mg 10,560, Ti 13,104, Zr 10,032 atoms).
- **Equilibration:** 20 ps NPT at 300 K and 1 bar, with x, y and z barostatted separately. Thermostat damping 0.1 ps, barostat damping 1 ps, time step 2 fs. Velocity seed 3137 (cubic) and 3147 (HCP [0001]).
- **Loading:** along x at 10⁹ s⁻¹, with y and z held at 1 bar. Thermostat damping 0.1 ps, run 300 ps (30% strain).
- **Output and fit:** stress and strain averaged over 1.2 ps blocks (600 steps). Ordinary least-squares fit with a free intercept over 0–1% strain (eight points), as in `analyze.py` l.159.

**Verification:**
- Fitted twice, independently: my `scratchpad/pbtension/refit.py`, and a separate agent with its own code (`scratchpad/pbcheck/chk.py`). All 49 values agree to 0.1 GPa.
- The old Table 8 equals the stored `Best_of_Trails .../tension.json` E_GPa for all 46 non-Pb values, so the source of the old numbers is confirmed.

## New values (✱ = change of more than 2%)

| Metal | E[100] old → new | E[110] old → new | E[111] old → new |
|---|---|---|---|
| Ni (ZFS) | 117.5 → **120.0** ✱ | 214.0 → **214.0** | 299.7 → **299.7** |
| Ag | 36.6 → **37.0** | 60.4 → **60.4** | 96.4 → **95.7** |
| Al | 45.1 → **44.9** | 52.1 → **51.7** | 56.1 → **55.7** |
| Au | 28.8 → **29.6** ✱ | 53.2 → **54.0** | 84.1 → **83.0** |
| Cu | 57.8 → **71.2** ✱ | 121.6 → **123.5** | 192.6 → **195.6** |
| Ni (ZJW) | 146.1 → **149.7** ✱ | 236.0 → **234.7** | 314.6 → **313.8** |
| Pb | 11.8 → **11.8** | 20.1 → **20.1** | 26.7 → **26.7** |
| Pd | 72.9 → **73.8** | 131.9 → **132.1** | 186.1 → **185.2** |
| Pt | 110.0 → **110.3** | 167.2 → **167.2** | 198.8 → **198.5** |
| Cr (ZFS) | 344.2 → **345.7** | 259.7 → **258.6** | 239.5 → **238.9** |
| Fe (ZFS) | 145.1 → **143.6** | 225.1 → **226.6** | 284.0 → **285.4** |
| Fe (ZJW) | 160.1 → **160.0** | 240.8 → **243.1** | 285.7 → **285.9** |
| Mo | 350.0 → **350.3** | 339.2 → **339.1** | 318.1 → **315.3** |
| Ta | 103.2 → **102.6** | 164.0 → **164.2** | 188.8 → **187.1** |
| W | 377.1 → **376.2** | 393.1 → **393.4** | 387.5 → **386.9** |

| HCP [0001] | old → new |
|---|---|
| Mg | 48.8 → **48.5** |
| Ti | 124.7 → **124.9** |
| Co | 300.9 → **300.6** |
| Zr | 107.2 → **110.0** |

The A and E_exp columns do not change.

## Text changes that follow

| Place | Now | Change to |
|---|---|---|
| Main [367] Methods | "generated with the relaxed lattice parameters at 0 K and energy minimized"; "instantaneous axial stress, recorded every 2 × 10⁻⁴ strain" | Built at the relaxed 0 K lattice parameters (no minimization). Each normal stress is barostatted separately in equilibration. Thermostat damping 0.1 ps, barostat damping 1 ps. Stress and strain are averaged over 1.2 ps blocks, and the fit uses eight points over 0–1% strain. Seeds go to the SI. |
| Main [956] | W "differed by only about 4%" | about 5% (376.2–393.4). Orderings unchanged: every A > 1 potential has E[100] < E[110] < E[111]; Cr and Mo are reversed; W has [110] above [111]. |
| Main [957] | Mo 318.1–350.0; W 377.1–393.1, "about 4–8% lower" than 411; Al 45.1–56.1 | Mo 315.3–350.3; W 376.2–393.4, about 4–8% lower (4.3% and 8.5%); Al 44.9–55.7. **"13 of the 15" still holds** (Al and W fall outside). Pb is unchanged. |
| Main [958] | Mg 48.8, Ti 124.7, Co 300.9 (+9.2%, +3.7%, +43%); Zr 107.2 (+8.2%, −14.5% vs 125.4); Co −8.4% vs 328.5 | Mg 48.5, Ti 124.9, Co 300.6 (+8.6%, +3.9%, +42%); Zr 110.0 (+11.0%; −12.3% vs 125.4); Co −8.5% vs 328.5 |
| Main [1061] Table 8 Pb note | Pb from a different averaging | Delete. All rows now use one method. Move the averaging and fit description into the Table 8 caption or [367]. |
| SI [3167] S7.3 | median 1.4% and 2.1%; largest Cu [100] (29%), ZFS Ni [100] (21%) | 0–0.5% and 0–2% windows change the cubic moduli by a median of 1.2% and 2.5%. The largest change is Ag [110] (10% and 17%). |
| Software versions | — | Static tables and tension: both LAMMPS (2 Aug 2023, Update 3). The 29 Aug 2024 runs are no longer used in the paper. |

Twinning Figure SX: the frames come from the Best_of_Trails tension dumps, which are qualitative images, so nothing changes there. The caption can describe the runs as "300 K c-axis tension at 10⁹ s⁻¹", which is true for both run sets.
