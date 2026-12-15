"""Deliverable package for the DONE pairs (user 2026-09-24): per pair, the LAMMPS-validated best parameter set and
the exact eam/alloy file LAMMPS validated, with its validated properties.

Selection = property_table.py's rule: the md_val run with the lowest lammps_worst_over_tol (runs after T_MD only).
The setfl is copied from that run's bulk/POT.eam.alloy; only its three free comment lines are rewritten (the
numeric table is byte-identical, checked below). Per metal, the pair with the lower worst/tol is 'recommended';
the other variant (Mg, Co, Zr) ships under alternates/. ZFS pairs (28 parameters, own CSV) ship under ZFS/.

usage: python export_final.py [outdir]   (default ../../final_potentials_20260927)
"""
import csv, hashlib, json, shutil, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / 'final_potentials_20260927'
T_MD = 1790195077  # property_table.py
DONE_20260924 = ['Al_pinned', 'Ti_narrow', 'Mo_pinned', 'Zr_narrow', 'Zr_free', 'Ni_pinned', 'Au_pinned', 'Ta_pinned', 'Mg_free',
        'Mg_narrow', 'Pd_pinned', 'Co_free', 'Cu_pinned', 'Co_narrow', 'Ag_pinned', 'Fe_pinned',
        'Pb_pinned', 'Pt_pinned',  # Pb, Pt DONE 2026-09-24 ~15:10 (minimax-only jobs 598512, 598501)
        'W_pinned',  # W DONE 2026-09-24 ~16:20 (minimax-only job 598499, LAMMPS worst 0.796)
        'Ti_free',  # Ti_free DONE 2026-09-24 ~23:07 (T4 minimax job 598856, LAMMPS worst 0.785; Ti_narrow stays REC)
        'Pb_free', 'Pt_free',  # rhom free, DONE 2026-09-25 ~08:10 (T4 jobs 599052, 599051; LAMMPS 0.334, 0.680): new REC for Pb, Pt
        'W_free',  # W_free alternate 2026-09-25 ~04:45 (T4 job 598953, LAMMPS worst 0.874; W_pinned 0.796 stays REC)
        'ZFS_Fe_pinned', 'ZFS_Ni_pinned',  # first ZFS LAMMPS runs 2026-09-25 ~00:40 (local): Fe 0.833, Ni 0.443
        'ZFS_Cr_r10a7',  # ZFS Cr DONE 2026-09-25 ~08:25 (599178 lane 3, splices free; local LAMMPS 0.839, strain guards ok)
        'Co_free_cij',  # C13/C33 fitted (round 9): Co 598528 LAMMPS 0.711, iprPy agrees
        'Mg_rel_c13']  # alternate 2026-09-26 (round 14, local minimax from the released Mg, C13/C33 tol 25 %): LAMMPS 0.802,
#   C13 -19.5 % / C33 +19.8 % (released -47.8 / +23.8), iprPy C13 17.46 vs emulator 17.44, sh +155 meV, free-hcp basin ok.
# Not released: Ti_rel_c13 (round 14, LAMMPS 0.880, C13 +13.5 %): simple hexagonal only 3.9 meV above hcp (released 134)
# and a metastable c/a 1.29 cell 185 meV up that iprPy's default start falls into. Zr_rel_c13: every C13-improving row
# leaves the native basin (sh 348 meV below hcp); see wiki "Emulator hcp Phase Margin Can Leave the Native Basin".
# Not released: Zr_narrow_cij13m (599493 lane 6, LAMMPS 0.699). Simple hexagonal relaxes 137 meV/atom below hcp and the
# iprPy basal fault in the opposite sense is -84 mJ/m2 (2026-09-25); the bcc/fcc/hcp phase check cannot see it.
# Recommended per metal = lowest worst/tol, except where the user chose otherwise. User 2026-09-25: the hcp release
# must also meet C13 and C33 (5 %), which the stop rule does not score; the round-9 Co row does, the old ones miss by 9-15 %.
PREFER = {('Zhou', 'Co'): 'Co_fullform', ('ZFS', 'Ni'): 'ZFS_Ni_dopt', ('ZFS', 'Cr'): 'ZFS_Cr_xdens',
          ('Zhou', 'Fe'): 'Fe_cauchy', ('Zhou', 'Ni'): 'Ni_cauchy',
          ('Zhou', 'Mo'): 'Mo_fullform', ('Zhou', 'Ti'): 'Ti_fullform', ('Zhou', 'Mg'): 'Mg_fullform2',
          ('Zhou', 'Zr'): 'Zr_fullform', ('Zhou', 'W'): 'W_fullform', ('Zhou', 'Pt'): 'Pt_fullform2',
          ('Zhou', 'Pb'): 'Pb_fullform2'}
# User 2026-10-07 12:59 ("Adopt: Ti, c/a -0.7 % ... twins 3/3; hcp to 900 K"; "for Pb which is best adopt that same melting point
# looks good?"): Zhou Ti ships the full-Zhou-form row loop2 lane tq1 iteration 23 (LAMMPS TinkerCliffs 7881225 worst/tol 1.404, raw
# max 7.32 %, c/a -0.69 %; Ti_r968: 0.791, raw max 7.91 %, c/a -0.42 %). It is worse than Ti_r968 on worst/tol and ships by the
# user's choice: it reorients by {10-12} twinning under c-axis tension in 3 of 3 MD runs (Ti_r968 does not twin) and keeps hcp after
# quench from 900 K. Ti_r968 moves to alternates/. Zhou Pb ships the full-Zhou-form row loop2 lane pd2 iteration 9 (LAMMPS
# TinkerCliffs 7882354 worst/tol 0.390, raw max 3.90 %; Pb_latx: 0.470, raw max 4.70 %), refit from the shipped row with the
# melting proxy, the bct state and B' held: melting point 369 K (Pb_latx 363 K; experiment 601 K). Pb_latx moves to alternates/.
# User 2026-10-09 after 00:04 ("Add zj8i30 as Zr potential", after the zj8i30 vs zk2i9 twin comparison): Zhou Zr ships the
# full-Zhou-form row loop2 lane zj8 iteration 30 (loop2/Zr/cand/Zr_zj8i30.json; LAMMPS TinkerCliffs 7887990 worst/tol 2.007,
# raw max 10.08 % (VFE); Zr_cauchy: 1.822, 9.14 %). It is worse than Zr_cauchy on both fit measures and ships for twinning:
# full {10-12} reorientation under c-axis tension in 10 of 12 MD runs (Zr_cauchy does not twin; the lowest-error twinning
# row zk2i9 6 of 12). iprPy (Owl 1055349) = LAMMPS within 0.9 point (VFE +10.92 against +10.08). lattice_x 3.1628 sits 1.16 %
# below the published Zhou value (2 % rule for twin-guarded Zr, user 2026-10-06). Zr_cauchy moves to alternates/.
# User 2026-10-09 ("Yes swap U"): Zhou Mg ships row U, loop2 lane nf02 iteration 172 (loop2/Mg/cand/Mg_nf02i172.json; LAMMPS
# TinkerCliffs 7905802 worst/tol 2.898 from a0 -2.90 %, raw max 8.45 % (C11); row T: 3.134, 9.70 %). Same twin rate as T (6 of 15),
# lower fit errors. iprPy = LAMMPS within 0.05 point; hcp to 700 K; melting 564-679 K. T (Mg_fullform) moves to alternates/.
# User 2026-10-08 13:15 ("If T twins ship it as well", after T's full property list against shipped Mg_cauchy): Zhou Mg ships the
# full-Zhou-form row T, loop2 lane nf02 (no-seed CMA) iteration 127 (loop2/Mg/cand/Mg_nf02i127.json; LAMMPS TinkerCliffs 7905616
# worst/tol 3.134 from a0 -3.13 %, raw max 9.70 % (VFE); Mg_cauchy: 2.821, 5.15 %). It is worse than Mg_cauchy on both fit measures
# and ships for twinning: full {10-12} reorientation under c-axis tension in 6 of 15 MD runs (Mg_cauchy 0 of 2, published Zhou Mg
# 4 of 15). iprPy (Owl 1047946) = LAMMPS within 0.06 point; hcp to 700 K; melting 571-684 K by coexistence (Mg_cauchy 466-567 K;
# experiment 923 K). lattice_x 3.1587 sits 1.58 % below experiment (the 2 % lattice rule for twin-guarded Mg, user 2026-10-06).
# Mg_cauchy moves to alternates/.
# User 2026-10-08 01:03 ("ship  Candidate pe2i41", after the comparison table against the shipped row): Zhou Pb ships the
# full-Zhou-form row loop2 lane pe2 iteration 41 (loop2/Pb/cand; LAMMPS TinkerCliffs 7897979 worst/tol 0.727, raw max 7.27 %;
# Pb_fullform: 0.390, 3.90 %). It is WORSE than Pb_fullform on both fit measures and ships by the user's choice for its melting
# point (about 516 K by coexistence against 369 K; experiment 601 K) and thermal expansion (+2.07 % volume at 300 K against
# +3.57 %; experiment about +2.1 %). iprPy (Owl 1040196) = LAMMPS; fcc after quench from 550 K; bct +31.9 meV; B' 3.50; one
# F'' jump at -2.34 % lattice strain; modulus turns up beyond +2.3 % strain. Pb_fullform moves to alternates/.
# Same standing approval, Zhou Pt again (2026-10-07 afternoon): row loop2 lane pk1 iteration 124 (loop2/Pt/cand/Pt_pk1i124.json; LAMMPS
# TinkerCliffs 7894786 worst/tol 0.641, raw max 6.41 %; Pt_fullform: 0.682, 6.82 %). iprPy (Owl 1039141) = LAMMPS; one relaxed state
# per facet, 4x4 slab flat, hex sheet 34.3 %, square sheet 45.4 %, chain 90.0 % of E_coh (Pt_fullform 32.7 / 42.2 / 89.6), B' 3.21
# (2.92), bct +147 meV, fcc after quench from 1350 K (same). Worse than Pt_fullform on S110 (+6.38 against +4.36 %) and on the
# relaxed/unrelaxed ratio of (100) and (111) by 0.02-0.03. Pt_fullform moves to alternates/.
# Same standing approval, Zhou Pt (2026-10-07): full-Zhou-form row loop2 lane pr3 iteration 33 (loop2/Pt/cand/Pt_pr3i33.json; LAMMPS
# TinkerCliffs 7881427 worst/tol 0.682, raw max 6.82 %; Pt_latx: 0.793, raw max 7.92 %). iprPy (Owl 1035922) = LAMMPS; one relaxed
# state per facet, 4x4 slab flat, sheet 32.7 %, chain 89.6 % of E_coh above fcc, B' 2.92, lowest B 230 GPa over -3.5..+5.5 % strain
# (Pt_latx: -34 GPa at +1.1 %), +0.18 % at 300 K (Pt_latx -0.17 %), fcc after quench from 1350 K (Pt_latx: 1200 K). Pt_latx moves to alternates/.
# Standing approval (user 2026-10-06: "if Pt and W are better than you can publish it as well after all proper checks"): Zhou W ships
# the full-Zhou-form row loop2 lane wa iteration 49 (loop2/W/cand/W_wa49.json; LAMMPS TinkerCliffs 7880738 worst/tol 0.868, raw max
# 4.35 %; W_latx: 0.873, raw max 8.73 %). Sheet 25.0 %, chain 42.0 % of E_coh above bcc, one relaxed state per facet, B' 3.01, bcc
# after quench from 3695 K. The 2026-10-06 rows of the same A < 0 region (an19, an15) had sheets below bcc and were withdrawn; this
# row comes from a lane with the low-coordination guard. W_latx moves to alternates/.
# User 2026-10-07 01:20 ("Mo yes", after "Reopen it" on 2026-10-06): Zhou Mo ships the full-Zhou-form row loop2 lane ma iteration 18
# (loop2/Mo/cand/Mo_ma18.json; LAMMPS TinkerCliffs 7880518 worst/tol 0.493, raw max 2.79 %). The Cauchy row 14d (Mo_cauchy) had
# free-standing sheets only 9.4 % of E_coh above bcc, a second (111) surface state 6.5 % below the reported one and B' 0.29;
# the new row: sheet 25.3 %, chain 46.7 %, one relaxed state per facet, B' 2.94. Mo_cauchy moves to alternates/.
# User 2026-10-06 18:20 ("Accept Co and Cr and ship after lammps and Iprpy validation"): Zhou Co ships the full-Zhou-form refit
# (refit/Co best.json, 20 parameters: zhou_freeform.py frees beta_rho, rhos_r, rhon_r, rho0_r, q3; LAMMPS Owl 1031208 worst/tol
# 0.878) and ZFS Cr ships the free-Xdens refit (refit/Cr best.json = cand/cr3_0; Xdens not tied to beta, splice s1/s2 free;
# LAMMPS Owl 1031303 worst/tol 0.967; r0 -0.64 %). Co_cauchy and ZFS_Cr_r10a7 move to alternates/.
# User 2026-10-05 ("yes you can read. And yes use r968."): Zhou Ti ships round 968 (LAMMPS md_val/Ti_r968_cauchy, worst/tol
# 0.791, passes the stop rule) after a full competitor-phase scan (LAMMPS 182 starts, iprPy 256 relaxations, 23 lattices +
# library prototypes): nothing below hcp, lowest bcc +1.5 meV/atom. Pc +10.5 %, Pc2 -3.5 % (Ti_dopt +36.3 / -16.0). Ti_dopt -> alternates/.
# User 2026-10-04 evening ("Adopt 27b then in the artifact after lammps and iprpy"): Zhou Zr ships round 997 lane 27b
# (LAMMPS Owl 1012335): c/a within 0.2 % of experiment, Pc2 +19.5 % (Zr_dopt +53 %), hcp held to 0.5 Tm in NPT MD. Zr_dopt -> alternates/.
# User 2026-10-04 ("For all metals use best. Mo 14d Ti 19d."): Zhou Mo, Ti and Mg ship Cauchy-loop rows: Mo r978 14d
# (LAMMPS 1007487), Ti r984 19d (1007534), Mg r977 16c (1007530). Mo_latx, Ti_dopt and Mg_dopt move to alternates/.
# User 2026-10-04 04:15: Ti 19d held back (B' 34 at fixed c/a; loses hcp between 400 and 450 K in NPT MD; Ti_dopt solid
# to 1100 K). Ti ships Ti_dopt again; Ti_cauchy goes to alternates/ until a stable Cauchy row is found.
# User 2026-10-03 ("Adopt most"): Zhou Fe, Ni, W and Co ship the Cauchy-loop rows (rounds 960-963), validated by iprPy and
# LAMMPS (md_val/<M>_r96x_cauchy). The rows they replace (Fe_latx, Ni_latxs, W_latx, Co_free_cij) move to alternates/.
# 2026-10-03 13:40: W_cauchy (W_r963) withdrawn before publication. Its static bcc E(V) has a second, deeper minimum at
# -3 % lattice strain (66.5 meV/atom below the relaxed a0); LAMMPS bulk strain guard 0.095. W ships W_latx again.
# 2026-10-02 ~10:00: ZFS Ni ships ZFS_Ni_dopt (raw max 4.39 %, nothing above 5 %) over ZFS_Ni_latx (worst/tol 0.592 but S111 +5.9,
# SFE +5.9, S100 -5.1 %): worst/tol scores surfaces and SFE at 10 %, the user's bar is every property within 5 %.
# Release 2026-09-27: only pairs that pass the full stop rule in LAMMPS, lattice guard included (property_table.py
# DONE). The 2026-09-24 sets above violate the 1 % lattice guard (up to -26 %) and latx_check refuses them. Zhou Mg,
# Ti, Zr, ZFS Cr and both DawBaskes pairs are not DONE and are not exported.
DONE = ['Ag_latx', 'Al_latx', 'Au_latx', 'Cu_latx', 'Fe_latx', 'Mo_latx', 'Ni_latxs', 'Pb_latx', 'Pd_latx', 'Pt_latx',
        'Ta_latx', 'W_latx', 'Co_free_cij', 'ZFS_Fe_pinned', 'ZFS_Ni_latx', 'ZFS_Cr_r10a7', 'Mg_t4', 'Mg_dopt', 'Mg_doptprev', 'ZFS_Fe_dopt', 'ZFS_Ni_dopt',
        'Ti_dopt', 'Zr_dopt', 'Fe_cauchy', 'Ni_cauchy', 'Co_cauchy', 'Mo_cauchy', 'Ti_cauchy', 'Mg_cauchy', 'Zr_cauchy', 'Ti_r968',
        'Co_fullform', 'ZFS_Cr_xdens', 'Mo_fullform', 'W_fullform', 'Pt_fullform', 'Ti_fullform', 'Pb_fullform', 'Pt_fullform2', 'Pb_fullform2', 'Mg_fullform', 'Zr_fullform', 'Mg_fullform2']  # user 2026-10-02 11:50: ship the best Ti and Zr rows as disclosed exceptions after two ticks without gain
# User 2026-09-27: "Cr is done." No ZFS Cr row passes both guards, so ZFS_Cr_r10a7 ships with two disclosed
# exceptions: r0 -4.19 % from published (5 % approved-case cap) and a bulk strain-curve residual of 0.090 (bar 0.05).
USER_EXCEPT = {'ZFS_Cr_r10a7': dict(latx_tol=0.05, strain_guard=False), 'Mg_t4': dict(vfe=True),
               'Ti_dopt': dict(props_over_5=True), 'Zr_dopt': dict(props_over_5=True),
               'Ti_cauchy': dict(props_over_5=True), 'Mg_cauchy': dict(props_over_5=True),
               'Zr_cauchy': dict(props_over_5=True), 'Ti_r968': dict(props_over_5=True),
               'Ti_fullform': dict(props_over_5=True),
               'Pb_fullform2': dict(vfe=True),
               'Mg_fullform': dict(props_over_5=True, latx_tol=0.02),
               'Zr_fullform': dict(props_over_5=True, latx_tol=0.02),
               'Mg_fullform2': dict(props_over_5=True, latx_tol=0.02)}  # Mg_fullform2: C11 -8.45, VFE +7.45 % (bar 5 %), a0 -2.90 %, lattice_x 2 % rule (user 2026-10-09)  # Zr_fullform: C11 -10.0, C33 -10.0, C44 +10.0, S0001 +10.0, VFE +10.1, SFE +10.0 % (bars 5 / 10 %), lattice_x -1.16 % of published (user 2026-10-09; 2 % rule for twin-guarded Zr, 2026-10-06)  # Mg_fullform: C11 -9.2, VFE +9.7, C44 -8.3, C12 -6.9 % (bar 5 %), lattice_x -1.58 % (user 2026-10-08)  # disclosed in README and the variant note (Pb_fullform2: VFE +7.23 %, bar 5 %; user 2026-10-08)
# User 2026-09-30: "Promote this and update artifact ... (use m6b)." Zhou Mg shipped the T4-loop row m6b (round 24 minimax
# 604916_6 row 2; LAMMPS Owl 988857; VFE +8.22 % disclosed). User 2026-09-30 evening ("yes", replace m6b): Zhou Mg now
# ships r25m6 (round 25 minimax 605329_6 row -1, weighted with the a0 fix; LAMMPS Owl 990811), whose one miss is VFE
# +5.01 % (bar 5 %). PIN fixes the validation run so a later Mg_t4_* run cannot replace it.
# 2026-10-02 ~12:00 (user: "Ensure it uses c/a from potential value"): the hcp pins move to *_cellsurf re-runs of the same rows,
# whose emulator and LAMMPS surfaces are at the potential's own relaxed cell (hcp_cell_surf.py, hcp_surf_cell_lmp.py), not ideal c/a.
PIN = {'Mg_t4': 'Mg_t4_r25m6_cellsurf', 'Mg_dopt': 'Mg_dopt_np465_cellsurf', 'Mg_doptprev': 'Mg_dopt_de431_cellsurf',
       'Co_free_cij': 'Co_free_cij_r9m_cellsurf',
       'ZFS_Fe_dopt': 'ZFS_Fe_dopt_dz1000504b_local', 'ZFS_Ni_dopt': 'ZFS_Ni_dopt_dz1000478c_local',
       'Ti_dopt': 'Ti_dopt_h50_1000464_relC', 'Zr_dopt': 'Zr_dopt_de430_relC',
       'Fe_cauchy': 'Fe_r962_cauchy', 'Ni_cauchy': 'Ni_r960_cauchy', 'Co_cauchy': 'Co_r963_cauchy',
       'Mo_cauchy': 'Mo_r978_14d_cauchy_1007487', 'Ti_cauchy': 'Ti_r984_19d_cauchy_1007534',
       'Mg_cauchy': 'Mg_r977_16c_cauchy_1007530', 'Zr_cauchy': 'Zr_r997_27b_cauchy_1012335',
       'Ti_r968': 'Ti_r968_cauchy',
       'Co_fullform': 'Co_refit_ff2_1031208', 'ZFS_Cr_xdens': 'refit/Cr/md_val/cr3_0_owl',
       'Mo_fullform': 'Mo_l2_ma18_7880518', 'W_fullform': 'W_l2_wa49_7880738', 'Pt_fullform': 'Pt_l2_pr3i33_7881427',
       'Ti_fullform': 'Ti_l2_tq1i23_7881225', 'Pb_fullform': 'Pb_l2_pd2i9_7882354',
       'Pt_fullform2': 'Pt_l2_pk1i124_7894786', 'Pb_fullform2': 'Pb_l2_pe2i41_7897979',
       'Mg_fullform': 'Mg_l2_nf02i127_7905616', 'Zr_fullform': 'Zr_l2_zj8i30_7887990',
       'Mg_fullform2': 'Mg_l2_nf02i172_7905802'}  # 'refit/...': run dir relative to HERE
# ZFS dopt pins (2026-10-02 ~10:00): Fe = DE 1000504 later best (LAMMPS worst/tol 0.104, raw max 0.43 % S100); Ni = DE 1000478
# best (LAMMPS 0.874, raw max 4.39 % SFE, relaxed phase margin 18.8 meV). The pin keeps out ZFS_Ni_dopt_dz1000481 (0.818),
# rejected because a bcc start relaxes 64.5 meV below fcc in LAMMPS.
# 2026-10-02 ~09:00: Zhou Mg ships np465 (basin-hopping polish 1000465 of the de431 basin; exact hcp_eval and iprPy raw 3.95 %
# (C44), LAMMPS Owl 1000540: every property within 3.95 % apart from a0 -2.58 %, E_coh +0.74 %, c/a +0.24 %). de431 -> alternates.
# 2026-10-02 (user: "Once optimized run lammps and then update in the refit artifact"): Zhou Mg ships the split-lamda
# direct-optimisation row Mg_dopt de431 (Owl DE 1000431 best row, exact hcp_eval and iprPy raw 4.96 %, LAMMPS Owl 1000467:
# every property within 5 %, E_coh -0.95 %, a0 -2.39 %, c/a +0.33 %). r25m6 moves to alternates.
VARIANT = {'pinned': 'rhom pinned to 0.5', 'narrow': 'hcp kappa/lamda in a narrow window',
           'free': 'hcp kappa/lamda free',
           'free_cij': 'hcp kappa/lamda free; C13 and C33 fitted (round 9)',
           'narrow_cij13m': 'hcp kappa/lamda in a narrow window; C13, C33 and c/a fitted (round 13)',
           'rel_c13': 'polished from the released set with C13 and C33 scored at 25 % (round 14)',
           'latx': 'lattice_x held within 1 % of experiment (round 15)',
           'latxs': 'lattice_x held within 1 % of experiment, re-sampled inside the guard (round 15)',
           'dopt': 'split-lamda Zhou (15 parameters, lamda_rho for the density tail), direct optimisation: global inner LP over the linear parameters, differential-evolution outer search (DE row de431), then basin-hopping polish with cell-consistent surfaces and E_coh weighted (2026-10-02)',
           'doptprev': 'split-lamda Zhou (15 parameters, lamda_rho for the density tail), direct optimisation: global inner LP over the linear parameters, differential-evolution outer search (DE row de431, ideal-c/a surfaces; shipped 2026-10-02 08:00-09:30)',
           'cauchy': 'minimax polish from the 2026-09-27 release row with the Cauchy pressure added to the objective (2026-10-02/03)',
           'r968': 'split-lamda Zhou, minimax polish with both hcp Cauchy pressures in the objective (round 968, 2026-10-03)',
           'fullform': 'full Zhou form (20 parameters, zhou_freeform.py; 2026-10-06)',
           'fullform2': 'full Zhou form (20 parameters, zhou_freeform.py), second refit (2026-10-07)',
           'xdens': 'Zhou-Foster-Sills 2018 form, Xdens and the splice s1, s2 free (2026-10-06)',
           't4': 'T4 sample-then-minimax loop, C13/C33 fitted, lattice_x within 1 % (round 25); VFE +5.0 % disclosed exception'}
# Ti/Zr (2026-10-02 ~14:30): both 'dopt' but the Mg 'dopt' note names its own DE row, so these carry their own notes.
VARIANT_PAIR = {
    'Mo_cauchy': ('minimax polish with the Cauchy pressure C12-C44 in the objective: round 978 lane 14d, max objective at the '
                  'stop-rule tolerances, Cauchy pressure within 0.1 %, static E(V) single minimum from -10 to +6 % (2026-10-04)'),
    'Ti_cauchy': ('split-lamda Zhou (15 parameters), minimax polish with both hcp Cauchy pressures (C13-C44, C12-C66) in the '
                  'objective: round 984 lane 19d, wide rhoe/fe box, Cauchy within 2 %, surfaces at the relaxed cell (2026-10-04); '
                  'disclosed exception: S10m10 -9.7 %, VFE +6.5 % (bar 5 %); NOT RECOMMENDED: B\' 34, hcp lost between 400 and 450 K in NPT MD'),
    'Mg_cauchy': ('split-lamda Zhou (15 parameters), minimax polish with both hcp Cauchy pressures (C13-C44, C12-C66) in the '
                  'objective: round 977 lane 16c, Cauchy within 8 %, surfaces at the relaxed cell (2026-10-04); '
                  'disclosed exception: C12 -5.1, C44 -5.1, SFE -5.1, VFE +5.2 % (bar 5 %)'),
    'Zr_cauchy': ('split-lamda Zhou (15 parameters), minimax polish with both hcp Cauchy pressures (C13-C44, C12-C66) in the '
                  'objective plus stiffness guards for finite-temperature stability (B >= 45 GPa at +3 % volume, B >= 15 GPa at +6 %, '
                  'bcc at least 10 meV above hcp): round 997 lane 27b, Cauchy within 25 %, c/a within 1 % of experiment (2026-10-04); '
                  'hcp fraction 0.72 at 0.5 Tm (1064 K) in NPT MD; disclosed exception: C11 -9.1, C13 +9.1, C33 -9.1, SFE -9.1, '
                  'S0001 +9.0, VFE +8.8, C44 +8.0, S10m10 +5.8, E_coh +5.3 % (bar 5 %)'),
    'Ti_r968': ('split-lamda Zhou (15 parameters), minimax polish with both hcp Cauchy pressures (C13-C44, C12-C66) in the '
                'objective: round 968, from DE seed s52 (lamda_rho > 1), surfaces at the relaxed cell (2026-10-03); full competitor-phase '
                'scan in LAMMPS and iprPy (2026-10-05): nothing below hcp, lowest bcc +1.5 meV/atom; hcp to 1100 K in NPT MD; '
                'disclosed exception: S0001 +7.9 % (bar 5 %)'),
    'Fe_cauchy': ('minimax polish with the Cauchy pressure C12-C44 in the objective: round 962, weighted sum of |err %| with every '
                  'error capped, from the round-960 end of the 2026-09-27 release row (2026-10-03)'),
    'Ni_cauchy': ('minimax polish with the Cauchy pressure C12-C44 in the objective: round 960, max objective at the stop-rule '
                  'tolerances, Cauchy pressure within 10 %, from the 2026-09-27 release row (2026-10-02)'),
    'W_cauchy': ('minimax polish with the Cauchy pressure C12-C44 in the objective: round 963, weighted sum of |err %| with every '
                 'error capped at 8 %, from the round-962 end of the 2026-09-27 release row (2026-10-03)'),
    'Co_cauchy': ('minimax polish with both hcp Cauchy pressures (C13-C44, C12-C66) in the objective: round 963, max objective at the '
                  'stop-rule tolerances, Cauchy within 10 %, C13/C33 fitted, surfaces at the relaxed cell, from the round-962 end of '
                  'the released Co_free_cij row (2026-10-03)'),
    'W_fullform': ('full Zhou form (20 parameters): split lamda plus the density decay beta_rho, the embedding branch points '
                   'rhos_r, rhon_r, rho0_r and the middle-branch cubic ratio q3 free (zhou_freeform.py); trust-region minimax refit '
                   'in the region where the two pair terms swap roles (A < 0, B < 0), with guards on low-coordination energies '
                   '(free-standing sheet >= 25 %, chain >= 42 % of E_coh), B\' and the LAMMPS-equivalent (111) relaxation '
                   '(loop2 lane wa, iteration 49, 2026-10-07)'),
    'Pt_fullform': ('full Zhou form (20 parameters): split lamda plus the density decay beta_rho, the embedding branch points '
                    'rhos_r, rhon_r, rho0_r and the middle-branch cubic ratio q3 free (zhou_freeform.py); trust-region minimax refit '
                    'on package-proportional tolerances with guards on the relaxed/unrelaxed surface-energy ratio (>= 0.80), the '
                    'multi-cell (100) slab, the lowest bulk modulus over +-5 % strain (>= 60 GPa), low-coordination energies and B\' '
                    '(loop2 lane pr3, iteration 33, 2026-10-07); rhom at its 0.849 limit, q3 = 49'),
    'Pt_fullform2': ('full Zhou form (20 parameters): split lamda plus the density decay beta_rho, the embedding branch points '
                     'rhos_r, rhon_r, rho0_r and the middle-branch cubic ratio q3 free (zhou_freeform.py); trust-region minimax refit '
                     'from the Pt_fullform basin on package-proportional tolerances with the Pt_fullform guards (relaxed/unrelaxed '
                     'surface-energy ratio >= 0.80, flat multi-cell (100) slab, lowest bulk modulus, sheet energy, B\') and the '
                     'free-standing chain held at >= 90 % of E_coh (loop2 lane pk1, iteration 124, 2026-10-07)'),
    'Ti_fullform': ('full Zhou form (20 parameters): split lamda plus the density decay beta_rho, the embedding branch points '
                    'rhos_r, rhon_r, rho0_r and the middle-branch cubic ratio q3 free (zhou_freeform.py); trust-region minimax refit '
                    'with c/a scored at 0.5 %, both hcp Cauchy pressures, and guards on the {10-12} twin margin (>= 0.020), B\', the '
                    'hcp phase margin (>= 8 meV) and low-coordination energies (loop2 lane tq1, iteration 23, 2026-10-07); '
                    'c/a -0.69 %; reorients by {10-12} twinning under c-axis tension in 3 of 3 MD runs; hcp after quench from 900 K, '
                    'bcc from 970 K; lattice_x at the -1.000 % guard edge; disclosed exception (user 2026-10-07): S10m10 -7.3, SFE -6.9, '
                    'S0001 +6.9, C12 -6.9, C44 -6.9, C11 -6.5 % (bar 5 %), E_coh 4.2 % too bound'),
    'Pb_fullform': ('full Zhou form (20 parameters): split lamda plus the density decay beta_rho, the embedding branch points '
                    'rhos_r, rhon_r, rho0_r and the middle-branch cubic ratio q3 free (zhou_freeform.py); trust-region minimax refit '
                    'from the 2026-09-27 release row with guards that hold the melting proxy (liquid-minus-solid snapshot energy '
                    '>= 52 meV), the body-centred tetragonal state (>= 9 meV above fcc), B\' (3.5-6), the multi-cell (100) slab and '
                    'low-coordination energies (loop2 lane pd2, iteration 9, 2026-10-07); melting point 369 K by coexistence '
                    '(experiment 601 K)'),
    'Pb_fullform2': ('full Zhou form (20 parameters): split lamda plus the density decay beta_rho, the embedding branch points '
                     'rhos_r, rhon_r, rho0_r and the middle-branch cubic ratio q3 free (zhou_freeform.py); trust-region minimax refit '
                     'from the Pb_fullform basin with surfaces, vacancy and stacking fault scored at 10 % and guards that raise the '
                     'melting proxy (liquid-minus-solid snapshot energy, 66 meV in this row against 52), cap the rise of F\'\' on '
                     'expansion (<= 15 %), and hold the body-centred tetragonal state (>= 9 meV above fcc), B\' (3.5-6), the '
                     'multi-cell (100) slab and low-coordination energies (loop2 lane pe2, iteration 41, 2026-10-07); melting point '
                     'about 516 K by coexistence (experiment 601 K); adopted by the user 2026-10-08 although its fit errors are '
                     'about twice those of Pb_fullform (raw max 7.27 against 3.90 %)'),
    'Mg_fullform': ('full Zhou form (20 parameters): split lamda plus the density decay beta_rho, the embedding branch points '
                    'rhos_r, rhon_r, rho0_r and the middle-branch cubic ratio q3 free (zhou_freeform.py); CMA search from a random start '
                    'with no seed row, in the widest box, scored on both hcp Cauchy pressures with guards on the {10-12} twin barrier '
                    '(<= 10.1 meV at 6 % strain), the simple-hexagonal gap (>= 100 meV), stiffening on expansion, the low-density chain '
                    'and the liquid-minus-solid snapshot energy (loop2 lane nf02, iteration 127, 2026-10-08); c/a +0.44 %; reorients by '
                    '{10-12} twinning under c-axis tension in 6 of 15 MD runs; hcp to 700 K; melting point 571-684 K by coexistence '
                    '(experiment 923 K); disclosed exception (user 2026-10-08): a0 -3.13 %, VFE +9.7, C11 -9.2, S10m10 -9.1, C44 -8.3, '
                    'C12 -6.9 % (bar 5 %)'),
    'Mg_fullform2': ('full Zhou form (20 parameters): split lamda plus the density decay beta_rho, the embedding branch points '
                     'rhos_r, rhon_r, rho0_r and the middle-branch cubic ratio q3 free (zhou_freeform.py); CMA search from a random start '
                     'with no seed row, in the widest box, scored on both hcp Cauchy pressures with guards on the {10-12} twin barrier '
                     '(<= 10.1 meV at 6 % strain), the simple-hexagonal gap (>= 100 meV), stiffening on expansion, the low-density chain '
                     'and the liquid-minus-solid snapshot energy (loop2 lane nf02, iteration 172, 2026-10-08, row U); c/a +0.22 %; reorients by '
                     '{10-12} twinning under c-axis tension in 6 of 15 MD runs; hcp to 700 K; melting point 564-679 K by coexistence '
                     '(experiment 923 K); disclosed exception (user 2026-10-09): a0 -2.90 %, C11 -8.45, VFE +7.45 % (bar 5 %)'),
    'Zr_fullform': ('full Zhou form (20 parameters): split lamda plus the density decay beta_rho, the embedding branch points '
                    'rhos_r, rhon_r, rho0_r and the middle-branch cubic ratio q3 free (zhou_freeform.py); trust-region minimax refit '
                    'with the elastic constants, surfaces, vacancy and stacking fault scored at 10 %, both hcp Cauchy pressures (Pc2 at 27 %), '
                    'and guards on the {10-12} twin margin (>= 0.015), B\' (2-7), the bcc phase margin (>= 10 meV) and low-coordination '
                    'energies (loop2 lane zj8, iteration 30, 2026-10-07); c/a +0.47 %; reorients by {10-12} twinning under c-axis tension in '
                    '10 of 12 MD runs; disclosed exception (user 2026-10-09): C11 -10.0, C33 -10.0, C44 +10.0, S0001 +10.0, VFE +10.1, '
                    'SFE +10.0 % (bar 5 %; S0001 and SFE 10 %), Pc2 +27 %'),
    'Mo_fullform': ('full Zhou form (20 parameters): split lamda plus the density decay beta_rho, the embedding branch points '
                    'rhos_r, rhon_r, rho0_r and the middle-branch cubic ratio q3 free (zhou_freeform.py); trust-region minimax refit '
                    'from the shipped Cauchy row with guards on low-coordination energies (free-standing sheet >= 25 %, chain >= 45 % of '
                    'E_coh), B\' >= 3 and the LAMMPS-equivalent (111) relaxation (loop2 lane ma, iteration 18, 2026-10-07)'),
    'Co_fullform': ('full Zhou form (20 parameters): split lamda plus the density decay beta_rho, the embedding branch points '
                    'rhos_r, rhon_r, rho0_r and the lower/upper middle-branch cubic ratio q3 free (zhou_freeform.py); minimax refit '
                    'with both hcp Cauchy pressures, C13/C33, c-axis tension smoothness and B\' in the objective (refit/Co, 2026-10-06); '
                    'lattice_x at the -1.000 % guard edge, q3 at its 3.0 limit'),
    'ZFS_Cr_xdens': ('Zhou-Foster-Sills 2018 form with the density decay Xdens free (not tied to beta) and the embedding splice s1, s2 '
                     'free; differential evolution with iterated surface relaxation and a finite-strain bar (refit/Cr cand cr3_0, '
                     '2026-10-06); r0 -0.64 % of published; surfaces -6.8/-6.8/+6.6 % (Cr surface band 7 %)'),
    'Ti_dopt': ('split-lamda Zhou (15 parameters, lamda_rho for the density tail), direct optimisation: global inner LP over the linear '
                'parameters, differential-evolution outer search (Owl DE 1000448), then basin-hopping polish 1000464 (hop 50) with '
                'cell-consistent surfaces; disclosed exception: C12 -6.2, C44 -5.9, SFE -5.9, S10m10 -6.1, S0001 +5.7 % (bar 5 %)'),
    'Zr_dopt': ('split-lamda Zhou (15 parameters, lamda_rho for the density tail), direct optimisation: global inner LP over the linear '
                'parameters, differential-evolution outer search (Owl DE 1000430 best row); disclosed exception: C11 -7.4, C12 +6.4, '
                'C44 +7.4, C13 +7.4, C33 -7.5, VFE +7.4, S10m10 -6.7 % (bar 5 %)')}
VARIANT_ZFS = 'Zhou-Foster-Sills 2018 form, box around the best earlier ZFS row'
VARIANT_ZFS_DOPT = ('Zhou-Foster-Sills 2018 form, direct optimisation: global inner LP over the linear parameters, differential-evolution '
                    'outer search over the shape (r0 within 1 % of published); bulk properties weighted (2026-10-02)')
# 2026-10-02: ZFS Fe ships the direct-optimisation row ZFS_Fe_dopt (Owl DE 1000504 best, LAMMPS local: worst/tol 0.450, every
# property within 1.75 %; the earlier ZFS_Fe_pinned had S110 -8.3 %). Non-recommended ZFS rows go to alternates/ (local only).
FAM_LABEL = {'Zhou': 'Zhou-Wadley-Johnson EAM', 'ZFS': 'Zhou-Foster-Sills (2018) EAM'}


def split(pair):  # 'Al_pinned' -> ('Zhou', 'Al', 'pinned'); 'ZFS_Fe_pinned' -> ('ZFS', 'Fe', 'pinned')
    parts = pair.split('_')
    return ('ZFS', parts[1], parts[2]) if parts[0] == 'ZFS' else ('Zhou', parts[0], '_'.join(parts[1:]))
TOL_STOP = {'a0': 5, 'E_coh': 5, 'C11': 5, 'C12': 5, 'C44': 5, 'VFE': 5}  # %, surfaces and SFE 10 %


def best_run(pair):
    got = []
    pin = lambda q: HERE / q if q.startswith('refit/') else HERE / 'md_val' / q  # refit agents keep their runs under refit/<M>/md_val
    for rp in (pin(PIN[pair]) / 'md_result.json',) if pair in PIN else HERE.glob(f'md_val/{pair}_*/md_result.json'):
        if rp.stat().st_mtime < T_MD: continue
        if rp.parent.name[len(pair) + 1:].startswith('cij'): continue  # C13/C33 runs are their own pairs
        d = json.loads(rp.read_text()); got.append((float(d['lammps_worst_over_tol']), rp.parent, d))
    # Stop-rule passes first, then worst/tol (as property_table.py): worst/tol scores VFE at 10 %, and Pt's
    # lowest-worst row (0.744) has VFE -7.3 %.
    def ok(d): return all(abs(t['lammps_err_pct']) < (10 if k.startswith('S') or k == 'SFE' else 5) for k, t in d['terms'].items())
    def guard_ok(rd):  # property_table.py: a failed LAMMPS strain guard fails the row (2026-09-25)
        try: sg = json.loads((rd / 'bulk' / 'results.json').read_text()).get('strain_guard') or {}
        except Exception: sg = {}
        return all(v.get('ok', True) and v.get('rel', 0) <= 0.05 for v in sg.values())  # rel bar: property_table.py
    if not USER_EXCEPT.get(pair, {}).get('strain_guard', True): guard_ok = lambda rd: True  # disclosed exception
    return min(got, key=lambda g: (not (ok(g[2]) and guard_ok(g[1])), g[0]))


def build_tables():  # hcp C13/C33 from the small-strain modes, and the targets reader: emulator_validation/scripts
    import importlib.util
    f = HERE.parents[1] / 'final_potentials_20260924' / 'emulator_validation' / 'scripts' / 'build_tables.py'
    s = importlib.util.spec_from_file_location('bt', f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


def names_for(pair, n=None):
    if n == 20 and split(pair)[0] == 'Zhou':  # full Zhou form (zhou_freeform.py, 2026-10-06): five ratio columns after lamda_rho
        return names_for('Mg_t4') + ['lamda_rho', 'beta_rho', 'rhos_r', 'rhon_r', 'rho0_r', 'q3']
    if pair == 'ZFS_Cr_xdens':  # same 28 columns as the shipped ZFS Cr row; Xdens, s1, s2 simply take free values
        return names_for('ZFS_Cr_r10a7')
    if n == 15 and split(pair)[0] == 'Zhou':  # split-lamda Zhou (2026-10-02 direct optimisation): lamda_rho is the 15th column
        return names_for('Mg_t4') + ['lamda_rho']
    if split(pair)[0] == 'ZFS' and split(pair)[2] == 'dopt':  # ZFS direct optimisation (directopt_zfs): same order as the pinned rows
        return names_for(f'ZFS_{split(pair)[1]}_pinned')
    for sp in sorted(HERE.glob(f'round_*/{pair}/seed_elite.npz'), reverse=True):
        return [str(x) for x in np.load(sp)['param_names']]
    raise FileNotFoundError(pair)


def body(path):  # the setfl without its three comment lines
    return b''.join(Path(path).read_bytes().splitlines(keepends=True)[3:])


def latx_check(p, fam, m, names, vals):
    """Hard lattice-scale guard (user 2026-09-26): refuse to export a potential whose length scale is more than
    LATX_TOL (1 %; EXPORT_LATX_TOL up to 5 % for an approved extreme case) from the published value or the
    experimental a0. Zhou lattice_x, ZFS r0 (published only), DawBaskes a0_init."""
    import os, sys
    tol = float(os.environ.get('EXPORT_LATX_TOL', '0.01')); assert tol <= 0.05
    tol = max(tol, USER_EXCEPT.get(p, {}).get('latx_tol', 0)); assert tol <= 0.05
    key = {'Zhou': 'lattice_x', 'ZFS': 'r0', 'DawBaskes': 'a0_init'}[fam]
    sys.path.insert(0, str(HERE.parents[1] / 'tools')); import emu_to_setfl as SET
    refs = [float(SET._center_vec(fam, m).detach().cpu().numpy().reshape(-1)[names.index(key)])]
    if fam != 'ZFS':
        inp = HERE.parent / 'claude_region_screen_20260922' / 'inputs_sfe_lit' / f'{fam}_{m}' / 'input.json'
        refs.append(float(json.loads(inp.read_text())['targets']['a0']))
    x = vals[names.index(key)]; dev = min(abs(x / r - 1) for r in refs)
    if dev > tol: raise SystemExit(f'{p}: {key} {x:.4f} is {100 * dev:.2f} % from the nearest reference {refs} (> {100 * tol:.0f} %); not exported')


def main():
    if OUT.exists(): raise SystemExit(f'{OUT} exists; refusing to overwrite')
    (OUT / 'potentials').mkdir(parents=True); (OUT / 'parameters').mkdir(); (OUT / 'properties').mkdir()
    for sub in ('alternates', 'ZFS'):
        (OUT / sub / 'potentials').mkdir(parents=True); (OUT / sub / 'parameters').mkdir(); (OUT / sub / 'properties').mkdir()
    runs = {p: best_run(p) for p in DONE}
    by_metal = {}
    for p, (w, _, _) in runs.items():
        m = split(p)[:2]
        if m not in by_metal or w < runs[by_metal[m]][0]: by_metal[m] = p
    by_metal.update(PREFER)
    summary = []
    for p, (w, rd, d) in sorted(runs.items()):
        fam, m, var = split(p); rec = by_metal[(fam, m)] == p
        base = (OUT / 'ZFS' if fam == 'ZFS' else OUT) if rec else OUT / 'alternates'
        stem = f'{fam}_{m}' if rec else f'{fam}_{m}_{var}'
        note = VARIANT_PAIR.get(p) or (VARIANT_ZFS_DOPT if var == 'dopt' else VARIANT_ZFS) if fam == 'ZFS' else ('rhom free (round 11)' if var == 'free' and d['structure'] != 'hcp' else VARIANT_PAIR.get(p, VARIANT[var]))
        src = rd / 'bulk' / 'POT.eam.alloy'
        for other in (rd / 'phase' / 'POT.eam.alloy',):  # the same potential must have fed every LAMMPS stage
            if other.exists(): assert body(other) == body(src), (p, other)
        lines = src.read_bytes().splitlines(keepends=True)
        hdr = [f'# {FAM_LABEL[fam]} for {m} ({d["structure"]}), refit 2026-09 (sharedpool_20260923, {p}: {note})\n',
               f'# LAMMPS-validated: worst |err|/tol = {w:.3f} vs FRANKEN v3 targets; see properties/{stem}.results.json\n',
               f'# pair_style eam/alloy ; pair_coeff * * {stem}.eam.alloy {m}\n']
        dst = base / 'potentials' / f'{stem}.eam.alloy'
        dst.write_bytes(''.join(hdr).encode() + b''.join(lines[3:]))
        assert body(dst) == body(src)
        vals = [float(x) for x in d['params']]; names = names_for(p, len(vals)); assert len(names) == len(vals), p
        latx_check(p, fam, m, names, vals)
        md5 = hashlib.md5(dst.read_bytes()).hexdigest()
        (base / 'parameters' / f'{stem}.params.json').write_text(json.dumps(dict(
            family=fam, metal=m, structure=d['structure'], variant=p, variant_note=note, recommended=rec,
            parameters=dict(zip(names, vals)), param_order=names, setfl=f'potentials/{stem}.eam.alloy', setfl_md5=md5,
            lammps_worst_over_tol=w, validation_run=str(rd.relative_to(HERE)), target_set='franken_v3'), indent=1))
        terms = {k: {kk: t.get(kk) for kk in ('target', 'lammps', 'emulator', 'lammps_err_pct', 'fidelity_pct')} for k, t in d['terms'].items()}
        extra = {}
        if d['structure'] == 'hcp':  # not in the stop rule; reported so C13/C33 are visible for every hcp potential
            BT = build_tables(); C = BT.hcp_cij_lammps(rd / 'bulk'); coa = d.get('phase', {}).get('hcp_c_over_a')
            for k, v in (('C13', C['C13']), ('C33', C['C33']), ('c_over_a', coa)):
                r = BT.ref(m, k)
                if v is not None and r is not None:
                    extra[k] = dict(target=r, lammps=v, lammps_err_pct=100 * (v - r) / r, tol_pct=BT.EXTRA_TOL[k])
        (base / 'properties' / f'{stem}.results.json').write_text(json.dumps(dict(
            metal=m, structure=d['structure'], variant=p, lammps_worst_over_tol=w, lammps_pass=d.get('lammps_pass'),
            phase_margin_lammps_eV=d.get('phase_margin_lammps'), terms=terms,
            **(dict(hcp_extra_not_in_stop_rule=extra) if extra else {})), indent=1))
        row = dict(family=fam, metal=m, structure=d['structure'], variant=p, recommended=rec, worst_over_tol=round(w, 4))
        for k, t in d['terms'].items():
            row[f'{k}_target'] = t.get('target'); row[f'{k}_lammps'] = t.get('lammps'); row[f'{k}_err_pct'] = None if t.get('lammps_err_pct') is None else round(t['lammps_err_pct'], 3)
        summary.append(row)
        print(f'{p:12s} {"REC" if rec else "alt"}  worst/tol {w:.3f}  {rd.name}  -> {dst.relative_to(OUT)}')
    keys = list(dict.fromkeys(k for r in summary for k in r))
    with open(OUT / 'SUMMARY.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, keys); wr.writeheader(); [wr.writerow(r) for r in summary]
    for sub, fam in ((OUT, 'Zhou'), (OUT / 'alternates', 'Zhou'), (OUT / 'alternates', 'ZFS'), (OUT / 'ZFS', 'ZFS')):
        rows = [r for r in (json.loads(f.read_text()) for f in sorted((sub / 'parameters').glob('*.params.json'))) if r['family'] == fam]
        if not rows: continue
        with open(sub / f'parameters_{fam}.csv', 'w', newline='') as fh:
            order = list(dict.fromkeys(n for r in rows for n in r['param_order']))  # split rows add lamda_rho; blank elsewhere
            wr = csv.writer(fh); wr.writerow(['metal', 'structure', 'variant'] + order)
            for r in rows: wr.writerow([r['metal'], r['structure'], r['variant']] + [repr(r['parameters'][n]) if n in r['parameters'] else '' for n in order])


if __name__ == '__main__':
    main()
