"""Minimax polish: minimise the loop's own score, worst |err_k|/tol_k, with SLSQP.

Adam polish (driver.py) minimises a weighted sum of squared errors and so trades the worst term for
the others; in rounds 0-3 it raised worst/tol for Ti, Zr, Al, Pt, Ni, Mo and W. This solves the
epigraph form of the scoring rule directly:

    min_{u, t}  t    s.t.  -t <= r_k(u) <= t   for every scored term k (lit-v1, tolerance-v1),
                           phase_margin(u) >= 1 meV/atom (the driver's phase guard),
                           0 <= u <= 1 (u = box coordinates of the round's TEST box).

r_k are the same residuals report.py and seed_exact.py score: a0, E_coh, C11, C12, C44, surfaces,
VFE and the explicit-GSFE fault (ISF for fcc/hcp, USF for bcc) against lit-v1. Gradients come from
autograd through the emulator in float64 (the fault term is in-graph, as fault-fit already uses it).
driver.py is imported, not modified.

usage: python minimax_polish.py <round> <pair> [N=4] [maxiter=30] [search_points=5] [device=cuda]
  -> round_<r>/<pair>/minimax_<tag>/result.json and best.npz (params, exact scores).
Starts are the pair's top-N seeds: seed_exact.json order if present, else seed_elite.npz rows.
"""
import json, os, sys, time
from pathlib import Path
os.environ.setdefault('EAM_SURF_NEWTON', '30,4,14'); os.environ.setdefault('EAM_TARGET_SET', 'franken_v3')
HERE = Path(__file__).resolve().parent; CAMP = HERE.parent; ROOT = CAMP.parent
sys.path[:0] = [str(CAMP), str(ROOT / 'emulators')]
import numpy as np, torch
from scipy.optimize import minimize
torch.set_default_dtype(torch.float64)
# DawBaskes: relaxed-surface emulator (dawbaskes_relaxed.py), registered before driver imports it.
if len(sys.argv) > 2 and sys.argv[2].startswith('DawBaskes_'):
    sys.path.insert(0, str(HERE)); import dawbaskes_relaxed; dawbaskes_relaxed.install()
# ZHOU_VAC_GROUPED=1: grouped hcp relaxed vacancy (zhou_vacancy_grouped.py), registered before driver imports it.
if os.environ.get('ZHOU_VAC_GROUPED') == '1':
    sys.path.insert(0, str(HERE)); import zhou_vacancy_grouped; zhou_vacancy_grouped.install()
# ZFS_FREE_SPLICE=1 (round 10, 2026-09-24): ZFS_Cr also searches the splice fractions s1, s2 (zfs_free_splice.py),
# patched into eam_common before driver builds its Box.
if os.environ.get('ZFS_FREE_SPLICE') == '1':
    sys.path[:0] = [str(HERE), str(ROOT / 'emulators')]; import eam_common, zfs_free_splice; zfs_free_splice.patch(eam_common)
import driver as DR
# HCP_CIJ=1 (round 9, 2026-09-24): hcp also scores C13, C33 (hcp_cij_objective.py patches DR.evaluate), the
# Voigt B and c/a. Without it minimax kept only a0, E_coh, C11, C12, C44, surfaces, VFE and SFE for hcp.
HCP_CIJ = os.environ.get('HCP_CIJ') == '1'
if HCP_CIJ:
    sys.path.insert(0, str(HERE)); import hcp_cij_objective; hcp_cij_objective.patch(DR)
# HCP_VFE_RELAX=1 (2026-09-29): Zhou hcp relaxed VFE with an independent L-BFGS per row and a per-row supercell
# (hcp_vfe_relax.py). The eam_common relaxer shares one optimizer across the batch, so rows are coupled (wiki "Batched
# Vacancy Relaxation Couples Rows Through One L-BFGS"); minimax runs one row, so this changes speed, not values.
if os.environ.get('HCP_VFE_RELAX') == '1':
    sys.path.insert(0, str(HERE)); import hcp_vfe_relax; hcp_vfe_relax.patch(DR)
# HCP_A0_FIX=1 (2026-09-30): guarded Newton for the Zhou equilibrium lattice (hcp_a0_fix.py). The emulator froze on
# the rho0 = 1.15 rhoe embedding kink (d2E < 0) and took an uphill final step: Mg m6b a0 3.2272 vs its E(a) minimum
# 3.1266 (wiki "Emulator a0 Freezes on an Embedding Branch Kink"). Rows that never meet d2E <= 0 are unchanged.
if os.environ.get('HCP_A0_FIX') == '1':
    sys.path.insert(0, str(HERE)); import hcp_a0_fix; hcp_a0_fix.patch(DR)
# HCP_SPLIT_LAMDA=1 (2026-10-01): 15th Zhou parameter lamda_rho, the density-tail cutoff, split from the pair-tail
# lamda (zhou_split_lamda.py). lamda_rho = lamda is the 14-parameter form exactly. Off by default.
SPLIT_LAMDA = os.environ.get('HCP_SPLIT_LAMDA') == '1'
if SPLIT_LAMDA:
    sys.path.insert(0, str(HERE)); import zhou_split_lamda; zhou_split_lamda.patch(DR)

TOL = {'a0': .01, 'E_coh': .03, 'C11': .05, 'C12': .05, 'C44': .05, 'VFE': .10}
# MINIMAX_VFE_TOL (round 8, 2026-09-24): the stop rule needs VFE under 5 %; at .10 minimax parked W, Pt, Pb,
# Ti_free and ZFS_Fe at VFE 5-9 % as passes.
TOL['VFE'] = float(os.environ.get('MINIMAX_VFE_TOL', TOL['VFE']))
# MINIMAX_TOL="<prop>:<tol>+<prop>:<tol>" (2026-09-24, Ti_free): tighten a property whose emulator value is
# biased against LAMMPS. Ti_free S10m10 read -6.6 % in the emulator and -11.1 % in LAMMPS, so S10m10:0.05
# leaves room for the 4.8 % gap. ':' and '+' because sbatch --export splits on commas.
for _kv in filter(None, os.environ.get('MINIMAX_TOL', '').split('+')):
    _k, _v = _kv.split(':'); TOL[_k] = float(_v)
MARGIN_MIN = DR.PHASE_MARGIN_MIN_EV
CP_MARGIN = os.environ.get('MINIMAX_CP_MARGIN', '1') == '1'  # hcp margin from the close-packed native (see residuals)
# Search against a 0.5 meV buffer: the 5-point search margin and the 17-point exact margin differ by
# ~0.1 meV, and Ti narrow (round 3) converged onto the guard and scored 1.0 meV, just invalid.
MARGIN_SEARCH = MARGIN_MIN + 5e-4
# Box widening (user decision 2026-09-23: "widen the ranges systematically if they are touching the
# boundaries and it doesnt break the physics of the potential"). After each solve, every parameter on a
# box edge gets that bound moved out by WIDEN_FRAC of its span, up to WIDEN_STEPS times per start, then
# SLSQP re-solves from the solution. Hard physics limits (never crossed):
#   per-parameter: positivity floors (boxes.ZHOU_FLOORS_CEILINGS); rhom 0.30-0.80 (splice order
#     rhom < 1 < rhoh = 1.15 with margin); hcp lamda >= 0.90 (keeps the 1.63-1.73 re shells).
#   joint, as SLSQP constraints: alpha >= beta (repulsive core); kappa <= lamda (no long-range repulsive
#     tail); every pair/density term at the emulator's hard truncation rcut = clamp(1.8 a, 8, 16) A is
#     <= 1e-3 of its value at re (no visible jump in phi or f at rcut).
WIDEN_STEPS = int(os.environ.get('MINIMAX_WIDEN_STEPS', 3)); WIDEN_FRAC = 0.25

r = int(sys.argv[1]); pair = sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 4
MAXITER = int(sys.argv[4]) if len(sys.argv) > 4 else 30
PTS = int(sys.argv[5]) if len(sys.argv) > 5 else 5
dev = torch.device(sys.argv[6] if len(sys.argv) > 6 else ('cuda' if torch.cuda.is_available() else 'cpu'))
# ZFS pairs are named ZFS_<metal>_<variant>. ZFS derived slots (Eq. 6 branches, Xdens) are rebuilt by
# BoxSpec.scale, so every point SLSQP visits is C2-continuous by construction; their u-axes are inert.
# DawBaskes pairs (2026-09-23) are DawBaskes_<metal>: spline-knot vectors, no joint Zhou constraints.
FAM = 'ZFS' if pair.startswith('ZFS_') else 'DawBaskes' if pair.startswith('DawBaskes_') else 'Zhou'
DERIVED = set(DR._COMMON.ZFS_DERIVED_PARAMETERS) if FAM == 'ZFS' else set()
metal = pair.split('_')[1] if FAM in ('ZFS', 'DawBaskes') else pair.split('_')[0]
import boxes as BX
spec = HERE / f'round_{r}' / pair
tag = os.environ.get('SLURM_ARRAY_JOB_ID', os.environ.get('SLURM_JOB_ID', 'local')) + '_' + os.environ.get('SLURM_ARRAY_TASK_ID', '0')
out = spec / f'minimax_{tag}'; out.mkdir(parents=True, exist_ok=False)

inp = json.loads((CAMP / 'claude_region_screen_20260922' / 'inputs_sfe_lit' / f'{FAM}_{metal}' / 'input.json').read_text())
obs, T, struct = inp['observable'], inp['targets'], inp['structure']
t_sfe = next(e['target']['value'] for e in inp['fault_evidence'] if e['prediction_key'] == obs)
SFE_TOL = float(os.environ.get('MINIMAX_SFE_TOL', '0.10'))   # SFE tolerance (default 10 %, as the surfaces); r970 Mg uses 0.05
if HCP_CIJ and struct == 'hcp' and FAM == 'Zhou':
    _b = DR.TG.get_bulk(metal)
    for k in ('C13', 'C33', 'c_over_a', 'bulk_modulus'): T[k] = float(_b[k].value)
    TOL.update(C13=.05, C33=.05, bulk_modulus=.05, c_over_a=float(os.environ.get('MINIMAX_COA_TOL', '0.02')))
    for _kv in filter(None, os.environ.get('MINIMAX_TOL', '').split('+')): _k, _v = _kv.split(':'); TOL[_k] = float(_v)
keys =[k for k in T if k in TOL or k.startswith('S')]
# MINIMAX_CAUCHY=1 (user 2026-10-02: "run 1 small optimization test that will use cauchy pressure and cauchy ratio as
# well"): scored terms derived from the elastic constants, targets from the same formula on the experimental Cij
# (build_artifact.py derived()). Cubic: Pc = C12 - C44 (GPa), Cauchy = C12/C44. hcp (needs HCP_CIJ=1): Pc = C13 - C44,
# Pc2 = C12 - C66, Cauchy = C13/C44, Cauchy2 = C12/C66, C66 = (C11 - C12)/2. Tolerance MINIMAX_CAUCHY_TOL (0.10).
CAUCHY = os.environ.get('MINIMAX_CAUCHY') == '1'


def cauchy_terms(C, hcp):
    if hcp:
        c66 = 0.5 * (C['C11'] - C['C12'])
        return dict(Pc=C['C13'] - C['C44'], Pc2=C['C12'] - c66, Cauchy=C['C13'] / C['C44'], Cauchy2=C['C12'] / c66)
    return dict(Pc=C['C12'] - C['C44'], Cauchy=C['C12'] / C['C44'])


if CAUCHY:
    assert struct != 'hcp' or 'C13' in T, 'MINIMAX_CAUCHY on hcp needs HCP_CIJ=1 (C13 target)'
    for _k, _v in cauchy_terms({k: float(T[k]) for k in ('C11', 'C12', 'C13', 'C44') if k in T}, struct == 'hcp').items():
        T[_k] = _v; TOL[_k] = float(os.environ.get('MINIMAX_CAUCHY_TOL', '0.10')); keys.append(_k)
    print(f"[minimax] Cauchy terms scored (tol {TOL['Pc']:.0%}): " + ', '.join(f'{k} {T[k]:.4g}' for k in keys if k.startswith(('Pc', 'Cauchy'))), flush=True)
# MINIMAX_SURF_OFFSET='S0001:<pts>+S10m10:<pts>' (same date): fixed % points added to a surface residual, as
# MINIMAX_VFE_OFFSET. hcp slabs here are built at ideal c/a; the offset is (cell - ideal) at the start row, measured by
# hcp_cell_surf, so the search scores the relaxed-cell surfaces LAMMPS and iprPy see. Default none.
SURF_OFFSET = {kv.split(':')[0]: float(kv.split(':')[1]) / 100 for kv in os.environ.get('MINIMAX_SURF_OFFSET', '').split('+') if kv}
if SURF_OFFSET: print(f'[minimax] surface offsets (points): {({k: 100 * v for k, v in SURF_OFFSET.items()})}', flush=True)
# MINIMAX_WEIGHTED=1 (user 2026-09-30: "give proper weights to each property for next round so that we make them robust
# as well"; chose "weighted + raw cap"). Each start runs two SLSQP stages. Stage 1 is the raw solve with the TOL above
# (all 0.10 in t4loop/minimax.sbatch = raw max |err %|). Stage 2 re-solves from the stage-1 point with the
# tolerance-v1 weights (sfe_subspace_20260922/tolerance_policy.py: a0 1 %, E_coh 3 %, C11 C12 C13 C33 C44 B 5 %, VFE,
# surfaces, SFE 10 %; MINIMAX_WTOL overrides, same k:v+k:v form) and a hard cap on every raw property error at the
# stage-1 raw worst, so the tolerance-weighted worst drops and no raw error rises. c/a keeps its own gate and TOL.
# Stage 2 is kept only if it stays valid and its exact raw worst is no worse than stage 1 (+ MINIMAX_W_SLACK points).
WEIGHTED = os.environ.get('MINIMAX_WEIGHTED') == '1'
WTOL = dict(a0=.01, E_coh=.03, C11=.05, C12=.05, C13=.05, C33=.05, C44=.05, bulk_modulus=.05, VFE=.10)
for _kv in filter(None, os.environ.get('MINIMAX_WTOL', '').split('+')): _k, _v = _kv.split(':'); WTOL[_k] = float(_v)
W_SLACK = float(os.environ.get('MINIMAX_W_SLACK', '0.05'))   # % points
RAW_TOL = dict(TOL)
RAW_KEYS = [k for k in keys if k != 'c_over_a' and not k.startswith('dE_')] + ['SFE']   # the standings raw-% set


def raw_worst(errs):
    return max(abs(errs[k]) for k in RAW_KEYS if k in errs)


def w_worst(errs):   # tolerance-v1 weighted worst, in tolerance units
    return max(abs(errs[k]) / 100 / WTOL.get(k, .10) for k in RAW_KEYS if k in errs)


# MINIMAX_OBJECTIVE=sum (user 2026-09-30: "thats why we are not improving at all. Use sum|err %|."): SLSQP minimises the
# SUM of raw |err %| over RAW_KEYS instead of the largest one, in epigraph form with one slack per property:
# min sum_k s_k s.t. -s_k <= r_k <= s_k (solve_sum). The max objective equioscillated (Zr r22: 8 properties tied at
# +-10.6 %, Ti r25: 5 at +-19.8 %), where no single move lowers it. Scored rows outside RAW_KEYS (c/a, the lattice
# penalty) are held at |r| <= SUM_GATE, just inside their tolerance, instead of entering the sum. Every guard and joint
# constraint is unchanged. MINIMAX_SUM_CAP=<raw %> (0 = off) adds a hard cap on each raw error. The weighted stage 2 is
# off in this mode, and every ranking here (start ranking, revert, best, prior start) uses the sum. exact() reports
# sum_pct in every mode. Default 'max' (unchanged).
OBJ = os.environ.get('MINIMAX_OBJECTIVE', 'max'); assert OBJ in ('max', 'sum'), OBJ
SUM_CAP = float(os.environ.get('MINIMAX_SUM_CAP', '0'))
SUM_GATE = 0.98
# Weighted sum (user 2026-09-30: "We use weights in the total sum to ensure that the properties we desire are optimized
# first and then we fine tune this weights along the way to get overall best set."): the objective and every ranking
# here use wsum = sum_k w_k |err_k %| (t4loop/sum_weights.py: starts at 10 / tolerance-v1 goal, so a0 10, E_coh 3.33,
# Cij and B 2, VFE / surfaces / SFE 1; tuned per round into round_<r>/sum_weights.json; MINIMAX_SUM_WEIGHTS overrides).
# exact() also reports the unweighted sum_pct, which the standings keep.
sys.path.insert(0, str(HERE / 't4loop')); import sum_weights as SW
SUM_W, SUM_W_SRC = SW.load(r, metal, RAW_KEYS)
if OBJ == 'sum':
    WEIGHTED = False
    print(f"[minimax] objective: weighted SUM of raw |err %| over {RAW_KEYS}" + (f', each capped at {SUM_CAP:g} %' if SUM_CAP > 0 else '')
          + f'; c/a and lattice rows gated at {SUM_GATE:g} of tolerance; weighted stage off', flush=True)
    print(f"[minimax] sum weights ({SUM_W_SRC}): " + ', '.join(f'{k} {SUM_W[k]:.3g}' for k in RAW_KEYS), flush=True)


def raw_sum(errs):
    return sum(abs(errs[k]) for k in RAW_KEYS if k in errs)


def metric(e):
    """Ranking score of an exact() record: raw % sum (OBJ=sum) or worst/tol (OBJ=max)."""
    if OBJ == 'sum': return SW.wsum(e['errs_pct'], SUM_W) if e.get('errs_pct') else float('inf')   # this round's weights
    return e['worst']
# MINIMAX_HCP_PHASE=1 (user 2026-09-27: "For mg ti and zr add necessary more targets if that can help optimization.
# Ensure no physics guards break"): hcp also scores the structural energy differences E_fcc - E_hcp and E_bcc - E_hcp
# (eV/atom, hcp = free c/a in the native basin) against hcp_phase_targets.py, sourced there. The 1.5 meV phase
# margin stays as the hard guard; these terms give the fit the physical scale (Zr t5e s2 row 4.26 had bcc only
# 5 meV above hcp against tens of meV in DFT). Off by default; the stop rule is unchanged (reported, not gated).
HCP_PHASE = os.environ.get('MINIMAX_HCP_PHASE') == '1' and struct == 'hcp' and FAM == 'Zhou'
# MINIMAX_HCP_PHASE_DROP (comma list): phase terms left out of the score. Default both (user 2026-09-28: "Keep
# guard and remove the fcc-hcp energy target", then "remove bcc-hcp target as well"; no experimental value, DFT spread
# large). The phase margin guard still applies, so hcp stays the ground state. Set MINIMAX_HCP_PHASE_DROP= (empty) to
# score both terms again.
HCP_PHASE_DROP = {s for s in os.environ.get('MINIMAX_HCP_PHASE_DROP', 'dE_fcc_hcp,dE_bcc_hcp').split(',') if s}
if HCP_PHASE:
    sys.path.insert(0, str(HERE)); import hcp_phase_targets as HPT
    for _k, _t in HPT.TARGETS[metal].items():
        if _k in HCP_PHASE_DROP: continue
        T[_k] = _t['value']; TOL[_k] = float(os.environ.get('MINIMAX_HCP_PHASE_TOL', _t['tol'])); keys.append(_k)
    print(f"[minimax] hcp phase targets: {({k: (T[k], TOL[k]) for k in HPT.TARGETS[metal] if k not in HCP_PHASE_DROP})}" + (f' (dropped {sorted(HCP_PHASE_DROP)})' if HCP_PHASE_DROP else ''), flush=True)
# c/a guard (user 2026-09-26: "similar strategy for c/a like lattice_x and a0"; off unless set). c/a is a result, not
# a parameter, so it cannot be a box bound as lattice_x is. MINIMAX_COA_GUARD=1 (needs HCP_CIJ=1): (a) the c/a residual
# becomes exponential, r = (exp(|d|/tau) - 1) / (exp(tol/tau) - 1), d = c/a / c/a_exp - 1: 1 at the tolerance
# (MINIMAX_COA_TOL, use 0.01), 56 at 2x it; (b) a row is valid only with |d| <= tol. Round-13 Zr parked c/a at +3.04 %
# because minimax balanced every term at 0.609 of a 5 % c/a tolerance; the emulator's c/a equals LAMMPS to 0.01 %.
COA_GUARD = os.environ.get('MINIMAX_COA_GUARD') == '1' and 'c_over_a' in keys
COA_TAU = float(os.environ.get('MINIMAX_COA_TAU', '0.0025'))
# MINIMAX_COA_WEIGHT (user 2026-09-28: "we can losen a0 guard to 5% but need c/a weight higher"): multiplies the
# c/a residual inside the optimisation only, so minimax pays w times more for c/a than for any other term at the same
# residual. exact() reports the unweighted residual, so worst/tol stays comparable with every earlier row; validity
# still gates on |c/a error| <= MINIMAX_COA_TOL. Default 1 (unchanged).
COA_WEIGHT = float(os.environ.get('MINIMAX_COA_WEIGHT', '1'))
# MINIMAX_COA_SIGMA (user 2026-09-29, round 22: "We can raise this to 2.5% if it is not optimizing at all. Build it as
# some sort of sigma (add uncertainity type factor) so it will still try to improve it."): 0 = off (default). With
# sigma > 0 and the c/a guard on, (a) the gate |d| <= MINIMAX_COA_TOL becomes a hard SLSQP inequality (a joint
# physics row, 0.02 % inside during the search) instead of the exponential residual, which SLSQP had traded against
# the worst term (Ti r22: worst/tol 4.52 at c/a +1.37 % against a 1 % gate); (b) the c/a row in the minimax max is
# d / tol (at most 1 inside the gate); (c) the objective adds MINIMAX_COA_MU * (d / sigma)^2, so c/a keeps a pull
# toward experiment even when it is not the worst term. MU is in worst/tol units (0.1 = 1 raw % point at d = sigma).
COA_SIGMA = float(os.environ.get('MINIMAX_COA_SIGMA', '0'))
COA_MU = float(os.environ.get('MINIMAX_COA_MU', '0.1'))
COA_SOFT = COA_GUARD and COA_SIGMA > 0
# MINIMAX_COA_MAX (user 2026-09-30: "allow the c/a to go uptill 1.63333 (i think published had fixed c/a to 1.63)"):
# the gate's upper side reaches this absolute c/a when it lies above experiment x (1 + tol); the lower side stays at
# experiment x (1 - tol). 0 = off (symmetric gate). COA_HI is the upper side as a fraction of experiment. Ti 1.5885 ->
# +2.82 %, Zr 1.5925 -> +2.56 %; Mg (1.624, gate 1 %) keeps its 1 %, since 1.63333 is only +0.57 %.
COA_MAX = float(os.environ.get('MINIMAX_COA_MAX', '0'))
COA_HI = max(TOL.get('c_over_a', 0.0), COA_MAX / T['c_over_a'] - 1.0) if COA_MAX > 0 and 'c_over_a' in T else TOL.get('c_over_a', 0.0)
if COA_GUARD and COA_HI > TOL.get('c_over_a', 0.0): print(f"[minimax] c/a gate upper side {COA_HI:+.2%} (c/a {COA_MAX:g}), lower side {-TOL['c_over_a']:.2%}", flush=True)
# MINIMAX_VFE_OFFSET="<metal>:<points>[,...]" (user 2026-09-28, "yes" to the Mg offset): LAMMPS VFE runs above the
# emulator's for Zhou Mg (measured +7.2 to +8.6 points: e044, e024_Mg_11, e025_Mg_04, e056_Mg_10), so the VFE residual
# is scored on emulator + offset, the predicted LAMMPS error. errs_pct VFE reports that corrected value, and VFE_emu
# reports the raw emulator error. Default empty (no offset).
VFE_OFFSET = {kv.split(':')[0]: float(kv.split(':')[1]) for kv in os.environ.get('MINIMAX_VFE_OFFSET', '').split(',') if kv}.get(metal, 0.0) / 100
# HCP_A0_FIX=1 drops the offset: the Mg "LAMMPS-emulator gap" was the frozen a0 (hcp_a0_fix.py). With the fix the emulator
# gives Mg m6b VFE +8.21 % against LAMMPS +8.22 %, so emulator + 7.5 would double-count (+15.7 %).
if VFE_OFFSET and os.environ.get('HCP_A0_FIX') == '1':
    print(f'[minimax] VFE offset {VFE_OFFSET:+.1%} dropped under HCP_A0_FIX (the gap was the frozen a0)', flush=True); VFE_OFFSET = 0.0
if VFE_OFFSET: print(f'[minimax] VFE scored on emulator {VFE_OFFSET:+.1%} (LAMMPS-emulator gap)', flush=True)
# MINIMAX_CP_BASIN_MEV (user 2026-09-28, "yes" to relaxing hcp_native_basin; default 1): how far (meV/atom) the
# free-c/a hcp may relax below the ideal-c/a (sqrt(8/3)) hcp. The 1 meV cap forbade the physical relaxation for Ti and
# Zr: a harmonic estimate from the experimental Cij puts ideal -> experimental c/a at about 3.6 meV (Ti, c/a 1.588)
# and 3.0 meV (Zr, 1.593), against 0.07 meV for Mg (1.624). The cap exists to catch a lower expanded state (Zr r14:
# c/a 1.35, 25.6 meV below), so with a wider cap the same constraint also requires the free relaxation's c/a within
# MINIMAX_CP_BASIN_CA (default 3 %) of experiment: basin = min(energy term, c/a-window term), one constraint as before.
CP_BASIN_MEV = float(os.environ.get('MINIMAX_CP_BASIN_MEV', '1'))
CP_BASIN_CA = float(os.environ.get('MINIMAX_CP_BASIN_CA', '0.03'))
if CP_BASIN_MEV != 1: print(f'[minimax] hcp native basin: free c/a relaxation up to {CP_BASIN_MEV:g} meV below ideal, relaxed c/a within {CP_BASIN_CA:.0%} of experiment', flush=True)
# MINIMAX_HCP_RELAXED_A0=1 (same date): score hcp a0 on the relaxed-cell basal a (hcp_cij_objective exposes it as
# a0_relaxed), not the ideal-c/a minimum; LAMMPS relaxes both a and c (wiki "hcp a0 Is Scored at Ideal c over a").
HCP_RELAXED_A0 = os.environ.get('MINIMAX_HCP_RELAXED_A0') == '1' and HCP_CIJ and struct == 'hcp'
# MINIMAX_HCP_FD_CIJ=1 (2026-09-27, c/a trial 5): the emulator's hcp C_ij run their strain FD on the detached relaxed
# cell, so autograd drops the path through the (g, h) relaxation. Checked on Zr t2s1 row 1: dC11/dlamda autograd
# -70.7 vs central FD +86.2, dC33/dB 62.6 vs 133.1; c/a, a0, surfaces, VFE and SFE agree. With the flag on, the
# Jacobian rows of the elastic block are replaced by batched central differences of the same emulator call.
HCP_FD_CIJ = os.environ.get('MINIMAX_HCP_FD_CIJ') == '1' and struct == 'hcp' and FAM == 'Zhou'
FD_CIJ_H = float(os.environ.get('MINIMAX_HCP_FD_H', '1e-3'))   # step in box-scaled units
FD_CIJ_KEYS = [k for k in ('C11', 'C12', 'C13', 'C33', 'C44', 'bulk_modulus') if k in keys]
if HCP_FD_CIJ: print(f"[minimax] hcp C_ij Jacobian by central FD (h {FD_CIJ_H}) for {FD_CIJ_KEYS}", flush=True)
if COA_GUARD or HCP_RELAXED_A0:
    print(f"[minimax] c/a guard {COA_GUARD} (tol {TOL.get('c_over_a', 0):.2%}, tau {COA_TAU}, weight {COA_WEIGHT:g}); relaxed-cell a0 {HCP_RELAXED_A0}", flush=True)
if COA_SOFT: print(f"[minimax] c/a sigma mode: hard gate {TOL['c_over_a']:.2%}, soft pull {COA_MU:g} x (d / {COA_SIGMA:.2%})^2", flush=True)
cfg = json.loads((spec / 'src_config' / 'config.json').read_text())
if SPLIT_LAMDA and FAM == 'Zhou' and 'lamda_rho' not in cfg['box']: cfg['box']['lamda_rho'] = dict(cfg['box']['lamda'])   # density tail starts on lamda's box
HARD = {n: (lo, hi) for n, (lo, hi) in BX.FAMILY_FLOORS_CEILINGS[FAM].items()}
if FAM == 'Zhou': HARD['rhom'] = (0.30, 0.80)
# MINIMAX_HCP_LAMDA_MIN (2026-09-26, c/a trial 4): every trial-1 end point sat at lamda 0.91-0.97 against this floor
# with no box wall hit, so trial 4 lowers it; the phase margin and LAMMPS still check the basin.
if FAM == 'Zhou' and struct == 'hcp': HARD['lamda'] = (float(os.environ.get('MINIMAX_HCP_LAMDA_MIN', '0.90')), HARD.get('lamda', (None, None))[1])
# Lattice-scale guard (user 2026-09-26, hard): the potential's length scale must stay within LATX_TOL (1 %) of the
# published value or of the experimental a0; MINIMAX_LATX_TOL=0.05 only for an explicitly approved extreme case.
# The released set had drifted up to -26 % (Pt_free lattice_x 2.90 vs 3.92): such a potential no longer represents
# the metal. Zhou: lattice_x (a0 scale); ZFS: r0 (published only; r0 is not on the a0 scale); DawBaskes: a0_init.
LATX_TOL = float(os.environ.get('MINIMAX_LATX_TOL', '0.01'))
assert LATX_TOL <= 0.05, 'lattice-scale tolerance above the 5 % absolute maximum'
LATX_KEY = {'Zhou': 'lattice_x', 'ZFS': 'r0', 'DawBaskes': 'a0_init'}[FAM]
sys.path.insert(0, str(ROOT / 'tools')); import emu_to_setfl as _SET
_pub = _SET._center_vec(FAM, metal).detach().cpu().numpy().reshape(-1)
LATX_REFS = [float(_pub[json.loads((spec / 'src_config' / 'config.json').read_text())['param_names'].index(LATX_KEY)])]
if FAM != 'ZFS': LATX_REFS.append(float(T['a0']))
# MINIMAX_LATX_EXP_ONLY=1 (2026-09-29, T4 loop): the guard interval is a0_exp +- LATX_TOL only, the rule hcp_eval and
# the standings apply (|LATX| <= 1 % vs a0_exp); with the published lattice_x also a reference, Mg could reach -1.4 %.
if os.environ.get('MINIMAX_LATX_EXP_ONLY') == '1' and FAM != 'ZFS': LATX_REFS = [float(T['a0'])]
HARD[LATX_KEY] = (min(LATX_REFS) * (1 - LATX_TOL), max(LATX_REFS) * (1 + LATX_TOL))
# Split lamda (2026-10-01, user: "check ... if the split has 2 separate ranges and it makes sense"): lamda_rho gets the
# hcp lamda floor (the density keeps the 1.63-1.73 re shells too) and a ceiling where the density's smooth cut,
# at (1 + lamda_rho) re, reaches the emulator's hard cutoff rcut = clamp(1.8 a, 8, 16) A (hcp re = a). Above it f(r)
# would end on the hard step; the truncation constraint (physics()) still checks the step size inside the range.
if SPLIT_LAMDA and FAM == 'Zhou' and struct == 'hcp':
    _ah = HARD[LATX_KEY][1]; HARD['lamda_rho'] = (HARD['lamda'][0], min(max(1.8 * _ah, 8.0), 16.0) / _ah - 1.0)
    print(f"[minimax] lamda_rho hard range [{HARD['lamda_rho'][0]:.3f}, {HARD['lamda_rho'][1]:.3f}]", flush=True)
print(f'[minimax] lattice-scale guard: {LATX_KEY} in [{HARD[LATX_KEY][0]:.4f}, {HARD[LATX_KEY][1]:.4f}] '
      f'(refs {", ".join(f"{x:.4f}" for x in LATX_REFS)}, tol {LATX_TOL:.0%})', flush=True)
# MINIMAX_RHOE_BAND (user 2026-09-30: "Allow rhoe to change within 10% of published values"): rhoe is free inside
# published x (1 +- band), a hard limit; 0 = off (the round box decides; rhoe was pinned through round 25). F depends on
# rho / rhoe only and rho = fe x shape, so moving rhoe with fe scaled by the same factor is an exact no-op (wiki "rhoe
# Is an Exact Gauge With fe"). Starts outside the band are mapped onto it that way, and a round box narrower than the
# band opens to it, with the fe bounds scaled so every fe / rhoe ratio the old box held stays reachable.
RHOE_BAND = float(os.environ.get('MINIMAX_RHOE_BAND', '0'))
_PN = list(cfg['param_names'])
if RHOE_BAND > 0 and FAM == 'Zhou':
    _rp = float(_pub[_PN.index('rhoe')]); HARD['rhoe'] = (_rp * (1 - RHOE_BAND), _rp * (1 + RHOE_BAND))
    _b, _bf = cfg['box']['rhoe'], cfg['box']['fe']
    if _b['lower'] > HARD['rhoe'][0] + 1e-9 or _b['upper'] < HARD['rhoe'][1] - 1e-9:
        _flo, _fhi = HARD['rhoe'][0] * _bf['lower'] / _b['upper'], HARD['rhoe'][1] * _bf['upper'] / _b['lower']
        print(f"[minimax] rhoe band: box rhoe [{_b['lower']:.4g}, {_b['upper']:.4g}] -> [{HARD['rhoe'][0]:.4g}, {HARD['rhoe'][1]:.4g}] "
              f"(published {_rp:g} +- {RHOE_BAND:.0%}), fe [{_bf['lower']:.4g}, {_bf['upper']:.4g}] -> [{_flo:.4g}, {_fhi:.4g}]", flush=True)
        _b.update(lower=HARD['rhoe'][0], upper=HARD['rhoe'][1], center=_rp, kind='fractional')
        _bf.update(lower=_flo, upper=_fhi); _bf['center'] = min(max(_bf.get('center', _flo), _flo), _fhi)
# MINIMAX_RHOM_RANGE='lo:hi' (user 2026-09-30: "didnt we already unpin the rhom that it can go uptill 0.85?"): rhom free
# in [lo, hi], a hard limit replacing the 0.30-0.80 cap; the round box opens to it. The upper end stays below 0.85,
# the branch-ordering limit rhol = rhom rhoe < rhon = 0.85 rhoe (wiki "rhom Was Freed On Purpose"); the B200 reach boxes
# use 0.25-0.849. Empty = off (the round box decides; the T4 loop pinned rhom at 0.5 through round 25).
_rr = os.environ.get('MINIMAX_RHOM_RANGE', '')
if _rr and FAM == 'Zhou':
    HARD['rhom'] = tuple(float(v) for v in _rr.split(':')); assert HARD['rhom'][1] < 0.85, 'rhom must stay below 0.85 (branch order)'
    _b = cfg['box']['rhom']
    if _b['lower'] > HARD['rhom'][0] + 1e-9 or _b['upper'] < HARD['rhom'][1] - 1e-9:
        print(f"[minimax] rhom range: box rhom [{_b['lower']:.4g}, {_b['upper']:.4g}] -> [{HARD['rhom'][0]:.4g}, {HARD['rhom'][1]:.4g}]", flush=True)
        _b.update(lower=HARD['rhom'][0], upper=HARD['rhom'][1], kind='fractional')


def to_rhoe_band(V):
    """Map rows (n, d) onto the rhoe band: rhoe clipped into it, fe scaled by the same factor (exact no-op)."""
    V = np.array(V, dtype=np.float64)
    if SPLIT_LAMDA and V.ndim == 2 and V.shape[1] == len(_PN) and 'lamda_rho' not in _PN:   # 14-col rows: lamda_rho = lamda
        V = np.concatenate([V, V[:, [_PN.index('lamda')]]], axis=1)
    elif SPLIT_LAMDA and V.ndim == 2 and _PN[-1] == 'lamda_rho' and V.shape[1] == len(_PN) - 1:   # split spec (<M>_t4split), 14-col prior best
        V = np.concatenate([V, V[:, [_PN.index('lamda')]]], axis=1)
    if RHOE_BAND > 0 and FAM == 'Zhou':
        ir, ife = _PN.index('rhoe'), _PN.index('fe'); t = np.clip(V[:, ir], *HARD['rhoe'])
        V[:, ife] *= t / V[:, ir]; V[:, ir] = t
    return V


def _score_rows(z):
    """report.py's score: worst |err|/tol per row, +inf where the phase guard fails."""
    W = [np.abs((z[f'pred_{k}'] - T[k]) / abs(T[k])) / TOL.get(k, .10) for k in keys if f'pred_{k}' in z.files]  # archives lack the hcp phase terms
    W.append(np.abs((z[f'pred_{obs}'] - t_sfe) / abs(t_sfe)) / SFE_TOL)
    if OBJ == 'sum':   # weighted raw % sum over RAW_KEYS
        R = [SUM_W[k] * 100 * np.abs((z[f'pred_{k}'] - T[k]) / abs(T[k])) for k in RAW_KEYS if k != 'SFE' and f'pred_{k}' in z.files]
        W = R + [SUM_W['SFE'] * 100 * np.abs((z[f'pred_{obs}'] - t_sfe) / abs(t_sfe))]
    w = (np.sum if OBJ == 'sum' else np.max)(np.stack(W, 1), 1); w[~np.isfinite(w)] = np.inf
    if 'pred_phase_margin' in z.files: w[~(z['pred_phase_margin'] >= 1e-3)] = np.inf
    return w


def prior_best():
    """The pair's own minimax best from earlier rounds, unmapped. pool.py only carries it forward rescaled
    to exact a0/E_coh (the transfer rule), which undoes the tolerance minimax spent on a0 and E_coh."""
    got = []
    for rr in range(r + 1):
        # Every valid finished start in any minimax result.json, this round included: a cancelled or
        # timed-out job keeps its finished starts there but never writes best.npz.
        # split set (<M>_t4split, 2026-10-01): the 14-parameter set's rows and the split rows run under <M>_t4 are starts too
        _dirs = [pair] + ([f'{metal}_t4'] if SPLIT_LAMDA and pair.endswith('split') else [])
        for rp in (rp for _d in _dirs for rp in (HERE / f'round_{rr}' / _d).glob('minimax_*/result.json')):
            try: d = json.loads(rp.read_text())
            except Exception: continue
            for x in d.get('results', []):
                # c/a sigma mode: a row that failed only an older, tighter c/a gate (Ti r22: 1 %) is a start too;
                # exact() re-scores every start, so a start that is invalid now is repaired or reported, never promoted
                _a = x['after']; _ca = (_a.get('errs_pct') or {}).get('c_over_a')
                _ok = _a.get('valid') or (COA_SOFT and _ca is not None and -100 * TOL['c_over_a'] - 1e-9 <= _ca <= 100 * COA_HI + 1e-9
                                          and (_a.get('phase_margin') or -1) >= MARGIN_MIN and (_a.get('physics_min') is None or _a['physics_min'] >= -1e-9))
                if _ok and np.isfinite(_a['worst']):
                    got.append((float(metric(_a)), np.array(x['params'], dtype=np.float64)[None, :], f'r{rr}:{rp.parent.name}'))
        # The pair's own driver polish rows (GPU lanes), scored as report.py scores them. For ZFS this is
        # the only prior source: ZFS is outside pool.py and has no seed_exact entry.
        for bp in (HERE / f'round_{rr}' / pair).glob('runs_*/*/*/*/best.npz'):
            if 'runs_minimax_' in str(bp): continue
            try:
                z = np.load(bp); w = _score_rows(z)
            except Exception: continue
            i = int(np.argmin(w))
            if np.isfinite(w[i]): got.append((float(w[i]), z['params'][i:i + 1].astype(np.float64), f'r{rr}:{bp.parents[3].name} row {i}'))
        if rr == r: continue
        # Earlier rounds' best exact-valid seed (seed_exact.py). Mo's round-2 pass (0.977) sat in the round-3
        # pool but below the top 8, behind proxy-better, phase-invalid rows.
        se = HERE / f'round_{rr}' / 'seed_exact.json'
        b = json.loads(se.read_text()).get(pair, {}).get('best') if se.exists() else None
        if b and b.get('valid') and OBJ == 'max':   # seed_exact stores worst only
            V0 = np.load(HERE / f'round_{rr}' / pair / 'seed_elite.npz')['params'].astype(np.float64)
            got.append((float(b['worst']), V0[b['row']:b['row'] + 1], f"r{rr}:seed_exact row {b['row']}"))
    if not SPLIT_LAMDA:   # a 15-column split-lamda row is a different form; collapsing it to one lamda breaks it (Zr 606026)
        got = [g for g in got if g[1].shape[1] == len(_PN)]
    return min(got, key=lambda x: x[0]) if got else None


pb = prior_best()
if pb is not None: pb = (pb[0], to_rhoe_band(pb[1]), pb[2])
if pb is not None:
    # A prior-round pass can lie outside this round's seed-hull TEST box (Mo: the round-2 0.977 seed scored
    # 9.5 once clipped into the round-3 box). Widen only the violated bounds, just enough to contain it.
    names = list(np.load(spec / 'seed_elite.npz')['param_names'])
    if SPLIT_LAMDA and 'lamda_rho' not in names: names.append('lamda_rho')
    # A prior row outside a hard physics limit is not used (user windows may now widen; physics may not).
    def _out(n, x):
        lo, hi = HARD.get(n, (None, None)); return (lo is not None and x < lo) or (hi is not None and x > hi)
    if any(_out(n, x) for n, x in zip(names, pb[1][0])):
        print(f'[minimax] prior start {pb[2]} breaks a hard physics limit; not used', flush=True); pb = None
for n, x in (zip(names, pb[1][0]) if pb is not None else ()):
    if n in DERIVED: continue  # rebuilt by BoxSpec.scale, never bounded
    bx = cfg['box'][n]; span = bx['upper'] - bx['lower']
    if x < bx['lower']: print(f"[minimax] widen {n} lower {bx['lower']:.4g} -> {x - 1e-3 * span:.4g} for the prior start", flush=True); bx['lower'] = float(x - 1e-3 * span)
    if x > bx['upper']: print(f"[minimax] widen {n} upper {bx['upper']:.4g} -> {x + 1e-3 * span:.4g} for the prior start", flush=True); bx['upper'] = float(x + 1e-3 * span)
# Clamp the round's lattice-scale bounds into the guard; a box wholly outside it becomes the guard interval.
_bx = cfg['box'][LATX_KEY]; _lo, _hi = HARD[LATX_KEY]
_bx['lower'], _bx['upper'] = max(_bx['lower'], _lo), min(_bx['upper'], _hi)
if _bx['lower'] >= _bx['upper']: _bx['lower'], _bx['upper'] = _lo, _hi
if 'center' in _bx: _bx['center'] = min(max(_bx['center'], _bx['lower']), _bx['upper'])
# MINIMAX_PIN='lamda=0.80[:name=value...]' (2026-09-27, c/a trial 5 lamda profile): hold a parameter at a value.
# The box and the hard limit both shrink to value +-1e-4 (relative), so SLSQP cannot move it and widen() cannot
# reopen it; starts are clipped onto the pin and every other parameter re-optimises.
PIN = {kv.split('=')[0]: float(kv.split('=')[1]) for kv in os.environ.get('MINIMAX_PIN', '').split(':') if kv}
for n, x in PIN.items():
    lo, hi = x - 1e-4 * abs(x), x + 1e-4 * abs(x); cfg['box'][n].update(lower=lo, upper=hi); HARD[n] = (lo, hi)
    if 'center' in cfg['box'][n]: cfg['box'][n]['center'] = x
if PIN: print(f'[minimax] pinned {PIN}', flush=True)
box = DR.BoxSpec(FAM, metal, dev, box_json=cfg['box'])
assert list(box.names) == names if pb is not None else True
inst = DR.build_emulator(FAM, metal, struct).to(dev)
tb = DR.TargetBundle(FAM, metal, gsfe_guard=False, fault_fit=False, gsfe_relax_layers=8,
                     gsfe_final_relax_layers=8, gsfe_check_convergence=False)
# SFE at infinite relaxed thickness (2026-09-23, user: "Ensure accuracy and precision" for SFE). The relaxed
# fault energy converges as 1/L in the relaxed-layer count, in the emulator and in LAMMPS alike (Ag ISF 17.96,
# 16.00, 14.96, 14.42 at L = 4, 8, 16, 32). The fit's L = 8 read Ag +15 % and Cu +2 % high. Scored instead:
# 2 g(16) - g(8), which matches the LAMMPS z -> inf value to 0.3 % (Ag 13.91 vs 13.87, Cu 44.55 vs 44.51).
# MINIMAX_SFE_EXTRAP=0 restores the 8-layer score.
SFE_EXTRAP = os.environ.get('MINIMAX_SFE_EXTRAP', '1') == '1'
tb16 = DR.TargetBundle(FAM, metal, gsfe_guard=False, fault_fit=False, gsfe_relax_layers=16,
                       gsfe_final_relax_layers=16, gsfe_check_convergence=False) if SFE_EXTRAP else None


NR = len(keys) + 2  # scored residuals (keys, SFE, LATX); y[NR] = phase margin; y[NR+1:] = joint physics constraints (>= 0)
IX = {n: i for i, n in enumerate(json.loads((spec / 'src_config' / 'config.json').read_text())['param_names'])}
if SPLIT_LAMDA and 'lamda_rho' not in IX: IX['lamda_rho'] = list(box.names).index('lamda_rho')   # appended by the patch
# Exponential lattice-scale penalty (user 2026-09-26: "closer is better ... checking lattice_x == a0"). Scored like
# any other term, in tolerance units: r = (exp(|d|/tau) - 1) / (exp(0.01/tau) - 1), d = lattice_x/a0_exp - 1
# (ZFS: r0/r0_published - 1). r = 1 at |d| = 1 %, 0.12 at 0.5 %, 56 at 2 %, 9e6 at 5 %: the normalisation stays at
# 1 % even when MINIMAX_LATX_TOL raises the hard guard, so any drift is paid for exponentially. The SLSQP
# objective also carries LATX_MU * r, so a closer lattice scale wins even when this term is not the worst one.
LATX_REF = float(T['a0']) if FAM != 'ZFS' else LATX_REFS[0]
LATX_TAU = float(os.environ.get('MINIMAX_LATX_TAU', '0.0025'))
LATX_MU = float(os.environ.get('MINIMAX_LATX_MU', '0.05'))
# MINIMAX_LATX_SCORE_TOL (user 2026-09-28, "losen a0 guard to 5%"; default 0.01): the |d| at which the lattice
# penalty reaches 1. Set with MINIMAX_LATX_TOL=0.05 and MINIMAX_LATX_TAU=0.0125 (= tol/4, the same shape as the 1 %
# default): r = 0.07 at 2 %, 0.44 at 4 %, 1 at 5 %. LATX_MU still pulls lattice_x towards a0_exp.
LATX_SCORE_TOL = float(os.environ.get('MINIMAX_LATX_SCORE_TOL', '0.01'))
assert LATX_SCORE_TOL <= LATX_TOL + 1e-12, 'lattice penalty tolerance wider than the hard guard'
_LATX_NORM = float(np.expm1(LATX_SCORE_TOL / LATX_TAU))


def physics(v):
    """Joint physics constraints of the Zhou form, each >= 0 when satisfied (see WIDEN_STEPS comment)."""
    g = lambda n: v[:, IX[n]]
    if FAM == 'DawBaskes': return []  # knot floors (HARD) are the only limits; setfl tabulates any knot set
    if FAM == 'ZFS':
        # ZFS: the erfc switch runs from rs to r0_cut (Eq. 4), so it needs rs < r0_cut with room (>= 2 %);
        # C2 embedding continuity holds by construction (BoxSpec.scale) and the driver's
        # zfs_embedding_valid check still gates `ok` through bulk_valid.
        return [(g('r0_cut') - g('rs')) / g('r0_cut') - 0.02]
    a = g('lattice_x'); xc = (1.8 * a).clamp(8.0, 16.0) / (a * getattr(inst, '_re_over_a', np.sqrt(3.0) / 2.0))  # rcut / re
    # Truncation: each term at rcut is <= 1e-3 of its value at re, i.e. exp(-k (xc-1)) / (1 + (xc-c)^20) <= 1e-3
    # (attractive pair term and density: beta, lamda; repulsive term: alpha, kappa). Log form, scaled to O(1).
    L3 = float(np.log(1e3))
    tr = lambda k, c: (g(k) * (xc - 1) + torch.log1p((xc - g(c)) ** 20) - L3) / L3
    trb = torch.minimum(tr('beta', 'lamda'), tr('beta', 'lamda_rho')) if 'lamda_rho' in IX else tr('beta', 'lamda')   # density tail too
    return [g('alpha') - g('beta'), g('lamda') - g('kappa'), trb, tr('alpha', 'kappa')]


# Embedding-junction band (user decision 2026-09-23: "if it doesnt break physics then change it after
# testing"). Zhou's F(rho) is spliced at 0.85 and 1.15 rho_e, where F'' jumps. Rows whose bulk density sat
# at a junction (Pt 1.171, Mo 0.850, Ta 0.848, W 0.846) change branch inside a 0.5 % strain, so their
# elastic response depends on the strain amplitude (Pt B -34 % in LAMMPS at +-1 %). The band keeps
# +-RHO_STRAIN isotropic lattice strain on one branch: ln-gap to the nearer junction >= RHO_STRAIN *
# |dln rho / dln a| (3-7 across the fitted rows). Any branch is allowed; only the junction is excluded.
# MINIMAX_A0_GAP=<frac> (2026-09-29, T4 loop): the scored a0 must lie within <frac> of lattice_x, as an SLSQP
# constraint (gap - |a0/lattice_x - 1|) x 100 >= 0 that also gates validity. The standings reject rows with a gap
# above 2 % (hcp_eval HCP_A0_LATX_TOL=2); round-18 Mg minimax reached 3.9 % raw with gaps of -3.4 to -3.7 %, all void.
A0_GAP = float(os.environ.get('MINIMAX_A0_GAP', '0'))
RHO_BAND = FAM == 'Zhou' and os.environ.get('MINIMAX_RHO_BAND', '1') == '1'
RHO_STRAIN = float(os.environ.get('MINIMAX_RHO_STRAIN', '0.01'))
# SLSQP converges onto an active band (Pt bandtest: -1.0e-6 against the -1e-9 validity cut), so the search
# aims 1 % of the required gap inside it, as MARGIN_SEARCH does for the phase margin; validity stays at >= 0.
RHO_BAND_SEARCH = 0.01
# MINIMAX_PHASE_SCAN=1 (2026-09-30, user: "Add the energy difference guard for minimal"; "add e_hcp e_bcc and e_fcc
# and set up rules such that gradients passes"): one SLSQP row per competitor family (sc, bcc, fcc, diamond, simple
# hexagonal, open4), E_G - E_hcp - PHASE_SCAN_MEV >= 0 in meV/atom, on the postcheck's own lattice_scan grid
# (phase_scan_rows.py), with the envelope gradient at the grid minimum. Zr r23 minimax reached 9.92 % with simple
# hexagonal 228 meV/atom below hcp because phase_margin compares hcp with bcc and fcc only. The search aims
# PHASE_SCAN_SEARCH meV above the 1 meV validity cut, as MARGIN_SEARCH does. Kept before rho_band (solve() expects it last).
PHASE_SCAN = struct == 'hcp' and os.environ.get('MINIMAX_PHASE_SCAN', '0') == '1'
PHASE_SCAN_MEV, PHASE_SCAN_SEARCH = 1.0, float(os.environ.get('MINIMAX_PHASE_SCAN_SEARCH', '0.5'))
if PHASE_SCAN:
    sys.path.insert(0, str(HERE)); import phase_scan_rows as PSR
    print(f"[minimax] phase scan rows on: {PSR.GROUPS} - hcp >= {PHASE_SCAN_MEV:g} meV (search +{PHASE_SCAN_SEARCH:g})", flush=True)
# MINIMAX_BEXP='<V/V0>:<B min GPa>' (user 2026-10-04: "Hold Ti; search for a stable Cauchy row" - "Add a B' guard to
# the Ti minimax and DE runs"): hcp only. Local bulk modulus V d2E/dV2 at fixed relaxed c/a, at V = <V/V0> x the relaxed
# volume (isotropic scaling, no internal relaxation: hcp sites are symmetry-fixed), must be >= <B min>. Every Cauchy-fitted
# Ti row (r984 19d, r991 22c/22d) had B' 34-39 and B(+3 % V) <= 4 GPa, against 61 GPa for the shipped Ti_dopt, and 19d
# lost hcp at 450 K in NPT. Same quantity as scratchpad evpy/bprime.py Bloc(); search aims BEXP_SEARCH GPa above the cut.
_bx = os.environ.get('MINIMAX_BEXP', '')
# Several points join with '+' ('1.03:45+1.06:15', 2026-10-04): Ti r995 rows with B(+3 %) 47 but B(+6 %) -7 held hcp to
# 850 K, then expanded without bound (V +47 %) at 970 K. P['B_exp'] reports the first point.
BEXPS = [(float(_s.split(':')[0]), float(_s.split(':')[1])) for _s in _bx.split('+')] if _bx and struct == 'hcp' and FAM == 'Zhou' else []
BEXP = BEXPS[0] if BEXPS else None
BEXP_SEARCH, BEXP_DV = 2.0, 0.005
for _f, _b in BEXPS:
    print(f"[minimax] expansion guard on: B(V = {_f:g} V0, fixed c/a) >= {_b:g} GPa (search +{BEXP_SEARCH:g})", flush=True)
# MINIMAX_BCC_FLOOR=<meV> (user 2026-10-04: "Add bcc-hcp floor" for Ti): hcp only, guard not target. E_bcc - E_hcp (phase
# energies of the phase-margin check, hcp in its native basin) must be >= <meV>. Ti r994 24c met the 1 meV margin with bcc
# 1.5 meV above hcp and turned bcc in NPT between 700 and 800 K (experiment: 1155 K); Ti_dopt held hcp at 970 K.
BCC_FLOOR = float(os.environ.get('MINIMAX_BCC_FLOOR', '0')) if struct == 'hcp' and FAM == 'Zhou' else 0.0
BCC_FLOOR_SEARCH = 1.0
if BCC_FLOOR > 0:
    print(f"[minimax] bcc-hcp floor on: E_bcc - E_hcp >= {BCC_FLOOR:g} meV/atom (search +{BCC_FLOOR_SEARCH:g})", flush=True)


def b_expanded(v, a, q, f0=None):
    """Local bulk modulus (GPa) at V = f0 (default BEXP[0]) x V(a, q), fixed c/a q; (B,) tensor, differentiable in v, a, q."""
    common = sys.modules[type(inst).__module__]._get_common()
    p = inst._unpack(v); C = inst.derived_F_constants(p); a = a.reshape(-1); q = q.reshape(-1)
    ci = float(np.sqrt(8.0 / 3.0))
    radius, _ = common.bounded_cutoff_topology(0.9 * a.detach(), inst._cutoff_per_bird(p).detach())
    nb = common.enumerate_neighbor_vectors('hcp', rmax_over_a=radius)
    vAA = nb['vecs_AA'].to(device=a.device, dtype=a.dtype); vAB = nb['vecs_AB'].to(device=a.device, dtype=a.dtype)
    E = []
    f0 = BEXP[0] if f0 is None else f0
    for f in (f0 * (1 - BEXP_DV), f0, f0 * (1 + BEXP_DV)):
        s = f ** (1.0 / 3.0)
        F = torch.diag_embed(torch.stack([s * torch.ones_like(q), s * torch.ones_like(q), s * q / ci], -1))
        E.append(inst._energy_at_strain_vectors(a, p, C, F, vAA, vAB, None))
    V = f0 * np.sqrt(3.0) / 4.0 * a ** 3 * q   # per atom
    return V * (E[0] - 2 * E[1] + E[2]) / (V * BEXP_DV) ** 2 * 160.21766


def bulk_rho(v, a):
    """rho_bulk / rho_e at lattice constant a (B,), same shells, cutoff and f(r) as the emulator's energy."""
    p = inst._unpack(v); a = a.reshape(-1)
    if inst._effective_structure() == 'hcp':
        common = sys.modules[type(inst).__module__]._get_common()
        radius, _ = common.bounded_cutoff_topology(a.detach(), inst._cutoff_per_bird(p).detach())
        sn, sr = common.complete_lattice_shells('hcp', radius, dtype=a.dtype, device=a.device)
    else:
        sn, sr = inst.shell_n.to(a.device), inst.shell_r.to(a.device)
    r = sr.unsqueeze(0) * a.unsqueeze(-1)
    re = (p['lattice_x'] * getattr(inst, '_re_over_a', np.sqrt(3.0) / 2.0)).unsqueeze(-1)  # bcc default, as the emulator
    f = inst.electron_density(r, re, p['fe'].unsqueeze(-1), p['beta'].unsqueeze(-1), p.get('lamda_rho', p['lamda']).unsqueeze(-1))
    f = f * (r < inst._cutoff_per_bird(p).unsqueeze(-1)).to(f.dtype)
    return (sn.unsqueeze(0) * f).sum(-1) / p['rhoe']


def rho_band(v, a0):
    """[gap / (RHO_STRAIN * slope) - 1] >= 0; empty when the band is off."""
    if not RHO_BAND: return []
    x = bulk_rho(v, a0); s = (torch.log(bulk_rho(v, a0 * (1 - RHO_STRAIN))) - torch.log(bulk_rho(v, a0 * (1 + RHO_STRAIN)))) / (2 * RHO_STRAIN)
    gap = torch.minimum(torch.log(1.15 / x).abs(), torch.log(0.85 / x).abs())
    return [gap / (RHO_STRAIN * s.abs()) - 1]


def residuals(u_np, pts, grad):
    """Signed r_k (errors in tolerance units, SFE last) and phase margin (eV); optional Jacobian d/du."""
    # Always build the graph: evaluate() calls autograd.grad internally (relaxations), which raises
    # under no_grad (driver.py strict_score docstring). grad=False just skips the Jacobian.
    u = torch.tensor(u_np[None, :], device=dev, requires_grad=True)
    _, bok, vok, P = DR.evaluate(box.scale(u), inst, FAM, tb, 'newton', False, gsfe_points_override=pts)
    if HCP_RELAXED_A0: P = dict(P, a0_ideal_ca=P['a0'], a0=P['a0_relaxed'])  # rho_band below keeps the ideal-c/a a0
    if HCP_PHASE: P = dict(P, dE_fcc_hcp=P['phase_E_fcc'] - P['phase_E_hcp'], dE_bcc_hcp=P['phase_E_bcc'] - P['phase_E_hcp'])
    if CAUCHY: P = dict(P, **cauchy_terms(P, struct == 'hcp'))
    y = [(P[k] - T[k]) / abs(T[k]) / TOL.get(k, .10) for k in keys]
    for _k, _o in SURF_OFFSET.items():
        if _k in keys: y[keys.index(_k)] = y[keys.index(_k)] + _o / TOL.get(_k, .10)
    if COA_GUARD:
        _dc = P['c_over_a'] / T['c_over_a'] - 1.0
        _tc = COA_HI if float(torch.as_tensor(_dc).detach().reshape(-1)[0]) > 0 else TOL['c_over_a']   # side of the gate (MINIMAX_COA_MAX)
        if COA_SOFT: y[keys.index('c_over_a')] = _dc / _tc
        else: y[keys.index('c_over_a')] = COA_WEIGHT * torch.expm1(torch.sqrt(_dc * _dc + 1e-12) / COA_TAU) / float(np.expm1(_tc / COA_TAU))
    if VFE_OFFSET and 'VFE' in keys: y[keys.index('VFE')] = y[keys.index('VFE')] + VFE_OFFSET / TOL['VFE']
    sfe = P[obs]
    if SFE_EXTRAP:
        _, _, _, P16 = DR.evaluate(box.scale(u), inst, FAM, tb16, 'newton', False, gsfe_points_override=pts)
        sfe = 2 * P16[obs] - P[obs]; P = dict(P, **{obs: sfe, f'{obs}_L8': P[obs], f'{obs}_L16': P16[obs]})
    y.append((sfe - t_sfe) / abs(t_sfe) / SFE_TOL)
    _d = box.scale(u)[0, IX[LATX_KEY]] / LATX_REF - 1.0
    y.append(torch.expm1(torch.sqrt(_d * _d + 1e-10) / LATX_TAU) / _LATX_NORM)
    # hcp: the free-c/a relaxation can leave the native basin (Zr r14: c/a 1.38, a 3.78, grad 0.65) and report a
    # margin against that lower state. The basin constraint below catches that (the free hcp must stay within
    # 1 meV of the scored hcp); with it in place phase_margin is measured inside the native basin, as LAMMPS's
    # box relaxation does. A close-packed-reference margin (tried 05:00-10:50) wrongly failed the shipped
    # Ti_free (+0.86 vs +1.5 meV: a 0.64 meV in-basin c/a relaxation), so it was dropped.
    y.append(P['phase_margin'])
    # hcp native basin (same flag): the free-c/a relaxed hcp may lie at most 1 meV below the close-packed native,
    # else the potential has a lower expanded state (Zr r14 rerun: c/a 1.35, a 3.77, 25.6 meV below). Kept
    # before rho_band, whose constraint solve() expects last.
    basin = []
    if struct == 'hcp' and CP_MARGIN and 'phase_E_hcp_close_packed' in P:
        basin = [(P['phase_E_hcp'] - P['phase_E_hcp_close_packed']) / 1e-3 + CP_BASIN_MEV]
        if CP_BASIN_MEV != 1 and 'c_over_a' in T and 'phase_hcp_ca' in P:   # c/a window, in % of experiment (see MINIMAX_CP_BASIN_MEV)
            _dca = P['phase_hcp_ca'].reshape(-1)[0] / T['c_over_a'] - 1.0
            basin = [torch.minimum(basin[0].reshape(-1)[0], (CP_BASIN_CA - torch.sqrt(_dca * _dca + 1e-12)) * 100)]
    # a0 gap (MINIMAX_A0_GAP, see its definition): scored a0 against lattice_x, in %; the search aims 0.02 % inside.
    gap = []
    if A0_GAP:
        _g = P['a0'].reshape(-1)[0] / box.scale(u)[0, IX[LATX_KEY]] - 1.0
        gap = [(A0_GAP - torch.sqrt(_g * _g + 1e-12)) * 100 - (0.02 if grad else 0.0)]
    coa = [(_tc - torch.sqrt(_dc * _dc + 1e-12)) * 100 - (0.02 if grad else 0.0)] if COA_SOFT else []
    scan = []
    if PHASE_SCAN:
        _R, _ = PSR.rows(FAM, metal, box.scale(u))
        scan = [_R[g] - PHASE_SCAN_MEV - (PHASE_SCAN_SEARCH if grad else 0.0) for g in PSR.GROUPS]
    bexp = []
    if BEXP:   # expansion stiffness (MINIMAX_BEXP), in units of B min
        _bs = [b_expanded(box.scale(u), P['a0_relaxed'], P['c_over_a'], _f) for _f, _ in BEXPS]
        P = dict(P, B_exp=_bs[0])
        bexp = [(_B.reshape(-1)[0] - _b - (BEXP_SEARCH if grad else 0.0)) / _b for _B, (_, _b) in zip(_bs, BEXPS)]
    if BCC_FLOOR > 0:   # bcc-hcp floor (MINIMAX_BCC_FLOOR), in units of the floor
        bexp = bexp + [((P['phase_E_bcc'] - P['phase_E_hcp']) / 1e-3 - BCC_FLOOR - (BCC_FLOOR_SEARCH if grad else 0.0)) / BCC_FLOOR]
    y += physics(box.scale(u)) + basin + gap + coa + scan + bexp + rho_band(box.scale(u), P.get('a0_ideal_ca', P['a0']))
    y = torch.stack([x.reshape(-1)[0] for x in y])
    ok = bool(bok.reshape(-1)[0]) and bool(vok.reshape(-1)[0])
    yv = y.detach().cpu().numpy()
    # A non-finite step (Ti narrow, 597369: a0 -280 %, rest NaN) would poison SLSQP's line search. Report it
    # as a large finite violation (margin -1 eV, residuals +-1e3) with a zero Jacobian row so SLSQP backs off.
    bad = ~np.isfinite(yv)
    if bad.any():
        yv = yv.copy(); yv[:NR][bad[:NR]] = 1e3; yv[NR:][bad[NR:]] = -1.0
        ok = False
    ok = ok and bool(np.all(yv[NR + 1:] >= -1e-9))
    if CP_MARGIN and '_phase_valid' in P: ok = ok and bool(float(P['_phase_valid'].reshape(-1)[0]) == 1.0)
    if not grad:
        return yv, None, ok, P
    J = np.zeros((len(yv), len(u_np)))
    for i in range(len(yv)):
        g, = torch.autograd.grad(y[i], u, retain_graph=i < len(yv) - 1, allow_unused=True)
        if g is not None and not bad[i]: J[i] = torch.nan_to_num(g, nan=0.0).detach().cpu().numpy().reshape(-1)
    if HCP_FD_CIJ:
        for k, row in fd_cij_rows(u_np).items():
            i = keys.index(k)
            if not bad[i]: J[i] = row
    return yv, J, ok, P


def cij_batch(U):
    """hcp elastic block for a (B, n) batch of box coordinates, through the same emulator calls forward() uses."""
    with torch.enable_grad():
        v = box.scale(torch.tensor(U, device=dev))
        p = inst._unpack(v); C = inst.derived_F_constants(p)
        el = inst.elastic_constants(inst.equilibrium_lattice(p, C), p, C)
    return {k: el['BM' if k == 'bulk_modulus' else k].detach().cpu().numpy().reshape(-1) for k in FD_CIJ_KEYS}


def fd_cij_rows(u_np):
    """Central-difference Jacobian rows d r_k / d u for the hcp elastic residuals (one batched call, 2n points)."""
    n = len(u_np); U = np.repeat(u_np[None, :], 2 * n, 0)
    U[np.arange(n), np.arange(n)] += FD_CIJ_H; U[n + np.arange(n), np.arange(n)] -= FD_CIJ_H
    c = cij_batch(U)
    if CAUCHY: c.update(cauchy_terms(c, True))   # derived terms differenced at the same 2n points (MINIMAX_CAUCHY)
    return {k: np.nan_to_num((c[k][:n] - c[k][n:]) / (2 * FD_CIJ_H) / abs(T[k]) / TOL.get(k, .10))
            for k in FD_CIJ_KEYS + ([k for k in keys if k.startswith(('Pc', 'Cauchy'))] if CAUCHY else [])}


def exact(u_np, pts=17):
    y, _, ok, P = residuals(u_np, pts, False)
    r_ = list(y[:NR])
    if COA_GUARD and COA_WEIGHT != 1 and not COA_SOFT: r_[keys.index('c_over_a')] = r_[keys.index('c_over_a')] / COA_WEIGHT  # report unweighted
    w = float(np.max(np.abs(r_)))
    names = keys + ['SFE']
    preds = {k: float(x.detach().reshape(-1)[0]) for k, x in P.items() if torch.is_tensor(x) and x.numel() == 1}
    lx = float(box.scale(torch.tensor(u_np[None, :], device=dev))[0, IX[LATX_KEY]])
    errs = {n: round(float(x * (100 * (TOL.get(n, .10) if n != 'SFE' else SFE_TOL))), 2) for n, x in zip(names, r_[:-1])}
    errs['LATX'] = round(100 * (lx / LATX_REF - 1), 3)   # signed % deviation of the lattice scale from a0_exp
    if VFE_OFFSET and 'VFE' in errs: errs['VFE_emu'] = round(errs['VFE'] - 100 * VFE_OFFSET, 2)   # VFE above is emulator + offset
    in_guard = HARD[LATX_KEY][0] <= lx <= HARD[LATX_KEY][1]
    if COA_GUARD:  # the exponential residual is not a % error: report c/a as signed %, and gate validity on it
        errs['c_over_a'] = round(100 * (preds['c_over_a'] / T['c_over_a'] - 1), 3)
        in_guard = in_guard and -100 * TOL['c_over_a'] - 1e-9 <= errs['c_over_a'] <= 100 * COA_HI + 1e-9
    return dict(worst=w, sum_pct=round(raw_sum(errs), 2), wsum_pct=round(SW.wsum(errs, SUM_W), 2), valid=bool(ok and y[NR] >= MARGIN_MIN and in_guard), phase_margin=float(y[NR]),
                physics_min=float(np.min(y[NR + 1:])) if len(y) > NR + 1 else None, latx_penalty=float(r_[-1]),
                errs_pct=errs), preds


SOLVE_CAP = None   # weighted stage 2: raw fraction; |r_k| * tol_k <= SOLVE_CAP for every RAW_KEYS residual. A global,
                   # not an argument: hcp_cma/hcp_eval.py cuts this file's source at the exact line 'def solve(u0):'.


def solve(u0):
    if OBJ == 'sum': return solve_sum(u0)
    cap = SOLVE_CAP
    cache = {}
    def ev(x):
        kx = x[:-1].tobytes()
        if kx not in cache:
            cache.clear(); cache[kx] = residuals(np.clip(x[:-1], 0, 1), PTS, True)
        return cache[kx]
    nr = NR
    hist = []
    ci = np.array([i for i, k in enumerate(keys + ['SFE']) if k in RAW_KEYS], int) if cap is not None else np.zeros(0, int)
    cv = np.array([cap / (TOL.get(k, .10) if k != 'SFE' else SFE_TOL) for k in np.array(keys + ['SFE'])[ci]]) if len(ci) else np.zeros(0)
    ica = keys.index('c_over_a') if COA_SOFT else None
    def kca(yc):   # d / sigma = kca * (c/a row); the row is d over the gate side it lies on (MINIMAX_COA_MAX)
        return ((COA_HI if yc > 0 else TOL['c_over_a']) / COA_SIGMA) if COA_SOFT else 0.0
    def f(x):
        y = ev(x)[0]; v = x[-1] + LATX_MU * float(y[nr - 1])
        return v + COA_MU * (kca(float(y[ica])) * float(y[ica])) ** 2 if COA_SOFT else v
    def fg(x):
        y, J, _, _ = ev(x); g = np.zeros_like(x); g[:-1] = LATX_MU * J[nr - 1]; g[-1] = 1.0
        if COA_SOFT: g[:-1] += 2 * COA_MU * kca(float(y[ica])) ** 2 * float(y[ica]) * J[ica]
        return g
    def cons(x):
        y, _, _, _ = ev(x); rr = y[:nr]
        ph = y[nr + 1:].copy()
        if RHO_BAND: ph[-1] -= RHO_BAND_SEARCH
        c = np.concatenate([x[-1] - rr, x[-1] + rr, [(y[nr] - MARGIN_SEARCH) * 1e3], ph * 10, cv - rr[ci], cv + rr[ci]])
        hist.append(dict(t=float(x[-1]), worst=float(np.max(np.abs(rr))), margin_meV=float(y[nr] * 1e3)))
        return c
    def cons_jac(x):
        y, J, _, _ = ev(x); Jr = J[:nr]
        one = np.ones((nr, 1))
        k = len(y) - nr - 1
        z = np.zeros((len(ci), 1))
        return np.vstack([np.hstack([-Jr, one]), np.hstack([Jr, one]), np.hstack([J[nr:nr + 1] * 1e3, [[0.0]]]),
                          np.hstack([J[nr + 1:] * 10, np.zeros((k, 1))]), np.hstack([-Jr[ci], z]), np.hstack([Jr[ci], z])])
    y0, _, _, _ = residuals(u0, PTS, False)
    x0 = np.concatenate([u0, [float(np.max(np.abs(y0[:nr]))) * 1.01]])
    bounds = [(0.0, 1.0)] * len(u0) + [(0.0, 50.0)]
    res = minimize(f, x0, jac=fg, method='SLSQP', bounds=bounds,
                   constraints=[dict(type='ineq', fun=cons, jac=cons_jac)],
                   options=dict(maxiter=MAXITER, ftol=1e-4, disp=True))
    return np.clip(res.x[:-1], 0, 1), res, hist


def solve_sum(u0):
    """MINIMAX_OBJECTIVE=sum: min sum_k s_k over the RAW_KEYS rows (tolerance units; raw % / 10 at TOL 0.10) s.t.
    -s_k <= r_k <= s_k; every other scored row |r| <= SUM_GATE; phase margin, joint physics rows, rho band as solve()."""
    n, nr = len(u0), NR
    cache = {}
    def ev(x):
        kx = x[:n].tobytes()
        if kx not in cache:
            cache.clear(); cache[kx] = residuals(np.clip(x[:n], 0, 1), PTS, True)
        return cache[kx]
    rn = keys + ['SFE']   # y[:nr] = keys, SFE, lattice penalty
    si = np.array([i for i, k in enumerate(rn) if k in RAW_KEYS], int); K = len(si)
    oi = np.array([i for i in range(nr) if i not in set(si.tolist())], int)
    tolv = np.array([TOL.get(k, .10) if k != 'SFE' else SFE_TOL for k in np.array(rn)[si]])
    wv = np.array([SUM_W[k] for k in np.array(rn)[si]])   # property weights on the slacks
    cap = SUM_CAP / 100 / tolv if SUM_CAP > 0 else None
    hist = []
    # SLSQP returns its last iterate, which at the iteration limit can sit outside a guard (smoke test Zr r25 seed 0,
    # maxiter 3: sum 178.7 -> 57.8 % at search fidelity, last point 0.96 meV below the 1 meV phase floor). Keep the best
    # point every constraint accepts (sum of |r| over the scored rows, not the slacks) and return it when the last one fails.
    feas = dict(v=np.inf, u=None)
    ica = keys.index('c_over_a') if COA_SOFT else None
    def kca(yc):
        return ((COA_HI if yc > 0 else TOL['c_over_a']) / COA_SIGMA) if COA_SOFT else 0.0
    def f(x):
        y = ev(x)[0]; v = float(wv @ x[n:]) + LATX_MU * float(y[nr - 1])
        return v + COA_MU * (kca(float(y[ica])) * float(y[ica])) ** 2 if COA_SOFT else v
    def fg(x):
        y, J, _, _ = ev(x); g = np.zeros_like(x); g[:n] = LATX_MU * J[nr - 1]; g[n:] = wv
        if COA_SOFT: g[:n] += 2 * COA_MU * kca(float(y[ica])) ** 2 * float(y[ica]) * J[ica]
        return g
    def cons(x):
        y = ev(x)[0]; rr = y[:nr]; s = x[n:]
        ph = y[nr + 1:].copy()
        if RHO_BAND: ph[-1] -= RHO_BAND_SEARCH
        c = [s - rr[si], s + rr[si], SUM_GATE - rr[oi], SUM_GATE + rr[oi], [(y[nr] - MARGIN_SEARCH) * 1e3], ph * 10]
        if cap is not None: c += [cap - rr[si], cap + rr[si]]
        hist.append(dict(t=float(wv @ s), sum_pct=float(100 * np.sum(np.abs(rr[si]) * tolv)), wsum_pct=float(100 * np.sum(wv * np.abs(rr[si]) * tolv)),
                         worst=float(np.max(np.abs(rr))), margin_meV=float(y[nr] * 1e3)))
        # which guard group binds (Ti r28: every iterate failed a guard and the solve returned its start, unnamed)
        try:
            _g = dict(gate=np.concatenate([c[2], c[3]]), margin=np.asarray(c[4]), phys=np.asarray(c[5]))
            hist[-1]['viol'] = {kk: float(np.min(vv)) for kk, vv in _g.items() if len(vv) and float(np.min(vv)) < -1e-9}
            if len(oi) and hist[-1]['viol'].get('gate') is not None:
                hist[-1]['gate_rows'] = {str(np.array(rn)[oi][j]): float(rr[oi][j]) for j in range(len(oi)) if abs(rr[oi][j]) > SUM_GATE}
            if len(ph) and hist[-1]['viol'].get('phys') is not None: hist[-1]['phys_min_row'] = int(np.argmin(ph))
            hist[-1]['flag'] = bool(ev(x)[2])
        except Exception as _e: hist[-1]['viol_err'] = str(_e)[:80]
        c = np.concatenate(c); ok_x = bool(np.all(c[2 * K:] >= -1e-9)) and bool(ev(x)[2])   # guards only (not the slack rows)
        _v = float(100 * np.sum(wv * np.abs(rr[si]) * tolv))
        if ok_x and _v < feas['v']: feas.update(v=_v, u=np.clip(x[:n], 0, 1).copy())
        return c
    def cons_jac(x):
        y, J, _, _ = ev(x); Jr = J[:nr]; I = np.eye(K); Z = lambda m: np.zeros((m, K))
        k = len(y) - nr - 1
        B = [np.hstack([-Jr[si], I]), np.hstack([Jr[si], I]), np.hstack([-Jr[oi], Z(len(oi))]), np.hstack([Jr[oi], Z(len(oi))]),
             np.hstack([J[nr:nr + 1] * 1e3, Z(1)]), np.hstack([J[nr + 1:] * 10, Z(k)])]
        if cap is not None: B += [np.hstack([-Jr[si], Z(K)]), np.hstack([Jr[si], Z(K)])]
        return np.vstack(B)
    y0, _, _, _ = residuals(u0, PTS, False)
    x0 = np.concatenate([u0, np.minimum(np.abs(y0[si]) * 1.01 + 1e-3, 1e3)])
    bounds = [(0.0, 1.0)] * n + [(0.0, 1e3)] * K
    res = minimize(f, x0, jac=fg, method='SLSQP', bounds=bounds,
                   constraints=[dict(type='ineq', fun=cons, jac=cons_jac)],
                   options=dict(maxiter=MAXITER, ftol=1e-4, disp=True))
    u = np.clip(res.x[:n], 0, 1)
    c_end = cons(np.concatenate([u, np.abs(ev(np.concatenate([u, res.x[n:]]))[0][si])]))
    if not (np.all(c_end[2 * K:] >= -1e-9) and ev(np.concatenate([u, res.x[n:]]))[2]) and feas['u'] is not None:
        print(f"[minimax] sum solve: last iterate fails a guard; returning the best guard-feasible iterate (search weighted sum {feas['v']:.2f})", flush=True)
        u = feas['u']
    return u, res, hist


def starts():
    V = to_rhoe_band(np.load(spec / 'seed_elite.npz')['params'].astype(np.float64))
    se = HERE / f'round_{r}' / 'seed_exact.json'
    order = list(range(len(V)))
    if se.exists():
        d = json.loads(se.read_text()).get(pair)
        if d:
            ranked = sorted([x for x in d['rows'] if x.get('worst') is not None], key=lambda x: (not x['valid'], x['worst']))
            order = [x['row'] for x in ranked] + [i for i in order if i not in {x['row'] for x in ranked}]
            return V, order[:N]
    # No seed_exact entry: exact-score the top M pool rows here (phase-valid first, then worst/tol). The pool
    # ranks by the ANNNI proxy with no phase check, and minimax from a phase-invalid start lost to Adam
    # (Mo, Ti, Zr narrow in round 3). Done per process so parallel lanes never share a file.
    M = int(os.environ.get('MINIMAX_RANK_M', 8)); sc = []
    for i in range(min(M, len(V))):
        try:
            e, _ = exact(np.clip(box.to_u(torch.tensor(V[i:i + 1], device=dev)).detach().cpu().numpy().reshape(-1), 0, 1))
            sc.append((not e['valid'], metric(e) if np.isfinite(e['worst']) else np.inf, i))
        except Exception as ex:
            print(f'[minimax] rank row {i} failed: {ex!r}'[:200], flush=True)
    sc.sort()
    print(f'[minimax] start ranking (row, valid, {"weighted sum" if OBJ == "sum" else "worst"}): ' + ', '.join(f'{i}:{not iv}:{w:.2f}' for iv, w, i in sc), flush=True)
    order = [i for _, _, i in sc] + [i for i in order if i not in {i for _, _, i in sc}]
    return V, order[:N]


# MINIMAX_START_OFFSET=k: skip the first k ranked starts and the prior start, so a second lane on the
# same pair explores different starting rows (combined GPU+CPU jobs, 2026-09-23). Rank M >= k + N rows.
OFF = int(os.environ.get('MINIMAX_START_OFFSET', 0))
N_run = N; N = OFF + N_run
if OFF: os.environ['MINIMAX_RANK_M'] = str(max(int(os.environ.get('MINIMAX_RANK_M', 8)), N))
V, rows = starts(); rows = rows[OFF:]; N = N_run
if OFF: pb = None
if pb is not None:
    V = np.concatenate([pb[1], V]); rows = [-1] + [i + 1 for i in rows][:max(N - 1, 1)]
    print(f'[minimax] prior-round minimax best {pb[0]:.3f} ({pb[2]}) is start row -1 (box widened to contain it)', flush=True)
print(f'[minimax] {pair} round {r}: starts {rows}, maxiter {MAXITER}, search GSFE {PTS} pts, device {dev}', flush=True)
import copy
BASE_BOX = copy.deepcopy(cfg['box'])


def widen(u, bj):
    """Move every bound the solution touches out by WIDEN_FRAC of its span, clamped to HARD. Returns list."""
    moved = []
    for i, n in enumerate(box.names):
        if n in DERIVED: continue
        bx = bj[n]; span = bx['upper'] - bx['lower']; lo, hi = HARD.get(n, (None, None))
        if u[i] < 1e-3:
            new = bx['lower'] - WIDEN_FRAC * span
            if lo is not None: new = max(new, lo)
            if new < bx['lower'] - 1e-12 * max(1.0, abs(new)): moved.append((n, 'lower', bx['lower'], new)); bx['lower'] = float(new)
        if u[i] > 1 - 1e-3:
            new = bx['upper'] + WIDEN_FRAC * span
            if hi is not None: new = min(new, hi)
            if new > bx['upper'] + 1e-12 * max(1.0, abs(new)): moved.append((n, 'upper', bx['upper'], new)); bx['upper'] = float(new)
    return moved


results = []; best = None
for row in rows:
    bj = copy.deepcopy(BASE_BOX); box = DR.BoxSpec(FAM, metal, dev, box_json=bj)  # each start: round box
    i0 = 0 if row == -1 else row
    v0 = torch.tensor(V[i0:i0 + 1], device=dev)
    u0 = np.clip(box.to_u(v0).detach().cpu().numpy().reshape(-1), 0, 1)
    t0 = time.time()
    before, _ = exact(u0)
    u, res, hist = solve(u0); nit = int(res.nit); nfev = int(res.nfev); widened = []
    for step in range(WIDEN_STEPS):
        v = box.scale(torch.tensor(u[None, :], device=dev)).detach()
        moved = widen(u, bj)
        if not moved: break
        widened += [dict(step=step + 1, param=n, side=sd, old=o, new=nw) for n, sd, o, nw in moved]
        print(f"[minimax] row {row} widen step {step + 1}: " + ', '.join(f'{n} {sd} {o:.4g}->{nw:.4g}' for n, sd, o, nw in moved), flush=True)
        box = DR.BoxSpec(FAM, metal, dev, box_json=bj)
        u, res, h2 = solve(np.clip(box.to_u(v).cpu().numpy().reshape(-1), 0, 1)); hist += h2; nit += int(res.nit); nfev += int(res.nfev)
    after, preds = exact(u)
    stage2 = None; reverted = False
    # SLSQP returns its last iterate at the iteration limit, which can be far worse than the start (Zr r23 604762_3,
    # row -1: the 10.64 % prior best came back at 164 %). Keep the start if it is valid and scores better; the box may
    # have widened, so map the start's physical parameters into the current box.
    rejected = None
    if before['valid'] and (not after['valid'] or metric(before) < metric(after)):
        # keep the rejected end point so a revert can be diagnosed (which check failed, or which term got worse)
        rejected = dict(after=after, params=box.scale(torch.tensor(u[None, :], device=dev)).detach().cpu().numpy().reshape(-1).tolist())
        print(f"[minimax] row {row}: rejected end worst/tol {after['worst']:.3f} valid {after['valid']} margin {after['phase_margin']*1e3:.1f} meV "
              f"physics_min {after.get('physics_min')}; {after.get('errs_pct')}", flush=True)
        u = np.clip(box.to_u(v0).detach().cpu().numpy().reshape(-1), 0, 1); after, preds = exact(u); reverted = True
        print(f"[minimax] row {row}: solve ended worse than its start; reverted to the start ({metric(after):.3f})", flush=True)
    if WEIGHTED:
        raw1, w1 = raw_worst(after['errs_pct']), w_worst(after['errs_pct'])
        print(f"[minimax] row {row} stage 1: raw {raw1:.2f} %, weighted {w1:.3f} (valid {after['valid']}); stage 2 cap {raw1:.2f} %", flush=True)
        TOL.update({k: WTOL[k] for k in WTOL if k in TOL}); keep = False
        try:   # a stage-2 failure falls back to the stage-1 result
            SOLVE_CAP = raw1 / 100; u2, res2, h2 = solve(u)
            a2, p2 = exact(u2)
        except Exception as ex:
            stage2 = dict(kept=False, raw1=raw1, w1=w1, error=repr(ex)[:500])
            print(f'[minimax] row {row} stage 2 failed, stage 1 kept: {ex!r}'[:300], flush=True)
        finally:
            TOL.clear(); TOL.update(RAW_TOL); SOLVE_CAP = None
        if stage2 is None:
            raw2, w2 = raw_worst(a2['errs_pct']), w_worst(a2['errs_pct'])
            keep = bool(a2['valid'] or not after['valid']) and raw2 <= raw1 + W_SLACK and w2 < w1
            stage2 = dict(kept=keep, raw1=raw1, w1=w1, raw2=raw2, w2=w2, nit=int(res2.nit), status=int(res2.status),
                          message=str(res2.message), valid=a2['valid'], errs_pct=a2['errs_pct'],
                          params=box.scale(torch.tensor(u2[None, :], device=dev)).detach().cpu().numpy().reshape(-1).tolist(), history=h2)
            print(f"[minimax] row {row} stage 2: raw {raw2:.2f} %, weighted {w2:.3f} (valid {a2['valid']}, {res2.nit} it) -> "
                  f"{'kept' if keep else 'stage 1 kept'}; {a2['errs_pct']}", flush=True)
        if keep:
            u = u2; after, preds = exact(u)   # re-score under the raw TOL so 'worst' stays the raw metric
            nit += int(res2.nit); nfev += int(res2.nfev); hist += h2
        after['raw_pct'] = raw_worst(after['errs_pct']); after['weighted'] = w_worst(after['errs_pct'])
    v = box.scale(torch.tensor(u[None, :], device=dev)).detach().cpu().numpy().reshape(-1)
    rec = dict(row=row, before=before, after=after, seconds=round(time.time() - t0, 1), nit=nit,
               nfev=nfev, status=int(res.status), message=str(res.message), params=v.tolist(), widened=widened,
               final_box=copy.deepcopy(bj), history=hist, stage2=stage2, reverted=reverted, rejected=rejected)
    results.append(rec)
    print(f"[minimax] row {row}: exact worst/tol {before['worst']:.3f} (valid {before['valid']}) -> "
          f"{after['worst']:.3f} (valid {after['valid']}, margin {after['phase_margin']*1e3:.1f} meV) "
          f"in {rec['seconds']} s, {nit} it, {len(widened)} bounds widened; raw sum {before['sum_pct']:.2f} -> {after['sum_pct']:.2f} %, weighted {SW.wsum(before['errs_pct'], SUM_W):.2f} -> {SW.wsum(after['errs_pct'], SUM_W):.2f}; {after['errs_pct']}", flush=True)
    if after['valid'] and (best is None or metric(after) < best[0]): best = (metric(after), v, row, preds, after)
    (out / 'result.json').write_text(json.dumps(dict(pair=pair, round=r, pin=PIN, names=list(box.names), search_points=PTS,
                                                     maxiter=MAXITER, results=results), indent=1))
if best is not None:
    np.savez(out / 'best.npz', params=best[1][None, :], param_names=np.array(list(box.names)),
             worst=np.array([best[4]['worst']]), sum_pct=np.array([best[4]['sum_pct']]), wsum=np.array([SW.wsum(best[4]['errs_pct'], SUM_W)]), sum_weights=np.array(json.dumps(SUM_W)), objective=np.array([OBJ]), start_row=np.array([best[2]]))
    # Same layout and pred_* keys as the driver's archive, so report.py and pool.py (next round's seeds
    # and cross-metal transfer) read minimax rows with no change: runs_minimax_<tag>/<struct>/Zhou/<metal>/.
    arc = spec / f'runs_minimax_{tag}' / struct / FAM / metal; arc.mkdir(parents=True, exist_ok=False)
    np.savez(arc / 'best.npz', params=best[1][None, :], param_names=np.array(list(box.names)),
             **{f'pred_{k}': np.array([x]) for k, x in best[3].items()})
    print(f"[minimax] best valid {best[0]:.3f} ({OBJ}; worst/tol {best[4]['worst']:.3f}, raw sum {best[4]['sum_pct']:.2f} %) from start row {best[2]} -> {out}", flush=True)
