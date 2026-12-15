"""Shared-pool round builder: seeds + seed-derived box for every pair, from every metal's results.

Round 0 draws on merged_dimless_20260923/out/<metal>_<variant>.npz: archive rows of every same-structure
Zhou metal, already mapped to the target by the exact scaling maps (see wiki "Zhou Archives Transfer
Across Metals by Exact Scaling"). Round r >= 1 adds the polished best.npz of every pair from every
earlier round, rescaled onto each target of the same structure. A polished Ti point can therefore seed
Zr, Mg and Co in the next round. That transfer is the hypothesis this loop tests.

Score = worst |err|/tol under tolerance-v1 with the literature-revalidation-v1 fault target. Pool rows
use explicit GSFE when present (fcc/hcp ISF, bcc USF); round-0 rows use the ANNNI proxy (bcc: core only).

TEST BOXES: the box is the hull of the top-64 seeds, widened by 25 % of its range plus 1 % of |centre|.
It is not the published +-10 % box. Pins (rhom 0.5; hcp kappa 0.5, lamda 1.0; +-1e-3) stay fixed in
*_pinned pairs. The density gauge is fixed by mapping rhoe to its published value (box +-10 %).

usage: python pool.py <round>   -> writes round_<r>/<metal>_<variant>/{seed_elite.npz, src_config/config.json}
                                   and round_<r>/pool_report.json
"""
import json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; CAMP = HERE.parent
sys.path.insert(0, str(CAMP)); import boxes as B
# SCREEN_DIR: the merged screen this round seeds from (run_round.sbatch reruns it over all archives).
SCREEN = Path(os.environ.get("SCREEN_DIR", CAMP / "merged_dimless_20260923" / "out"))
INP = CAMP / 'claude_region_screen_20260922' / 'inputs_sfe_lit'
NAMES = list(B.FAMILY_PARAM_NAMES['Zhou']); IX = {n: i for i, n in enumerate(NAMES)}
CEN = B._load_csv_centers('Zhou'); FLOORS = B.ZHOU_FLOORS_CEILINGS
HCP_CUTOFF_GUARD = {'lamda': (0.90, 1.30), 'kappa': (0.30, 0.60)}  # kappa floor 0.30: ZW2004 fcc kappa/lamda spans 0.33-0.54 (0.40 bound Ti free, r0); lamda ceiling 1.30: Zr free winners sat on 1.20 (r1)
# hcp 'narrow' (user decision 2026-09-23, replaces hcp 'pinned' from round 3): kappa +-25 % of the published
# 0.5; lamda +25 % above the published 1.0 but floored at 0.90, where the cutoff still keeps >= 98 % of the
# 1.63-1.73 re shells that separate hcp from fcc (0.75 would remove 40 % of the 1.73 re shell). rhom stays pinned.
HCP_NARROW = {'lamda': (0.90, 1.25), 'kappa': (0.375, 0.625)}
# rhom +-10 % of the published 0.5 in 'pinned' (fcc/bcc) and 'narrow' (hcp) from round 3 (user decision
# 2026-09-23). Below the fcc (0.59) and hcp (0.645) surface-density floors; bcc (floor 0.500) rows above 0.5
# put surface atoms on the Fm branch, bounded at <= 0.4 % of S(hkl) (wiki 'Zhou Embedding Survives Fitting').
RHOM_WINDOW = (0.45, 0.55)
EN = ['A', 'B', 'Fe', 'F2', 'Fn3']
TOL = {'C11': .05, 'C12': .05, 'C44': .05, 'VFE': .10}
PAIRS = [(m, 'pinned') for m in ('Ag', 'Al', 'Au', 'Cu', 'Ni', 'Pb', 'Pd', 'Pt', 'Fe', 'Mo', 'Ta', 'W')] + \
        [(m, v) for v in ('narrow', 'free') for m in ('Mg', 'Co', 'Ti', 'Zr')]
N_SEEDS, N_HULL = 256, 64


def targets(m):
    d = json.loads((INP / f'Zhou_{m}' / 'input.json').read_text())
    keys = [k for k in d['targets'] if k in TOL or k.startswith('S')]
    t_f = next(e['target']['value'] for e in d['fault_evidence'] if e['prediction_key'] == d['observable'])
    return dict(struct=d['structure'], keys=keys, t=d['targets'], obs=d['observable'], t_fault=t_f)


TG = {m: targets(m) for m, _ in PAIRS}
lpow = lambda k: 3 if k.startswith('C') else (0 if k == 'VFE' else 2)


def pinned(V, struct):
    ok = (V[:, IX['rhom']] >= RHOM_WINDOW[0]) & (V[:, IX['rhom']] <= RHOM_WINDOW[1])
    if struct == 'hcp':
        ok &= (np.abs(V[:, IX['kappa']] - .5) <= 1e-3 + 1e-9) & (np.abs(V[:, IX['lamda']] - 1.) <= 1e-3 + 1e-9)
    return ok


def narrow(V):
    ok = (V[:, IX['rhom']] >= RHOM_WINDOW[0]) & (V[:, IX['rhom']] <= RHOM_WINDOW[1])
    for n, (lo, hi) in HCP_NARROW.items(): ok &= (V[:, IX[n]] >= lo) & (V[:, IX[n]] <= hi)
    return ok


def map_and_score(V, P, m):
    """V native params, P dict of native preds (arrays). Returns params mapped to metal m, worst/tol."""
    T = TG[m]; a0 = P['a0']; E = -P['E_coh']
    s = T['t']['a0'] / a0; lam = abs(T['t']['E_coh']) / E
    W = []
    for k in T['keys']:
        r = P[k] * a0 ** lpow(k) / E; tr = T['t'][k] * T['t']['a0'] ** lpow(k) / abs(T['t']['E_coh'])
        W.append(np.abs(r / tr - 1) / TOL.get(k, .10))
    f = P.get(T['obs'])
    if f is None and T['obs'] == 'gamma_isf_explicit' and 'gamma_isf_annni' in P:
        f = P['gamma_isf_annni'] * (-1 if T['struct'] == 'hcp' else 1)
    if f is not None:
        W.append(np.abs(f * a0 ** 2 / E / (T['t_fault'] * T['t']['a0'] ** 2 / abs(T['t']['E_coh'])) - 1) / .10)
    w = np.max(np.stack(W, 1), 1); w[~np.isfinite(w) | ~(E > 0)] = np.inf
    Vt = V.copy(); Vt[:, IX['lattice_x']] *= s
    for n in EN: Vt[:, IX[n]] *= lam
    mu = CEN[m]['rhoe'] / Vt[:, IX['rhoe']]; Vt[:, IX['rhoe']] *= mu; Vt[:, IX['fe']] *= mu
    return Vt, w


def pool_rows(r):
    """Polished rows from rounds < r: (struct, native params, native preds, source tag)."""
    out = []
    for rr in range(r):
        for bp in sorted((HERE / f'round_{rr}').glob('*/runs_*/*/Zhou/*/best.npz')):
            z = np.load(bp)
            P = {k[5:]: z[k].astype(np.float64) for k in z.files if k.startswith('pred_')}
            out.append((bp.parent.parent.parent.name, z['params'].astype(np.float64), P, f'r{rr}:{bp.parent.name}'))
    return out


def build(r):
    rd = HERE / f'round_{r}'; rd.mkdir(exist_ok=True)
    pool = pool_rows(r); report = {}
    for m, var in PAIRS:
        T = TG[m]
        Vs, ws, src = [], [], []
        for sv in (('pinned', 'free') if var in ('narrow', 'pinned') else (var,)):  # both screens, filtered to the window below
            z = np.load(SCREEN / f'{m}_{sv}.npz', allow_pickle=True)
            Vs.append(z['params'][:N_SEEDS]); ws.append(z['worst'][:N_SEEDS]); src.append(np.array([f'r-:{s}' for s in z['src_metal'][:N_SEEDS]]))
        for struct, V, P, tag in pool:
            if struct != T['struct']: continue
            if any(k not in P for k in ['a0', 'E_coh'] + T['keys']): continue
            Vt, w = map_and_score(V, P, m)
            Vs.append(Vt); ws.append(w); src.append(np.full(len(w), tag))
        V = np.concatenate(Vs); w = np.concatenate(ws); src = np.concatenate(src)
        if var == 'pinned':
            ok = pinned(V, T['struct']); V, w, src = V[ok], w[ok], src[ok]
        if var == 'narrow':
            ok = narrow(V); V, w, src = V[ok], w[ok], src[ok]
        o = np.argsort(w)[:N_SEEDS]; V, w, src = V[o], w[o], src[o]
        H = V[:N_HULL]; lo, hi = H.min(0), H.max(0); c = V[0]
        pad = .25 * (hi - lo) + .01 * np.abs(c)
        box = {}
        for n in NAMES:
            i = IX[n]; L, U, kind = lo[i] - pad[i], hi[i] + pad[i], 'fractional'
            if n == 'rhoe': L, U = .9 * CEN[m]['rhoe'], 1.1 * CEN[m]['rhoe']
            if var == 'pinned' and T['struct'] == 'hcp' and n in ('kappa', 'lamda'):
                p0 = {'kappa': .5, 'lamda': 1.}[n]; L, U, kind = p0 - 1e-3, p0 + 1e-3, 'fixed_constraint'
            if var in ('pinned', 'narrow') and n == 'rhom': L, U = RHOM_WINDOW  # full window, not the seed hull
            if var == 'narrow' and n in HCP_NARROW: L, U = HCP_NARROW[n]  # full range, not the seed hull (seeds sit at the pin)
            if n == 'rhom': U = min(U, .85)
            # Freed hcp cutoffs (user decision 2026-09-23): lamda 0.9-1.2 keeps the steep part of the
            # cutoff past the 1.63-1.73 re shells that separate hcp from fcc; kappa 0.3-0.6 < lamda
            # rules out a long-range repulsive tail (wiki "Shared-Pool Loop Status").
            if var == 'free' and T['struct'] == 'hcp' and n in HCP_CUTOFF_GUARD:
                L, U = max(L, HCP_CUTOFF_GUARD[n][0]), min(U, HCP_CUTOFF_GUARD[n][1])
                if L >= U: L, U = HCP_CUTOFF_GUARD[n]
            f = FLOORS.get(n)
            if f and f[0] is not None: L = max(L, f[0])
            if f and f[1] is not None: U = min(U, f[1])
            box[n] = dict(lower=float(L), upper=float(U), center=float(min(max(c[i], L), U)), kind=kind)
        pd = rd / f'{m}_{var}'; (pd / 'src_config').mkdir(parents=True, exist_ok=True)
        np.savez(pd / 'seed_elite.npz', params=V, param_names=np.array(NAMES))
        (pd / 'src_config' / 'config.json').write_text(json.dumps(dict(
            family='Zhou', metal=m, structure=T['struct'], param_names=NAMES, box=box,
            sharedpool_provenance=dict(round=r, rule='hull(top-64 seeds) + 25% range + 1% |centre|; TEST box, not published +-10%',
                                       variant=var)), indent=1))
        inside = float(np.all((V >= [box[n]['lower'] for n in NAMES]) & (V <= [box[n]['upper'] for n in NAMES]), 1).mean())
        tags, cnt = np.unique([s.split(':')[1] if s.startswith('r-') else s.split(':')[0] for s in src[:64]], return_counts=True)
        report[f'{m}_{var}'] = dict(best_worst=float(w[0]), top64_worst_median=float(np.median(w[:64])),
                                    best_src=str(src[0]), top64_src=dict(zip(tags.tolist(), cnt.tolist())), seeds_inside_box=inside)
        print(f"{m:3s} {var:6s} best {w[0]:.2f}  src {src[0]:24s} top64 {dict(zip(tags.tolist(), cnt.tolist()))}  inside {inside:.2f}")
    (rd / 'pool_report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    build(int(sys.argv[1]))
