"""Emulator hcp surface energies S0001 and S10m10 at the potential's own relaxed cell (a, c), Zhou form, split-lamda aware.

The emulator (driver / hcp_eval / md_validate.emulator) builds hcp slabs at ideal c/a (1.633). For rows near the
experimental c/a that misstates the surfaces (Ti np435, c/a 1.582: S0001 +6.00 % ideal vs +1.28 % iprPy;
wiki "hcp Surfaces at Ideal c-a Misstate Near-Experimental Rows"). User 2026-10-02: "Ensure it uses c/a from
potential value". This module rebuilds both slabs at (a, c) with directopt/hcpdefect.surface_rows (20 planes,
8 relaxed per face, displacement cap 0.9 of the narrowest gap), the setting checked against iprPy there.

The density tail uses lamda_rho when the row has it (15-parameter split form) and lamda otherwise, so a 14-parameter
row is the published form exactly.

usage (check): python3 hcp_cell_surf.py <params.json>
"""
import json, sys
from pathlib import Path
import numpy as np, torch
torch.set_default_dtype(torch.float64)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'directopt'))
import hcpblock as HB, hcpdefect as HD   # noqa: E402

NL, NR, CAPF = 20, 8, 0.9


def shape_theta(p):
    """p: dict of Zhou parameters by name -> (shape in hcpblock.SHAPE order, theta (A, B, Fe, F2, Fn3))."""
    sh = [p['alpha'], p['beta'], p['lamda'], p.get('lamda_rho', p['lamda']), p['kappa'], p['etha'], p['rhom'],
          p['fe'] / p['rhoe'], p['lattice_x']]
    if any(k in p for k in HB.SHAPE_EXTRA):              # full Zhou form (zhou_freeform.py)
        sh += [p.get('beta_rho', p['beta'])] + [p.get(k, d) for k, d in zip(HB.SHAPE_EXTRA[1:], HB.EXTRA_DEFAULT[1:])]
    return [float(v) for v in sh], np.array([p['A'], p['B'], p['Fe'], p['F2'], p['Fn3']], float)


def surfaces(p, a, c):
    """S0001, S10m10 (J/m^2) at cell (a, c); E_bulk (eV/atom) at the same cell, to check against the emulator's E_coh."""
    sh, th = shape_theta(p)
    E = HB.Geometry(a, c, HB.rc_of(sh[8])).coeffs([sh])['E'][0].detach().numpy()
    su = HD.surface_rows(sh, a, c, E, th, n_layers=NL, n_relax=NR, capf=CAPF)
    return dict(S0001=float(su['S0001'] @ th), S10m10=float(su['S10m10'] @ th), E_bulk=float(E @ th),
                S0001_unrel=float(su['S0001_unrel'] @ th), S10m10_unrel=float(su['S10m10_unrel'] @ th))


def relaxed_a(p, a0, coa):
    """Basal a minimising the bulk energy at fixed c/a. The scorer's a0 is the ideal-c/a minimum, not the relaxed cell's
    a (Ti 1000464 h50: a0 2.92094 vs relaxed 2.95023 = LAMMPS box/relax; E_bulk 6.1 meV/atom high at a0, S10m10 +2.1 %)."""
    from scipy.optimize import minimize_scalar
    sh, th = shape_theta(p); rc = HB.rc_of(sh[8])
    f = lambda a: float(HB.Geometry(a, a * coa, rc).coeffs([sh])['E'][0].detach().numpy() @ th)
    return float(minimize_scalar(f, bounds=(0.96 * a0, 1.05 * a0), method='bounded', options=dict(xatol=1e-8)).x)


def apply(e, p, keys=('S0001', 'S10m10')):
    """Replace the ideal-c/a surfaces in a scorer record e (preds, errs_pct) by the cell values, in place.
    The ideal-c/a errors are kept under e['surf_ideal_coa_pct']. Needs preds a0 and c_over_a (the relaxed cell)."""
    pr, ep = e['preds'], e['errs_pct']
    coa = float(pr['c_over_a']); a = relaxed_a(p, float(pr['a0']), coa); cs = surfaces(p, a, a * coa)
    e['surf_ideal_coa_pct'] = {k: ep[k] for k in keys if k in ep}
    for k in keys:
        if k in pr and k in ep:
            T = pr[k] / (1 + ep[k] / 100)          # target (positive) recovered from the stored error
            pr[k] = cs[k]; ep[k] = 100 * (cs[k] - T) / abs(T)
    e['surf_cell'] = dict(a=a, a0_ideal_coa=float(pr['a0']), c_over_a=coa, E_bulk=cs['E_bulk'], E_coh_emu=pr.get('E_coh'),
                          E_check_meV=1000 * (cs['E_bulk'] - pr['E_coh']) if 'E_coh' in pr else None)
    return e


if __name__ == '__main__':
    d = json.load(open(sys.argv[1])); p = d['parameters']
    a = float(sys.argv[2]) if len(sys.argv) > 2 else p['lattice_x']; coa = float(sys.argv[3]) if len(sys.argv) > 3 else 1.633
    print(d.get('variant', sys.argv[1]), f'a {a:.5f} c/a {coa:.5f}', {k: round(v, 5) for k, v in surfaces(p, a, a * coa).items()})
