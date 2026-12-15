"""Emulator properties of one published potential (tabpot.POTS[id]) with the production property code.

The family's own phi, rho and F (tabpot.Model) drive the shared eam_common geometry, the same routines the Zhou, ZFS
and Daw-Baskes emulators use:
  a0, E_coh  full neighbour sum to r_cut (the family classes' total_energy keeps 8 shells, short of the Zhou-2001 Al
             cutoff of 2.5 a), scan then Newton on dE/da
  C11-C44    eam_common.elastic_constants_cubic on the same sum (eps 1e-3 for tables, 1e-4 for Johnson-Oh, as the
             family classes use)
  surfaces   surface_energies_slab_relaxed, EAM_SURF_NEWTON production setting 30,4,14 (n_newton, n_relax, n_layers);
             n_layers rises above 14 only when 14 of the thinnest facet's layers are under 2.2 cutoffs thick
  VFE        vacancy_formation_relaxed, L^3 cell (L >= 6, L/2 > cutoff/a0), 60 steps
  SFE        generalized_stacking_fault_line, 17 points, 10 Newton steps, relaxed normal to the fault at 8 and 16
             layers per side; reported 2 g(16) - g(8) of the fcc intrinsic fault or the bcc (110)<111> barrier, as
             md_validate.py does
FBD86 also runs through the setfl-backbone class on the LAMMPS-constant setfl (variant 'lammps_constant').

usage: python emu_run.py <id> <out_dir>
"""
import argparse, json, math, os, sys, time
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / 'emulators')]
torch.set_default_dtype(torch.float64); torch.set_num_threads(int(os.environ.get('EMU_THREADS', '4')))
import tabpot as TP
import eam_common as C

N_NEWTON, N_RELAX, N_LAYERS = (int(x) for x in os.environ.get('EAM_SURF_NEWTON', '30,4,14').split(','))
DMIN = {'fcc': 1 / (2 * math.sqrt(2)), 'bcc': 1 / (2 * math.sqrt(3))}   # thinnest interlayer spacing / a ((110), (111))


def properties(model, log):
    s = model.structure; rc = model.r_cut; a_g = model.a_guess()
    vecs = C.enumerate_neighbor_vectors(s, rmax_over_a=rc / (0.93 * a_g) + 0.05)['vecs']

    def energy_F(a, Fm):
        r = torch.linalg.norm(torch.einsum('bij,nj->bni', Fm, vecs) * a.reshape(-1, 1, 1), dim=-1)
        return 0.5 * model.phi(r).sum(-1) + model.F(model.rho(r).sum(-1))

    I = torch.eye(3).unsqueeze(0)
    E = lambda a: energy_F(a, I)
    with torch.no_grad():
        grid = torch.linspace(0.94, 1.06, 241) * a_g
        a = grid[int(torch.stack([E(x.reshape(1)) for x in grid]).reshape(-1).argmin())].reshape(1)
    for it in range(40):
        x = a.clone().requires_grad_(True)
        g, = torch.autograd.grad(E(x).sum(), x, create_graph=True); h, = torch.autograd.grad(g.sum(), x)
        step = (g / h.abs()).detach(); a = (a - step.clamp(-0.01 * a_g, 0.01 * a_g)).detach()
        if abs(float(step)) < 1e-13: break
    a0 = a; Eb = E(a0).detach()
    out = dict(a0=float(a0), E_coh=float(Eb), a0_newton_iters=it, r_cut=rc, r_cut_over_a0=rc / float(a0))
    el = C.elastic_constants_cubic(a0, s, energy_F_fn=lambda Fm: energy_F(a0, Fm), eps=1e-4 if model.analytic else 1e-3)
    out.update({k: float(el[k]) for k in ('C11', 'C12', 'C44')}); log(f"a0 {out['a0']:.6f} E_coh {out['E_coh']:.6f} Cij {out['C11']:.2f} {out['C12']:.2f} {out['C44']:.2f}")
    rmax = rc / float(a0) + 0.02
    nl = max(N_LAYERS, math.ceil(2.2 * rmax / DMIN[s])); out['surf_layers'] = nl
    t = time.time()
    S = C.surface_energies_slab_relaxed(model.make_pair_terms, a0, Eb, s, n_layers=nl, n_relax=N_RELAX,
                                        rmax_over_a=rmax, n_newton=N_NEWTON)
    out.update({k: float(S[k]) / 1000 for k in ('S100', 'S110', 'S111')}); out['surf_s'] = time.time() - t   # J/m^2
    log(f"surfaces {out['S100']:.4f} {out['S110']:.4f} {out['S111']:.4f} J/m^2 ({nl} layers, {out['surf_s']:.0f} s)")
    L = max(6, math.floor(2 * rmax) + 1); t = time.time()
    ev, info = C.vacancy_formation_relaxed(model.make_pair_terms, a0, Eb, s, L=L, rmax_over_a=rmax, n_steps=60)
    out.update(VFE=float(ev), VFE_L=L, VFE_unrelaxed=float(info['E_v_unrelaxed']), VFE_max_force=float(info['max_force']),
               VFE_s=time.time() - t)
    log(f"VFE {out['VFE']:.5f} eV (unrelaxed {out['VFE_unrelaxed']:.5f}, L {L}, max force {out['VFE_max_force']:.1e})")
    key = 'gamma_isf' if s == 'fcc' else 'gamma_usf'
    for nlay in (8, 16):
        t = time.time()
        g = C.generalized_stacking_fault_line(model.make_pair_terms, a0, s, n_points=17, rmax_over_a=4.0,
                                              relax_normal=True, n_relax_layers=nlay, n_newton=10,
                                              radial_cutoff=torch.tensor([rc]))
        out[f'SFE_L{nlay}'] = float(g[key]); out[f'USF_L{nlay}'] = float(g['gamma_usf'])
        out[f'SFE_L{nlay}_force'] = float(g['gsfe_max_normal_force_residual'])
        log(f"GSFE L{nlay}: {key} {out[f'SFE_L{nlay}']:.3f} usf {out[f'USF_L{nlay}']:.3f} mJ/m^2 ({time.time() - t:.0f} s)")
    out['SFE'] = 2 * out['SFE_L16'] - out['SFE_L8']; out['SFE_observable'] = key
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('id', nargs='?', type=int, choices=range(len(TP.POTS)))
    parser.add_argument('out_dir', nargs='?', type=Path)
    parser.add_argument('--list', action='store_true', help='list the published validation systems')
    args = parser.parse_args()
    if args.list:
        for i, potential in enumerate(TP.POTS):
            print(f"{i:2d} {potential['name']}")
        sys.exit()
    if args.id is None or args.out_dir is None:
        parser.error('provide the potential ID and output directory')
    pot = TP.POTS[args.id]
    od = args.out_dir
    od.mkdir(parents=True, exist_ok=False)
    log = lambda msg: print(f"[emu] {pot['name']} {msg}", flush=True)
    res = dict(pot=pot, published=TP.published(pot), variants={})
    for var in ('family_class', 'lammps_constant') if pot['fmt'] == 'funcfl' else ('family_class',):
        t0 = time.time()
        if var == 'family_class':
            m = TP.Model(pot)
        else:
            TP.write_setfl(pot, od / 'lammps_constant.eam.alloy'); m = TP.Model(pot, setfl_backbone=od / 'lammps_constant.eam.alloy')
        try:
            res['variants'][var] = dict(properties(m, lambda s: log(f'[{var}] {s}')), seconds=time.time() - t0)
        except Exception as e:
            res['variants'][var] = dict(error=repr(e)[:800]); log(f'[{var}] ERROR {e!r}')
        (od / 'emu.json').write_text(json.dumps(res, indent=1, default=float))
    log('done')
    sys.exit(any('error' in v for v in res['variants'].values()))
