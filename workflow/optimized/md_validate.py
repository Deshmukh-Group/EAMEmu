"""LAMMPS (MD) validation of one fitted Zhou row: the same potential, tabulated to setfl, run in LAMMPS.

Three independent LAMMPS measurements, each by a tool already validated at the published parameters:
  bulk   tools/lammps_validate_pinned.py (unchanged, via a synthesized summary dir): a0, E_coh, C11, C12,
         C44, surfaces (relaxed slabs; hcp only where decks exist), VFE (with its convergence checks).
  fault  validation/isfe_published_20260922/lammps_published.one (unchanged): the exact single-fault
         periodic cell, all 17 path fractions, relaxed normal to the fault, at two cell thicknesses z1 and
         z2 = 2 z1 (reported: z2; |z2 - z1| is the cell-size error bar). fcc ISF, hcp basal I2 at the
         LAMMPS-relaxed a and c/a, bcc {110}<111> USF. It matched production to <= 1.4 % (20/21 <= 0.7 %)
         and NIST iprPy to 0.1-7.7 % at the published parameters ([[Fault Kernel Reproduces LAMMPS at
         Published Parameters]]).
  phase  box-relaxed bcc, fcc and hcp (aniso, free c/a) energies in LAMMPS: margin = min(competitor) - native,
         the same >= 1 meV/atom guard the fit enforces.
Scored with the loop's rule (lit-v1 targets, tolerance-v1) on the LAMMPS numbers, next to the emulator's.

usage: python md_validate.py <metal> <params.npy> <out_dir> [bulk,fault,phase]
"""
import json, os, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; CAMP = HERE.parent; ROOT = CAMP.parent
LMP = os.environ.get('LMP', '/usr/bin/lmp_mpi')
TOL = {'a0': .01, 'E_coh': .03, 'C11': .05, 'C12': .05, 'C44': .05, 'VFE': .10}
metal, pfile, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]).resolve()
# EAM_FAMILY=DawBaskes (2026-09-23) runs the same three measurements on a DawBaskes row; Zhou is the default.
FAM = os.environ.get('EAM_FAMILY', 'Zhou')
# ZHOU_VAC_GROUPED=1: grouped hcp relaxed vacancy (zhou_vacancy_grouped.py), registered before driver imports it.
if os.environ.get('ZHOU_VAC_GROUPED') == '1':
    sys.path.insert(0, str(HERE)); import zhou_vacancy_grouped; zhou_vacancy_grouped.install()
# DawBaskes: relaxed-surface emulator (dawbaskes_relaxed.py), registered before driver imports it.
if FAM == 'DawBaskes':
    sys.path.insert(0, str(HERE)); import dawbaskes_relaxed; dawbaskes_relaxed.install()
parts = sys.argv[4].split(',') if len(sys.argv) > 4 else ['bulk', 'fault', 'phase']
out.mkdir(parents=True, exist_ok=True)
inp = json.loads((CAMP / 'claude_region_screen_20260922' / 'inputs_sfe_lit' / f'{FAM}_{metal}' / 'input.json').read_text())
obs, T, struct = inp['observable'], inp['targets'], inp['structure']
t_sfe = next(e['target']['value'] for e in inp['fault_evidence'] if e['prediction_key'] == obs)
keys = [k for k in T if k in TOL or k.startswith('S')]
row = np.load(pfile).astype(np.float64).reshape(-1)
# Split-lamda Zhou rows (15 columns, lamda_rho last): patch the driver BEFORE emu_to_setfl/emulator use it. Unpatched,
# CrEAM_Bulk._unpack drops lamda_rho silently and the setfl uses lamda for the density tail (2026-10-02: Ti np435
# relaxed to c/a 1.6447 unpatched vs 1.5820 patched; wiki "Split-Lamda Rows Need the Patch Before setfl Export").
if FAM == 'Zhou' and row.size == 15:
    os.environ.setdefault('EAM_SURF_NEWTON', '30,4,14'); os.environ.setdefault('EAM_TARGET_SET', 'franken_v3')
    sys.path[:0] = [str(CAMP), str(ROOT / 'emulators'), str(HERE)]
    import torch; torch.set_default_dtype(torch.float64)
    import driver as _DR, zhou_split_lamda as _ZS; _ZS.patch(_DR)
    assert 'lamda_rho' in _DR._Z.CrEAM_Bulk.PARAM_NAMES


def emulator():
    """Emulator predictions of this row, production settings (17-point GSFE, 8 relaxed layers)."""
    os.environ.setdefault('EAM_SURF_NEWTON', '30,4,14'); os.environ.setdefault('EAM_TARGET_SET', 'franken_v3')
    sys.path[:0] = [str(CAMP), str(ROOT / 'emulators')]
    import torch; torch.set_default_dtype(torch.float64)
    import driver as DR
    inst = DR.build_emulator(FAM, metal, struct)
    tb = DR.TargetBundle(FAM, metal, gsfe_guard=False, fault_fit=False, gsfe_relax_layers=8,
                         gsfe_final_relax_layers=8, gsfe_check_convergence=False)
    _, _, _, P = DR.evaluate(torch.tensor(row[None, :]), inst, FAM, tb, 'newton', False, gsfe_points_override=17)
    E = {k: float(x.detach().reshape(-1)[0]) for k, x in P.items() if torch.is_tensor(x) and x.numel() == 1}
    # SFE at infinite relaxed thickness: 2 g(16) - g(8) (relaxed fault energy converges as 1/L; see minimax_polish.py)
    tb16 = DR.TargetBundle(FAM, metal, gsfe_guard=False, fault_fit=False, gsfe_relax_layers=16,
                           gsfe_final_relax_layers=16, gsfe_check_convergence=False)
    _, _, _, P16 = DR.evaluate(torch.tensor(row[None, :]), inst, FAM, tb16, 'newton', False, gsfe_points_override=17)
    E[f'{obs}_L8'] = E[obs]; E[f'{obs}_L16'] = float(P16[obs].detach().reshape(-1)[0]); E[obs] = 2 * E[f'{obs}_L16'] - E[f'{obs}_L8']
    # hcp surfaces at the row's own relaxed cell (a0, c/a), not ideal c/a (user 2026-10-02: "Ensure it uses c/a from
    # potential value"). hcp_cell_surf matches iprPy to 1e-4 J/m^2 at the same cell (Mg_dopt, Zr 1000430); split rows
    # carry lamda_rho by name. HCP_SURF_CELL=0 keeps the ideal-c/a values.
    if FAM == 'Zhou' and struct == 'hcp' and os.environ.get('HCP_SURF_CELL', '1') == '1':
        sys.path.insert(0, str(HERE)); import hcp_cell_surf as CS
        p = dict(zip(DR._Z.CrEAM_Bulk.PARAM_NAMES, map(float, row)))
        assert len(p) == row.size, (len(p), row.size)   # every column named: a split row needs the patch above
        # E['a0'] here is the ideal-c/a minimum; the relaxed cell's basal a comes from relaxed_a (= LAMMPS box/relax to 1e-6 A).
        a = CS.relaxed_a(p, E['a0'], E['c_over_a']); cs = CS.surfaces(p, a, a * E['c_over_a'])
        for k in ('S0001', 'S10m10'): E[f'{k}_ideal_coa'] = E.get(k); E[k] = cs[k]
        E['surf_cell'] = dict(a=a, a0_ideal_coa=E['a0'], c_over_a=E['c_over_a'], E_check_meV=1000 * (cs['E_bulk'] - E['E_coh']))
        # Report the relaxed cell's basal a as a0 (the quantity the target and LAMMPS a0 are); keep the ideal-c/a minimum.
        E['a0_ideal_coa'] = E['a0']; E['a0'] = a
    return E


def bulk(E):
    s = out / 'summary'; s.mkdir(exist_ok=True)
    props = {k: dict(pred=E[k], target=T[k], pct_error=100 * (E[k] - T[k]) / abs(T[k]), tier=None) for k in keys}
    (s / 'summary.json').write_text(json.dumps(dict(properties=props)))
    np.savez(s / 'best.npz', params=row[None, :], loss=np.zeros(1))
    with open(out / 'bulk.log', 'w') as fh:
        # Split rows: the harness subprocess needs the patch too (split_run.py), or its setfl drops lamda_rho.
        r = subprocess.run([sys.executable, '-u'] + ([str(HERE / 'split_run.py')] if FAM == 'Zhou' and row.size == 15 else [])
                           + [str(ROOT / 'tools' / 'lammps_validate_pinned.py') if FAM == 'Zhou' else str(HERE / 'lammps_validate_family.py'), metal, struct,
                            repr(T['a0']), str(s), str(out / 'bulk')], stdout=fh, stderr=subprocess.STDOUT,
                           env=dict(os.environ, LMP=LMP, EAM_FAMILY=FAM), timeout=6 * 3600)
    if r.returncode: return dict(error=f'rc {r.returncode}; see bulk.log')
    if FAM == 'Zhou':  # the harness setfl must be this row's potential (2026-10-02: an unpatched subprocess dropped lamda_rho)
        sys.path.insert(0, str(ROOT / 'tools')); import torch; import emu_to_setfl as SET
        ref = s / 'ref.eam.alloy'; SET.write_setfl(SET.prepare(FAM, metal, torch.tensor(row[None, :])), str(ref))
        num = lambda f: np.array([float(x) for l in open(f).read().split('\n')[6:] for x in l.split()])
        dev = float(np.abs(num(out / 'bulk' / 'POT.eam.alloy') - num(ref)).max())
        if dev > 1e-8: return dict(error=f'bulk harness setfl differs from this row by {dev:.3g}; not this potential')
    d = json.loads((out / 'bulk' / 'results.json').read_text())
    lam = {k: v['lammps'] for k, v in d['properties'].items() if k in keys}
    fix = surfaces_fixed(out / 'bulk') if struct in ('fcc', 'bcc') else surfaces_hcp(E, out / 'bulk')
    small = elastic_small(out / 'bulk')
    finite = {k: lam[k] for k in ('C11', 'C12', 'C44')}
    for k in ('C11', 'C12', 'C44'): lam[k] = small[k]
    for fc, v in fix.items(): lam[fc] = v['S_RELAX']
    return dict(lammps=lam, surfaces_fixed_cut=fix, elastic_small_strain=small, elastic_pm1pct_harness=finite,
                finite_strain_shift_pct={k: 100 * (finite[k] - small[k]) / abs(small[k]) for k in finite},
                surfaces_skipped=d['surfaces_skipped'], strain_guard_ok={m: g['ok'] for m, g in d['strain_guard'].items()},
                setfl=d['setfl'])


def fault(E):
    sys.path.insert(0, str(ROOT / 'validation' / 'isfe_published_20260922'))
    import lammps_published as LP
    LP.LMP = Path(LMP); LP.HERE = out / 'fault'; LP.HERE.mkdir(exist_ok=True)
    LP.EP = LP.HERE / 'ep.json'
    LP.EP.write_text(json.dumps([dict(pair=f'{FAM}_{metal}', family=FAM, metal=metal, structure=struct,
                                      published_params=row.tolist(),
                                      predictions=dict(a0=E['a0'], E_coh=E['E_coh'], c_over_a=E.get('c_over_a')))]))
    r = LP.one(f'{FAM}_{metal}')
    k = 'usf_relaxed' if struct == 'bcc' else 'isf_relaxed'
    z1, z2 = r['cells']['z1'][k], r['cells']['z2'][k]
    # 1/z convergence (Ag 15.37, 14.61, 14.24, 14.05 at z = 1, 2, 4, 8): report the z -> inf extrapolation.
    return dict(observable=k, z1=z1, z2=z2, z_inf=2 * z2 - z1, cell_size_err=abs(z2 - z1), max_force=r['max_force'],
                closure=r['closure_relaxed'], table_err=r['setfl_selfcheck']['abs_err'],
                a_used=r['a0'], c_over_a_used=r['c_over_a'])


EV_A3_TO_GPA = 160.21766208


def elastic_small(bd, dmax=0.002):
    """Elastic constants from +-0.2 % strains (7 points, quartic fit) with the harness's own deform.in and formulas.
    The harness fits a quadratic over +-1 %, which picks up anharmonicity and, where equilibrium sits near a
    Zhou embedding junction (0.85 or 1.15 rho_e), the other branch: Pt (rho_bulk 1.171 rho_e) read B 192.5
    there against 290.5 GPa at +-0.1-0.2 % (= the emulator). The +-1 % values stay as a robustness metric."""
    import re
    eq = next(l for l in open(bd / 'cohesive.dat') if l.startswith('EQUIL'))
    V0 = float(re.search(r'vol0=(\S+)', eq).group(1))
    if struct in ('bcc', 'fcc'):
        modes = {'bulk': lambda d: (1 + d, 1 + d, 1 + d, 0, 0), 'tetra': lambda d: (1 + d, 1 - d, 1, 0, 0),
                 'shear': lambda d: (1, 1, 1, d, 0)}
    else:
        modes = {'hydro': lambda d: (1 + d, 1 + d, 1 + d, 0, 0), 'tetra': lambda d: (1 + d, 1 - d, 1, 0, 0),
                 'caxis': lambda d: (1, 1, 1 + d, 0, 0), 'coup': lambda d: (1 + d, 1 + d, 1 - d, 0, 0),
                 'shear': lambda d: (1, 1, 1, 0, d)}
    grid = [-dmax + 2 * dmax * i / 6 for i in range(7)]; A = {}
    # Rigid shift off the periodic boundaries (2026-09-28). In the triclinic box, change_box ... remap can round an
    # atom onto the upper boundary at particular strains; LAMMPS then miscounts its images (+0.16 eV on that atom,
    # fnorm 0.41 before relaxation). One such point per mode turned Mg_coa_t6s1 601492 C33 from 69.1 into -2196 GPa
    # and Mg nofcc t0005 C11 into -216 GPa. A rigid translation leaves every other point unchanged to 1e-10 eV.
    src = (bd / 'deform.in').read_text()
    (bd / 'deform_small.in').write_text(src.replace('min_style cg', 'displace_atoms all move 0.0731 0.0917 0.1103 units box\nmin_style cg', 1))
    assert 'displace_atoms' in (bd / 'deform_small.in').read_text()
    for mode, fn in modes.items():
        es = []
        for j, d in enumerate(grid):
            sx, sy, sz, xy, xz = fn(d)
            of = f'elastic_small_{mode}_{j}.dat'
            subprocess.run([LMP, '-in', 'deform_small.in', '-log', f'logs/elastic_small.{mode}.{j}.lammps', '-var', 'pot', 'POT.eam.alloy',
                            '-var', 'elem', metal, '-var', 'mname', mode, '-var', 'delta', repr(d), '-var', 'sx', repr(sx),
                            '-var', 'sy', repr(sy), '-var', 'sz', repr(sz), '-var', 'shr_xy', repr(xy), '-var', 'shr_xz', repr(xz),
                            '-var', 'ofile', of], cwd=bd, check=True, capture_output=True, timeout=3600)
            es.append(float(re.search(r'pe=(\S+)', [l for l in open(bd / of) if l.startswith('DEF')][-1]).group(1)))
        A[mode] = float(np.polyfit(grid, es, 4)[-3])
    if struct in ('bcc', 'fcc'):
        B = 2 * A['bulk'] / (9 * V0); Cp = A['tetra'] / V0
        C = dict(C11=B + 2 / 3 * Cp, C12=B - 1 / 3 * Cp, C44=2 * A['shear'] / V0)
    else:
        C = dict(C11=(A['hydro'] + A['coup'] - 2 * A['caxis'] + 2 * A['tetra']) / (4 * V0),
                 C12=(A['hydro'] + A['coup'] - 2 * A['caxis'] - 2 * A['tetra']) / (4 * V0), C44=2 * A['shear'] / V0)
    return {k: v * EV_A3_TO_GPA for k, v in C.items()}


# Area per surface atom (units of a^2), for the whole-layer check.
AREA_ATOM = {'fcc': {'S100': 0.5, 'S110': 2 ** .5 / 2, 'S111': 3 ** .5 / 4},
             'bcc': {'S100': 1.0, 'S110': 2 ** .5 / 2, 'S111': 3 ** .5}}


def surfaces_fixed(bd):
    """Re-run the cubic surface decks with the slab cut moved 0.1 a below the boundary plane.

    Every cubic deck sets `zcut` exactly on a lattice plane (e.g. S111: 12 sqrt(3) a is plane 37), so
    round-off keeps part of that plane as an adlayer. Cu (minimax r3) kept 217 of its 288 atoms and read
    S111 +15 % high. 0.1 a lies between planes for every facet (smallest spacing: bcc (111), 0.289 a).
    The slab must then hold a whole number of layers: natoms * area_per_atom / area is an integer."""
    import re
    eq = next(l for l in open(bd / 'cohesive.dat') if l.startswith('EQUIL'))
    kv = dict(t.split('=', 1) for t in eq.split() if '=' in t); a0, ec = float(kv['a0']), float(kv['ecoh'])
    res = {}
    for fc in ('S100', 'S110', 'S111'):
        src = (bd / f'{fc.lower()}.in').read_text()
        new, n = re.subn(r'(variable zcut equal )(.+)', lambda m: f'{m.group(1)}({m.group(2).strip()})-0.1*${{Lat}}', src)
        assert n == 1, (fc, n)
        new = new.replace(f'{fc}.dat', f'{fc}_fix.dat')
        new = new.replace('run 0\n', f'run 0\nprint "NATOMS $(count(all)) AREA $(lx*ly:%.10f)" file {fc}_natoms.dat\n', 1)
        (bd / f'{fc.lower()}_fix.in').write_text(new)
        subprocess.run([LMP, '-in', f'{fc.lower()}_fix.in', '-log', f'logs/surface_{fc[1:]}_fix.lammps',
                        '-var', 'a0', repr(a0), '-var', 'ecoh', repr(ec)], cwd=bd, check=True,
                       capture_output=True, timeout=7200)
        g = lambda f, k: float(next(l for l in open(bd / f) if l.startswith(k)).split('=')[1])
        na, area = open(bd / f'{fc}_natoms.dat').read().split()[1::2]
        layers = float(na) * AREA_ATOM[struct][fc] * a0 ** 2 / float(area)
        res[fc] = dict(S_RELAX=g(f'{fc}_fix.dat', 'S_RELAX') / 1000, S_UNREL=g(f'{fc}_fix.dat', 'S_UNREL') / 1000,
                       natoms=int(na), layers=layers, whole_layers=abs(layers - round(layers)) < 1e-6)
        assert res[fc]['whole_layers'], (fc, layers)
    return res


def surfaces_hcp(E, bd):
    """hcp basal/prism slabs at the LAMMPS-relaxed cell (a, c) by hcp_surf_cell_lmp.run (2026-10-02; user: "Ensure it
    uses c/a from potential value"): the geometry and checks of tools/lammps_elastic/hcp_surf/run_hcp_surf.run_one
    (prism cut through the wide 0.577 a gap, zero-vacuum control ~0, 1NN coordination 9 basal / 8 prism), which it
    reproduces exactly at ideal c/a, but on a box/relaxed cell. It matches iprPy (Zr 1000430: 1.92908 / 1.82940 vs
    1.9291 / 1.8294 J/m^2). HCP_SURF_CELL=0 restores run_one at ideal c/a and the emulator a0."""
    if os.environ.get('HCP_SURF_CELL', '1') == '1':
        sys.path.insert(0, str(HERE)); import hcp_surf_cell_lmp as HC
        r = HC.run(LMP, str(bd / 'POT.eam.alloy'), metal, E['a0'], str(bd / 'hcp_surf_cell'))
    else:
        sys.path.insert(0, str(ROOT / 'tools' / 'lammps_elastic' / 'hcp_surf')); import run_hcp_surf as H
        job = dict(metal=metal, idx=0, El=metal, key=f'{metal}_md', a0_emu=E['a0'], setfl=str(bd / 'POT.eam.alloy'),
                   emu_S0001_Jm2=E.get('S0001', float('nan')), emu_S10m10_Jm2=E.get('S10m10', float('nan')))
        r = dict(H.run_one(LMP, job, str(bd / 'hcp_surf')), a=E['a0'], c_over_a=H.IDEAL_COA, cell='ideal c/a at emulator a0')
    res = {}
    for fc, cmin in (('S0001', 9), ('S10m10', 8)):
        res[fc] = dict(S_RELAX=r[f'{fc}_rel_Jm2'], S_UNREL=r[f'{fc}_unrel_Jm2'], ctrl=r[f'{fc}_ctrl_Jm2'],
                       coordmin=r[f'{fc}_coordmin'], natoms=r[f'{fc}_N'], a=r['a'], c_over_a=r['c_over_a'], cell=r['cell'])
        assert abs(res[fc]['ctrl']) < 1e-6 and res[fc]['coordmin'] == cmin, (fc, res[fc], r.get('_errors'))
    return res


PHASE = """units metal
atom_style atomic
{lat}
create_box 1 b
create_atoms 1 box
mass 1 50
pair_style eam/alloy
pair_coeff * * {pot} {metal}
fix r all box/relax {mode} 0.0 {cpl}
min_modify line quadratic
minimize 0 1e-12 20000 100000
unfix r
minimize 0 1e-12 20000 100000
print "PHASE {name} $(pe/atoms:%.12f) $(lx:%.10f) $(lz/lx:%.10f)"
"""
LATS = {'bcc': ('lattice bcc {a}\nregion b block 0 6 0 6 0 6', 'iso', ''),
        'fcc': ('lattice fcc {a}\nregion b block 0 5 0 5 0 5', 'iso', ''),
        'hcp': ('lattice custom {a} a1 1 0 0 a2 0 1.7320508075688772 0 a3 0 0 1.633 basis 0 0 0 basis 0.5 0.5 0 '
                'basis 0.5 0.8333333333333334 0.5 basis 0 0.3333333333333333 0.5\nregion b prism 0 4 0 4 0 4 0 0 0',
                'aniso', 'couple xy')}


def phase(E):
    sys.path.insert(0, str(ROOT / 'tools')); import torch; import emu_to_setfl as SET
    w = out / 'phase'; w.mkdir(exist_ok=True); pot = w / 'POT.eam.alloy'
    bnd = SET.prepare(FAM, metal, torch.tensor(row[None, :])); SET.write_setfl(bnd, str(pot), rho_max=4 * float(SET._bulk_density(bnd)) if FAM == 'DawBaskes' else None)
    # Equilibrium density against Zhou's embedding junctions (0.85, 1.15 rho_e), where F'' jumps.
    x = float(SET._bulk_density(bnd).reshape(-1)[0]) / row[0] if FAM == 'Zhou' else None  # row[0] = rhoe (Zhou only)
    # Nearest-neighbour distance is kept equal across lattices for the starting guess.
    nn = E['a0'] * {'fcc': 2 ** -.5, 'bcc': 3 ** .5 / 2, 'hcp': 1.0}[struct]
    a_start = {'fcc': nn * 2 ** .5, 'bcc': nn * 2 / 3 ** .5, 'hcp': nn}
    res = {}
    for name, (lat, mode, cpl) in LATS.items():
        f = w / f'{name}.in'
        f.write_text(PHASE.format(lat=lat.format(a=a_start[name]), pot=pot, metal=metal, mode=mode, cpl=cpl, name=name))
        txt = subprocess.run([LMP, '-in', str(f), '-log', str(w / f'{name}.log')], capture_output=True, text=True,
                             check=True, timeout=3600, cwd=w).stdout
        _, _, e, lx, ca = next(l for l in txt.splitlines() if l.startswith('PHASE')).split()
        res[name] = dict(E=float(e), c_over_a=float(ca) if name == 'hcp' else None)
    native = res[struct]['E']
    return dict(E_per_atom={k: v['E'] for k, v in res.items()}, hcp_c_over_a=res['hcp']['c_over_a'],
                margin=min(v['E'] for k, v in res.items() if k != struct) - native,
                rho_bulk_over_rho_e=x, ln_gap_to_junction=float(min(abs(np.log(1.15 / x)), abs(np.log(0.85 / x)))) if x else None)


if __name__ == '__main__':
    t0 = time.time(); E = emulator()
    jobs = {p: {'bulk': bulk, 'fault': fault, 'phase': phase}[p] for p in parts}
    import multiprocessing as MP  # spawn: the parent ran autograd, and fork after autograd is unsafe
    with ProcessPoolExecutor(max_workers=len(jobs), mp_context=MP.get_context('spawn')) as ex:
        fut = {p: ex.submit(fn, E) for p, fn in jobs.items()}
        R = {}
        for p, f in fut.items():
            try: R[p] = f.result()
            except Exception as e: R[p] = dict(error=repr(e)[:500])
    lam = dict(R.get('bulk', {}).get('lammps', {}))
    if 'fault' in R and 'z_inf' in R['fault']: lam['SFE'] = R['fault']['z_inf']
    E['SFE'] = E.get(obs); tgt = dict(T, SFE=t_sfe)
    rows = {}
    for k in keys + ['SFE']:
        tol = TOL.get(k, .10); l = lam.get(k)
        rows[k] = dict(target=tgt[k], emulator=E.get(k), lammps=l,
                       emu_err_pct=100 * (E[k] - tgt[k]) / abs(tgt[k]) if E.get(k) is not None else None,
                       lammps_err_pct=100 * (l - tgt[k]) / abs(tgt[k]) if l is not None else None,
                       fidelity_pct=100 * (l - E[k]) / abs(E[k]) if l is not None and E.get(k) else None,
                       lammps_over_tol=abs(l - tgt[k]) / abs(tgt[k]) / tol if l is not None else None)
    meas = [v['lammps_over_tol'] for v in rows.values() if v['lammps_over_tol'] is not None]
    pm = R.get('phase', {}).get('margin')
    res = dict(family=FAM, metal=metal, structure=struct, params=row.tolist(), seconds=round(time.time() - t0),
               lammps_worst_over_tol=max(meas) if meas else None, n_measured=len(meas), n_terms=len(rows),
               unmeasured=[k for k, v in rows.items() if v['lammps'] is None],
               phase_margin_emu=E.get('phase_margin'), phase_margin_lammps=pm,
               lammps_pass=bool(meas and max(meas) <= 1 and len(meas) == len(rows) and pm is not None and pm >= 1e-3),
               terms=rows, **{p: R[p] for p in R})
    (out / 'md_result.json').write_text(json.dumps(res, indent=1, default=float))
    print(f"[md] {metal}: LAMMPS worst/tol {res['lammps_worst_over_tol']} over {len(meas)}/{len(rows)} terms; "
          f"phase margin LAMMPS {pm} vs emu {E.get('phase_margin')}; pass {res['lammps_pass']}", flush=True)
    for k, v in rows.items():
        print(f"   {k:7s} tgt {v['target']:.4g}  emu {v['emulator'] if v['emulator'] is None else round(v['emulator'], 4)}"
              f"  lmp {v['lammps'] if v['lammps'] is None else round(v['lammps'], 4)}  fid% {v['fidelity_pct'] if v['fidelity_pct'] is None else round(v['fidelity_pct'], 2)}"
              f"  lmp/tol {v['lammps_over_tol'] if v['lammps_over_tol'] is None else round(v['lammps_over_tol'], 3)}", flush=True)
