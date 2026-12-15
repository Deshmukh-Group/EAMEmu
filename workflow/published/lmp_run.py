"""LAMMPS properties of one published potential (tabpot.POTS[id]), with the measurements md_validate.py uses for the
Zhou, ZFS and Daw-Baskes potentials, run on the potential's own setfl (tabpot.write_setfl):

  native  the converted setfl against the original file under its own pair_style (eam, eam/fs, eam/alloy): relaxed
          a0 and energy per atom must agree, or the conversion is not the published potential (analytic: n/a)
  bulk    tools/lammps_validate_pinned.py, copied to <out>/harness_tab.py with four asserted edits: the setfl is the
          given file instead of a Zhou/ZFS/DB row, the decks come from <out>/decks (the Zhou Fe (bcc) or Cu (fcc)
          decks with the element replaced; they differ between metals only in pair_coeff), the metal's mass is added,
          and the emulator a0 / E_coh come from emu.json. Then md_validate's two corrections, copied unchanged:
          surfaces_fixed (slab cut 0.1 a below the boundary plane, whole layers) and elastic_small (+-0.2 % strains).
  fault   the single-fault periodic cell of validation/isfe_published_20260922/lammps_published.one, z1 and z2 = 2 z1,
          17 fractions on the path of the Zhou metal with the same lattice; reported 2 z2 - z1 (as md_validate)
  phase   box-relaxed bcc, fcc, hcp energies; margin = lowest competitor - native

usage: python lmp_run.py <id> <out_dir>      (after emu_run.py wrote <out_dir>/emu.json; cluster only)
"""
import json, math, os, re, shutil, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

if not os.environ.get('SLURM_JOB_ID'):
    raise SystemExit('cluster only: submit run_tab.sbatch')
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import tabpot as TP
LMP = os.environ.get('LMP', '/usr/bin/lmp_mpi')
pot = TP.POTS[int(sys.argv[1])]; od = Path(sys.argv[2]).resolve(); od.mkdir(parents=True, exist_ok=True)
metal, struct = pot['metal'], pot['structure']
EV_A3_TO_GPA = 160.21766208
log = lambda msg: print(f"[lmp] {pot['name']} {msg}", flush=True)


def lmp(args, cwd, timeout=7200):
    r = subprocess.run([LMP] + args, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if r.returncode: raise RuntimeError(f'LAMMPS rc {r.returncode}: {r.stdout[-1500:]} {r.stderr[-800:]}')
    return r.stdout


RELAX = """units metal
atom_style atomic
lattice {s} {a}
region b block 0 6 0 6 0 6
create_box 1 b
create_atoms 1 box
mass 1 {mass}
pair_style {style}
pair_coeff {coeff}
fix r all box/relax iso 0.0
min_modify line quadratic
minimize 0 1e-10 20000 100000
unfix r
minimize 0 1e-12 20000 100000
print "RELAX $(pe/atoms:%.12f) $(lx/6:%.12f)"
"""


def native():
    """Converted setfl vs the published file under its own pair_style: relaxed a0 and E per atom."""
    if pot['fmt'] == 'analytic':
        return dict(skipped='analytic potential: the setfl is the tabulation (emulator vs LAMMPS is the check)')
    w = od / 'native'; w.mkdir(exist_ok=True); src = TP.TAB / pot['file']
    styles = {'setfl': ('eam/alloy', f'* * {src} {metal}'), 'fs': ('eam/fs', f'* * {src} {metal}'),
              'funcfl': ('eam', f'1 1 {src}')}
    res = {}
    for tag, (style, coeff) in (('native', styles[pot['fmt']]), ('setfl', ('eam/alloy', f'* * {od / "POT.eam.alloy"} {metal}'))):
        f = w / f'{tag}.in'
        f.write_text(RELAX.format(s=struct, a=TP.published(pot)['rep_a0'], mass=TP.Model(pot).mass, style=style, coeff=coeff))
        e, a = map(float, next(l for l in lmp(['-in', str(f), '-log', str(w / f'{tag}.log')], w).splitlines()
                               if l.startswith('RELAX')).split()[1:])
        res[tag] = dict(E_per_atom=e, a0=a)
    res['dE_per_atom'] = res['setfl']['E_per_atom'] - res['native']['E_per_atom']
    res['da0'] = res['setfl']['a0'] - res['native']['a0']
    res['same_potential'] = abs(res['dE_per_atom']) < 1e-6 and abs(res['da0']) < 1e-6
    return res


def bulk(emu):
    """The pinned harness on this setfl, then md_validate's fixed-cut surfaces and small-strain elastic constants."""
    bd = od / 'bulk'; bd.mkdir(exist_ok=True)
    decks = od / 'decks'; decks.mkdir(exist_ok=True)
    tmpl = ROOT / 'Chunked_LAMMPS_Family' / 'Zhou' / {'bcc': 'Fe', 'fcc': 'Cu'}[struct]
    for name in ('equil.in', 'deform.in', 'vfe.in', 's100.in', 's110.in', 's111.in'):
        t = (tmpl / name).read_text(); old = {'bcc': 'Fe', 'fcc': 'Cu'}[struct]
        t2 = t.replace(f'pair_coeff * * POT.eam.alloy {old}', f'pair_coeff * * POT.eam.alloy {metal}')
        ok = ('pair_coeff * * ${pot} ${elem}' in t2) if not name.startswith('s1') else \
            (f'pair_coeff * * POT.eam.alloy {metal}\n' in t2 and (metal == old or re.search(rf'\b{old}\b', t2) is None))
        assert ok, (name, 'element not set in deck')
        (decks / name).write_text(t2)
    src = (ROOT / 'tools' / 'lammps_validate_pinned.py').read_text()
    edits = [
        ('_FAM = os.path.dirname(_THIS)\n', '_FAM = os.environ["TAB_ROOT"]  # tabulated_published_20261023: copy runs from <out>\n'
         'sys.path.insert(0, os.path.join(_FAM, "tools"))  # emu_to_setfl sits next to the original in tools/\n'),
        ('DECK_DIR = os.path.join(_FAM, "Chunked_LAMMPS_Family", FAMILY, METAL)', 'DECK_DIR = os.environ["TAB_DECK_DIR"]'),
        ('bundle = ETS.prepare(FAMILY, METAL, vec=torch.tensor(best_params, dtype=torch.float64))\n'
         'POT = os.path.join(OUT_DIR, "POT.eam.alloy")\n'
         'meta = ETS.write_setfl(bundle, POT, Nrho=NRHO, Nr=NR)\n'
         'a0_emu = float(bundle.a0.item())\n'
         'ecoh_emu = float(bundle.E_bulk.item())',
         '# tabulated_published_20261023: the published potential\'s own setfl, not a Zhou/ZFS/DB row\n'
         'POT = os.path.join(OUT_DIR, "POT.eam.alloy")\n'
         'shutil.copy(os.environ["TAB_SETFL"], POT)\n'
         'meta = {"cutoff": float(os.environ["TAB_RCUT"])}\n'
         'a0_emu = float(os.environ["TAB_A0_EMU"])\n'
         'ecoh_emu = float(os.environ["TAB_ECOH_EMU"])'),
        ('RHO_EXP = {', 'MASS.update(json.loads(os.environ["TAB_MASS"]))\nRHO_EXP = {'),
    ]
    for a, b in edits:
        assert src.count(a) == 1, a[:60]; src = src.replace(a, b)
    (od / 'harness_tab.py').write_text(src)
    s = bd / 'summary'; s.mkdir(exist_ok=True)
    props = {k: dict(pred=emu[k], target=None, pct_error=None) for k in ('a0', 'E_coh', 'C11', 'C12', 'C44', 'S100', 'S110', 'S111', 'VFE')}
    (s / 'summary.json').write_text(json.dumps(dict(properties=props)))
    np.savez(s / 'best.npz', params=np.zeros((1, 1)), loss=np.zeros(1))
    env = dict(os.environ, LMP=LMP, EAM_FAMILY=pot['family'], TAB_DECK_DIR=str(decks), TAB_ROOT=str(ROOT), TAB_SETFL=str(od / 'POT.eam.alloy'),
               TAB_RCUT=repr(emu['r_cut']), TAB_A0_EMU=repr(emu['a0']), TAB_ECOH_EMU=repr(emu['E_coh']),
               TAB_MASS=json.dumps({metal: TP.Model(pot).mass}))
    with open(bd / 'bulk.log', 'w') as fh:
        r = subprocess.run([sys.executable, '-u', str(od / 'harness_tab.py'), metal, struct, repr(emu['a0']), str(s), str(bd / 'run')],
                           stdout=fh, stderr=subprocess.STDOUT, env=env, timeout=6 * 3600)
    if r.returncode: return dict(error=f'rc {r.returncode}; see bulk/bulk.log')
    run = bd / 'run'
    d = json.loads((run / 'results.json').read_text())
    lam = {k: v['lammps'] for k, v in d['properties'].items() if 'lammps' in v}
    fix = surfaces_fixed(run); small = elastic_small(run)
    finite = {k: lam[k] for k in ('C11', 'C12', 'C44')}
    for k in ('C11', 'C12', 'C44'): lam[k] = small[k]
    for fc, v in fix.items(): lam[fc] = v['S_RELAX']
    return dict(lammps=lam, surfaces_fixed_cut=fix, elastic_small_strain=small, elastic_pm1pct_harness=finite,
                strain_guard_ok={m: g['ok'] for m, g in d['strain_guard'].items()}, density=d['properties'].get('density'))


# ---- copied from campaign/sharedpool_20260923/md_validate.py (unchanged apart from passing struct/metal globals) ----
def elastic_small(bd, dmax=0.002):
    """Elastic constants from +-0.2 % strains (7 points, quartic fit) with the harness's own deform.in and formulas."""
    eq = next(l for l in open(bd / 'cohesive.dat') if l.startswith('EQUIL'))
    V0 = float(re.search(r'vol0=(\S+)', eq).group(1))
    modes = {'bulk': lambda d: (1 + d, 1 + d, 1 + d, 0, 0), 'tetra': lambda d: (1 + d, 1 - d, 1, 0, 0),
             'shear': lambda d: (1, 1, 1, d, 0)}
    grid = [-dmax + 2 * dmax * i / 6 for i in range(7)]; A = {}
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
    B = 2 * A['bulk'] / (9 * V0); Cp = A['tetra'] / V0
    C = dict(C11=B + 2 / 3 * Cp, C12=B - 1 / 3 * Cp, C44=2 * A['shear'] / V0)
    return {k: v * EV_A3_TO_GPA for k, v in C.items()}


AREA_ATOM = {'fcc': {'S100': 0.5, 'S110': 2 ** .5 / 2, 'S111': 3 ** .5 / 4},
             'bcc': {'S100': 1.0, 'S110': 2 ** .5 / 2, 'S111': 3 ** .5}}


def surfaces_fixed(bd):
    """Cubic surface decks re-run with the slab cut 0.1 a below the boundary plane; whole layers asserted."""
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
                        '-var', 'a0', repr(a0), '-var', 'ecoh', repr(ec)], cwd=bd, check=True, capture_output=True, timeout=7200)
        g = lambda f, k: float(next(l for l in open(bd / f) if l.startswith(k)).split('=')[1])
        na, area = open(bd / f'{fc}_natoms.dat').read().split()[1::2]
        layers = float(na) * AREA_ATOM[struct][fc] * a0 ** 2 / float(area)
        res[fc] = dict(S_RELAX=g(f'{fc}_fix.dat', 'S_RELAX') / 1000, S_UNREL=g(f'{fc}_fix.dat', 'S_UNREL') / 1000,
                       natoms=int(na), layers=layers, whole_layers=abs(layers - round(layers)) < 1e-6)
        assert res[fc]['whole_layers'], (fc, layers)
    return res


def fault(emu):
    """lammps_published.one() with the potential given and the canonical path of the same-lattice Zhou metal."""
    FID = ROOT / 'validation' / 'gsfe_fidelity_20260916'
    sys.path[:0] = [str(FID), str(ROOT / 'tools'), str(ROOT / 'validation' / 'isfe_published_20260922')]
    import periodic_cells as CELLS, run_lammps_gsfe as BASE, run_lammps_gsfe_exact as EX
    w = od / 'fault'; w.mkdir(exist_ok=True); EX.HERE = w
    proxy = {'bcc': 'Fe', 'fcc': 'Cu'}[struct]
    old = next(p for p in json.loads((FID / 'emulator_predictions.json').read_text())['pairs']
               if p['family'] == 'Zhou' and p['metal'] == proxy)
    fr = [float(x) for x in old['emulator']['fractions_of_period']]
    req = fr + ([1.0] if not math.isclose(fr[-1], 1.0) else [])
    intrinsic = old['path']['intrinsic_fraction']; a0 = float(emu['a0']); pot_f = od / 'POT.eam.alloy'
    base_build = CELLS.build_periodic_cell; out = dict(path=old['path'], fractions=fr, a0=a0, cells={})
    for zs in (1, 2):
        def build(structure, a0_, ca_=None, _zs=zs):
            return CELLS._cubic_atoms(structure, a0_, {'bcc': (6, 3, 12 * _zs), 'fcc': (5, 6, 8 * _zs)}[structure])
        CELLS.build_periodic_cell = build
        wz = w / f'z{zs}'; wz.mkdir(exist_ok=True)
        data = wz / 'perfect_periodic.data'; cell = CELLS.write_lammps_data(data, struct, a0, None)
        pts = {f: EX.run_point(lmp=Path(LMP), potential=pot_f, metal=metal, fraction=f, period=cell['period_A'],
                               slip_axis='x', data_path=data, work=wz, timeout=7200) for f in req}
        relaxed = [pts[f]['gamma_relaxed'] for f in fr]
        usf, usf_f = BASE.refined_max(fr, relaxed)
        out['cells'][f'z{zs}'] = dict(n_atoms=cell['n_atoms'], gamma_relaxed=relaxed, usf_relaxed=usf, usf_fraction=usf_f,
                                      isf_relaxed=relaxed[-1] if intrinsic is not None else None,
                                      closure_relaxed=pts[1.0]['gamma_relaxed'], max_force=max(p['force_residual'] for p in pts.values()))
    CELLS.build_periodic_cell = base_build
    k = 'usf_relaxed' if struct == 'bcc' else 'isf_relaxed'
    z1, z2 = out['cells']['z1'][k], out['cells']['z2'][k]
    out.update(observable=k, z1=z1, z2=z2, z_inf=2 * z2 - z1, cell_size_err=abs(z2 - z1),
               usf_z_inf=2 * out['cells']['z2']['usf_relaxed'] - out['cells']['z1']['usf_relaxed'])
    return out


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
minimize 0 1e-8 20000 100000
unfix r
minimize 0 1e-8 20000 100000
print "PHASE {name} $(pe/atoms:%.12f) $(lx:%.10f) $(lz/lx:%.10f)"
"""
LATS = {'bcc': ('lattice bcc {a}\nregion b block 0 6 0 6 0 6', 'iso', ''),
        'fcc': ('lattice fcc {a}\nregion b block 0 5 0 5 0 5', 'iso', ''),
        'hcp': ('lattice custom {a} a1 1 0 0 a2 0 1.7320508075688772 0 a3 0 0 1.633 basis 0 0 0 basis 0.5 0.5 0 '
                'basis 0.5 0.8333333333333334 0.5 basis 0 0.3333333333333333 0.5\nregion b prism 0 4 0 4 0 4 0 0 0',
                'aniso', 'couple xy')}


def phase(emu):
    """bcc, fcc, hcp box-relaxed in LAMMPS (validated force tolerance, minimize 0 1e-8; wiki benchmark note)."""
    w = od / 'phase'; w.mkdir(exist_ok=True)
    nn = emu['a0'] * {'fcc': 2 ** -.5, 'bcc': 3 ** .5 / 2}[struct]
    a_start = {'fcc': nn * 2 ** .5, 'bcc': nn * 2 / 3 ** .5, 'hcp': nn}; res = {}
    for name, (lat, mode, cpl) in LATS.items():
        f = w / f'{name}.in'
        f.write_text(PHASE.format(lat=lat.format(a=a_start[name]), pot=od / 'POT.eam.alloy', metal=metal, mode=mode, cpl=cpl, name=name))
        _, _, e, lx, ca = next(l for l in lmp(['-in', str(f), '-log', str(w / f'{name}.log')], w, 3600).splitlines()
                               if l.startswith('PHASE')).split()
        res[name] = dict(E=float(e), c_over_a=float(ca) if name == 'hcp' else None)
    return dict(E_per_atom={k: v['E'] for k, v in res.items()}, hcp_c_over_a=res['hcp']['c_over_a'],
                margin=min(v['E'] for k, v in res.items() if k != struct) - res[struct]['E'])


if __name__ == '__main__':
    t0 = time.time()
    emu = json.loads((od / 'emu.json').read_text())['variants']['family_class']
    assert 'error' not in emu, emu
    rc = TP.write_setfl(pot, od / 'POT.eam.alloy')
    log(f'setfl written (r_cut {rc}); emulator a0 {emu["a0"]:.6f}')
    import multiprocessing as MP
    # TAB_PARTS=bulk,... reruns only those parts and merges them into an existing lmp.json
    parts = os.environ.get('TAB_PARTS', 'native,bulk,fault,phase').split(',')
    R = json.loads((od / 'lmp.json').read_text()) if (od / 'lmp.json').exists() and 'TAB_PARTS' in os.environ else {}
    with ProcessPoolExecutor(max_workers=4, mp_context=MP.get_context('fork')) as ex:
        fut = {k: ex.submit(native) if k == 'native' else ex.submit(dict(bulk=bulk, fault=fault, phase=phase)[k], emu) for k in parts}
        for k, f in fut.items():
            try: R[k] = f.result()
            except Exception as e: R[k] = dict(error=repr(e)[:800])
            log(f"{k}: {'ERROR ' + R[k]['error'][:200] if 'error' in R[k] else 'ok'}")
    R['seconds'] = time.time() - t0; R['pot'] = pot
    (od / 'lmp.json').write_text(json.dumps(R, indent=1, default=float))
    log('done')
