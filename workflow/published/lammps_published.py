"""LAMMPS gamma line at the PUBLISHED parameters: the independent ISF/USF check.

For each row of emulator_published.json:
  1. tabulate the published potential to setfl (tools/emu_to_setfl.prepare/write_setfl);
  2. tie the table to production: E_coh rebuilt from the table must match the
     production evaluator's E_coh (and the tool's own emulator) to 1e-3 eV/atom;
  3. run the 2026-09-16 exact single-fault periodic cell (template, cell builder
     and point runner reused unchanged from validation/gsfe_fidelity_20260916)
     on the canonical path fractions of that campaign, at the production a0, c/a;
  4. report ISF (relaxed, at the intrinsic fraction), USF (refined max), closure,
     and the normal-force residual.
Local workstation only. Usage: python lammps_published.py [PAIR ...]
"""
import json, math, os, socket, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FID = ROOT / 'validation' / 'gsfe_fidelity_20260916'
LMP = Path(os.environ.get('LMP', '/usr/bin/lmp_mpi'))
EP = HERE / os.environ.get('EP_JSON', 'emulator_published.json')


HCP_RELAX = """units metal
atom_style atomic
lattice custom {a0:.10f} a1 1 0 0 a2 0 1.7320508075688772 0 a3 0 0 1.633 basis 0 0 0 basis 0.5 0.5 0 basis 0.5 0.8333333333333334 0.5 basis 0 0.3333333333333333 0.5
region b prism 0 4 0 4 0 4 0 0 0
create_box 1 b
create_atoms 1 box
mass 1 50
pair_style eam/alloy
pair_coeff * * {pot} {metal}
fix r all box/relax aniso 0.0 couple xy
min_modify line quadratic
minimize 0 1e-12 20000 100000
unfix r
minimize 0 1e-12 20000 100000
variable a equal lx/4
variable ca equal lz/lx
print "HCPRELAX $(v_a:%.12f) $(v_ca:%.12f) $(pe/atoms:%.12f)"
"""


def lammps_hcp_lattice(pot, metal, work, a_start=2.9):
    """a and c/a of the hcp cell relaxed in LAMMPS itself (aniso box/relax, xy coupled).
    The production fault kernel runs at the emulator's anisotropically relaxed
    a_basal and c/a; `lattice_constant` (a0) is the ideal-c/a minimum and must not
    be paired with the relaxed c/a. This lattice comes from LAMMPS alone.
    Start at the potential's own a0 (2026-10-02): from the fixed 2.9 A start, Zr 1000430 relaxed into a second hcp
    minimum (c/a 1.6243, 1.4 meV/atom above the c/a 1.6048 ground cell), so its SFE was taken at the wrong cell."""
    import subprocess
    f = work / 'hcp_relax.in'; f.write_text(HCP_RELAX.format(pot=pot, metal=metal, a0=a_start))
    txt = subprocess.run([str(LMP), '-in', str(f), '-log', str(work / 'hcp_relax.log')],
                         capture_output=True, text=True, check=True, timeout=1800).stdout
    a, ca, e = map(float, next(l for l in txt.splitlines() if l.startswith('HCPRELAX')).split()[1:])
    return a, ca, e


def one(pair):
    sys.path[:0] = [str(FID), str(ROOT / 'tools')]
    import torch; torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
    import periodic_cells as CELLS, run_lammps_gsfe as BASE, run_lammps_gsfe_exact as EX
    import emu_to_setfl as SET
    EX.HERE = HERE  # run_point stores log paths relative to its HERE; logs live under this dir
    row = next(r for r in json.loads(EP.read_text()) if r['pair'] == pair)
    fam, metal, st = row['family'], row['metal'], row['structure']
    old = next(p for p in json.loads((FID / 'emulator_predictions.json').read_text())['pairs']
               if p['family'] == fam and p['metal'] == metal)
    work = HERE / 'work' / pair; work.mkdir(parents=True, exist_ok=True)
    bundle = SET.prepare(fam, metal, torch.tensor([row['published_params']]))
    pot = work / f'{pair}_published.eam.alloy'
    SET.write_setfl(bundle, str(pot))
    chk = SET.selfcheck_bulk_energy(bundle, str(pot))
    ecoh_prod = row['predictions']['E_coh']
    a0 = float(row['predictions']['a0']); ca = row['predictions'].get('c_over_a') if st == 'hcp' else None
    hcp_relax = None
    if st == 'hcp':  # fault at the LAMMPS-relaxed (a, c/a), not the ideal-c/a a0
        a0, ca, e_hcp = lammps_hcp_lattice(pot, metal, work, a_start=a0)
        hcp_relax = dict(a=a0, c_over_a=ca, E_per_atom=e_hcp, ideal_ca_a0=float(row['predictions']['a0']),
                         production_c_over_a=row['predictions'].get('c_over_a'))
    fr = [float(x) for x in old['emulator']['fractions_of_period']]
    req = fr + ([1.0] if not math.isclose(fr[-1], 1.0) else [])
    axis = 'y' if st == 'hcp' else 'x'
    intrinsic = old['path']['intrinsic_fraction']
    base_build = CELLS.build_periodic_cell
    out = dict(pair=pair, family=fam, metal=metal, structure=st, a0=a0, c_over_a=ca,
               potential=str(pot.relative_to(ROOT)), potential_sha256=BASE.sha256(pot),
               setfl_selfcheck=chk, hcp_lammps_relax=hcp_relax, E_coh_production=ecoh_prod, path=old['path'], fractions=fr, cells={})
    # z-thickness 1x = the 2026-09-16 cell (fcc 24 planes); 2x doubles the fault spacing.
    for zs in (1, 2):
        def build(structure, a0_, ca_=None, _zs=zs):
            if structure == 'hcp': return CELLS._hcp_atoms(a0_, ca_, (6, 4, 12 * _zs))
            return CELLS._cubic_atoms(structure, a0_, {'bcc': (6, 3, 12 * _zs), 'fcc': (5, 6, 8 * _zs)}[structure])
        CELLS.build_periodic_cell = build
        wz = work / f'z{zs}'; wz.mkdir(exist_ok=True)
        data = wz / 'perfect_periodic.data'
        cell = CELLS.write_lammps_data(data, st, a0, ca)
        pts = {f: EX.run_point(lmp=LMP, potential=pot, metal=metal, fraction=f, period=cell['period_A'],
                               slip_axis=axis, data_path=data, work=wz, timeout=7200) for f in req}
        rigid = [pts[f]['gamma_rigid'] for f in fr]; relaxed = [pts[f]['gamma_relaxed'] for f in fr]
        usf, usf_f = BASE.refined_max(fr, relaxed)
        out['cells'][f'z{zs}'] = dict(n_atoms=cell['n_atoms'], lengths_A=cell['lengths_A'],
            gamma_rigid=rigid, gamma_relaxed=relaxed, usf_relaxed=usf, usf_fraction=usf_f,
            isf_relaxed=relaxed[-1] if intrinsic is not None else None,
            isf_rigid=rigid[-1] if intrinsic is not None else None,
            closure_relaxed=pts[1.0]['gamma_relaxed'], max_force=max(p['force_residual'] for p in pts.values()))
    CELLS.build_periodic_cell = base_build
    out.update({k: out['cells']['z2'][k] for k in ('isf_relaxed', 'isf_rigid', 'usf_relaxed', 'closure_relaxed', 'max_force')})
    (work / 'result.json').write_text(json.dumps(out, indent=1, default=float))
    return out


def main():
    if os.environ.get('SLURM_JOB_ID') or socket.gethostname().split('.')[0] in (
            'tinkercliffs1', 'tinkercliffs2', 'tinker1', 'falcon1', 'owl1'):
        raise RuntimeError('workstation only')
    pairs = sys.argv[1:] or [r['pair'] for r in json.loads(EP.read_text())]
    with ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(one, pairs):
            c1, c2 = r['cells']['z1'], r['cells']['z2']
            print(r['pair'], 'ISF z1/z2', c1['isf_relaxed'], c2['isf_relaxed'], 'rigid', c2['isf_rigid'],
                  'USF z1/z2', round(c1['usf_relaxed'], 3), round(c2['usf_relaxed'], 3),
                  'closure', round(c2['closure_relaxed'], 4), 'fmax', f"{r['max_force']:.1e}",
                  'table_err', f"{r['setfl_selfcheck']['abs_err']:.1e}", flush=True)


if __name__ == '__main__':
    main()
