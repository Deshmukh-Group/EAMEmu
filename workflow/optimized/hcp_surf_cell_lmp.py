"""LAMMPS hcp basal (0001) and prism (10-10) surface energies at the potential's own relaxed cell (a, c).

tools/lammps_elastic/hcp_surf/run_hcp_surf.run_one builds every slab with `lattice hcp a`, i.e. ideal c/a 1.633, at the
emulator a0. User 2026-10-02: "Ensure it uses c/a from potential value". This module keeps run_one's geometry and
checks exactly (orthorhombic 4-atom cell, x = [2-1-10] a, y = [01-10] sqrt3 a, z = [0001] c; lateral 7 x 4 x 4,
8 cells thick, 15 A vacuum per face, prism cut through the wide gap at y = 1/6, box-fixed CG relaxation, zero-vacuum
control ~0, 1NN coordination 9 basal / 8 prism at 1.2 a) and changes two things:
  1. the cell: one box/relax (aniso, couple xy) of the periodic crystal gives LAMMPS's own a and c;
  2. the lattice: `lattice custom a ... a3 0 0 c/a` with the same four basis atoms as `lattice hcp`.
At c/a = sqrt(8/3) and the same a it reproduces run_one (check: python3 hcp_surf_cell_lmp.py <setfl> <El> <a> --ideal).

Runs LAMMPS: compute node or local only, never a login node.
usage: python3 hcp_surf_cell_lmp.py <setfl> <El> [a_start] [--ideal]   (--ideal: no box relax, ideal c/a at a_start)
"""
import json, math, os, subprocess, sys

CONV = 16.02176634            # eV/A^2 -> J/m^2
IDEAL_COA = math.sqrt(8.0 / 3.0)
M_LAT, N_LAT, K_LAT = 7, 4, 4
NZ, NY = 8, 8
VAC_A = 15.0
RCNN_OVER_A = 1.2
BASIS = ('basis 0 0 0 basis 0.5 0.5 0 basis 0.5 0.8333333333333334 0.5 basis 0 0.3333333333333333 0.5')


def _lat(a, coa):
    return f'lattice custom {a:.10f} a1 1 0 0 a2 0 1.7320508075688772 0 a3 0 0 {coa:.12f} {BASIS}'


def _run(lmp, text, tag, logdir):
    inp = os.path.join(logdir, f'{tag}.in'); open(inp, 'w').write(text)
    log = os.path.join(logdir, f'{tag}.log')
    with open(log, 'w') as fh:
        r = subprocess.run([lmp, '-in', inp], stdout=fh, stderr=subprocess.STDOUT, cwd=logdir)
    out = {}
    for ln in open(log):
        if ln.startswith('RESULT '):
            _, k, v = ln.split(None, 2); out[k] = float(v)
    if r.returncode != 0: out['_error'] = f'lmp rc={r.returncode} (see {tag}.log)'
    return out


def _head(setfl, El, a, coa, boundary, box):
    return f"""units metal
atom_style atomic
boundary {boundary}
{_lat(a, coa)}
{box}
create_box 1 box
"""


def _pot(setfl, El):
    return f"pair_style eam/alloy\npair_coeff * * {setfl} {El}\nneighbor 2.0 bin\n"


def _relax_in(setfl, El, a, coa):
    """Periodic 6 x 4 x 4 crystal, box/relax aniso with x and y coupled (hexagonal symmetry kept): a = lx/6, c = lz/4."""
    return (_head(setfl, El, a, coa, 'p p p', 'region box block 0 6 0 4 0 4 units lattice') + 'create_atoms 1 box\n'
            + _pot(setfl, El) + """fix r all box/relax aniso 0.0 couple xy
min_modify line quadratic
minimize 0 1e-12 20000 100000
unfix r
minimize 0 1e-12 20000 100000
variable n equal count(all)
print "RESULT a $(lx/6:%.12f)"
print "RESULT c $(lz/4:%.12f)"
print "RESULT ebpa $(pe/v_n:%.12f)"
print "RESULT pxx $(pxx:%.6f)"
print "RESULT pzz $(pzz:%.6f)"
""")


def _bulk_in(setfl, El, a, coa):
    return (_head(setfl, El, a, coa, 'p p p', 'region box block 0 6 0 4 0 4 units lattice') + 'create_atoms 1 box\n'
            + _pot(setfl, El) + 'run 0\nvariable n equal count(all)\nprint "RESULT ebpa $(pe/v_n)"\nprint "RESULT bulk_N $(v_n)"\n')


def _slab_in(setfl, El, a, coa, facet, ebpa, rcnn):
    c = a * coa
    if facet == 'basal':
        vac = VAC_A / c; boundary = 'p p f'
        box = f'region box block 0 {M_LAT} 0 {N_LAT} {-vac:.8f} {NZ + vac:.8f} units lattice'
        slab = f'region slab block INF INF INF INF 0 {NZ} units lattice'; area = 'lx*ly'
    else:
        vac = VAC_A / (math.sqrt(3.0) * a); ylo, yhi = 1.0 / 6.0, NY + 1.0 / 6.0; boundary = 'p f p'
        box = f'region box block 0 {M_LAT} {ylo - vac:.8f} {yhi + vac:.8f} 0 {K_LAT} units lattice'
        slab = f'region slab block INF INF {ylo:.8f} {yhi:.8f} INF INF units lattice'; area = 'lx*lz'
    return (_head(setfl, El, a, coa, boundary, box) + f'{slab}\ncreate_atoms 1 region slab\n' + _pot(setfl, El) + f"""neigh_modify delay 0 every 1 check yes
compute cc all coord/atom cutoff {rcnn:.6f}
compute mc all reduce min c_cc
thermo_style custom step pe c_mc
run 0
variable N equal count(all)
variable A equal {area}
print "RESULT N $(v_N)"
print "RESULT area_A2 $(v_A)"
print "RESULT unrel_gamma $({CONV}*(pe - v_N*{ebpa:.12e})/(2.0*v_A))"
print "RESULT unrel_coordmin $(c_mc)"
min_style cg
minimize 1e-10 1e-10 20000 200000
print "RESULT rel_gamma $({CONV}*(pe - v_N*{ebpa:.12e})/(2.0*v_A))"
""")


def _ctrl_in(setfl, El, a, coa, facet, ebpa):
    box = (f'region box block 0 {M_LAT} 0 {N_LAT} 0 {NZ} units lattice' if facet == 'basal'
           else f'region box block 0 {M_LAT} 0 {NY} 0 {K_LAT} units lattice')
    area = 'lx*ly' if facet == 'basal' else 'lx*lz'
    return (_head(setfl, El, a, coa, 'p p p', box) + 'create_atoms 1 box\n' + _pot(setfl, El)
            + f'run 0\nvariable N equal count(all)\nvariable A equal {area}\n'
            f'print "RESULT ctrl_gamma $({CONV}*(pe - v_N*{ebpa:.12e})/(2.0*v_A))"\n')


def run(lmp, setfl, El, a_start, outdir, ideal=False):
    """Relax the cell (unless ideal), then both slabs at it. Returns the run_one keys plus a, c_over_a, cell source."""
    setfl = os.path.abspath(setfl); os.makedirs(outdir, exist_ok=True)
    res = dict(setfl=setfl, El=El, a_start=a_start)
    if ideal:
        a, coa = a_start, IDEAL_COA; res['cell'] = 'ideal c/a at a_start'
    else:
        rx = _run(lmp, _relax_in(setfl, El, a_start, IDEAL_COA), 'cell_relax', outdir)
        if 'a' not in rx: return dict(res, _error=rx.get('_error', 'no cell from box/relax'))
        a, coa = rx['a'], rx['c'] / rx['a']
        res.update(cell='LAMMPS box/relax aniso couple xy', relax_ebpa=rx['ebpa'], relax_p_bar=(rx['pxx'], rx['pzz']))
    res.update(a=a, c_over_a=coa)
    b = _run(lmp, _bulk_in(setfl, El, a, coa), 'bulk', outdir)
    if 'ebpa' not in b: return dict(res, _error=b.get('_error', 'no ebpa from bulk run'))
    ebpa = b['ebpa']; res.update(ebpa=ebpa, bulk_N=b.get('bulk_N')); rcnn = RCNN_OVER_A * a
    for facet, k in (('basal', 'S0001'), ('prism', 'S10m10')):
        s = _run(lmp, _slab_in(setfl, El, a, coa, facet, ebpa, rcnn), facet, outdir)
        ctl = _run(lmp, _ctrl_in(setfl, El, a, coa, facet, ebpa), f'{facet}_ctrl', outdir)
        res.update({f'{k}_unrel_Jm2': s.get('unrel_gamma'), f'{k}_rel_Jm2': s.get('rel_gamma'),
                    f'{k}_coordmin': s.get('unrel_coordmin'), f'{k}_N': s.get('N'), f'{k}_ctrl_Jm2': ctl.get('ctrl_gamma')})
        for tag, d in (('slab', s), ('ctrl', ctl)):
            if '_error' in d: res.setdefault('_errors', []).append(f'{facet}:{tag}:{d["_error"]}')
    return res


if __name__ == '__main__':
    args = [x for x in sys.argv[1:] if not x.startswith('--')]
    setfl, El = args[0], args[1]; a0 = float(args[2]) if len(args) > 2 else None
    if a0 is None:   # start from the setfl header's lattice constant
        a0 = float(open(setfl).read().split('\n')[5].split()[2])
    out = os.path.abspath(f'hcp_surf_cell_{El}' + ('_ideal' if '--ideal' in sys.argv else ''))
    r = run(os.environ.get('LMP', '/usr/bin/lmp_mpi'), setfl, El, a0, out, ideal='--ideal' in sys.argv)
    print(json.dumps(r, indent=1, default=float))
