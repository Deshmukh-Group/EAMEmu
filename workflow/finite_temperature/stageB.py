"""Stage B: M2 elastic, M3 vacancy, M4 surfaces, M5 stacking faults (0 K) and M6 NPT 300 K, M8 surface 300 K, M9 tension 300 K,
built at each potential's stage-A relaxed lattice (runs/<pot>/m0.json). Protocol follows the Trail 4 reports.
  python3 stageB.py build [pot ...]  -> runs/<pot>/<module>/<case>/{in.lmp, *.data} + tasksB.txt (one line per case, cost first)"""
import json, math, sys
import numpy as np
import vr

R = vr.registry(); RUNS = vr.HERE / 'runs'
S3 = math.sqrt(3)
HEAD = """units metal
atom_style atomic
boundary p p p
{read}
pair_style eam/alloy
pair_coeff * * {pot} {el}
neighbor 1.0 bin
neigh_modify delay 0 every 1 check yes
thermo_modify format float %.14g
"""


def head(d, depth, read='read_data cell.data'):
    return HEAD.format(read=read, pot='../' * depth + f'pots/{d["file"]}', el=d['el'])


def ftol(N): return 2e-10 * math.sqrt(N)


# ---------------- crystals at the relaxed lattice ----------------
def bulk(d, m0, reps, axes='xyz'):
    if d['s'] == 'hcp': return vr.hcp_ortho(m0['a0'], m0['c0'], reps, axes)
    return vr.cubic_oriented(d['s'], m0['a0'], (1, 0, 0), (0, 1, 0), (0, 0, 1), reps)


ORIENT = {  # facet -> (X, Y, Z)
    'g100': ((1, 0, 0), (0, 1, 0), (0, 0, 1)), 'g110': ((0, 0, 1), (1, -1, 0), (1, 1, 0)), 'g111': ((1, -1, 0), (1, 1, -2), (1, 1, 1))}
SURF = {  # facet -> list of reps (x, y, z); last = larger lateral
    'fcc': {'g111': [(6, 4, 4), (6, 4, 6), (6, 4, 8), (9, 6, 4)], 'g100': [(4, 4, 6), (4, 4, 8), (4, 4, 10), (6, 6, 6)],
            'g110': [(4, 6, 8), (4, 6, 10), (4, 6, 12), (6, 9, 8)]},
    'bcc': {'g110': [(6, 4, 6), (6, 4, 8), (6, 4, 10), (9, 6, 6)], 'g100': [(4, 4, 6), (4, 4, 8), (4, 4, 10), (6, 6, 6)],
            'g111': [(3, 2, 12), (3, 2, 16), (3, 2, 20), (5, 3, 12)]}}
HSURF = {'g0001': ('xyz', [(10, 6, 6), (10, 6, 8), (10, 6, 10), (14, 8, 6)]),
         'g10m10': ('zxy', [(6, 10, 6), (6, 10, 8), (6, 10, 10), (8, 14, 6)])}


def surf_cases(d, m0):
    out = []
    if d['s'] != 'hcp':
        for fac, L in SURF[d['s']].items():
            for r in L:
                P, Lb = vr.cubic_oriented(d['s'], m0['a0'], *ORIENT[fac], r)
                z, g, w = vr.gaps(P, Lb); out.append((f'{fac}_{r[0]}x{r[1]}x{r[2]}', P, Lb, g[0], None))
        return out
    for cell in ('relaxed', 'ideal'):
        a, c = m0['a0'], m0['c0']
        if cell == 'ideal':
            q = math.sqrt(8 / 3); a = (4 * m0['V0'] / (S3 * q)) ** (1 / 3); c = q * a
        for fac, (ax, L) in HSURF.items():
            for r in L:
                P, Lb = vr.hcp_ortho(a, c, r, ax); z, g, w = vr.gaps(P, Lb)
                if fac == 'g0001': out.append((f'{cell}_{fac}_{r[0]}x{r[1]}x{r[2]}', P, Lb, g[0], (a, c)))
                else:
                    out.append((f'{cell}_{fac}_wide_{r[0]}x{r[1]}x{r[2]}', P, Lb, g[np.argmax(w)], (a, c)))
                    out.append((f'{cell}_{fac}_narrow_{r[0]}x{r[1]}x{r[2]}', P, Lb, g[np.argmin(w)], (a, c)))
    return out


def write_case(D, P, L, d, comment, zlo=0.0, zhi=None):
    D.mkdir(parents=True, exist_ok=True); vr.write_data(D / 'cell.data', P, L, d['mass'], comment, zlo, zhi)


# ---------------- module inputs ----------------
def m2(n, d, m0, T, mod='m2', fire=False):
    """fire=True (module m2f): strained cells relax with FIRE to ftol 1e-10. The line-search minimiser stops early on large hcp
    cells (energy gain below round-off), which leaves the two-atom basis unrelaxed (old Zr C66 39.36 vs 37.88 GPa)."""
    s = d['s']
    mn = 'min_style fire\nminimize 0.0 1e-10 200000 2000000' if fire else None
    if s == 'hcp':
        a, c = m0['a0'], m0['c0']
        sizes = [tuple(max(2, round(x)) for x in (k, k / S3, k * a / c)) for k in (9, 12, 15)]
    else:
        sizes = [(10, 10, 10), (15, 15, 15), (20, 20, 20)]
    runs = [(f'size_{i}', r, 1e-6) for i, r in enumerate(sizes)] + [('up1e-04', sizes[0], 1e-4), ('up1e-05', sizes[0], 1e-5)]
    for tag, r, up in runs:
        P, L = bulk(d, m0, r); D = RUNS / n / mod / tag; write_case(D, P, L, d, f'{n} {mod} {tag}'); N = len(P)
        mnr = mn or f'min_modify line quadratic\nminimize 0.0 {ftol(N):.3e} 100000 1000000'
        blocks = []
        for j, (cmd_p, cmd_m) in enumerate([(f'x scale {1 + up!r}', f'x scale {1 - up!r}'), (f'y scale {1 + up!r}', f'y scale {1 - up!r}'),
                                           (f'z scale {1 + up!r}', f'z scale {1 - up!r}'), (f'yz delta $({up!r}*lz)', f'yz delta $({-up!r}*lz)'),
                                           (f'xz delta $({up!r}*lz)', f'xz delta $({-up!r}*lz)'), (f'xy delta $({up!r}*ly)', f'xy delta $({-up!r}*ly)')]):
            for sg, cmd in (('p', cmd_p), ('m', cmd_m)):
                blocks.append(f"""clear
{head(d, 4, 'read_restart ref.rst')}
change_box all {cmd} remap units box
{mnr}
print "STR {j + 1} {sg} $(pxx:%.12g) $(pyy:%.12g) $(pzz:%.12g) $(pyz:%.12g) $(pxz:%.12g) $(pxy:%.12g)"
""")
        (D / 'in.lmp').write_text(head(d, 4) + f"""change_box all triclinic
min_modify line quadratic
fix r all box/relax aniso 0.0 vmax 0.0001
minimize 0.0 {ftol(N):.3e} 100000 1000000
unfix r
minimize 0.0 {ftol(N):.3e} 100000 1000000
print "REF $(pxx:%.12g) $(pyy:%.12g) $(pzz:%.12g) $(lx:%.12f) $(ly:%.12f) $(lz:%.12f) $(atoms)"
write_restart ref.rst
""" + '\n'.join(blocks) + f'print "UP {up!r}"\n')
        T.append((N * 13 * 3, D))


def m3(n, d, m0, T):
    reps = {'fcc': [3, 4, 5, 6, 8], 'bcc': [4, 5, 6, 8, 10], 'hcp': [2, 3, 4, 5, 6]}[d['s']]
    for k in reps:
        P, L = bulk(d, m0, (2 * k, k, k) if d['s'] == 'hcp' else (k, k, k)); D = RUNS / n / 'm3' / f'rep{k}'
        write_case(D, P, L, d, f'{n} m3 rep{k}'); N = len(P)
        (D / 'in.lmp').write_text(head(d, 4) + f"""run 0
variable e0 equal $(pe/atoms:%.14g)
group gone id 1
delete_atoms group gone
min_modify line quadratic
minimize 0.0 {ftol(N):.3e} 100000 1000000
print "VAC {N} $(pe:%.14g) ${{e0}} $(fmax:%.3e)"
""")
        T.append((N * 20, D))


def m4(n, d, m0, T):
    for name, P, L, gap, ac in surf_cases(d, m0):
        Q, zlo, zhi = vr.slab(P, L, gap); D = RUNS / n / 'm4' / name; write_case(D, Q, L, d, f'{n} m4 {name}', zlo, zhi); N = len(P)
        mid = np.argsort(np.abs(Q[:, 2] - L[2] / 2))[:2] + 1
        ref = ''
        if ac is not None and name.startswith('ideal'):          # bulk energy of the strained (ideal c/a) crystal
            Pb, Lbb = vr.hcp_ortho(ac[0], ac[1], (2, 2, 2)); write_case(D / 'bulk', Pb, Lbb, d, f'{n} ideal bulk')
            ref = 'BULK'
        (D / 'in.lmp').write_text(head(d, 4) + f"""group hold id {mid[0]} {mid[1]}
fix h hold setforce 0.0 0.0 0.0
min_modify line quadratic
minimize 0.0 {ftol(N):.3e} 100000 1000000
print "SURF {N} $(pe:%.14g) $(lx:%.12f) $(ly:%.12f) $(fmax:%.3e)"
""" + (f"""clear
{head(d, 4, 'read_data bulk/cell.data')}
run 0
print "BULK $(pe/atoms:%.14g)"
""" if ref else ''))
        T.append((N * 40, D))


def m5(n, d, m0, T):
    s, a = d['s'], m0['a0']
    if s == 'fcc':
        mk = lambda r: vr.cubic_oriented('fcc', a, (1, -1, 0), (1, 1, -2), (1, 1, 1), r); bp = a / math.sqrt(6); vec = (0, 1, 0)
        sizes = [(6, 10, 8), (6, 10, 12), (6, 10, 16), (12, 20, 8)]; us = np.arange(25) * 0.125
    elif s == 'bcc':
        mk = lambda r: vr.cubic_oriented('bcc', a, (1, -1, 1), (1, -1, -2), (1, 1, 0), r); bp = a * S3 / 2; vec = (1, 0, 0)
        sizes = [(6, 3, 12), (6, 3, 18), (6, 3, 24), (12, 6, 12)]; us = np.arange(25) / 24
    else:
        mk = lambda r: vr.hcp_ortho(a, m0['c0'], r); bp = a / S3; vec = (0, 1, 0)
        sizes = [(10, 6, 12), (10, 6, 18), (10, 6, 24), (20, 12, 12)]; us = np.arange(25) * 0.125
    for r in sizes:
        P, L = mk(r); z, g, w = vr.gaps(P, L)
        Q, zlo, zhi = vr.slab(P, L, g[0]); zs = np.unique(np.round(Q[:, 2], 5)); nl = len(zs)
        zmid = (zs[nl // 2 - 1] + zs[nl // 2]) / 2; zbot = zs[0] + 1e-3
        D = RUNS / n / 'm5' / f'{r[0]}x{r[1]}x{nl}'; write_case(D, Q, L, d, f'{n} m5', zlo, zhi); N = len(P)
        steps = []
        for u in us:
            dx, dy = vec[0] * u * bp, vec[1] * u * bp
            steps.append(f"""clear
{head(d, 4)}
region up block INF INF INF INF {zmid:.6f} INF units box
group up region up
region bot block INF INF INF INF INF {zbot:.6f} units box
group bot region bot
displace_atoms up move {dx:.10f} {dy:.10f} 0.0 units box
run 0
variable eu equal $(pe:%.14g)
fix z all setforce 0.0 0.0 NULL
fix b bot setforce 0.0 0.0 0.0
min_modify line quadratic
minimize 0.0 {ftol(N):.3e} 100000 1000000
print "GSF {u:.6f} ${{eu}} $(pe:%.14g) $(lx*ly:%.12f)"
""")
        (D / 'in.lmp').write_text('\n'.join(steps) + f'print "META {nl} {bp!r}"\n'); T.append((N * 25 * 30, D))


def m6(n, d, m0, T):
    for ph in ('fcc', 'bcc', 'hcp'):
        r = m0['phase'][f'{ph}_n1']; reps = (8, 8, 8)
        if ph == 'hcp': P, L = vr.hcp_ortho(r['lx'], r['lz'], reps); baro = 'aniso 0.0 0.0 1.0 couple xy'
        else: P, L = vr.cubic_oriented(ph, r['a'], (1, 0, 0), (0, 1, 0), (0, 0, 1), reps); baro = 'iso 0.0 0.0 1.0'
        D = RUNS / n / 'm6b' / ph; write_case(D, P, L, d, f'{n} m6 {ph}'); N = len(P)
        (D / 'in.lmp').write_text(head(d, 4) + f"""timestep 0.002
velocity all create 300.0 4928{ord(ph[0])} mom yes rot yes dist gaussian
fix 1 all npt temp 300.0 300.0 0.1 {baro}
thermo 500
thermo_style custom step temp pe press lx ly lz vol
run 5000
variable vx equal lx
variable vy equal ly
variable vz equal lz
variable vv equal vol
reset_timestep 0
fix av all ave/time 10 2000 20000 c_thermo_temp c_thermo_pe v_vx v_vy v_vz v_vv
run 20000
print "NPT {N} $(f_av[1]:%.6g) $(f_av[2]/atoms:%.12g) $(f_av[3]:%.10g) $(f_av[4]:%.10g) $(f_av[5]:%.10g) $(f_av[6]/atoms:%.10g)"
write_dump all custom hot.dump id type x y z modify sort id
unfix 1
velocity all set 0.0 0.0 0.0
min_modify line quadratic
fix r all box/relax aniso 0.0 vmax 0.001
minimize 0.0 1e-8 20000 200000
unfix r
minimize 0.0 1e-8 20000 200000
print "QUENCH $(pe/atoms:%.12g) $(vol/atoms:%.10g) $(lx:%.10g) $(ly:%.10g) $(lz:%.10g)"
write_dump all custom quench.dump id type x y z modify sort id
""")
        T.append((N * 25000, D))


def m8(n, d, m0, T):
    s = d['s']
    if s == 'hcp':
        Pb, Lb = vr.hcp_ortho(m0['a0'], m0['c0'], (8, 5, 5)); baro = 'aniso 0.0 0.0 1.0 couple xy'
        Ps = [vr.hcp_ortho(m0['a0'], m0['c0'], (16, 9, k)) for k in (6, 10)]; tags = ['16x9x12', '16x9x20']
    else:
        fac = 'g111' if s == 'fcc' else 'g110'; Pb, Lb = bulk(d, m0, (6, 6, 6)); baro = 'iso 0.0 0.0 1.0'
        X, Y, Z = ORIENT[fac]
        if s == 'fcc': Ps = [vr.cubic_oriented(s, m0['a0'], X, Y, Z, (16, 9, k)) for k in (4, 7)]; tags = ['16x9x12', '16x9x21']
        else: Ps = [vr.cubic_oriented(s, m0['a0'], X, Y, Z, (12, 8, k)) for k in (6, 10)]; tags = ['12x8x12', '12x8x20']
    D = RUNS / n / 'm8b' / 'run'; write_case(D, Pb, Lb, d, f'{n} m8 bulk'); NB = len(Pb)
    txt = head(d, 4) + f"""timestep 0.002
variable vx equal lx
variable vy equal ly
variable vz equal lz
velocity all create 300.0 77001 mom yes rot yes dist gaussian
fix 1 all npt temp 300.0 300.0 0.1 {baro}
run 5000
reset_timestep 0
fix av all ave/time 10 2000 20000 v_vx v_vy v_vz
run 20000
variable sx equal $(f_av[1]/{float(Lb[0]):.12f}:%.12g)
variable sy equal $(f_av[2]/{float(Lb[1]):.12f}:%.12g)
variable sz equal $(f_av[3]/{float(Lb[2]):.12f}:%.12g)
print "SCALE ${{sx}} ${{sy}} ${{sz}}"
clear
{head(d, 4)}
change_box all x scale ${{sx}} y scale ${{sy}} z scale ${{sz}} remap
timestep 0.002
velocity all create 300.0 77002 mom yes rot yes dist gaussian
fix 1 all nvt temp 300.0 300.0 0.1
run 5000
reset_timestep 0
fix av all ave/time 10 2000 20000 c_thermo_pe c_thermo_temp
run 20000
print "BULKT $(f_av[1]/atoms:%.12g) $(f_av[2]:%.6g)"
"""
    for (P, L), tg in zip(Ps, tags):
        z, g, w = vr.gaps(P, L); Q, zlo, zhi = vr.slab(P, L, g[0]); vr.write_data(D / f'slab_{tg}.data', Q, L, d['mass'], 'm8 slab', zlo, zhi)
        txt += f"""clear
{head(d, 4, f'read_data slab_{tg}.data')}
change_box all x scale ${{sx}} y scale ${{sy}} z scale ${{sz}} remap
timestep 0.002
velocity all create 300.0 77003 mom yes rot yes dist gaussian
fix 1 all nvt temp 300.0 300.0 0.1
run 5000
reset_timestep 0
fix av all ave/time 10 2000 20000 c_thermo_pe c_thermo_temp
run 20000
print "SLABT {tg} $(atoms) $(f_av[1]:%.12g) $(lx*ly:%.10g) $(f_av[2]:%.6g)"
"""
    (D / 'in.lmp').write_text(txt); T.append((sum(len(p) for p, _ in Ps) * 25000 + NB * 50000, D))


def m9(n, d, m0, T):
    s, a = d['s'], m0['a0']
    if s == 'hcp':
        c = m0['c0']; per = {'x': a, 'y': S3 * a, 'z': c}
        nr = lambda p: max(4, round(62.0 / p))
        cases = {'2-1-10': ('xyz', (nr(a), nr(S3 * a), nr(c))), '01-10': ('yzx', (nr(S3 * a), nr(c), nr(a))), '0001': ('zxy', (nr(c), nr(a), nr(S3 * a)))}
        builds = {k: vr.hcp_ortho(a, c, r, ax) for k, (ax, r) in cases.items()}
    else:
        if s == 'fcc': cs = {'100': ((1, 0, 0), (0, 1, 0), (0, 0, 1), (20, 20, 20)), '110': ((1, 1, 0), (-1, 1, 0), (0, 0, 1), (28, 28, 20)),
                             '111': ((1, 1, 1), (-1, 1, 0), (-1, -1, 2), (12, 28, 16))}
        else: cs = {'100': ((1, 0, 0), (0, 1, 0), (0, 0, 1), (20, 20, 20)), '110': ((1, 1, 0), (-1, 1, 0), (0, 0, 1), (14, 14, 20)),
                    '111': ((1, 1, 1), (-1, 1, 0), (-1, -1, 2), (24, 14, 8))}
        builds = {k: vr.cubic_oriented(s, a, X, Y, Z, r) for k, (X, Y, Z, r) in cs.items()}
    for ax, (P, L) in builds.items():
        D = RUNS / n / 'm9' / ax; write_case(D, P, L, d, f'{n} m9 {ax}'); N = len(P)
        (D / 'in.lmp').write_text(head(d, 4) + f"""timestep 0.002
velocity all create 300.0 31{len(ax)}7 mom yes rot yes dist gaussian
fix 1 all npt temp 300.0 300.0 0.1 x 1.0 1.0 1.0 y 1.0 1.0 1.0 z 1.0 1.0 1.0
thermo 1000
run 10000
unfix 1
variable lx0 equal $(lx:%.12g)
variable eps equal (lx-${{lx0}})/${{lx0}}
variable sxx equal -pxx/10000.0
fix 1 all npt temp 300.0 300.0 0.1 y 1.0 1.0 1.0 z 1.0 1.0 1.0
fix 2 all deform 1 x erate 0.001 units box remap x
fix 3 all ave/time 1 600 600 v_eps v_sxx file ss.txt
run 150000
print "TEN {N} ${{lx0}}"
""")
        T.append((N * 160000, D))


def build(names):
    T = []
    for n in names:
        d = R[n]; m0 = json.load(open(RUNS / n / 'm0.json'))
        for f in (m2, m3, m4, m5, m6, m8, m9): f(n, d, m0, T)
    T.sort(key=lambda x: -x[0])
    (vr.HERE / 'tasksB.txt').write_text(''.join(f'cd {D.relative_to(vr.HERE)} && $LMP -in in.lmp -log log.lammps -screen none\n' for _, D in T))
    print(len(T), 'tasks; cost units (atom-steps) total %.3g, largest %.3g' % (sum(c for c, _ in T), T[0][0]))


if __name__ == '__main__':
    build(sys.argv[2:] or list(R))
