"""Final validation 2026-10-09: the Trail 4 protocol (validation_report 2.html, hcp_validation_report.html) rebuilt for the
shipped best set (final_potentials_20260927). Shared registry, lattice builders and LAMMPS data writer.
Potentials: the 9 potentials that changed since the Trail 4 package (new), their Trail 4 versions (old, from alternates/),
and two unchanged controls (Zhou Cu, Zhou Fe). The old versions and the controls check this rebuild against Trail 4's numbers."""
import json, math
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
PKG = HERE.parents[2] / 'final_potentials_20260927'
POTS = HERE / 'pots'
NEW = {'Zhou_Pb': 'potentials/Zhou_Pb', 'Zhou_Pt': 'potentials/Zhou_Pt', 'ZFS_Cr': 'ZFS/potentials/ZFS_Cr',
       'Zhou_Mo': 'potentials/Zhou_Mo', 'Zhou_W': 'potentials/Zhou_W', 'Zhou_Co': 'potentials/Zhou_Co',
       'Zhou_Mg': 'potentials/Zhou_Mg', 'Zhou_Ti': 'potentials/Zhou_Ti', 'Zhou_Zr': 'potentials/Zhou_Zr'}
OLD = {'Zhou_Pb': 'Zhou_Pb_latx', 'Zhou_Pt': 'Zhou_Pt_latx', 'ZFS_Cr': 'ZFS_Cr_r10a7', 'Zhou_Mo': 'Zhou_Mo_cauchy',
       'Zhou_W': 'Zhou_W_latx', 'Zhou_Co': 'Zhou_Co_cauchy', 'Zhou_Mg': 'Zhou_Mg_cauchy', 'Zhou_Ti': 'Zhou_Ti_r968',
       'Zhou_Zr': 'Zhou_Zr_cauchy'}
CTRL = {'Zhou_Cu': 'potentials/Zhou_Cu', 'Zhou_Fe': 'potentials/Zhou_Fe'}
# the other shipped potentials, unchanged since Trail 4; run so shipped vs published is like for like on every metal
SHIP = {k: ('ZFS/potentials/' if k.startswith('ZFS') else 'potentials/') + k for k in
        ('Zhou_Ag', 'Zhou_Al', 'Zhou_Au', 'Zhou_Ni', 'Zhou_Pd', 'Zhou_Ta', 'ZFS_Fe', 'ZFS_Ni')}


def registry():
    """name -> dict(file, el, mass, s, report): 'report' is the Trail 4 entry this run is compared with."""
    R = {}
    for k, v in NEW.items(): R[k + '__new'] = dict(src=PKG / (v + '.eam.alloy'), report=k, ver='new')
    for k, v in OLD.items(): R[k + '__old'] = dict(src=PKG / 'alternates' / 'potentials' / (v + '.eam.alloy'), report=k, ver='old')
    for k, v in CTRL.items(): R[k + '__ctrl'] = dict(src=PKG / (v + '.eam.alloy'), report=k, ver='ctrl')
    for k, v in SHIP.items(): R[k + '__ship'] = dict(src=PKG / (v + '.eam.alloy'), report=k, ver='ship')
    # Zhou Mg: row U (nf02i172) replaces row T (nf02i127) on 2026-10-09. The run dirs named Zhou_Mg__new hold T; keep them as 'alt'.
    CAND = HERE.parent / 'loop2' / 'Mg' / 'cand'
    R['Zhou_Mg__new'] = dict(src=CAND / 'Mg_nf02i127.eam.alloy', report='Zhou_Mg', ver='alt')
    R['Zhou_Mg__U'] = dict(src=CAND / 'Mg_nf02i172.eam.alloy', report='Zhou_Mg', ver='new')
    for f in sorted((HERE / 'pub_setfl').glob('*__pub.eam.alloy')):                 # published Zhou 2004 / ZFS 2018 tables
        k = f.name.split('__')[0]; R[k + '__pub'] = dict(src=f, report=k, ver='pub')
    for n, d in R.items():
        L = open(d['src']).read().split('\n', 6)
        d['el'] = L[3].split()[1]; z, m, a, s = L[5].split()[:4]; d['mass'] = float(m); d['s'] = s.lower(); d['file'] = f'{n}.eam.alloy'
    return R


# ---------- crystal builders (orthogonal periodic boxes) ----------
CONV = {'fcc': np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]), 'bcc': np.array([[0, 0, 0], [.5, .5, .5]])}


def period(kind, v, a):
    """Shortest lattice translation along integer direction v (cubic lattices)."""
    v = np.array(v, int); g = math.gcd(math.gcd(abs(v[0]), abs(v[1])), abs(v[2])); v = v // g; L = a * np.linalg.norm(v)
    if kind == 'fcc' and v.sum() % 2 == 0: return L / 2
    if kind == 'bcc' and all(x % 2 for x in v): return L / 2
    return L


def cubic_oriented(kind, a, X, Y, Z, reps):
    """Atoms of a cubic crystal in an orthogonal box with x || X, y || Y, z || Z; reps = repeats of the shortest period."""
    R = np.array([np.array(X, float) / np.linalg.norm(X), np.array(Y, float) / np.linalg.norm(Y), np.array(Z, float) / np.linalg.norm(Z)])
    assert np.allclose(R @ R.T, np.eye(3)), 'axes not orthogonal'
    L = np.array([period(kind, d, a) * n for d, n in zip((X, Y, Z), reps)])
    N = int(np.ceil(np.linalg.norm(L) / a)) + 2
    g = np.arange(-N, N + 1); G = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
    P = (G[:, None, :] + CONV[kind][None]).reshape(-1, 3) * a @ R.T
    m = np.all((P > -1e-6) & (P < L - 1e-6), axis=1); P = P[m]
    nat = round(len(CONV[kind]) * np.prod(L) / a ** 3); assert len(P) == nat, (len(P), nat)
    return P, L


HCP_BASIS = np.array([[0, 0, 0], [.5, .5, 0], [.5, 5 / 6, .5], [0, 1 / 3, .5]])  # orthohex: x=[2-1-10] a, y=[01-10] sqrt3 a, z=[0001] c


def hcp_ortho(a, c, reps, axes='xyz'):
    """Orthohexagonal hcp. axes gives which crystal axis lies along box x, y, z: 'xyz' = ([2-1-10], [01-10], [0001]);
    'yzx' puts [01-10] along x, [0001] along y, [2-1-10] along z; 'zxy' puts [0001] along x."""
    cell = np.array([a, math.sqrt(3) * a, c]); n = np.array(reps)
    idx = {'xyz': (0, 1, 2), 'yzx': (1, 2, 0), 'zxy': (2, 0, 1)}[axes]   # box axis i <- crystal axis idx[i]
    nc = np.array([n[idx.index(k)] for k in range(3)])                   # repeats per crystal axis
    g = [np.arange(m) for m in nc]; G = np.stack(np.meshgrid(*g, indexing='ij'), -1).reshape(-1, 3)
    P = ((G[:, None, :] + HCP_BASIS[None]).reshape(-1, 3) * cell)[:, idx]
    return P, (nc * cell)[list(idx)]


def write_data(path, P, L, mass, comment='', zlo=0.0, zhi=None):
    zhi = L[2] if zhi is None else zhi
    with open(path, 'w') as f:
        f.write(f'{comment}\n\n{len(P)} atoms\n1 atom types\n\n0 {L[0]:.12f} xlo xhi\n0 {L[1]:.12f} ylo yhi\n{zlo:.12f} {zhi:.12f} zlo zhi\n\n'
                f'Masses\n\n1 {mass}\n\nAtoms # atomic\n\n')
        for i, p in enumerate(P, 1): f.write(f'{i} 1 {p[0]:.12f} {p[1]:.12f} {p[2]:.12f}\n')


def slab(P, L, gap_at, vac=20.0):
    """Cut a periodic crystal into a slab along z: shift so the plane gap centred at gap_at sits at the box edge,
    then open a vacuum gap of vac (Angstrom). Returns positions and (zlo, zhi)."""
    Q = P.copy(); Q[:, 2] = (Q[:, 2] - gap_at) % L[2]
    return Q, -vac / 2, L[2] + vac / 2


def gaps(P, L):
    """Distinct z planes and the centres and widths of the gaps between them (periodic)."""
    z = np.unique(np.round(P[:, 2] % L[2], 6)); d = np.diff(np.r_[z, z[0] + L[2]])
    return z, (z + d / 2) % L[2], d
