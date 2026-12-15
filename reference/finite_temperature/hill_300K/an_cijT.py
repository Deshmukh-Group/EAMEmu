"""Tier 5 collation: single-crystal Cij at 300 K from decks/in.cijT logs (light text parsing; runs locally).
  python3 an_cijT.py -> t5c_summary.json + table
C[:, k] = (sigma(+e_k) - sigma(-e_k)) / (2 e) in GPa (Voigt order xx yy zz yz xz xy, engineering shear). Cubic constants are averaged over
the equivalent entries, hcp ones over their pairs; asym = largest |C_ij - C_ji| as a noise gauge. E_Hill (Voigt-Reuss-Hill, ym_static.hill)
is compared with the 0 K Hill of the same table (ym_static.json) and the reference (RSC or Hill of experimental Cij)."""
import json, re
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
st = json.load(open(H / 'ym_static.json')); man = {e['tag']: e for e in json.load(open(H / 'manifest.json'))}
src = (H / 'ym_static.py').read_text(); ns = {'np': np}; exec(src[src.index('def hill'):src.index('\nout = {}')], ns); hill = ns['hill']
K = ['xx', 'yy', 'zz', 'yz', 'xz', 'xy']; out = {}
for d in sorted((H / 't5c').glob('*')):
    t = d.name; log = d / 'log.lammps'
    if not log.exists(): continue
    L = log.read_text(errors='replace'); rows = {}
    for m in re.finditer(r'^CIJT (\w+) (\w+) (\S+) ' + ' '.join([r'(\S+)'] * 6), L, re.M):
        rows[(m[1], m[2])] = (float(m[3]), np.array([float(m[i]) for i in range(4, 10)]))
    r = dict(status='ok' if 'CIJT_DONE' in L else 'partial', n=len(rows))
    b = re.search(r'^BOXT T (\S+) lx (\S+) ly (\S+) lz (\S+) V/atom (\S+)', L, re.M)
    if b: r['V_atom_T'] = float(b[5])
    if all((k, s) in rows for k in K for s in 'pm'):
        C = np.zeros((6, 6))
        for j, k in enumerate(K):
            (ep, sp), (em, sm) = rows[(k, 'p')], rows[(k, 'm')]; C[:, j] = (sp - sm) / (ep - em)
        asym = float(np.abs(C - C.T).max()); C = (C + C.T) / 2
        if man[t]['structure'] == 'hcp':
            c = dict(C11=(C[0, 0] + C[1, 1]) / 2, C12=C[0, 1], C13=(C[0, 2] + C[1, 2]) / 2, C33=C[2, 2], C44=(C[3, 3] + C[4, 4]) / 2, C66=C[5, 5])
        else:
            c = dict(C11=np.trace(C[:3, :3]) / 3, C12=(C[0, 1] + C[0, 2] + C[1, 2]) / 3, C44=(C[3, 3] + C[4, 4] + C[5, 5]) / 3)
        c = {k: float(v) for k, v in c.items()}; h = hill(C); s = st[t]
        r.update(Cij=c, asym_GPa=asym, E_hill_T=float(h['E']), B_T=float(h['B']), G_T=float(h['G']), E_hill_0K=s['E_hill'], E_ref=s['E_ref'],
                 ref_src=s['ref_src'], E_RSC=s['E_RSC'], T_vs_0K_pct=100 * (h['E'] / s['E_hill'] - 1), err_vs_ref_pct=100 * (h['E'] / s['E_ref'] - 1))
    out[t] = r
    if 'Cij' in r:
        print(f"{t:16s} {' '.join(f'{k} {v:6.1f}' for k, v in r['Cij'].items()):58s} asym {r['asym_GPa']:4.1f} | E(300K) {r['E_hill_T']:6.1f} "
              f"(0 K {r['E_hill_0K']:6.1f}, {r['T_vs_0K_pct']:+5.1f} %) | ref {r['E_ref']:6.1f} {r['ref_src']:13s} err {r['err_vs_ref_pct']:+6.1f} %")
    else:
        print(f'{t:16s} {r["status"]} ({r["n"]} strain rows)')
json.dump(out, open(H / 't5c_summary.json', 'w'), indent=1)
