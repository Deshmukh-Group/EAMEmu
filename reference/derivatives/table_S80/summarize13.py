"""13-set S77 summary: the nine sets of summarize2_au100.py (unchanged rules and sources) + ZJW Al, Pd, Ni, Fe (adaudit2/out,
default EAM_SURF_NEWTON=30,4,14). Rules: same-solver FD for non-defect rows when comparison_ownfd is present, stored two-step FD
for VFE/SFE, Xdens-tied FD for ZFS Fe/Ni beta defect cells (only where a _betafd file / defect_fd_beta_tied exists).
usage: python -B summarize13.py [--alt TAG=DIR ...]  (DIR relative to this folder; overrides the source folder for TAG)
Writes audit_rows13.json (or audit_rows13_<suffix>.json when --out-suffix X is given)."""
import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
H = Path(__file__).resolve().parent
O1 = H.parent / 'adaudit' / 'out'; O2 = H / 'out'
CLS = {'a0': 'implicit equilibrium', 'E_coh': 'implicit equilibrium', 'C11': 'implicit elastic', 'C12': 'implicit elastic',
       'C44': 'implicit elastic', 'S100': 'envelope surface', 'S110': 'envelope surface', 'S111': 'envelope surface',
       'VFE': 'envelope vacancy', 'SFE': 'envelope stacking fault'}
CLASSES = ['implicit equilibrium', 'implicit elastic', 'envelope surface', 'envelope vacancy', 'envelope stacking fault']
GEOM = {'lattice_x', 'alpha', 'beta', 'r0'}
SETS9 = [('Zhou_Cu', O1), ('Zhou_Mo', O1), ('Zhou_W', O1), ('ZFS_Cr', O1), ('ZFS_Fe', O1), ('ZFS_Ni', O1),
         ('Zhou_Au', H / 'out_100_4_14'), ('Zhou_Ag', O2), ('Zhou_Ta', O2)]
NEW = [('Zhou_Al', O2), ('Zhou_Pd', O2), ('Zhou_Ni', O2), ('Zhou_Fe', O2)]
args = sys.argv[1:]
alt = dict(a.split('=', 1) for a in (args[i + 1] for i, x in enumerate(args) if x == '--alt'))
suffix = args[args.index('--out-suffix') + 1] if '--out-suffix' in args else ''
NEW = [(t, H / alt[t]) if t in alt else (t, O) for t, O in NEW]
SETS = SETS9 + NEW
label = lambda t: t.replace('Zhou_', 'ZJW ').replace('ZFS_', 'ZFS ')
rows, meta = [], {}
for tag, O in SETS:
    d = json.loads((O / f'{tag}.json').read_text())
    of = O / f'{tag}_ownfd.json'
    own = {(r['property'], r['parameter']): r for r in (json.loads(of.read_text()) if of.exists() else d).get('comparison_ownfd', [])}
    bf = O / f'{tag}_betafd.json'; src = json.loads(bf.read_text()) if bf.exists() else d
    tied = src['defect_fd_beta_tied']['0.0005'] if 'defect_fd_beta_tied' in src else None
    for r in d['comparison']:
        k, n = r['property'], r['parameter']; lbl = 'stored FD'
        if (k, n) in own:
            r = own[(k, n)]; lbl = 'same-solver FD'
        if k in ('VFE', 'SFE') and n == 'beta' and tied is not None:
            fd = tied[k]; r = dict(r, fd=fd, abs_diff=abs(r['ad'] - fd), scaled_diff=abs(r['ad'] - fd) / max(1, abs(fd))); lbl = 'FD, Xdens tied'
        rows.append(dict(tag=tag, label=label(tag), cls=CLS[k], geom=n in GEOM, src=lbl,
                         **{x: r[x] for x in ('property', 'parameter', 'ad', 'fd', 'abs_diff', 'scaled_diff')}))
    meta[tag] = dict(src=str(O.relative_to(H.parent)), d=d, n_own=len(own))
    print(f"{label(tag):8s} from {meta[tag]['src']:22s} entries {len(d['comparison']):4d} own-FD {len(own):4d}")


def report(rr, title, top=12):
    print('\n==', title, 'entries', len(rr))
    for c in CLASSES:
        x = [r for r in rr if r['cls'] == c]; w = max(x, key=lambda r: r['scaled_diff'])
        print(f"{c:24s} n={len(x):4d} max {w['scaled_diff']:.4f} ({w['label']} {w['property']} wrt {w['parameter']}, {w['src']})"
              f"  >0.01: {sum(r['scaled_diff'] > .01 for r in x)}  >0.02: {sum(r['scaled_diff'] > .02 for r in x)}  >0.03: {sum(r['scaled_diff'] > .03 for r in x)}")
    g = [r for r in rr if r['geom']]; w = max(g, key=lambda r: r['scaled_diff'])
    print(f"geometry inputs          n={len(g):4d} max {w['scaled_diff']:.4f} ({w['label']} {w['property']} wrt {w['parameter']}, {w['src']})")
    print('total', len(rr), ' within 0.01:', sum(r['scaled_diff'] <= .01 for r in rr), ' within 0.02:', sum(r['scaled_diff'] <= .02 for r in rr),
          ' within 0.03:', sum(r['scaled_diff'] <= .03 for r in rr), ' max %.4f' % max(r['scaled_diff'] for r in rr))
    print(f'  top {top}:')
    for i, r in enumerate(sorted(rr, key=lambda r: -r['scaled_diff'])[:top], 1):
        print(f"   {i:2d} {r['label']:7s} {r['property']:5s} {r['parameter']:10s} AD {r['ad']:+.5f} FD {r['fd']:+.5f} scaled {r['scaled_diff']:.4f}  {r['src']}")


report([r for r in rows if r['tag'] in [s for s, _ in SETS9]], 'nine sets (must match the printed S77 / audit_rows9_au100.json)')
report(rows, 'thirteen sets', top=15)

print('\n== per new set')
for tag, O in NEW:
    m = meta[tag]; d = m['d']; rr = [r for r in rows if r['tag'] == tag]
    print(f"\n{label(tag)} ({tag}, {d['structure']}, source {m['src']}): inputs {d['n_inputs']}, comparison entries {len(rr)}, own-FD rows {m['n_own']}")
    print(f"  AD s {d['ad_seconds']:.1f}  own-FD s {d.get('own_fd_seconds', float('nan')):.1f}  defect-FD s {d.get('defect_fd_seconds', float('nan')):.1f}")
    for c in CLASSES:
        x = [r for r in rr if r['cls'] == c]
        if not x: print(f'  {c:24s} n=0'); continue
        w = max(x, key=lambda r: r['scaled_diff'])
        print(f"  {c:24s} n={len(x):3d} max {w['scaled_diff']:.4f} ({w['property']} wrt {w['parameter']}, {w['src']})")
    g = [r for r in rr if r['geom']]; w = max(g, key=lambda r: r['scaled_diff'])
    print(f"  geometry inputs          n={len(g):3d} max {w['scaled_diff']:.4f} ({w['property']} wrt {w['parameter']})")
    print('  >0.03:', [(r['property'], r['parameter'], round(r['scaled_diff'], 4)) for r in rr if r['scaled_diff'] > .03])
    if 'comparison_defectfd' in d:
        c = d['comparison_defectfd']; s = d['step_check_defectfd']
        w = max(c, key=lambda r: r['scaled_diff']); ws = max(s, key=lambda r: r['scaled_diff'])
        print(f"  same-code defect FD: AD vs defect-FD n={len(c)} max {w['scaled_diff']:.4f} ({w['property']} {w['parameter']}); FD step check max {ws['scaled_diff']:.4f}")
    if 'step_check_ownfd' in d:
        ws = max(d['step_check_ownfd'], key=lambda r: r['scaled_diff'])
        print(f"  own-FD step check (h=0.001 vs 0.0005) max {ws['scaled_diff']:.4f} ({ws['property']} {ws['parameter']})")
    print('  diag:', {k: v for k, v in d['diag'].items() if k != 'pred_keys'})
    print('  ad_base vs stored_base:', {k: (round(d['ad_base'][k], 5), round(d['stored_base'][k], 5)) for k in d['ad_base'] if k in d['stored_base']})
json.dump(rows, open(H / f'audit_rows13{suffix}.json', 'w'), indent=1)
