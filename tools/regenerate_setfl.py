"""Rebuild every shipped setfl from its parameter file and compare it with the shipped table.

For each parameters/*.params.json in this package, tools/write_setfl.py tabulates the
potential from the listed parameters (split-lamda Zhou rows use their 15th parameter, lamda_rho; full-form Zhou rows
use all 20; ZFS rows use their 28 values as listed, including a free Xdens). The numeric table
(line 4 onward) is then compared with the shipped cdhm_{ZJW,ZFS}_<metal>.eam.alloy. A table matches when every value agrees to a
relative 1e-9; rebuilding the derived embedding constants leaves round-off near 1e-12.

usage: python tools/regenerate_setfl.py [outdir]     (default: ./regenerated)
needs: python >= 3.9, numpy, torch (CPU is enough)
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; PKG = HERE.parent
sys.path.insert(0, str(HERE))
import write_setfl as W

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('regenerated')
OUT.mkdir(parents=True, exist_ok=True)


def table(path):  # the numeric setfl body; the three header comment lines are free text
    return Path(path).read_text().splitlines()[3:]


num = lambda t: t.lstrip('+-').replace('.', '', 1).replace('e', '', 1).replace('-', '').replace('+', '').isdigit()
bad = 0
for pj in sorted(PKG.glob('parameters/*.params.json')):
    stem = pj.name.split('.')[0]
    p = json.loads(pj.read_text())
    out = OUT / p['setfl']
    out.parent.mkdir(parents=True, exist_ok=True)
    W.write(pj, out)
    a, b = table(out), table(pj.parent.parent / p['setfl'])
    ta, tb = ' '.join(a).split(), ' '.join(b).split()  # element names and lattice type must match exactly
    if len(ta) != len(tb) or any(x != y for x, y in zip(ta, tb) if not (num(x) and num(y))):
        bad += 1; msg = f'DIFFERS: element, lattice or size ({len(ta)} vs {len(tb)} tokens)'
    else:
        fa = np.array([float(x) for x in ta if num(x)]); fb = np.array([float(x) for x in tb if num(x)])
        rel = float(np.max(np.abs(fa - fb) / np.maximum(np.abs(fb), np.max(np.abs(fb)) * 1e-12)))
        ok = rel < 1e-9; bad += not ok
        msg = ('identical' if a == b else f'matches (max relative difference {rel:.1e})') if ok else f'DIFFERS (max relative {rel:.1e})'
    print(f'{stem:10s} {len(p["param_order"]):2d} parameters  {msg}')
print('all match' if not bad else f'{bad} differ')
sys.exit(bool(bad))
