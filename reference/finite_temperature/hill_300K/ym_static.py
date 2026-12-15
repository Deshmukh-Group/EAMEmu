"""Young's modulus, static part (regression battery 2026-10-13; light, local). Voigt-Reuss-Hill polycrystal E from 0 K Cij:
  - each table's LAMMPS Cij (valrep_final_1009/rows.json, Trail 4 protocol),
  - the fit-target (experimental) Cij of the same metal (rows.json _target),
compared with the RSC periodic table value (https://periodic-table.rsc.org, fetched 2026-10-13; room-temperature polycrystal).
RSC gives no value for Co, Mo, Zr, and lists Pd as 46 GPa (shear 18, bulk 33), far below every other source; for those four the
Hill average of the experimental single-crystal Cij is the reference instead (flagged).
  python3 ym_static.py -> ym_static.json + table on stdout"""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
rows = json.load(open(H.parent / 'valrep_final_1009' / 'rows.json')); man = json.load(open(H / 'manifest.json'))
RSC = dict(Ag=82.7, Al=70.3, Au=78.0, Cu=129.8, Fe=211.4, Mg=44.7, Ni=199.5, Pb=16.1, Pd=46.0, Pt=168.0, Ta=185.7, Ti=115.7, W=411.0, Cr=279.1)
RSC_NOTE = dict(Fe='soft (cast 152.3)', Ni='soft (hard 219.2)', Pd='RSC value suspect: shear 18, bulk 33 listed', Co='Unknown on RSC', Mo='Unknown on RSC', Zr='Unknown on RSC')


def C66(d):
    C = np.zeros((6, 6)); g = lambda k: d.get(k)
    if g('C33') is None:                                   # cubic
        C[:3, :3] = g('C12'); np.fill_diagonal(C[:3, :3], g('C11')); C[3, 3] = C[4, 4] = C[5, 5] = g('C44')
    else:                                                  # hexagonal (C66 = (C11 - C12) / 2)
        C[0, 0] = C[1, 1] = g('C11'); C[0, 1] = C[1, 0] = g('C12'); C[0, 2] = C[2, 0] = C[1, 2] = C[2, 1] = g('C13'); C[2, 2] = g('C33')
        C[3, 3] = C[4, 4] = g('C44'); C[5, 5] = (g('C11') - g('C12')) / 2
    return C


def hill(C):
    S = np.linalg.inv(C)
    BV = (C[0, 0] + C[1, 1] + C[2, 2] + 2 * (C[0, 1] + C[1, 2] + C[0, 2])) / 9
    GV = (C[0, 0] + C[1, 1] + C[2, 2] - (C[0, 1] + C[1, 2] + C[0, 2]) + 3 * (C[3, 3] + C[4, 4] + C[5, 5])) / 15
    BR = 1 / (S[0, 0] + S[1, 1] + S[2, 2] + 2 * (S[0, 1] + S[1, 2] + S[0, 2]))
    GR = 15 / (4 * (S[0, 0] + S[1, 1] + S[2, 2]) - 4 * (S[0, 1] + S[1, 2] + S[0, 2]) + 3 * (S[3, 3] + S[4, 4] + S[5, 5]))
    B, G = (BV + BR) / 2, (GV + GR) / 2
    return dict(B=B, G=G, E=9 * B * G / (3 * B + G), E_V=9 * BV * GV / (3 * BV + GV), E_R=9 * BR * GR / (3 * BR + GR), nu=(3 * B - 2 * G) / (2 * (3 * B + G)))


out = {}
for e in man:
    r = rows[e['vr_tag']]; M = e['metal']; h = hill(C66(r)); ht = hill(C66(r['_target']))
    ref, src = (RSC[M], 'RSC') if M in RSC and M != 'Pd' else (ht['E'], 'Hill(exp Cij)')
    out[e['tag']] = dict(metal=M, ver=e['ver'], E_hill=h['E'], E_V=h['E_V'], E_R=h['E_R'], B=h['B'], G=h['G'], nu=h['nu'], E_hill_expCij=ht['E'],
                         E_RSC=RSC.get(M), RSC_note=RSC_NOTE.get(M), E_ref=ref, ref_src=src, err_vs_ref_pct=100 * (h['E'] / ref - 1))
print(f"{'metal':6s} {'RSC':>7s} {'Hill(expCij)':>12s} | {'Refit1 E_H':>10s} {'err%':>6s} | {'pub E_H':>8s} {'err%':>6s}  reference")
for M in dict.fromkeys(e['metal'] for e in man):
    fam = [k for k in out if out[k]['metal'] == M]
    for f in sorted({k.split('__')[0] for k in fam}):
        s, p = out[f + '__ship'], out[f + '__pub']
        print(f"{f:9s} {s['E_RSC'] if s['E_RSC'] else '-':>7} {s['E_hill_expCij']:12.1f} | {s['E_hill']:10.1f} {s['err_vs_ref_pct']:+6.1f} | {p['E_hill']:8.1f} {p['err_vs_ref_pct']:+6.1f}  {s['ref_src']} {s['RSC_note'] or ''}")
json.dump(out, open(H / 'ym_static.json', 'w'), indent=1)
