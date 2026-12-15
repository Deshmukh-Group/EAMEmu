"""Collate out/<id>_<name>/{emu,lmp}.json into fidelity.csv and fidelity.md.

Per potential and property: emulator, LAMMPS (same potential), fidelity = (emulator - LAMMPS) / |LAMMPS| in %, the
paper's own value (tabpot.published: fit target rep_* and paper-calculated calc_*), and the NIST iprPy value when
nist_iprpy_reference.json is present (collected from potentials.nist.gov; each value with its URL).
SFE is the fcc intrinsic fault or the bcc (110)<111> barrier, extrapolated in both codes (emulator 2 g(16) - g(8)
layers, LAMMPS 2 g(2 z) - g(z)). Surfaces in J/m^2, SFE in mJ/m^2, VFE in eV, Cij in GPa.
"""
import csv, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tabpot as TP

PROPS = ['a0', 'E_coh', 'C11', 'C12', 'C44', 'S100', 'S110', 'S111', 'VFE', 'SFE']
NIST_KEY = {k: k for k in PROPS}


def nist_table():
    f = HERE / 'nist_iprpy_reference.json'
    if not f.exists(): return {}
    rows = json.loads(f.read_text())['potentials']
    out = {}
    for r in rows:                     # NIST surfaces are mJ/m^2 (ours J/m^2); SFE = fcc ISF / bcc (110) USF
        r = dict(r, **{k: r[k] / 1000 for k in ('S100', 'S110', 'S111') if r.get(k) is not None})
        r['SFE'] = r.get('ISF') if r.get('ISF') is not None else r.get('USF')
        out[f"{r['family']}_{r['metal']}"] = r
    return out


def ipr_table():
    f = HERE / 'iprpy' / 'ipr_results.json'      # our own iprPy runs where NIST has none (iprpy/run_ipr.sbatch)
    return json.loads(f.read_text()) if f.exists() else {}


def main():
    nist = nist_table(); ipr = ipr_table(); rows, status = [], []
    for pot in TP.POTS:
        od = HERE / 'out' / f"{pot['id']}_{pot['name']}"
        emu = json.loads((od / 'emu.json').read_text()) if (od / 'emu.json').exists() else None
        lmp = json.loads((od / 'lmp.json').read_text()) if (od / 'lmp.json').exists() else None
        if emu is None or lmp is None:
            status.append((pot['name'], 'missing ' + ' '.join(n for n, x in (('emu', emu), ('lmp', lmp)) if x is None))); continue
        e = emu['variants']['family_class']; e2 = emu['variants'].get('lammps_constant', {})
        lam = dict(lmp.get('bulk', {}).get('lammps', {}))
        if 'z_inf' in lmp.get('fault', {}): lam['SFE'] = lmp['fault']['z_inf']
        pub = emu['published']; nv = nist.get(pot['name'], {}); iv = ipr.get(pot['name'], {})
        for k in PROPS:
            ev, lv = e.get(k), lam.get(k)
            pv = pub.get(f'calc_{k}', pub.get(f'rep_{k}'))
            rows.append(dict(potential=pot['name'], family=pot['family'], metal=pot['metal'], property=k, emulator=ev, lammps=lv,
                             fidelity_pct=100 * (ev - lv) / abs(lv) if ev is not None and lv else None,
                             emulator_lammps_constant=e2.get(k),
                             fidelity_lammps_constant_pct=100 * (e2[k] - lv) / abs(lv) if e2.get(k) is not None and lv else None,
                             paper=pv, paper_kind=('calc' if f'calc_{k}' in pub else 'rep') if pv is not None else None,
                             lammps_vs_paper_pct=100 * (lv - pv) / abs(pv) if lv is not None and pv else None,
                             nist=nv.get(NIST_KEY.get(k, k)), lammps_vs_nist_pct=(100 * (lv - nv[NIST_KEY.get(k, k)]) / abs(nv[NIST_KEY.get(k, k)])
                                                                                  if lv is not None and nv.get(NIST_KEY.get(k, k)) else None),
                             ipr=iv.get(k), emulator_vs_ipr_pct=(100 * (ev - iv[k]) / abs(iv[k]) if ev is not None and iv.get(k) else None)))
        nat = lmp.get('native', {})
        status.append((pot['name'], f"native setfl check: {nat.get('same_potential', nat.get('skipped', nat.get('error')))}; "
                                    f"phase margin {lmp.get('phase', {}).get('margin')}; errors "
                                    f"{[k for k in ('native', 'bulk', 'fault', 'phase') if 'error' in lmp.get(k, {})]}"))
    with open(HERE / 'fidelity.csv', 'w', newline='') as fh:
        if rows:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    f = lambda x, n=3: '' if x is None else f'{x:.{n}f}'
    md = ['| Potential | Property | Emulator | LAMMPS | Fidelity % | Paper | LAMMPS vs paper % | NIST | LAMMPS vs NIST % |',
          '|---|---|---|---|---|---|---|---|---|']
    md += [f"| {r['potential']} | {r['property']} | {f(r['emulator'], 4)} | {f(r['lammps'], 4)} | {f(r['fidelity_pct'])} | "
           f"{f(r['paper'], 4)} | {f(r['lammps_vs_paper_pct'], 2)} | {f(r['nist'], 4)} | {f(r['lammps_vs_nist_pct'], 2)} |" for r in rows]
    fid = [abs(r['fidelity_pct']) for r in rows if r['fidelity_pct'] is not None]
    md += ['', f'Fidelity: {len(fid)} property values, median {sorted(fid)[len(fid) // 2] if fid else None}, max {max(fid) if fid else None} %', '']
    md += [f'- {n}: {s}' for n, s in status]
    (HERE / 'fidelity.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md[-len(status) - 2:]))


if __name__ == '__main__':
    main()
