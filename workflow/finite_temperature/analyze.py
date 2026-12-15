"""Parse stage A/B results into one row per potential with the Trail 4 report's field names.
  python3 analyze.py            -> rows.json (+ cna.json read if present, from cna.py)"""
import json, math, re
from pathlib import Path
import numpy as np
import vr

R = vr.registry(); RUNS = vr.HERE / 'runs'; EV = 16.0217733   # eV/A^2 -> J/m^2
TGT = {}
import csv
for r in csv.DictReader(open(vr.PKG / 'emulator_validation' / 'all_systems_long.csv')):
    TGT.setdefault(r['potential'], {})[r['property']] = float(r['target'])


def lines(f, key):
    if not f.exists(): return []
    return [L.split()[1:] for L in open(f) if L.startswith(key + ' ')]


def pct(v, t): return None if v is None or t is None else (v - t) / abs(t) * 100


def cij_run(D):
    L = D / 'log.lammps'; S = lines(L, 'STR'); up = lines(L, 'UP')
    if len(S) != 12 or not up: return None
    up = float(up[0][0]); C = np.zeros((6, 6)); P = {(int(s[0]), s[1]): np.array(s[2:], float) for s in S}
    for j in range(1, 7): C[:, j - 1] = -(P[(j, 'p')] - P[(j, 'm')]) / (2 * up) / 1e4
    return C, int(lines(L, 'REF')[0][-1])


def main():
    cna = json.load(open(vr.HERE / 'cna.json')) if (vr.HERE / 'cna.json').exists() else {}
    rows = {}
    for n, d in R.items():
        s = d['s']; m0 = json.load(open(RUNS / n / 'm0.json')); rep = d['report']; t = TGT.get(rep, {})
        r = dict(potential=n, report=rep, ver=d['ver'], s=s, a0=m0['a0'], E_coh=-m0['E_coh'], ground_state=m0['ground_state'],
                 dE_fcc_meV=m0['dE_fcc_meV'], dE_bcc_meV=m0['dE_bcc_meV'], dE_hcp_meV=m0['dE_hcp_meV'],
                 bain_min_meV=m0['bain_min_meV'], sh_min_meV=m0['sh_min_meV'],
                 phase_size_spread_meV=max(m0[f'spread_{p}_meV'] for p in ('fcc', 'bcc', 'hcp')))
        r['a0_vs_target_pct'] = pct(m0['a0'], t.get('a0')); r['E_coh_vs_target_pct'] = pct(m0['E_coh'], t.get('E_coh'))
        b = [x for x in m0['bain'] if x['dE_meV'] < -1e-3]; r['bain_below'] = [(x['start'], round(x['coa'], 3), round(x['dE_meV'], 2)) for x in b]
        if s == 'hcp': r['coa'] = m0['coa']; r['coa_vs_target_pct'] = pct(m0['coa'], t.get('c_over_a'))
        # M2
        mm = 'm2f' if (RUNS / n / 'm2f').exists() else 'm2'; r['m2_module'] = mm
        runs = {D.name: cij_run(D) for D in sorted((RUNS / n / mm).glob('*'))}; runs = {k: v for k, v in runs.items() if v}
        if 'size_2' in runs:
            C = runs['size_2'][0]
            def red(C):
                if s == 'hcp': return dict(C11=(C[0, 0] + C[1, 1]) / 2, C12=C[0, 1], C13=(C[0, 2] + C[1, 2]) / 2, C33=C[2, 2], C44=(C[3, 3] + C[4, 4]) / 2, C66=C[5, 5])
                return dict(C11=np.trace(C[:3, :3]) / 3, C12=(C[0, 1] + C[0, 2] + C[1, 2]) / 3, C44=np.trace(C[3:, 3:]) / 3)
            r.update(red(C)); r['Cij_spread_GPa'] = max(abs(red(v[0])[k] - r[k]) for v in runs.values() for k in red(C))
            r['sym_dev_GPa'] = (max(abs(C[0, 0] - C[1, 1]), abs(C[3, 3] - C[4, 4]), abs(C[5, 5] - (C[0, 0] - C[0, 1]) / 2)) if s == 'hcp'
                                else max(np.ptp(np.diag(C)[:3]), np.ptp(np.diag(C)[3:]), np.ptp([C[0, 1], C[0, 2], C[1, 2]])))
            r['born_stable'] = bool(np.all(np.linalg.eigvalsh((C + C.T) / 2) > 0)); r['n_m2_runs'] = len(runs)
            for k in ('C11', 'C12', 'C13', 'C33', 'C44'):
                if k in r: r[k + '_vs_target_pct'] = pct(r[k], t.get(k))
            Sm = np.linalg.inv((C + C.T) / 2); r['_S'] = Sm.tolist()
            if s != 'hcp':
                r['B'] = (r['C11'] + 2 * r['C12']) / 3; r['Cprime'] = (r['C11'] - r['C12']) / 2; r['zener'] = r['C44'] / r['Cprime']
                c11, c12, c44 = r['C11'], r['C12'], r['C44']; dd = (c11 - c12) * (c11 + 2 * c12); s11, s12, s44 = (c11 + c12) / dd, -c12 / dd, 1 / c44
                k = s11 - s12 - s44 / 2; r['EC'] = {'100': 1 / s11, '110': 1 / (s11 - 2 * k * 0.25), '111': 1 / (s11 - 2 * k / 3)}
            else:
                r['EC'] = {'2-1-10': 1 / Sm[0, 0], '01-10': 1 / Sm[1, 1], '0001': 1 / Sm[2, 2]}
        # M3
        V = {}
        for D in (RUNS / n / 'm3').glob('rep*'):
            x = lines(D / 'log.lammps', 'VAC')
            if x: N, pe, e0 = int(x[0][0]), float(x[0][1]), float(x[0][2]); V[N] = pe - (N - 1) * e0
        if V:
            r['Ef_vac'] = V[max(V)]; r['Ef_vac_sites'] = max(V); r['Ef_vac_series_spread_meV'] = (max(V.values()) - min(V.values())) * 1000
            r['Ef_vac_vs_target_pct'] = pct(r['Ef_vac'], t.get('VFE')); r['vac_series'] = V
        # M4
        G = {}
        for D in (RUNS / n / 'm4').glob('*'):
            x = lines(D / 'log.lammps', 'SURF')
            if not x: continue
            N, pe, lx, ly = int(x[0][0]), float(x[0][1]), float(x[0][2]), float(x[0][3])
            bl = lines(D / 'log.lammps', 'BULK'); eb = float(bl[0][0]) if bl else m0['E_coh']
            G[D.name] = (pe - N * eb) / (2 * lx * ly) * EV
        r['surf_all'] = G
        def pick(prefix):
            ks = [k for k in G if k.startswith(prefix)]
            if not ks: return None, None
            thick = max(ks, key=lambda k: (int(k.split('x')[-1]), -int(k.split('_')[-1].split('x')[0])))
            return G[thick], max(G[k] for k in ks) - min(G[k] for k in ks)
        spread = 0
        if s == 'hcp':
            for cell in ('relaxed', 'ideal'):
                g0, s0 = pick(f'{cell}_g0001'); gw, sw = pick(f'{cell}_g10m10_wide'); gn, sn = pick(f'{cell}_g10m10_narrow')
                sfx = '' if cell == 'relaxed' else '_ideal'
                r['g0001' + sfx] = g0; r['g10m10_wide' + sfx] = gw; r['g10m10_narrow' + sfx] = gn
                r['g10m10' + sfx] = None if gw is None else min(gw, gn if gn is not None else gw)
                if cell == 'relaxed': spread = max(x for x in (s0, sw, sn) if x is not None) if g0 is not None else None
            r['g10m10_low_termination'] = 'wide' if r['g10m10_wide'] is not None and r['g10m10_narrow'] is not None and r['g10m10_wide'] <= r['g10m10_narrow'] else 'narrow'
            r['g0001_vs_target_pct'] = pct(r['g0001'], t.get('S0001')); r['g10m10_vs_target_pct'] = pct(r['g10m10'], t.get('S10m10'))
        else:
            for f in ('g100', 'g110', 'g111'):
                g, sp = pick(f); r[f] = g; r[f + '_vs_target_pct'] = pct(g, t.get('S' + f[1:])); spread = max(spread, sp or 0)
            if None not in (r['g100'], r['g110'], r['g111']):
                r['surface_order'] = '<'.join(sorted(('g100', 'g110', 'g111'), key=lambda k: r[k]))
        r['surface_spread_J_m2'] = spread
        # M5
        GS = {}
        for D in (RUNS / n / 'm5').glob('*'):
            x = lines(D / 'log.lammps', 'GSF'); meta = lines(D / 'log.lammps', 'META')
            if len(x) < 25: continue
            u = np.array([float(a[0]) for a in x]); eu = np.array([float(a[1]) for a in x]); er = np.array([float(a[2]) for a in x]); A = float(x[0][3])
            gr = (er - er[0]) / A * EV * 1000; gu = (eu - eu[0]) / A * EV * 1000
            if s != 'bcc':
                i1, i2 = np.argmin(abs(u - 1)), np.argmin(abs(u - 2))
                if gr[i2] < gr[i1]: gr, gu = gr[::-1].copy(), gu[::-1].copy()     # mirror u -> 3 - u
                k = u <= 1 + 1e-9; GS[D.name] = dict(nl=int(meta[0][0]), I2=gr[i1], usf=gr[k].max(), atop=gr[i2], x=u.tolist(), gr=gr.tolist(), gu=gu.tolist())
            else:
                GS[D.name] = dict(nl=int(meta[0][0]), usf=gr.max(), x=u.tolist(), gr=gr.tolist(), gu=gu.tolist())
        if GS:
            big = max(GS, key=lambda k: (GS[k]['nl'], -int(k.split('x')[0]))); g = GS[big]; r['gsfe_curve'] = dict(spec=big, x=g['x'], gr=g['gr'], gu=g['gu'])
            r['gamma_usf'] = g['usf']; r['gsfe_spread'] = max(max(abs(GS[k][q] - g[q]) for k in GS) for q in g if q in ('I2', 'usf', 'atop'))
            if s == 'fcc':
                r['gamma_isf'] = g['I2']; r['gamma_isf_vs_target_pct'] = pct(g['I2'], t.get('SFE')); r['usf_over_isf'] = g['usf'] / g['I2']
                A_at = math.sqrt(3) / 4 * m0['a0'] ** 2; r['gamma_annni'] = 2 * m0['dE_hcp_meV'] / 1000 / A_at * EV * 1000
                r['annni_vs_isf_pct'] = pct(r['gamma_annni'], g['I2'])
            elif s == 'hcp':
                r['gamma_I2'] = g['I2']; r['gamma_atop'] = g['atop']; r['usf_over_I2'] = g['usf'] / g['I2']
                r['gamma_I2_vs_target_pct'] = pct(g['I2'], t.get('SFE'))
                A_at = math.sqrt(3) / 2 * m0['a0'] ** 2; r['gamma_annni'] = 2 * m0['dE_fcc_meV'] / 1000 / A_at * EV * 1000
                r['annni_vs_I2_pct'] = pct(r['gamma_annni'], g['I2'])
            else: r['gamma_usf_vs_target_pct'] = pct(g['usf'], t.get('SFE'))
        # M6
        r['npt'] = {}
        for ph in ('fcc', 'bcc', 'hcp'):
            D = RUNS / n / 'm6b' / ph; x = lines(D / 'log.lammps', 'NPT'); q = lines(D / 'log.lammps', 'QUENCH')
            if not x: continue
            N = int(x[0][0]); lx, ly, lz, VT = map(float, x[0][3:7]); ph0 = m0['phase'][f'{ph}_n1']
            o = dict(T=float(x[0][1]), V0=ph0['V'], VT=VT, aT=lx / 8 if ph != 'hcp' else lx / 8, a0=ph0['a'],
                     coaT=(lz / 8) / (lx / 8) if ph == 'hcp' else None, Eq=float(q[0][0]) if q else None, E0=ph0['E'])
            c = cna.get(n, {}).get(ph)
            if c: o['q'] = c['quench']; o['hot'] = c['hot']; o['qmaj'] = max(c['quench'], key=c['quench'].get)
            r['npt'][ph] = o
        nat = r['npt'].get(s)
        if nat:
            r['a_300K'] = nat['aT']; r['dV_300K_pct'] = (nat['VT'] / nat['V0'] - 1) * 100; r['da_300K_pct'] = (nat['aT'] / nat['a0'] - 1) * 100
            if 'qmaj' in nat: r['native_retained_300K'] = nat['qmaj'] == s
            for ph, o in r['npt'].items():
                if 'qmaj' in o: r[f'cna300_{ph}'] = o['qmaj']
        # M8
        L = RUNS / n / 'm8b' / 'run' / 'log.lammps'; bt = lines(L, 'BULKT'); sl = lines(L, 'SLABT')
        if bt and sl:
            pb = float(bt[0][0]); r['surfT'] = {}
            for x in sl:
                tg, N, pe, A = x[0], int(x[1]), float(x[2]), float(x[3]); r['surfT'][tg] = (pe - N * pb) / (2 * A) * EV
            gT = r['surfT'][max(r['surfT'], key=lambda k: int(k.split('x')[-1]))]; f = {'fcc': 'g111', 'bcc': 'g110', 'hcp': 'g0001'}[s]
            r['gammaE_300K'] = gT; r['gammaE_300K_vs_0K_pct'] = pct(gT, r.get(f))
        # M9
        r['ten'] = {}
        for D in sorted((RUNS / n / 'm9').glob('*')):
            f = D / 'ss.txt'
            if not f.exists(): continue
            A = np.loadtxt(f, comments='#')
            if A.ndim < 2 or len(A) < 8: continue
            e, sg = A[:, 1], A[:, 2]; m = e <= 0.0100001; E = np.polyfit(e[m], sg[m], 1)[0]; ip = int(np.argmax(sg))
            fl = (e >= 0.2) & (e <= 0.3); ax = D.name
            o = dict(E_GPa=E, peak_GPa=float(sg[ip]), strain_at_peak=float(e[ip]), flow_GPa=float(sg[fl].mean()) if fl.any() else None,
                     e=e.tolist(), s=sg.tolist(), done=bool(e[-1] > 0.29))
            ec = r.get('EC', {}).get(ax)
            if ec: o['EC'] = ec; o['E_vs_Cij_pct'] = pct(E, ec)
            r['ten'][ax] = o
        r['_target'] = t
        rows[n] = r
    json.dump(rows, open(vr.HERE / 'rows.json', 'w'), indent=0, default=float)
    return rows


if __name__ == '__main__':
    rows = main()
    for n, r in rows.items():
        print(n, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in
                  ('a0', 'C11', 'C12', 'C44', 'C13', 'C33', 'Ef_vac', 'g111', 'g100', 'g110', 'g0001', 'g10m10', 'gamma_isf', 'gamma_I2', 'gamma_usf', 'annni_vs_isf_pct')})
