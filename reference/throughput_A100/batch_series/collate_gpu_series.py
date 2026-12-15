#!/usr/bin/env python3
"""Collate the A100 batch-size series (2026-11-24): LAMMPS (lmp_gpu_series.py) and EAMEmu (emu_gpu_series.py) per system and
size N, against the stored October values. Local, standard library only; works on a partial set and lists what is missing.

Inputs (under records/, whatever is present):
  array/lmp/<S>.json, array/emu/<S>.json      array jobs (N = 1, 2, 4, 8, 16, 32, 64)
  single/lmp/<S>.json, single/emu/<S>.json    single one-day job (N = 1, 4, 16, 64), compared only
  b512/emu/<S>.json                           EAMEmu batch 512
  stored/b256_summary.csv                     N = 256, both codes (October)
  stored/gpu_summary.csv, stored/kk64_summary.csv   October A100 values, compared only
Outputs (out/): series_per_system.csv, series_medians.csv, series_crossover.csv, series_table.md, series_checks.md

usage: python collate_gpu_series.py
"""
import csv, json, statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
REC = HERE / 'records'; OUT = HERE / 'out'
ALL19 = ('ZFS_Cr ZFS_Fe ZFS_Ni Zhou_Ag Zhou_Al Zhou_Au Zhou_Co Zhou_Cu Zhou_Fe Zhou_Mg Zhou_Mo Zhou_Ni Zhou_Pb Zhou_Pd '
         'Zhou_Pt Zhou_Ta Zhou_Ti Zhou_W Zhou_Zr').split()
NS = [1, 2, 4, 8, 16, 32, 64, 256, 512]
ARRAY_NS = [1, 2, 4, 8, 16, 32, 64]
SINGLE_NS = [1, 4, 16, 64]


def load(p):
    try: return json.loads(p.read_text())
    except (OSError, ValueError): return None


def read_csv(p):
    if not p.exists(): return {}
    with open(p, newline='') as f: return {r['potential']: r for r in csv.DictReader(f)}


def fnum(x):
    try: return float(x) if x not in (None, '') else None
    except ValueError: return None


def g3(x): return '' if x is None else f'{x:.3g}'


def ratio(a, b): return a / b if a is not None and b not in (None, 0) else None


def lmp_at(rec, N):
    """(per_cand_s if ok else None, variant dict or None)."""
    v = (rec or {}).get('variants', {}).get(f'gpu{N}x1')
    if not v: return None, None
    return (v.get('per_cand_s') if v.get('ok') else None), v


def emu_at(rec, N):
    """(entry dict or None): N = 1 -> latency_s; else the batch with B = N (last valid one, else last)."""
    if not rec: return None
    if N == 1:
        if rec.get('latency_s') is None: return None
        return dict(per_cand_s=rec['latency_s'], chunk=1, peak_mem_GB=None, valid=True, b1=rec.get('b1'))
    bs = [b for b in rec.get('batches', []) if b.get('B') == N]
    if not bs: return None
    ok = [b for b in bs if b.get('valid')]
    return (ok or bs)[-1]


def main():
    OUT.mkdir(exist_ok=True)
    A_l = {S: load(REC / 'array' / 'lmp' / f'{S}.json') for S in ALL19}
    A_e = {S: load(REC / 'array' / 'emu' / f'{S}.json') for S in ALL19}
    S_l = {S: load(REC / 'single' / 'lmp' / f'{S}.json') for S in ALL19}
    S_e = {S: load(REC / 'single' / 'emu' / f'{S}.json') for S in ALL19}
    B5 = {S: load(REC / 'b512' / 'emu' / f'{S}.json') for S in ALL19}
    b256 = read_csv(REC / 'stored' / 'b256_summary.csv')
    gsum = read_csv(REC / 'stored' / 'gpu_summary.csv')
    kk64 = read_csv(REC / 'stored' / 'kk64_summary.csv')
    issues = []                                        # (a) missing / not ok / invalid

    rows = []
    for S in ALL19:
        if A_l[S] is None: issues.append(f'{S}: no array LAMMPS record')
        if A_e[S] is None: issues.append(f'{S}: no array EAMEmu record')
        for N in NS:
            r = dict(system=S, N=N, lmp_source='', lmp_s=None, lmp_n_repeats=None, lmp_min_s=None, lmp_max_s=None,
                     emu_source='', emu_s=None, emu_chunk=None, emu_peak_GB=None, emu_valid=None, emu_is_single_batch=None,
                     ratio=None)
            if N in ARRAY_NS:
                if A_l[S] is not None:
                    t, v = lmp_at(A_l[S], N)
                    if v is None: issues.append(f'{S} N={N}: LAMMPS variant missing')
                    else:
                        reps = [x.get('per_cand_s') for x in v.get('repeats', []) if x.get('per_cand_s') is not None]
                        r.update(lmp_source='array', lmp_n_repeats=len(v.get('repeats', [])),
                                 lmp_min_s=min(reps) if reps else None, lmp_max_s=max(reps) if reps else None)
                        if t is None: issues.append(f'{S} N={N}: LAMMPS not ok ({v.get("not_run") or v.get("error") or "rc " + str([x.get("rcs") for x in v.get("repeats", [])])})')
                        r['lmp_s'] = t
                if A_e[S] is not None:
                    e = emu_at(A_e[S], N)
                    if e is None: issues.append(f'{S} N={N}: EAMEmu batch missing')
                    else:
                        r.update(emu_source='array', emu_chunk=e.get('chunk'), emu_peak_GB=e.get('peak_mem_GB'), emu_valid=e.get('valid'))
                        if e.get('oom'): issues.append(f'{S} N={N}: EAMEmu out of memory (chunk {e.get("chunk")})')
                        elif not e.get('valid'): issues.append(f'{S} N={N}: EAMEmu invalid (sfe_finite {e.get("sfe_finite")}, per_cand_s {e.get("per_cand_s")})')
                        else: r['emu_s'] = e.get('per_cand_s')
            elif N == 256:
                b = b256.get(S)
                if b is None: issues.append(f'{S} N=256: not in stored b256_summary.csv')
                else:
                    r.update(lmp_source='stored', lmp_s=fnum(b.get('lmp_s')), emu_source='stored', emu_s=fnum(b.get('emu_s')),
                             emu_chunk=int(fnum(b['chunk'])) if fnum(b.get('chunk')) is not None else None, emu_peak_GB=fnum(b.get('peak_GB')))
                    if fnum(b.get('lmp_failed_workers')):
                        issues.append(f'{S} N=256: stored lmp_failed_workers = {b["lmp_failed_workers"]} '
                                      '(stored LAMMPS value kept and included in the medians)')
            elif N == 512 and B5[S] is not None:
                e = emu_at(B5[S], 512)
                if e is None: issues.append(f'{S} N=512: b512 record has no B=512 batch')
                else:
                    r.update(emu_source='b512', emu_chunk=e.get('chunk'), emu_peak_GB=e.get('peak_mem_GB'), emu_valid=e.get('valid'))
                    if e.get('oom'): issues.append(f'{S} N=512: EAMEmu out of memory (chunk {e.get("chunk")})')
                    elif not e.get('valid'): issues.append(f'{S} N=512: EAMEmu invalid (sfe_finite {e.get("sfe_finite")})')
                    else: r['emu_s'] = e.get('per_cand_s')
            if r['emu_s'] is not None and r['emu_chunk'] is not None:
                r['emu_is_single_batch'] = int(r['emu_chunk'] >= N)
            elif r['emu_s'] is not None:
                r['emu_is_single_batch'] = 1
            r['ratio'] = ratio(r['lmp_s'], r['emu_s'])
            rows.append(r)

    cols = list(rows[0].keys())
    with open(OUT / 'series_per_system.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows: w.writerow({k: ('' if v is None else v) for k, v in r.items()})

    at = {(r['system'], r['N']): r for r in rows}
    use = lambda r: r['emu_s'] is not None and r['emu_is_single_batch'] == 1   # emu value counted at this N

    # medians per N
    med = []
    stat = lambda xs: (statistics.median(xs), min(xs), max(xs)) if xs else (None, None, None)
    # one population per row; N = 256 twice: the systems with a single stored batch of 256 (all three columns over those
    # systems), and all 19 with the EAMEmu value as stored (9 as two chunks of 128)
    pops = []
    for N in NS:
        if N == 256:
            pops.append((N, '256 (stored, single batch of 256)', 'stored_single_batch', True))
            pops.append((N, '256 (stored, all 19, 9 as two chunks of 128)', 'stored_all', False))
        else:
            pops.append((N, str(N), 'b512' if N == 512 else 'array', None))
    single_n = {N: sum(1 for S in ALL19 if N in SINGLE_NS and ((S_l[S] is not None and lmp_at(S_l[S], N)[1] is not None)
                                                               or emu_at(S_e[S], N) is not None)) for N in NS}
    for N, label, pop, single in pops:
        rs = [at[(S, N)] for S in ALL19]
        if single is True: rs = [r for r in rs if use(r)]
        euse = (lambda r: r['emu_s'] is not None) if single is False else use
        L = [r['lmp_s'] for r in rs if r['lmp_s'] is not None]
        E = [r['emu_s'] for r in rs if euse(r)]
        R = [r['ratio'] for r in rs if r['ratio'] is not None and euse(r)]
        m = dict(N=N, population=pop, label=label, n_both=len(R), n_lmp=len(L), n_emu=len(E))
        for k, xs in (('lmp_s', L), ('emu_s', E), ('ratio', R)):
            m[f'{k}_median'], m[f'{k}_min'], m[f'{k}_max'] = stat(xs)
        m['n_emu_faster'] = sum(x > 1 for x in R) if R else None
        med.append(m)
    with open(OUT / 'series_medians.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(med[0].keys())); w.writeheader()
        for m in med: w.writerow({k: ('' if v is None else v) for k, v in m.items()})

    # crossover
    cross = {}
    for S in ALL19:
        cross[S] = next((N for N in NS if at[(S, N)]['ratio'] is not None and use(at[(S, N)]) and at[(S, N)]['ratio'] > 1), None)
    med_cross = next((m['N'] for m in med if m['population'] != 'stored_all' and m['ratio_median'] is not None
                      and m['ratio_median'] > 1), None)
    with open(OUT / 'series_crossover.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['system', 'crossover_N'])
        for S in ALL19: w.writerow([S, '' if cross[S] is None else cross[S]])
        w.writerow(['median_ratio', '' if med_cross is None else med_cross])

    # readable table
    def cell(S, N, code):
        r = at[(S, N)]; x = r[f'{code}_s']
        if x is None: return ''
        mark = ('*' if r[f'{code}_source'] == 'stored' else '') + ('c' if code == 'emu' and r['emu_is_single_batch'] == 0 else '')
        if code == 'lmp' and r['lmp_source'] == 'stored' and fnum(b256.get(S, {}).get('lmp_failed_workers')): mark += 'f'
        return g3(x) + mark
    LN, EN = [1, 8, 64], [1, 2, 4, 8, 16, 32, 64, 256, 512]
    md = ['# A100 batch-size series: time per evaluation (s)', '',
          '`*` stored October value (b256_summary.csv); `c` run as chunks smaller than N (not a single-batch timing, '
          'left out of medians and crossover). Empty: missing, not ok or invalid (see series_checks.md).', '',
          '`f` one of the stored LAMMPS workers failed (value kept, included in the medians).', '',
          '| system | ' + ' | '.join(f'LMP {N}' for N in LN) + ' | ' + ' | '.join(f'Emu {N}' for N in EN) + ' | crossover N |',
          '|' + '---|' * (2 + len(LN) + len(EN))]
    for S in ALL19:
        md.append(f'| {S} | ' + ' | '.join(cell(S, N, 'lmp') for N in LN) + ' | ' + ' | '.join(cell(S, N, 'emu') for N in EN)
                  + f" | {'' if cross[S] is None else cross[S]} |")
    md += ['', '## Medians over systems', '',
           '| N | n both | LMP median (min-max) | Emu median (min-max) | ratio LMP/Emu median (min-max) | Emu faster |', '|---|---|---|---|---|---|']
    for m in med:
        f3 = lambda k: '' if m[f'{k}_median'] is None else f"{g3(m[f'{k}_median'])} ({g3(m[f'{k}_min'])}-{g3(m[f'{k}_max'])})"
        md.append(f"| {m['label']} | {m['n_both']} | {f3('lmp_s')} | {f3('emu_s')} | {f3('ratio')} | "
                  f"{'' if m['n_emu_faster'] is None else m['n_emu_faster']} |")
    md += ['', f"Smallest N with median ratio > 1: {med_cross if med_cross is not None else 'none'}", '']
    (OUT / 'series_table.md').write_text('\n'.join(md))

    # checks
    ck = ['# A100 batch-size series: checks', '', '## (a) missing, not ok or invalid', '']
    ck += [f'- {x}' for x in issues] or ['- none']
    ck += ['', '## (b) LAMMPS repeat spread (N = 1, 2, 4: max/min > 1.3) and N = 1 against N = 16 (> 1.5)', '',
           '| system | N | min | median | max | max/min |', '|---|---|---|---|---|---|']
    nb = 0
    for S in ALL19:
        for N in (1, 2, 4):
            r = at[(S, N)]
            if r['lmp_min_s'] and r['lmp_max_s'] / r['lmp_min_s'] > 1.3:
                reps = [x['per_cand_s'] for x in lmp_at(A_l[S], N)[1]['repeats'] if x.get('per_cand_s') is not None]
                ck.append(f"| {S} | {N} | {g3(min(reps))} | {g3(statistics.median(reps))} | {g3(max(reps))} | {g3(max(reps) / min(reps))} |"); nb += 1
    if not nb: ck.append('| none | | | | | |')
    ck += ['', '| system | lmp_s N=1 | lmp_s N=16 | ratio |', '|---|---|---|---|']
    nb = 0
    for S in ALL19:
        a, b = at[(S, 1)]['lmp_s'], at[(S, 16)]['lmp_s']
        if a is not None and b and a > 1.5 * b: ck.append(f'| {S} | {g3(a)} | {g3(b)} | {g3(a / b)} |'); nb += 1
    if not nb: ck.append('| none | | | |')
    ck += ['', '## (c) new / stored (October): EAMEmu at 1, 16, 64 vs gpu_summary.csv; LAMMPS at 64 vs kk64_summary.csv', '',
           '(kk64_summary.csv holds values rounded to 0.01 s)', '',
           '| system | Emu 1 | Emu 16 | Emu 64 | LMP 64 |', '|---|---|---|---|---|']
    for S in ALL19:
        gs, kk = gsum.get(S, {}), kk64.get(S, {})
        e = lambda N, k: g3(ratio(at[(S, N)]['emu_s'], fnum(gs.get(k))))
        ck.append(f"| {S} | {e(1, 'a100_latency_s')} | {e(16, 'a100_b16_s')} | {e(64, 'a100_b64_s')} | "
                  f"{g3(ratio(at[(S, 64)]['lmp_s'], fnum(kk.get('lmp_kk_a100_64proc_s'))))} |")
    ck += ['', '## (d) array / single job (N = 1, 4, 16, 64)', '']
    sd = [S for S in ALL19 if S_l[S] is not None or S_e[S] is not None]
    if not sd: ck.append('- no single-job records yet')
    else:
        ck += ['| system | ' + ' | '.join(f'LMP {N}' for N in SINGLE_NS) + ' | ' + ' | '.join(f'Emu {N}' for N in SINGLE_NS) + ' |',
               '|' + '---|' * (1 + 2 * len(SINGLE_NS))]
        for S in sd:
            lc = [g3(ratio(at[(S, N)]['lmp_s'], lmp_at(S_l[S], N)[0])) for N in SINGLE_NS]
            ec = []
            for N in SINGLE_NS:
                e = emu_at(S_e[S], N)
                ec.append(g3(ratio(at[(S, N)]['emu_s'], e.get('per_cand_s') if e and e.get('valid') else None)))
            ck.append(f'| {S} | ' + ' | '.join(lc) + ' | ' + ' | '.join(ec) + ' |')
    ck += ['', '## (e) LAMMPS output check against the stored kk64_gpu64x1 tree, and EAMEmu GPU vs stored CPU', '',
           'The four first-started systems (ZFS_Cr, ZFS_Fe, ZFS_Ni, Zhou_Mg) ran with an earlier version of the output check '
           'whose lines_max_rel is set by tokens that are zero or noise in the reference (gamma_rigid=0, force_residual), so '
           'that column is not informative for them; force_residual_max is the largest residual printed in the result '
           'lines, not a difference.', '',
           '(older check of the first-started systems lacks lines_max_abs_small and force_residual_max: shown empty)', '',
           '| system | variant | workers | dat_files | dat_max_rel | result_lines | lines_max_rel | lines_max_abs_small | force_residual_max | missing | extra_lines |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    for S in ALL19:
        for name, v in ((A_l[S] or {}).get('variants') or {}).items():
            c = v.get('check')
            if c is None: ck.append(f'| {S} | {name} | no check | | | | | | | | |'); continue
            if c.get('reference_missing') or c.get('error'):
                ck.append(f"| {S} | {name} | {'reference missing' if c.get('reference_missing') else 'check error'} | | | | | | | | |"); continue
            gv = lambda k: '' if c.get(k) is None else (g3(c[k]) if isinstance(c[k], float) else str(c[k]))
            ck.append(f"| {S} | {name} | {gv('workers_checked')} | {gv('dat_files')} | {gv('dat_max_rel')} | {gv('result_lines')} | "
                      f"{gv('lines_max_rel')} | {gv('lines_max_abs_small')} | {gv('force_residual_max')} | {gv('missing')} | {gv('extra_lines')} |")
    ck += ['', '| system | gpu_vs_cpu_max_abs_pct (array) |', '|---|---|']
    for S in ALL19:
        ck.append(f"| {S} | {'' if A_e[S] is None else g3(A_e[S].get('gpu_vs_cpu_max_abs_pct'))} |")
    ck += ['', '## (f) EAMEmu time per evaluation larger at N than at the previous N (array records, N = 1 to 64)', '',
           '| system | previous N | s at previous N | N | s at N | ratio |', '|---|---|---|---|---|---|']
    nb = 0
    for S in ALL19:
        for N0, N in zip(ARRAY_NS, ARRAY_NS[1:]):
            a, b = at[(S, N0)], at[(S, N)]
            if use(a) and use(b) and b['emu_s'] > a['emu_s']:
                ck.append(f"| {S} | {N0} | {g3(a['emu_s'])} | {N} | {g3(b['emu_s'])} | {g3(b['emu_s'] / a['emu_s'])} |"); nb += 1
    if not nb: ck.append('| none | | | | | |')
    (OUT / 'series_checks.md').write_text('\n'.join(ck) + '\n')

    # stdout summary
    full_l = [S for S in ALL19 if all(at[(S, N)]['lmp_s'] is not None for N in ARRAY_NS)]
    full_e = [S for S in ALL19 if all(use(at[(S, N)]) for N in ARRAY_NS)]
    print(f'systems complete (N = 1..64): LAMMPS {len(full_l)}/19, EAMEmu {len(full_e)}/19, both {len(set(full_l) & set(full_e))}/19')
    print(f'b512 records: {sum(B5[S] is not None for S in ALL19)}; single-job records: {len(sd)}; issues listed: {len(issues)}')
    for m in med:
        print(f"{m['label']:<46} n_both {m['n_both']:>2}  lmp median {g3(m['lmp_s_median']):>6}  "
              f"emu median {g3(m['emu_s_median']):>6}  ratio median {g3(m['ratio_median']):>6}  "
              f"emu faster {'' if m['n_emu_faster'] is None else m['n_emu_faster']:>2}  single-job records: {single_n[m['N']]}")
    print(f'smallest N with median ratio > 1: {med_cross}; outputs in {OUT}')


if __name__ == '__main__':
    main()
