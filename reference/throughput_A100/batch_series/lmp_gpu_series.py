#!/usr/bin/env python3
"""LAMMPS batch-size series on one A100 (2026-11-23, run_gpu_series.sbatch): copy of perf1core/replay_a100.py, same timing.

Same work as replay_a100.py's GPU variants: ../perf1core/replay/<S>/batch_matched_B1.in (read only) with the ftol8 phase
decks (minimize 0 1e-8), Kokkos-CUDA module build (-k on g 1 -sf kk), all decks in one lmp process per worker (non-split).
Each concurrent process gets its own copy of the working tree on node-local scratch ($TMPDIR); the trees are built before
the timer starts and removed after each variant's check, the scratch folder at the end.
The wrapper's module environment is captured once outside every timed interval, and each process starts the Kokkos binary
directly with that environment.
Variants (A100_VARIANTS, default gpu1x1,gpu2x1,gpu4x1,gpu8x1,gpu16x1,gpu32x1,gpu64x1 = gpu<processes>x<candidates each>):
seconds per candidate = wall time from the first launch to the last process end / candidates. A variant with at most 4
processes runs LMP_REPEATS_SMALL times (default 3, fresh trees each time; per_cand_s = median), larger ones once.
A variant that is not ok (any return code not 0, or a timeout at A100_VARIANT_CAP_S) stops the series.
Check (not a gate): every worker tree of the last repeat against the stored kk64_gpu64x1/w00 tree (*.dat files; the
PHASE/GSFE/RESULT/HCPRELAX lines of each *.log in order, GSFE key=value floats included).

usage: python lmp_gpu_series.py <S>     (cluster only; run_gpu_series.sbatch sets LMP_KK). Writes lmp/<S>.json
"""
import json, os, re, shutil, socket, statistics, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np

if not os.environ.get('SLURM_JOB_ID'):
    raise SystemExit('cluster only: submit run_gpu_series.sbatch')
S = sys.argv[1]
HERE = Path(__file__).resolve().parent; SP = HERE.parent
SRC = SP / 'perf1core' / 'replay' / S; MD0 = SRC / 'md'                     # read only
REF = SP / 'perf1core' / 'replay_a100' / S / 'kk64_gpu64x1' / 'w00' / 'md'   # read only
OUT = HERE / 'lmp'; OUT.mkdir(parents=True, exist_ok=True)
LMP_KK = os.environ['LMP_KK']
KK = ['-k', 'on', 'g', '1', '-sf', 'kk', '-pk', 'kokkos', 'newton', 'on', 'neigh', 'half']
CAP = float(os.environ.get('A100_VARIANT_CAP_S', '2400'))
REPEATS_SMALL = int(os.environ.get('LMP_REPEATS_SMALL', '3'))
body = [l for l in (SRC / 'batch_matched_B1.in').read_text().splitlines() if not l.startswith('#')]
VARIANTS = [v for v in os.environ.get('A100_VARIANTS', 'gpu1x1,gpu2x1,gpu4x1,gpu8x1,gpu16x1,gpu32x1,gpu64x1').replace('+', ',').split(',') if v]
PHASE_MIN = 'minimize 0 1e-8 20000 100000'                      # 'ftol8'
PHASE_OLD = 'minimize 0 1e-12 20000 100000'
gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
res = dict(potential=S, lmp_kk=LMP_KK, lmp_kk_text=Path(LMP_KK).read_text(), phase_minimize=PHASE_MIN, cap_s=CAP,
           repeats_small=REPEATS_SMALL, variants_requested=VARIANTS, reference=str(REF),
           env=dict(host=socket.gethostname(), gpu=gpu, affinity_n=len(os.sched_getaffinity(0)),
                    slurm_cpus=os.environ.get('SLURM_CPUS_PER_TASK'), slurm_job_id=os.environ.get('SLURM_JOB_ID')),
           variants={})
log = lambda *a: print('[a100lmp]', S, *a, flush=True)
dump = lambda: (OUT / f'{S}.json').write_text(json.dumps(res, indent=1, default=float))


def tree(w):
    """Working copy for one process: outputs stripped, phase relaxations with PHASE_MIN."""
    if w.exists(): shutil.rmtree(w)
    shutil.copytree(MD0, w / 'md')
    for f in (w / 'md').rglob('*'):
        if f.is_file() and (f.suffix in ('.dat', '.log', '.lammps') or f.name.startswith('log.')): f.unlink()
    for f in (w / 'md' / 'phase').glob('*.in'):
        f.write_text(f.read_text().replace(PHASE_OLD, PHASE_MIN))
    ph = {f.name: f.read_text() for f in (w / 'md' / 'phase').glob('*.in')}
    bad = [n for n, t in ph.items() if PHASE_MIN not in t or PHASE_OLD in t]
    assert ph and not bad, f'{w}: phase decks not ftol8: {bad[:5]}'
    # nothing may be written into the stored tree: no copied deck may name it
    bad = [str(f) for f in (w / 'md').rglob('*.in') if str(MD0) in f.read_text()]
    assert not bad, f'decks name the stored tree {MD0}: {bad[:3]}'


def script(w, B):
    txt = '\n'.join(body)
    assert str(MD0) in txt, f'{MD0} not in batch_matched_B1.in'
    txt = txt.replace(str(MD0), str(w / 'md'))
    p = w / f'batch_B{B}.in'; p.write_text('\n'.join([txt] * B) + '\n'); return p


def launch(binary, extra, w, B):
    p = script(w, B)
    return subprocess.Popen([binary, *extra, '-in', str(p), '-log', str(w / 'main.log'), '-screen', 'none'], cwd=w, env=ENV,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def variant(name, binary, extra, nproc, B):
    n = nproc * B; reps = REPEATS_SMALL if nproc <= 4 else 1; runs = []
    r = dict(nproc=nproc, B=B, candidates=n, n_repeats=reps, repeats=runs)
    res['variants'][name] = r
    for k in range(reps):
        ws = [WORK / name / f'w{j:02d}' for j in range(nproc)]   # tree() replaces an existing tree: fresh each repeat
        for w in ws: tree(w)
        t = time.perf_counter(); procs = [launch(binary, extra, w, B) for w in ws]
        rcs, tails = [], []
        for pr in procs:
            try:
                out, _ = pr.communicate(timeout=max(1.0, CAP - (time.perf_counter() - t))); rcs.append(pr.returncode)
            except subprocess.TimeoutExpired:
                pr.kill(); out, _ = pr.communicate(); rcs.append('timeout')
            tails.append((out or '')[-3000:])
        dt = time.perf_counter() - t
        runs.append(dict(wall_s=dt, per_cand_s=dt / n, rcs=rcs, ok=all(rc == 0 for rc in rcs),
                         tail=None if all(rc == 0 for rc in rcs) else tails[0]))
        log(f"{name} repeat {k}: {n} candidates in {dt:.1f} s = {dt / n:.2f} s/candidate, rc {set(map(str, rcs))}"); dump()
        if not runs[-1]['ok']: break
    r['ok'] = len(runs) == reps and all(x['ok'] for x in runs)
    r['wall_s'] = statistics.median(x['wall_s'] for x in runs)
    r['per_cand_s'] = statistics.median(x['per_cand_s'] for x in runs)
    dump(); log(f"{name}: per candidate {r['per_cand_s']:.2f} s (median of {len(runs)}), ok {r['ok']}"); return ws


def nums(f):
    out = []
    for tok in f.read_text().split():
        try: out.append(float(tok))
        except ValueError: pass
    return np.array(out)


def line_nums(l):
    out = []
    for tok in l.split()[1:]:
        try: out.append(float(tok))
        except ValueError: pass
    return np.array(out)


def kv_nums(l):
    out = {}
    for tok in l.split():
        k, eq, v = tok.partition('=')
        if eq:
            try: out[k] = float(v)
            except ValueError: pass
    return out


def kept(f):
    keep = re.compile(r'^(PHASE|GSFE|RESULT|HCPRELAX)')
    return [l for l in f.read_text().splitlines() if keep.match(l)]


def rel(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(a), 1e-12))) if a.size else 0.0


SMALL = 1e-6                                                    # |reference| below this: absolute difference


def put(st, fn, k, key, a, b):
    """One compared number: force_residual alone; |ref| >= SMALL relative, else absolute; keep the worst item of each class."""
    if key == 'force_residual':
        st['fr'] = b if st['fr'] is None else max(st['fr'], b); return
    m, w = ('rel', 'rel_w') if abs(a) >= SMALL else ('abs', 'abs_w')
    d = abs(a - b) / abs(a) if m == 'rel' else abs(a - b)
    if d != d: d = float('inf')
    if st[w] is None or d > st[m]: st[m] = d; st[w] = dict(file=fn, kept_line=k, key=key, ref=a, new=b)


def check(md_ref, md_new):
    """New vs stored reference: same files, same printed result lines (k-th kept line vs k-th kept line), max relative difference."""
    worst, nfile, nlines, miss, extra, ex = 0.0, 0, 0, 0, 0, []
    st = dict(rel=0.0, rel_w=None, abs=0.0, abs_w=None, fr=None); kept_new = {}
    bad = lambda fn, k, key, note: st.update(rel=float('inf'), rel_w=dict(file=fn, kept_line=k, key=key, ref=None, new=None, note=note))
    for f in sorted(md_ref.rglob('*.dat')):
        g = md_new / f.relative_to(md_ref)
        if not g.exists(): worst = float('inf'); miss += 1; ex.append(str(f.relative_to(md_ref))); continue
        a, b = nums(f), nums(g); nfile += 1
        if a.shape != b.shape: worst = float('inf'); continue
        worst = max(worst, rel(a, b))
    for f in sorted(md_ref.rglob('*.log')):
        if f.name == 'main.log': continue
        fn = str(f.relative_to(md_ref)); g = md_new / f.relative_to(md_ref); la = kept(f); nlines += len(la)
        if not g.exists():
            miss += 1; ex.append(fn)
            if la: bad(fn, None, None, 'log file missing')
            continue
        lb = kept(g); extra += max(0, len(lb) - len(la)); kept_new[fn] = lb
        for k, l in enumerate(la):
            if k >= len(lb): miss += 1; ex.append(f'{fn} kept line {k}'); bad(fn, k, None, 'kept line missing'); continue
            if l.startswith('GSFE'):                            # GSFE: key=value floats
                p, q = kv_nums(l), kv_nums(lb[k])
                for key, v in p.items():
                    if key not in q: miss += 1; ex.append(f'{fn} kept line {k} {key}='); bad(fn, k, key, 'key missing'); continue
                    put(st, fn, k, key, v, q[key])
            else:                                               # PHASE/RESULT/HCPRELAX: pure numeric tokens
                x, y = line_nums(l), line_nums(lb[k])
                if x.shape != y.shape: bad(fn, k, None, f'{x.size} vs {y.size} numbers'); continue
                for i in range(x.size): put(st, fn, k, i, float(x[i]), float(y[i]))
    return dict(dat_files=nfile, dat_max_rel=worst, result_lines=nlines, lines_max_rel=st['rel'], lines_worst=st['rel_w'],
                lines_max_abs_small=st['abs'], small_worst=st['abs_w'], force_residual_max=st['fr'], missing=miss,
                missing_examples=ex[:5], extra_lines=extra, kept_lines=kept_new)


def check_variant(name, ws):
    if not REF.is_dir():
        res['variants'][name]['check'] = dict(reference=str(REF), reference_missing=True); dump()
        log(f'{name} check: no reference tree {REF}'); return
    cs = [check(REF, w / 'md') for w in ws]
    wr = max(cs, key=lambda x: x['lines_max_rel']); wa = max(cs, key=lambda x: x['lines_max_abs_small'])
    fr = [x['force_residual_max'] for x in cs if x['force_residual_max'] is not None]
    c = dict(workers_checked=len(cs), dat_files=max(x['dat_files'] for x in cs), dat_max_rel=max(x['dat_max_rel'] for x in cs),
             result_lines=max(x['result_lines'] for x in cs), lines_max_rel=wr['lines_max_rel'], lines_worst=wr['lines_worst'],
             lines_max_abs_small=wa['lines_max_abs_small'], small_worst=wa['small_worst'], force_residual_max=max(fr) if fr else None,
             missing=max(x['missing'] for x in cs), missing_examples=next((x['missing_examples'] for x in cs if x['missing']), []),
             extra_lines=max(x['extra_lines'] for x in cs), kept_lines_w00=cs[0]['kept_lines'])
    res['variants'][name]['check'] = c; dump()
    log(f"{name} check vs {REF}: {c['workers_checked']} workers, {c['dat_files']} .dat files max rel {c['dat_max_rel']:.2e}; "
        f"{c['result_lines']} result lines max rel {c['lines_max_rel']:.2e}, max abs (|ref| < {SMALL:g}) "
        f"{c['lines_max_abs_small']:.2e}; missing {c['missing']}")


def snapshot(d):
    return {str(f.relative_to(d)): (f.stat().st_size, f.stat().st_mtime_ns) for f in d.rglob('*') if f.is_file()}


# module environment of the wrapper, captured once outside every timed interval; processes start the real binary directly
wl = res['lmp_kk_text'].splitlines()
setup = [l for l in wl[1:] if not l.startswith('exec ')]
REAL = next(l.split()[1] for l in wl if l.startswith('exec '))
cap = subprocess.run(['bash', '-c', '\n'.join(setup) + '\nenv -0\n'], capture_output=True)
ENV = dict(kv.split('=', 1) for kv in cap.stdout.decode(errors='replace').split('\0') if '=' in kv)
res['lmp_real'] = REAL; res['loaded_modules'] = ENV.get('LOADEDMODULES', '')
if 'lammps' not in res['loaded_modules'].lower() or not (os.path.isfile(REAL) and os.access(REAL, os.X_OK)):
    dump(); print(f'[a100lmp] {S} module environment not usable: LOADEDMODULES={res["loaded_modules"]!r}, binary {REAL!r}', flush=True)
    sys.exit(3)
hl = subprocess.run([REAL, '-h'], env=ENV, capture_output=True, text=True, timeout=300).stdout.splitlines()
res['lmp_version'] = [l.strip() for l in hl[:10] if re.search(r'Simulator|[Vv]ersion|\d{1,2} \w{3} \d{4}', l)] or \
                     [l.strip() for l in hl if l.strip()][:2]
res['kokkos_api'] = next((l.strip() for l in hl if re.search('KOKKOS package API', l, re.I)), None)
log(f"{gpu}; {res['lmp_version']}; {res['kokkos_api']}; variants {VARIANTS}")
for v in VARIANTS:
    assert re.fullmatch(r'gpu(\d+)x(\d+)', v), v

WORK = Path(tempfile.mkdtemp(prefix=f'lmpgpu_{S}_', dir=os.environ.get('TMPDIR') or '/tmp'))
failed = False
try:
    res['workdir'] = str(WORK)
    res['workdir_fs'] = subprocess.run(['stat', '-f', '-c', '%T', str(WORK)], capture_output=True, text=True).stdout.strip()
    log(f"workdir {WORK} ({res['workdir_fs']})"); dump()
    snap0 = snapshot(SRC)
    for v in VARIANTS:
        if failed:
            res['variants'][v] = dict(not_run='an earlier variant failed'); dump(); continue
        m = re.fullmatch(r'gpu(\d+)x(\d+)', v)
        try:
            ws = variant(v, REAL, KK, int(m[1]), int(m[2]))
        except Exception as e:
            ws = None; res['variants'].setdefault(v, {}).update(ok=False, error=repr(e)[:1000]); dump(); log(f'{v} ERROR {repr(e)[:400]}')
        if ws is not None:
            try: check_variant(v, ws)                            # not a gate: a failed check is recorded, timing stands
            except Exception as e: res['variants'][v]['check'] = dict(error=repr(e)[:1000]); dump(); log(f'{v} check ERROR {repr(e)[:400]}')
        shutil.rmtree(WORK / v, ignore_errors=True)
        if not res['variants'][v].get('ok'): failed = True; log(f'{v} not ok: series stopped')
    res['stored_src_unchanged'] = snapshot(SRC) == snap0
    if not res['stored_src_unchanged']: log(f'WARNING: files under {SRC} changed during the series')
    dump()
finally:
    shutil.rmtree(WORK, ignore_errors=True)
log('done')
sys.exit(1 if failed else 0)
