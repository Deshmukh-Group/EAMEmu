#!/usr/bin/env python3
"""Emulator batch-size series on one A100 (2026-11-23, run_gpu_series.sbatch): copy of perf1core/perf_gpu.py, same timed call.

Per Refit1 potential, on one GPU, the md_validate protocol: two DR.evaluate calls (8- and 16-layer 17-point relaxed GSFE;
SFE = 2 g(16) - g(8)) on a batch of B copies of the row; for Zhou hcp the relaxed-cell surfaces (hcp_cell_surf, CPU numpy,
per row) are timed separately because they do not run on the GPU.
  cold   first B = 1 call (CUDA context, kernel compilation)
  B = 1  median of 3 calls (single-candidate latency)
  B = GPU_BATCH (default 2,4,8,16,32,64; GPU_BATCH_MAX default 64): each run twice, the second timed; stops at
  out-of-memory or when one call exceeds GPU_CALL_CAP_S (default 1200). GPU_CHUNK_FALLBACK=1 as in perf_gpu.py (only
  acts on chunks above 64).
Fidelity: row 0 against the stored CPU emulator values in ../perf1core/out/<S>/perf_result.json (read only).

usage: python emu_gpu_series.py <S> [<S> ...]       (cluster only; run_gpu_series.sbatch). Writes emu/<S>.json
       (a failed system writes emu/<S>.error.json; exit code 1 if any system failed)
"""
import json, os, socket, statistics, sys, time
from pathlib import Path
import numpy as np

if not os.environ.get('SLURM_JOB_ID'):
    raise SystemExit('cluster only: submit run_gpu_series.sbatch')
HERE = Path(__file__).resolve().parent; SP = HERE.parent; CAMP = SP.parent; ROOT = CAMP.parent
PKG = ROOT / 'final_potentials_20260927'; EVS = PKG / 'emulator_validation' / 'scripts'
OUT = HERE / 'emu'; OUT.mkdir(parents=True, exist_ok=True)
BMAX = int(os.environ.get('GPU_BATCH_MAX', '64'))   # user 2026-10-20: never above 64; 2026-10-23: 256 asked
BATCH = [int(b) for b in os.environ.get('GPU_BATCH', '2,4,8,16,32,64').split(',') if int(b) <= BMAX]
FALLBACK = os.environ.get('GPU_CHUNK_FALLBACK') == '1'
CAP = float(os.environ.get('GPU_CALL_CAP_S', '1200'))

import torch
torch.set_default_dtype(torch.float64)
dev = torch.device('cuda'); assert torch.cuda.is_available()
sys.path[:0] = [str(SP), str(CAMP), str(ROOT / 'emulators')]
import driver as DR
import hcp_cij_objective as HC
HC.patch(DR)
import hcp_cell_surf as CS
FULL = 'q3' in DR._Z.CrEAM_Bulk.PARAM_NAMES          # CO_FF_SITE=1 applied the 20-parameter form at start-up
_zfs_patched = False


def run_system(S):
    global _zfs_patched
    pj = (PKG / 'ZFS' / 'parameters' if S.startswith('ZFS') else PKG / 'parameters') / f'{S}.params.json'
    p = json.loads(pj.read_text()); fam, metal, struct = p['family'], p['metal'], p['structure']
    row = np.array([p['parameters'][n] for n in p['param_order']], dtype=np.float64)
    if fam == 'Zhou':
        assert row.size in (14, 20) and (row.size == 14 or FULL), f'{S}: 20-column row needs CO_FF_SITE=1'
    if fam == 'ZFS' and p['parameters']['Xdens'] != p['parameters']['beta'] and not _zfs_patched:
        sys.path.insert(0, str(EVS))
        import zfs_ext, eam_common, eam_emulator_ZhouFosterSills as _ZM
        zfs_ext.patch(eam_common, xdens=True); zfs_ext.patch_surf(_ZM); _zfs_patched = True
    inp = json.loads((SP.parent / 'claude_region_screen_20260922' / 'inputs_sfe_lit' / f'{fam}_{metal}' / 'input.json').read_text())
    obs = inp['observable']
    if fam == 'Zhou' and row.size == 14 and FULL:
        # the 14-column rows run in the 20-name form with the six extras at their neutral values (= the 14-parameter form)
        neutral = dict(lamda_rho=p['parameters']['lamda'], beta_rho=p['parameters']['beta'], rhos_r=1.0, rhon_r=0.85, rho0_r=1.15, q3=1.0)
        names = list(DR._Z.CrEAM_Bulk.PARAM_NAMES); vals = dict(p['parameters'], **neutral)
        row = np.array([vals[n] for n in names], dtype=np.float64)
    inst = DR.build_emulator(fam, metal, struct).to(dev)
    tb = DR.TargetBundle(fam, metal, gsfe_guard=False, fault_fit=False, gsfe_relax_layers=8,
                         gsfe_final_relax_layers=8, gsfe_check_convergence=False)
    tb16 = DR.TargetBundle(fam, metal, gsfe_guard=False, fault_fit=False, gsfe_relax_layers=16,
                           gsfe_final_relax_layers=16, gsfe_check_convergence=False)

    def call(B, chunk=None):
        chunk = chunk or B; t8 = t16 = 0.0; E = None; a0s, cas, sfes = [], [], []
        for s0 in range(0, B, chunk):                       # sequential chunks (chunk = B: one batch)
            n = min(chunk, B - s0)
            R = torch.tensor(np.tile(row, (n, 1)), device=dev)
            torch.cuda.synchronize(); t = time.perf_counter()
            _, _, _, P = DR.evaluate(R, inst, fam, tb, 'newton', False, gsfe_points_override=17)
            torch.cuda.synchronize(); t8 += time.perf_counter() - t; t = time.perf_counter()
            _, _, _, P16 = DR.evaluate(R, inst, fam, tb16, 'newton', False, gsfe_points_override=17)
            torch.cuda.synchronize(); t16 += time.perf_counter() - t
            if E is None:
                E = {k: float(v.detach().reshape(-1)[0]) for k, v in P.items() if torch.is_tensor(v) and v.numel() >= 1 and v.dim() <= 1 and v.numel() == n}
                E['SFE'] = 2 * float(P16[obs].reshape(-1)[0]) - float(P[obs].reshape(-1)[0])
            a0s.append(P['a0'].detach().reshape(-1).cpu().numpy())
            if fam == 'Zhou' and struct == 'hcp': cas.append(P['c_over_a'].detach().reshape(-1).cpu().numpy())
            # evaluate() swallows a failed diagnostic fault (e.g. out of memory inside the GSFE call) and returns NaN:
            # count the finite SFE rows so a fast-but-failed batch cannot pass as a timing
            sfes.append((2 * P16[obs] - P[obs]).detach().reshape(-1).cpu().numpy())
            del P, P16, R
        a0, sfe = np.concatenate(a0s), np.concatenate(sfes)
        tcs = 0.0
        if fam == 'Zhou' and struct == 'hcp':
            pr = dict(zip(DR._Z.CrEAM_Bulk.PARAM_NAMES, map(float, row)))
            ca = np.concatenate(cas)
            t = time.perf_counter()
            for i in range(B):
                a = CS.relaxed_a(pr, float(a0[i]), float(ca[i])); cs = CS.surfaces(pr, a, a * float(ca[i]))
                if i == 0: E['S0001'], E['S10m10'], E['a0'] = cs['S0001'], cs['S10m10'], a
            tcs = time.perf_counter() - t
        spread = float(np.ptp(a0))
        return dict(B=B, chunk=chunk, eval8_s=t8, eval16_s=t16, cpu_surf_s=tcs, total_s=t8 + t16 + tcs,
                    per_cand_s=(t8 + t16 + tcs) / B, per_cand_gpu_only_s=(t8 + t16) / B, a0_spread=spread,
                    sfe_row0=float(sfe[0]), sfe_finite=int(np.isfinite(sfe).sum()),
                    sfe_spread=float(np.ptp(sfe)) if np.isfinite(sfe).all() else None,
                    peak_mem_GB=torch.cuda.max_memory_allocated() / 1e9), E

    res = dict(potential=S, structure=struct, n_params=int(row.size), gpu=torch.cuda.get_device_name(0), host=socket.gethostname(),
               torch=torch.__version__, torch_cuda=torch.version.cuda, slurm_job_id=os.environ.get('SLURM_JOB_ID'),
               settings=dict(EAM_SURF_NEWTON=os.environ.get('EAM_SURF_NEWTON'), EAM_TARGET_SET=os.environ.get('EAM_TARGET_SET'),
                             gsfe_points=17, relax_layers=[8, 16], batches=BATCH, cap_s=CAP))
    log = lambda *a: print('[gpu]', S, *a, flush=True)
    dump = lambda: (OUT / f'{S}.json').write_text(json.dumps(res, indent=1, default=float))
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter(); c0, E0 = call(1); res['cold_s'] = time.perf_counter() - t; log(f"cold {res['cold_s']:.2f} s")
    lat = [call(1)[0] for _ in range(3)]; res['b1'] = lat; res['latency_s'] = statistics.median(x['total_s'] for x in lat)
    log(f"B=1 {res['latency_s']:.2f} s"); dump()
    # same-code fidelity against the CPU emulator run
    cpu = json.loads((SP / 'perf1core' / 'out' / S / 'perf_result.json').read_text())['terms']
    fid = {k: 100 * (E0[k] - v['emulator']) / abs(v['emulator']) for k, v in cpu.items() if k in E0 and v['emulator']}
    res['gpu_vs_cpu_pct'] = fid; res['gpu_vs_cpu_max_abs_pct'] = max(abs(x) for x in fid.values()) if fid else None
    log(f"GPU vs CPU emulator max |diff| {res['gpu_vs_cpu_max_abs_pct']} % over {len(fid)} terms"); dump()
    res['batches'] = []
    for B in BATCH:
        chunk = B
        while True:
            try:
                torch.cuda.reset_peak_memory_stats(); call(B, chunk)
                r, _ = call(B, chunk)
                r['valid'] = r['sfe_finite'] == B and abs(r['sfe_row0'] - E0['SFE']) <= 1e-6 * abs(E0['SFE'])
                log(f"B={B} (chunk {chunk}) {r['per_cand_s'] * 1e3:.1f} ms/candidate (GPU part {r['per_cand_gpu_only_s'] * 1e3:.1f} ms), "
                    f"call {r['total_s']:.1f} s, peak {r['peak_mem_GB']:.1f} GB, SFE finite {r['sfe_finite']}/{B}"
                    f"{'' if r['valid'] else ' INVALID (fault failed or differs from B=1)'}")
            except torch.cuda.OutOfMemoryError:
                r = dict(B=B, chunk=chunk, oom=True, valid=False); log(f'B={B} (chunk {chunk}) out of memory')
            res['batches'].append(r); torch.cuda.empty_cache(); dump()
            if not r['valid'] and FALLBACK and chunk > 64: chunk //= 2; log(f'B={B}: retrying in chunks of {chunk}'); continue
            break
        if not r['valid']: break
        if r['total_s'] > CAP: log(f'call above {CAP:.0f} s: stopping'); break
    del inst; torch.cuda.empty_cache(); dump()


failed = 0
for S in sys.argv[1:]:
    try: run_system(S)
    except Exception as e:
        failed += 1
        print('[gpu]', S, 'ERROR', repr(e)[:400], flush=True)
        (OUT / f'{S}.error.json').write_text(json.dumps(dict(potential=S, error=repr(e)[:1000])))
print('[gpu] done', flush=True)
sys.exit(1 if failed else 0)
