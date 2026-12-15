"""AD-vs-FD derivative audit (fix-list item 1). CPU, float64, read-only on the mirrored campaign code.

For one released set (final_potentials_20260927) it computes, with the same driver patches and settings as
refresh_sensitivity.py (EAM_SURF_NEWTON=30,4,14; 8/16-layer GSFE, 17 points; VFE on 8-layer bundle):
  * AD scaled sensitivities S_kj = |theta_j| dP_k/dtheta_j / |P_k*| for every property (bulk, elastic, surfaces via the
    differentiable forward; VFE and SFE via the envelope construction, SFE = 2 g16 - g8);
  * compares them with the stored central-FD Jacobian (fine step 0.0005) in sensitivity_<tag>.json;
  * for ZFS Fe/Ni (Xdens == beta, Eq. 5) also: the beta column with Xdens tied (Eq. 5) and held (free-Xdens patch),
    by AD and by central FD of VFE/SFE (steps 0.001, 0.0005), to diagnose the envelope-vs-FD beta exceptions.
usage: python audit_ad.py <tag> [--beta-fd]   -> out/<tag>.json
"""
import os, sys, json, time, gc
from pathlib import Path
import numpy as np, torch

ROOT = Path(r'Y:/PEUQSE_Runs/temp_dir_results/eam_emulator_family')
SENS = ROOT / 'JCTC_Paper' / 'section_3_2_data'
OUT = Path(__file__).resolve().parent / 'out'; OUT.mkdir(exist_ok=True)
SP = ROOT / 'campaign/sharedpool_20260923'
os.environ['EAM_SURF_NEWTON'] = '30,4,14'; os.environ['EAM_TARGET_SET'] = 'franken_v3'
sys.path[:0] = [str(SP), str(SP.parent), str(ROOT / 'emulators')]
torch.set_default_dtype(torch.float64); torch.set_num_threads(int(os.environ.get('AUDIT_THREADS', '2')))
import driver as DR
import zhou_split_lamda, hcp_cij_objective, hcp_vfe_relax, zfs_free_splice
zhou_split_lamda.patch(DR); hcp_cij_objective.patch(DR); hcp_vfe_relax.patch(DR); zfs_free_splice.patch(DR._COMMON)
import zhou_freeform, hcp_a0_fix
zhou_freeform.patch(DR); hcp_a0_fix.patch(DR)
sys.path.insert(0, str(ROOT / '01_Final/final_potentials_20260927/emulator_validation/scripts'))
import zfs_ext
zfs_ext.patch(DR._COMMON, xdens=True); zfs_ext.patch_surf()

tag = sys.argv[1]; beta_fd = '--beta-fd' in sys.argv
fam, metal = tag.split('_')
folder = 'ZFS/parameters' if fam == 'ZFS' else 'parameters'
p = json.loads((ROOT / '01_Final' / 'final_potentials_20260927' / folder / f'{tag}.params.json').read_text())
names, st = p['param_order'], p['structure']
v = np.array([p['parameters'][n] for n in names], dtype=float)
sd = json.loads((SENS / f'sensitivity_{tag}.json').read_text())
ind, targets = sd['param_names'], sd['targets']
tied_default = fam == 'ZFS' and p['parameters']['Xdens'] == p['parameters']['beta']
inst = DR.build_emulator(fam, metal, st)
obs = 'gamma_usf_explicit' if st == 'bcc' else 'gamma_isf_explicit'


def project(x, tie):
    if fam != 'ZFS':
        return x
    q = DR._COMMON.zfs_continuous_parameters(inst._unpack(x), metal)
    if tie:
        q['Xdens'] = q['beta']
    return torch.stack([q[n] for n in names], 1)


def bundle(layers, vfe):
    b = DR.TargetBundle(fam, metal, phase_guard=False, structural_targets=False, gsfe_guard=False, fault_fit=False,
                        gsfe_relax_layers=layers, gsfe_final_relax_layers=layers, gsfe_check_convergence=False)
    b.score_vfe = vfe
    return b


def scaled(g, k):
    return {n: float(g[names.index(n)] * abs(v[names.index(n)]) / abs(targets[k])) for n in ind}


def ad(tie):
    t0 = time.time(); res, base, diag = {}, {}, {}
    x = torch.tensor(v[None, :], requires_grad=True)
    _, _, _, pr = DR.evaluate(project(x, tie), inst, fam, bundle(8, True), 'newton', st != 'hcp', gsfe_points_override=17)
    diag['pred_keys'] = sorted(pr.keys())
    for k in targets:
        if k == 'SFE' or k not in pr:
            continue
        t = pr[k]
        g = torch.autograd.grad(t.sum(), x, retain_graph=True, allow_unused=True)[0]
        g = np.zeros(len(names)) if g is None else g.detach().numpy()[0]
        res[k] = scaled(g, k); base[k] = float(t.detach()[0])
    for kk in pr:
        if any(s in kk.lower() for s in ('force', 'resid', 'max_f', 'grad')):
            try:
                diag[kk] = float(torch.as_tensor(pr[kk]).detach().reshape(-1)[0])
            except Exception:
                pass
    e8 = pr[obs]; g8 = torch.autograd.grad(e8.sum(), x)[0].detach().numpy()[0]; v8 = float(e8.detach()[0])
    del pr, e8, x; gc.collect()
    x = torch.tensor(v[None, :], requires_grad=True)
    _, _, _, p16 = DR.evaluate(project(x, tie), inst, fam, bundle(16, False), 'newton', st != 'hcp', gsfe_points_override=17)
    e16 = p16[obs]; g16 = torch.autograd.grad(e16.sum(), x)[0].detach().numpy()[0]; v16 = float(e16.detach()[0])
    res['SFE'] = scaled(2 * g16 - g8, 'SFE'); base['SFE'] = 2 * v16 - v8
    del p16, e16, x; gc.collect()
    return res, base, diag, time.time() - t0


def defect_fd(axis, tie, steps=(0.001, 0.0005)):
    j = names.index(axis); out = {}
    for h in steps:
        vals = []
        for s in (1, -1):
            z = v.copy(); z[j] += s * h * abs(v[j])
            with torch.no_grad():
                pass
            x = project(torch.tensor(z[None, :]), tie)
            _, _, _, p8 = DR.evaluate(x, inst, fam, bundle(8, True), 'newton', st != 'hcp', gsfe_points_override=17)
            _, _, _, p16 = DR.evaluate(x, inst, fam, bundle(16, False), 'newton', st != 'hcp', gsfe_points_override=17)
            vals.append(dict(VFE=float(p8['VFE'].detach()[0]), SFE=float((2 * p16[obs] - p8[obs]).detach()[0])))
            del p8, p16, x; gc.collect()
        out[str(h)] = {k: (vals[0][k] - vals[1][k]) / (2 * h * abs(targets[k])) for k in ('VFE', 'SFE')}
        out[str(h) + '_raw'] = vals
    return out


def fd_bulk(tie, steps=(0.001, 0.0005)):
    """Same-code central FD for every non-defect property (core bundle, VFE off), as refresh_sensitivity.cheap()."""
    core = bundle(8, False)
    rows = []
    for h in steps:
        for n in ind:
            for s in (1, -1):
                z = v.copy(); z[names.index(n)] += s * h * abs(v[names.index(n)]); rows.append(z)
    vals = []
    for i in range(0, len(rows), 8):
        x = project(torch.tensor(np.array(rows[i:i + 8])), tie)
        _, _, _, pr = DR.evaluate(x, inst, fam, core, 'newton', st != 'hcp')
        ks = [k for k in targets if k not in ('VFE', 'SFE') and k in pr]
        vv = {k: pr[k].detach().numpy() for k in ks}
        vals.extend({k: float(vv[k][j]) for k in ks} for j in range(x.shape[0]))
        del x, pr; gc.collect()
    out = []
    for hi, h in enumerate(steps):
        d = {}
        for ni, n in enumerate(ind):
            o = hi * 2 * len(ind) + 2 * ni
            for k in vals[o]:
                d.setdefault(k, {})[n] = (vals[o][k] - vals[o + 1][k]) / (2 * h * abs(targets[k]))
        out.append(d)
    return out


def cmp(adres, fdj):
    rows = []
    for k, d in adres.items():
        if k not in fdj:
            continue
        for n, a in d.items():
            f = fdj[k].get(n)
            if f is None or not np.isfinite(f):
                continue
            rows.append(dict(property=k, parameter=n, ad=a, fd=f, abs_diff=abs(a - f),
                             scaled_diff=abs(a - f) / max(1.0, abs(f)), rel_diff=abs(a - f) / max(1e-12, abs(f))))
    return rows



def defect_fd_all(tie, steps=(0.001, 0.0005), chunk=8):
    """Same-code central FD of VFE and SFE for every independent input, full relaxation at each perturbed vector."""
    rows = []
    for h in steps:
        for n in ind:
            for sg in (1, -1):
                z = v.copy(); z[names.index(n)] += sg * h * abs(v[names.index(n)]); rows.append(z)
    vals = []
    for i in range(0, len(rows), chunk):
        x = project(torch.tensor(np.array(rows[i:i + chunk])), tie)
        _, _, _, p8 = DR.evaluate(x, inst, fam, bundle(8, True), 'newton', st != 'hcp', gsfe_points_override=17)
        _, _, _, p16 = DR.evaluate(x, inst, fam, bundle(16, False), 'newton', st != 'hcp', gsfe_points_override=17)
        vf = p8['VFE'].detach().numpy(); sf = (2 * p16[obs] - p8[obs]).detach().numpy()
        vals.extend(dict(VFE=float(vf[j]), SFE=float(sf[j])) for j in range(x.shape[0]))
        print('  defect FD chunk', i // chunk + 1, '/', (len(rows) + chunk - 1) // chunk, flush=True)
        del x, p8, p16; gc.collect()
    out = []
    for hi, h in enumerate(steps):
        d = {}
        for ni, n in enumerate(ind):
            o = hi * 2 * len(ind) + 2 * ni
            for k in ('VFE', 'SFE'):
                d.setdefault(k, {})[n] = (vals[o][k] - vals[o + 1][k]) / (2 * h * abs(targets[k]))
        out.append(d)
    return out


record = dict(tag=tag, structure=st, n_inputs=len(ind), xdens_tied_in_release=tied_default)
res, base, diag, sec = ad(tied_default)
record.update(ad=res, ad_base=base, stored_base=sd['base'], diag=diag, ad_seconds=sec,
              comparison=cmp(res, sd['jacobian']), comparison_coarse=cmp(res, sd['jacobian_coarse']))
print(tag, 'AD done', round(sec, 1), 's', flush=True)
if st != 'hcp' and '--no-ownfd' not in sys.argv:
    t0 = time.time()
    fdc, fdf = fd_bulk(tied_default)
    adnd = {k: d for k, d in res.items() if k not in ('VFE', 'SFE')}
    record.update(own_fd_fine=fdf, own_fd_coarse=fdc, own_fd_seconds=time.time() - t0,
                  comparison_ownfd=cmp(adnd, fdf), step_check_ownfd=cmp(fdc, fdf))
    w = sorted(record['comparison_ownfd'], key=lambda r: -r['scaled_diff'])[:6]
    print('own-FD compared', len(record['comparison_ownfd']), 'n>0.05', sum(r['scaled_diff'] > .05 for r in record['comparison_ownfd']),
          'max', round(w[0]['scaled_diff'], 5) if w else None, flush=True)
    for r in w:
        print('  ownFD %-6s %-10s AD %+.6f FD %+.6f scaled %.5f' % (r['property'], r['parameter'], r['ad'], r['fd'], r['scaled_diff']))
if '--defect-fd' in sys.argv:
    t0 = time.time()
    dc, dfine = defect_fd_all(tied_default)
    addef = {k: d for k, d in res.items() if k in ('VFE', 'SFE')}
    record.update(defect_fd_fine=dfine, defect_fd_coarse=dc, defect_fd_seconds=time.time() - t0,
                  comparison_defectfd=cmp(addef, dfine), step_check_defectfd=cmp(dc, dfine))
    w = sorted(record['comparison_defectfd'], key=lambda r: -r['scaled_diff'])[:6]
    print('defect-FD compared', len(record['comparison_defectfd']), 'max', round(w[0]['scaled_diff'], 5) if w else None, flush=True)
    for r in w:
        print('  defFD %-6s %-10s AD %+.6f FD %+.6f scaled %.5f' % (r['property'], r['parameter'], r['ad'], r['fd'], r['scaled_diff']))
if fam == 'ZFS' and tied_default:
    res_free, _, _, sec2 = ad(False)
    record['ad_beta_xdens_held'] = {k: res_free[k]['beta'] for k in res_free}
    record['ad_beta_xdens_tied'] = {k: res[k]['beta'] for k in res}
    record['stored_fd_beta'] = {k: sd['jacobian'][k]['beta'] for k in sd['jacobian']}
    if beta_fd:
        record['defect_fd_beta_tied'] = defect_fd('beta', True)
        record['defect_fd_beta_held'] = defect_fd('beta', False)
(OUT / f"{tag}{os.environ.get('AUDIT_SUFFIX', '')}.json").write_text(json.dumps(record, indent=1, default=float))
worst = sorted(record['comparison'], key=lambda r: -r['scaled_diff'])[:8]
print('n compared', len(record['comparison']), 'n scaled_diff>0.05', sum(r['scaled_diff'] > .05 for r in record['comparison']))
for r in worst:
    print('  %-6s %-10s AD %+.5f FD %+.5f scaled %.4f' % (r['property'], r['parameter'], r['ad'], r['fd'], r['scaled_diff']))
print('DONE', tag, flush=True)
