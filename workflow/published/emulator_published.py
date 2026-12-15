"""ISF/USF at the PUBLISHED parameters, measured by the production evaluator.

Operator instruction 2026-09-22: "Validate ISFE first (using initial published
parameters)." The published rows are parameters/eam_Zhou.csv (ZW2004 NIST IPR
deck), eam_dawbaskes.csv (DB1984), eam_zhoufostersills.csv (ZFS2018), read
through the frozen source snapshot's boxes._load_csv_centers.

The evaluator is solver_collect (numerical revision gsfe-roundoff-v1-newton30),
exactly what qualification and GPU production use, run with final=True (the
fine grid/layer refinement). Output: emulator_published.json, one row per pair,
with the parameter vector so the LAMMPS check tabulates the same potential.
Local only (workstation, <=4 workers); refuses a login node or a SLURM job.
"""
import json, os, socket, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACK = ROOT / 'campaign' / 'sfe_subspace_20260922'
PAIRS = ['Zhou_Ag','Zhou_Al','Zhou_Au','Zhou_Cu','Zhou_Ni','Zhou_Pb','Zhou_Pd','Zhou_Pt',
         'Zhou_Co','Zhou_Mg','Zhou_Ti','Zhou_Zr','Zhou_Fe','Zhou_Mo','Zhou_Ta','Zhou_W',
         'ZFS_Cr','ZFS_Fe','ZFS_Ni','DawBaskes_Ni','DawBaskes_Pd']
KEEP = ('gamma_isf_explicit', 'gamma_usf_explicit', 'gamma_isf_annni', 'gsfe_final_valid',
        'gsfe_converged', 'gsfe_normal_force_residual', 'phase_margin', 'phase_valid',
        'a0', 'c_over_a', 'E_coh', 'C11', 'C12', 'C44', 'VFE')


def published_vector(inp):
    import boxes
    centres = boxes._load_csv_centers(inp['family'])[inp['metal']]
    missing = [n for n in inp['param_names'] if n not in centres]
    if missing: raise KeyError(f"{inp['family']}/{inp['metal']}: CSV lacks {missing}")
    return [float(centres[n]) for n in inp['param_names']], boxes.FAMILY_CSV[inp['family']]


def one(pair):
    sys.path.insert(0, str(PACK))
    import torch; torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
    import solver_collect as C
    rev = C.verify()
    inp = json.loads((PACK / 'regional_inputs' / pair / 'input.json').read_text())
    vec, csv = published_vector(inp)
    t = time.time()
    r = C.Evaluator(inp, 'cpu').measure(vec, gradient=False, final=True)
    p = r.get('predictions') or {}
    return dict(pair=pair, family=inp['family'], metal=inp['metal'], structure=inp['structure'],
                param_names=inp['param_names'], published_params=vec, csv=str(csv),
                evaluated_params=r.get('params'), finite_numerical=r.get('finite_numerical'),
                phase_valid_record=r.get('phase_valid'), numerical_revision=C.REVISION,
                numerical_revision_sha256=rev, seconds=time.time() - t,
                predictions={k: p.get(k) for k in KEEP}, error=r.get('error'))


def main():
    if os.environ.get('SLURM_JOB_ID') or socket.gethostname().split('.')[0] in (
            'tinkercliffs1', 'tinkercliffs2', 'tinker1', 'falcon1', 'owl1'):
        raise RuntimeError('workstation only')
    pairs = sys.argv[1:] or PAIRS
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for row in ex.map(one, pairs):
            p = row['predictions']
            print(row['pair'], 'ISF', p['gamma_isf_explicit'], 'USF', p['gamma_usf_explicit'],
                  'ANNNI', p['gamma_isf_annni'], 'fine', p['gsfe_final_valid'], 'phase', p['phase_margin'],
                  f"{row['seconds']:.0f}s", flush=True)
            rows.append(row)
    out = HERE / ('emulator_published.json' if not sys.argv[1:] else 'emulator_published_partial.json')
    out.write_text(json.dumps(rows, indent=1, default=float))


if __name__ == '__main__':
    main()
