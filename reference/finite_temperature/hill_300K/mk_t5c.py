"""Tier 5 task files: single-crystal Cij at 300 K (decks/in.cijT) for every table, one MPI run (16 ranks, mpi16.sh) per line.
  python3 mk_t5c.py [ngroups=3] -> tasks_t5c_00 .. tasks_t5c_<n-1>.txt ; run dirs t5c/<tag>
Cells: fcc 17^3 (19652 atoms), bcc 21^3 (18522), hcp orthogonal 22 x 13 x 13 (14872)."""
import json, sys, zlib
from pathlib import Path
H = Path(__file__).resolve().parent
LOC = '/home/seth/klkumar_parva/PEUQSE_Runs/temp_dir_results/eam_emulator_family'
CL = '/projects/klkumar_storage/parva/PEUQSE_Runs/temp_dir_results/eam_emulator_family'
cl = lambda p: str(p).replace(LOC, CL)
MASS = dict(Ag=107.868, Al=26.982, Au=196.967, Co=58.933, Cu=63.546, Fe=55.845, Mg=24.305, Mo=95.95, Ni=58.693, Pb=207.2,
            Pd=106.42, Pt=195.084, Ta=180.948, Ti=47.867, W=183.84, Zr=91.224, Cr=51.996)
N = dict(fcc=(17, 17, 17), bcc=(21, 21, 21), hcp=(22, 13, 13))
ng = int(sys.argv[1]) if len(sys.argv) > 1 else 3; man = json.load(open(H / 'manifest.json')); lines = []
for e in man:
    d = H / 't5c' / e['tag']; d.mkdir(parents=True, exist_ok=True); n = N[e['structure']]
    q = e['c_over_a'] if e['structure'] == 'hcp' else 1.0; seed = 10000 + zlib.crc32(f"cijT/{e['metal']}".encode()) % 80000
    lines.append(f"cd {cl(d)} && {cl(H / 'mpi16.sh')} -in {cl(H / 'decks/in.cijT')} -log log.lammps -screen none -var pot {cl(e['setfl'])} "
                 f"-var el {e['metal']} -var m {MASS[e['metal']]} -var lat {e['structure']} -var a {e['a0']:.9f} -var q {q:.9f} "
                 f"-var nx {n[0]} -var ny {n[1]} -var nz {n[2]} -var T 300 -var seed {seed} -var out {cl(d)}")
for g in range(ng):
    (H / f'tasks_t5c_{g:02d}.txt').write_text('\n'.join(lines[g::ng]) + '\n')
print(len(lines), 'tasks in', ng, 'groups')
