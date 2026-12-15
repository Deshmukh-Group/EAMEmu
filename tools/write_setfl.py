"""Write an eam/alloy (setfl) table from a parameter file: 14-parameter Zhou, 15-parameter split-lamda Zhou,
20-parameter full-form Zhou, and 28-parameter Zhou-Foster-Sills rows.

The shipped tables were written by this code (code/emu_to_setfl.py, Nr = Nrho = 10000). code/zhou_split_lamda.py
adds the 15th Zhou parameter, lamda_rho, which cuts off the electron density f(r) while lamda cuts off the pair
attraction. A 14-parameter Zhou file (no lamda_rho) is written with lamda_rho = lamda, the original Zhou form.
code/zhou_full_form.py adds five more (beta_rho, rhos_r, rhon_r, rho0_r, q3; see that file) for 20-parameter rows
(Zhou Co from 2026-10-06). ZFS rows are tabulated from all 28 values as listed, so a free Xdens (not equal to beta)
and free splice points s1, s2 pass through unchanged (ZFS Cr from 2026-10-06).

usage:
  python tools/write_setfl.py parameters/cdhm_ZJW_Ti.params.json cdhm_ZJW_Ti.eam.alloy
  python tools/write_setfl.py parameters/cdhm_ZJW_Ti.params.json Ti_test.eam.alloy --set lamda_rho=0.95 --set fe=1.9
needs: Python >= 3.10, numpy, torch (CPU is enough)

Without --set, the numeric table (line 4 onward) equals the shipped cdhm_{ZJW,ZFS}_<metal>.eam.alloy to a relative 1e-9;
tools/regenerate_setfl.py checks that for every shipped potential.
"""
import argparse, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'code'))
sys.path.insert(0, str(HERE.parent / 'emulators'))
import torch
import emu_to_setfl as ETS
import zhou_full_form  # 20-entry full-form rows; applies the split-lamda patch too; 14/15-entry rows are unchanged
zhou_full_form.patch(ETS._Z)


def write(params_json, out, overrides=()):
    p = json.loads(Path(params_json).read_text())
    vals = dict(p['parameters'])
    for k, v in overrides:
        if k not in vals: raise SystemExit(f'{k} is not a parameter of {params_json}: {list(vals)}')
        vals[k] = v
    vec = torch.tensor([[vals[n] for n in p['param_order']]], dtype=torch.float64)
    ETS.write_setfl(ETS.prepare(p['family'], p['metal'], vec), str(out))
    return p


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('params_json'); ap.add_argument('out')
    ap.add_argument('--set', action='append', default=[], metavar='NAME=VALUE', help='override one parameter (repeatable)')
    a = ap.parse_args()
    ov = [(s.split('=', 1)[0], float(s.split('=', 1)[1])) for s in a.set]
    p = write(a.params_json, a.out, ov)
    print(f"wrote {a.out}: {p['family']} {p['metal']} ({p['structure']}), {len(p['param_order'])} parameters"
          + (f"; overrides {dict(ov)}" if ov else ''))
    print(f"LAMMPS: pair_style eam/alloy ; pair_coeff * * {Path(a.out).name} {p['metal']}")
