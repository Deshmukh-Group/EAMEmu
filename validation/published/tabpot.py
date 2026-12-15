"""Published potentials of the six families not yet checked for surface, vacancy and fault fidelity (user 2026-10-23:
"setup simulations for the validation of the fidelity compared to the published surface energies, vacancy energies,
etc for the other families that were not done"). Zhou-Wadley 2004, ZFS 2018 and Daw-Baskes 1984 were done on
2026-09-29 (validation/published_current_20260929; wiki "Published Surfaces Agree Under the Current Harness").

POTS lists 20 published potentials. Each one is used three ways:
  setfl    write_setfl(): the potential as one LAMMPS eam/alloy file, so the existing cubic decks (pair_style
           eam/alloy, POT.eam.alloy) run it unchanged. setfl and single-element eam/fs files are copied with the
           element line set to the symbol; funcfl files are converted with r*phi = 27.2*0.529*Z^2 on the file's own
           grid, as LAMMPS pair_eam.cpp file2array does (line 722); Johnson-Oh (analytic) is tabulated from the
           emulator's own phi, f and F. The LAMMPS job checks the converted file against the native pair_style.
  emulator model(): the family's own emulator class (frozen emulators/ files, read only). Its phi(r), rho(r) and
           F(rho) drive the shared eam_common geometry (relaxed slabs, relaxed vacancy, GSFE line).
  published  published(): the paper's own values from parameters/eam_<family>.csv (rep_* = fit targets, calc_* =
           paper-calculated) and the VFE values in wiki "VFE vs NIST and Experiment".
"""
import csv, math, os, shutil
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EMU = ROOT / 'emulators'
PAR = ROOT / 'parameters' / 'published'
TAB = PAR / 'eam_fs_tables'
LAMMPS_FUNCFL = 27.2 * 0.529          # LAMMPS pair_eam.cpp funcfl z2r constant (the FBD86 emulator uses 14.39965)


def _rows(name):
    with open(PAR / name) as fh:
        return list(csv.DictReader(fh))


def _jo():
    return {r['element']: r for r in _rows('eam_johnson.csv')}


POTS = ([dict(family='Mishin', metal='Cu', structure='fcc', fmt='setfl', file='Cu01.eam.alloy', csv='eam_mishin.csv')]
        + [dict(family='Wadley', metal=m, structure='fcc', fmt='setfl', file=f'{m}_zhou.eam.alloy', csv='eam_wadley.csv')
           for m in ('Cu', 'Al')]
        + [dict(family='FoilesBaskesDaw', metal=m, structure='fcc', fmt='funcfl', file=f'{m}_u3.eam', csv='eam_foileshoyt.csv')
           for m in ('Cu', 'Ag', 'Au', 'Ni', 'Pd', 'Pt')]
        + [dict(family='Mendelev', metal='Fe', structure='bcc', fmt='fs', file='Fe_mm.eam.fs', csv='eam_mendelev.csv'),
           dict(family='Ackland', metal='Mo', structure='bcc', fmt='fs', file='Ackland_Thetford_1987_Mo.eam.fs',
                csv='eam_ackland.csv')]
        + [dict(family='JohnsonOh', metal=m, structure='bcc', fmt='analytic', file=None, csv='eam_johnson.csv')
           for m in ('Li', 'Na', 'K', 'V', 'Nb', 'Ta', 'Mo', 'W', 'Fe')])
for i, p in enumerate(POTS):
    p['id'] = i; p['name'] = f"{p['family']}_{p['metal']}"

# Published VFE (eV) not in the CSVs: wiki "VFE vs NIST and Experiment" (each read at the primary source there).
VFE_PUB = {'FoilesBaskesDaw_Cu': (1.28, 'FBD86 Table II calculated'), 'FoilesBaskesDaw_Ag': (0.97, 'FBD86 Table II calculated'),
           'FoilesBaskesDaw_Au': (1.03, 'FBD86 Table II calculated'), 'FoilesBaskesDaw_Ni': (1.63, 'FBD86 Table II calculated'),
           'FoilesBaskesDaw_Pd': (1.44, 'FBD86 Table II calculated'), 'FoilesBaskesDaw_Pt': (1.68, 'FBD86 Table II calculated'),
           'Mishin_Cu': (1.272, 'Mishin 2001 Table IV EAM1 (relaxed)'),
           'Mendelev_Fe': (1.73, 'Malerba 2010 Table 2 for Mendelev 2003 (unrelaxed fit value)')}


def _import(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(f'_tab_{name}', EMU / f'{name}.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


class Model:
    """phi(r), rho(r), F(rho) of one published potential through its family's emulator class, plus r_cut."""

    def __init__(self, pot, setfl_backbone=None):
        torch.set_default_dtype(torch.float64)
        self.pot, fam, m = pot, pot['family'], pot['metal']
        self.structure = pot['structure']
        if setfl_backbone is not None:                 # any setfl through the Mishin (eam/alloy) spline class
            self.inst = _import('eam_emulator_Mishin').MishinEAM(str(setfl_backbone), structure_override=self.structure)
        elif fam == 'Mishin':
            self.inst = _import('eam_emulator_Mishin').MishinEAM(str(TAB / pot['file']), structure_override='fcc')
        elif fam == 'Wadley':
            self.inst = _import('eam_emulator_Wadley').WadleyEAM(m, structure_override='fcc')
        elif fam == 'FoilesBaskesDaw':
            self.inst = _import('eam_emulator_FoilesHoyt').FoilesHoytEAM(str(TAB / pot['file']), structure_override='fcc')
        elif fam == 'Mendelev':
            self.inst = _import('eam_emulator_Mendelev').MendelevEAM(str(TAB / pot['file']))
        elif fam == 'Ackland':
            self.inst = _import('eam_emulator_Ackland').AcklandEAM(str(TAB / pot['file']), structure_override='bcc')
        elif fam == 'JohnsonOh':
            J = _import('eam_emulator_Johnson'); r = _jo()[m]
            self.inst = J.JohnsonEAM('bcc', mass_amu=float(r['rep_mass_amu']))
            self.p = self.inst._unpack(torch.tensor([[float(r[n]) for n in J.PARAM_NAMES]]))
            rs, rc = self.inst._cut_radii(self.p); self.r_cut = float(rc)
        else:
            raise ValueError(fam)
        if fam != 'JohnsonOh' or setfl_backbone is not None:
            self.r_cut = float(self.inst.r_cut)
        self.analytic = fam == 'JohnsonOh' and setfl_backbone is None
        assert self.inst.structure == self.structure, (self.inst.structure, self.structure)
        self.mass = float(self.inst.mass_amu)

    def phi(self, r):
        return self.inst._phi(r, self.p) if self.analytic else self.inst._phi(r)

    def rho(self, r):
        return self.inst._f(r, self.p) if self.analytic else self.inst._rho(r)

    def F(self, rho):
        return self.inst._F(rho, self.p) if self.analytic else self.inst._F(rho)

    def make_pair_terms(self, detach=False):
        """eam_common closure factory: (pair_terms(a, r) -> (phi, rho), embedding). No parameters to detach."""
        return (lambda a, r: (self.phi(r), self.rho(r))), self.F

    def a_guess(self):
        return published(self.pot)['rep_a0']


def published(pot):
    """Paper values: rep_* (the fit targets, mostly experiment) and calc_* (paper-calculated) where the CSV has them."""
    row = next(r for r in _rows(pot['csv']) if r['element'] == pot['metal'])
    out = {}
    for k in ('a0', 'E_coh', 'C11', 'C12', 'C44'):
        if row.get(f'rep_{k}') not in (None, ''): out[f'rep_{k}'] = float(row[f'rep_{k}'])
        if row.get(f'calc_{k}') not in (None, ''): out[f'calc_{k}'] = float(row[f'calc_{k}'])
    if row.get('rep_E_1v') not in (None, ''):
        out['rep_VFE'] = float(row['rep_E_1v']); out['rep_VFE_source'] = 'Johnson-Oh Table I fit input (unrelaxed)'
    if pot['name'] in VFE_PUB:
        out['rep_VFE'], out['rep_VFE_source'] = VFE_PUB[pot['name']]
    out['rep_source'] = row.get('rep_source') or row.get('paper_id')
    return out


def _fmt(vals, per=5):
    return '\n'.join(' '.join(f'{v:.16e}' for v in vals[i:i + per]) for i in range(0, len(vals), per))


def write_setfl(pot, path, model=None, nr=10000, nrho=10000):
    """The potential as a single-element LAMMPS setfl (eam/alloy) file named for pot['metal']. Returns r_cut."""
    path = Path(path); m = pot['metal']
    if pot['fmt'] in ('setfl', 'fs'):
        # A single-element eam/fs file has the setfl layout (one density table per element); only line 4 is replaced.
        lines = (TAB / pot['file']).read_text().splitlines(keepends=True)
        head = lines[3].split(); assert head[0] == '1', (pot['file'], head)
        lines[3] = f'1 {m}\n'
        path.write_text(''.join(lines))
        return float(lines[4].split()[4])
    if pot['fmt'] == 'funcfl':
        d = _import('eam_emulator_FoilesHoyt').parse_funcfl(str(TAB / pot['file']))
        rphi = [LAMMPS_FUNCFL * z * z for z in d['z'].tolist()]
        with open(path, 'w') as fh:
            fh.write(f"{pot['name']} published funcfl {pot['file']} as setfl (z2r = 27.2*0.529*Z^2, LAMMPS pair_eam.cpp)\n"
                     'validation/tabulated_published_20261023/tabpot.py\n\n')
            fh.write(f'1 {m}\n{d["Nrho"]} {d["drho"]!r} {d["Nr"]} {d["dr"]!r} {d["r_cut"]!r}\n')
            fh.write(f'{d["atomic_num"]} {d["mass"]!r} {d["lattice_constant_guess"]!r} {d["structure"]}\n')
            fh.write(_fmt(d['F'].tolist()) + '\n' + _fmt(d['rho'].tolist()) + '\n' + _fmt(rphi) + '\n')
        return float(d['r_cut'])
    # analytic (Johnson-Oh): tabulate the emulator's own functions; r = 0 takes the r = dr value (no pair is that close)
    model = model or Model(pot)
    rc = model.r_cut; dr = rc / (nr - 1)
    r = torch.arange(nr, dtype=torch.float64) * dr; r[0] = dr
    rho_e = float(model.inst._rho_e(model.p)); rho_max = 4.0 * rho_e; drho = rho_max / (nrho - 1)
    rr = r.reshape(1, -1)
    phi = model.phi(rr).reshape(-1); f = model.rho(rr).reshape(-1)
    rphi = (phi * r); rphi[0] = 0.0
    F = model.F((torch.arange(nrho, dtype=torch.float64) * drho).reshape(1, -1)).reshape(-1)
    zr = {'Li': 3, 'Na': 11, 'K': 19, 'V': 23, 'Nb': 41, 'Ta': 73, 'Mo': 42, 'W': 74, 'Fe': 26}[m]
    with open(path, 'w') as fh:
        fh.write(f"{pot['name']} Johnson-Oh 1989 analytic bcc EAM tabulated from emulators/eam_emulator_Johnson.py\n"
                 f"rho_e {rho_e!r}; rho table to 4 rho_e; validation/tabulated_published_20261023/tabpot.py\n\n")
        fh.write(f'1 {m}\n{nrho} {drho!r} {nr} {dr!r} {rc!r}\n{zr} {model.mass!r} {float(model.p["a0"])!r} bcc\n')
        fh.write(_fmt(F.tolist()) + '\n' + _fmt(f.tolist()) + '\n' + _fmt(rphi.tolist()) + '\n')
    return rc
