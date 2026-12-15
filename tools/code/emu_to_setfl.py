"""Family-agnostic emulator -> setfl (``eam/alloy``) tabulator + local fidelity check.

Purpose (2026-07-17 user instruction): "When you calculate surface energy or
report it here for validation run lammps simulations and dont rely on target
values as the published parameters are not in optimum range for surfaces."

The only correct validation of the emulator's surface COMPUTATION is LAMMPS
running *that exact potential* (LAMMPS-of-the-same-potential fidelity reference),
never a comparison to an experimental/DFT target. To run the emulator's own
potential in LAMMPS we tabulate it into a setfl ``.eam.alloy`` file.

Every EAM family in this package exposes the SAME factored-closure factory ::

    model._pair_terms(p, C, detach=False) -> (pair_terms, embedding)
        pair_terms(a0, r) -> (phi(r), f(r))   # cutoff already applied, eV / density
        embedding(rho)     -> F(rho)           # eV

with the site energy  E_i = 0.5 * sum_j phi(r_ij) + F( sum_j f(r_ij) ).

setfl (DYNAMO ``eam/alloy``) stores, per the LAMMPS ``pair_eam`` docs:
    F(rho)  on an Nrho grid  (rho = j*drho)            [eV]
    rho(r)  on an Nr grid     (r   = j*dr)             [density]
    r*phi(r) on the Nr grid, per i<=j element pair     [eV * Angstrom]

So the tabulation is a pure numerical sampling of the SAME closures the emulator
integrates -- no re-derivation of the energy form, which is exactly the point of
the full-unification refactor (one closure, every consumer).

This module is deliberately family-agnostic: it drives everything through
``_pair_terms`` + a tiny per-family adapter (:func:`prepare`) so Zhou, ZFS and
DawBaskes tabulate through identical code.

Local self-check (no LAMMPS): reconstruct the bulk cohesive energy from the
written table (linear interpolation on the fine grid + the cubic neighbour sum)
and compare to the emulator's ``total_energy``. If the table round-trips the
potential to ~1e-4 eV/atom, it faithfully encodes it and any emulator-vs-LAMMPS
surface gap is physics (reduced-DOF relaxation), not a tabulation artefact.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Optional, Tuple

import torch

torch.set_default_dtype(torch.float64)

_THIS = os.path.dirname(os.path.abspath(__file__))
_FAM = os.path.dirname(_THIS)
for _p in (_FAM, os.path.join(_FAM, "emulators"), os.path.join(_FAM, "campaign")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eam_emulator_Zhou as _Z            # noqa: E402
import eam_emulator_ZhouFosterSills as _ZFS   # noqa: E402
import eam_emulator_DawBaskes as _DB      # noqa: E402

# --- periodic-table data for the setfl per-element header line ----------------
_ELEMENT = {
    # symbol: (atomic_number, mass_amu)
    "Fe": (26, 55.845), "Cr": (24, 51.9961), "Ni": (28, 58.6934),
    "Mo": (42, 95.95), "Ta": (73, 180.9479), "W": (74, 183.84),
    "V": (23, 50.9415), "Nb": (41, 92.90637), "Cu": (29, 63.546),
    "Ag": (47, 107.8682), "Au": (79, 196.96657), "Pd": (46, 106.42),
    "Pt": (78, 195.084), "Al": (13, 26.9815385), "Pb": (82, 207.2),
    "Mg": (12, 24.305), "Co": (27, 58.933194), "Ti": (22, 47.867),
    "Zr": (40, 91.224),
    # extension metals (added 2026-08-25 for ext-newton LAMMPS validation)
    "Th": (90, 232.0377), "Ir": (77, 192.217),
    "Ru": (44, 101.07), "Re": (75, 186.207),
    "Yb": (70, 173.045),
}


class Bundle:
    """Everything the tabulator and the self-check need for one (family, metal)."""

    def __init__(self, family, metal, structure, model, p, C, a0, E_bulk,
                 pair_terms, embedding, cutoff):
        self.family = family
        self.metal = metal
        self.structure = structure
        self.model = model
        self.p = p
        self.C = C
        self.a0 = a0                 # scalar tensor, Angstrom
        self.E_bulk = E_bulk         # scalar tensor, eV/atom
        self.pair_terms = pair_terms  # callable (a0, r) -> (phi, f)
        self.embedding = embedding    # callable rho -> F
        self.cutoff = float(cutoff)   # Angstrom


def _center_vec(family: str, metal: str) -> torch.Tensor:
    """Published CSV-center parameter vector (1, d) for this (family, metal)."""
    import boxes as _BOXES

    centers = _BOXES._load_csv_centers(family)
    names = _BOXES.FAMILY_PARAM_NAMES[family]
    if metal not in centers:
        raise KeyError(f"{metal} not in {family} CSV ({list(centers)})")
    return torch.tensor([[centers[metal][n] for n in names]], dtype=torch.float64)


def _effective_cutoff(pair_terms, a0, r_probe_max=16.0, n=40000, tol=1e-10) -> float:
    """Largest r at which |phi| or |f| still exceeds ``tol`` -- the true support
    of the (already cutoff-masked) closures, family-agnostic."""
    r = torch.linspace(1e-3, r_probe_max, n).unsqueeze(0)
    phi, f = pair_terms(a0, r)
    mag = torch.maximum(phi.abs(), f.abs())[0]
    nz = torch.nonzero(mag > tol).flatten()
    if nz.numel() == 0:
        raise RuntimeError("closures vanish everywhere -- bad params?")
    return float(r[0, nz[-1].item()].item())


def prepare(family: str, metal: str, vec: Optional[torch.Tensor] = None) -> Bundle:
    """Build the closures + bulk reference for one (family, metal).

    ``vec`` overrides the published CSV center (e.g. a campaign-optimized param
    vector); shape (1, d) or (d,).
    """
    if vec is None:
        vec = _center_vec(family, metal)
    vec = torch.as_tensor(vec, dtype=torch.float64)
    if vec.dim() == 1:
        vec = vec.unsqueeze(0)

    # structure per metal (DawBaskes is always fcc)
    struct_map = {"Fe": "bcc", "Cr": "bcc", "Ni": "fcc", "Mo": "bcc",
                  "Ta": "bcc", "W": "bcc", "V": "bcc", "Nb": "bcc",
                  "Cu": "fcc", "Ag": "fcc", "Au": "fcc", "Pd": "fcc",
                  "Pt": "fcc", "Al": "fcc", "Pb": "fcc", "Co": "hcp",
                  "Ti": "hcp", "Mg": "hcp", "Zr": "hcp",
                  # extension metals (canonical driver.STRUCTURE, 2026-08-25)
                  "Eu": "bcc", "Rh": "fcc", "Ir": "fcc", "Th": "fcc",
                  "Yb": "fcc", "Be": "hcp", "Ru": "hcp", "Re": "hcp",
                  "Gd": "hcp"}

    if family == "Zhou":
        structure = struct_map[metal]
        model = _Z.CrEAM_Bulk(structure=structure)
        p = model._unpack(vec)
        C = model.derived_F_constants(p)
        a0 = model.equilibrium_lattice(p, C)
        E_bulk = model.total_energy(a0, p, C)
        pair_terms, embedding = model._pair_terms(p, C, detach=False)
    elif family == "ZFS":
        structure = struct_map[metal]
        model = _ZFS.ZFSEmulator(structure=structure)
        p = model._unpack(vec)
        C = None
        a0 = model.equilibrium_lattice(p)
        E_bulk = model.total_energy(a0, p)
        pair_terms, embedding = model._pair_terms(p, None, detach=False)
    elif family == "DawBaskes":
        structure = "fcc"
        model = _DB.DawBaskesEAM(metal)
        p = vec                       # DawBaskes forward() takes the raw vector
        C = None
        a0 = model.equilibrium_lattice(p)
        E_bulk = model.total_energy(a0, p)
        pair_terms, embedding = model._pair_terms(p, None, detach=False)
    else:
        raise ValueError(f"unknown family {family!r}")

    cutoff = _effective_cutoff(pair_terms, a0)
    return Bundle(family, metal, structure, model, p, C, a0, E_bulk,
                  pair_terms, embedding, cutoff)


# ---------------------------------------------------------------------------
# setfl writer
# ---------------------------------------------------------------------------
def _fmt_block(vals) -> str:
    """setfl numeric block: 5 values per line, %.16e."""
    out = []
    for i in range(0, len(vals), 5):
        out.append(" ".join(f"{v: .16e}" for v in vals[i:i + 5]))
    return "\n".join(out)


def write_setfl(bundle: Bundle, path: str, Nrho: int = 10000, Nr: int = 10000,
                rho_max: Optional[float] = None) -> Dict[str, float]:
    """Tabulate ``bundle``'s closures into a single-element setfl file.

    Returns a small dict of the grid metadata actually used.
    """
    a0 = bundle.a0
    metal = bundle.metal
    if metal not in _ELEMENT:
        raise KeyError(f"no periodic-table entry for {metal}")
    Z_num, mass = _ELEMENT[metal]

    rc = bundle.cutoff
    dr = rc / (Nr - 1)
    r = (torch.arange(Nr, dtype=torch.float64) * dr).unsqueeze(0)   # (1, Nr), r[0]=0
    r_eval = r.clamp_min(1e-8)                                      # avoid r=0 singularity
    phi, f = bundle.pair_terms(a0, r_eval)                          # (1, Nr)
    phi = phi[0].clone(); f = f[0].clone()
    # r*phi is the setfl pair convention; at r=0 it is identically 0.
    rphi = (r[0] * phi)
    rphi[0] = 0.0
    f[0] = f[1]                                                     # tame r=0 density spike

    # rho grid: cover comfortably past the equilibrium bulk density.
    rho_bulk = _bulk_density(bundle).item()
    if rho_max is None:
        rho_max = max(2.0, 4.0 * rho_bulk)
    drho = rho_max / (Nrho - 1)
    rho = (torch.arange(Nrho, dtype=torch.float64) * drho).unsqueeze(0)  # (1, Nrho)
    F = bundle.embedding(rho)[0]                                    # (1,Nrho)->(Nrho,)

    lat_type = {"bcc": "bcc", "fcc": "fcc", "hcp": "hcp"}[bundle.structure]
    a0f = float(a0.item())

    lines = []
    lines.append(f"# EAM/alloy tabulated from emulator family={bundle.family} "
                 f"metal={metal} structure={bundle.structure}")
    lines.append(f"# a0={a0f:.6f} Ang  E_bulk={float(bundle.E_bulk):.6f} eV/atom  "
                 f"cutoff={rc:.6f} Ang  (LAMMPS-of-the-same-potential fidelity ref)")
    lines.append("# generated by tools/emu_to_setfl.py -- do NOT compare to experiment")
    lines.append(f"1 {metal}")
    lines.append(f"{Nrho} {drho: .16e} {Nr} {dr: .16e} {rc: .16e}")
    lines.append(f"{Z_num} {mass:.6f} {a0f:.6f} {lat_type}")
    lines.append(_fmt_block(F.tolist()))
    lines.append(_fmt_block(f.tolist()))
    lines.append(_fmt_block(rphi.tolist()))
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")

    return {"Nrho": Nrho, "drho": drho, "Nr": Nr, "dr": dr, "cutoff": rc,
            "rho_max": rho_max, "rho_bulk": rho_bulk, "a0": a0f,
            "E_bulk": float(bundle.E_bulk)}


# ---------------------------------------------------------------------------
# neighbour sum + local self-check (no LAMMPS)
# ---------------------------------------------------------------------------
def _cubic_neighbors(structure: str, a0: float, rcut: float):
    """Return neighbour distances (Angstrom) inside ``rcut`` for a cubic lattice
    at conventional constant ``a0`` (bcc/fcc). Enumerated from an integer shell
    of the conventional cell; robust and independent of the emulator's own
    neighbour code (that is the point -- an INDEPENDENT recompute)."""
    basis = {"bcc": [(0, 0, 0), (0.5, 0.5, 0.5)],
             "fcc": [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]}[structure]
    N = int(rcut / a0) + 2
    dists = []
    for i in range(-N, N + 1):
        for j in range(-N, N + 1):
            for k in range(-N, N + 1):
                for (bx, by, bz) in basis:
                    x = (i + bx) * a0
                    y = (j + by) * a0
                    z = (k + bz) * a0
                    d = (x * x + y * y + z * z) ** 0.5
                    if 1e-6 < d < rcut:
                        dists.append(d)
    return torch.tensor(sorted(dists), dtype=torch.float64)


def _hcp_neighbors(a0: float, rcut: float, cpa: float = None):
    """Return neighbour distances (Angstrom) inside ``rcut`` for an HCP lattice
    at conventional constant ``a0`` with c/a = ``cpa`` (default ideal sqrt(8/3)).
    Uses the ORTHORHOMBIC setting (edges a, sqrt(3)a, c) with 4-atom basis --
    matching the emulator's _SUPERCELL_CELL['hcp'] convention."""
    import math
    if cpa is None:
        cpa = math.sqrt(8.0 / 3.0)
    c = a0 * cpa
    ax = a0
    by = a0 * math.sqrt(3.0)
    cz = c
    # 4-atom orthorhombic basis (Cartesian), matching eam_common._SUPERCELL_CELL
    basis = [
        (0.0, 0.0, 0.0),
        (0.5 * ax, 0.5 * by, 0.0),
        (0.5 * ax, (1.0 / 6.0) * by, 0.5 * cz),
        (0.0, (2.0 / 3.0) * by, 0.5 * cz),
    ]
    N = int(rcut / a0) + 2
    dists = []
    for i in range(-N, N + 1):
        for j in range(-N, N + 1):
            for k in range(-N, N + 1):
                for (bx0, by0, bz0) in basis:
                    x = i * ax + bx0
                    y = j * by + by0
                    z = k * cz + bz0
                    d = (x * x + y * y + z * z) ** 0.5
                    if 1e-6 < d < rcut:
                        dists.append(d)
    return torch.tensor(sorted(dists), dtype=torch.float64)


def _bulk_density(bundle: Bundle) -> torch.Tensor:
    """Equilibrium bulk background density rho_bar = sum_j f(r_ij) via an
    INDEPENDENT neighbour enumeration (used for the rho-grid extent and check)."""
    if bundle.structure == "hcp":
        d = _hcp_neighbors(float(bundle.a0), bundle.cutoff)
    else:
        d = _cubic_neighbors(bundle.structure, float(bundle.a0), bundle.cutoff)
    _, f = bundle.pair_terms(bundle.a0, d.unsqueeze(0))
    return f[0].sum()


def selfcheck_bulk_energy(bundle: Bundle, setfl_path: str) -> Dict[str, float]:
    """Reconstruct bulk cohesive energy FROM THE WRITTEN TABLE (linear interp) +
    an independent cubic neighbour sum; compare to the emulator's total_energy.

    Proves the setfl faithfully encodes the emulated potential."""
    # parse the setfl we just wrote
    F_tab, rho_tab, rphi_tab, meta = _parse_setfl(setfl_path)
    a0 = float(bundle.a0)
    if bundle.structure == "hcp":
        d = _hcp_neighbors(a0, meta["cutoff"])
    else:
        d = _cubic_neighbors(bundle.structure, a0, meta["cutoff"])

    def interp(grid_vals, x0, dx, xq):
        idx = torch.clamp(xq / dx, 0, len(grid_vals) - 1 - 1e-9)
        lo = idx.floor().long()
        frac = idx - lo.double()
        return grid_vals[lo] * (1 - frac) + grid_vals[lo + 1] * frac

    dr, drho = meta["dr"], meta["drho"]
    rphi_q = interp(rphi_tab, 0.0, dr, d)
    phi_q = rphi_q / d
    rho_q = interp(rho_tab, 0.0, dr, d)
    rho_bar = rho_q.sum()
    F_q = interp(F_tab, 0.0, drho, rho_bar.unsqueeze(0))[0]
    E_table = 0.5 * phi_q.sum() + F_q

    E_emu = float(bundle.E_bulk)
    return {"E_emu": E_emu, "E_table": float(E_table),
            "abs_err": abs(float(E_table) - E_emu),
            "rho_bar_table": float(rho_bar),
            "rho_bar_direct": float(_bulk_density(bundle)),
            "n_neighbors": float(len(d))}


def _parse_setfl(path: str):
    with open(path) as fh:
        raw = fh.readlines()
    lines = [ln for ln in raw if not ln.lstrip().startswith("#")]
    # lines[0] = "1 El"; lines[1] = Nrho drho Nr dr cutoff; lines[2]=element hdr
    hdr = lines[1].split()
    Nrho = int(hdr[0]); drho = float(hdr[1]); Nr = int(hdr[2]); dr = float(hdr[3])
    cutoff = float(hdr[4])
    nums = []
    for ln in lines[3:]:
        nums.extend(float(x) for x in ln.split())
    nums = torch.tensor(nums, dtype=torch.float64)
    F = nums[:Nrho]
    rho = nums[Nrho:Nrho + Nr]
    rphi = nums[Nrho + Nr:Nrho + 2 * Nr]
    return F, rho, rphi, {"Nrho": Nrho, "drho": drho, "Nr": Nr, "dr": dr,
                          "cutoff": cutoff}


def emu_surfaces(bundle: Bundle) -> Dict[str, Dict[str, float]]:
    """Emulator unrelaxed + relaxed S100/S110/S111 (mJ/m^2) for this potential --
    the numbers the LAMMPS run must validate."""
    import properties_core as pc

    def factory(detach):
        if bundle.family == "Zhou":
            return bundle.model._pair_terms(bundle.p, bundle.C, detach=detach)
        return bundle.model._pair_terms(bundle.p, None, detach=detach)

    a0, E_bulk = bundle.a0, bundle.E_bulk
    unrel = pc.surface_energies_slab_relaxed(factory, a0, E_bulk, bundle.structure,
                                             n_relax=0)
    rel = pc.surface_energies_slab_relaxed(factory, a0, E_bulk, bundle.structure)
    return {"unrelaxed": {k: float(v) for k, v in unrel.items()},
            "relaxed": {k: float(v) for k, v in rel.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=["Zhou", "ZFS", "DawBaskes"])
    ap.add_argument("metal")
    ap.add_argument("--out", default=None, help="output .eam.alloy path")
    ap.add_argument("--npz", default=None,
                    help="optional best.npz with a 'best_params' / 'params' vector")
    ap.add_argument("--Nr", type=int, default=10000)
    ap.add_argument("--Nrho", type=int, default=10000)
    args = ap.parse_args()

    vec = None
    if args.npz:
        import numpy as np
        z = np.load(args.npz, allow_pickle=True)
        key = "best_params" if "best_params" in z else "params"
        arr = z[key]
        vec = torch.tensor(arr, dtype=torch.float64)
        if vec.dim() > 1:
            vec = vec[0]

    b = prepare(args.family, args.metal, vec)
    out = args.out or os.path.join(_THIS, "lammps_surface_val",
                                   f"{args.family}_{args.metal}.eam.alloy")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    meta = write_setfl(b, out, Nrho=args.Nrho, Nr=args.Nr)
    chk = selfcheck_bulk_energy(b, out)
    surf = emu_surfaces(b)

    print(f"== {args.family} {args.metal} ({b.structure}) ==")
    print(f"  wrote {out}")
    print(f"  a0={meta['a0']:.6f}  E_bulk={meta['E_bulk']:.6f} eV/atom  "
          f"cutoff={meta['cutoff']:.4f}  Nr={meta['Nr']} Nrho={meta['Nrho']}  "
          f"rho_max={meta['rho_max']:.3f} (rho_bulk={meta['rho_bulk']:.3f})")
    print(f"  SELF-CHECK bulk E: emu={chk['E_emu']:.6f}  table={chk['E_table']:.6f}  "
          f"|err|={chk['abs_err']:.2e} eV/atom  (rho_bar emu={chk['rho_bar_direct']:.4f} "
          f"table={chk['rho_bar_table']:.4f}, {int(chk['n_neighbors'])} nbrs)")
    print(f"  emulator UNRELAXED S (mJ/m^2): "
          + "  ".join(f"{k}={surf['unrelaxed'][k]:.1f}" for k in ("S100", "S110", "S111")))
    print(f"  emulator RELAXED   S (mJ/m^2): "
          + "  ".join(f"{k}={surf['relaxed'][k]:.1f}" for k in ("S100", "S110", "S111")))


if __name__ == "__main__":
    main()
