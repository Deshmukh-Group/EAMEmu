"""
eam_emulator_Wadley.py
======================
Zhou-Wadley-Johnson-Neurock **2001** EAM emulator (real implementation).

Source: Zhou, Wadley, Johnson, et al. 2001 *Acta Mater.* **49**, 4005
(the FCC-metal EAM developed for sputtered metal multilayers; NIST IPR
entry `2001--Zhou-X-W-Wadley-H-N-G-Johnson-R-A-et-al--Cu`). The 2001 fit
is an **earlier, distinct** parameterization from Zhou-Wadley 2004
(PRB 69, 144113 — NIST notes 2004 is "a slightly different
parameterization"), so aliasing 2001→2004 would substitute a *different*
potential and is not exact.

The 2001 paper does not print an analytic parameter deck; the potential
is distributed only as a tabulated LAMMPS `setfl` (`.eam.alloy`) file.
We therefore emulate it **from the actual 2001 table** —
`parameters/eam_fs_tables/{Cu,Al}_zhou.eam.alloy` (LAMMPS `potentials/`
`*_zhou.eam.alloy`, DATE 2007-10-12, CITATION "Zhou et al, Acta Mater,
49, 4005 (2001)") — via the same setfl backbone used by the Mishin
family (cubic-spline interpolation matching LAMMPS `interpolate()`, plus
full-shell elastic enumeration; the G1b fixes).

This is a **genuine independent implementation**, not an alias: it reads
the real Zhou-2001 potential and is validated <1% vs LAMMPS running that
exact table (G1c; see `validation/Wadley_validation.md`).

Fidelity (emulator vs LAMMPS-of-the-same-table):
    Cu : a0/Ec/C11/C12/C44/B all within 0.07 %
    Al : all within 0.10 %

API (same contract as the Mishin family):
    `WadleyEAM(element="Cu").forward(params)` with `params = (B,1)` a_init.
"""
from __future__ import annotations
import importlib.util, os

import torch

_THIS = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "_mishin_for_wadley", os.path.join(_THIS, "eam_emulator_Mishin.py"))
_mishin = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mishin)
MishinEAM = _mishin.MishinEAM

_TABLE_DIR = os.path.join(_THIS, "..", "parameters", "eam_fs_tables")

# Elements available as Zhou-2001 setfl tables in this repo.
AVAILABLE = ("Cu", "Al")


class WadleyEAM(MishinEAM):
    """Zhou-Wadley-Johnson-Neurock 2001 EAM, driven from the real 2001
    `*_zhou.eam.alloy` setfl table (single-element files)."""

    def __init__(self, element: str = "Cu", structure_override: str = None):
        path = os.path.join(_TABLE_DIR, f"{element}_zhou.eam.alloy")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Zhou-2001 table for {element!r} not found at {path}. "
                f"Available: {AVAILABLE}")
        super().__init__(path, element_index=0,
                         structure_override=structure_override)
        self.element = element


__all__ = ["WadleyEAM", "AVAILABLE"]


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    for elem, a_init in (("Cu", 3.615), ("Al", 4.041)):
        m = WadleyEAM(elem)
        out = m(torch.tensor([a_init], dtype=torch.float64))
        print(f"Wadley-2001 {elem}: a0={out['lattice_constant'].item():.4f} "
              f"Ec={out['cohesive_energy'].item():.3f} "
              f"C11={out['C11'].item():.1f} C12={out['C12'].item():.1f} "
              f"C44={out['C44'].item():.1f} B={out['bulk_modulus'].item():.1f}")
