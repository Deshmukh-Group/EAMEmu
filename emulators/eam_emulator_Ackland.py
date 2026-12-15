"""
eam_emulator_Ackland.py
========================
Ackland-Thetford 1987 Finnis-Sinclair EAM emulator
(Phil. Mag. A 56, 15; DOI 10.1080/01418618708204464)

Same FS tabulated framework as Mendelev — we re-use the eam.fs parser
and cubic-spline backbone (via subclassing `MendelevEAM`; matches LAMMPS's
own `interpolate()`, not linear interpolation). The Ackland-Thetford 1987
paper
parameterises BCC refractory metals (V, Nb, Ta, Mo, W) with a "core
fix" added to the original Finnis-Sinclair 1984 form. NIST IPR
distributes only the Mo file in `.eam.fs` form; the others were
covered in the Ackland-Thetford 1987 paper itself.

The class signature follows the family API:
    `AcklandEAM(eam_fs_path, structure='bcc', element_index=0)`
    `.forward(params) -> dict`

`params` is `(B, 1)` carrying just `a_init` (initial lattice guess); the
F/ρ/φ tables are fixed. The class overrides structure to "bcc" because
the upstream NIST file has a wrong structure flag (the file's own
comment confirms the lattice / structure fields are dummy values that
LAMMPS ignores).

Validation
----------
Reference values for Mo (BCC):
    a₀ = 3.150 Å, E_coh = -6.81 eV
    C11 = 463 GPa, C12 = 158 GPa, C44 = 109 GPa, B = 260 GPa.
"""
from __future__ import annotations
import math, os, importlib.util
from typing import Dict, Optional

import torch
import torch.nn as nn

_THIS = os.path.dirname(os.path.abspath(__file__))

# Inherit the parser + interp helpers from the Mendelev module
_spec = importlib.util.spec_from_file_location(
    "_mendelev_for_ackland",
    os.path.join(_THIS, "eam_emulator_Mendelev.py"))
_mendelev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mendelev)


class AcklandEAM(_mendelev.MendelevEAM):
    """Ackland-Thetford 1987 EAM, structure-corrected for BCC refractory metals."""

    def __init__(self, eam_fs_path: str, element_index: int = 0,
                 structure_override: str = "bcc"):
        super().__init__(eam_fs_path, element_index=element_index)
        # Force the correct structure (the file's structure flag is dummy)
        self.structure = structure_override.lower()
        # Rebuild shell tables for the correct structure
        spec2 = importlib.util.spec_from_file_location(
            "_eam_common_ackland", os.path.join(_THIS, "eam_common.py"))
        common = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(common)
        n_tab, r_tab = common.LatticeShells.get(self.structure, dtype=torch.float64)
        self.shell_n = n_tab[:8].clone()
        self.shell_r = r_tab[:8].clone()


# ---------------------------------------------------------------------
# Smoke
# ---------------------------------------------------------------------
if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    path = os.path.join(_THIS, "..", "parameters", "eam_fs_tables",
                        "Ackland_Thetford_1987_Mo.eam.fs")
    if os.path.exists(path):
        model = AcklandEAM(path, structure_override="bcc")
        print("Loaded Ackland-Thetford Mo table:")
        print(f"  structure = {model.structure}, mass = {model.mass_amu}")
        print(f"  r_cut = {model.r_cut} A,  Nr = {model.tables['Nr']}, Nrho = {model.tables['Nrho']}")
        a_init = torch.tensor([3.15], dtype=torch.float64)
        out = model(a_init)
        for k in ("lattice_constant", "cohesive_energy", "C11", "C12", "C44",
                  "bulk_modulus", "density"):
            print(f"  {k:<18} = {out[k].item():.4f}")
