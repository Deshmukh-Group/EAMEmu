"""
eam_emulator_Mishin.py
=======================
Mishin et al. 2001 Cu / 2003 Ni / 2004 Al analytical-table EAM emulator.

The Mishin family uses an "analytical" EAM in the sense that the
underlying functions are closed-form, but NIST IPR distributes only the
LAMMPS `.eam.alloy` tabulations. We therefore parse the `.eam.alloy`
format (one table for rho(r) per element instead of n_elem-many like
`.eam.fs`) and use the same cubic-spline backbone as Mendelev (G1b
rebuild; matches LAMMPS's own `interpolate()`, not linear interpolation).

Same emulator API:
    `MishinEAM(eam_alloy_path, element_index=0, structure_override='fcc')`
    `.forward(params) -> dict`

`params` is `(B, 1)` with `a_init`. The class re-uses the Mendelev
shell-vec + elastic-FD backbone.

Sources
-------
Mishin, Mehl, Papaconstantopoulos, Voter, Kress 2001 Cu — Phys. Rev. B
63, 224106; DOI 10.1103/PhysRevB.63.224106.
Mishin 2004 Al — Phys. Rev. B 70, 174106. Mishin 2005 Ni — Phys. Rev. B
71, 224111. (Only the Cu 2001 file is loaded here; the others use the
same form and a one-line CSV swap.)

Reference values (Mishin Cu 2001):
    a₀ = 3.615 Å,  E_coh = -3.54 eV,
    C11 = 169.9 GPa, C12 = 122.6 GPa, C44 = 76.2 GPa,  B = 138 GPa.
"""
from __future__ import annotations
import math, os, importlib.util
from typing import Dict, List

import torch
import torch.nn as nn

_THIS = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_eam_common_mishin",
                                               os.path.join(_THIS, "eam_common.py"))
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)
LatticeShells = _common.LatticeShells
density_g_cm3 = _common.density_g_cm3
elastic_constants_cubic = _common.elastic_constants_cubic
bcc_shell_vecs = _common.bcc_shell_vecs
fcc_shell_vecs = _common.fcc_shell_vecs
enumerate_neighbor_vectors = _common.enumerate_neighbor_vectors

_spec2 = importlib.util.spec_from_file_location("_mendelev_for_mishin",
                                                os.path.join(_THIS, "eam_emulator_Mendelev.py"))
_mendelev = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(_mendelev)
linear_interp_1d = _mendelev.linear_interp_1d
build_eam_spline = _mendelev.build_eam_spline
spline_interp_1d = _mendelev.spline_interp_1d


def parse_eam_alloy(path: str) -> Dict:
    """Parse LAMMPS .eam.alloy (setfl) file.

    Layout (one per file):
      Line 1-3: comments
      Line 4: n_elements elem1 elem2 ...
      Line 5: Nrho drho Nr dr r_cut
      Then per element:
        Line: atomic_num mass lattice_constant_guess structure
        F(rho) table  -- Nrho values
        rho(r) table  -- Nr values  (ONE table per element, not n_elem)
      Then phi(r) tables -- n_elem*(n_elem+1)/2 of length Nr each (r*phi(r))
    """
    with open(path, "r") as f:
        for _ in range(3):
            f.readline()
        h1 = f.readline().split()
        n_elem = int(h1[0])
        elements = h1[1:1 + n_elem]
        h2 = f.readline().split()
        Nrho = int(h2[0]); drho = float(h2[1])
        Nr   = int(h2[2]); dr   = float(h2[3])
        r_cut = float(h2[4])

        per_element = []
        for ie in range(n_elem):
            eh = f.readline().split()
            atomic_num = int(eh[0]); mass = float(eh[1])
            lat_guess = float(eh[2]); structure = eh[3] if len(eh) > 3 else "fcc"

            F_vals: List[float] = []
            while len(F_vals) < Nrho:
                F_vals.extend(float(x) for x in f.readline().split())
            F_tab = torch.tensor(F_vals[:Nrho], dtype=torch.float64)

            rho_vals: List[float] = []
            while len(rho_vals) < Nr:
                rho_vals.extend(float(x) for x in f.readline().split())
            rho_tab = torch.tensor(rho_vals[:Nr], dtype=torch.float64)

            per_element.append(dict(
                atomic_num=atomic_num, mass=mass,
                lattice_constant_guess=lat_guess, structure=structure,
                F=F_tab, rho=rho_tab,
            ))

        # phi tables — pairs (I,J) with I >= J in lower-triangular order:
        # (1,1), (2,1), (2,2), (3,1), (3,2), (3,3), ...
        n_pairs = n_elem * (n_elem + 1) // 2
        phi_tabs: List[torch.Tensor] = []
        for _ in range(n_pairs):
            phi_vals: List[float] = []
            while len(phi_vals) < Nr:
                phi_vals.extend(float(x) for x in f.readline().split())
            phi_tabs.append(torch.tensor(phi_vals[:Nr], dtype=torch.float64))

    return dict(
        n_elements=n_elem, elements=elements,
        Nrho=Nrho, drho=drho, Nr=Nr, dr=dr, r_cut=r_cut,
        per_element=per_element,
        phi_per_pair=phi_tabs,
    )


class MishinEAM(nn.Module):
    """Mishin analytical-tabulated EAM via .eam.alloy file."""

    PARAM_NAMES = ("lattice_constant_init",)
    N_PARAMS = 1

    def __init__(self, eam_alloy_path: str, element_index: int = 0,
                 structure_override: str = None):
        super().__init__()
        self.tables = parse_eam_alloy(eam_alloy_path)
        self.element_index = element_index
        e = self.tables["per_element"][element_index]
        self.structure = (structure_override or e["structure"]).lower()
        self.mass_amu = float(e["mass"])
        self.r_cut = float(self.tables["r_cut"])

        # Tables
        self.register_buffer("F_tab", e["F"].clone())
        self.register_buffer("rho_tab", e["rho"].clone())  # single tab per element

        pair_idx = element_index * (element_index + 1) // 2 + element_index
        # File stores r*phi(r); LAMMPS splines this product then /r at eval.
        rphi_tab = self.tables["phi_per_pair"][pair_idx].clone()
        self.register_buffer("rphi_tab", rphi_tab)
        r_grid = torch.arange(self.tables["Nr"], dtype=torch.float64) * self.tables["dr"]
        phi_tab = torch.zeros_like(rphi_tab)
        nz = r_grid > 0
        phi_tab[nz] = rphi_tab[nz] / r_grid[nz]
        self.register_buffer("phi_tab", phi_tab)
        self.dr = float(self.tables["dr"])
        self.drho = float(self.tables["drho"])

        # Cubic-spline coefficients (match LAMMPS interpolate(); G1b fix).
        self.register_buffer("rphi_coeff", build_eam_spline(self.rphi_tab))
        self.register_buffer("rho_coeff", build_eam_spline(self.rho_tab))
        self.register_buffer("F_coeff", build_eam_spline(self.F_tab))

        n_tab, r_tab = LatticeShells.get(self.structure, dtype=torch.float64)
        self.register_buffer("shell_n", n_tab[:8].clone())
        self.register_buffer("shell_r", r_tab[:8].clone())

    def _phi(self, r):
        rphi = spline_interp_1d(r, 0.0, self.dr, self.rphi_coeff)
        return rphi / r * (r < self.r_cut).to(r.dtype)

    def _rho(self, r):
        return spline_interp_1d(r, 0.0, self.dr, self.rho_coeff) * (r < self.r_cut).to(r.dtype)

    def _F(self, rho):
        return spline_interp_1d(rho, 0.0, self.drho, self.F_coeff)

    def total_energy(self, a):
        a = a.reshape(-1, 1)
        r = self.shell_r.unsqueeze(0) * a
        phi = self._phi(r)
        rho_per_shell = self._rho(r)
        n = self.shell_n.unsqueeze(0)
        pair = 0.5 * (n * phi).sum(dim=-1)
        rho_total = (n * rho_per_shell).sum(dim=-1)
        return pair + self._F(rho_total)

    def equilibrium_lattice(self, a_init):
        a_init = a_init.detach()
        B = a_init.shape[0]
        device = a_init.device; dtype = a_init.dtype
        with torch.no_grad():
            ts = torch.linspace(0.85, 1.15, 61, dtype=dtype, device=device)
            a_g = a_init.unsqueeze(-1) * ts.unsqueeze(0)
            E = torch.empty(B, 61, dtype=dtype, device=device)
            for j in range(61): E[:, j] = self.total_energy(a_g[:, j])
            jmin = E.argmin(dim=-1)
            a_c = a_g[torch.arange(B, device=device), jmin]
            ts2 = torch.linspace(0.98, 1.02, 401, dtype=dtype, device=device)
            a_g2 = a_c.unsqueeze(-1) * ts2.unsqueeze(0)
            E2 = torch.empty(B, 401, dtype=dtype, device=device)
            for j in range(401): E2[:, j] = self.total_energy(a_g2[:, j])
            jmin2 = E2.argmin(dim=-1)
            return a_g2[torch.arange(B, device=device), jmin2]

    def _elastic_neighbor_vecs(self, a0):
        """All neighbour vectors (units of a) out to r_cut — matches the
        LAMMPS neighbour list (G1b; replaces the truncated hand-coded list)."""
        a0s = float(a0.reshape(-1)[0])
        rmax_over_a = self.r_cut / a0s + 0.2
        cache = getattr(self, "_el_vecs_cache", None)
        if cache is None or abs(cache[0] - rmax_over_a) > 1e-6:
            vecs = enumerate_neighbor_vectors(self.structure,
                                              rmax_over_a=rmax_over_a)["vecs"]
            self._el_vecs_cache = (rmax_over_a, vecs)
        return self._el_vecs_cache[1]

    def _energy_F(self, a0, F_mat):
        vecs = self._elastic_neighbor_vecs(a0)
        vecs = vecs.to(device=a0.device, dtype=a0.dtype)
        a0_b = a0.reshape(-1, 1, 1)
        ev = vecs.unsqueeze(0)
        r_def = torch.einsum("bij,bnj->bni", F_mat, a0_b * ev)
        r_mag = torch.linalg.norm(r_def, dim=-1)
        mask = (r_mag < self.r_cut).to(r_mag.dtype)
        phi = self._phi(r_mag) * mask
        rho_pn = self._rho(r_mag) * mask
        pair = 0.5 * phi.sum(dim=-1)
        rho_total = rho_pn.sum(dim=-1)
        return pair + self._F(rho_total)

    def elastic_constants(self, a0, eps=1e-3):  # spline (G1b): small eps best
        return elastic_constants_cubic(
            a0, self.structure,
            energy_F_fn=lambda F: self._energy_F(a0, F),
            eps=eps)

    def forward(self, params):
        if params.dim() == 0: params = params.unsqueeze(0)
        if params.dim() == 1: params = params.unsqueeze(-1)
        params = params.to(dtype=torch.float64)
        a_init = params[:, 0]
        a0 = self.equilibrium_lattice(a_init)
        E_bulk = self.total_energy(a0)
        elastic = self.elastic_constants(a0)
        rho_g = density_g_cm3(self.structure, a0, self.mass_amu)
        return dict(
            lattice_constant=a0,
            cohesive_energy=E_bulk,
            E_per_atom=E_bulk,
            density=rho_g,
            C11=elastic["C11"], C12=elastic["C12"], C44=elastic["C44"],
            bulk_modulus=elastic["BM"],
        )


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    path = os.path.join(_THIS, "..", "parameters", "eam_fs_tables", "Cu01.eam.alloy")
    if os.path.exists(path):
        m = MishinEAM(path)
        print(f"Mishin Cu: structure={m.structure}, mass={m.mass_amu}, r_cut={m.r_cut}")
        a = torch.tensor([3.615], dtype=torch.float64)
        out = m(a)
        for k in ("lattice_constant", "cohesive_energy", "C11", "C12", "C44",
                  "bulk_modulus", "density"):
            print(f"  {k:<18} = {out[k].item():.4f}")
