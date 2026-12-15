"""
eam_emulator_FoilesHoyt.py
===========================
Foiles-Baskes-Daw 1986 EAM emulator for FCC metals (Cu, Ag, Au, Ni, Pd, Pt).
Hoyt-Foiles 2006 H-extension uses the same single-element backbone.

Source: Foiles, Baskes, Daw 1985/1986 *Phys. Rev. B* **33**, 7983.

This family is distributed via NIST IPR in LAMMPS `funcfl` format
(single-element `.eam` file). The format is:
    line 1: comment
    line 2: atomic_num mass lattice_constant structure
    line 3: Nrho drho Nr dr r_cut
    F(rho) table — Nrho values
    z(r)  table — Nr values    (effective charge; phi(r) = z(r)^2 / r * Hartree-to-eV)
    rho(r) table — Nr values

LAMMPS converts z(r) to phi(r) via phi_ij(r) = 27.2 * 0.529 * z_i(r) * z_j(r) / r
(units: eV/A), which for pure metals reduces to phi(r) = 14.394 * z(r)^2 / r.
(See LAMMPS pair_eam.cpp — the Hartree-to-eV * Bohr factor is 14.39965 eV·Å.)

Same emulator API and elastic backbone as Mendelev/Mishin.

Validation
----------
Reference values from the paper:
  Cu : a₀ = 3.615 Å, E_coh = -3.54 eV, B = 138 GPa
  Au : a₀ = 4.08  Å, E_coh = -3.93 eV, B = 167 GPa
  Ni : a₀ = 3.52  Å, E_coh = -4.45 eV, B = 181 GPa
"""
from __future__ import annotations
import math, os, importlib.util
from typing import Dict, List

import torch
import torch.nn as nn

_THIS = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_eam_common_fh",
                                               os.path.join(_THIS, "eam_common.py"))
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)
LatticeShells = _common.LatticeShells
density_g_cm3 = _common.density_g_cm3
elastic_constants_cubic = _common.elastic_constants_cubic
fcc_shell_vecs = _common.fcc_shell_vecs
bcc_shell_vecs = _common.bcc_shell_vecs
enumerate_neighbor_vectors = _common.enumerate_neighbor_vectors

_spec2 = importlib.util.spec_from_file_location("_mendelev_for_fh",
                                                os.path.join(_THIS, "eam_emulator_Mendelev.py"))
_mendelev = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(_mendelev)
linear_interp_1d = _mendelev.linear_interp_1d
build_eam_spline = _mendelev.build_eam_spline
spline_interp_1d = _mendelev.spline_interp_1d


# Hartree * Bohr -> eV * Å, used to convert z(r) (effective charge) into phi(r)
HARTREE_BOHR_TO_EV_A = 14.39965


def parse_funcfl(path: str) -> Dict:
    """Parse LAMMPS funcfl (single-element `.eam`) format."""
    with open(path, "r") as f:
        f.readline()                              # comment
        h1 = f.readline().split()
        atomic_num = int(h1[0]); mass = float(h1[1])
        lat_guess = float(h1[2]); structure = h1[3] if len(h1) > 3 else "fcc"
        h2 = f.readline().split()
        Nrho = int(h2[0]); drho = float(h2[1])
        Nr   = int(h2[2]); dr   = float(h2[3])
        r_cut = float(h2[4])

        def _read_n(n):
            vals: List[float] = []
            while len(vals) < n:
                vals.extend(float(x) for x in f.readline().split())
            return torch.tensor(vals[:n], dtype=torch.float64)

        F_tab = _read_n(Nrho)
        z_tab = _read_n(Nr)
        rho_tab = _read_n(Nr)

    return dict(
        atomic_num=atomic_num, mass=mass,
        lattice_constant_guess=lat_guess, structure=structure,
        Nrho=Nrho, drho=drho, Nr=Nr, dr=dr, r_cut=r_cut,
        F=F_tab, z=z_tab, rho=rho_tab,
    )


class FoilesHoytEAM(nn.Module):
    PARAM_NAMES = ("lattice_constant_init",)
    N_PARAMS = 1

    def __init__(self, funcfl_path: str, structure_override: str = None):
        super().__init__()
        d = parse_funcfl(funcfl_path)
        self.structure = (structure_override or d["structure"]).lower()
        self.mass_amu = float(d["mass"])
        self.r_cut = float(d["r_cut"])
        self.dr = float(d["dr"]); self.drho = float(d["drho"])
        self.register_buffer("F_tab", d["F"].clone())
        self.register_buffer("rho_tab", d["rho"].clone())
        # LAMMPS funcfl: z2r(r) = 14.39965 * z_i(r) * z_j(r)  (= r*phi).
        # LAMMPS splines z2r and divides by r at eval — reproduce exactly.
        r_grid = torch.arange(d["Nr"], dtype=torch.float64) * self.dr
        rphi_tab = HARTREE_BOHR_TO_EV_A * d["z"] ** 2      # = r*phi(r)
        self.register_buffer("rphi_tab", rphi_tab)
        phi_tab = torch.zeros_like(d["z"])
        nz = r_grid > 0
        phi_tab[nz] = rphi_tab[nz] / r_grid[nz]
        self.register_buffer("phi_tab", phi_tab)          # reference only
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
        phi = self._phi(r); rho_p = self._rho(r)
        n = self.shell_n.unsqueeze(0)
        pair = 0.5 * (n * phi).sum(dim=-1)
        return pair + self._F((n * rho_p).sum(dim=-1))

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
            return a_g2[torch.arange(B, device=device), E2.argmin(dim=-1)]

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
        r_def = torch.einsum("bij,bnj->bni", F_mat, a0_b * vecs.unsqueeze(0))
        r_mag = torch.linalg.norm(r_def, dim=-1)
        mask = (r_mag < self.r_cut).to(r_mag.dtype)
        phi = self._phi(r_mag) * mask
        rho_pn = self._rho(r_mag) * mask
        return 0.5 * phi.sum(dim=-1) + self._F(rho_pn.sum(dim=-1))

    def elastic_constants(self, a0, eps=1e-3):
        # Cubic-spline interp (G1b) fixes the funcfl coarse-grid curvature
        # bias (old "M1"); FD is now eps-insensitive and small eps is best.
        return elastic_constants_cubic(
            a0, self.structure,
            energy_F_fn=lambda F: self._energy_F(a0, F), eps=eps)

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
            lattice_constant=a0, cohesive_energy=E_bulk, E_per_atom=E_bulk,
            density=rho_g,
            C11=elastic["C11"], C12=elastic["C12"], C44=elastic["C44"],
            bulk_modulus=elastic["BM"])


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    for elem, a_init in (("Cu", 3.62), ("Au", 4.08), ("Ag", 4.09),
                          ("Ni", 3.52), ("Pd", 3.89), ("Pt", 3.92)):
        path = os.path.join(_THIS, "..", "parameters", "eam_fs_tables", f"{elem}_u3.eam")
        if not os.path.exists(path): continue
        m = FoilesHoytEAM(path)
        out = m(torch.tensor([a_init], dtype=torch.float64))
        print(f"{elem}  a0={out['lattice_constant'].item():.4f}  Ec={out['cohesive_energy'].item():.3f}  "
              f"C11={out['C11'].item():.1f}  C12={out['C12'].item():.1f}  C44={out['C44'].item():.1f}  "
              f"B={out['bulk_modulus'].item():.1f}")
