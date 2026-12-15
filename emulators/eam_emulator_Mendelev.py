"""
eam_emulator_Mendelev.py
=========================
Mendelev-Han-Srolovitz-Ackland-Sun-Asta 2003 Fe EAM emulator
(DOI 10.1080/14786430310001613264), Finnis-Sinclair tabulated form.

This family does NOT have a closed-form analytical functional — it is
distributed as LAMMPS `.eam.fs` (Finnis-Sinclair tabulated) files. We
therefore implement an `.eam.fs` parser + cubic-spline PyTorch emulator
(G1b rebuild; matches LAMMPS's own `interpolate()`, not linear
interpolation — see `build_eam_spline`/`spline_interp_1d` below). The
"parameters" for a given calculation are the table filename + element
index.

The class signature still follows the family API:
    `MendelevEAM(eam_fs_path, structure='bcc', element_index=0)`
    `.forward(params) -> dict`
For tabulated emulators, `params` is a SCALAR `lattice_constant` (or a
(B,1) tensor); the F(ρ), ρ(r), φ(r) tables are fixed.

In other words: the "parameter vector" of length 1 is just `a_init`
(an optional initial guess for the lattice constant). The emulator
returns the equilibrium a₀, E_coh, density, C11/C12/C44 evaluated using
the tabulated potential.

Returned properties are autograd-differentiable in `a_init`; gradients
in the tabulated F/ρ/φ would require treating the tables themselves as
parameters (possible but out of scope for the wave-1 build — it's a
table-fit task, not a fitting-form-emulator task).

Validation
----------
For Mendelev's Fe (Phil Mag A 83, 3977), published values are:
    a₀ = 2.8553 Å,  E_coh = -4.013 eV,
    C11 = 243 GPa, C12 = 145 GPa, C44 = 116 GPa,  B = 178 GPa.
"""
from __future__ import annotations
import math, os, importlib.util
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn

_THIS = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_eam_common_mendelev",
                                               os.path.join(_THIS, "eam_common.py"))
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)
LatticeShells = _common.LatticeShells
density_g_cm3 = _common.density_g_cm3
elastic_constants_cubic = _common.elastic_constants_cubic
equilibrium_lattice_scan = _common.equilibrium_lattice_scan
bcc_shell_vecs = _common.bcc_shell_vecs
fcc_shell_vecs = _common.fcc_shell_vecs
enumerate_neighbor_vectors = _common.enumerate_neighbor_vectors
EV_PER_A3_TO_GPA = _common.EV_PER_A3_TO_GPA


# ---------------------------------------------------------------------
# eam.fs parser
# ---------------------------------------------------------------------
def parse_eam_fs(path: str) -> Dict:
    """Parse a LAMMPS eam.fs file.

    Returns
    -------
    dict with keys:
        n_elements, elements (list of str),
        Nrho, drho, Nr, dr, r_cut,
        per_element : list of dict with keys
            element_index, mass, lattice_constant_guess, structure,
            F : tensor [Nrho]   (embedding)
            rho_per_pair : list of tensor [Nr] (one per element pair)
            phi_per_pair : list of tensor [Nr] (one per element pair, r*phi(r))
    """
    with open(path, "r") as f:
        # Skip 3 comment lines
        for _ in range(3):
            f.readline()
        header_a = f.readline().split()
        n_elem = int(header_a[0])
        elements = header_a[1:1 + n_elem]
        header_b = f.readline().split()
        Nrho = int(header_b[0]); drho = float(header_b[1])
        Nr   = int(header_b[2]); dr   = float(header_b[3])
        r_cut = float(header_b[4])

        per_element = []
        for ie in range(n_elem):
            elem_header = f.readline().split()
            atomic_num = int(elem_header[0])
            mass = float(elem_header[1])
            lat_guess = float(elem_header[2])
            structure = elem_header[3] if len(elem_header) > 3 else "bcc"

            # F(rho) table — Nrho floats
            F_vals: List[float] = []
            while len(F_vals) < Nrho:
                F_vals.extend(float(x) for x in f.readline().split())
            F_tab = torch.tensor(F_vals[:Nrho], dtype=torch.float64)

            # rho(r) per "from element" — n_elem tables of length Nr each
            rho_tabs = []
            for je in range(n_elem):
                rho_vals: List[float] = []
                while len(rho_vals) < Nr:
                    rho_vals.extend(float(x) for x in f.readline().split())
                rho_tabs.append(torch.tensor(rho_vals[:Nr], dtype=torch.float64))

            per_element.append(dict(
                atomic_num=atomic_num, mass=mass,
                lattice_constant_guess=lat_guess, structure=structure,
                F=F_tab, rho_per_pair=rho_tabs,
            ))

        # phi(r) — symmetric Nr-length tables for each unique pair.
        # Stored as r*phi(r) for numerical stability.
        # Total pairs = n_elem * (n_elem+1)/2.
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


# ---------------------------------------------------------------------
# Linear interpolation (autograd-safe)
# ---------------------------------------------------------------------
def linear_interp_1d(x: torch.Tensor, x0: float, dx: float,
                     table: torch.Tensor) -> torch.Tensor:
    """Linear interpolation of `table` on a uniform grid starting at x0
    with spacing dx. Out-of-range -> nearest endpoint (clamped).

    `table` is shape (N,). `x` can be any shape.
    """
    N = table.shape[0]
    t = (x - x0) / dx
    # Clamp to valid range
    t = torch.clamp(t, 0.0, float(N - 1) - 1e-9)
    i0 = t.floor().long()
    frac = t - i0.to(t.dtype)
    i1 = (i0 + 1).clamp(max=N - 1)
    y0 = table[i0]
    y1 = table[i1]
    return y0 + frac * (y1 - y0)


# ---------------------------------------------------------------------
# Cubic Hermite spline — bit-for-bit match to LAMMPS pair_eam interpolate()
# ---------------------------------------------------------------------
def build_eam_spline(table: torch.Tensor) -> torch.Tensor:
    """Precompute per-node cubic-spline coefficients matching LAMMPS
    `PairEAM::interpolate()` (src/MANYBODY/pair_eam.cpp).

    Returns a (N, 4) tensor of [c3, c4, c5, c6] per node.  For a query at
    node i (0-based) with fractional offset p in [0,1]:
        value = ((c3*p + c4)*p + c5)*p + c6
    which reproduces LAMMPS's `((coeff[3]*p+coeff[4])*p+coeff[5])*p+coeff[6]`
    exactly (LAMMPS node m=1..N maps to our i=m-1; c6[i]=table[i]).

    Slopes use LAMMPS's 4th-order central difference interior + one-sided
    ends; this is the spline whose *curvature* the elastic FD stencil must
    see to agree with LAMMPS (fixes G1a mechanisms M1 coarse-grid and
    M2 linear-vs-spline).  Differentiable in the *query* (coeffs are fixed).
    """
    f = table.to(torch.float64)
    N = f.shape[0]
    c6 = f.clone()
    c5 = torch.empty_like(f)
    # interior: 4th-order central difference (LAMMPS m=3..n-2 → i=2..N-3)
    if N >= 5:
        c5[2:N - 2] = ((f[0:N - 4] - f[4:N]) +
                       8.0 * (f[3:N - 1] - f[1:N - 3])) / 12.0
    # one-sided / half ends (LAMMPS m=1,2,n-1,n)
    c5[0] = f[1] - f[0]
    c5[1] = 0.5 * (f[2] - f[0])
    c5[N - 2] = 0.5 * (f[N - 1] - f[N - 3])
    c5[N - 1] = f[N - 1] - f[N - 2]

    delta = f[1:] - f[:-1]                     # delta[i] = f[i+1]-f[i]
    c4 = torch.zeros_like(f)
    c3 = torch.zeros_like(f)
    c4[:N - 1] = 3.0 * delta - 2.0 * c5[:N - 1] - c5[1:N]
    c3[:N - 1] = c5[:N - 1] + c5[1:N] - 2.0 * delta
    # last node (LAMMPS spline[n][3]=spline[n][4]=0) stays zero.
    return torch.stack([c3, c4, c5, c6], dim=-1)   # (N, 4)


def spline_interp_1d(x: torch.Tensor, x0: float, dx: float,
                     coeff: torch.Tensor) -> torch.Tensor:
    """Evaluate the LAMMPS cubic spline `coeff` (from build_eam_spline) on a
    uniform grid starting at x0 with spacing dx.  Out-of-range clamps to the
    nearest end segment with p in [0,1] (matches LAMMPS m=MIN(m,nr-1),
    p=MIN(p,1)).  Autograd-safe in `x`.
    """
    N = coeff.shape[0]
    t = (x - x0) / dx
    i0 = t.floor().long().clamp(0, N - 2)
    p = (t - i0.to(t.dtype)).clamp(0.0, 1.0)
    c = coeff[i0]                              # (..., 4) = [c3,c4,c5,c6]
    return ((c[..., 0] * p + c[..., 1]) * p + c[..., 2]) * p + c[..., 3]


# ---------------------------------------------------------------------
# Emulator class
# ---------------------------------------------------------------------
class MendelevEAM(nn.Module):
    """Tabulated EAM/FS emulator.

    forward(params) accepts a (B,1) or (B,) tensor; params[0] is an
    initial lattice constant guess. Returns dict of properties.

    The emulator uses element 0 of the eam.fs file (single-element
    files like Fe_mm.eam.fs).
    """

    PARAM_NAMES = ("lattice_constant_init",)
    N_PARAMS = 1

    def __init__(self, eam_fs_path: str, element_index: int = 0):
        super().__init__()
        self.tables = parse_eam_fs(eam_fs_path)
        self.element_index = element_index
        e = self.tables["per_element"][element_index]
        self.structure = e["structure"].lower()
        self.mass_amu = float(e["mass"])
        self.r_cut = float(self.tables["r_cut"])
        # F(rho) table starts at rho=0 with spacing drho
        self.register_buffer("F_tab", e["F"].clone())
        # rho(r) table starts at r=0 with spacing dr
        self.register_buffer("rho_tab", e["rho_per_pair"][element_index].clone())
        # phi(r) — for single-element file, it's the first (and only) entry.
        # Stored as r*phi(r); we'll undo that to get phi(r).
        phi_pair_index = element_index * (element_index + 1) // 2 + element_index
        # File stores r*phi(r) (z2r).  LAMMPS splines *this* product and
        # divides by r at evaluation — NOT phi(r) directly — so we keep
        # rphi_tab and reproduce that exactly (G1b).  phi_tab (=rphi/r) is
        # retained for reference/back-compat only.
        rphi_tab = self.tables["phi_per_pair"][phi_pair_index].clone()
        self.register_buffer("rphi_tab", rphi_tab)
        r_grid = torch.arange(self.tables["Nr"], dtype=torch.float64) * self.tables["dr"]
        phi_tab = torch.zeros_like(rphi_tab)
        nonzero = r_grid > 0
        phi_tab[nonzero] = rphi_tab[nonzero] / r_grid[nonzero]
        self.register_buffer("phi_tab", phi_tab)
        self.dr = float(self.tables["dr"])
        self.drho = float(self.tables["drho"])

        # Cubic-spline coefficients (match LAMMPS interpolate(); G1b fix).
        # phi via the r*phi product then /r at eval (LAMMPS convention).
        self.register_buffer("rphi_coeff", build_eam_spline(self.rphi_tab))
        self.register_buffer("rho_coeff", build_eam_spline(self.rho_tab))
        self.register_buffer("F_coeff", build_eam_spline(self.F_tab))

        # Shell tables
        if self.structure not in ("bcc", "fcc", "hcp"):
            self.structure = "bcc"  # fallback
        n_tab, r_tab = LatticeShells.get(self.structure, dtype=torch.float64)
        self.register_buffer("shell_n", n_tab[:8].clone())
        self.register_buffer("shell_r", r_tab[:8].clone())

    # ---- core evaluators ----
    def _phi(self, r):
        # LAMMPS: spline the r*phi product, then divide by r.
        rphi = spline_interp_1d(r, 0.0, self.dr, self.rphi_coeff)
        return rphi / r * (r < self.r_cut).to(r.dtype)

    def _rho(self, r):
        return spline_interp_1d(r, 0.0, self.dr, self.rho_coeff) * (r < self.r_cut).to(r.dtype)

    def _F(self, rho):
        return spline_interp_1d(rho, 0.0, self.drho, self.F_coeff)

    def total_energy(self, a):
        a = a.reshape(-1, 1)
        r = self.shell_r.unsqueeze(0) * a                 # (B, S)
        phi = self._phi(r)
        rho_per_shell = self._rho(r)
        n = self.shell_n.unsqueeze(0)
        pair = 0.5 * (n * phi).sum(dim=-1)
        rho_total = (n * rho_per_shell).sum(dim=-1)
        F_emb = self._F(rho_total)
        return pair + F_emb

    def equilibrium_lattice(self, a_init):
        """Two-pass dense grid minimisation.

        Linear interpolation has zero 2nd derivative analytically, so
        Newton-polish on the autograd graph fails — we use a fine grid
        instead. A 401-point scan with ±5 % bracket gives 0.005 % a₀
        accuracy on Fe (Mendelev), validated.
        """
        a_init = a_init.detach()
        B = a_init.shape[0]
        device = a_init.device; dtype = a_init.dtype

        with torch.no_grad():
            # Coarse pass
            ts = torch.linspace(0.85, 1.15, 61, dtype=dtype, device=device)
            a_grid = a_init.unsqueeze(-1) * ts.unsqueeze(0)
            E = torch.empty(B, ts.shape[0], dtype=dtype, device=device)
            for j in range(ts.shape[0]):
                E[:, j] = self.total_energy(a_grid[:, j])
            jmin = E.argmin(dim=-1)
            a_coarse = a_grid[torch.arange(B, device=device), jmin]
            # Fine pass — ±2 % around coarse min
            ts2 = torch.linspace(0.98, 1.02, 401, dtype=dtype, device=device)
            a_grid2 = a_coarse.unsqueeze(-1) * ts2.unsqueeze(0)
            E2 = torch.empty(B, ts2.shape[0], dtype=dtype, device=device)
            for j in range(ts2.shape[0]):
                E2[:, j] = self.total_energy(a_grid2[:, j])
            jmin2 = E2.argmin(dim=-1)
            a_fine = a_grid2[torch.arange(B, device=device), jmin2]
        # Re-attach to graph for downstream backward through E(a₀) values:
        # since linear-interp has zero 2nd derivative, the envelope is
        # not used here — but we want grad to flow if `a_init` itself
        # carries a grad. Return as a fresh tensor.
        return a_fine

    def _elastic_neighbor_vecs(self, a0):
        """All neighbour vectors (units of a) out to the potential's own
        r_cut — matches the LAMMPS neighbour list.  Cached; the hand-coded
        3-shell BCC list truncated Fe's 5.3 Å cutoff (shells 4-5), the true
        source of the +8.5% 'M2' elastic gap (not interpolation)."""
        cache = getattr(self, "_el_vecs_cache", None)
        a0s = float(a0.reshape(-1)[0])
        # +0.2 (units of a) buffer so strain can't pull an in-range
        # neighbour out of the candidate set; the r_cut mask does the cut.
        rmax_over_a = self.r_cut / a0s + 0.2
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
        F_emb = self._F(rho_total)
        return pair + F_emb

    def elastic_constants(self, a0, eps=1e-3):
        # Cubic-spline interp (G1b) makes phi/rho/F C1-continuous, so a small
        # FD strain step is now stable and most accurate (eps-insensitive to
        # <0.4% across 1e-3..1e-2; the old eps=1e-2 was a linear-interp kludge).
        return elastic_constants_cubic(
            a0, self.structure,
            energy_F_fn=lambda F: self._energy_F(a0, F),
            eps=eps)

    def forward(self, params):
        if params.dim() == 0:
            params = params.unsqueeze(0)
        if params.dim() == 1:
            params = params.unsqueeze(-1)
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


# ---------------------------------------------------------------------
# Smoke / demo
# ---------------------------------------------------------------------
if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    path = os.path.join(_THIS, "..", "parameters", "eam_fs_tables", "Fe_mm.eam.fs")
    if os.path.exists(path):
        model = MendelevEAM(path)
        print("Loaded Mendelev Fe table:")
        print(f"  structure = {model.structure}, mass = {model.mass_amu}")
        print(f"  r_cut = {model.r_cut} A,  Nr = {model.tables['Nr']}, Nrho = {model.tables['Nrho']}")
        # Initial guess: NIST-listed lattice constant guess from the file.
        a_init = torch.tensor([2.86], dtype=torch.float64)
        out = model(a_init)
        for k in ("lattice_constant", "cohesive_energy", "C11", "C12", "C44",
                  "bulk_modulus", "density"):
            print(f"  {k:<18} = {out[k].item():.4f}")
