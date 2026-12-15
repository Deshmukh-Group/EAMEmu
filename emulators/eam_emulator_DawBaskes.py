"""
eam_emulator_DawBaskes.py
=========================
Daw & Baskes 1984 EAM for fcc Ni and Pd — the foundational EAM paper.
Source: M. S. Daw and M. I. Baskes, *Phys. Rev. B* **29**, 6443 (1984).
DOI: 10.1103/PhysRevB.29.6443

Built from the PRIMARY SOURCE, and from it alone:

  * **Table II** — the spline knots (positions + values) that *define* F(rho)
    and Z(r) for both Ni and Pd, together with their boundary conditions
    (Z' = 0 at both ends; F'' = 0 at both ends) and the equilibrium
    densities rho_bar = 0.028 55 A^-3 (Ni) / 0.015 18 A^-3 (Pd).
  * **Table V** — the Clementi (Ref. 32) Slater coefficients (n_i, zeta_i, C_i)
    for the s- and d-like atomic densities, plus N = 10, Ns(Ni) = 0.85,
    Ns(Pd) = 0.65.
  * **Table I** — the paper's own *calculated* ("Fit") column, used here as the
    validation target (never as an input).

RETRACTION (2026-07-17)
-----------------------
This module previously **re-exported `FoilesHoytEAM`** (the 1986 fit) and
justified the substitution with:

    "the 1984 standalone numerical fit is not separately archived"

That claim is **false**, and it is retracted. It rested on the true but
irrelevant fact that *NIST IPR* ships no `.eam` table for the 1984 fit. An
external repository's gap is not evidence of irrecoverability: the **paper
archives its own functions**. Tables II and V together specify F, Z *and*
rho^a completely, so the 1984 potential is reconstructible in closed form with
no external dependency. It is now reconstructed here.

This was the **fifth** "disclosed potential limitation" in this family to turn
out to be our own defect (after Foiles-Baskes-Daw, Zhou-Foster-Sills,
2NN-MEAM and Johnson-Oh). Same root cause every time: a limitation was written
down *before* a bug hunt was run, which retired the investigation.
See `validation/DawBaskes_validation.md` and the vault note
`wiki/False Disclosures Across Five Families.md`.

Model
-----
    E_tot = sum_i F(rho_i) + 1/2 sum_{i/=j} phi(r_ij)
    rho_i = sum_{j/=i} rho^a(r_ij)
    phi(r) = e^2 Z(r)^2 / r                       (e^2 = 14.399645 eV*A)
    rho^a(r) = Ns*rho_s^a(r) + (N - Ns)*rho_d^a(r)
    rho_s^a(r) = |sum_i C_i R_i(r)|^2 / 4pi
    R_i(r) = (2 zeta_i)^(n_i + 1/2) / sqrt((2 n_i)!) * r^(n_i - 1) * exp(-zeta_i r)

Z(r) vanishes at r_cut = 0.85 a0 *with zero slope*, which makes phi C^2 there —
the paper's Z' = 0 boundary condition is exactly what makes the cutoff smooth
(phi = e^2 Z^2/r, so phi, phi' and phi'' all vanish when Z = Z' = 0).
For Ni, r_cut = 2.992 A: the pair term reaches the **first shell only**
(2.489 A); the second shell (3.52 A) is outside. All cohesion beyond the first
shell comes through rho^a, which is not cut off by the model.

Parameters (differentiable)
---------------------------
PARAM_NAMES exposes the **free spline knot values** — the quantities the fit
actually determines — so d(property)/d(knot) is available for parameter scans:

    a0_init : Newton start for the equilibrium lattice (not a potential param)
    Z_043, Z_065, Z_071 : Z(r) at r = 0.43 a0, 0.65 a0, 0.71 a0
    F_05, F_10, F_20    : F(rho) at rho = 0.5, 1.0, 2.0 rho_bar

Held fixed by physics/construction (not fitted): Z(0) = atomic number,
Z(0.85 a0) = 0, F(0) = 0, F(2.3 rho_bar) = 0.

Validation (vs Table I's own *Fit* column — see validation/DawBaskes_validation.md)
----------------------------------------------------------------------------------
    Ni : a0 -0.02%, E_s -0.01%, C11 +0.76%, C12 +1.07%, C44 +0.28%
    Pd : a0 +0.01%, E_s +0.03%, C11 +0.52%, C12 +0.37%, C44 +0.75%

The sub-0.05% agreement on a0 and E_s is reference-free corroboration: F, Z and
rho^a come from three independent tables and must all be right simultaneously.
The ~1% Cij residual is **the paper's own reporting precision, not an error**:
Table II gives the two knots that straddle the first shell (0.65 a0 -> 0.294,
0.71 a0 -> 0.137) to only three significant figures, and the first neighbour
sits at 0.7071 a0, right between them. Perturbing each knot by its rounding
half-width (+-0.0005) moves Ni C11 over [238.3, 260.2] GPa — a band that
*contains* the paper's 243.8. So Cij simply cannot be pinned tighter than about
+-4% from Table II as published. This is a disclosure made *after* a bug hunt,
with a quantitative test behind it.
"""
from __future__ import annotations
import math, os, importlib.util
from typing import Dict

import torch
import torch.nn as nn

_THIS = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "_eam_common_db", os.path.join(_THIS, "eam_common.py"))
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)
density_g_cm3 = _common.density_g_cm3
enumerate_neighbor_vectors = _common.enumerate_neighbor_vectors

E2_EV_A = 14.399645          # e^2 in eV*Angstrom
EV_PER_A3_TO_GPA = 160.21766208
N_OUTER = 10.0               # Table V: N = 10 for both Ni and Pd

# ---------------------------------------------------------------- Table V
# element -> {'s': [(n_i, zeta_i [A^-1], C_i)], 'd': [...], 'Ns': ...}
CLEMENTI: Dict[str, Dict] = {
    "Ni": {
        "s": [(1, 54.88885, -0.00389), (1, 38.48431, -0.02991),
              (2, 27.42703, -0.03189), (2, 20.88204,  0.15289),
              (3, 10.95707, -0.20048), (3,  7.31958, -0.05423),
              (4,  3.92650,  0.49292), (4,  2.15289,  0.61875)],
        "d": [(3, 12.67582,  0.42120), (3,  5.43253,  0.70658)],
        "Ns": 0.85,
    },
    "Pd": {
        "s": [(1, 89.21928, -0.00071), (1, 61.90983,  0.02424),
              (2, 40.12741,  0.16808), (2, 38.42703, -0.24234),
              (3, 26.92741, -0.01686), (3, 18.39798,  0.19178),
              (4, 10.68346, -0.27759), (4,  7.24112, -0.02257),
              (5,  4.20229,  0.55209), (5,  2.33989,  0.57052)],
        "d": [(3, 29.86560, -0.08721), (3, 16.80195, -0.23876),
              (4,  9.02038,  0.57074), (4,  4.67147,  0.58201)],
        "Ns": 0.65,
    },
}

# --------------------------------------------------------------- Table II
Z_KNOT_FRAC = (0.0, 0.43, 0.65, 0.71, 0.85)      # r / a0  (element 0 is r = 0)
F_KNOT_FRAC = (0.0, 0.5, 1.0, 2.0, 2.3)          # rho / rho_bar

TABLE_II = {
    "Ni": dict(a0=3.52, rho_bar=0.02855, Z0=28.0,
               Z=(28.0, 5.054, 0.294, 0.137, 0.0),
               F=(0.0, -3.586, -5.148, -3.407, 0.0), mass=58.6934),
    "Pd": dict(a0=3.89, rho_bar=0.01518, Z0=46.0,
               Z=(46.0, 6.658, 0.298, 0.153, 0.0),
               F=(0.0, -3.117, -4.697, -3.015, 0.0), mass=106.42),
}


def _slater_R(n: int, zeta: float, r: torch.Tensor) -> torch.Tensor:
    """Normalized Slater radial function R_i(r) (Table V)."""
    pref = (2.0 * zeta) ** (n + 0.5) / math.sqrt(float(math.factorial(2 * n)))
    return pref * r ** (n - 1) * torch.exp(-zeta * r)


def _rho_shell(orbitals, r: torch.Tensor) -> torch.Tensor:
    s = torch.zeros_like(r)
    for (n, zeta, c) in orbitals:
        s = s + c * _slater_R(n, zeta, r)
    return s * s / (4.0 * math.pi)


def atomic_density(element: str, r: torch.Tensor) -> torch.Tensor:
    """rho^a(r) = Ns rho_s^a + (N - Ns) rho_d^a  (Table V). Reference-free:
    its fcc lattice sum at the paper's a0 reproduces the paper's rho_bar to
    5 significant figures (Ni 0.028550 vs 0.02855)."""
    d = CLEMENTI[element]
    ns = d["Ns"]
    return ns * _rho_shell(d["s"], r) + (N_OUTER - ns) * _rho_shell(d["d"], r)


def _spline_system(x, bc: str) -> torch.Tensor:
    """Inverse of the cubic-spline moment matrix. Depends only on the knot
    POSITIONS, so it is built once; the moments stay linear in the knot values
    and therefore differentiable w.r.t. them."""
    n = len(x) - 1
    h = [x[i + 1] - x[i] for i in range(n)]
    A = torch.zeros(n + 1, n + 1, dtype=torch.float64)
    for i in range(1, n):
        A[i, i - 1] = h[i - 1]
        A[i, i] = 2.0 * (h[i - 1] + h[i])
        A[i, i + 1] = h[i]
    if bc == "natural":                       # F'' = 0 at both ends
        A[0, 0] = 1.0
        A[n, n] = 1.0
    elif bc == "clamped":                     # Z' = 0 at both ends
        A[0, 0] = 2.0 * h[0]; A[0, 1] = h[0]
        A[n, n - 1] = h[n - 1]; A[n, n] = 2.0 * h[n - 1]
    else:
        raise ValueError(bc)
    return torch.linalg.inv(A)


def _spline_rhs(x, y: torch.Tensor, bc: str) -> torch.Tensor:
    """RHS of the moment equations. y: (B, n+1) -> (B, n+1)."""
    n = len(x) - 1
    h = [x[i + 1] - x[i] for i in range(n)]
    cols = []
    for i in range(n + 1):
        if 1 <= i <= n - 1:
            cols.append(6.0 * ((y[:, i + 1] - y[:, i]) / h[i]
                               - (y[:, i] - y[:, i - 1]) / h[i - 1]))
        elif i == 0:
            cols.append(torch.zeros_like(y[:, 0]) if bc == "natural"
                        else 6.0 * ((y[:, 1] - y[:, 0]) / h[0]))   # dy0 = 0
        else:
            cols.append(torch.zeros_like(y[:, 0]) if bc == "natural"
                        else -6.0 * ((y[:, n] - y[:, n - 1]) / h[n - 1]))
    return torch.stack(cols, dim=-1)


def _spline_eval(x, y: torch.Tensor, M: torch.Tensor,
                 t: torch.Tensor) -> torch.Tensor:
    """Evaluate a cubic spline. x: (n+1,) positions; y, M: (B, n+1);
    t: (B, K) -> (B, K). Differentiable in both t and y."""
    xs = torch.as_tensor(x, dtype=t.dtype, device=t.device)
    n = len(x) - 1
    idx = torch.clamp(torch.bucketize(t, xs) - 1, 0, n - 1)     # (B, K)
    xi = xs[idx]
    xi1 = xs[idx + 1]
    h = xi1 - xi
    Mi = torch.gather(M, 1, idx)
    Mi1 = torch.gather(M, 1, idx + 1)
    yi = torch.gather(y, 1, idx)
    yi1 = torch.gather(y, 1, idx + 1)
    a1 = xi1 - t
    a2 = t - xi
    return (Mi * a1 ** 3 / (6 * h) + Mi1 * a2 ** 3 / (6 * h)
            + (yi / h - Mi * h / 6) * a1
            + (yi1 / h - Mi1 * h / 6) * a2)


class DawBaskesEAM(nn.Module):
    """Daw-Baskes 1984 EAM for fcc Ni / Pd, reconstructed from Tables II + V."""

    PARAM_NAMES = ("a0_init", "Z_043", "Z_065", "Z_071",
                   "F_05", "F_10", "F_20")
    N_PARAMS = 7

    # rho^a is not cut off by the model; 2.4 a0 (~8.4 A for Ni) puts the
    # truncated tail at ~1e-10 of rho_bar, i.e. below float64 relevance.
    RHO_CUT_OVER_A0 = 2.4

    def __init__(self, element: str = "Ni"):
        super().__init__()
        if element not in TABLE_II:
            raise ValueError(f"Daw-Baskes 1984 covers Ni and Pd only, not "
                             f"{element!r} (see Tables I/II/V).")
        self.element = element
        self.structure = "fcc"
        t = TABLE_II[element]
        self.a0_ref = t["a0"]
        self.rho_bar = t["rho_bar"]
        self.mass_amu = t["mass"]
        self.Z0 = t["Z0"]
        self.zx = [f * self.a0_ref for f in Z_KNOT_FRAC]     # absolute A
        self.fx = [f * self.rho_bar for f in F_KNOT_FRAC]    # absolute A^-3
        self.r_cut_phi = self.zx[-1]
        self.register_buffer("_zAinv", _spline_system(self.zx, "clamped"))
        self.register_buffer("_fAinv", _spline_system(self.fx, "natural"))
        self._vecs = None

    # -- defaults straight out of Table II -------------------------------
    def default_params(self) -> torch.Tensor:
        t = TABLE_II[self.element]
        return torch.tensor([[self.a0_ref, t["Z"][1], t["Z"][2], t["Z"][3],
                              t["F"][1], t["F"][2], t["F"][3]]],
                            dtype=torch.float64, device=self._zAinv.device)

    def _unpack(self, p: torch.Tensor):
        zy = torch.stack([torch.full_like(p[:, 1], self.Z0), p[:, 1], p[:, 2],
                          p[:, 3], torch.zeros_like(p[:, 1])], dim=-1)
        fy = torch.stack([torch.zeros_like(p[:, 4]), p[:, 4], p[:, 5], p[:, 6],
                          torch.zeros_like(p[:, 4])], dim=-1)
        zM = _spline_rhs(self.zx, zy, "clamped") @ self._zAinv.T
        fM = _spline_rhs(self.fx, fy, "natural") @ self._fAinv.T
        return zy, zM, fy, fM

    def _Z(self, r, zy, zM):
        rc = torch.clamp(r, max=self.r_cut_phi)
        z = _spline_eval(self.zx, zy, zM, rc)
        return torch.where(r <= self.r_cut_phi, z, torch.zeros_like(z))

    def _phi(self, r, zy, zM):
        return E2_EV_A * self._Z(r, zy, zM) ** 2 / r

    def _F(self, rho, fy, fM):
        rmax = self.fx[-1]
        f = _spline_eval(self.fx, fy, fM, torch.clamp(rho, max=rmax))
        # Table II: "For rho > 2.3 rho_bar, a linear extrapolation is performed
        # based on the slope at the last knot."
        h = self.fx[-1] - self.fx[-2]
        i = len(self.fx) - 2
        slope = ((fy[:, i + 1] - fy[:, i]) / h
                 + h * (2 * fM[:, i + 1] + fM[:, i]) / 6.0)
        lin = fy[:, i + 1:i + 2] + slope.unsqueeze(-1) * (rho - rmax)
        return torch.where(rho <= rmax, f, lin)

    def _neighbor_vecs(self):
        if self._vecs is None:
            self._vecs = enumerate_neighbor_vectors(
                self.structure, self.RHO_CUT_OVER_A0)["vecs"]
        return self._vecs

    def total_energy(self, a0, p, F_mat=None):
        zy, zM, fy, fM = self._unpack(p)
        vecs = self._neighbor_vecs().to(dtype=p.dtype, device=p.device)
        v = a0.reshape(-1, 1, 1) * vecs.unsqueeze(0)
        if F_mat is not None:
            v = torch.einsum("bij,bnj->bni", F_mat, v)
        r = torch.linalg.norm(v, dim=-1)
        pair = 0.5 * self._phi(r, zy, zM).sum(dim=-1)
        rho = atomic_density(self.element, r).sum(dim=-1, keepdim=True)
        return pair + self._F(rho, fy, fM).squeeze(-1)

    def equilibrium_lattice(self, p):
        a = p[:, 0].clone()
        for _ in range(40):                    # detached Newton
            ad = a.detach().requires_grad_(True)
            E = self.total_energy(ad, p).sum()
            g, = torch.autograd.grad(E, ad, create_graph=True)
            h, = torch.autograd.grad(g.sum(), ad)
            a = (ad - g.detach() / h.abs().clamp(min=1e-8)).detach()
        # one differentiable step so da0/dparams flows
        ad = a.requires_grad_(True)
        E = self.total_energy(ad, p).sum()
        g, = torch.autograd.grad(E, ad, create_graph=True)
        h, = torch.autograd.grad(g.sum(), ad, create_graph=True)
        return ad - g / h.abs().clamp(min=1e-8)

    def elastic_constants(self, a0, p, eps=1e-4):
        B = a0.shape[0]
        eye = torch.eye(3, dtype=p.dtype, device=p.device).expand(B, 3, 3)

        def E_of(mat):
            return self.total_energy(a0, p, F_mat=eye + mat)

        def d2(build):
            e1 = E_of(build(eps)); e0 = E_of(build(0.0)); e2 = E_of(build(-eps))
            return (e1 - 2 * e0 + e2) / eps ** 2

        def m(i, j, e):
            z = torch.zeros(B, 3, 3, dtype=p.dtype, device=p.device)
            z[:, i, j] = e
            return z

        ex = lambda e: m(0, 0, e)
        exy = lambda e: m(0, 0, e) + m(1, 1, e)
        sh = lambda e: m(0, 1, e) + m(1, 0, e)

        Om = a0 ** 3 / 4.0                     # fcc volume per atom
        C11 = d2(ex) / Om * EV_PER_A3_TO_GPA
        Cxy = d2(exy) / Om * EV_PER_A3_TO_GPA  # 2*C11 + 2*C12
        C12 = (Cxy - 2.0 * C11) / 2.0
        C44 = d2(sh) / Om * EV_PER_A3_TO_GPA / 4.0
        BM = (C11 + 2.0 * C12) / 3.0
        return dict(C11=C11, C12=C12, C44=C44, BM=BM)

    # ------------------------------------------------------------------
    # Surface energies + vacancy formation energy
    # ------------------------------------------------------------------
    # Reuse the potential-agnostic machinery in eam_common; this family only
    # supplies the single-atom EAM energy (`energy_of_neighbors`) and its
    # factored form (`_pair_terms`).  Daw-Baskes is FCC-only (Ni, Pd), and all
    # geometry is dispatched on `self.structure` == "fcc" inside eam_common, so
    # no nearest-neighbour distance is hard-coded here.  The neighbour radius
    # is pinned to this family's own RHO_CUT_OVER_A0 (2.4) so the slab / vacancy
    # neighbour set is byte-identical to the one `total_energy` sums over -- the
    # bulk-reference self-consistency the zero-vacuum control checks.
    def energy_of_neighbors(self, a0, u, p, C=None):
        """Per-atom EAM energy (eV) of ONE atom with neighbour vectors ``u``.

        ``u`` is (Nk,3) in units of ``a`` (shared across the bird batch); the
        return is (B,).  Same sum as ``total_energy`` but over an explicit
        (possibly truncated) neighbour set, so a broken bond is handled by
        dropping its vector.  ``C`` is accepted and ignored for signature parity
        with the flagship."""
        if p.dim() == 1:
            p = p.unsqueeze(0)
        zy, zM, fy, fM = self._unpack(p)
        v = a0.reshape(-1, 1, 1) * u.unsqueeze(0)                  # (B,Nk,3)
        r = torch.linalg.norm(v, dim=-1)                          # (B,Nk)
        pair = 0.5 * self._phi(r, zy, zM).sum(dim=-1)             # (B,)
        rho = atomic_density(self.element, r).sum(dim=-1, keepdim=True)  # (B,1)
        return pair + self._F(rho, fy, fM).squeeze(-1)

    def _pair_terms(self, p, C=None, detach: bool = False):
        """Closure factory consumed by eam_common.vacancy_formation_relaxed.

        Returns ``(pair_terms, embedding)`` where
            pair_terms(a, r) -> (phi, f_e)   both (B,M)
            embedding(rho)   -> (B,A)        the F(rho) branch
        ``detach=True`` cuts the parameter graph for the relaxation phase."""
        if p.dim() == 1:
            p = p.unsqueeze(0)
        if detach:
            p = p.detach()
        zy, zM, fy, fM = self._unpack(p)

        def pair_terms(a, r):
            return self._phi(r, zy, zM), atomic_density(self.element, r)

        return pair_terms, lambda rho: self._F(rho, fy, fM)

    def _closures(self, p):
        import types as _types
        return _types.SimpleNamespace(
            energy_of_neighbors=lambda a0, u: self.energy_of_neighbors(a0, u, p))

    def surface_energies_slab(self, a0, E_per_atom_bulk, p, C=None, n_layers=10):
        """Unrelaxed multi-layer slab S100/S110/S111 (mJ/m^2) via eam_common.

        FCC-dispatched; the correct-ordering method (the 1-atom half-space model
        mis-orders the FCC facets)."""
        return _common.surface_energies_slab(
            self._closures(p), a0, E_per_atom_bulk, self.structure,
            n_layers=n_layers, rmax_over_a=self.RHO_CUT_OVER_A0)

    def surface_energies_slab_relaxed(self, a0, E_per_atom_bulk, p, C=None,
                                      n_layers=10, n_relax=2):
        """Relaxed multi-layer slab S100/S110/S111 (mJ/m^2) via the family-agnostic
        relaxer in eam_common.

        Drives the SAME factored-closure factory ``_pair_terms(detach) ->
        (pair_terms, embedding)`` the relaxed vacancy uses, so this is the
        flagship's ``newton`` method applied to the Daw-Baskes energy form
        (bit-identical on FCC in test_surface_relaxed_unify.py). FCC-dispatched;
        uses this family's own ``RHO_CUT_OVER_A0`` neighbour cutoff."""
        return _common.surface_energies_slab_relaxed(
            lambda detach: self._pair_terms(p, detach=detach),
            a0, E_per_atom_bulk, self.structure,
            n_layers=n_layers, n_relax=n_relax,
            rmax_over_a=self.RHO_CUT_OVER_A0)

    def surface_energies_halfspace(self, a0, E_per_atom_bulk, p, C=None):
        """Unrelaxed 1-atom half-space S(hkl) (mJ/m^2). Provided for parity;
        mis-orders the FCC facets, so it must not be the default."""
        dtype, device = a0.dtype, a0.device
        s = self.structure
        all_vecs = _common.all_neighbor_vectors(
            s, rmax_over_a=self.RHO_CUT_OVER_A0, dtype=dtype).to(device)
        out = {}
        for key, (ndir, area_units) in _common.SURFACE_GEOMETRY[s].items():
            nhat = torch.tensor(ndir, dtype=dtype, device=device)
            nhat = nhat / torch.linalg.norm(nhat)
            proj = (all_vecs * nhat.unsqueeze(0)).sum(dim=-1)
            kept = all_vecs[proj > -1e-6]
            E_half = self.energy_of_neighbors(a0, kept, p)
            A_atom = area_units * a0 ** 2
            out[key] = (E_half - E_per_atom_bulk) / A_atom * _common.EV_PER_A2_TO_MJ_PER_M2
        return out

    def vacancy_formation_energy(self, a0, E_per_atom_bulk, p, C=None):
        """Unrelaxed vacancy formation energy (eV), batched over birds."""
        return _common.vacancy_formation_unrelaxed(
            lambda a, u: self.energy_of_neighbors(a, u, p),
            a0, E_per_atom_bulk, self.structure,
            rmax_over_a=self.RHO_CUT_OVER_A0, dtype=a0.dtype)

    def vacancy_formation_energy_relaxed(self, a0, E_per_atom_bulk, p, C=None,
                                         L: int = 6, n_steps: int = 60,
                                         reduced: bool = False):
        """Relaxed VFE (eV) + convergence info via eam_common's L^3 supercell.

        reduced=True routes to the symmetry-reduced relaxer (fcc only here,
        ~8x faster, agrees with the full path to <1e-12 eV -- the campaign
        inner-loop path). Default False = full DOF, unchanged.
        """
        relaxer = (_common.vacancy_formation_relaxed_reduced if reduced
                   else _common.vacancy_formation_relaxed)
        return relaxer(
            lambda detach: self._pair_terms(p, detach=detach),
            a0, E_per_atom_bulk, self.structure,
            L=L, rmax_over_a=self.RHO_CUT_OVER_A0,
            n_steps=n_steps, dtype=a0.dtype)

    def forward(self, params, surface_method: str = "slab_unrel"):
        p = params.to(dtype=torch.float64)
        if p.dim() == 1:
            p = p.unsqueeze(0)
        a0 = self.equilibrium_lattice(p)
        E = self.total_energy(a0, p)
        el = self.elastic_constants(a0, p)

        # Surfaces -- default to the multi-layer slab, never a silent halfspace
        # (halfspace inverts the FCC facet ordering).
        if surface_method == "slab_unrel":
            surf = self.surface_energies_slab(a0, E, p)
        elif surface_method in ("newton", "slab_relaxed"):
            surf = self.surface_energies_slab_relaxed(a0, E, p)
        elif surface_method == "halfspace":
            surf = self.surface_energies_halfspace(a0, E, p)
        else:
            raise ValueError(
                f"Unknown surface_method={surface_method!r}; this family reuses "
                "eam_common and supports {'slab_unrel','newton'/'slab_relaxed',"
                "'halfspace'}. 'newton' drives eam_common's family-agnostic "
                "relaxed slab through this family's closures (proven bit-identical "
                "to the flagship in test_surface_relaxed_unify.py).")

        E_vac = self.vacancy_formation_energy(a0, E, p)

        return dict(lattice_constant=a0, cohesive_energy=E, E_per_atom=E,
                    density=density_g_cm3(self.structure, a0, self.mass_amu),
                    C11=el["C11"], C12=el["C12"], C44=el["C44"],
                    bulk_modulus=el["BM"],
                    S100=surf["S100"], S110=surf["S110"], S111=surf["S111"],
                    E_vac_unrelaxed=E_vac)


__all__ = ["DawBaskesEAM", "atomic_density", "CLEMENTI", "TABLE_II"]


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    # Table I, the paper's own *calculated* column (Cij: 1e12 dyn/cm^2 -> GPa)
    FIT = {"Ni": dict(a0=3.52, E_s=4.45, C11=243.8, C12=150.6, C44=127.8),
           "Pd": dict(a0=3.89, E_s=3.91, C11=230.5, C12=180.3, C44=75.5)}
    print(f"{'el':<3} {'prop':>5} {'emulator':>9} {'paperFit':>9} {'err%':>7}")
    for el in ("Ni", "Pd"):
        mdl = DawBaskesEAM(el)
        out = mdl(mdl.default_params())
        got = dict(a0=out["lattice_constant"].item(),
                   E_s=-out["cohesive_energy"].item(),
                   C11=out["C11"].item(), C12=out["C12"].item(),
                   C44=out["C44"].item())
        for k, want in FIT[el].items():
            print(f"{el:<3} {k:>5} {got[k]:9.3f} {want:9.3f} "
                  f"{100 * (got[k] - want) / want:7.2f}")
