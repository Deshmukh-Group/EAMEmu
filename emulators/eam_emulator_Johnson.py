"""
eam_emulator_Johnson.py
=========================
Johnson-Oh 1989 analytic EAM for bcc metals — the REAL model, rebuilt from the
primary source.

Source (potential): R. A. Johnson & D. J. Oh, "Analytic embedded atom method
model for bcc metals", *J. Mater. Res.* **4**, 1195 (1989).
Local copy: `literature/johnson1989.pdf`. Every equation below was read
**visually at 400-450 dpi** from that PDF; the ABBYY OCR text layer mangles
every displayed equation and must not be used.

--------------------------------------------------------------------------
RETRACTION (2026-07-17) — what this file used to be
--------------------------------------------------------------------------
The previous version of this file (dated G1c, 2026-07-15) claimed to be a
"real implementation of the Johnson-Oh 1989 analytic BCC EAM" but in fact
implemented an **exponential density + modified-Rose pair potential**, taken not
from Johnson-Oh 1989 but from a secondary source (Agunbiade et al., *IOSR-JEN*
**8**(1), 75 (2018)). That is the functional form of Johnson's **1988 fcc**
model (*Phys. Rev. B* **37**, 3924).

Johnson & Oh wrote the 1989 paper specifically to *replace* that form for bcc.
Their Summary (p.1201) says so in as many words:

    "The analytic form developed for fcc metals[3] is based on exponential
     (or power-law) functions and is unsatisfactory for bcc metals."

    ([3] = R. A. Johnson, Phys. Rev. B 37, 3924 (1988) — the form we had.)

The old file then reported the resulting bad C11/C12/C44 (Mo came out with
C11 < C12, i.e. a *negative* C') and **disclosed it as a physics limitation**:

    "A 2-shell central-force EAM has only two independent elastic degrees of
     freedom -- the bulk modulus B and a single shear modulus ... individual
     Cij are not reproduced ... It is disclosed, not fixed."

**Every clause of that is false.**
  * The paper's Abstract: "The parameters in the model are determined from the
    cohesive energy, the equilibrium lattice constant, **the three elastic
    constants**, and the unrelaxed vacancy formation energy."
  * A bcc cubic crystal has **three** independent elastic constants, and this
    model fits all three *exactly*: {B, G, A} <-> {C11, C12, C44} is a
    bijection (see `cij_from_BGA` below).
  * An EAM is **not** a central-force pair model: F''(rho_e) != 0 contributes to
    B (Eq. 13) and breaks the Cauchy relation. That is the entire point of the
    embedding term.
  * The bad Cij were an artifact of the wrong functional form — a **defect**,
    not a limitation. A wrong form is a defect.

See `wiki/False Disclosures Across Five Families.md`. This was the fourth and
last of them.

--------------------------------------------------------------------------
THE MODEL (all equation numbers are Johnson & Oh 1989)
--------------------------------------------------------------------------
The model is defined in **normalized form**: dF/drho|_e = 0, so phi is the
*effective* two-body potential and the shear moduli depend on phi alone.
First and second neighbours only (Z1=8 at r1e, Z2=6 at r2e=S*r1e, S=2/sqrt(3)),
with a smooth cutoff between the 2nd and 3rd neighbour shells.

Physical inputs (the paper's own list, p.1197): the atomic volume Omega, the
cohesive energy Ec, the bulk modulus B, the Voigt average shear modulus
G = (3C + 2C')/5, the anisotropy ratio A = C/C' (C = C44, C' = (C11-C12)/2),
the unrelaxed vacancy formation energy E_1v^UF, and the density exponent beta.

  pair potential, a CUBIC in the 1st-2nd neighbour range (Eq. 5):
      phi(r) = K3*(r/r1e - 1)^3 + K2*(r/r1e - 1)^2 + K1*(r/r1e - 1) + K0

  with, for S = r2e/r1e (Eqs. 6-9):
      K3 = -15*Omega*G/(3A+2) * ( 3/4*A - 1/2*S )
      K2 = -15*Omega*G/(3A+2) * ( 15/16*A - 3/4*S - 9/8*A*S + 7/8 )
      K1 = -15*Omega*G/(3A+2) * ( 21/8*A - 3/2*S - 9/4*A*S + 7/4 )
         = -15*Omega*G * ( 7/8 - 3/4*S )                      <- Eq. 8 prints both
      K0 = -15*Omega*G/(3A+2) * ( 201/112*A - 27/28*S - 87/56*A*S + 187/168 )
           - 1/7 * E_1v^UF

  electron density — a POWER term, not an exponential (Eq. 17):
      f(r) = f_e * (r1e/r)^beta

  embedding function, the m=n limit of the general Eq. (10) form (Eq. 20):
      F(rho) = -(Ec - E_1v^UF) * [1 - ln((rho/rho_e)^n)] * (rho/rho_e)^n
      F0 = -(Ec - E_1v^UF)   (Eq. 14),   F1 = 0   (Eq. 15)
      n*m*beta^2 = K^2 = (9*Omega*B - 15*Omega*G)/(Ec - E_1v^UF)   (Eqs. 18, 19)
      with m = n  =>  n = K/beta

  short-range stiffening, for r < r1e only (Eq. 23):
      phi_a(r) = phi(r) + k_a*[phi(r) - phi(r1e)]*(r/r1e - 1)^2
      k_a = 4.5*(1 + 4/(A - 0.1))
    NOTE this is elastically INERT by construction: at r=r1e the added term and
    its first AND second derivatives all vanish (the bracket is phi-phi(r1e)=0
    there), so stiffening changes the EOS under compression without perturbing
    the a0/Ec/Cij fit. Verified by `tests/test_Johnson.py::test_stiffening_inert`.

  smooth cubic cutoff, applied to BOTH phi and f (p.1197):
      r_i = r2e + k_i*(r3e - r2e),  i = s or c;  k_s = 0.1, k_c = 0.5
    A Hermite cubic matches value+slope at r_s and goes to zero value+slope at
    r_c. With S=2/sqrt(3) and S3=2*sqrt(2)/sqrt(3):
      r2e = 1.15470*r1e  <  r_s = 1.20253*r1e     (2nd shell NOT cut at equilib.)
      r_c = 1.39384*r1e  <  r3e = 1.63299*r1e     (3rd shell fully cut)
    so the cutoff is inactive at equilibrium and the fit relations hold exactly.

  ** The cutoff on f(r) is LOAD-BEARING, not cosmetic. ** Without it the 3rd
  shell contributes 12*(3/8)^3 = 0.6328*f_e to rho_e = 8 + 6*(sqrt(3)/2)^6
  = 10.5313*f_e, a 6.0% error that propagates into n, F, and B.

--------------------------------------------------------------------------
WHY THIS REPRODUCES ITS INPUTS EXACTLY (reference-free, no LAMMPS, no table)
--------------------------------------------------------------------------
The paper gives four relations that phi alone must satisfy (Eqs. 1-4):
    (1)  E_1v^UF = -4*phi_1e - 3*phi_2e
    (2)  0       = 4*r1e*phi'_1e + 3*r2e*phi'_2e
    (3)  15*Omega*G = 4*r1e^2*phi''_1e + 3*r2e^2*phi''_2e
    (4)  A = 8*(r1e^2*phi''_1e - r1e*phi'_1e) / (9*(r2e^2*phi''_2e - r2e*phi'_2e))
Substituting the cubic (Eq. 5) with K3..K0 from Eqs. (6)-(9) satisfies all four
**identically** at S = 2/sqrt(3) (proved symbolically; see
`tests/test_Johnson.py::test_fitting_relations_invariant`). Therefore:
    E(r1e)   = 4*phi_1e + 3*phi_2e + F(rho_e) = (-E_1v) + (-(Ec - E_1v)) = -Ec
    dE/dr1|e = 4*phi'_1e + 3*S*phi'_2e = 0                      (by Eq. 2)
    F''(rho_e) = -F0*n^2/rho_e^2 = (9*Omega*B - 15*Omega*G)/(beta*rho_e)^2  (= Eq. 13)
so a0, Ec, B, G and A — hence C11, C12 and C44 — are all reproduced exactly.

Cr cannot be fitted (paper, Abstract + p.1200): its elastic constants give
9*Omega*B - 15*Omega*G = 9*11.77 - 15*8.71 = -24.72 < 0, so K^2 < 0 and the
embedding function would need negative curvature. Table I also leaves its
E_1v blank. Both reasons are enforced in `check_parameterizable()`.

Parameter vector (7 per element), in `PARAM_NAMES` order:
    a0, E_c, OmegaB, OmegaG, A, E_1v, beta
(f_e cancels from every term of a monatomic model — p.1197 — and is set to 1.)
"""
from __future__ import annotations
import math, os, importlib.util
import torch
import torch.nn as nn

_THIS = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_eam_common_johnson",
                                               os.path.join(_THIS, "eam_common.py"))
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)
LatticeShells = _common.LatticeShells
density_g_cm3 = _common.density_g_cm3
elastic_constants_cubic = _common.elastic_constants_cubic
enumerate_neighbor_vectors = _common.enumerate_neighbor_vectors

# bcc neighbour-distance ratios, in units of r1e = a0*sqrt(3)/2
_S = 2.0 / math.sqrt(3.0)                      # r2e/r1e = 1.1547005
_S3 = 2.0 * math.sqrt(2.0) / math.sqrt(3.0)    # r3e/r1e = 1.6329932

K_S = 0.1     # cutoff start    r_s = r2e + k_s*(r3e - r2e)     (paper p.1198)
K_C = 0.5     # cutoff complete r_c = r2e + k_c*(r3e - r2e)

PARAM_NAMES = ("a0", "E_c", "OmegaB", "OmegaG", "A", "E_1v", "beta")

EV_PER_A3_TO_GPA = 160.21766208


def cij_from_BGA(B, G, A):
    """{B, G, A} -> {C11, C12, C44}. The bijection the false disclosure denied.

    G = (3C + 2C')/5 is the Voigt average shear modulus, A = C/C' the anisotropy
    ratio, C = C44, C' = (C11 - C12)/2.  Solving:
        C'  = 5G/(3A+2),  C44 = A*C',  C11 = B + 4C'/3,  C12 = B - 2C'/3.
    """
    Cp = 5.0 * G / (3.0 * A + 2.0)
    C44 = A * Cp
    C11 = B + 4.0 * Cp / 3.0
    C12 = B - 2.0 * Cp / 3.0
    return C11, C12, C44


def check_parameterizable(E_c, E_1v, OmegaB, OmegaG):
    """Return (ok, reason). Johnson-Oh cannot fit every bcc metal — notably Cr.

    Requires K^2 = (9*OmegaB - 15*OmegaG)/(E_c - E_1v) > 0, i.e. positive
    curvature of the embedding function at rho_e, and E_c > E_1v.
    """
    if not (E_c > E_1v):
        return False, f"E_c ({E_c}) must exceed E_1v ({E_1v})"
    num = 9.0 * OmegaB - 15.0 * OmegaG
    if num <= 0:
        return False, (f"9*OmegaB - 15*OmegaG = {num:.4f} <= 0 -> K^2 <= 0; the "
                       "embedding function would require negative curvature "
                       "(this is exactly why the paper cannot model Cr)")
    return True, "ok"


class JohnsonEAM(nn.Module):
    """Johnson-Oh 1989 analytic bcc EAM. First+second neighbours, smooth cutoff."""
    PARAM_NAMES = PARAM_NAMES
    N_PARAMS = 7
    STIFFEN_SCALE = 1.0     # test hook; see _phi

    def __init__(self, structure: str = "bcc", mass_amu: float = 92.906):
        super().__init__()
        self.structure = structure.lower()
        if self.structure != "bcc":
            raise ValueError("Johnson-Oh 1989 is a bcc model (see the paper's title).")
        self.mass_amu = float(mass_amu)

    # ------------------------------------------------------------------
    # derived quantities
    # ------------------------------------------------------------------
    @staticmethod
    def _unpack(params):
        if params.dim() == 1:
            params = params.unsqueeze(0)
        return {n: params[:, i] for i, n in enumerate(PARAM_NAMES)}

    @staticmethod
    def _r1e(p):
        return p["a0"] * math.sqrt(3.0) / 2.0

    @staticmethod
    def _K_coeffs(p):
        """Eqs. (6)-(9). Returns (K3, K2, K1, K0)."""
        OG = p["OmegaG"]; A = p["A"]; E1v = p["E_1v"]
        S = _S
        pre = -15.0 * OG / (3.0 * A + 2.0)
        K3 = pre * (0.75 * A - 0.5 * S)
        K2 = pre * (15.0 / 16.0 * A - 0.75 * S - 9.0 / 8.0 * A * S + 7.0 / 8.0)
        K1 = pre * (21.0 / 8.0 * A - 1.5 * S - 9.0 / 4.0 * A * S + 7.0 / 4.0)
        K0 = (pre * (201.0 / 112.0 * A - 27.0 / 28.0 * S
                     - 87.0 / 56.0 * A * S + 187.0 / 168.0)
              - E1v / 7.0)
        return K3, K2, K1, K0

    @staticmethod
    def _K_and_n(p):
        """K^2 = (9*OmegaB - 15*OmegaG)/(Ec - E1v)  (Eq. 18/19);  n = K/beta."""
        num = 9.0 * p["OmegaB"] - 15.0 * p["OmegaG"]
        den = p["E_c"] - p["E_1v"]
        Ksq = num / den
        K = torch.sqrt(Ksq.clamp(min=1e-30))
        n = K / p["beta"]
        return K, n

    # ------------------------------------------------------------------
    # phi / f, raw (no cutoff, no stiffening)
    # ------------------------------------------------------------------
    def _phi_raw(self, r, p):
        r1e = self._r1e(p).unsqueeze(-1)
        K3, K2, K1, K0 = (k.unsqueeze(-1) for k in self._K_coeffs(p))
        u = r / r1e - 1.0
        return ((K3 * u + K2) * u + K1) * u + K0

    def _dphi_raw(self, r, p):
        r1e = self._r1e(p).unsqueeze(-1)
        K3, K2, K1, _ = (k.unsqueeze(-1) for k in self._K_coeffs(p))
        u = r / r1e - 1.0
        return (3.0 * K3 * u * u + 2.0 * K2 * u + K1) / r1e

    def _f_raw(self, r, p):
        """Eq. (17), power law. f_e = 1 (cancels in a monatomic model)."""
        r1e = self._r1e(p).unsqueeze(-1)
        beta = p["beta"].unsqueeze(-1)
        return (r1e / r.clamp(min=1e-8)) ** beta

    def _df_raw(self, r, p):
        beta = p["beta"].unsqueeze(-1)
        return -beta * self._f_raw(r, p) / r.clamp(min=1e-8)

    # ------------------------------------------------------------------
    # cutoff + stiffening
    # ------------------------------------------------------------------
    def _cut_radii(self, p):
        r1e = self._r1e(p)
        r2e = _S * r1e
        r3e = _S3 * r1e
        return r2e + K_S * (r3e - r2e), r2e + K_C * (r3e - r2e)

    @staticmethod
    def _hermite_to_zero(r, rs, rc, y_s, yp_s):
        """Cubic with value/slope (y_s, yp_s) at rs and zero value/slope at rc."""
        w = (rc - rs)
        t = ((r - rs) / w).clamp(0.0, 1.0)
        h00 = (2.0 * t - 3.0) * t * t + 1.0        # 2t^3 - 3t^2 + 1
        h10 = ((t - 2.0) * t + 1.0) * t            # t^3 - 2t^2 + t
        return h00 * y_s + h10 * w * yp_s

    def _phi(self, r, p):
        """Stiffened for r<r1e, cubic on [r1e, rs], Hermite on [rs, rc], 0 beyond."""
        r1e = self._r1e(p).unsqueeze(-1)
        A = p["A"].unsqueeze(-1)
        rs, rc = (x.unsqueeze(-1) for x in self._cut_radii(p))

        phi = self._phi_raw(r, p)

        # --- stiffening, Eq. (23), r < r1e ---
        # STIFFEN_SCALE is a test hook: the stiffening must be elastically inert
        # (its bracket phi - phi(r1e) vanishes to 2nd order at r1e), so scaling it
        # must not move a0/E_c/Cij. See tests/test_Johnson.py.
        k_a = self.STIFFEN_SCALE * 4.5 * (1.0 + 4.0 / (A - 0.1))
        phi_1e = self._phi_raw(r1e.expand_as(r), p)   # == K0
        u = r / r1e - 1.0
        phi_stiff = phi + k_a * (phi - phi_1e) * u * u
        phi = torch.where(r < r1e, phi_stiff, phi)

        # --- Hermite cutoff on [rs, rc] ---
        y_s = self._phi_raw(rs.expand_as(r), p)
        yp_s = self._dphi_raw(rs.expand_as(r), p)
        phi_cut = self._hermite_to_zero(r, rs, rc, y_s, yp_s)
        phi = torch.where(r >= rs, phi_cut, phi)
        phi = torch.where(r >= rc, torch.zeros_like(phi), phi)
        return phi

    def _f(self, r, p):
        rs, rc = (x.unsqueeze(-1) for x in self._cut_radii(p))
        f = self._f_raw(r, p)
        y_s = self._f_raw(rs.expand_as(r), p)
        yp_s = self._df_raw(rs.expand_as(r), p)
        f_cut = self._hermite_to_zero(r, rs, rc, y_s, yp_s)
        f = torch.where(r >= rs, f_cut, f)
        f = torch.where(r >= rc, torch.zeros_like(f), f)
        return f

    # ------------------------------------------------------------------
    # embedding
    # ------------------------------------------------------------------
    def _rho_e(self, p):
        r1e = self._r1e(p)
        r = torch.stack([r1e, _S * r1e], dim=-1)          # (B, 2)
        mult = torch.tensor([8.0, 6.0], dtype=r.dtype, device=r.device)
        return (mult * self._f(r, p)).sum(dim=-1)

    def _F(self, rho, p):
        """Eq. (20)."""
        F0 = -(p["E_c"] - p["E_1v"])
        _, n = self._K_and_n(p)
        x = (rho / self._rho_e(p)).clamp(min=1e-12)
        xn = x ** n
        return F0 * (1.0 - torch.log(xn)) * xn

    # ------------------------------------------------------------------
    # energy
    # ------------------------------------------------------------------
    def _neighbor_vecs(self, p):
        """Neighbour vectors in units of a0, out to comfortably beyond r_c."""
        r1e_over_a0 = math.sqrt(3.0) / 2.0
        rc_over_a0 = (_S + K_C * (_S3 - _S)) * r1e_over_a0
        if getattr(self, "_vecs_cache", None) is None:
            self._vecs_cache = enumerate_neighbor_vectors(
                self.structure, rc_over_a0 + 0.35)["vecs"]
        return self._vecs_cache

    def total_energy(self, a, p):
        a = a.reshape(-1, 1)
        vecs = self._neighbor_vecs(p).to(device=a.device, dtype=a.dtype)
        r = a * torch.linalg.norm(vecs, dim=-1).unsqueeze(0)     # (B, N)
        pair = 0.5 * self._phi(r, p).sum(dim=-1)
        rho = self._f(r, p).sum(dim=-1)
        return pair + self._F(rho, p)

    def _energy_F(self, a0, p, F_mat):
        vecs = self._neighbor_vecs(p).to(device=a0.device, dtype=a0.dtype)
        a0_b = a0.reshape(-1, 1, 1)
        r_def = torch.einsum("bij,bnj->bni", F_mat, a0_b * vecs.unsqueeze(0))
        r_mag = torch.linalg.norm(r_def, dim=-1)
        pair = 0.5 * self._phi(r_mag, p).sum(dim=-1)
        rho = self._f(r_mag, p).sum(dim=-1)
        return pair + self._F(rho, p)

    def equilibrium_lattice(self, p):
        """Newton polish. By construction the answer is a0 itself (Eq. 2)."""
        a_var = p["a0"].detach().clone().requires_grad_(True)
        for _ in range(3):
            E = self.total_energy(a_var, p).sum()
            dE, = torch.autograd.grad(E, a_var, create_graph=True)
            d2E, = torch.autograd.grad(dE.sum(), a_var, create_graph=True)
            a_var = (a_var - dE / (d2E.abs() + 1e-30)).detach().requires_grad_(True)
        # final differentiable Newton step from the converged point
        a_d = a_var.detach()
        a_g = a_d.clone().requires_grad_(True)
        E = self.total_energy(a_g, p).sum()
        dE, = torch.autograd.grad(E, a_g, create_graph=True)
        d2E, = torch.autograd.grad(dE.sum(), a_g, create_graph=True)
        return a_d - dE / (d2E.abs() + 1e-30)

    def elastic_constants(self, a0, p, eps=1e-4):
        # eps=1e-4: the analytic model is smooth, and the FD residual falls
        # linearly with eps (2.8%/0.26%/0.026%/0.003% on C44 at 1e-2..1e-5),
        # so this step puts every Cij inside 0.03% of the fitted target.
        return elastic_constants_cubic(
            a0, self.structure,
            energy_F_fn=lambda F: self._energy_F(a0, p, F), eps=eps)

    def vacancy_energy_unrelaxed(self, p):
        """E_1v^UF = -4*phi_1e - 3*phi_2e  (Eq. 1) — an *output*, checkable vs input."""
        r1e = self._r1e(p)
        r = torch.stack([r1e, _S * r1e], dim=-1)
        phi = self._phi(r, p)
        return -4.0 * phi[:, 0] - 3.0 * phi[:, 1]

    def forward(self, params):
        if params.dim() == 1:
            params = params.unsqueeze(0)
        params = params.to(dtype=torch.float64)
        p = self._unpack(params)
        a0 = self.equilibrium_lattice(p)
        E_bulk = self.total_energy(a0, p)
        elastic = self.elastic_constants(a0, p)
        rho_g = density_g_cm3(self.structure, a0, self.mass_amu)
        return dict(
            lattice_constant=a0, cohesive_energy=E_bulk, E_per_atom=E_bulk,
            density=rho_g,
            C11=elastic["C11"], C12=elastic["C12"], C44=elastic["C44"],
            bulk_modulus=elastic["BM"],
            E_vac_unrelaxed=self.vacancy_energy_unrelaxed(p))


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    # Nb, Johnson-Oh 1989 Table I: a=3.3008, Ec=7.47, OmegaB=19.08, OmegaG=4.43,
    # A=0.52, E1v=2.75; beta=6 (the paper's universal value).
    nb = torch.tensor([3.3008, 7.47, 19.08, 4.43, 0.52, 2.75, 6.0])
    m = JohnsonEAM(structure="bcc", mass_amu=92.906)
    out = m(nb)
    for k in ("lattice_constant", "cohesive_energy", "C11", "C12", "C44",
              "bulk_modulus", "E_vac_unrelaxed", "density"):
        print(f"  {k:<20} = {out[k].item():.6f}")
    Om = 3.3008 ** 3 / 2.0
    C11, C12, C44 = cij_from_BGA(19.08 / Om * EV_PER_A3_TO_GPA,
                                 4.43 / Om * EV_PER_A3_TO_GPA, 0.52)
    print(f"  target C11/C12/C44   = {C11:.6f} {C12:.6f} {C44:.6f}")
