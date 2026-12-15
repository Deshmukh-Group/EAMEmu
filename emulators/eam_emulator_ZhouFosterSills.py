"""
eam_emulator_ZhouFosterSills.py
================================
Zhou-Foster-Sills 2018 EAM for Fe-Ni-Cr stainless steels.
(Zhou, Foster, Sills, *J. Comput. Chem.* 39, 2420; DOI 10.1002/jcc.25573)

Notes on the functional form
----------------------------
This is a substantially **revised** Zhou-Wadley EAM, not just a
splice-point relocation:

* Pair potential (Eq. 3): two-exponential term plus the Gaussian
  eps*exp(-lam*(r-delta)^2), multiplied by fc(r). See _pair_phi for
  the documented coefficient convention; its numerical implementation is
  unchanged by the constraint repair.

* Self-cutoff (Eq. 4):
    fc(r) = (1/2) erfc[(mu*(r - rs) + nu*(r0_cut - r)) / (r0_cut - rs)]
  below r0_cut, zero above. mu and nu are model-fixed constants.

* Atomic density (Eq. 5):
    rho_atomic(r) = rho_0 * exp(-beta (r/r0 - 1)) * fc(r)

* Embedding (Eq. 6) — 3-branch spline:
    rho <  rho_n = s1 * rho_e :   Sum_{i=0..3} fni * (rho/rho_n - 1)^i
    rho_n <= rho < rho_m       :   Sum_{i=0..3} fi  * (rho/rho_e - 1)^i
    rho >= rho_m = s2 * rho_e :
        fe0 + fe1*y + (2*fe2/eta)*(sqrt(1 + eta*y^2) - 1)
        y = rho/rho_m - 1
  Splice points are element-specific:
    Fe, Cr: s1 = 0.90, s2 = 1.10
    Ni    : s1 = 0.85, s2 = 1.15
  The paper constrains continuity through the second derivative and F(0)=0.
  This raw evaluator faithfully evaluates the supplied coefficients, including
  historical unconstrained samples. New candidates use eam_common's
  zfs_continuous_parameters; the campaign enforces its integrity diagnostic.
  Never silently project a historical vector inside the energy evaluator.

Parameter groups (28 per element; PARAM_NAMES defines the actual order):
    fn0, fn1, fn2, fn3,    # low-rho cubic
    f0,  f1,  f2,  f3,     # mid-rho cubic (f1 typically 0)
    fe0, fe1, fe2, eta,    # high-rho value/slope/curvature and shape
    rho_e, rho_n, rho_m,   # splice point absolute values
    s1, s2,                # splice point fractions (element-specific)
    Eb, alpha, beta, r0, rho_0, # pair + density params
    eps, lam, delta,      # Gaussian pair correction
    Xdens,                 # exponent for density (==beta for ZW18 metals)
    rs, r0_cut,            # smooth erfc cutoff parameters (per-element from paper Table II)

Crystal structure handled: BCC (Fe, Cr) and FCC (Ni). Per-element rows
in the CSV carry the appropriate structure flag.

API
---
`ZFSEmulator(structure, mass_amu).forward(params) -> dict`
  matches the family contract: keys lattice_constant, cohesive_energy,
  density, C11, C12, C44, bulk_modulus.

This module is **autograd-safe** for numeric outputs. Surface energies and
vacancy formation energies use the shared implementations in eam_common.

Diagnosis log (2026-06)
-----------------------
The original v1 emulator used a hard cutoff at 5.6 A and CSV reference
values taken from EXPERIMENT, not from the paper's MS predictions. The
paper EXPLICITLY says (last paragraph of Sec V.A) that the potential's
fitted elastic constants do not match experiment by design (the goal was
stainless-steel alloy stability, not pure-element elastic constants).

Two fixes:
  1. Reference values in `eam_zhoufostersills.csv` now use paper Table
     III MS predictions (eV/A^3 -> GPa via 160.218 factor), the actual
     target the potential was fitted to.
  2. The hard cutoff is replaced by Eq. (4): a per-element smooth erfc
     cutoff that decays from ~1 at rs to ~0 at r0_cut. Parameters rs and
     r0_cut now come from Table II of the paper (added to the CSV).

Sign convention: Eb is negative in the paper (e.g., -0.36854 for Fe-Fe).
With Eb negative AND alpha > beta, the prefactor Eb/(beta-alpha) is
positive (negative/negative), and the bracket [beta*exp(-alpha(...)) -
alpha*exp(-beta(...))] evaluates to a negative attractive well at r~r0.
Net pair phi(r0) is negative (attractive) as required. This matches the
paper as-published; no sign flip is needed.
"""
from __future__ import annotations
import math
from typing import Dict
import os, importlib.util

import torch
import torch.nn as nn

_THIS = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_eam_common_zfs",
                                               os.path.join(_THIS, "eam_common.py"))
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)
LatticeShells = _common.LatticeShells
equilibrium_lattice_scan = _common.equilibrium_lattice_scan
elastic_constants_cubic = _common.elastic_constants_cubic
density_g_cm3 = _common.density_g_cm3
bcc_shell_vecs = _common.bcc_shell_vecs
fcc_shell_vecs = _common.fcc_shell_vecs
enumerate_neighbor_vectors = _common.enumerate_neighbor_vectors
EV_PER_A3_TO_GPA = _common.EV_PER_A3_TO_GPA


PARAM_NAMES = (
    "fn0", "fn1", "fn2", "fn3",
    "f0",  "f1",  "f2",  "f3",
    "fe0", "fe1", "fe2",
    "eta",                       # Eq. (6) branch-3 constant (Table I) — was MISSING
    "rho_e", "rho_n", "rho_m",
    "s1", "s2",
    "Eb", "alpha", "beta", "r0", "rho_0",
    "Xdens",
    "rs", "r0_cut",
    "eps", "lam", "delta",       # Eq. (3) Gaussian (Table II) — was MISSING
)
N_PARAMS = len(PARAM_NAMES)  # 28


# ---------------------------------------------------------------------
# Pair / density / embedding / cutoff pieces
# ---------------------------------------------------------------------
def _pair_phi(r, Eb, alpha, beta, r0, eps=None, lam=None, delta=None):
    """ZFS pair potential, Eq. (3) — the FULL three-term form, as IMPLEMENTED:

        phi_IJ(r) = { Eb/(beta-alpha) * [ beta*exp(-alpha*(r-r0)/r0)
                                        - alpha*exp(-beta*(r-r0)/r0) ]
                      + eps*exp(-lam*(r-delta)^2) } * fc(r)

    The paper (p.4) states plainly: "Eb,IJ, alpha_IJ, beta_IJ, r0,IJ, eps_IJ,
    lam_IJ, delta_IJ are seven pair (IJ) dependent parameters". This function
    previously implemented only FOUR of the seven, silently dropping the
    Gaussian. eps/lam/delta default to the no-Gaussian case for callers that
    do not supply them (eps=0 is the paper's own value for NiNi and the
    cross-pairs FeNi/FeCr/NiCr).

    GAUSSIAN PLACEMENT — the paper's typeset Eq. (3) and the paper's own Tables
    DISAGREE, and we follow the Tables. As typeset at 400 dpi (p.4 of the OSTI
    PDF; the pdftotext OCR of this equation is garbage and must not be used) the
    brace opens right after Eb/(beta-alpha) and closes right before f_c, i.e.
    the Gaussian is INSIDE and gets scaled by the prefactor. We implement it
    OUTSIDE. The two differ only by that factor k = Eb/(beta-alpha) on the
    Gaussian (k = 0.1026 Fe, 0.0941 Cr), i.e. "outside" == "inside with
    eps -> eps/k", so this is really a question of how Table II's eps is
    normalized. Three independent reference-free checks say eps is an unscaled
    energy in eV (OUTSIDE):

      1. f1 = 0 (paper, Eq. 6 / p.6) => F'(rho_e) = 0 => the pair-sum slope must
         vanish at the equilibrium lattice. Fe: +0.3737 inside vs -0.0045
         outside. Cr: +0.3455 inside vs -0.0001 outside.
      2. E_c = f0 + 0.5*sum(phi) reproduces the paper's OWN Table III MS
         cohesive energy only outside: Fe -4.2803 (paper -4.280), Cr -4.0937
         (paper -4.094) = 0.007%. Inside gives -4.2404 / -4.0480 (~1% off).
      3. Table II lists eps = exactly -0.02000 for both FeFe and CrCr — a round,
         hand-set amplitude in eV, not a number destined to be scaled by an
         element-specific 0.10.

    Ni is unaffected either way (eps = 0), which is why Ni closed to <=0.2% even
    while the placement was wrong — a reminder that a passing metal can be
    structurally blind to a defect. My visual read of the braces was correct
    about the typesetting and still wrong about the physics; two invariants
    over-ruled it. See wiki/ZFS Gaussian Placement.md.

    Structural note (reference-free): the two-exponential brace is NORMALIZED —
    at r=r0 its value is exactly (beta-alpha), so phi(r0)=Eb, and its slope is
    exactly 0. It is a Morse-like well of depth Eb with its minimum at r0. The
    Gaussian is a perturbation on top of that well, which is only self-consistent
    with the outside placement.
    """
    x = r / r0
    pre = Eb / (beta - alpha + 1e-30)
    braces = (beta * torch.exp(-alpha * (x - 1.0))
              - alpha * torch.exp(-beta * (x - 1.0)))
    phi = pre * braces
    if eps is not None:
        phi = phi + eps * torch.exp(-lam * (r - delta) ** 2)
    return phi


def _density_f(r, rho_0, Xdens, r0):
    """ZFS atomic density, Eq. (5):  rho_a(r) = rho_0 * exp(-beta*(r-r0)/r0) * fc(r).

    Xdens IS beta_II — Eq. (5) reuses the pair potential's beta ("the only new
    parameter introduced here is rho_0,I"), it is not an independent parameter.
    The CSV carries it in its own column for clarity; a gate asserts
    Xdens == beta for every row.
    """
    return rho_0 * torch.exp(-Xdens * (r / r0 - 1.0))


# Eq. (4) constants. The paper (p.5) DEFINES these exactly:
#   "mu and nu are constants defined by 1/2 erfc(mu) = 10^-5 and
#    1/2 erfc(nu) = 0.9 respectively"
# => mu = erfcinv(2e-5), nu = erfcinv(1.8). Computed once, not fitted.
MU_CUT = 3.015733201402908    # 0.5*erfc(MU_CUT) = 1.000e-05  at r = r_cut
NU_CUT = -0.906193802436823   # 0.5*erfc(NU_CUT) = 0.900000   at r = r_s

# A pathological trial can relax to a nearly-zero lattice constant.  Its
# r0_cut/a ratio is not a meaningful request for billions of lattice vectors.
# Mark that row numerically invalid instead of letting it determine a shared
# allocation and OOM its healthy batch siblings.  This admissible ratio is well
# above every physical ZFS parameterisation (production remains below 4.3).
ELASTIC_R0CUT_OVER_A_MAX = 5.8
# A fixed detached radius bucket keeps elastic results independent of batch
# membership while avoiding one long-cutoff row making every sibling evaluate
# its much larger neighbour list.  Width 0.5 retained exact values/gradients in
# the BCC/FCC regression and cut estimated r12 row-neighbour work to about 24%.
ELASTIC_RADIUS_BIN_OVER_A = 0.5
ELASTIC_RADIUS_MIN_OVER_A = 1.5


def _smooth_cutoff(r, rs, r0_cut, mu=MU_CUT, nu=NU_CUT):
    """Eq. (4) erfc self-cutoff.

        fc(r) = 0.5*erfc[ (mu*(r-rs) + nu*(rc-r)) / (rc-rs) ]  for r < rc, else 0

    By construction fc(rs) = 0.5*erfc(nu) = 0.9 and fc(rc) = 0.5*erfc(mu) = 1e-5.

    FIXED 2026-07-16. This shipped mu=3.0, nu=-3.0 with a docstring claiming the
    values were "unrecoverable from the OCR-garbled prose of the paper; (3,-3) is
    the symmetric choice". **That claim was false** — the paper defines both
    constants exactly (p.5, quoted above), in a sentence that is perfectly legible.
    nu=-3.0 gives fc(rs) = 0.5*erfc(-3) = 0.99999, not the specified 0.9, so the
    cutoff switched on far too late and distorted every property that samples
    r near rs. Fe C11 error falls 37.2% -> 9.1% on this constant alone.
    See wiki/False Disclosures Across Five Families.md.
    """
    width = r0_cut - rs + 1e-30
    arg = mu * (r - rs) / width + nu * (r0_cut - r) / width
    fc = 0.5 * torch.erfc(arg)
    fc = torch.where(r < r0_cut, fc, torch.zeros_like(r))
    return fc


def _embed_F(rho, p):
    """3-branch ZFS embedding spline, Eq. (6):

        F(rho) = sum_{i=0..3} fn_i * (rho/rho_n - 1)^i            rho  <  rho_n
                 sum_{i=0..3} f_i  * (rho/rho_e - 1)^i     rho_n <= rho <  rho_m
                 fe0 + fe1*(rho/rho_m - 1)
                     + (2*fe2/eta) * [ sqrt(1 + eta*(rho/rho_m - 1)^2) - 1 ]   rho_m <= rho

    with rho_n = s1*rho_e and rho_m = s2*rho_e (junction points).

    Branches are NOT re-enforced for continuity here — the published
    coefficients are pre-fit so that value, 1st and 2nd derivatives are
    continuous at the junctions.

    FIXED 2026-07-16 — branch 3. This shipped a **Mishin tail**
    `fe2*x^2/(1+x)`, which is a different functional form from a different
    potential family and appears nowhere in this paper. Eq. (6)'s high-rho
    branch is the eta-form above (verified visually against the typeset Eq. 6,
    p.6 of the OSTI PDF). It requires the parameter eta_I, which was missing
    from PARAM_NAMES and the CSV entirely (Table I: eta_Fe 3.84294,
    eta_Ni 4.97031, eta_Cr 6.08746).

    The eta-form is what gives the paper's stated asymptotics: F approaches a
    *constant slope* as rho -> infinity ("ensures that the potential does not
    change widely at small spacings"), since sqrt(1+eta*x^2) -> sqrt(eta)*|x|.
    The Mishin tail instead grows ~linearly with a different coefficient and
    has a pole at x = -1.
    """
    rho = rho.clamp(min=1e-12)
    rho_n = p["rho_n"]; rho_e = p["rho_e"]; rho_m = p["rho_m"]

    # Branch 1: low rho, x = rho/rho_n - 1
    x_n = rho / rho_n - 1.0
    F_low = (p["fn0"] + p["fn1"] * x_n
             + p["fn2"] * x_n ** 2 + p["fn3"] * x_n ** 3)

    # Branch 2: mid rho, x = rho/rho_e - 1
    x_e = rho / rho_e - 1.0
    F_mid = (p["f0"] + p["f1"] * x_e
             + p["f2"] * x_e ** 2 + p["f3"] * x_e ** 3)

    # Branch 3: high rho, Eq. (6) eta-form
    x_m = rho / rho_m - 1.0
    eta = p["eta"]
    F_high = (p["fe0"]
              + p["fe1"] * x_m
              + (2.0 * p["fe2"] / eta)
              * (torch.sqrt(1.0 + eta * x_m ** 2) - 1.0))

    m_low = rho < rho_n
    m_mid = (rho >= rho_n) & (rho < rho_m)
    m_high = rho >= rho_m

    return torch.where(m_low, F_low,
                       torch.where(m_mid, F_mid, F_high))


# ---------------------------------------------------------------------
# Emulator class
# ---------------------------------------------------------------------
class ZFSEmulator(nn.Module):
    PARAM_NAMES = PARAM_NAMES

    def __init__(self, structure: str = "bcc", mass_amu: float = 55.845,
                 r_cutoff: float = 6.0, n_shells: int = 8):
        super().__init__()
        self.structure = structure.lower()
        self.mass_amu = float(mass_amu)
        # `r_cutoff` here is just a safety upper bound for shell-truncation;
        # the actual cutoff is the smooth erfc(rs, r0_cut) per element.
        self.r_cutoff = float(r_cutoff)
        n_tab, r_tab = LatticeShells.get(self.structure, dtype=torch.float64)
        self.register_buffer("shell_n", n_tab[:n_shells].clone())
        self.register_buffer("shell_r", r_tab[:n_shells].clone())

    @staticmethod
    def _unpack(params):
        if params.dim() == 1:
            params = params.unsqueeze(0)
        return {n: params[:, i] for i, n in enumerate(PARAM_NAMES)}

    # ---- energy per atom at lattice constant a ----
    def total_energy(self, a, p):
        a = a.reshape(-1, 1)                              # (B,1)
        r = self.shell_r.unsqueeze(0) * a                 # (B,S)

        Eb     = p["Eb"].unsqueeze(-1)
        alpha  = p["alpha"].unsqueeze(-1)
        beta   = p["beta"].unsqueeze(-1)
        r0     = p["r0"].unsqueeze(-1)
        rho_0  = p["rho_0"].unsqueeze(-1)
        Xdens  = p["Xdens"].unsqueeze(-1)
        rs     = p["rs"].unsqueeze(-1)
        r0cut  = p["r0_cut"].unsqueeze(-1)

        phi = _pair_phi(r, Eb, alpha, beta, r0,
                        p["eps"].unsqueeze(-1), p["lam"].unsqueeze(-1),
                        p["delta"].unsqueeze(-1))
        f_e = _density_f(r, rho_0, Xdens, r0)
        # Smooth Eq.4 erfc cutoff (per-element rs, r0_cut)
        fc = _smooth_cutoff(r, rs, r0cut)
        phi = phi * fc
        f_e = f_e * fc

        n_shell = self.shell_n.unsqueeze(0)               # (1,S)
        pair_sum = 0.5 * (n_shell * phi).sum(dim=-1)
        rho_total = (n_shell * f_e).sum(dim=-1)
        F_emb = _embed_F(rho_total, p)
        return pair_sum + F_emb

    # ---- equilibrium lattice ----
    def equilibrium_lattice(self, p):
        # Initial guess: take r0 / (1NN ratio for that structure)
        re_over_a = LatticeShells.RE_OVER_A[self.structure]
        a_guess = p["r0"] / re_over_a
        return equilibrium_lattice_scan(
            lambda a: self.total_energy(a, p), a_guess,
            bracket=0.15, n_grid=31, n_newton=5)

    def _elastic_neighbor_vecs(self, a0, p, max_compressive_strain=0.0):
        """All neighbour vectors (units of a) out to the erfc cutoff r0_cut.

        The old hand-coded 3-shell list truncated the analytic erfc cutoff
        (Fe r0_cut≈5.6 Å spans BCC shells 1-5), dropping shells 4-5 and
        biasing the elastics high — the true source of the G1a 33-47% gap
        (this form is analytic, so linear-vs-spline interp is not involved).
        The erfc `fc` zeroes anything past r0_cut, so an over-complete
        candidate set is exact."""
        # The candidate radius must cover *each* bird's r_cut/a0.  The old
        # max(r_cut)/a0[0] expression made every bird's elastic tensor depend on
        # which unrelated bird happened to occupy row zero.  It could omit
        # live shells for a smaller-a0 bird, so permuting a batch changed Cij,
        # the Born gate, and therefore Sobol acceptance.  Since fc is exactly
        # zero at and above r_cut, using the batch maximum ratio is exact for
        # every row and extra enumerated vectors contribute literal zeros.
        a_det = a0.detach().reshape(-1)
        rc_det = p["r0_cut"].detach().reshape(-1)
        ratios = rc_det / a_det
        usable = (torch.isfinite(ratios) & (a_det > 0.0) & (rc_det > 0.0)
                  & (ratios <= ELASTIC_R0CUT_OVER_A_MAX))
        strain = abs(float(max_compressive_strain))
        if strain >= 1.0:
            raise ValueError("max_compressive_strain must be smaller than 1")
        if bool(usable.any()):
            # A vector just outside r_cut in the undeformed lattice can enter
            # it under the -eps finite-difference deformation.  Divide by the
            # maximum contraction so the candidate list remains exact there.
            required = float(ratios[usable].max()) / (1.0 - strain) + 1.0e-12
        else:
            required = 1.2
        cap = ELASTIC_R0CUT_OVER_A_MAX / (1.0 - strain) + 1.0e-12
        rmax_over_a = min(max(required, 1.2), cap)
        # GUARD (job 6463930_18, ZFS/Cr polish crash): a pathological bird can
        # draw r0_cut below the first-neighbour distance, giving an EMPTY
        # candidate set -> size-0 einsum in _energy_F that kills the whole batch.
        # Floor rmax_over_a so at least the first shell is always enumerated
        # (bcc 1st @0.866a, fcc 1st @0.707a). Such a bird's smooth cutoff fc still
        # zeroes every bond (rho=0, pair=0) -> garbage-but-finite energy that the
        # bulk_valid / loss gate rejects. Inactive for any physical bird
        # (r0cut_max/a0 ~ 1.6-2.0, so rmax_over_a ~ 1.8-2.2 >> 1.2).
        cache = getattr(self, "_el_vecs_cache", None)
        if cache is None or abs(cache[0] - rmax_over_a) > 1e-6:
            vecs = enumerate_neighbor_vectors(self.structure,
                                              rmax_over_a=rmax_over_a)["vecs"]
            self._el_vecs_cache = (rmax_over_a, vecs)
        return self._el_vecs_cache[1]

    def _elastic_neighbor_vecs_for_radius(self, radius, *, dtype, device):
        """Return a cached fixed-radius vector set for one elastic bucket."""
        # Enumeration is discrete geometry and intentionally detached.  Cache
        # the converted tensor because repeated finite-difference calls and
        # Sobol chunks reuse the same small set of fixed bucket radii.
        key = (self.structure, round(float(radius), 12), dtype, str(device))
        cache = getattr(self, "_el_bucket_vecs_cache", None)
        if cache is None:
            cache = {}
            self._el_bucket_vecs_cache = cache
        if key not in cache:
            cache[key] = enumerate_neighbor_vectors(
                self.structure, rmax_over_a=float(radius),
                dtype=dtype)["vecs"].to(device=device, dtype=dtype)
        return cache[key]

    # ---- elastic constants via explicit shell-vector deformation ----
    def _energy_F(self, a0, p, F_mat, explicit_vecs=None):
        """Energy per atom of cell deformed by F_mat (held at lattice scale a0)."""
        if explicit_vecs is None:
            explicit_vecs = self._elastic_neighbor_vecs(a0, p)
        explicit_vecs = explicit_vecs.to(
            device=a0.device, dtype=a0.dtype)            # (Nv, 3)

        B = a0.shape[0]
        a0_b = a0.reshape(-1, 1, 1)
        ev = explicit_vecs.unsqueeze(0)                  # (1, Nv, 3)
        r_def = torch.einsum("bij,bnj->bni", F_mat, a0_b * ev)
        r_mag = torch.linalg.norm(r_def, dim=-1)         # (B, Nv)

        Eb     = p["Eb"].unsqueeze(-1)
        alpha  = p["alpha"].unsqueeze(-1)
        beta   = p["beta"].unsqueeze(-1)
        r0     = p["r0"].unsqueeze(-1)
        rho_0  = p["rho_0"].unsqueeze(-1)
        Xdens  = p["Xdens"].unsqueeze(-1)
        rs     = p["rs"].unsqueeze(-1)
        r0cut  = p["r0_cut"].unsqueeze(-1)

        phi = _pair_phi(r_mag, Eb, alpha, beta, r0,
                        p["eps"].unsqueeze(-1), p["lam"].unsqueeze(-1),
                        p["delta"].unsqueeze(-1))
        f_e = _density_f(r_mag, rho_0, Xdens, r0)
        fc = _smooth_cutoff(r_mag, rs, r0cut)
        phi = phi * fc
        f_e = f_e * fc
        pair_sum = 0.5 * phi.sum(dim=-1)                 # (B,)
        rho_total = f_e.sum(dim=-1)
        F_emb = _embed_F(rho_total, p)
        return pair_sum + F_emb

    def elastic_constants(self, a0, p, eps=1e-3):
        strain = abs(float(eps))
        if strain >= 1.0:
            raise ValueError("eps magnitude must be smaller than 1")

        # Bucket only on detached geometry.  The upward-rounded fixed upper
        # radius covers all vectors that can enter r_cut under the compressive
        # finite-difference stencil.  Since the cutoff is exactly zero outside
        # r_cut, over-enumeration within a bucket changes neither values nor
        # parameter gradients.
        a_det = a0.detach().reshape(-1)
        rc_det = p["r0_cut"].detach().reshape(-1)
        ratio = rc_det / a_det
        geometry_valid = (torch.isfinite(ratio)
                          & (a_det > 0.0)
                          & (rc_det > 0.0)
                          & (ratio <= ELASTIC_R0CUT_OVER_A_MAX))
        required = ratio / (1.0 - strain)
        bin_width = float(ELASTIC_RADIUS_BIN_OVER_A)
        min_bin = int(math.ceil(ELASTIC_RADIUS_MIN_OVER_A / bin_width))
        # Subtract only a machine-scale tolerance before ceil so an exact shell
        # boundary stays in its natural bin without ever under-covering a
        # materially larger requested radius.
        bucket = torch.ceil(
            (required - 16.0 * torch.finfo(a_det.dtype).eps) / bin_width
        ).to(torch.long).clamp(min=min_bin)

        outputs = {
            key: torch.full_like(a0, float("nan"))
            for key in ("C11", "C12", "C44", "BM")
        }
        valid_buckets = torch.unique(bucket[geometry_valid])
        for bucket_id in valid_buckets.tolist():
            idx = torch.nonzero(
                geometry_valid & (bucket == int(bucket_id)),
                as_tuple=False).reshape(-1)
            if idx.numel() == 0:
                continue
            a_sub = a0.index_select(0, idx)
            p_sub = {
                key: (value.index_select(0, idx)
                      if torch.is_tensor(value) and value.dim() > 0
                      and value.shape[0] == a0.shape[0] else value)
                for key, value in p.items()
            }
            radius = float(bucket_id) * bin_width
            explicit_vecs = self._elastic_neighbor_vecs_for_radius(
                radius, dtype=a0.dtype, device=a0.device)
            elastic_sub = elastic_constants_cubic(
                a_sub, self.structure,
                energy_F_fn=lambda F, aa=a_sub, pp=p_sub, vv=explicit_vecs:
                    self._energy_F(aa, pp, F, explicit_vecs=vv),
                eps=eps)
            for key in outputs:
                outputs[key] = outputs[key].index_copy(
                    0, idx, elastic_sub[key])
        return outputs

    # ------------------------------------------------------------------
    # Surface energies + vacancy formation energy
    # ------------------------------------------------------------------
    # These reuse the potential-agnostic machinery in eam_common; the ONLY
    # thing this family supplies is the single-atom EAM energy expression
    # (`energy_of_neighbors`) and its factored form (`_pair_terms`).  All the
    # geometry -- neighbour vectors, plane normals, interplanar spacings, per-
    # atom areas, supercell construction -- comes from eam_common keyed on
    # `self.structure` (bcc for Fe/Cr, fcc for Ni), so no nearest-neighbour
    # distance is ever hard-coded here.  This is the exact bug class (a BCC
    # sqrt(3)/2 silently applied to an FCC crystal) that the flagship's
    # `_re_of` was created to kill; here it cannot arise because the neighbour
    # enumeration itself is structure-dispatched.
    def energy_of_neighbors(self, a0, u, p, C=None):
        """Per-atom EAM energy (eV) of ONE atom with neighbour vectors ``u``.

        ``u`` is (Nk,3) in units of ``a`` (shared across the bird batch); the
        return is (B,).  This is the same sum ``total_energy`` performs over
        shells, but over an explicit (possibly truncated) neighbour set:

            E = 1/2 sum_n phi(r_n) fc(r_n) + F( sum_n rho_a(r_n) fc(r_n) )

        so a broken bond (cleavage plane or missing atom) is handled by simply
        dropping its vector.  ``C`` is accepted and ignored for signature
        parity with the flagship (this family has no separate F-constant dict;
        the embedding coefficients live in ``p``).
        """
        r_norms = torch.linalg.norm(u, dim=-1)                     # (Nk,)
        r = r_norms.unsqueeze(0) * a0.reshape(-1, 1)               # (B,Nk)

        Eb    = p["Eb"].unsqueeze(-1);    alpha = p["alpha"].unsqueeze(-1)
        beta  = p["beta"].unsqueeze(-1);  r0    = p["r0"].unsqueeze(-1)
        rho_0 = p["rho_0"].unsqueeze(-1); Xdens = p["Xdens"].unsqueeze(-1)
        rs    = p["rs"].unsqueeze(-1);    r0cut = p["r0_cut"].unsqueeze(-1)
        eps   = p["eps"].unsqueeze(-1);   lam   = p["lam"].unsqueeze(-1)
        delta = p["delta"].unsqueeze(-1)

        fc  = _smooth_cutoff(r, rs, r0cut)
        phi = _pair_phi(r, Eb, alpha, beta, r0, eps, lam, delta) * fc
        f_e = _density_f(r, rho_0, Xdens, r0) * fc
        pair = 0.5 * phi.sum(dim=-1)                               # (B,)
        rho  = f_e.sum(dim=-1)                                     # (B,)
        return pair + _embed_F(rho, p)

    def _pair_terms(self, p, C=None, detach: bool = False):
        """Closure factory consumed by eam_common.vacancy_formation_relaxed.

        Returns ``(pair_terms, embedding)`` where

            pair_terms(a, r) -> (phi, f_e)   both (B,M), already cutoff-masked
            embedding(rho)   -> (B,A)        the F(rho) branch

        ``detach=True`` cuts the parameter graph for the relaxation phase (see
        eam_common for why the envelope theorem requires this, not merely
        performance).
        """
        if detach:
            p = {k: v.detach() for k, v in p.items()}

        Eb    = p["Eb"].unsqueeze(-1);    alpha = p["alpha"].unsqueeze(-1)
        beta  = p["beta"].unsqueeze(-1);  r0    = p["r0"].unsqueeze(-1)
        rho_0 = p["rho_0"].unsqueeze(-1); Xdens = p["Xdens"].unsqueeze(-1)
        rs    = p["rs"].unsqueeze(-1);    r0cut = p["r0_cut"].unsqueeze(-1)
        eps   = p["eps"].unsqueeze(-1);   lam   = p["lam"].unsqueeze(-1)
        delta = p["delta"].unsqueeze(-1)

        def pair_terms(a, r):
            fc  = _smooth_cutoff(r, rs, r0cut)
            phi = _pair_phi(r, Eb, alpha, beta, r0, eps, lam, delta) * fc
            f_e = _density_f(r, rho_0, Xdens, r0) * fc
            return phi, f_e

        # The supercell hands embedding rho as (B,A); the embedding
        # coefficients are (B,), so give them an explicit site axis to
        # broadcast against.  At B=1 the shapes would broadcast either way and
        # the missing axis would hide.
        p_site = {k: (v.unsqueeze(-1) if torch.is_tensor(v) and v.dim() == 1 else v)
                  for k, v in p.items()}
        return pair_terms, lambda rho: _embed_F(rho, p_site)

    def _closures(self, p):
        """Minimal bundle exposing energy_of_neighbors to eam_common's slab."""
        import types as _types
        return _types.SimpleNamespace(
            energy_of_neighbors=lambda a0, u: self.energy_of_neighbors(a0, u, p))

    def surface_energies_slab(self, a0, E_per_atom_bulk, p, C=None, n_layers=10):
        """Unrelaxed multi-layer slab S100/S110/S111 (mJ/m^2) via eam_common.

        Structure-dispatched on ``self.structure``.  This is the correct
        surface-ordering method (the 1-atom half-space model mis-orders the
        FCC facets -- see the flagship's test_halfspace_misorders_bcc)."""
        return _common.surface_energies_slab(
            self._closures(p), a0, E_per_atom_bulk, self.structure,
            n_layers=n_layers)

    def surface_energies_slab_relaxed(self, a0, E_per_atom_bulk, p, C=None,
                                      n_layers=10, n_relax=2):
        """Relaxed multi-layer slab S100/S110/S111 (mJ/m^2) via the family-agnostic
        relaxer in eam_common.

        Drives the SAME factored-closure factory ``_pair_terms(detach) ->
        (pair_terms, embedding)`` the relaxed vacancy already uses, so this is
        numerically the flagship's ``newton`` method applied to the ZFS energy
        form (proven bit-identical on BCC+FCC in test_surface_relaxed_unify.py).
        Structure-dispatched on ``self.structure`` (bcc for Fe/Cr, fcc for Ni)."""
        return _common.surface_energies_slab_relaxed(
            lambda detach: self._pair_terms(p, detach=detach),
            a0, E_per_atom_bulk, self.structure,
            n_layers=n_layers, n_relax=n_relax)

    def surface_energies_halfspace(self, a0, E_per_atom_bulk, p, C=None):
        """Unrelaxed 1-atom half-space S(hkl) (mJ/m^2).  Provided for parity;
        NOTE it mis-orders the FCC facets and must not be the default."""
        dtype, device = a0.dtype, a0.device
        s = self.structure
        rmax = _common.SURFACE_RMAX_OVER_A[s]
        all_vecs = _common.all_neighbor_vectors(s, rmax_over_a=rmax,
                                                dtype=dtype).to(device)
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
        s = self.structure
        if s not in _common.VACANCY_RMAX_OVER_A:
            return torch.full_like(a0, float("nan"))
        return _common.vacancy_formation_unrelaxed(
            lambda a, u: self.energy_of_neighbors(a, u, p),
            a0, E_per_atom_bulk, s,
            rmax_over_a=_common.VACANCY_RMAX_OVER_A[s], dtype=a0.dtype)

    def vacancy_formation_energy_relaxed(self, a0, E_per_atom_bulk, p, C=None,
                                         L: int = 6, n_steps: int = 60,
                                         reduced: bool = False):
        """Relaxed VFE (eV) + convergence info via eam_common's L^3 supercell.

        reduced=True routes to the symmetry-reduced relaxer (bcc/fcc only,
        ~8x faster, agrees with the full path to <1e-12 eV -- this is the
        campaign inner-loop path). Default False = full DOF, unchanged.
        """
        s = self.structure
        if s not in _common.VACANCY_RMAX_OVER_A:
            return torch.full_like(a0, float("nan")), {}
        relaxer = (_common.vacancy_formation_relaxed_reduced if reduced
                   else _common.vacancy_formation_relaxed)
        return relaxer(
            lambda detach: self._pair_terms(p, detach=detach),
            a0, E_per_atom_bulk, s,
            L=L, rmax_over_a=_common.VACANCY_RMAX_OVER_A[s],
            n_steps=n_steps, dtype=a0.dtype)

    # ---- forward ----
    def forward(self, params, surface_method: str = "slab_unrel"):
        if params.dim() == 1:
            params = params.unsqueeze(0)
        params = params.to(dtype=torch.float64)
        p = self._unpack(params)
        a0 = self.equilibrium_lattice(p)
        E_bulk = self.total_energy(a0, p)
        elastic = self.elastic_constants(a0, p)
        rho_g = density_g_cm3(self.structure, a0, self.mass_amu)

        # Surfaces -- default to the multi-layer slab, NOT the half-space
        # model: half-space inverts the FCC facet ordering. Callers may pin an
        # explicit method; there is no silent halfspace default.
        if self.structure not in _common.SURFACE_GEOMETRY:
            nanv = torch.full_like(a0, float("nan"))
            surf = {"S100": nanv, "S110": nanv.clone(), "S111": nanv.clone()}
        elif surface_method == "slab_unrel":
            surf = self.surface_energies_slab(a0, E_bulk, p)
        elif surface_method in ("newton", "slab_relaxed"):
            surf = self.surface_energies_slab_relaxed(a0, E_bulk, p)
        elif surface_method == "halfspace":
            surf = self.surface_energies_halfspace(a0, E_bulk, p)
        else:
            raise ValueError(
                f"Unknown surface_method={surface_method!r}; this family reuses "
                "eam_common and supports {'slab_unrel','newton'/'slab_relaxed',"
                "'halfspace'}. 'newton' drives eam_common's family-agnostic "
                "relaxed slab through this family's closures (proven bit-identical "
                "to the flagship in test_surface_relaxed_unify.py).")

        E_vac = (self.vacancy_formation_energy(a0, E_bulk, p)
                 if self.structure in _common.VACANCY_RMAX_OVER_A
                 else torch.full_like(a0, float("nan")))

        return dict(
            lattice_constant=a0,
            cohesive_energy=E_bulk,
            E_per_atom=E_bulk,
            density=rho_g,
            C11=elastic["C11"], C12=elastic["C12"], C44=elastic["C44"],
            bulk_modulus=elastic["BM"],
            S100=surf["S100"], S110=surf["S110"], S111=surf["S111"],
            E_vac_unrelaxed=E_vac,
        )


# ---------------------------------------------------------------------
# Smoke / demo
# ---------------------------------------------------------------------
if __name__ == "__main__":
    # Sanity demo with synthesis numbers (NOT exact Zhou2018 fit; we only
    # check that the forward pass runs and produces finite numbers).
    torch.set_default_dtype(torch.float64)
    # Fe values from Zhou2018 Table I/II:
    fe_params = torch.tensor([
        -1.40192, 0.03342, -0.31704, -1.75238,           # fn0..fn3
        -1.40075, 0.00000, 0.02005, 1.37153,             # f0..f3
        -1.39918, 0.04967, 0.52213,                       # fe0..fe2
        21.24475, 21.24475*0.9, 21.24475*1.1,            # rho_e, rho_n, rho_m
        0.90, 1.10,                                       # s1, s2
        -0.36854, 8.52914, 4.93809, 2.69553, 1.20010,    # Eb (negative as in paper), alpha, beta, r0, rho_0
        4.93809,                                          # Xdens = beta
        4.69509, 5.60283,                                 # rs, r0_cut (Eq.4 cutoff per Table II)
    ])
    model = ZFSEmulator(structure="bcc", mass_amu=55.845)
    out = model(fe_params)
    print("ZFS Fe sanity:")
    for k in ("lattice_constant", "cohesive_energy", "C11", "C12", "C44", "bulk_modulus", "density"):
        print(f"  {k:<18} = {out[k].item():.4f}")
