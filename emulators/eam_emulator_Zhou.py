"""
cr_eam_emulator.py
==================

Differentiable PyTorch emulator for the BCC-Cr EAM functional form encoded in
`template.prm` (Cr_CMA-ES_10 project). Replaces ~30 s LAMMPS calls with
~5 ms autograd-friendly forward passes, supporting batched parameter
optimisation / gradient-based inverse search.

The 14 free EAM parameters (in the project's canonical order) are:

    rhoe, alpha, beta, A, B, lamda, kappa, Fn3, F2, Fe, etha, rhom,
    lattice_x, fe

Internal constants:
    re = lattice_x * sqrt(3)/2           (BCC nearest-neighbour distance)

Pair potential between two atoms separated by r:
    phi(r) =  A*exp(-alpha*(r/re - 1)) / (1 + (r/re - kappa)**20)
            - B*exp(-beta *(r/re - 1)) / (1 + (r/re - lamda)**20)

Electron-density contribution from a neighbour at r:
    f(r)   =  fe*exp(-beta*(r/re - 1)) / (1 + (r/re - lamda)**20)

Embedding function F(rho) is a smooth piecewise polynomial whose
dependent constants {F0, F3, Fn0, Fn1, Fn2, Fm0, Fm1, Fm2, Fm3} are derived
from {Fe, etha, F1=0, F2, Fn3, rhom, rhoe} by matching value / 1st / 2nd
derivatives at rho0=1.15 rhoe, rhon=0.85 rhoe, rhol=rhom rhoe. (See lines
63-81 of template.prm; we reproduce that algebra exactly.)

BCC neighbour shells (multiplicity, r_norm = r / a):
    (8,  sqrt(3)/2), (6, 1), (12, sqrt(2)), (24, sqrt(11)/2),
    (8,  sqrt(3)),   (6, 2), (24, sqrt(19)/2)

Energy per atom (BCC primitive cell, 1 atom):
    E(a) = 0.5 * sum_shells n_s * phi(r_s)  +  F(rho_total)
           rho_total = sum_shells n_s * f(r_s)
           r_s       = r_norm_s * a

For the Cr coarse-grain bead (8 atoms / bead, BCC parent lattice) the
"cohesive energy" reported by the project is CE_CG = 8 * E(a0).

All quantities are tensor-valued and autograd-compatible. The forward
method accepts a tensor of shape (B, 14) or (14,) and returns a dict of
shape-(B,) tensors.
"""

from __future__ import annotations

import math
import os
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_COMMON = None


def _get_common():
    """Lazy file-path import of eam_common (this module is often loaded
    standalone via importlib, so package-relative imports are unavailable)."""
    global _COMMON
    if _COMMON is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "_eam_common_for_zhou", os.path.join(_THIS_DIR, "eam_common.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _COMMON = mod
    return _COMMON


# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
EV_PER_A3_TO_GPA: float = 160.21766208  # 1 eV/A^3 -> GPa
M_CR_AMU: float = 51.9961               # Cr atomic mass (amu)
AMU_TO_G: float = 1.66053906660e-24     # amu -> g
A3_TO_CM3: float = 1.0e-24              # A^3 -> cm^3
EV_PER_A2_TO_MJ_PER_M2: float = 16021.76620  # 1 eV/A^2 -> mJ/m^2


# ---------------------------------------------------------------------------
# Emulator
# ---------------------------------------------------------------------------
class CrEAM_Bulk(nn.Module):
    """Differentiable BCC-Cr EAM evaluator.

    Notes
    -----
    * Parameter order matches the project convention (see module docstring).
    * The forward pass returns: ``lattice_constant``, ``cohesive_energy``,
      ``density``, ``C11``, ``C12``, ``C44``, ``bulk_modulus``, ``S100``,
      ``S110``, ``S111`` (surfaces in mJ/m^2, elastic constants in GPa,
      cohesive energy in eV/bead with the project's 8-atom CG factor,
      density in g/cm^3, lattice constant in A).
    """

    PARAM_NAMES = (
        "rhoe", "alpha", "beta", "A", "B", "lamda", "kappa",
        "Fn3", "F2", "Fe", "etha", "rhom", "lattice_x", "fe",
    )

    def __init__(self, atoms_per_bead: int = 8, r_cutoff: float = 7.0,
                 mass_amu: float = M_CR_AMU, structure: str = "bcc") -> None:
        """Build the neighbour buffers.

        Parameters
        ----------
        atoms_per_bead:
            CG mapping factor — each EAM site represents this many real atoms.
            Affects only the **density**.
        r_cutoff:
            Legacy fixed hard cutoff in Å (kept for backward compatibility,
            but the mask now uses per-bird `1.8·lattice_x` clamped to [8, 16]).
        mass_amu:
            Per-atom mass in amu. Cr = 51.996, W = 183.84, Fe = 55.845, Mo = 95.94.
        structure:
            "bcc" (default), "fcc", or "hcp" (ideal c/a). Selects the
            neighbour shells, equilibrium 1NN ratio, elastic-constant
            topology, and density formula.
        """
        super().__init__()
        self.atoms_per_bead = atoms_per_bead
        self.r_cutoff = float(r_cutoff)   # legacy; unused (per-bird mask is in _cutoff_per_bird)
        self.mass_amu = float(mass_amu)
        # Optional per-surface scalar correction for surface_method="scalar"
        self._surface_scalars: Optional[Dict[str, float]] = None

        # BCC neighbour shells: (multiplicity, r/a)
        sqrt3 = math.sqrt(3.0)
        sqrt2 = math.sqrt(2.0)
        sqrt11 = math.sqrt(11.0)
        sqrt19 = math.sqrt(19.0)
        shell_n = torch.tensor(
            [8.0, 6.0, 12.0, 24.0, 8.0, 6.0, 24.0],
            dtype=torch.float64,
        )
        shell_r = torch.tensor(
            [sqrt3 / 2.0, 1.0, sqrt2, sqrt11 / 2.0,
             sqrt3, 2.0, sqrt19 / 2.0],
            dtype=torch.float64,
        )
        self.register_buffer("shell_n", shell_n)
        self.register_buffer("shell_r", shell_r)
        self.structure = "bcc"
        if structure.lower() != "bcc":
            self.set_structure(structure)

    # ------------------------------------------------------------------
    # Crystal-structure selection
    # ------------------------------------------------------------------
    def set_structure(self, structure: str) -> None:
        """Switch the lattice topology (shells, 1NN ratio) to bcc/fcc/hcp."""
        s = structure.lower()
        common = _get_common()
        n_tab, r_tab = common.LatticeShells.get(s, dtype=torch.float64)
        self.shell_n = n_tab
        self.shell_r = r_tab
        self._re_over_a = common.LatticeShells.RE_OVER_A[s]
        self.structure = s

    # 1NN-distance signatures used to recognise monkey-patched shell tables
    _RE_OVER_A_SIG = (("bcc", math.sqrt(3.0) / 2.0),
                      ("fcc", math.sqrt(2.0) / 2.0),
                      ("hcp", 1.0))

    def _effective_structure(self) -> str:
        """Current lattice topology, honouring legacy monkey-patching.

        Older callers (tests, literature_eval) install FCC/HCP by overriding
        `shell_n` / `shell_r` / `_re_over_a` directly instead of calling
        `set_structure`. Infer the structure from the 1NN ratio so those
        callers get the right elastic/density topology automatically.
        """
        r1 = float(getattr(self, "_re_over_a", math.sqrt(3.0) / 2.0))
        for name, sig in self._RE_OVER_A_SIG:
            if abs(r1 - sig) < 1e-9:
                return name
        return getattr(self, "structure", "bcc")

    # ------------------------------------------------------------------
    # Parameter unpacking
    # ------------------------------------------------------------------
    @staticmethod
    def _unpack(params: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Split a (B,14) parameter tensor into named (B,) tensors."""
        if params.dim() == 1:
            params = params.unsqueeze(0)
        names = CrEAM_Bulk.PARAM_NAMES
        return {n: params[:, i] for i, n in enumerate(names)}

    # Per-bird hard cutoff matching the production LAMMPS table's dis_List
    # (stage_v2_lammps_10k.py): cutoff = max(8.0, min(16.0, 1.8 * lattice_x)).
    # For real (atoms_per_bead=1) lattices, 1.8*lattice_x <= 8.91 A (Pb) so the
    # upper clamp is never active and 14 vs 16 is a verified byte-exact no-op
    # here; 16 is kept to stay identical to production for CG-scaled lattice_x,
    # where 1.8*lattice_x can exceed 8 and the upper bound bites.
    def _cutoff_per_bird(self, p):
        return (1.8 * p["lattice_x"]).clamp(8.0, 16.0)

    # ------------------------------------------------------------------
    # Pair potential & electron density
    # ------------------------------------------------------------------
    @staticmethod
    def pair_potential(
        r: torch.Tensor,
        re: torch.Tensor,
        A: torch.Tensor, alpha: torch.Tensor, kappa: torch.Tensor,
        B: torch.Tensor, beta: torch.Tensor, lamda: torch.Tensor,
    ) -> torch.Tensor:
        """Pair term phi(r). Broadcast-compatible.

        phi(r) = A*exp(-alpha*(r/re-1)) / (1 + (r/re-kappa)^20)
               - B*exp(-beta *(r/re-1)) / (1 + (r/re-lamda)^20)
        """
        x = r / re
        # The (x - k)^20 term blows up well outside the cutoff regime but
        # is well-behaved for x ~ 0.7-3; clamp the base just in case to
        # keep autograd finite if a wild parameter is tested.
        denom_k = 1.0 + (x - kappa) ** 20
        denom_l = 1.0 + (x - lamda) ** 20
        term_a = A * torch.exp(-alpha * (x - 1.0)) / denom_k
        term_b = B * torch.exp(-beta * (x - 1.0)) / denom_l
        return term_a - term_b

    @staticmethod
    def electron_density(
        r: torch.Tensor,
        re: torch.Tensor,
        fe: torch.Tensor, beta: torch.Tensor, lamda: torch.Tensor,
    ) -> torch.Tensor:
        """Per-neighbour density contribution f(r)."""
        x = r / re
        denom_l = 1.0 + (x - lamda) ** 20
        return fe * torch.exp(-beta * (x - 1.0)) / denom_l

    # ------------------------------------------------------------------
    # Embedding function constants (template.prm lines 63-81)
    # ------------------------------------------------------------------
    @staticmethod
    def derived_F_constants(p: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Compute {F0, F1, F3, Fn0-2, Fm0-3, rhol, rhon, rho0, rhos}.

        Mirrors the closed-form algebra in template.prm so the embedding
        is exactly the form used by LAMMPS via the generated EAM table.

        Tabulated overrides (OPTIONAL, does not change the 14-param
        PARAM_NAMES sampling interface)
        --------------------------------------------------------------
        ZW2004's Table III *tabulates* {rho_s, Fn0, Fn1, Fn2, F0, F1, F3}
        as independent fitted numbers rather than deriving them from
        {Fe, etha, F2, Fn3, rhom, rhoe} the way this function does by
        default. For 13 of the 16 ZW2004 metals the two agree to ~1e-4;
        for Pt, Al, Pd they disagree enough to break each metal's own
        published cohesive energy by 0.19-0.60%.

        `p` may optionally carry any of the following keys (all absent by
        default, so the 14-param Sobol/Adam sampling path — which cannot
        supply them and needs a *derived*, always-continuous F(rho) for
        arbitrary sampled params — is completely unaffected):

            "F0_tab", "F3_tab", "Fn0_tab", "Fn1_tab", "Fn2_tab"
                Use this tabulated value in place of the corresponding
                derived quantity. Applied in dependency order (F3 -> F0
                -> Fn2 -> Fn1 -> Fn0) so that overriding an upstream
                constant correctly propagates into any *un*-overridden
                downstream one, and the Fm0-3 (low-density) branch -- which
                ZW2004 never tabulates -- is always rebuilt from whichever
                Fn0-3 values are active (tabulated or derived), so it stays
                smooth with the branch above it either way.
            "rhos"
                The paper's rho_s (Eq. A/high-density branch normalisation),
                distinct from rho_e. Defaults to rho_e when absent, which
                is what rho_s equals for 12 of the 16 metals and is exactly
                today's (pre-this-change) behaviour.
        """
        Fe = p["Fe"]
        etha = p["etha"]
        F2 = p["F2"]
        Fn3 = p["Fn3"]
        rhom = p["rhom"]
        rhoe = p["rhoe"]

        F1 = torch.zeros_like(Fe)  # F1 := 0 by convention (matches Table III)

        log115 = math.log(1.15)
        c115 = 1.15  # rho0 / rhoe
        c085 = 0.85  # rhon / rhoe
        d115 = 0.15  # rho0/rhoe - 1
        d085_neg = -0.15  # rhon/rhoe - 1

        # F3: match 1st derivative at rho0 = 1.15 rhoe (default), or use the
        # tabulated value when supplied.
        if "F3_tab" in p:
            F3 = p["F3_tab"]
        else:
            F3 = (
                Fe * (-etha) / c115 * c115 ** etha
                + Fe * (1.0 - etha * log115) * etha * c115 ** (etha - 1.0)
                - (F1 * 1.0 + F2 * 2.0 * d115)
            ) / (3.0 * d115 ** 2)

        # F0: match value at rho0 (default), or tabulated.
        if "F0_tab" in p:
            F0 = p["F0_tab"]
        else:
            F0 = (
                Fe * (1.0 - etha * log115) * c115 ** etha
                - (F1 * d115 + F2 * d115 ** 2 + F3 * d115 ** 3)
            )

        # Fn2: match 2nd derivative at rhon = 0.85 rhoe (default), or tabulated.
        if "Fn2_tab" in p:
            Fn2 = p["Fn2_tab"]
        else:
            Fn2 = (F2 * 2.0 + F3 * 6.0 * d085_neg) / (2.0 / c085 ** 2)

        # Fn1: match 1st derivative at rhon (default), or tabulated.
        if "Fn1_tab" in p:
            Fn1 = p["Fn1_tab"]
        else:
            Fn1 = (F1 + F2 * 2.0 * d085_neg + F3 * 3.0 * d085_neg ** 2) / (1.0 / c085)

        # Fn0: match value at rhon (default), or tabulated.
        if "Fn0_tab" in p:
            Fn0 = p["Fn0_tab"]
        else:
            Fn0 = F0 + F1 * d085_neg + F2 * d085_neg ** 2 + F3 * d085_neg ** 3

        # Fm0-3 (low-density branch): ZW2004 does not tabulate these, so they
        # are ALWAYS rebuilt here from whichever {Fn0,Fn1,Fn2,Fn3} are active
        # above (tabulated or derived) -- never independently overridden.
        # Fm2: match 2nd derivative at rhol = rhom*rhoe
        u = rhom / c085 - 1.0  # rhol/rhon - 1
        Fm2 = (
            Fn2 * (2.0 / c085 ** 2) + Fn3 * (6.0 / c085 ** 2) * u
        ) / (2.0 / rhom ** 2)

        # Fm1: match 1st derivative at rhol
        Fm1 = (
            Fn1 / c085
            + Fn2 * 2.0 / c085 * u
            + Fn3 * 3.0 / c085 * u ** 2
        ) / (1.0 / rhom)

        # Fm0: match value at rhol
        Fm0 = Fn0 + Fn1 * u + Fn2 * u ** 2 + Fn3 * u ** 3

        # Fm3: project-specific constraint (template line 80)
        Fm3 = Fm0 + Fm2 - Fm1

        rhol = rhom * rhoe
        rhon = 0.85 * rhoe
        rho0 = 1.15 * rhoe
        # High-density branch normalisation (paper's rho_s). Defaults to
        # rhoe -- the SAME tensor object, so when "rhos" is absent this is a
        # byte-for-byte no-op vs. the pre-existing behaviour.
        rhos = p["rhos"] if "rhos" in p else rhoe

        return dict(
            F0=F0, F1=F1, F2=F2, F3=F3,
            Fn0=Fn0, Fn1=Fn1, Fn2=Fn2, Fn3=Fn3,
            Fm0=Fm0, Fm1=Fm1, Fm2=Fm2, Fm3=Fm3,
            Fe=Fe, etha=etha,
            rhoe=rhoe, rhos=rhos, rhol=rhol, rhon=rhon, rho0=rho0,
        )

    # ------------------------------------------------------------------
    # Embedding F(rho)
    # ------------------------------------------------------------------
    @staticmethod
    def embedding_F(
        rho: torch.Tensor, C: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Piecewise embedding F(rho); branches selected via masks so the
        whole expression remains differentiable.

        Branches:
            0 <= rho < rhol  : cubic in (rho/rhol - 1) with {Fm0..3}
            rhol <= rho < rhon: cubic in (rho/rhon - 1) with {Fn0..3}
            rhon <= rho < rho0: cubic in (rho/rhoe - 1) with {F0..3}
            rho >= rho0      : Fe*(1 - etha*log(rho/rhoe))*(rho/rhoe)^etha
        """
        rho = torch.clamp(rho, min=1e-12)  # avoid log(0)

        rhoe = C["rhoe"]; rhol = C["rhol"]; rhon = C["rhon"]; rho0 = C["rho0"]
        # rho_s: paper's high-density branch normalisation. Defaults to rhoe
        # (see derived_F_constants) so this is a no-op vs. pre-existing
        # behaviour whenever the tabulated override was not supplied.
        rhos = C.get("rhos", rhoe)

        xm = rho / rhol - 1.0
        xn = rho / rhon - 1.0
        x0 = rho / rhoe - 1.0
        xh = rho / rhos

        F_m = C["Fm0"] + C["Fm1"] * xm + C["Fm2"] * xm ** 2 + C["Fm3"] * xm ** 3
        F_n = C["Fn0"] + C["Fn1"] * xn + C["Fn2"] * xn ** 2 + C["Fn3"] * xn ** 3
        F_0 = C["F0"]  + C["F1"]  * x0 + C["F2"]  * x0 ** 2 + C["F3"]  * x0 ** 3
        F_h = C["Fe"] * (1.0 - C["etha"] * torch.log(xh)) * xh ** C["etha"]

        m_m = rho < rhol
        m_n = (rho >= rhol) & (rho < rhon)
        m_0 = (rho >= rhon) & (rho < rho0)
        m_h = rho >= rho0

        F = torch.where(m_m, F_m,
            torch.where(m_n, F_n,
            torch.where(m_0, F_0, F_h)))
        return F

    # ------------------------------------------------------------------
    # Total energy per atom
    # ------------------------------------------------------------------
    def total_energy(
        self,
        a: torch.Tensor,
        p: Dict[str, torch.Tensor],
        C: Dict[str, torch.Tensor],
        shell_n: torch.Tensor = None,
        shell_r: torch.Tensor = None,
    ) -> torch.Tensor:
        """E(a) per BCC atom. a may be shape (B,) or scalar, returns (B,)."""
        neighbor_valid = None
        if shell_n is None and self._effective_structure() == "hcp":
            # Shared complete geometry replaces the legacy six-shell HCP sum.
            # This changes no target: it includes the potential's active tail
            # that the phase/GSFE calculations already included.
            common = _get_common()
            radius, neighbor_valid = common.bounded_cutoff_topology(
                a.reshape(-1), self._cutoff_per_bird(p))
            shell_n, shell_r = common.complete_lattice_shells(
                "hcp", radius, dtype=a.dtype, device=a.device)
        if shell_n is None:
            shell_n = self.shell_n
        if shell_r is None:
            shell_r = self.shell_r

        a = a.reshape(-1, 1)               # (B,1)
        r = shell_r.unsqueeze(0) * a       # (B, S)
        re = (p["lattice_x"] * getattr(self, "_re_over_a", math.sqrt(3.0)/2.0)).unsqueeze(-1)  # (B,1)

        # Broadcast parameter tensors along the shell axis.
        A_ = p["A"].unsqueeze(-1)
        alpha_ = p["alpha"].unsqueeze(-1)
        kappa_ = p["kappa"].unsqueeze(-1)
        B_ = p["B"].unsqueeze(-1)
        beta_ = p["beta"].unsqueeze(-1)
        lamda_ = p["lamda"].unsqueeze(-1)
        fe_ = p["fe"].unsqueeze(-1)

        phi = self.pair_potential(r, re, A_, alpha_, kappa_, B_, beta_, lamda_)
        f_e = self.electron_density(r, re, fe_, beta_, lamda_)

        # Hard cutoff at r_cutoff per bird (adaptive — matches the LAMMPS EAM
        # table cutoff set by template.prm's dis_List).
        rcut = self._cutoff_per_bird(p).unsqueeze(-1)              # (B, 1)
        mask = (r < rcut).to(phi.dtype)
        phi = phi * mask
        f_e = f_e * mask

        n = shell_n.unsqueeze(0)
        pair_sum = 0.5 * (n * phi).sum(dim=-1)
        rho_total = (n * f_e).sum(dim=-1)

        F_embed = self.embedding_F(rho_total, C)
        energy = pair_sum + F_embed
        if neighbor_valid is not None:
            energy = torch.where(neighbor_valid, energy,
                                 torch.full_like(energy, float("nan")))
        return energy

    # ------------------------------------------------------------------
    # Equilibrium lattice constant — Newton iteration on dE/da = 0
    # ------------------------------------------------------------------
    def equilibrium_lattice(
        self,
        p: Dict[str, torch.Tensor],
        C: Dict[str, torch.Tensor],
        n_steps: int = 25,
    ) -> torch.Tensor:
        """Newton iteration on dE/da = 0.

        Iterates without tracking gradients (cheap, robust), then runs a
        single implicit-function-theorem step **with** gradient tracking
        to make ``a0`` differentiable in the input parameters:

            a0 satisfies g(a0, p) = dE/da = 0,
            so   da0/dp = - (d2E/da^2)^{-1} dg/dp.

        We realise this by one final Newton step (g - g/g')/g' = a - g/g'
        evaluated at the converged a*; PyTorch's autograd then propagates
        through that step to give exactly the implicit derivative.
        """
        # Inner iterations: graph-free in the outer loop (we only use the
        # numeric value of a), but autograd.grad needs an active graph
        # for the local Newton derivative — so we wrap the per-iter
        # gradient compute in enable_grad on a detached copy.
        a_init = p["lattice_x"].detach().clone()
        a = a_init.clone()
        # Detached parameter copies for the inner solver
        p_det = {k: v.detach() for k, v in p.items()}
        C_det = {k: v.detach() for k, v in C.items()}
        for _ in range(n_steps):
            with torch.enable_grad():
                a_g = a.detach().requires_grad_(True)
                E = self.total_energy(a_g, p_det, C_det).sum()
                (dE,) = torch.autograd.grad(E, a_g, create_graph=True)
                (d2E,) = torch.autograd.grad(dE.sum(), a_g)
            # Guard against:
            #   - non-positive d2E (saddle/maximum, not a minimum)
            #   - Newton step blowing up (more than 50% of initial lattice)
            # In either case, freeze the solver and let downstream caller flag
            # the bird via the divergence check (|a0/lattice_x - 1| > 0.2).
            step = dE.detach() / (d2E.detach() + 1e-12)
            bad = (d2E.detach() <= 0) | (step.abs() > 0.5 * a_init.abs())
            step = torch.where(bad, torch.zeros_like(step), step)
            a = a - step
        # Differentiable closure: one final Newton step with grad-tracking
        a_star = a.detach()
        # Build a fresh tensor for double-grad
        a_var = a_star.clone().requires_grad_(True)
        E = self.total_energy(a_var, p, C).sum()
        (dE,) = torch.autograd.grad(E, a_var, create_graph=True)
        (d2E,) = torch.autograd.grad(dE.sum(), a_var, create_graph=True)
        # a0 = a* - dE/d2E. At convergence dE ~ 0, so a0 ~ a*, but the
        # autograd graph encodes implicit derivative w.r.t. p.
        a0 = a_star - dE / (d2E + 1e-12)
        return a0

    # ------------------------------------------------------------------
    # Elastic constants — finite-difference 2nd derivatives at a0
    # ------------------------------------------------------------------
    def _energy_at_strain(
        self,
        a0: torch.Tensor,
        p: Dict[str, torch.Tensor],
        C: Dict[str, torch.Tensor],
        F_mat: torch.Tensor,
    ) -> torch.Tensor:
        """DEPRECATED / BROKEN for deviatoric strain — DO NOT USE. Kept only so the
        defect stays inspectable; `_elastic_constants_bcc` now uses
        `_energy_at_strain_vectors` with brute-force full vectors.

        The "good to <1%" claim below is WRONG: measured against LAMMPS on Fe it is
        +76% on C11-C12 and +13% on C44. Only the first 3 shells (26 vectors) are
        deformed by F; shells 4+ are re-evaluated at the isotropic radius
        det(F)^(1/3)*a0, so under a VOLUME-CONSERVING strain they do not respond at
        all. B stays exact (isotropic scaling is exactly what the approximation
        handles), which is why the defect masqueraded as a Cauchy/LAMMPS artifact.

        Energy per atom for a strained BCC cell with deformation F_mat.

        F_mat is shape (B,3,3). Neighbour positions r_vec = a0 * shell_r *
        unit_vec; under F_mat, |F r| is the new distance for each shell.
        Because BCC nearest shells include all 26 directions of the
        symmetry orbits, we cannot use only the radial magnitude — but
        for *uniaxial* and *orthorhombic* strains all shell vectors map to
        the same set of magnitudes (by symmetry) only for isotropic
        scaling. For the deformations we need (uniaxial, orthorhombic,
        shear) we must therefore enumerate explicit shell vectors.

        We do this for the first three BCC shells (covering ~all energy);
        higher shells we approximate as isotropic (re-using radial sum).
        Final elastic constants are dominated by short-range terms so
        this approximation is good to <1%.
        """
        # Build explicit short-shell vectors (in units of a0):
        #   1st (8): ( ±1/2, ±1/2, ±1/2 )
        #   2nd (6): ( ±1, 0, 0 ) and permutations
        #   3rd (12): ( ±1, ±1, 0 ) and permutations
        v1 = torch.tensor([
            [s1, s2, s3]
            for s1 in (0.5, -0.5)
            for s2 in (0.5, -0.5)
            for s3 in (0.5, -0.5)
        ], dtype=a0.dtype, device=a0.device)                       # (8,3)
        v2 = torch.tensor([
            [1, 0, 0], [-1, 0, 0],
            [0, 1, 0], [0, -1, 0],
            [0, 0, 1], [0, 0, -1],
        ], dtype=a0.dtype, device=a0.device)                       # (6,3)
        v3 = torch.tensor([
            [s1, s2, 0] for s1 in (1, -1) for s2 in (1, -1)
        ] + [
            [s1, 0, s2] for s1 in (1, -1) for s2 in (1, -1)
        ] + [
            [0, s1, s2] for s1 in (1, -1) for s2 in (1, -1)
        ], dtype=a0.dtype, device=a0.device)                       # (12,3)
        # We do NOT include further shells here; their contribution is
        # subtracted from the isotropic part and re-added below.

        explicit_vecs = torch.cat([v1, v2, v3], dim=0)              # (26,3)
        explicit_n = explicit_vecs.shape[0]

        B = a0.shape[0]
        a0_b = a0.reshape(-1, 1, 1)                                 # (B,1,1)
        # Deformed neighbour vectors: r' = F (a0 * v)
        # shape: (B, N, 3) = (B,3,3) @ (N,3,1) ... use einsum
        ev = explicit_vecs.unsqueeze(0)                             # (1,N,3)
        r_def = torch.einsum("bij,bnj->bni", F_mat, a0_b * ev)      # (B,N,3)
        r_mag = torch.linalg.norm(r_def, dim=-1)                    # (B,N)

        re = (p["lattice_x"] * getattr(self, "_re_over_a", math.sqrt(3.0)/2.0)).unsqueeze(-1)
        A_ = p["A"].unsqueeze(-1); alpha_ = p["alpha"].unsqueeze(-1)
        kappa_ = p["kappa"].unsqueeze(-1); B_ = p["B"].unsqueeze(-1)
        beta_ = p["beta"].unsqueeze(-1); lamda_ = p["lamda"].unsqueeze(-1)
        fe_ = p["fe"].unsqueeze(-1)

        phi = self.pair_potential(r_mag, re, A_, alpha_, kappa_, B_, beta_, lamda_)
        f_e = self.electron_density(r_mag, re, fe_, beta_, lamda_)
        # Per-bird adaptive cutoff (matches LAMMPS EAM table)
        rcut_b = self._cutoff_per_bird(p).unsqueeze(-1)             # (B,1)
        mask_exp = (r_mag < rcut_b).to(phi.dtype)
        phi = phi * mask_exp
        f_e = f_e * mask_exp
        # weight = 1 per explicit vector (already enumerates the orbit)
        pair_exp = 0.5 * phi.sum(dim=-1)
        rho_exp = f_e.sum(dim=-1)

        # Higher shells (4..6) — treat isotropically (use r_norm * a_iso,
        # where a_iso = (det F)^{1/3} * a0).
        det_F = torch.linalg.det(F_mat)                             # (B,)
        a_iso = (det_F.abs() ** (1.0 / 3.0)) * a0                   # (B,)
        higher_n = self.shell_n[3:]
        higher_r = self.shell_r[3:]
        r_high = higher_r.unsqueeze(0) * a_iso.unsqueeze(-1)        # (B,Sh)
        phi_h = self.pair_potential(
            r_high, re, A_, alpha_, kappa_, B_, beta_, lamda_,
        )
        f_h = self.electron_density(r_high, re, fe_, beta_, lamda_)
        mask_h = (r_high < rcut_b).to(phi_h.dtype)
        phi_h = phi_h * mask_h
        f_h = f_h * mask_h
        pair_high = 0.5 * (higher_n.unsqueeze(0) * phi_h).sum(dim=-1)
        rho_high = (higher_n.unsqueeze(0) * f_h).sum(dim=-1)

        rho_total = rho_exp + rho_high
        F_embed = self.embedding_F(rho_total, C)
        return pair_exp + pair_high + F_embed

    def elastic_constants(
        self,
        a0: torch.Tensor,
        p: Dict[str, torch.Tensor],
        C: Dict[str, torch.Tensor],
        eps: float = 1e-3,
    ) -> Dict[str, torch.Tensor]:
        """Structure-aware elastic constants (GPa).

        Dispatches on the installed lattice topology:
          bcc — legacy explicit-shell path (unchanged numerics).
          fcc — cubic C11/C12/C44 from brute-force FCC neighbour vectors.
          hcp — hexagonal C11/C12/C13/C33/C44/C66 with c/a and internal
                (sublattice) relaxation; BM is the Voigt average.
        All structures return at least {C11, C12, C44, BM}.
        """
        s = self._effective_structure()
        if s == "bcc":
            return self._elastic_constants_bcc(a0, p, C, eps)
        if s == "fcc":
            return self._elastic_constants_fcc(a0, p, C, eps)
        if s == "hcp":
            return self._elastic_constants_hcp(a0, p, C, eps)
        raise ValueError(f"Unknown structure {s!r}")

    def _energy_at_strain_vectors(
        self,
        a0: torch.Tensor,
        p: Dict[str, torch.Tensor],
        C: Dict[str, torch.Tensor],
        F_mat: torch.Tensor,
        vecs: torch.Tensor,
        vecs_AB: torch.Tensor = None,
        u: torch.Tensor = None,
    ) -> torch.Tensor:
        """Per-atom energy under deformation gradient F from explicit vectors.

        vecs:    (N,3) neighbour vectors in units of a (same-sublattice for
                 HCP, the full set for cubic lattices).
        vecs_AB: optional (K,3) other-sublattice vectors (HCP); the relative
                 sublattice displacement `u` (B,3, in Å) is added to these
                 AFTER deformation, enabling internal relaxation.
        """
        a0_b = a0.reshape(-1, 1, 1)                                  # (B,1,1)
        r_def = torch.einsum("bij,bnj->bni", F_mat,
                             a0_b * vecs.unsqueeze(0))               # (B,N,3)
        if vecs_AB is not None:
            r_ab = torch.einsum("bij,bkj->bki", F_mat,
                                a0_b * vecs_AB.unsqueeze(0))         # (B,K,3)
            if u is not None:
                r_ab = r_ab + u.unsqueeze(1)
            r_def = torch.cat([r_def, r_ab], dim=1)
        r_mag = torch.linalg.norm(r_def, dim=-1)                     # (B,M)

        re = (p["lattice_x"] * getattr(self, "_re_over_a", math.sqrt(3.0)/2.0)).unsqueeze(-1)
        A_ = p["A"].unsqueeze(-1); alpha_ = p["alpha"].unsqueeze(-1)
        kappa_ = p["kappa"].unsqueeze(-1); B_ = p["B"].unsqueeze(-1)
        beta_ = p["beta"].unsqueeze(-1); lamda_ = p["lamda"].unsqueeze(-1)
        fe_ = p["fe"].unsqueeze(-1)

        phi = self.pair_potential(r_mag, re, A_, alpha_, kappa_, B_, beta_, lamda_)
        f_e = self.electron_density(r_mag, re, fe_, beta_, lamda_)
        rcut_b = self._cutoff_per_bird(p).unsqueeze(-1)
        mask = (r_mag < rcut_b).to(phi.dtype)
        phi = phi * mask
        f_e = f_e * mask
        pair = 0.5 * phi.sum(dim=-1)
        rho = f_e.sum(dim=-1)
        return pair + self.embedding_F(rho, C)

    def _bcc_strain_vecs(
        self,
        a0: torch.Tensor,
        p: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Full BCC neighbour vectors (units of a) covering EVERY bird's cutoff.

        The per-bird cutoff is `_cutoff_per_bird(p)` in Angstrom while the vectors
        are in units of a, so the enumeration radius must cover
        max(rcut / a0) over the batch. Cached and re-enumerated only when a batch
        needs a larger radius than the cache holds (the Python enumeration is far
        too slow to run per call).
        """
        common = _get_common()
        # HARD CLAMP (fixed 2026-08-23): `need` is rcut/a0, and a Sobol draw can
        # produce a pathological a0 far below any real lattice constant. Unclamped,
        # need blew up to ~80, the enumeration returned ~8.6M vectors and the batch
        # asked CUDA for 4626 GiB. Real bcc metals need <= 2.8 (rcut is clamped to
        # >= 8 A and bcc a0 >= 2.8 A), so 3.6 leaves ~30% headroom at ~390 vectors.
        # Birds beyond the clamp have a collapsed lattice and are rejected by the
        # Born/physics guards anyway.
        NEED_MAX = 3.6
        raw = (self._cutoff_per_bird(p).reshape(-1)
               / a0.reshape(-1).clamp_min(1e-6))
        raw = torch.nan_to_num(raw, nan=1.0, posinf=NEED_MAX, neginf=1.0)
        need = min(float(raw.max().detach().cpu()) * 1.02, NEED_MAX)
        cache = getattr(self, "_bcc_strain_vecs_cache", None)
        if cache is None or cache[0] < need:
            vecs = common.enumerate_neighbor_vectors(
                "bcc", rmax_over_a=need, dtype=torch.float64)["vecs"]
            self._bcc_strain_vecs_cache = (need, vecs)
        return self._bcc_strain_vecs_cache[1].to(device=a0.device, dtype=a0.dtype)

    def _elastic_constants_fcc(
        self,
        a0: torch.Tensor,
        p: Dict[str, torch.Tensor],
        C: Dict[str, torch.Tensor],
        eps: float = 1e-3,
    ) -> Dict[str, torch.Tensor]:
        """Cubic C11/C12/C44 for FCC via explicit neighbour vectors.

        Same three deformation modes as the BCC path; V_per_atom = a^3/4.
        """
        common = _get_common()
        vecs = common.enumerate_neighbor_vectors("fcc")["vecs"].to(
            device=a0.device, dtype=a0.dtype)
        B = a0.shape[0]
        dtype, device = a0.dtype, a0.device

        def deform(F):
            return self._energy_at_strain_vectors(a0, p, C, F, vecs)

        def diag_F(dx, dy, dz):
            return torch.diag_embed(torch.stack([
                torch.full_like(a0, 1.0 + dx),
                torch.full_like(a0, 1.0 + dy),
                torch.full_like(a0, 1.0 + dz)], dim=-1))

        I3 = diag_F(0.0, 0.0, 0.0)
        E0 = deform(I3)
        d2_uni = (deform(diag_F(+eps, 0, 0)) + deform(diag_F(-eps, 0, 0))
                  - 2.0 * E0) / eps ** 2
        d2_ortho = (deform(diag_F(+eps, -eps, 0)) + deform(diag_F(-eps, +eps, 0))
                    - 2.0 * E0) / eps ** 2
        Fp = I3.clone(); Fp[:, 0, 1] = eps; Fp[:, 1, 0] = eps
        Fm = I3.clone(); Fm[:, 0, 1] = -eps; Fm[:, 1, 0] = -eps
        d2_shear = (deform(Fp) + deform(Fm) - 2.0 * E0) / eps ** 2

        V_per_atom = a0 ** 3 / 4.0
        inv = EV_PER_A3_TO_GPA / V_per_atom
        C11 = d2_uni * inv
        C12 = C11 - 0.5 * d2_ortho * inv
        C44 = 0.25 * d2_shear * inv
        BM = (C11 + 2.0 * C12) / 3.0
        return dict(C11=C11, C12=C12, C44=C44, BM=BM)

    def _elastic_constants_hcp(
        self,
        a0: torch.Tensor,
        p: Dict[str, torch.Tensor],
        C: Dict[str, torch.Tensor],
        eps: float = 1e-3,
        n_relax_ca: int = 8,
        n_relax_u: int = 3,
    ) -> Dict[str, torch.Tensor]:
        """Hexagonal elastic constants C11, C12, C13, C33, C44 (+C66, BM).

        Steps
        -----
        1. Relax basal (g) and axial (h) scale factors at fixed ideal-c/a
           topology (2-D Newton), so finite differences run at zero stress.
           a_eff = g*a0 (basal), c_eff = h*a0*sqrt(8/3).
        2. Symmetric 2nd-order FD in five deformation modes, each with the
           internal sublattice displacement u relaxed (Newton on the 3x3
           Hessian). Per-atom energy of the A sublattice equals the B
           sublattice by symmetry, so E_A is THE per-atom energy.
        3. BM is the Voigt average (2(C11+C12) + 4C13 + C33)/9.

        Modes (Voigt, z = c axis; engineering shear gamma = 2*eps):
           diag(1±e,1,1)      -> d2 = C11 * V
           diag(1,1,1±e)      -> d2 = C33 * V
           diag(1±e,1±e,1)    -> d2 = 2(C11+C12) * V
           diag(1±e,1,1±e)    -> d2 = (C11+C33+2C13) * V
           xz shear (sym ±e)  -> d2 = 4*C44 * V
           xy shear (sym ±e)  -> d2 = 4*C66 * V   [check: C66=(C11-C12)/2]
        """
        common = _get_common()
        # Include every bond that can enter during bounded basal/axial
        # relaxation and the small elastic deformation; no six-shell tail.
        min_scale = max(0.05, 1.0 - 0.05*n_relax_ca) * (1.0 - 2*abs(eps))
        radius, neighbor_valid = common.bounded_cutoff_topology(
            min_scale*a0, self._cutoff_per_bird(p))
        nb = common.enumerate_neighbor_vectors("hcp", rmax_over_a=radius)
        vAA = nb["vecs_AA"].to(device=a0.device, dtype=a0.dtype)
        vAB = nb["vecs_AB"].to(device=a0.device, dtype=a0.dtype)
        B = a0.shape[0]
        dtype, device = a0.dtype, a0.device
        ca0 = math.sqrt(8.0 / 3.0)

        p_det = {k: v.detach() for k, v in p.items()}
        C_det = {k: v.detach() for k, v in C.items()}
        a0_det = a0.detach()

        def energy(F, u=None, det=False):
            return self._energy_at_strain_vectors(
                a0_det if det else a0, p_det if det else p,
                C_det if det else C, F, vAA, vAB, u)

        # ---- 1) relax basal/axial scales (2x2 Newton, detached) ----
        g = torch.ones(B, dtype=dtype, device=device)
        h = torch.ones(B, dtype=dtype, device=device)
        for _ in range(n_relax_ca):
            gh = torch.stack([g, h], dim=-1).requires_grad_(True)
            F = torch.diag_embed(torch.stack(
                [gh[:, 0], gh[:, 0], gh[:, 1]], dim=-1))
            E = energy(F, det=True).sum()
            (grad,) = torch.autograd.grad(E, gh, create_graph=True)   # (B,2)
            H_rows = []
            for j in range(2):
                (Hj,) = torch.autograd.grad(grad[:, j].sum(), gh,
                                            retain_graph=True)
                H_rows.append(Hj)
            H = torch.stack(H_rows, dim=1).detach()                  # (B,2,2)
            gvec = grad.detach()
            ridge = 1e-10 * torch.eye(2, dtype=dtype, device=device)
            step = torch.linalg.solve(H + ridge, gvec.unsqueeze(-1)).squeeze(-1)
            step = step.clamp(-0.05, 0.05)
            g = g - step[:, 0]
            h = h - step[:, 1]
        F0 = torch.diag_embed(torch.stack([g, h], dim=-1)[:, [0, 0, 1]])  # (B,3,3)

        # ---- 1b) differentiable (g,h) via one IFT Newton step ----
        # The loop above ran detached (numeric value only). This final step
        # re-attaches g*,h* to the parameters so the returned a_basal / c_axial
        # (hence c_over_a) carry gradients w.r.t. p, mirroring the pattern in
        # equilibrium_lattice. The elastic-constant FD below still uses the
        # detached (g,h)/F0, so C11..C66 and V are numerically unchanged.
        #
        # The IFT step needs grad enabled (torch.autograd.grad, create_graph).
        # Under torch.no_grad() (e.g. a caller that only wants the numeric c/a)
        # that would raise, so fall back to the detached g,h there -- c/a is then
        # returned but non-differentiable, exactly as the elastics already are.
        gh_star = torch.stack([g, h], dim=-1).detach()
        if torch.is_grad_enabled():
            gh_var = gh_star.clone().requires_grad_(True)
            F_gh = torch.diag_embed(gh_var[:, [0, 0, 1]])
            E_gh = energy(F_gh, det=False).sum()
            (grad_gh,) = torch.autograd.grad(E_gh, gh_var, create_graph=True)
            H_gh_rows = []
            for j in range(2):
                (Hj,) = torch.autograd.grad(grad_gh[:, j].sum(), gh_var,
                                            create_graph=True)
                H_gh_rows.append(Hj)
            H_gh = torch.stack(H_gh_rows, dim=1)                   # (B,2,2)
            ridge_gh = 1e-10 * torch.eye(2, dtype=dtype, device=device)
            step_gh = torch.linalg.solve(
                H_gh + ridge_gh, grad_gh.unsqueeze(-1)).squeeze(-1)
            gh_diff = gh_star - step_gh                            # differentiable
        else:
            gh_diff = gh_star                                      # numeric only
        g_d = gh_diff[:, 0]
        h_d = gh_diff[:, 1]

        # ---- 2) internal relaxation helper ----
        def relaxed_energy(dF):
            F = torch.matmul(dF, F0)
            u = torch.zeros(B, 3, dtype=dtype, device=device)
            for _ in range(n_relax_u):
                u_g = u.detach().requires_grad_(True)
                E = energy(F, u_g, det=True).sum()
                (grad,) = torch.autograd.grad(E, u_g, create_graph=True)
                H_rows = []
                for j in range(3):
                    (Hj,) = torch.autograd.grad(grad[:, j].sum(), u_g,
                                                retain_graph=True)
                    H_rows.append(Hj)
                H = torch.stack(H_rows, dim=1).detach()              # (B,3,3)
                ridge = 1e-10 * torch.eye(3, dtype=dtype, device=device)
                step = torch.linalg.solve(
                    H + ridge, grad.detach().unsqueeze(-1)).squeeze(-1)
                u = u - step.clamp(-0.05, 0.05)
            return energy(F, u, det=False)

        def diag_dF(dx, dy, dz):
            return torch.diag_embed(torch.stack([
                torch.full_like(a0, 1.0 + dx),
                torch.full_like(a0, 1.0 + dy),
                torch.full_like(a0, 1.0 + dz)], dim=-1))

        def shear_dF(i, j, e):
            F = torch.eye(3, dtype=dtype, device=device).expand(B, 3, 3).clone()
            F[:, i, j] = e
            F[:, j, i] = e
            return F

        E0 = relaxed_energy(diag_dF(0, 0, 0))
        d2 = {}
        for key, Fp_, Fm_ in (
            ("uni_x", diag_dF(+eps, 0, 0), diag_dF(-eps, 0, 0)),
            ("uni_z", diag_dF(0, 0, +eps), diag_dF(0, 0, -eps)),
            ("bi_xy", diag_dF(+eps, +eps, 0), diag_dF(-eps, -eps, 0)),
            ("bi_xz", diag_dF(+eps, 0, +eps), diag_dF(-eps, 0, -eps)),
            ("sh_xz", shear_dF(0, 2, +eps), shear_dF(0, 2, -eps)),
            ("sh_xy", shear_dF(0, 1, +eps), shear_dF(0, 1, -eps)),
        ):
            d2[key] = (relaxed_energy(Fp_) + relaxed_energy(Fm_)
                       - 2.0 * E0) / eps ** 2

        a_eff = g * a0
        c_eff = h * a0 * ca0
        V_per_atom = (math.sqrt(3.0) / 2.0) * a_eff ** 2 * c_eff / 2.0
        inv = EV_PER_A3_TO_GPA / V_per_atom

        C11 = d2["uni_x"] * inv
        C33 = d2["uni_z"] * inv
        C12 = 0.5 * d2["bi_xy"] * inv - C11
        C13 = 0.5 * (d2["bi_xz"] * inv - C11 - C33)
        C44 = 0.25 * d2["sh_xz"] * inv
        C66 = 0.25 * d2["sh_xy"] * inv
        BM = (2.0 * (C11 + C12) + 4.0 * C13 + C33) / 9.0
        # a_basal / c_axial reported from the DIFFERENTIABLE (g_d,h_d) so that
        # c_over_a is optimizable; values equal a_eff/c_eff at convergence.
        result = dict(C11=C11, C12=C12, C44=C44, BM=BM,
                      C13=C13, C33=C33, C66=C66,
                      a_basal=g_d * a0, c_axial=h_d * a0 * ca0)
        return {key: torch.where(neighbor_valid, value,
                                  torch.full_like(value, float("nan")))
                for key, value in result.items()}

    def _elastic_constants_bcc(
        self,
        a0: torch.Tensor,
        p: Dict[str, torch.Tensor],
        C: Dict[str, torch.Tensor],
        eps: float = 1e-3,
    ) -> Dict[str, torch.Tensor]:
        """Compute C11, C12, C44 via 2nd-order finite differences.

        Strain mode mapping (cubic Voigt convention, V0 = a^3):
            uniaxial-x:  F = diag(1+eps, 1, 1)
                         d2E/dV0/deps^2 = C11
            orthorhombic: F = diag(1+eps, 1-eps, 1)
                         d2E/dV0/deps^2 = 2*(C11 - C12)
            simple shear (xy): F = I + eps * (e_x e_y^T + e_y e_x^T)
                         (engineering strain; gamma = 2*eps_xy)
                         d2E/dV0/deps^2 = 4*C44   (since gamma^2=4 eps^2)
        Units: E in eV, V0 in A^3 -> C in eV/A^3 -> GPa via factor 160.218.
        """
        B = a0.shape[0]
        device = a0.device
        dtype = a0.dtype
        I3 = torch.eye(3, dtype=dtype, device=device).expand(B, 3, 3)

        # FIXED 2026-08-23: was `self._energy_at_strain(...)`, which deformed only
        # the first 3 BCC shells (26 vectors) and treated shells 4+ isotropically.
        # Volume-conserving strains therefore got NO response from the outer shells
        # (142 of 168 neighbours inside the 8 A cutoff for Fe), leaving B exact but
        # C11-C12 +76% wrong vs LAMMPS. Now uses the same brute-force full-vector
        # path fcc/hcp already use; verified against LAMMPS to 0.1% on C11-C12.
        vecs = self._bcc_strain_vecs(a0, p)

        def deform(F: torch.Tensor) -> torch.Tensor:
            return self._energy_at_strain_vectors(a0, p, C, F, vecs)

        # Reference energy
        E0 = deform(I3)

        # Uniaxial-x
        Fp = I3.clone(); Fp = Fp.contiguous();
        Fp = torch.diag_embed(torch.stack([
            1.0 + eps + torch.zeros_like(a0),
            torch.ones_like(a0),
            torch.ones_like(a0),
        ], dim=-1))
        Fm = torch.diag_embed(torch.stack([
            1.0 - eps + torch.zeros_like(a0),
            torch.ones_like(a0),
            torch.ones_like(a0),
        ], dim=-1))
        E_p = deform(Fp); E_m = deform(Fm)
        d2_uni = (E_p + E_m - 2.0 * E0) / (eps ** 2)

        # Orthorhombic (volume-conserving to O(eps^2))
        Fp = torch.diag_embed(torch.stack([
            1.0 + eps + torch.zeros_like(a0),
            1.0 - eps + torch.zeros_like(a0),
            torch.ones_like(a0),
        ], dim=-1))
        Fm = torch.diag_embed(torch.stack([
            1.0 - eps + torch.zeros_like(a0),
            1.0 + eps + torch.zeros_like(a0),
            torch.ones_like(a0),
        ], dim=-1))
        E_op = deform(Fp); E_om = deform(Fm)
        d2_ortho = (E_op + E_om - 2.0 * E0) / (eps ** 2)

        # Shear (xy)
        zero = torch.zeros_like(a0)
        e = eps + zero
        Fp = I3.clone().contiguous()
        # Build (B,3,3) tensor with off-diagonals eps
        Fp = torch.zeros(B, 3, 3, dtype=dtype, device=device)
        Fp[:, 0, 0] = 1.0; Fp[:, 1, 1] = 1.0; Fp[:, 2, 2] = 1.0
        Fp[:, 0, 1] = eps; Fp[:, 1, 0] = eps
        Fm = torch.zeros(B, 3, 3, dtype=dtype, device=device)
        Fm[:, 0, 0] = 1.0; Fm[:, 1, 1] = 1.0; Fm[:, 2, 2] = 1.0
        Fm[:, 0, 1] = -eps; Fm[:, 1, 0] = -eps
        E_sp = deform(Fp); E_sm = deform(Fm)
        d2_shear = (E_sp + E_sm - 2.0 * E0) / (eps ** 2)

        V0 = a0 ** 3  # BCC primitive cell volume per atom = a^3 / 2;
                      # but our energy is *per atom*, and the standard
                      # convention E_per_atom = E_cell / N_atoms with
                      # V_per_atom = a^3 / 2 (BCC). So we divide by
                      # a^3/2 to get GPa.
        V_per_atom = V0 / 2.0

        # eV/A^3 -> GPa
        C11_GPa = (d2_uni / V_per_atom) * EV_PER_A3_TO_GPA
        # 2*(C11 - C12) = d2_ortho / V
        C12_GPa = C11_GPa - 0.5 * (d2_ortho / V_per_atom) * EV_PER_A3_TO_GPA
        # 4 * C44 = d2_shear / V
        C44_GPa = 0.25 * (d2_shear / V_per_atom) * EV_PER_A3_TO_GPA

        BM_GPa = (C11_GPa + 2.0 * C12_GPa) / 3.0
        return dict(C11=C11_GPa, C12=C12_GPa, C44=C44_GPa, BM=BM_GPa)

    # ------------------------------------------------------------------
    # Surface energies (unrelaxed, sum-of-broken-bonds)
    # ------------------------------------------------------------------
    def _surface_geometry(self, dtype, device):
        """(all_vecs, nhats{key:(nhat, d_inter/a)}, area_per_atom) for self.structure.

        Single source for all four surface methods. Returns ``None`` when the
        structure has no cubic (hkl) geometry row (HCP), so callers report NaN
        instead of a silently-wrong cubic answer.

        Every surface method used to carry its own copy of a hard-coded 88-vector
        BCC shell list plus BCC normals/areas/spacings. That is why an FCC
        parameter set produced BCC surface energies: nothing in the arithmetic
        can notice that the neighbour set belongs to a different lattice.
        """
        common = _get_common()
        s = self._effective_structure()
        if s not in common.SURFACE_GEOMETRY:
            return None
        all_vecs = common.enumerate_neighbor_vectors(
            s, rmax_over_a=common.SURFACE_RMAX_OVER_A[s], dtype=dtype,
        )["vecs"].to(device=device)
        geom = common.SURFACE_GEOMETRY[s]
        dspac = common.INTERPLANAR_SPACING[s]
        nhats, area_per_atom = {}, {}
        for key, (ndir, area_units) in geom.items():
            n = torch.tensor(ndir, dtype=dtype, device=device)
            nhats[key] = (n / torch.linalg.norm(n), dspac[key])
            area_per_atom[key] = area_units
        return all_vecs, nhats, area_per_atom

    def _re_of(self, p, detach: bool = False) -> torch.Tensor:
        """Equilibrium 1NN distance re = re_over_a * a, as (B,1).

        Uses the structure's own 1NN ratio. The surface relaxers previously
        hard-coded sqrt(3)/2 (BCC) here, which would silently apply the BCC
        bond length to an FCC crystal (sqrt(2)/2).
        """
        lx = p["lattice_x"].detach() if detach else p["lattice_x"]
        return (lx * getattr(self, "_re_over_a", math.sqrt(3.0) / 2.0)).unsqueeze(-1)

    def energy_of_neighbors(
        self,
        a0: torch.Tensor,
        u: torch.Tensor,
        p: Dict[str, torch.Tensor],
        C: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Per-atom energy (eV) of one atom whose neighbour vectors are ``u``.

        ``u`` is (Nk,3) in units of a, shared across the bird batch; returns (B,).
        This is the single-atom EAM sum

            E = 1/2 sum_n phi(r_n) + F( sum_n f(r_n) )

        truncated at the bird's own cutoff. It is the primitive that both the
        half-space surface model and the vacancy energy are built from -- a
        broken bond is a broken bond, whether it was broken by a cleavage plane
        or by a missing atom.
        """
        r_norms = torch.linalg.norm(u, dim=-1)                   # (Nk,)
        r = r_norms.unsqueeze(0) * a0.unsqueeze(-1)              # (B,Nk)
        re = self._re_of(p)
        A_ = p["A"].unsqueeze(-1); alpha_ = p["alpha"].unsqueeze(-1)
        kappa_ = p["kappa"].unsqueeze(-1); B_ = p["B"].unsqueeze(-1)
        beta_ = p["beta"].unsqueeze(-1); lamda_ = p["lamda"].unsqueeze(-1)
        fe_ = p["fe"].unsqueeze(-1)

        phi = self.pair_potential(r, re, A_, alpha_, kappa_, B_, beta_, lamda_)
        f_e = self.electron_density(r, re, fe_, beta_, lamda_)
        mask = (r < self._cutoff_per_bird(p).unsqueeze(-1)).to(phi.dtype)
        return 0.5 * (phi * mask).sum(dim=-1) + self.embedding_F((f_e * mask).sum(dim=-1), C)

    def vacancy_formation_energy(
        self,
        a0: torch.Tensor,
        E_per_atom_bulk: torch.Tensor,
        p: Dict[str, torch.Tensor],
        C: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Unrelaxed vacancy formation energy (eV), batched over birds."""
        common = _get_common()
        s = self._effective_structure()
        if s not in common.VACANCY_RMAX_OVER_A:
            return torch.full_like(a0, float("nan"))
        radius = common.VACANCY_RMAX_OVER_A[s]
        valid = torch.ones_like(a0, dtype=torch.bool)
        if s == "hcp":
            radius, valid = common.bounded_cutoff_topology(
                a0, self._cutoff_per_bird(p), minimum=radius)
        value = common.vacancy_formation_unrelaxed(
            lambda a, u: self.energy_of_neighbors(a, u, p, C),
            a0, E_per_atom_bulk, s,
            rmax_over_a=radius,
            dtype=a0.dtype,
        )
        return torch.where(valid, value, torch.full_like(value, float("nan")))

    def _pair_terms(self, p, C, detach: bool = False):
        """Closure pair: (phi, f_e) already cutoff-masked, and the F(rho) branch.

        Exactly the terms `energy_of_neighbors` sums -- factored out so the
        relaxed-vacancy supercell can scatter them over sites instead of
        summing them over one atom.  Same expressions, same cutoff, so the two
        vacancy paths cannot silently disagree on the physics.

        ``detach=True`` cuts the parameter graph, for the relaxation phase --
        see eam_common.vacancy_formation_relaxed for why that is required and
        not merely an optimisation.
        """
        if detach:
            p = {k: v.detach() for k, v in p.items()}
            C = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in C.items()}
        re = self._re_of(p)
        A_ = p["A"].unsqueeze(-1); alpha_ = p["alpha"].unsqueeze(-1)
        kappa_ = p["kappa"].unsqueeze(-1); B_ = p["B"].unsqueeze(-1)
        beta_ = p["beta"].unsqueeze(-1); lamda_ = p["lamda"].unsqueeze(-1)
        fe_ = p["fe"].unsqueeze(-1)
        rcut = self._cutoff_per_bird(p).unsqueeze(-1)

        def pair_terms(a, r):
            phi = self.pair_potential(r, re, A_, alpha_, kappa_, B_, beta_, lamda_)
            f_e = self.electron_density(r, re, fe_, beta_, lamda_)
            mask = (r < rcut).to(phi.dtype)
            return phi * mask, f_e * mask

        # embedding_F broadcasts C's (B,) entries against rho.  The supercell
        # hands it rho as (B,A), so the constants need an explicit site axis --
        # at B=1 the shapes broadcast either way and the bug would hide.
        C_site = {k: (t.unsqueeze(-1) if torch.is_tensor(t) and t.dim() == 1 else t)
                  for k, t in C.items()}
        return pair_terms, lambda rho: self.embedding_F(rho, C_site)

    def vacancy_formation_energy_relaxed(
        self,
        a0: torch.Tensor,
        E_per_atom_bulk: torch.Tensor,
        p: Dict[str, torch.Tensor],
        C: Dict[str, torch.Tensor],
        L: int = 6,
        n_steps: int = 60,
        reduced: bool = False,
    ):
        """Relaxed VFE (eV) + convergence info -- see eam_common for the method.

        Orders of magnitude costlier than the unrelaxed sum; this is the
        report-tier quantity, not an inner-loop one.

        ``reduced=False`` (default, unchanged behaviour) runs the full
        3*A-DOF relaxer ``eam_common.vacancy_formation_relaxed``. ``reduced=True``
        routes to the symmetry-reduced cubic variant
        ``eam_common.vacancy_formation_relaxed_reduced`` (bcc/fcc only), which
        relaxes over the symmetry-invariant subspace and sums energy over orbit
        representatives -- an exact reformulation (variational, so it can only
        equal the full answer, never beat it; gated in
        tests/test_surfaces_vacancy.py) that is ~8x cheaper and is what makes
        the full Sobol campaign feasible. Same ``(E_v, info)`` contract either
        way. Passing ``reduced=True`` for an hcp structure raises inside the
        backbone (no cubic point group over its cell).
        """
        common = _get_common()
        s = self._effective_structure()
        if s not in common.VACANCY_RMAX_OVER_A:
            return torch.full_like(a0, float("nan")), {}
        relaxer = (common.vacancy_formation_relaxed_reduced if reduced
                   else common.vacancy_formation_relaxed)
        radius = common.VACANCY_RMAX_OVER_A[s]
        valid = torch.ones_like(a0, dtype=torch.bool)
        if s == "hcp":
            radius, valid = common.bounded_cutoff_topology(
                a0, self._cutoff_per_bird(p), minimum=radius)
            # Include a skin for bonds that enter the potential cutoff as the
            # defect relaxes. Enlarge the cell to preserve minimum-image safety.
            radius += 0.30
            L = max(L, int(math.floor(2*radius)) + 1)
        value, info = relaxer(
            lambda detach: self._pair_terms(p, C, detach=detach),
            a0, E_per_atom_bulk, s,
            L=L, rmax_over_a=radius,
            n_steps=n_steps, dtype=a0.dtype,
        )
        info.update(supercell_L=L, neighbor_radius_over_a=radius,
                    neighbor_skin_over_a=0.30 if s == "hcp" else 0.0)
        return torch.where(valid, value, torch.full_like(value, float("nan"))), info

    def surface_energies(
        self,
        a0: torch.Tensor,
        E_per_atom_bulk: torch.Tensor,
        p: Dict[str, torch.Tensor],
        C: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Compute unrelaxed S100, S110, S111 (mJ/m^2).

        We model a half-space: for an atom sitting in the surface plane,
        enumerate the BCC neighbour vectors and keep only those with
        z >= 0 (i.e. atoms not in the removed half). The "bulk reference"
        for each retained neighbour is the same bond's contribution in
        the full crystal — so

            E_surface_per_atom = 0.5 * sum_{n: z_n >= 0} phi(r_n)
                               + F( sum_{n: z_n >= 0} f(r_n) )

        and S = (E_surface_per_atom - E_bulk_per_atom) / A_per_atom,
        where A_per_atom is the area each surface atom occupies on the
        (hkl) plane.

        Areas per surface atom (BCC):
            (100): a^2       (one atom per a^2)
            (110): a^2*sqrt(2)/2  (one atom per a^2 sqrt(2)/2)
            (111): a^2*sqrt(3)    (one atom per a^2 sqrt(3))

        Surface convention: 2 surfaces are created by cleavage, so
            S = (E_slab - N E_bulk) / (2 A);
        when modelling a single atom in a half-space, the factor of 2 is
        already absorbed (we only remove one half of the neighbours):
            S = (E_half_atom - E_bulk_atom) / A_per_atom.
        """
        B = a0.shape[0]
        device = a0.device
        dtype = a0.dtype
        # HCP has no cubic (hkl) geometry row -- basal/prism planes need a
        # different construction. Report NaN rather than a BCC number for it.
        _geom = self._surface_geometry(dtype, device)
        if _geom is None:
            nan = torch.full_like(a0, float("nan"))
            return {"S100": nan, "S110": nan.clone(), "S111": nan.clone()}
        all_vecs, _nhats_d, area_per_atom = _geom
        nhats = {k: v[0] for k, v in _nhats_d.items()}

        results: Dict[str, torch.Tensor] = {}
        for key, nhat in nhats.items():
            # projection of each vector onto plane normal
            proj = (all_vecs * nhat.unsqueeze(0)).sum(dim=-1)   # (N,)
            keep = proj > -1e-6                                  # half-space
            kept = all_vecs[keep]                                # (Nk,3)
            r_norms = torch.linalg.norm(kept, dim=-1)            # (Nk,)

            r = r_norms.unsqueeze(0) * a0.unsqueeze(-1)          # (B,Nk)
            re = (p["lattice_x"] * getattr(self, "_re_over_a", math.sqrt(3.0)/2.0)).unsqueeze(-1)
            A_ = p["A"].unsqueeze(-1); alpha_ = p["alpha"].unsqueeze(-1)
            kappa_ = p["kappa"].unsqueeze(-1); B_ = p["B"].unsqueeze(-1)
            beta_ = p["beta"].unsqueeze(-1); lamda_ = p["lamda"].unsqueeze(-1)
            fe_ = p["fe"].unsqueeze(-1)

            phi = self.pair_potential(r, re, A_, alpha_, kappa_, B_, beta_, lamda_)
            f_e = self.electron_density(r, re, fe_, beta_, lamda_)
            rcut_s = self._cutoff_per_bird(p).unsqueeze(-1)          # (B,1)
            mask = (r < rcut_s).to(phi.dtype)
            phi = phi * mask
            f_e = f_e * mask
            pair_half = 0.5 * phi.sum(dim=-1)
            rho_half = f_e.sum(dim=-1)
            F_half = self.embedding_F(rho_half, C)
            E_half = pair_half + F_half

            A_atom = area_per_atom[key] * a0 ** 2                # (B,)
            # eV / A^2 -> mJ/m^2 (factor 16021.766)
            S = (E_half - E_per_atom_bulk) / A_atom * EV_PER_A2_TO_MJ_PER_M2
            results[key] = S
        return results

    # ------------------------------------------------------------------
    # Multi-layer slab (unrelaxed) — improved surface energy
    # ------------------------------------------------------------------
    def surface_energies_slab(
        self,
        a0: torch.Tensor,
        E_per_atom_bulk: torch.Tensor,
        p: Dict[str, torch.Tensor],
        C: Dict[str, torch.Tensor],
        n_layers: int = 10,
    ) -> Dict[str, torch.Tensor]:
        """Multi-layer slab surface energy (unrelaxed).

        Builds a slab with `n_layers` atomic layers along the surface normal.
        Each layer's atom has its own reduced coordination based on its
        depth — captures subsurface contributions that the 1-layer
        half-space model (`surface_energies`) misses.

        Slab thickness = n_layers · d_interlayer, where d_interlayer is the
        BCC interlayer spacing for the (hkl) plane:
            (100): a/2
            (110): a/sqrt(2)
            (111): a*sqrt(3)/6  (using thin-layer spacing; many layers needed)

        For each layer k (depth z_k = (k+0.5)·d_interlayer from top surface):
            for each BCC neighbour vector r_n (88 vectors, 7 shells):
                z_neigh = z_k + r_n · n̂                 [neighbour depth]
                in_slab = (0 ≤ z_neigh ≤ N·d_interlayer)
                in_cutoff = (|r_n|·a < cutoff)
            E_layer_k = ½ Σ_n φ(r_n) · in_slab · in_cutoff
                      + F( Σ_n f(r_n) · in_slab · in_cutoff )
            E_slab_total += E_layer_k

        Surface energy (per face) = (E_slab_total − N · E_bulk) / (2·A_face)
        with A_face = atoms_per_layer × area_per_atom (1 atom/lateral-cell × A).
        """
        B = a0.shape[0]
        device = a0.device
        dtype = a0.dtype
        _geom = self._surface_geometry(dtype, device)
        if _geom is None:
            nan = torch.full_like(a0, float("nan"))
            return {"S100": nan, "S110": nan.clone(), "S111": nan.clone()}
        all_vecs, nhats, area_per_atom = _geom

        # Need re for pair potential
        re = self._re_of(p)                                          # (B,1)
        A_  = p["A"].unsqueeze(-1); alpha_ = p["alpha"].unsqueeze(-1)
        kappa_ = p["kappa"].unsqueeze(-1); B_  = p["B"].unsqueeze(-1)
        beta_  = p["beta"].unsqueeze(-1); lamda_ = p["lamda"].unsqueeze(-1)
        fe_ = p["fe"].unsqueeze(-1)
        rcut = self._cutoff_per_bird(p).unsqueeze(-1)                # (B,1)

        results: Dict[str, torch.Tensor] = {}
        for key, (nhat, d_norm) in nhats.items():
            # z-projection of each neighbour vector (in units of a)
            z_offs = (all_vecs * nhat.unsqueeze(0)).sum(dim=-1)       # (Nv,) in units of a
            r_norms = torch.linalg.norm(all_vecs, dim=-1)             # (Nv,) in units of a

            # Pair distances for each bird (B,Nv) — only depends on a
            r = r_norms.unsqueeze(0) * a0.unsqueeze(-1)              # (B,Nv)
            phi = self.pair_potential(r, re, A_, alpha_, kappa_, B_, beta_, lamda_)
            f_e = self.electron_density(r, re, fe_, beta_, lamda_)
            in_cutoff = (r < rcut).to(phi.dtype)                     # (B,Nv)

            # Layer depths (in units of a) — N_layers of them
            d_inter = d_norm                                          # interlayer / a
            slab_thick = n_layers * d_inter                           # total slab depth / a
            z_layers = (torch.arange(n_layers, dtype=dtype, device=device) + 0.5) * d_inter   # (Nl,)

            # Total slab energy (sum over layers)
            E_slab = torch.zeros(B, dtype=dtype, device=device)
            for k in range(n_layers):
                z_neigh = z_layers[k] + z_offs                       # (Nv,) — depth of each neighbour
                in_slab = ((z_neigh >= 0.0) & (z_neigh <= slab_thick)).to(phi.dtype)  # (Nv,)
                mask = in_cutoff * in_slab.unsqueeze(0)              # (B,Nv)
                pair = 0.5 * (phi * mask).sum(dim=-1)                # (B,)
                rho  = (f_e * mask).sum(dim=-1)                      # (B,)
                F_emb = self.embedding_F(rho, C)
                E_slab = E_slab + (pair + F_emb)                     # (B,)

            # Surface energy: γ = (E_slab − N · E_bulk) / (2 · A_face) · convert
            # A_face = area_per_atom (units of a²) × a²  (1 atom per lateral cell)
            A_face = area_per_atom[key] * a0 ** 2                    # (B,)
            E_excess = E_slab - n_layers * E_per_atom_bulk           # (B,)
            S = E_excess / (2.0 * A_face) * EV_PER_A2_TO_MJ_PER_M2
            results[key] = S
        return results

    # ------------------------------------------------------------------
    # HCP basal/prism slab (unrelaxed) — the cubic surface_energies_slab
    # above returns NaN for hcp (no cubic (hkl) geometry row). hcp needs the
    # 2-sublattice, non-uniform-spacing slab builder in eam_common
    # (_hcp_slab_pattern): basal (0001) is a uniform ABAB stack, but the
    # first-order prism (10-10) is a *puckered double sheet* whose A/B
    # sublattices sit at alternating y-gaps, so the neighbour set of each
    # sublattice differs and the frame handling (cat(AA, -/+AB)) matters.
    # See eam_common.surface_energies_slab + _hcp_slab_pattern for the physics;
    # gated in tests/test_hcp_surfaces.py (zero-vacuum residual, neighbour
    # closure, pair-null analytic ratio 3/(2*sqrt2), n_layers convergence,
    # basal<prism ordering). c/a is pinned to ideal sqrt(8/3) by the emulator's
    # hcp supercell, so these are ideal-c/a facet energies by construction.
    # ------------------------------------------------------------------
    def _closures_hcp(self, p, C):
        import types as _types
        return _types.SimpleNamespace(
            energy_of_neighbors=lambda a0, u: self.energy_of_neighbors(a0, u, p, C))

    def surface_energies_slab_hcp(
        self,
        a0: torch.Tensor,
        E_per_atom_bulk: torch.Tensor,
        p: Dict[str, torch.Tensor],
        C: Dict[str, torch.Tensor],
        n_layers: int = 10,
        rmax_over_a: Optional[float] = None,
        zero_vacuum: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Unrelaxed hcp basal/prism surface energies (mJ/m^2): {S0001, S10m10}.

        Routes to eam_common.surface_energies_slab, which handles hcp's 2-atom
        basis and non-uniform prism spacing (the cubic surface methods on this
        class return NaN for hcp). ``zero_vacuum=True`` disables slab truncation
        as the reference-free control (E_slab must equal n_layers*E_bulk, i.e.
        gamma == 0), which is the sufficiency check that the neighbour
        enumeration radius covers the potential's own cutoff.

        rmax_over_a=None auto-sizes the enumeration radius to the potential's own
        per-bird cutoff (max over the batch, + margin), NOT to the static
        eam_common.SURFACE_RMAX_OVER_A['hcp']=2.20 shell count. That default is
        smaller than the cutoff for every Zhou hcp metal: the cutoff is clamped to
        an 8 Angstrom floor, so cutoff/a0 runs 2.50 (Zr/Mg) to 3.19 (Co).
        Over-enumerating is safe -- the per-bird cutoff mask in
        energy_of_neighbors zeroes distant bonds -- so we take the batch max.

        The shared HCP geometry now honors this radius, consistently with the
        complete native bulk reference and phase-energy calculation."""
        common = _get_common()
        if self._effective_structure() != "hcp":
            nan = torch.full_like(a0, float("nan"))
            return {"S0001": nan, "S10m10": nan.clone()}
        valid = torch.ones_like(a0, dtype=torch.bool)
        if rmax_over_a is None:
            rmax_over_a, valid = common.bounded_cutoff_topology(a0, self._cutoff_per_bird(p))
        result = common.surface_energies_slab(
            self._closures_hcp(p, C), a0, E_per_atom_bulk, "hcp",
            n_layers=n_layers, rmax_over_a=rmax_over_a, zero_vacuum=zero_vacuum)
        return {key: torch.where(valid, value, torch.full_like(value, float("nan")))
                for key, value in result.items()}

    def surface_energies_slab_hcp_relaxed(
        self,
        a0: torch.Tensor,
        E_per_atom_bulk: torch.Tensor,
        p: Dict[str, torch.Tensor],
        C: Dict[str, torch.Tensor],
        n_layers: int = 10,
        n_relax: int = 2,
        dz_clamp: float = 0.15,
        n_newton: int = 1,
    ) -> Dict[str, torch.Tensor]:
        """Relaxed hcp basal/prism surface energies (mJ/m^2): {S0001, S10m10}.

        The hcp counterpart of surface_energies_slab_newton: same rigid-layer
        Newton relaxation, same envelope-theorem gradient contract, driven
        through eam_common.surface_energies_slab_relaxed, which now carries the
        two-sublattice, non-uniformly-spaced stacking motif hcp needs. The two
        outermost planes on each face relax along the surface normal, so the
        basal facet moves whole A/B planes and the prism facet moves whole
        puckered planes; the ideal c/a = sqrt(8/3) that this class's hcp
        supercell pins is therefore preserved, and intra-plane buckling is not
        sampled. Relaxation lowers gamma by 0.01% (Ti basal) to 1.9% (Zr prism)
        at the campaign's best parameter sets.

        Uses the potential's full radial cutoff, with extra topology padding
        for interlayer relaxation, and the same complete bulk reference."""
        # Env-gated solver upgrade for NEW campaigns (2026-08-24, mirrors the
        # flagship's gate): EAM_SURF_NEWTON="iters,nrelax,nlayers". Applies only
        # when the caller left the defaults, so jobs that never set the env keep
        # the historical single-step hcp path bit-identically. Validated same day
        # on Zr_v5 vs LAMMPS frozen-core: n_newton=30 converges the basal relax
        # to a monotone limit (n_relax 2/3/4 -> 1.5346/1.5325/1.5313 J/m^2, emu
        # vs LAMMPS K2 0.27%); convention discussion in [[HCP Relaxed Surfaces]].
        if n_newton == 1:
            _env = os.environ.get("EAM_SURF_NEWTON", "")
            if _env:
                _f = [int(x) for x in _env.split(",")]
                n_newton = _f[0]
                if len(_f) > 1 and n_relax == 2:  n_relax  = _f[1]
                if len(_f) > 2 and n_layers == 10: n_layers = _f[2]
        common = _get_common()
        if self._effective_structure() != "hcp":
            nan = torch.full_like(a0, float("nan"))
            return {"S0001": nan, "S10m10": nan.clone()}
        radius, valid = common.bounded_cutoff_topology(a0, self._cutoff_per_bird(p))
        result = common.surface_energies_slab_relaxed(
            lambda detach: self._pair_terms(p, C, detach=detach),
            a0, E_per_atom_bulk, "hcp",
            n_layers=n_layers, n_relax=n_relax, dz_clamp=dz_clamp,
            n_newton=n_newton, rmax_over_a=radius + 2*abs(dz_clamp))
        return {key: torch.where(valid, value, torch.full_like(value, float("nan")))
                for key, value in result.items()}

    # ------------------------------------------------------------------
    # Relaxed multi-layer slab (rigid-layer z-displacement minimisation)
    # ------------------------------------------------------------------
    def surface_energies_slab_relaxed(
        self,
        a0: torch.Tensor,
        E_per_atom_bulk: torch.Tensor,
        p: Dict[str, torch.Tensor],
        C: Dict[str, torch.Tensor],
        n_layers: int = 10,
        n_relax: int = 2,
        n_iter: int = 50,
        lr: float = 0.005,
    ) -> Dict[str, torch.Tensor]:
        """Multi-layer slab surface energy WITH rigid-layer relaxation.

        Each outer `n_relax` layers on each side gets a z-displacement DOF.
        By slab symmetry, top and bottom relaxations are mirror-equal, so
        there are `n_relax` DOFs per bird per surface. Adam minimises the
        total slab energy w.r.t. these displacements.

        Key trick: when layer k atom shifts by dz[k] and layer kₙ neighbour
        shifts by dz[kₙ], the pair distance becomes
            r² = lateral_sq + Δz²,   Δz = (kₙ-k)·d_inter + dz[kₙ] - dz[k]
        where lateral_sq = r_n² - z_offs² is the original BCC lateral
        component (unchanged by z-relaxation).

        Returns dict like surface_energies / surface_energies_slab.
        """
        B = a0.shape[0]
        device = a0.device
        dtype  = a0.dtype
        _geom = self._surface_geometry(dtype, device)
        if _geom is None:
            nan = torch.full_like(a0, float("nan"))
            return {"S100": nan, "S110": nan.clone(), "S111": nan.clone()}
        all_vecs, nhats, area_per_atom = _geom
        Nv = all_vecs.shape[0]

        # Detach EAM parameters + embedding constants from any outer graph.
        # The inner Adam loop only needs gradients w.r.t. dz_outer, so we
        # treat the bird's parameters as fixed during relaxation.
        re      = self._re_of(p, detach=True)
        A_      = p["A"].detach().unsqueeze(-1);     alpha_ = p["alpha"].detach().unsqueeze(-1)
        kappa_  = p["kappa"].detach().unsqueeze(-1); B_     = p["B"].detach().unsqueeze(-1)
        beta_   = p["beta"].detach().unsqueeze(-1);  lamda_ = p["lamda"].detach().unsqueeze(-1)
        fe_     = p["fe"].detach().unsqueeze(-1)
        rcut    = self._cutoff_per_bird({k: v.detach() for k, v in p.items()}).unsqueeze(-1)
        C_det   = {k: v.detach() for k, v in C.items()}
        a0_det  = a0.detach()
        E_bulk_det = E_per_atom_bulk.detach()

        results: Dict[str, torch.Tensor] = {}
        for key, (nhat, d_norm) in nhats.items():
            # Per-shell projections + lateral components (units of a / a²)
            z_offs = (all_vecs * nhat.unsqueeze(0)).sum(dim=-1)     # (Nv,) units a
            r_norms_sq = (all_vecs ** 2).sum(dim=-1)                # (Nv,) units a²
            lateral_sq = (r_norms_sq - z_offs**2).clamp(min=0.0)    # (Nv,) units a²

            # Δlayer for each neighbour (integer)
            # For BCC (100/110/111), z_offs / d_norm is always integer-valued.
            delta_layer = torch.round(z_offs / d_norm).long()       # (Nv,)

            # Initial layer z-positions in units of a, shape (N,)
            z_layers_orig = (torch.arange(n_layers, dtype=dtype, device=device) + 0.5) * d_norm

            # Relaxation DOFs: (B, n_relax). Top: dz[0..n_relax-1] = +dz_outer;
            # bottom: dz[N-1..N-n_relax] = -dz_outer (mirror).
            dz_outer = torch.zeros(B, n_relax, dtype=dtype, device=device, requires_grad=True)
            opt = torch.optim.Adam([dz_outer], lr=lr)

            # Best-so-far tracking
            best_E = None
            best_dz = None

            for step in range(n_iter):
                opt.zero_grad()
                # Build full dz array of shape (B, N)
                dz_full = torch.zeros(B, n_layers, dtype=dtype, device=device)
                dz_full[:, :n_relax]                = dz_outer
                dz_full[:, n_layers - n_relax:]     = -dz_outer.flip(-1)
                z_layers = z_layers_orig.unsqueeze(0) + dz_full     # (B, N) units of a

                # Vectorise the layer-by-layer energy accumulation
                # For atom in layer k, neighbour index k+delta_layer[n]
                # We loop over k since each has a different reference.
                E_slab = torch.zeros(B, dtype=dtype, device=device)

                # For-loop is over n_layers (~10) — small constant. Inner work
                # is fully vectorised across (B, Nv).
                for k in range(n_layers):
                    k_ns = k + delta_layer                          # (Nv,)
                    valid = (k_ns >= 0) & (k_ns < n_layers)         # (Nv,)
                    k_ns_safe = k_ns.clamp(0, n_layers - 1)         # (Nv,)
                    # z of each neighbour atom (B, Nv)
                    z_neigh = z_layers[:, k_ns_safe]
                    z_atom  = z_layers[:, k].unsqueeze(-1)          # (B, 1)
                    delta_z = z_neigh - z_atom                       # (B, Nv) units a
                    r_sq_a2 = lateral_sq.unsqueeze(0) + delta_z**2  # (B, Nv) units a²
                    r = a0_det.unsqueeze(-1) * torch.sqrt(r_sq_a2 + 1e-20)  # (B, Nv) Å
                    in_cut   = (r < rcut).to(r.dtype)
                    in_layer = valid.unsqueeze(0).to(r.dtype).expand(B, -1)
                    mask     = in_cut * in_layer

                    phi = self.pair_potential(r, re, A_, alpha_, kappa_, B_, beta_, lamda_)
                    f_e = self.electron_density(r, re, fe_, beta_, lamda_)
                    pair = 0.5 * (phi * mask).sum(dim=-1)            # (B,)
                    rho  = (f_e * mask).sum(dim=-1)                 # (B,)
                    F_emb = self.embedding_F(rho, C_det)
                    E_slab = E_slab + (pair + F_emb)

                loss = E_slab.sum()
                # Track best-so-far per bird
                with torch.no_grad():
                    if best_E is None:
                        best_E  = E_slab.detach().clone()
                        best_dz = dz_outer.detach().clone()
                    else:
                        improved = E_slab.detach() < best_E
                        best_E  = torch.where(improved, E_slab.detach(), best_E)
                        best_dz = torch.where(improved.unsqueeze(-1), dz_outer.detach(), best_dz)
                loss.backward()
                opt.step()
                # Sanity: clamp dz to reasonable range (no layer crossing)
                with torch.no_grad():
                    dz_outer.clamp_(-0.3 * d_norm, 0.3 * d_norm)

            # Final pass with best-so-far dz_outer to compute clean E_slab
            with torch.no_grad():
                dz_outer_final = best_dz
                dz_full = torch.zeros(B, n_layers, dtype=dtype, device=device)
                dz_full[:, :n_relax]                = dz_outer_final
                dz_full[:, n_layers - n_relax:]     = -dz_outer_final.flip(-1)
                z_layers = z_layers_orig.unsqueeze(0) + dz_full
                E_slab = torch.zeros(B, dtype=dtype, device=device)
                for k in range(n_layers):
                    k_ns = k + delta_layer
                    valid = (k_ns >= 0) & (k_ns < n_layers)
                    k_ns_safe = k_ns.clamp(0, n_layers - 1)
                    z_neigh = z_layers[:, k_ns_safe]
                    z_atom  = z_layers[:, k].unsqueeze(-1)
                    delta_z = z_neigh - z_atom
                    r_sq_a2 = lateral_sq.unsqueeze(0) + delta_z**2
                    r = a0_det.unsqueeze(-1) * torch.sqrt(r_sq_a2 + 1e-20)
                    in_cut   = (r < rcut).to(r.dtype)
                    in_layer = valid.unsqueeze(0).to(r.dtype).expand(B, -1)
                    mask = in_cut * in_layer
                    phi = self.pair_potential(r, re, A_, alpha_, kappa_, B_, beta_, lamda_)
                    f_e = self.electron_density(r, re, fe_, beta_, lamda_)
                    pair = 0.5 * (phi * mask).sum(dim=-1)
                    rho  = (f_e * mask).sum(dim=-1)
                    E_slab = E_slab + (pair + self.embedding_F(rho, C_det))

            A_face = area_per_atom[key] * a0_det ** 2                # (B,)
            E_excess = E_slab - n_layers * E_bulk_det                # (B,)
            S = E_excess / (2.0 * A_face) * EV_PER_A2_TO_MJ_PER_M2
            results[key] = S
        return results

    # ------------------------------------------------------------------
    # Relaxed multi-layer slab — single Newton step (≈8x cheaper than Adam)
    # ------------------------------------------------------------------
    def surface_energies_slab_newton(
        self,
        a0: torch.Tensor,
        E_per_atom_bulk: torch.Tensor,
        p: Dict[str, torch.Tensor],
        C: Dict[str, torch.Tensor],
        n_layers: int = 10,
        n_relax: int = 2,
        dz_clamp: float = 0.15,
        n_newton: int = 1,
        newton_tol: float = 1e-9,
        return_drop: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Multi-layer slab surface energy WITH one Newton step relaxation.

        Solves the rigid-layer outer-displacement problem via a single Newton
        step rather than iterating Adam. For a quasi-quadratic well around the
        unrelaxed config, one Newton step lands within ~1-2% of the minimum,
        matching the 50-step Adam reference at ~1/8 the cost (~6 ms/bird on
        CPU, batched). Validated against LAMMPS box/relax on 40 birds across
        Cr/Fe/Mo/W: mean |err| 1-9% vs LAMMPS, same as Adam reference.

        Differentiable w.r.t. `p` via the envelope theorem: at the Newton
        fixed-point ∂E/∂(dz)=0, so dE/dp = ∂E/∂p|_{dz=dz_star}. Inner Newton
        step uses detached params; outer energy eval uses full graph.

        ``n_newton``: number of damped Newton iterations for the inner solve.
        The default 1 preserves the historical single-step behavior EXACTLY
        (bit-identical code path). n_newton > 1 runs a damped, monotone-descent
        iteration: |H|-regularized step (Levenberg-style, so a non-convex
        Hessian cannot flip the step uphill), per-bird backtracking line search
        that only accepts energy DECREASE, and a total-displacement clamp of
        0.45*d_interlayer to forbid layer crossing. Guarantees
        E_relaxed <= E_unrelaxed per bird (the single step does NOT: measured
        Au(111) went UPHILL, and the one-step bias was +6.5% on Au / +16.7% on
        a Mo candidate vs LAMMPS full CG; iterated matches LAMMPS to <=0.8%).
        Envelope differentiability is unchanged: dz_star is detached and the
        outer eval is full-graph.

        ``return_drop=True`` additionally returns, per facet key "<K>_drop",
        the fractional relaxation energy drop (S_unrel - S_relax)/S_unrel.
        A large drop (>~0.15) means the true surface likely reconstructs
        beyond the rigid-layer model's validity (e.g. a W candidate whose
        LAMMPS S100 halves on relaxation, +67% even at rigid-layer
        convergence) -- use it as a physicality guard, do not trust the
        surface number there.

        Returns dict like surface_energies / surface_energies_slab.
        """
        # Env-gated solver upgrade for NEW campaigns: EAM_SURF_NEWTON="iters,nrelax,nlayers"
        # (e.g. "30,4,14"). Applies only when the caller left the defaults, so live jobs
        # that never set the env keep the historical single-step path bit-identically.
        # Validated 2026-08-24: n_newton=30,n_relax=4,n_layers=14 matches LAMMPS full CG
        # to <=0.06% max over 12 published metals x 3 facets (vs 6.49% for the 1-step).
        if n_newton == 1:
            _env = os.environ.get("EAM_SURF_NEWTON", "")
            if _env:
                _f = [int(x) for x in _env.split(",")]
                n_newton = _f[0]
                if len(_f) > 1 and n_relax == 2:  n_relax  = _f[1]
                if len(_f) > 2 and n_layers == 10: n_layers = _f[2]
        B = a0.shape[0]
        device = a0.device
        dtype  = a0.dtype

        _geom = self._surface_geometry(dtype, device)
        if _geom is None:
            nan = torch.full_like(a0, float("nan"))
            return {"S100": nan, "S110": nan.clone(), "S111": nan.clone()}
        all_vecs, nhats, area_per_atom = _geom

        # Detached params for the inner Newton step (we don't need d²E/dpdz)
        re_d   = self._re_of(p, detach=True)
        A_d    = p["A"].detach().unsqueeze(-1);     alpha_d = p["alpha"].detach().unsqueeze(-1)
        kappa_d = p["kappa"].detach().unsqueeze(-1); B_d     = p["B"].detach().unsqueeze(-1)
        beta_d  = p["beta"].detach().unsqueeze(-1);  lamda_d = p["lamda"].detach().unsqueeze(-1)
        fe_d    = p["fe"].detach().unsqueeze(-1)
        rcut_d  = self._cutoff_per_bird({k: v.detach() for k, v in p.items()}).unsqueeze(-1)
        C_d     = {k: v.detach() for k, v in C.items()}
        a0_d    = a0.detach()
        Eb_d    = E_per_atom_bulk.detach()

        # Full-graph params for the outer envelope evaluation.
        # MUST use _re_of, not a hard-coded sqrt(3)/2: that ratio is BCC's 1NN
        # bond and applying it to FCC (sqrt(2)/2) made this method return ~23x
        # garbage on Cu/Ni/Al (and equally wrong gradients) while the inner
        # Newton step above was already structure-aware -- the two disagreed.
        # Gated by test_fcc_newton_matches_adam.
        re   = self._re_of(p)
        A_   = p["A"].unsqueeze(-1);     alpha_ = p["alpha"].unsqueeze(-1)
        kappa_ = p["kappa"].unsqueeze(-1); B_     = p["B"].unsqueeze(-1)
        beta_  = p["beta"].unsqueeze(-1);  lamda_ = p["lamda"].unsqueeze(-1)
        fe_    = p["fe"].unsqueeze(-1)
        rcut   = self._cutoff_per_bird(p).unsqueeze(-1)

        results: Dict[str, torch.Tensor] = {}
        for key, (nhat, d_norm) in nhats.items():
            z_offs   = (all_vecs * nhat.unsqueeze(0)).sum(dim=-1)         # (Nv,) units a
            r_sq     = (all_vecs ** 2).sum(dim=-1)                         # (Nv,) units a²
            lat_sq   = (r_sq - z_offs ** 2).clamp(min=0.0)                 # (Nv,) units a²
            delta_layer = torch.round(z_offs / d_norm).long()             # (Nv,)
            z_lay0 = (torch.arange(n_layers, dtype=dtype, device=device) + 0.5) * d_norm

            def slab_E(dz_outer, *, det: bool):
                """Slab energy as a function of outer-layer displacements.

                det=True uses detached EAM params (inner Newton step);
                det=False uses full-graph params (outer envelope eval).
                """
                _re  = re_d if det else re
                _A   = A_d  if det else A_
                _al  = alpha_d if det else alpha_
                _ka  = kappa_d if det else kappa_
                _Bp  = B_d if det else B_
                _be  = beta_d if det else beta_
                _la  = lamda_d if det else lamda_
                _fe  = fe_d if det else fe_
                _rc  = rcut_d if det else rcut
                _Cd  = C_d if det else C
                _a0  = a0_d if det else a0

                dz_full = torch.zeros(B, n_layers, dtype=dtype, device=device)
                dz_full[:, :n_relax]                = dz_outer
                dz_full[:, n_layers - n_relax:]     = -dz_outer.flip(-1)
                z_layers = z_lay0.unsqueeze(0) + dz_full                  # (B, N)
                E_slab = torch.zeros(B, dtype=dtype, device=device)
                for k in range(n_layers):
                    k_ns = k + delta_layer
                    valid = (k_ns >= 0) & (k_ns < n_layers)
                    k_ns_safe = k_ns.clamp(0, n_layers - 1)
                    z_neigh = z_layers[:, k_ns_safe]
                    z_atom  = z_layers[:, k].unsqueeze(-1)
                    delta_z = z_neigh - z_atom
                    r_sq_a2 = lat_sq.unsqueeze(0) + delta_z ** 2
                    r = _a0.unsqueeze(-1) * torch.sqrt(r_sq_a2 + 1e-20)
                    in_cut   = (r < _rc).to(r.dtype)
                    in_layer = valid.unsqueeze(0).to(r.dtype).expand(B, -1)
                    mask = in_cut * in_layer
                    phi = self.pair_potential(r, _re, _A, _al, _ka, _Bp, _be, _la)
                    f_e = self.electron_density(r, _re, _fe, _be, _la)
                    pair = 0.5 * (phi * mask).sum(dim=-1)
                    rho  = (f_e * mask).sum(dim=-1)
                    E_slab = E_slab + (pair + self.embedding_F(rho, _Cd))
                return E_slab

            if n_newton <= 1:
                # ---- Inner Newton step (detached params, fast) ----
                # HISTORICAL single-step path, kept bit-identical. Known bias:
                # lands near the UNRELAXED slab and can go UPHILL (Au(111)).
                with torch.enable_grad():
                    dz0 = torch.zeros(B, n_relax, dtype=dtype, device=device, requires_grad=True)
                    E0 = slab_E(dz0, det=True)
                    g  = torch.autograd.grad(E0.sum(), dz0, create_graph=True)[0]   # (B, n_relax)
                    H_diag = torch.zeros_like(g)
                    for j in range(n_relax):
                        gj_sum = g[:, j].sum()
                        H_diag[:, j] = torch.autograd.grad(
                            gj_sum, dz0,
                            retain_graph=(j < n_relax - 1),
                        )[0][:, j]
                # Newton step + safety clamp
                dz_star = (-g.detach() / (H_diag.detach() + 1e-6)).clamp(-dz_clamp, dz_clamp)
            else:
                # ---- Damped iterated Newton (detached params) ----
                # Monotone descent: |H|-regularized step (a negative-curvature
                # Hessian cannot flip the step uphill), per-bird backtracking
                # that only accepts energy DECREASE, total-|dz| clamp at
                # 0.45*d_interlayer to forbid layer crossing.
                dz_total_cap = 0.45 * float(d_norm)
                dz = torch.zeros(B, n_relax, dtype=dtype, device=device)
                with torch.no_grad():
                    E_cur = slab_E(dz, det=True)
                for _it in range(n_newton):
                    with torch.enable_grad():
                        dzv = dz.clone().requires_grad_(True)
                        E0 = slab_E(dzv, det=True)
                        g  = torch.autograd.grad(E0.sum(), dzv, create_graph=True)[0]
                        H_diag = torch.zeros_like(g)
                        for j in range(n_relax):
                            gj_sum = g[:, j].sum()
                            H_diag[:, j] = torch.autograd.grad(
                                gj_sum, dzv,
                                retain_graph=(j < n_relax - 1),
                            )[0][:, j]
                    g = g.detach(); H_diag = H_diag.detach()
                    if bool((g.abs().max() < newton_tol).item()):
                        break
                    step = (-g / (H_diag.abs() + 1e-6)).clamp(-dz_clamp, dz_clamp)
                    accepted = torch.zeros(B, dtype=torch.bool, device=device)
                    new_dz, new_E = dz.clone(), E_cur.clone()
                    t = 1.0
                    with torch.no_grad():
                        for _ls in range(4):
                            cand = (dz + t * step).clamp(-dz_total_cap, dz_total_cap)
                            E_c = slab_E(cand, det=True)
                            better = (~accepted) & (E_c < E_cur - 1e-14)
                            if bool(better.any().item()):
                                new_dz[better] = cand[better]
                                new_E[better]  = E_c[better]
                                accepted |= better
                            t *= 0.5
                    if not bool(accepted.any().item()):
                        break            # no bird can descend -> converged
                    dz, E_cur = new_dz, new_E
                dz_star = dz

            # ---- Outer envelope evaluation (full graph w.r.t. p) ----
            E_relax = slab_E(dz_star, det=False)
            if return_drop:
                with torch.no_grad():
                    E_unrel = slab_E(torch.zeros(B, n_relax, dtype=dtype, device=device),
                                     det=True)
                    A_f = area_per_atom[key] * a0.detach() ** 2
                    S_un = (E_unrel - n_layers * E_per_atom_bulk.detach()) / (2.0 * A_f)
                    S_rx = (E_relax.detach() - n_layers * E_per_atom_bulk.detach()) / (2.0 * A_f)
                    results[key + "_drop"] = (S_un - S_rx) / S_un.clamp(min=1e-12)

            A_face = area_per_atom[key] * a0 ** 2
            E_excess = E_relax - n_layers * E_per_atom_bulk
            S = E_excess / (2.0 * A_face) * EV_PER_A2_TO_MJ_PER_M2
            results[key] = S
        return results

    @staticmethod
    def _bcc_shell_vecs(shell_idx: int) -> torch.Tensor:
        """Explicit (multiplicity, 3) vectors for BCC shells in units of a.

        Shell 1: 1/2 (±1,±1,±1)   (8 vectors)
        Shell 2: ±(1,0,0) etc.    (6)
        Shell 3: ±(1,1,0) etc.    (12)
        Shell 4: 1/2 ±(3,1,1) and perms (24)
        Shell 5: ±(1,1,1)          (8)   [2nd-nearest body-diag = 2*shell1]
            actually shell 5 in BCC at r=a*sqrt(3) is (±1,±1,±1) (8)
        Shell 6: ±(2,0,0)          (6)
        Shell 7: 1/2 (±3,±3,±1) perms (24)
        """
        if shell_idx == 1:
            base = [(s1 / 2.0, s2 / 2.0, s3 / 2.0)
                    for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)]
        elif shell_idx == 2:
            base = [(s, 0, 0) for s in (1, -1)] + \
                   [(0, s, 0) for s in (1, -1)] + \
                   [(0, 0, s) for s in (1, -1)]
        elif shell_idx == 3:
            base = [(s1, s2, 0) for s1 in (1, -1) for s2 in (1, -1)] + \
                   [(s1, 0, s2) for s1 in (1, -1) for s2 in (1, -1)] + \
                   [(0, s1, s2) for s1 in (1, -1) for s2 in (1, -1)]
        elif shell_idx == 4:
            # (±3/2, ±1/2, ±1/2) and permutations -> r = sqrt(11)/2
            half = 0.5
            perms = [
                (3 * half, half, half), (3 * half, half, -half),
                (3 * half, -half, half), (3 * half, -half, -half),
                (-3 * half, half, half), (-3 * half, half, -half),
                (-3 * half, -half, half), (-3 * half, -half, -half),
            ]
            base = []
            for ax in range(3):
                for v in perms:
                    vv = list(v)
                    # rotate so that 3/2 lies on axis `ax`
                    if ax == 0:
                        base.append(tuple(vv))
                    elif ax == 1:
                        base.append((vv[1], vv[0], vv[2]))
                    else:
                        base.append((vv[1], vv[2], vv[0]))
            # de-duplicate
            base = list(set(base))
            assert len(base) == 24, f"shell4 has {len(base)} entries"
        elif shell_idx == 5:
            base = [(s1, s2, s3)
                    for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)]
        elif shell_idx == 6:
            base = [(2 * s, 0, 0) for s in (1, -1)] + \
                   [(0, 2 * s, 0) for s in (1, -1)] + \
                   [(0, 0, 2 * s) for s in (1, -1)]
        elif shell_idx == 7:
            # (±3/2, ±3/2, ±1/2) and permutations -> r = sqrt(19)/2
            h = 0.5
            perms = []
            for s1 in (1, -1):
                for s2 in (1, -1):
                    for s3 in (1, -1):
                        perms.append((3 * h * s1, 3 * h * s2, h * s3))  # axis-z small
                        perms.append((3 * h * s1, h * s2, 3 * h * s3))  # axis-y small
                        perms.append((h * s1, 3 * h * s2, 3 * h * s3))  # axis-x small
            base = list(set(perms))
            assert len(base) == 24, f"shell7 has {len(base)} entries"
        else:
            raise ValueError(f"Unknown shell index {shell_idx}")
        return torch.tensor(base, dtype=torch.float64)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    # Per-metal LAMMPS/emu-halfspace surface ratios (Option 1 — scalar
    # correction). Fitted from run-1 verify_top10 (median across healthy
    # birds, validated within ~2% on Fe run-2). Used only when
    # surface_method="scalar".
    #
    # Set via `model.set_surface_scalars(metal_or_dict)` or pass explicit
    # scalars to `forward(surface_scalars=...)`.
    DEFAULT_SURFACE_SCALARS = {
        "Cr": {"S100": 1.128, "S110": 0.984, "S111": 1.467},
        "Fe": {"S100": 1.124, "S110": 0.997, "S111": 1.473},
        "Mo": {"S100": 1.097, "S110": 0.988, "S111": 1.381},
        "W":  {"S100": 1.024, "S110": 0.963, "S111": 1.282},
    }

    def set_surface_scalars(self, metal_or_dict) -> None:
        """Set the per-surface scalar correction for surface_method='scalar'.

        Accepts either a metal name (one of "Cr", "Fe", "Mo", "W") to use the
        DEFAULT_SURFACE_SCALARS for that metal, or a dict with keys
        {"S100", "S110", "S111"} for custom ratios.
        """
        if isinstance(metal_or_dict, str):
            if metal_or_dict not in self.DEFAULT_SURFACE_SCALARS:
                raise ValueError(
                    f"Unknown metal {metal_or_dict!r}; expected one of "
                    f"{list(self.DEFAULT_SURFACE_SCALARS)}."
                )
            self._surface_scalars = dict(self.DEFAULT_SURFACE_SCALARS[metal_or_dict])
        elif isinstance(metal_or_dict, dict):
            self._surface_scalars = dict(metal_or_dict)
        else:
            raise TypeError(
                f"set_surface_scalars expects a metal name or dict, got "
                f"{type(metal_or_dict).__name__}."
            )

    def forward(self, params: torch.Tensor,
                surface_method: str = "halfspace",
                surface_scalars: Optional[Dict[str, float]] = None,
                ) -> Dict[str, torch.Tensor]:
        """Compute all properties for a (B,14) (or (14,)) parameter tensor.

        Parameters
        ----------
        params:
            (B, 14) or (14,) tensor of EAM parameters in PARAM_NAMES order.
        surface_method:
            One of:
              - "halfspace" (default, ~0.07 ms/bird): unrelaxed 1-layer model.
                Underpredicts LAMMPS by ~10 % on S100, ~30 % on S111.
              - "scalar":   halfspace × `surface_scalars`. ~0 ns extra.
                Within ~2 % of LAMMPS when scalars are fitted from verify_top10.
              - "slab_unrel" (~0.30 ms/bird): unrelaxed 10-layer slab. ~3-10 %
                LAMMPS agreement.
              - "newton" (~6 ms/bird CPU; ~10x faster on A100): single Newton
                step on rigid-layer outer displacements. 1-2 % LAMMPS agreement,
                matches Adam reference. Differentiable via envelope theorem.
              - "adam" (~50 ms/bird): 50-step Adam relaxation (legacy
                reference). Same accuracy as newton, ~8x slower.
        surface_scalars:
            Per-surface multipliers when surface_method="scalar". If None,
            falls back to `self._surface_scalars` (settable via
            `set_surface_scalars`) or no correction.
        """
        if params.dim() == 1:
            params = params.unsqueeze(0)
        params = params.to(dtype=torch.float64)
        p = self._unpack(params)
        C = self.derived_F_constants(p)

        a0 = self.equilibrium_lattice(p, C)                # (B,)
        E_bulk = self.total_energy(a0, p, C)               # (B,) eV/atom

        # Cohesive energy (LAMMPS reports per-atom of the unit cell;
        # the CMA-ES_10 fitness function consumes that value directly).
        CE = E_bulk

        structure = self._effective_structure()

        # Density (g/cm^3), structure-aware volume per site; for the CG
        # bead each site stands for ``atoms_per_bead`` real atoms.
        common = _get_common()
        v_per_site = common.LatticeShells.v_per_atom(structure, a0)
        rho_g_cm3 = (self.atoms_per_bead * self.mass_amu * AMU_TO_G) / (
            v_per_site * A3_TO_CM3)

        # Elastic constants (structure-dispatched)
        elastic = self.elastic_constants(a0, p, C)

        # Surfaces — every method now reads its neighbour set, plane normals,
        # interlayer spacings and areas from the shared eam_common tables via
        # self._surface_geometry(), so bcc AND fcc are covered. HCP has no cubic
        # (hkl) row and still reports NaN: a silently-wrong cubic number for an
        # HCP crystal is the exact failure this project exists to document.
        #
        # NOTE on method choice: 'halfspace' models a single atom and gets the
        # (110) close-packed plane right but mis-orders S100/S111 (it recovers
        # BCC S111 as the LOWEST-energy face, which is physically backwards).
        # The slab methods order all three correctly. Prefer a slab method when
        # surface energies matter; see tests/test_surfaces_vacancy.py
        # (test_halfspace_misorders_bcc).
        if structure not in ("bcc", "fcc"):
            nanv = torch.full_like(a0, float("nan"))
            surf = {"S100": nanv, "S110": nanv.clone(), "S111": nanv.clone()}
        elif surface_method == "halfspace":
            surf = self.surface_energies(a0, E_bulk, p, C)
        elif surface_method == "scalar":
            surf = self.surface_energies(a0, E_bulk, p, C)
            scalars = surface_scalars or getattr(self, "_surface_scalars", None)
            if scalars:
                for k in ("S100", "S110", "S111"):
                    if k in scalars:
                        surf[k] = surf[k] * float(scalars[k])
        elif surface_method == "slab_unrel":
            surf = self.surface_energies_slab(a0, E_bulk, p, C)
        elif surface_method == "newton":
            surf = self.surface_energies_slab_newton(a0, E_bulk, p, C)
        elif surface_method == "adam":
            surf = self.surface_energies_slab_relaxed(a0, E_bulk, p, C)
        else:
            raise ValueError(
                f"Unknown surface_method={surface_method!r}; expected one of "
                "{halfspace, scalar, slab_unrel, newton, adam}."
            )

        # HCP facet surfaces (basal 0001 + first-order prism 10-10), mJ/m^2.
        # Cubic S100/S110/S111 stay NaN for hcp (no (hkl) row); the hcp facets
        # are emitted as SEPARATE keys so the driver loss (evaluate(), keyed on
        # tb.surf_facets) can score them.
        #
        # surface_method now selects the hcp path too, matching whether the cubic
        # branch above relaxes: 'newton' and 'adam' take the rigid-layer Newton
        # relaxation, while 'halfspace', 'scalar' and 'slab_unrel' keep the
        # unrelaxed slab. Previously every method returned the unrelaxed hcp
        # value, so an hcp run nominally configured with surface_method='newton'
        # was scoring RELAXED cubic facets against a target set but UNRELAXED hcp
        # facets against a relaxed-surface reference -- a one-sided bias that made
        # gamma an upper bound on hcp only. Both hcp facets are built at the same
        # neighbour radius either way, so the relaxed and unrelaxed numbers differ
        # by the relaxation alone.
        if structure != "hcp":
            hsurf = None
        elif surface_method in ("newton", "adam"):
            hsurf = self.surface_energies_slab_hcp_relaxed(a0, E_bulk, p, C)
        else:
            hsurf = self.surface_energies_slab_hcp(a0, E_bulk, p, C)

        out = dict(
            lattice_constant=a0,
            E_per_atom=E_bulk,
            cohesive_energy=CE,
            density=rho_g_cm3,
            C11=elastic["C11"],
            C12=elastic["C12"],
            C44=elastic["C44"],
            bulk_modulus=elastic["BM"],
            S100=surf["S100"],
            S110=surf["S110"],
            S111=surf["S111"],
            # Unrelaxed vacancy formation energy (eV). NaN for hcp, which has no
            # neighbour-enumeration row here. Literature VFE is *relaxed* and so
            # sits a few percent lower -- do not compare the two as if they were
            # the same quantity.
            E_vac_unrelaxed=(
                self.vacancy_formation_energy(a0, E_bulk, p, C)
                if structure in ("bcc", "fcc")
                else torch.full_like(a0, float("nan"))
            ),
        )
        # Extra hexagonal constants when the topology provides them
        for k in ("C13", "C33", "C66", "a_basal", "c_axial"):
            if k in elastic:
                out[k] = elastic[k]
        # Axial ratio c/a and axial lattice constant c (hcp only); computed from
        # the relaxed a_basal/c_axial so they reflect the potential's TRUE c/a,
        # not the ideal sqrt(8/3). Differentiable -> can be an optimization target.
        if "a_basal" in elastic and "c_axial" in elastic:
            out["c_over_a"] = elastic["c_axial"] / elastic["a_basal"]
            out["c_lattice"] = elastic["c_axial"]
        if hsurf is not None:
            out["S0001"] = hsurf["S0001"]
            out["S10m10"] = hsurf["S10m10"]
        return out


# ---------------------------------------------------------------------------
# Smoke-test / demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)

    # Project v10 best-bird parameters for Cr (CG)
    bird = torch.tensor([
        57.43,  # rhoe
        4.49,   # alpha
        3.14,   # beta
        11.66,  # A
        14.02,  # B
        0.287,  # lamda
        0.879,  # kappa
        -2.48,  # Fn3
        -0.72,  # F2
        -2.51,  # Fe
        1.11,   # etha
        0.142,  # rhom
        6.09,   # lattice_x
        4.81,   # fe
    ], dtype=torch.float64)

    expected = dict(
        cohesive_energy=-18.87,
        C11=370.9, C12=65.85, C44=72.56,
        bulk_modulus=167.5,
        density=6.15,
        S100=2670.0, S110=2688.0, S111=3182.0,
    )

    model = CrEAM_Bulk(atoms_per_bead=8)

    # ----------------------- timing -----------------------
    # Warm up
    _ = model(bird)
    t0 = time.perf_counter()
    n_runs = 20
    for _ in range(n_runs):
        out = model(bird)
    dt = (time.perf_counter() - t0) / n_runs
    print(f"\nForward pass timing: {dt*1000:.2f} ms/bird (avg of {n_runs})\n")

    # ----------------------- batched test -----------------------
    batch = bird.unsqueeze(0).repeat(16, 1)
    t0 = time.perf_counter()
    out_b = model(batch)
    dt_b = (time.perf_counter() - t0)
    print(f"Batched 16 birds: {dt_b*1000:.2f} ms total "
          f"({dt_b/16*1000:.2f} ms/bird amortised)\n")

    # ----------------------- accuracy comparison -----------------------
    def get(k):
        v = out[k]
        return v.item() if v.numel() == 1 else v[0].item()

    a0 = get("lattice_constant")
    print(f"Equilibrium lattice constant a0 = {a0:.4f} A "
          f"(initial guess lattice_x = {bird[12].item():.4f})")
    print(f"E per atom = {get('E_per_atom'):.4f} eV/atom\n")

    header = f"{'property':<18} {'predicted':>12} {'expected':>12} {'% err':>10}"
    print(header)
    print("-" * len(header))
    for key in ("cohesive_energy", "density", "C11", "C12", "C44",
                "bulk_modulus", "S100", "S110", "S111"):
        pred = get(key)
        exp = expected[key]
        pct = (pred - exp) / exp * 100.0 if exp != 0 else float("inf")
        print(f"{key:<18} {pred:>12.3f} {exp:>12.3f} {pct:>9.2f}%")

    # ----------------------- autograd sanity check -----------------------
    bird_g = bird.clone().requires_grad_(True)
    out_g = model(bird_g)
    out_g["cohesive_energy"].sum().backward()
    print(f"\nAutograd OK — grad norm = {bird_g.grad.norm().item():.4e}")
