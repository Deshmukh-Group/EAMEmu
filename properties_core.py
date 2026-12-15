"""properties_core.py — a potential-agnostic crystal-property engine.

Every property this project reports — the equilibrium lattice constant, the
cohesive energy, the mass density, the cubic elastic constants, and the
broken-bond surface energies — is a *functional of an energy closure*
``E(structure, geometry, params)`` plus autograd.  Only the energy expression
differs between potentials (EAM vs 2NN-MEAM vs COMB3); the *property* math is
identical.  This module formalises that shared math (extracted verbatim, in
numerics, from ``emulators/eam_common.py`` and the flagship ``CrEAM_Bulk``) so
that any potential class can drive the same property code by supplying a small
set of energy closures.  The nine existing EAM emulators are left untouched;
they keep their own in-class copies of this logic.  New potential classes
(Phase 4 MEAM, Phase 5 COMB3) consume this module instead of re-deriving it.

--------------------------------------------------------------------------
The closure contract
--------------------------------------------------------------------------
A potential supplies a :class:`PotentialClosures` bundle.  Every closure is
batched over a leading axis of size ``B`` (one entry per parameter set / bird):

    energy_of_a(a)              -> (B,)
        Per-atom energy of the *undeformed* crystal at cubic lattice constant
        ``a`` (shape ``(B,)``).  Drives equilibrium + cohesive energy.

    energy_at_strain(a0, F)     -> (B,)
        Per-atom energy at *fixed* ``a0`` under a ``(B,3,3)`` deformation
        gradient ``F`` (F = I is the reference).  Drives the elastic constants.
        This is a *separate* closure from ``energy_of_a`` because a potential
        may treat far shells differently under a shear than under isotropic
        scaling (the flagship EAM does exactly this).

    energy_of_neighbors(a0, u)  -> (B,)      [optional; needed for surfaces]
        Per-atom energy of one atom whose neighbour vectors are the rows of
        ``u`` (units of ``a0``, shape ``(N,3)``).  The broken-bond surface
        model calls this on the retained half-space of neighbours.

--------------------------------------------------------------------------
Why the numbers match the flagship exactly
--------------------------------------------------------------------------
* Equilibrium: :func:`eam_common.equilibrium_lattice_scan` and the flagship's
  ``equilibrium_lattice`` both solve ``dE/da = 0`` to convergence, so they agree
  to Newton tolerance.
* Elastic: :func:`eam_common.elastic_constants_cubic` uses byte-identical strain
  stencils and reduction formulae to the flagship ``_elastic_constants_bcc`` /
  ``_elastic_constants_fcc``; fed the same ``energy_at_strain`` closure it
  reproduces them to machine precision.
* Surfaces: the half-space broken-bond sum here is the same construction as the
  flagship ``surface_energies`` (same 7-shell BCC neighbour set, same plane
  normals, same per-atom areas, same ``EV_PER_A2_TO_MJ_PER_M2``).
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Callable, Dict, Optional

import torch

# Reuse the shared backbone (single source of truth for the generic paths).
_HERE = os.path.dirname(os.path.abspath(__file__))
_EMU = os.path.join(_HERE, "emulators")
if _EMU not in sys.path:
    sys.path.insert(0, _EMU)
import eam_common as _c  # noqa: E402

# 1 eV/A^2 -> mJ/m^2 (identical constant to the flagship emulator).
EV_PER_A2_TO_MJ_PER_M2: float = 16021.76620

# Surface geometry, interplanar spacings and enumeration radii come from the
# shared backbone so the emulators and this module cannot drift apart -- see
# eam_common.SURFACE_GEOMETRY for the derivation and the A*d == Omega identity
# that validates every row without reference to any literature value.
_SURFACE_GEOMETRY = _c.SURFACE_GEOMETRY
_INTERPLANAR_SPACING = _c.INTERPLANAR_SPACING


EnergyOfA = Callable[[torch.Tensor], torch.Tensor]
EnergyAtStrain = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
EnergyOfNeighbors = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass
class PotentialClosures:
    """The (few) energy closures a potential must expose to be property-driven.

    ``energy_of_neighbors`` is optional; when absent, surface energies are
    returned as NaN (the potential simply does not opt in to the broken-bond
    surface model).
    """
    energy_of_a: EnergyOfA
    energy_at_strain: EnergyAtStrain
    energy_of_neighbors: Optional[EnergyOfNeighbors] = None


def _identity_F(a0: torch.Tensor) -> torch.Tensor:
    """(B,3,3) batched identity matching a0's batch/dtype/device."""
    B = a0.shape[0]
    return torch.eye(3, dtype=a0.dtype, device=a0.device).expand(B, 3, 3).contiguous()


# ---------------------------------------------------------------------------
# Equilibrium + cohesive energy + density
# ---------------------------------------------------------------------------
def equilibrium_and_cohesive(
    closures: PotentialClosures,
    a_guess: torch.Tensor,
    bracket: float = 0.20,
    n_grid: int = 41,
    n_newton: int = 6,
):
    """Return (a0, E_per_atom) by minimising ``energy_of_a`` over ``a``.

    ``a0`` stays autograd-connected to whatever ``energy_of_a`` closes over
    (parameters), via the differentiable final Newton step inside
    :func:`eam_common.equilibrium_lattice_scan`.
    """
    a0 = _c.equilibrium_lattice_scan(
        closures.energy_of_a, a_guess,
        bracket=bracket, n_grid=n_grid, n_newton=n_newton,
    )
    E = closures.energy_of_a(a0)
    return a0, E


def density(structure: str, a0: torch.Tensor, mass_amu: float) -> torch.Tensor:
    """Mass density (g/cm^3), structure-aware volume per site."""
    return _c.density_g_cm3(structure, a0, mass_amu)


# ---------------------------------------------------------------------------
# Cubic elastic constants
# ---------------------------------------------------------------------------
def elastic_constants(
    closures: PotentialClosures,
    a0: torch.Tensor,
    structure: str,
    eps: float = 1e-3,
) -> Dict[str, torch.Tensor]:
    """C11, C12, C44, BM (GPa) via the shared cubic strain-energy engine."""
    return _c.elastic_constants_cubic(
        a0, structure,
        lambda F: closures.energy_at_strain(a0, F),
        eps=eps,
    )


# ---------------------------------------------------------------------------
# BCC broken-bond surface energies (half-space model)
# ---------------------------------------------------------------------------
def surface_energies(
    closures: PotentialClosures,
    a0: torch.Tensor,
    E_bulk_per_atom: torch.Tensor,
    structure: str = "bcc",
) -> Dict[str, torch.Tensor]:
    """Unrelaxed S100/S110/S111 (mJ/m^2) via the half-space broken-bond model.

    Works for any structure in :data:`_SURFACE_GEOMETRY` (bcc, fcc, hcp).
    For each facet, keep the neighbours on one side of the cleavage
    plane (proj onto the plane normal >= 0), evaluate the per-atom energy of
    that truncated environment through ``energy_of_neighbors``, and divide the
    excess over bulk by the area each surface atom occupies:

        S = (E_halfspace_atom - E_bulk_atom) / A_per_atom.

    Only the neighbour set and the (normal, area) table differ between
    structures -- the model itself is structure-agnostic, which is why FCC
    (and later HCP) needed only a geometry row, not a new algorithm. HCP uses
    ``_c.all_neighbor_vectors`` (the AA+AB concatenation) rather than
    ``enumerate_neighbor_vectors(...)["vecs"]``, since HCP has two sublattices
    and no single "vecs" key -- see ``all_neighbor_vectors``'s docstring for
    why concatenating them is exact (site equivalence, not an approximation).

    Requires ``closures.energy_of_neighbors``; returns NaN dicts if absent or
    if ``structure`` has no geometry row.
    """
    dtype, device = a0.dtype, a0.device
    s = structure.lower()
    nan = torch.full_like(a0, float("nan"))
    if s not in _SURFACE_GEOMETRY:
        return {"S100": nan, "S110": nan.clone(), "S111": nan.clone()}
    if closures.energy_of_neighbors is None:
        return {k: nan.clone() for k in _SURFACE_GEOMETRY[s]}

    rmax = _c.SURFACE_RMAX_OVER_A[s]
    all_vecs = _c.all_neighbor_vectors(
        s, rmax_over_a=rmax, dtype=dtype,
    ).to(device=device)

    out: Dict[str, torch.Tensor] = {}
    for key, (ndir, area_units) in _SURFACE_GEOMETRY[s].items():
        nhat = torch.tensor(ndir, dtype=dtype, device=device)
        nhat = nhat / torch.linalg.norm(nhat)
        proj = (all_vecs * nhat.unsqueeze(0)).sum(dim=-1)   # (N,)
        kept = all_vecs[proj > -1e-6]                       # retained half-space
        E_half = closures.energy_of_neighbors(a0, kept)     # (B,)
        A_atom = area_units * a0 ** 2                       # (B,)
        out[key] = (E_half - E_bulk_per_atom) / A_atom * EV_PER_A2_TO_MJ_PER_M2
    return out


def surface_energies_bcc(
    closures: PotentialClosures,
    a0: torch.Tensor,
    E_bulk_per_atom: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Back-compatible BCC entry point -- see :func:`surface_energies`."""
    return surface_energies(closures, a0, E_bulk_per_atom, structure="bcc")


# ---------------------------------------------------------------------------
# Multi-layer slab surface energies (thin pass-through -- see
# eam_common.surface_energies_slab for the structure-agnostic implementation,
# generalised from the flagship's per-class BCC/FCC method to also cover HCP's
# two sublattices and non-uniform S10m10 layer spacing).
# ---------------------------------------------------------------------------
def surface_energies_slab(
    closures: PotentialClosures,
    a0: torch.Tensor,
    E_bulk_per_atom: torch.Tensor,
    structure: str,
    n_layers: int = 10,
    zero_vacuum: bool = False,
) -> Dict[str, torch.Tensor]:
    """Multi-layer slab S(hkl) (mJ/m^2) -- has a real thickness knob and a
    ``zero_vacuum`` control the half-space :func:`surface_energies` cannot
    offer, which is what the HCP surface gates need (thickness convergence,
    zero-vacuum residual)."""
    return _c.surface_energies_slab(
        closures, a0, E_bulk_per_atom, structure,
        n_layers=n_layers, zero_vacuum=zero_vacuum,
    )


# ---------------------------------------------------------------------------
# Relaxed multi-layer slab surface energies (thin pass-through -- see
# eam_common.surface_energies_slab_relaxed for the closure-driven Newton-step
# relaxer generalised from the flagship's Zhou-only ``surface_energies_slab_newton``.
#
# Like the relaxed VFE, this needs the *factored* closures (pair_terms +
# embedding, with a detach switch for the Newton phase), not the
# PotentialClosures bundle -- so it forwards a ``make_pair_terms(detach) ->
# (pair_terms, embedding)`` factory straight through, exactly the factory the
# emulators already build for ``vacancy_formation_relaxed``.
# ---------------------------------------------------------------------------
def surface_energies_slab_relaxed(
    make_pair_terms,
    a0: torch.Tensor,
    E_bulk_per_atom: torch.Tensor,
    structure: str,
    n_layers: int = 10,
    n_relax: int = 2,
    rmax_over_a: Optional[float] = None,
    dz_clamp: float = 0.15,
) -> Dict[str, torch.Tensor]:
    """Relaxed slab S(hkl) (mJ/m^2) -- one Newton step of outer-layer relaxation,
    driven by the family-agnostic factored-closure factory, with a variational
    floor so a non-convex Newton step degrades to the unrelaxed value rather than
    returning a (wrong) higher energy. Handles bcc, fcc and hcp: the backbone runs
    the layer bookkeeping on a general stacking motif, so hcp's two sublattices and
    non-uniform prism spacing are expressed directly instead of returning NaN, and
    cubic stays identical to the flagship to ~1e-14 relative.
    ``rmax_over_a`` overrides the default surface neighbour cutoff
    (families with their own cutoff -- e.g. Daw-Baskes' RHO_CUT_OVER_A0 -- pass
    it here). This is the surface method the campaign's Zhou runs use, now
    available to every family."""
    return _c.surface_energies_slab_relaxed(
        make_pair_terms, a0, E_bulk_per_atom, structure,
        n_layers=n_layers, n_relax=n_relax, rmax_over_a=rmax_over_a,
        dz_clamp=dz_clamp,
    )


# ---------------------------------------------------------------------------
# Relaxed vacancy formation energy (thin pass-through -- see
# eam_common.vacancy_formation_relaxed[_reduced] for the L^3-supercell relaxer
# and its symmetry-reduced cubic variant).
#
# Unlike the property helpers above, the relaxed VFE needs the *factored*
# energy closures (pair_terms + embedding, with a detach switch for the
# relaxation phase), not the PotentialClosures bundle -- so this forwards a
# ``make_closures(detach) -> (pair_terms, embedding)`` factory straight through
# to the backbone, exactly as the emulators already build it internally.
# ---------------------------------------------------------------------------
def vacancy_formation_energy_relaxed(
    make_closures,
    a0: torch.Tensor,
    E_bulk_per_atom: torch.Tensor,
    structure: str,
    L: int = 6,
    rmax_over_a: float = 2.20,
    n_steps: int = 60,
    reduced: bool = False,
):
    """Relaxed vacancy formation energy (eV) + convergence ``info``.

    ``reduced=False`` (default) drives the full 3*A-DOF relaxer
    :func:`eam_common.vacancy_formation_relaxed`; ``reduced=True`` drives the
    symmetry-reduced cubic variant
    :func:`eam_common.vacancy_formation_relaxed_reduced` (bcc/fcc only), which
    relaxes over the symmetry-invariant subspace and sums energy over orbit
    representatives -- an exact reformulation, so the two agree to LBFGS
    tolerance (gated in tests/test_surfaces_vacancy.py). The reduced path is
    what makes the full Sobol campaign tractable; the full path stays the
    reference. Both return the same ``(E_v, info)`` contract.
    """
    fn = (_c.vacancy_formation_relaxed_reduced if reduced
          else _c.vacancy_formation_relaxed)
    return fn(
        make_closures, a0, E_bulk_per_atom, structure,
        L=L, rmax_over_a=rmax_over_a, n_steps=n_steps, dtype=a0.dtype,
    )


# ---------------------------------------------------------------------------
# One-shot driver — the full property dict (mirrors CrEAM_Bulk.forward keys)
# ---------------------------------------------------------------------------
def compute_all(
    closures: PotentialClosures,
    structure: str,
    mass_amu: float,
    a_guess: torch.Tensor,
    eps: float = 1e-3,
    want_surfaces: bool = True,
) -> Dict[str, torch.Tensor]:
    """Full property dict driven purely by the supplied energy closures.

    Keys: lattice_constant, E_per_atom, cohesive_energy, density, C11, C12,
    C44, bulk_modulus, and (BCC only, when opted in) S100/S110/S111.
    """
    a0, E = equilibrium_and_cohesive(closures, a_guess)
    rho = density(structure, a0, mass_amu)
    el = elastic_constants(closures, a0, structure, eps=eps)

    result: Dict[str, torch.Tensor] = dict(
        lattice_constant=a0,
        E_per_atom=E,
        cohesive_energy=E,
        density=rho,
        C11=el["C11"], C12=el["C12"], C44=el["C44"],
        bulk_modulus=el["BM"],
    )

    if want_surfaces and structure.lower() in _SURFACE_GEOMETRY:
        result.update(surface_energies(closures, a0, E, structure=structure))
    else:
        nan = torch.full_like(a0, float("nan"))
        result.update(S100=nan, S110=nan.clone(), S111=nan.clone())
    return result
