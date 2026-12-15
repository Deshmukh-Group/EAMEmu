"""
campaign/driver.py
==================
Single-run Sobol-exploration + Adam-polish driver for ONE (family, metal) pair
of the 21-run EAM emulator campaign. Implements campaign/DRIVER_SPEC.md; that
file is the authoritative contract. This module only READS boxes.py / targets.py
and the emulators/ package -- it never modifies them.

Pipeline (per DRIVER_SPEC):
  1. build the param box (boxes.BOXES) + targets (targets.get_bulk/surfaces/vfe)
     + the correct emulator per the adapter table, structure from the metal.
  2. Sobol-sample the box in chunks of B, keeping a running top-K by loss.
  3. per chunk: forward(surface_method=<pinned per family>) for bulk+surfaces,
     the family's relaxed-VFE call (reduced=True for bcc/fcc, False for hcp),
     the shared relaxed bcc/fcc/hcp phase property, and
     the shared explicit GSFE property, and loss = target residuals +
     differentiable native-phase and explicit-fault sigma-band hinges.
  4. Adam-polish the best-K (box-clamped every step + out-of-box penalty),
     re-score, keep the better of (Sobol bird, polished bird), then hard-veto
     any candidate that still fails the native-phase or exact-grid GSFE guard.
  5. write runs/<structure>/<family>/<metal>/{config,best,summary,meta}.

Verified landmines honored (DRIVER_SPEC "Non-negotiables"):
  * surface_method pinned per family, NEVER halfspace.
  * VFE reduced=True bcc/fcc, False hcp; per-bird finite guard, detached penalty.
  * Adam clamped to box + out-of-box penalty.
  * Mo C44 sigma inflated to 0.045.
  * NOT_FOUND targets skipped (value None never scored).

Two facts that FORCED honest handling (reported, not silently papered over):
  * forward() surfaces are in mJ/m^2; targets are J/m^2 -> divide pred by 1000.
  * The VFE relaxer's public return exposes E_v (per bird) + a batch-scalar
    max_force, but NOT the per-atom displacement field d*. So the per-bird guard
    is implemented on finite+physical E_v (the criterion that actually prevents
    NaN-poisoning of Adam moments); the batch max_force is recorded as a guard
    stat; guard criterion (c) max|d*| < frac*NN is not computable from the
    public return and is documented as such, not faked.
  * Zhou forward() returns NaN S100/S110/S111 for hcp, since those facet labels
    do not name hcp planes. It DOES emit the hcp facet keys S0001/S10m10, so hcp
    surfaces are scored on the basal and prism facets, exactly as the cubic pairs
    are scored on {100}/{110}/{111}. Cubic surfaces (17 of 21 pairs, incl. all
    smoke cases) are scored fully. The `facet not in out` skip in evaluate()
    therefore fires only for a facet a structure genuinely does not emit; it is
    kept as a guard, not as the hcp path.
  * Both hcp facets are RELAXED whenever surface_method relaxes ('newton' /
    'adam'), matching the cubic convention. Runs archived before the hcp
    relaxation landed scored UNRELAXED hcp facets against relaxed-surface
    reference values, which biased hcp gamma high by 0.01% (Ti basal) to 1.9%
    (Zr prism); those runs are superseded rather than comparable.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "emulators"))
sys.path.insert(0, _HERE)

torch.set_default_dtype(torch.float64)

import boxes as BOXES_MOD          # noqa: E402
import targets as TG               # noqa: E402
import phase_targets as PT         # noqa: E402
import gsfe_targets as GT          # noqa: E402
import gsfe_objective as GO        # noqa: E402
import eam_emulator_Zhou as _Z     # noqa: E402
import eam_emulator_ZhouFosterSills as _ZFS   # noqa: E402
import eam_emulator_DawBaskes as _DB          # noqa: E402
import eam_common as _COMMON       # noqa: E402


# ---------------------------------------------------------------------------
# Static campaign configuration
# ---------------------------------------------------------------------------
# Structure per metal (bcc/fcc/hcp). Read off targets.py Target.notes fields
# (Fe "bcc", Cu "fcc", Mg "hcp", ...). DawBaskes is always fcc regardless.
STRUCTURE: Dict[str, str] = {
    "Fe": "bcc", "Mo": "bcc", "Ta": "bcc", "W": "bcc", "Cr": "bcc",
    "Cu": "fcc", "Ag": "fcc", "Au": "fcc", "Ni": "fcc", "Pd": "fcc",
    "Pt": "fcc", "Al": "fcc", "Pb": "fcc",
    "Mg": "hcp", "Co": "hcp", "Ti": "hcp", "Zr": "hcp",
    # EXTENSION metals (Zhou-reach test; targets in targets.py EXT registry).
    "V": "bcc", "Nb": "bcc", "Eu": "bcc",              # bcc (Cr already above)
    "Rh": "fcc", "Ir": "fcc", "Th": "fcc", "Yb": "fcc",  # fcc
    "Be": "hcp", "Ru": "hcp", "Re": "hcp", "Gd": "hcp",  # hcp
}

# Pinned surface method per family (DRIVER_SPEC adapter table). NEVER halfspace.
SURFACE_METHOD: Dict[str, str] = {
    "Zhou": "newton",       # relaxed differentiable surface (flagship)
    # ZFS now shares the SAME family-agnostic relaxed slab as Zhou (proven
    # bit-identical to the flagship newton in test_surface_relaxed_unify.py),
    # with a variational floor so non-convex draws degrade to unrelaxed rather
    # than corrupting the loss. This gives Cr/Fe relaxed surfaces "in similar
    # fashion" to the flagship, per the wide-box directive.
    "ZFS": "newton",
    # Daw-Baskes (Ni/Pd) stays unrelaxed: its energy form gives a non-convex
    # rigid-layer coordinate, so the floored relaxed value == unrelaxed anyway
    # (no benefit) and slab_unrel is cheaper.
    "DawBaskes": "slab_unrel",
}

# target-property -> forward() output key (cubic surface facets share their name)
BULK_KEY: Dict[str, str] = {
    "a0": "lattice_constant",
    "E_coh": "cohesive_energy",
    "C11": "C11", "C12": "C12", "C44": "C44",
    "bulk_modulus": "bulk_modulus",
    "c_over_a": "c_over_a",
}
BULK_PROP_ORDER = ("a0", "E_coh", "C11", "C12", "C44", "bulk_modulus")
# HCP adds the relaxed axial ratio c/a as a scored geometric target (Mg/Co/Ti/Zr).
# Cubic metals never see it: BULK_SCORED_ORDER/BULK_PROP_ORDER omit c_over_a and
# BULK_TARGETS[cubic] has no c_over_a key, so out["c_over_a"] (hcp-only) is never read.
BULK_PROP_ORDER_HCP = ("a0", "E_coh", "C11", "C12", "C44", "bulk_modulus", "c_over_a")
# CUBIC (bcc/fcc) SCORED set: bulk_modulus is DROPPED from the loss. For a cubic
# crystal B = (C11 + 2*C12)/3 exactly (Voigt = Reuss = Hill; C44 does not enter),
# so scoring a separately-targeted B alongside C11/C12 double-weights the
# hydrostatic direction and over-constrains volumetric response vs C44/surfaces.
# B is instead DERIVED from the formula and REPORTED only (user 2026-07-21).
# HCP (Mg/Co/Ti/Zr) is EXEMPT: there B is a genuine independent hexagonal Voigt
# modulus (NOT (C11+2*C12)/3) -- it stays scored via BULK_PROP_ORDER, unchanged.
BULK_SCORED_ORDER = ("a0", "E_coh", "C11", "C12", "C44")
# Cauchy pressure P = C12 - C44 (the many-body/embedding signature, zero only for
# a pure pair potential) is added as a SCORED cubic target. Its denominator is an
# ABSOLUTE sigma so the weight stays well-defined when C12 == C44:
#   sigma_P = CAUCHY_SIGMA_ABS_FRAC * |C44_target|   (same abs. stiffness as C44).
CAUCHY_SIGMA_ABS_FRAC = 0.02

# Relative sigmas (DRIVER_SPEC "Loss"). Denominator = sigma_rel * |target|.
SIGMA_SURFACE = 0.050   # tightened 0.20 -> 0.05 (2026-08-20): push surfaces to <5%.
                        # Reachability check confirmed the Zhou form CAN hit the surface
                        # targets (0% birds exist; Th reaches bulk<5% AND surf<5% jointly),
                        # so surfaces are weight/search-limited, not form-limited. The 4 c/a
                        # metals already used 0.05 via --sigma-surface; this makes it the default.
SIGMA_VFE = 0.080       # tightened 0.15 -> 0.08 (2026-08-20): push VFE to <5% (DFT targets).
# HCP axial ratio c/a: relative sigma. 0.01 (1%) weights c/a between a0 (0.005)
# and E_coh (0.010). The measured emulator-vs-experiment c/a gaps (Co -1.3%,
# Ti +2.5%, Mg -1.0%, Zr -0.9%) are 1-2.5 sigma here -- a real pull toward
# experiment without swamping the elastics/VFE terms.
SIGMA_COA = 0.010
# Equilibrium lattice constant a0: relative sigma. Default 0.005 (0.5%). When the
# lattice_x parameter is HARD-PINNED to a0 (lattice_x == a0, "as all studies do"),
# the pin binds the PARAMETER but not the DERIVED equilibrium a0 (set by all params
# via the IFT Newton solve), so a0 must be up-weighted to make the pin real. Set
# tighter (e.g. 0.002) via --sigma-a0 for lattice_x-pinned resamples (user 2026-08-21).
SIGMA_A0 = 0.005
# Optional per-facet override for the (110) surface only (default None = use
# SIGMA_SURFACE). Lets a confirmatory run up-weight S110 in isolation to test
# whether the Zhou-Wadley form can reach Fe(110) at all (form-limit probe).
SIGMA_S110 = None


def _sigma_surf(facet: str) -> float:
    if facet == "S110" and SIGMA_S110 is not None:
        return SIGMA_S110
    return SIGMA_SURFACE

# Surfaces come out of forward() in mJ/m^2 (eam_common.EV_PER_A2_TO_MJ_PER_M2);
# targets are J/m^2. 1 J/m^2 = 1000 mJ/m^2.
SURF_MJ_TO_J = 1.0e-3

# VFE guard: a bird whose relaxed E_v is non-finite or physically implausible
# gets a FIXED FINITE, DETACHED penalty in place of its VFE loss term, so a NaN
# can never enter and poison that bird's Adam moment vectors.
VFE_MAX_EV = 50.0        # any vacancy formation energy above this is a divergence
VFE_PENALTY = 1.0e4      # ~100-sigma miss, finite; keeps best-K selection defined
FAULT_FIT_INVALID_PENALTY = 4.0e4  # ~200-z miss; finite, keeps ranking defined
# Cubic Born mechanical-stability margin (GPa). A finite but Born-UNSTABLE basin
# -- shear C' = (C11-C12)/2 <= 0, bulk B = (C11+2*C12)/3 <= 0, or C44 <= 0 -- is a
# degenerate minimum the emulator loss can favour but LAMMPS/MD finds unstable
# (cf. the ZFS/Fe emulator winner with LAMMPS C11 = -1238). The finiteness-only
# bulk gate does NOT catch it, so evaluate() applies these criteria explicitly.
# A small positive margin (not 0) excludes the exact-zero knife edge.
BORN_EPS = 1.0e-6

# Ground-state phase invariant. This is deliberately a one-sided physics guard:
# the native phase must sit at least 1 meV/atom below both competing phases.
# Separately, phase_targets.py supplies sourced quantitative gaps/fault energies
# where experiment or primary DFT exists. Both the hinge and those targets are
# present in Sobol ranking and Adam polish.
PHASE_MARGIN_MIN_EV = 1.0e-3
PHASE_MARGIN_SIGMA_EV = 1.0e-3
PHASE_INVALID_PENALTY = 1.0e6
PHASE_ARCHIVE_COLS = (
    "phase_E_bcc", "phase_E_fcc", "phase_E_hcp", "phase_margin",
    "phase_hcp_ca", "phase_E_hcp_close_packed",
    "phase_delta_fcc_minus_bcc", "phase_delta_bcc_minus_fcc",
    "phase_delta_hcp_cp_minus_bcc", "phase_delta_fcc_minus_hcp_free",
    "gamma_isf_annni",
    "phase_numerical_valid", "phase_hcp_nested_valid", "phase_hcp_minimum_valid",
    "phase_hcp_grad_norm",
    "phase_bcc_grad_abs", "phase_fcc_grad_abs", "phase_hcp_cp_grad_abs",
)
GSFE_ARCHIVE_DIAGNOSTICS = ("gsfe_normal_force_residual", "_gsfe_numerical_valid")
ZFS_ARCHIVE_DIAGNOSTICS = (
    "zfs_embedding_valid", "zfs_embedding_domain_valid",
    "zfs_embedding_jump_max_eV", "zfs_embedding_zero_eV",
    "zfs_embedding_definition_residual",
)
GSFE_ARCHIVE_PREDICTIONS = (
    "gamma_usf_explicit", "gamma_isf_explicit",
)
TENSION_DIAGNOSTIC_COLS = (
    "youngs_E100", "youngs_E110", "youngs_E111", "youngs_Ec",
)

# Adam polish out-of-box penalty weight (belt-and-suspenders with hard clamp).
BOX_PENALTY_W = 1.0e3

REJECT_LOSS = float("inf")   # Sobol birds that violate a hard constraint


def sigma_for(prop: str, metal: str) -> float:
    if prop == "a0":
        return SIGMA_A0
    if prop == "E_coh":
        return 0.010
    if prop in ("C11", "C12"):
        return 0.020
    if prop == "C44":
        return 0.045 if metal == "Mo" else 0.020   # Mo C44 disclosed 7-shell truncation
    if prop == "bulk_modulus":
        return 0.030
    if prop == "c_over_a":
        return SIGMA_COA
    raise KeyError(prop)


# ---------------------------------------------------------------------------
# Emulator construction + per-family adapter
# ---------------------------------------------------------------------------
def build_emulator(family: str, metal: str, structure: str):
    if family == "Zhou":
        return _Z.CrEAM_Bulk(structure=structure)
    if family == "ZFS":
        return _ZFS.ZFSEmulator(structure=structure)
    if family == "DawBaskes":
        return _DB.DawBaskesEAM(metal)             # always fcc
    raise ValueError(f"unknown family {family!r}")


def vfe_call(inst, family: str, v: torch.Tensor, a0: torch.Tensor,
             E_per_atom: torch.Tensor, reduced: bool):
    """Dispatch the relaxed-VFE call per the adapter table. Returns (E_v, info)."""
    if family == "Zhou":
        p = inst._unpack(v)
        C = inst.derived_F_constants(p)
        return inst.vacancy_formation_energy_relaxed(a0, E_per_atom, p, C, reduced=reduced)
    if family == "ZFS":
        p = inst._unpack(v)                        # dict
        return inst.vacancy_formation_energy_relaxed(a0, E_per_atom, p, reduced=reduced)
    if family == "DawBaskes":
        return inst.vacancy_formation_energy_relaxed(a0, E_per_atom, v, reduced=reduced)
    raise ValueError(family)


def phase_call(inst, family: str, v: torch.Tensor, native_structure: str,
               out: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Family adapter for eam_common.relaxed_structure_energies.

    Only the potential algebra is family-specific. All competing-phase
    geometry and relaxation lives in eam_common, as required for a shared new
    property. The native potential parameterisation is never reinterpreted as
    though it belonged to the competing crystal.
    """
    if family == "Zhou":
        p = inst._unpack(v)
        C = inst.derived_F_constants(p)
        factory = lambda detach: inst._pair_terms(p, C, detach=detach)
        radial_cutoff = inst._cutoff_per_bird(p)
    elif family == "ZFS":
        p = inst._unpack(v)
        factory = lambda detach: inst._pair_terms(p, detach=detach)
        radial_cutoff = p["r0_cut"]
    elif family == "DawBaskes":
        factory = lambda detach: inst._pair_terms(v, detach=detach)
        radial_cutoff = None  # atomic-density tail has no finite hard cutoff
    else:
        raise ValueError(family)

    # HCP forward() exposes the already-relaxed basal constant; it is the best
    # starting scale. For cubic phases the ordinary lattice constant is exact.
    native_a0 = out.get("a_basal", out["lattice_constant"])
    return _COMMON.relaxed_structure_energies(
        factory, native_a0, native_structure=native_structure,
        radial_cutoff=radial_cutoff)


# ---------------------------------------------------------------------------
# Box helpers + family-specific hard constraints (from boxes.py flags)
# ---------------------------------------------------------------------------
class BoxSpec:
    """Lower/upper/center tensors + the ZFS derived/ordering constraints.

    `box_json` replaces the bounds boxes.py would compute with the ones recorded
    in a prior run's config.json ({name: {lower, upper, center, kind}}). This is
    the ONLY way to reproduce a specific archived run's search domain: the box
    width is a single module-level knob (boxes.DEFAULT_HALF_WIDTH) that was
    retuned between campaign submissions, so boxes.py holds the last value used
    (0.10) while the archived runs span 0.10, 0.25, 0.50 and 0.60. A rerun that
    silently took today's boxes.py would search a narrower domain than the run it
    supersedes and could not be compared against it -- so the domain is read back
    from the run being superseded instead of reconstructed.
    """

    def __init__(self, family: str, metal: str, device,
                 box_json: Optional[Dict[str, Dict[str, object]]] = None):
        self.family = family
        self.metal = metal
        self.names: List[str] = list(BOXES_MOD.FAMILY_PARAM_NAMES[family])
        bd = BOXES_MOD.BOXES[family][metal]
        if box_json is not None:
            missing = [n for n in self.names if n not in box_json]
            extra = [n for n in box_json if n not in self.names]
            if missing or extra:
                raise ValueError(
                    f"box_json does not match the {family} parameter set "
                    f"(missing={missing}, unexpected={extra})")
            self.lower = torch.tensor([float(box_json[n]["lower"]) for n in self.names],
                                      device=device)
            self.upper = torch.tensor([float(box_json[n]["upper"]) for n in self.names],
                                      device=device)
            self.center = torch.tensor([float(box_json[n]["center"]) for n in self.names],
                                       device=device)
            self.kinds = {n: str(box_json[n].get("kind", bd[n].half_width_kind))
                          for n in self.names}
            if bool((self.lower >= self.upper).any()):
                bad = [n for i, n in enumerate(self.names)
                       if float(self.lower[i]) >= float(self.upper[i])]
                raise ValueError(f"box_json has lower >= upper for {bad}")
        else:
            self.lower = torch.tensor([bd[n].lower for n in self.names], device=device)
            self.upper = torch.tensor([bd[n].upper for n in self.names], device=device)
            self.center = torch.tensor([bd[n].center for n in self.names], device=device)
            self.kinds = {n: bd[n].half_width_kind for n in self.names}
        # ZFS linked Eq.(5)/(6) coefficients are DERIVED; rs < r0_cut is a
        # required ordering. These coupled constraints are not independent
        # rectangular box bounds, so construction/projection enforce them.
        self._idx = {n: i for i, n in enumerate(self.names)}
        self.is_zfs = (family == "ZFS")
        if self.is_zfs:
            self.i_beta = self._idx["beta"]
            self.i_xdens = self._idx["Xdens"]
            self.i_rs = self._idx["rs"]
            self.i_r0cut = self._idx["r0_cut"]
            # Eq.(6)'s dependent coefficients are not independent box axes.
            # Keep the archived coordinate layout; derived slots are ignored
            # when constructing a new candidate and are serialized explicitly.
            for name in _COMMON.ZFS_DERIVED_PARAMETERS:
                self.kinds[name] = "derived_zfs_eq6_not_independently_bounded"

    @property
    def d(self) -> int:
        return len(self.names)

    def scale(self, u: torch.Tensor) -> torch.Tensor:
        """Map independent axes to their box; construct ZFS Eq.(6) dependents."""
        v = self.lower + u * (self.upper - self.lower)
        return self.apply_derived(v)

    def apply_derived(self, v: torch.Tensor) -> torch.Tensor:
        """Construct a C2 ZFS candidate; never mutate its archived input."""
        if not self.is_zfs:
            return v
        p = {name: v[:, i] for i, name in enumerate(self.names)}
        derived = _COMMON.zfs_continuous_parameters(p, self.metal)
        return torch.stack([derived[name] for name in self.names], dim=-1)

    def valid_mask(self, v: torch.Tensor) -> torch.Tensor:
        """Same ZFS integrity predicate as search, Adam and final scoring."""
        if not self.is_zfs:
            return torch.ones(v.shape[0], dtype=torch.bool, device=v.device)
        p = {name: v[:, i] for i, name in enumerate(self.names)}
        return _COMMON.zfs_embedding_diagnostics(p, self.metal)["zfs_embedding_valid"]

    def project(self, v: torch.Tensor) -> torch.Tensor:
        """no_grad projection back into the feasible box (for Adam post-step):
        clamp independent axes, enforce rs<r0_cut, then derive Eq.(6) slots.
        Dependent coefficients must NOT be clamped after construction."""
        v = torch.max(torch.min(v, self.upper), self.lower)
        if self.is_zfs:
            v = v.clone()
            v[:, self.i_rs] = torch.minimum(v[:, self.i_rs], v[:, self.i_r0cut] * (1.0 - 1e-6))
        return self.apply_derived(v)

    def to_u(self, v: torch.Tensor) -> torch.Tensor:
        return ((v - self.lower) / (self.upper - self.lower)).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Target bundle
# ---------------------------------------------------------------------------
class TargetBundle:
    """Scored targets + their sigmas for one (family, metal).

    `targets_json` restores the target VALUES recorded in a prior run's
    config.json, overriding today's targets.py. Targets are curated numbers that
    were revised during the campaign (e.g. Mg VFE moved 0.79 -> 0.825 when the
    2026-07-29 "mean of the top-2 DFT values" rule replaced the earlier
    compilation), and targets.py holds only the current revision. Superseding an
    archived run therefore requires replaying its targets, otherwise the new
    run's loss is not on the same scale as the one it replaces and the two
    best_loss values cannot be compared at all.

    Only values whose target EXISTS in both are replaced; a target added or
    dropped since the archived run is reported rather than silently reconciled,
    because that changes which terms the loss contains.
    """

    def __init__(self, family: str, metal: str,
                 targets_json: Optional[Dict[str, object]] = None,
                 objective_exclude_surfaces: Optional[List[str]] = None,
                 phase_guard: bool = True,
                 structural_targets: bool = True,
                 gsfe_guard: bool = True,
                 gsfe_guard_sigma: float = GO.DEFAULT_GUARD_SIGMA,
                 gsfe_search_points: int = 5,
                 gsfe_final_points: int = 17,
                 gsfe_relax_layers: int = 12,
                 gsfe_newton_steps: int = 10,
                 fault_fit: bool = False,
                 fault_fit_sigma_floor: float = 0.10,
                 gsfe_properties: str = "auto",
                 gsfe_final_relax_layers: Optional[int] = None,
                 gsfe_check_convergence: bool = True,
                 gsfe_convergence_layers: Optional[int] = None,
                 gsfe_convergence_atol: float = 1.0,
                 gsfe_convergence_rtol: float = 0.01,
                 gsfe_numerical_only: bool = False):
        self.family = family
        self.metal = metal
        self.native_structure = "fcc" if family == "DawBaskes" else STRUCTURE[metal]
        self.phase_guard = bool(phase_guard)
        self.structural_targets = (PT.get_structural_targets(metal)
                                   if structural_targets else [])
        self.gsfe_guard_requested = bool(gsfe_guard)
        self.gsfe_targets = (GT.get_gsfe_targets(metal)
                             if self.gsfe_guard_requested else [])
        if gsfe_properties not in {"auto", "isfe", "usfe", "both"}:
            raise ValueError("gsfe_properties must be auto, isfe, usfe, or both")
        self.gsfe_properties = gsfe_properties
        selected = ("usfe" if self.native_structure == "bcc" else "isfe") \
            if gsfe_properties == "auto" else gsfe_properties
        if self.native_structure == "bcc" and selected in {"isfe", "both"}:
            raise ValueError("BCC (110)<111> has no intrinsic-fault observable; select usfe")
        self.gsfe_selected_keys = tuple(
            k for name, k in (("usfe", "gamma_usf_explicit"),
                             ("isfe", "gamma_isf_explicit"))
            if selected in {name, "both"})
        selected_targets = [t for t in self.gsfe_targets
                            if t.prediction_key in self.gsfe_selected_keys]
        self.gsfe_guard_targets = [
            target for target in selected_targets if target.guard_eligible]
        # ANNNI is a phase-energy proxy, not the explicit relaxed fault. Retire
        # its quantitative SFE objective even when explicit GSFE is disabled:
        # --no-gsfe-guard must not resurrect the old hand-chosen SFE sigmas.
        # Preserve the historical registry and all non-fault phase-gap targets.
        self.gsfe_replaced_structural_names = sorted(
            t.name for t in self.structural_targets
            if t.prediction_key == "gamma_isf_annni")
        self.structural_targets = [
            t for t in self.structural_targets
            if t.prediction_key != "gamma_isf_annni"]
        # Evidence without two independent literature values is still
        # calculated/archived, but is validation-only and cannot alter loss or
        # veto a candidate.  Keep property enablement distinct from the guard.
        self.gsfe_property_enabled = bool(self.gsfe_targets)
        # -- fault-fit objective (user directive 2026-09-18): faults are NOT
        # report-only; every curated GSFE target that has no sigma-guarded
        # pair gets a soft quadratic sigma^2 term so Sobol and Adam feel the
        # literature center. The fault-fit sigma is a *policy* sigma
        # (sigma_floor * |target|), explicitly NOT a literature sigma: with
        # n_sigma_sources == 1 there is nothing else defensible. Guarded
        # targets (guard_eligible + guard on) are skipped here because the
        # sigma-band hinge already penalizes them.
        self.gsfe_guard = bool(self.gsfe_guard_targets)
        self.gsfe_guard_sigma = float(gsfe_guard_sigma)
        self.fault_fit = bool(fault_fit)
        self.fault_fit_sigma_floor = float(fault_fit_sigma_floor)
        if self.fault_fit and (not math.isfinite(self.fault_fit_sigma_floor)
                               or self.fault_fit_sigma_floor <= 0.0):
            raise ValueError("fault_fit_sigma_floor must be finite and positive")
        if self.fault_fit and not selected_targets:
            raise ValueError("fault-fit requested but no selected fault target is enabled")
        _guarded_names = set(t.name for t in self.gsfe_guard_targets)
        self.fault_fit_terms = tuple(
            (t, self.fault_fit_sigma_floor * abs(t.value))
            for t in selected_targets if t.name not in _guarded_names
        ) if self.fault_fit else ()
        if any(not math.isfinite(sigma) or sigma <= 0
               for _, sigma in self.fault_fit_terms):
            raise ValueError("fault-fit policy scales must be finite and positive")
        # Explicit numerical certification need not invent an energy target.
        # Staged campaigns can enforce the same solver contract during search,
        # polish and final selection while unmatched literature stays unscored.
        self.gsfe_numerical_only = bool(gsfe_numerical_only)
        if self.gsfe_numerical_only and not selected_targets:
            raise ValueError("GSFE numerical certification needs a selected observable")
        self.gsfe_active = bool(self.gsfe_guard_targets or self.fault_fit_terms
                                or self.gsfe_numerical_only)
        self.gsfe_scored_targets = (list(self.gsfe_guard_targets)
                                   + [t for t, _ in self.fault_fit_terms])
        self.gsfe_numerical_targets = (selected_targets if self.gsfe_numerical_only
                                       else self.gsfe_scored_targets)
        self.gsfe_search_points = int(gsfe_search_points)
        self.gsfe_final_points = int(gsfe_final_points)
        self.gsfe_relax_layers = int(gsfe_relax_layers)
        self.gsfe_newton_steps = int(gsfe_newton_steps)
        self.gsfe_final_relax_layers = (max(12, self.gsfe_relax_layers)
            if gsfe_final_relax_layers is None else int(gsfe_final_relax_layers))
        self.gsfe_check_convergence = bool(gsfe_check_convergence)
        self.gsfe_convergence_layers = (self.gsfe_final_relax_layers + 8
            if gsfe_convergence_layers is None else int(gsfe_convergence_layers))
        self.gsfe_convergence_atol = float(gsfe_convergence_atol)
        self.gsfe_convergence_rtol = float(gsfe_convergence_rtol)
        if (self.gsfe_final_relax_layers < self.gsfe_relax_layers
                or self.gsfe_convergence_layers <= self.gsfe_final_relax_layers):
            raise ValueError("GSFE layers must satisfy search <= final < refinement")
        if (not math.isfinite(self.gsfe_convergence_atol)
                or self.gsfe_convergence_atol <= 0
                or not math.isfinite(self.gsfe_convergence_rtol)
                or self.gsfe_convergence_rtol < 0):
            raise ValueError("GSFE convergence tolerances require finite abs>0, rel>=0")
        if self.gsfe_guard_sigma <= 0.0:
            raise ValueError("gsfe_guard_sigma must be positive")
        if (self.gsfe_search_points < 3 or self.gsfe_final_points < 3
                or self.gsfe_search_points % 2 == 0
                or self.gsfe_final_points % 2 == 0
                or self.gsfe_final_points < self.gsfe_search_points):
            raise ValueError(
                "GSFE point counts must be odd, >=3, and final >= search")
        if self.gsfe_relax_layers < 1 or self.gsfe_newton_steps < 1:
            raise ValueError("GSFE relaxation layers/Newton steps must be positive")
        if self.gsfe_guard_requested and not self.gsfe_targets:
            print(f"[gsfe_guard] {metal}: no curated explicit-fault evidence; "
                  "guard disabled rather than fabricating a target", flush=True)
        elif self.gsfe_guard_requested and not self.gsfe_guard_targets:
            reason = ("source-certified literature sigma; production guard held "
                      "pending numerical/fidelity validation; "
                      if any(t.sigma_certified and t.guard_activation_hold
                             for t in selected_targets)
                      else "no verified compatible independent pair; ")
            print(f"[gsfe_guard] {metal}: " + reason
                  + ("explicit POLICY-weighted fault-fit; no literature sigma guard"
                     if self.fault_fit_terms else "faults are validation-only"),
                  flush=True)
        # The shared phase property is needed by either the hard invariant or a
        # sourced quantitative target. Keeping these switches separate permits
        # exact legacy reproduction without weakening new searches by default.
        self.phase_property_enabled = bool(self.phase_guard or self.structural_targets)
        self.bulk = TG.get_bulk(metal)          # prop -> Target
        self.surf = TG.get_surfaces(metal)      # facet -> Target
        self.vfe = TG.get_vfe(family, metal)    # VFETarget
        self.target_overrides: List[str] = []
        if targets_json is not None:
            import dataclasses

            def _apply(cur, rec, label):
                """Replace cur's value/source with the archived record's."""
                if rec is None or not isinstance(rec, dict) or "value" not in rec:
                    return cur
                old_v, new_v = cur.value, rec["value"]
                if old_v is None or new_v is None:
                    print(f"[targets] {label}: presence differs between the archived "
                          f"run ({new_v!r}) and targets.py ({old_v!r}); KEEPING "
                          f"targets.py -- the scored term set must not change "
                          f"silently.", flush=True)
                    return cur
                if float(old_v) != float(new_v):
                    self.target_overrides.append(
                        f"{label}: {float(old_v):g} -> {float(new_v):g}")
                fields = {"value": float(new_v)}
                for k in ("tier", "source", "notes"):
                    if rec.get(k) is not None:
                        fields[k] = rec[k]
                return dataclasses.replace(cur, **fields)

            tj = targets_json
            self.bulk = {k: _apply(v, (tj.get("bulk") or {}).get(k), f"bulk.{k}")
                         for k, v in self.bulk.items()}
            self.surf = {k: _apply(v, (tj.get("surfaces") or {}).get(k), f"surf.{k}")
                         for k, v in self.surf.items()}
            self.vfe = _apply(self.vfe, tj.get("vfe"), "vfe")
            archived_structural = {
                rec.get("name"): rec for rec in (tj.get("structural") or [])
                if isinstance(rec, dict) and rec.get("name")
            }
            if self.structural_targets and "structural" not in tj:
                print("[targets] archived config predates sourced structural "
                      "targets; current quantitative terms are intentionally "
                      "added (use --no-structural-targets for exact legacy "
                      "reproduction).", flush=True)
            restored_structural = []
            for cur in self.structural_targets:
                rec = archived_structural.get(cur.name)
                if rec is None:
                    restored_structural.append(cur)
                    continue
                fields = {}
                for key in ("value", "sigma_abs"):
                    if rec.get(key) is not None:
                        fields[key] = float(rec[key])
                        if float(rec[key]) != float(getattr(cur, key)):
                            self.target_overrides.append(
                                f"structural.{cur.name}.{key}: "
                                f"{float(getattr(cur, key)):g} -> {float(rec[key]):g}")
                for key in ("unit", "evidence", "source", "doi", "temperature",
                            "geometry", "uncertainty_basis", "notes"):
                    if rec.get(key) is not None:
                        fields[key] = rec[key]
                restored_structural.append(dataclasses.replace(cur, **fields))
            self.structural_targets = restored_structural
            archived_gsfe = {
                rec.get("name"): rec for rec in (tj.get("gsfe") or [])
                if isinstance(rec, dict) and rec.get("name")
            }
            if self.gsfe_targets and "gsfe" not in tj:
                print("[targets] archived config predates explicit GSFE guard "
                      "evidence; current guard terms are intentionally added "
                      "(use --no-gsfe-guard for exact legacy reproduction).",
                      flush=True)
            restored_gsfe = []
            for cur in self.gsfe_targets:
                rec = archived_gsfe.get(cur.name)
                if rec is None:
                    restored_gsfe.append(cur)
                    continue
                # Never replay an old GSFE value/sigma: historical configs may
                # contain the retired hand-chosen 15% objective uncertainty.
                # The guard must always use the current serialized literature
                # set and its mechanically recomputed sample standard deviation.
                if (rec.get("value") != cur.value
                        or rec.get("sigma_abs") != cur.sigma_abs):
                    print(
                        f"[targets] archived gsfe.{cur.name} value/sigma ignored; "
                        "using current literature-derived record", flush=True)
                restored_gsfe.append(cur)
            self.gsfe_targets = restored_gsfe
            self.gsfe_guard_targets = [
                target for target in self.gsfe_targets if target.guard_eligible]
            self.gsfe_property_enabled = bool(self.gsfe_targets)
            self.gsfe_guard = bool(self.gsfe_guard_targets)
            if self.target_overrides:
                print("[targets] adopted from the archived run: "
                      + "; ".join(self.target_overrides), flush=True)
            else:
                print("[targets] archived run's targets match targets.py exactly",
                      flush=True)
        # Cubic (bcc/fcc) vs hcp. ALL_HCP_METALS = production {Mg, Co, Ti, Zr} PLUS
        # the extension hcp metals {Be, Ru, Re, Gd}; every other metal (incl. all
        # DawBaskes fcc) is cubic. Uses the superset (NOT the bare production
        # HCP_METALS, which stays 4 metals to drive the strict target builders) so
        # extension hcp metals route to the hcp elastic/c_over_a path. Drives
        # BM-removal + Cauchy (cubic only).
        self.is_cubic = metal not in TG.ALL_HCP_METALS
        # SCORED bulk props (skip NOT_FOUND / value None). Cubic drops bulk_modulus
        # (derived, reported-only); hcp keeps it (independent hexagonal Voigt B).
        scored_order = BULK_SCORED_ORDER if self.is_cubic else BULK_PROP_ORDER_HCP
        self.bulk_props = [p for p in scored_order
                           if p in self.bulk
                           and self.bulk[p].tier != "NOT_FOUND" and self.bulk[p].value is not None]
        # REPORTED bulk props: always includes bulk_modulus when it has a target;
        # hcp additionally reports c_over_a.
        report_order = BULK_PROP_ORDER if self.is_cubic else BULK_PROP_ORDER_HCP
        self.bulk_report_props = [p for p in report_order
                                  if p in self.bulk
                                  and self.bulk[p].tier != "NOT_FOUND" and self.bulk[p].value is not None]
        self.bulk_sigma = {p: sigma_for(p, metal) for p in self.bulk_report_props}
        # Cauchy pressure P = C12 - C44 (cubic only, absolute sigma).
        self.score_cauchy = (self.is_cubic and "C12" in self.bulk_props
                             and "C44" in self.bulk_props)
        if self.score_cauchy:
            c12t = float(self.bulk["C12"].value)
            c44t = float(self.bulk["C44"].value)
            self.cauchy_target = c12t - c44t
            self.cauchy_sigma_abs = CAUCHY_SIGMA_ABS_FRAC * abs(c44t)
        else:
            self.cauchy_target = None
            self.cauchy_sigma_abs = None
        # Derive+report B = (C11+2*C12)/3 (cubic only; hcp B stays a scored target).
        self.derive_B = (self.is_cubic and "C11" in self.bulk_report_props
                         and "C12" in self.bulk_report_props)
        # scored surface facets (skip NOT_FOUND)
        self.surf_facets = [f for f, t in self.surf.items()
                            if t.tier != "NOT_FOUND" and t.value is not None]
        excluded = sorted(set(objective_exclude_surfaces or []))
        unknown = [f for f in excluded if f not in self.surf_facets]
        if unknown:
            raise ValueError("objective surface mask contains unavailable facet(s): "
                             + ", ".join(unknown))
        self.objective_exclude_surfaces = excluded
        self.objective_surf_facets = [f for f in self.surf_facets if f not in excluded]
        self.score_vfe = (self.vfe.tier != "NOT_FOUND" and self.vfe.value is not None)


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------
def evaluate(v: torch.Tensor, inst, family: str, tb: TargetBundle,
             surface_method: str, reduced: bool,
             gsfe_points_override: Optional[int] = None,
             ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Return (loss_finite (B,), bulk_valid (B,) bool, vfe_good (B,) bool, preds).

    `loss_finite` is guarded to be finite everywhere (safe for backward): NaN
    surface facets contribute 0, non-finite bulk preds are value-substituted (and
    flagged in bulk_valid), non-finite/implausible VFE gets the fixed penalty
    (flagged in vfe_good). The caller applies the strict +inf rejection for
    scoring; polish uses the finite value directly.
    """
    B = v.shape[0]
    dev = v.dtype
    out = inst.forward(v, surface_method=surface_method)

    loss = torch.zeros(B, dtype=v.dtype, device=v.device)
    bulk_valid = torch.ones(B, dtype=torch.bool, device=v.device)

    preds: Dict[str, torch.Tensor] = {}

    if family == "ZFS":
        integrity = _COMMON.zfs_embedding_diagnostics(inst._unpack(v), tb.metal)
        preds.update(integrity)
        # Not a tunable literature target. A discontinuous Hamiltonian cannot
        # be rescued by fitting unrelated observables. Adam sees a finite
        # penalty; strict scoring always vetoes it, even with phase/GSFE off.
        ok = integrity["zfs_embedding_valid"].detach()
        bulk_valid &= ok
        loss = loss + torch.where(ok, torch.zeros_like(loss),
                                  torch.full_like(loss, PHASE_INVALID_PENALTY))

    # ---- ground-state phase invariant (new shared bulk property) ----
    # Keep the guard differentiable: Sobol uses it to rank near-miss basins and
    # Adam gets a gradient that can cross the phase boundary. Hard-rejecting
    # every wrong-phase Sobol bird would erase that ordering and leave Adam a
    # random invalid top-K when an entire initial pool is on the wrong side.
    phase = None
    if tb.phase_property_enabled:
        phase = phase_call(inst, family, v, tb.native_structure, out)
        for key in PHASE_ARCHIVE_COLS:
            preds[key] = phase[key]
        preds["phase_preferred_index"] = phase["phase_preferred_index"]
        preds["phase_hcp_grad_norm"] = phase["phase_hcp_grad_norm"]

    if tb.phase_guard:
        assert phase is not None
        margin = phase["phase_margin"]
        phase_finite = torch.ones(B, dtype=torch.bool, device=v.device)
        for key in ("phase_E_bcc", "phase_E_fcc", "phase_E_hcp", "phase_margin"):
            phase_finite &= torch.isfinite(phase[key].detach())
        phase_finite &= phase["phase_numerical_valid"].detach()
        margin_safe = torch.where(
            phase_finite, margin, torch.full_like(margin, -PHASE_MARGIN_MIN_EV))
        violation = torch.relu(PHASE_MARGIN_MIN_EV - margin_safe)
        phase_term = (violation / PHASE_MARGIN_SIGMA_EV) ** 2
        phase_term = torch.where(
            phase_finite, phase_term,
            torch.full_like(phase_term, PHASE_INVALID_PENALTY))
        loss = loss + phase_term
        preds["_phase_finite"] = phase_finite
        preds["_phase_valid"] = phase_finite & (margin.detach() >= PHASE_MARGIN_MIN_EV)

    # ---- sourced quantitative structure/fault targets ----
    # Unlike the sign-only guard above, each target has an evidence type,
    # geometry, temperature basis and absolute objective sigma in
    # phase_targets.py. All predictions originate in eam_common, so the exact
    # same quantity is optimized, archived and reported.
    if tb.structural_targets:
        assert phase is not None
        structural_finite = torch.ones(B, dtype=torch.bool, device=v.device)
        for target in tb.structural_targets:
            pred = phase[target.prediction_key]
            fin = torch.isfinite(pred.detach())
            fin &= phase["phase_numerical_valid"].detach()
            structural_finite &= fin
            pred_safe = torch.where(fin, pred, torch.full_like(pred, target.value))
            resid = (pred_safe - target.value) / target.sigma_abs
            term = resid * resid
            loss = loss + torch.where(
                fin, term, torch.full_like(term, PHASE_INVALID_PENALTY))
        preds["_structural_targets_finite"] = structural_finite

    # ---- explicit GSFE evidence-band physics guard ----
    # Search uses a differentiable outside-band hinge so Sobol can rank, and
    # Adam can repair, near misses. Final ranking reuses this path with the
    # higher-fidelity point grid and applies the hard boolean predicate in
    # strict_score(). Missing barriers are absent from tb.gsfe_targets rather
    # than inferred from surface energy or another structure.
    # Guarded targets participate in every search evaluation.  A report-only
    # target is evaluated only in the explicit final/high-fidelity pass (which
    # supplies ``gsfe_points_override``); otherwise a diagnostic eigensolver
    # failure could indirectly reject a Sobol chunk despite having no guard.
    if tb.gsfe_active or gsfe_points_override is not None:
        n_gsfe_points = (tb.gsfe_search_points if gsfe_points_override is None
                         else int(gsfe_points_override))
        final_fault = gsfe_points_override is not None
        layers = tb.gsfe_final_relax_layers if final_fault else tb.gsfe_relax_layers
        try:
            fault = GO.safe_explicit_gsfe_call(
                inst, family, v, tb.native_structure, out,
                n_points=n_gsfe_points, relax_normal=True,
                n_relax_layers=layers,
                n_newton=tb.gsfe_newton_steps)
        except Exception:
            if tb.gsfe_active:
                raise
            # A final diagnostic must not retroactively invalidate an otherwise
            # valid fit.  Preserve an explicit failed result for every field.
            nan = torch.full((B,), float("nan"), dtype=v.dtype, device=v.device)
            for key in ("gamma_usf_explicit", "gamma_isf_explicit",
                        "gamma_usf_fraction_explicit",
                        "gsfe_normal_force_residual"):
                preds[key] = nan.clone()
            preds["_gsfe_numerical_valid"] = torch.zeros(
                B, dtype=torch.bool, device=v.device)
            preds["_gsfe_guard_valid"] = torch.ones(
                B, dtype=torch.bool, device=v.device)
            fault = None
        if fault is not None:
            for key in ("gamma_usf_explicit", "gamma_isf_explicit",
                        "gamma_usf_fraction_explicit",
                        "gsfe_normal_force_residual", "gsfe_exception"):
                preds[key] = fault[key]
            numerical = GO.numerical_mask(fault, tb.gsfe_numerical_targets)
            preds["_gsfe_numerical_valid"] = numerical
            final_valid = numerical.clone()
            if final_fault and tb.gsfe_active and tb.gsfe_check_convergence:
                # Refinement is a final certificate, never an every-Sobol-row
                # expense. Its tolerances are numerical policy, not sigma.
                fine = GO.safe_explicit_gsfe_call(
                    inst, family, v, tb.native_structure, out,
                    n_points=2*n_gsfe_points-1, relax_normal=True,
                    n_relax_layers=layers, n_newton=tb.gsfe_newton_steps)
                fine = {k: x.detach() for k, x in fine.items()}
                thick = GO.safe_explicit_gsfe_call(
                    inst, family, v, tb.native_structure, out,
                    n_points=n_gsfe_points, relax_normal=True,
                    n_relax_layers=tb.gsfe_convergence_layers,
                    n_newton=tb.gsfe_newton_steps)
                thick = {k: x.detach() for k, x in thick.items()}
                checks = _COMMON.gsfe_convergence_diagnostics(
                    fault, fine, thick,
                    property_keys=tuple(t.prediction_key for t in tb.gsfe_numerical_targets),
                    force_key="gsfe_normal_force_residual",
                    absolute_tol=tb.gsfe_convergence_atol,
                    relative_tol=tb.gsfe_convergence_rtol,
                    force_tol=GO.NORMAL_FORCE_TOL_EV_A)
                preds.update(checks)
                final_valid &= checks["gsfe_converged"]
                del fine, thick
            preds["_gsfe_final_valid"] = final_valid
            if tb.gsfe_numerical_only and not tb.fault_fit_terms:
                loss = loss + torch.where(final_valid, torch.zeros_like(loss),
                    torch.full_like(loss, FAULT_FIT_INVALID_PENALTY))
            if tb.fault_fit_terms:
                fault_loss = torch.zeros_like(loss)
                for _ft, _fsig in tb.fault_fit_terms:
                    _fp = fault[_ft.prediction_key]
                    _fp_safe = torch.where(
                        numerical, _fp, torch.full_like(_fp, _ft.value))
                    _z = (_fp_safe - _ft.value) / _fsig
                    fault_loss = fault_loss + _z * _z
                    preds[f"fault_fit_z_{_ft.name}"] = torch.where(
                        numerical, _z.detach(), torch.full_like(_z, float("nan")))
                loss = loss + torch.where(
                    final_valid, fault_loss,
                    torch.full_like(fault_loss, FAULT_FIT_INVALID_PENALTY))
        if tb.gsfe_guard:
            assert fault is not None
            guard = GO.sigma_band_guard(
                fault, tb.gsfe_guard_targets, max_sigma=tb.gsfe_guard_sigma,
                force_tol=GO.NORMAL_FORCE_TOL_EV_A)
            loss = loss + guard["loss"]
            preds["_gsfe_guard_valid"] = guard["guard_valid"] & final_valid
        elif fault is not None:
            preds["_gsfe_guard_valid"] = (final_valid if tb.gsfe_active
                                          else torch.ones_like(numerical))

    # ---- bulk ----
    for prop in tb.bulk_props:
        key = BULK_KEY[prop]
        pred = out[key]
        preds[prop] = pred
        t = float(tb.bulk[prop].value)
        sig = tb.bulk_sigma[prop]
        fin = torch.isfinite(pred.detach())
        bulk_valid = bulk_valid & fin
        pred_safe = torch.where(fin, pred, torch.full_like(pred, t))
        resid = (pred_safe - t) / (sig * abs(t))
        loss = loss + resid * resid

    # ---- derived bulk modulus B = (C11 + 2*C12)/3 (cubic; reported, NOT scored) ----
    # C11/C12 are already in the bulk loop above (scored), so preds has them; the
    # derived B is reported for the summary and cross-check only.
    if tb.derive_B and "C11" in preds and "C12" in preds:
        preds["bulk_modulus"] = (preds["C11"] + 2.0 * preds["C12"]) / 3.0

    # ---- directional modulus for finite-temperature MD fidelity (REPORT only) ----
    # These values are algebraically derived from the same 0 K elastic tensor;
    # they are not extra targets and contribute nothing to the loss.  A later
    # 300 K tension run compares its small-strain slope with these values while
    # allowing thermal softening and checking that anisotropy does not invert.
    if tb.is_cubic and all(k in out for k in ("C11", "C12", "C44")):
        preds.update(_COMMON.directional_youngs_modulus_cubic(
            out["C11"], out["C12"], out["C44"]))
    elif all(k in out for k in ("C11", "C12", "C13", "C33")):
        preds["youngs_Ec"] = _COMMON.youngs_modulus_hcp_c_axis(
            out["C11"], out["C12"], out["C13"], out["C33"])

    # ---- Born mechanical-stability gate (reject degenerate/unstable basins) ----
    # bulk_valid above only checks finiteness. Add Born criteria so a finite-but-
    # mechanically-unstable basin cannot win selection (cf. the ZFS/Fe emulator
    # winner with LAMMPS C11 = -1238, which the finiteness gate misses).
    #   CUBIC: shear C' = (C11-C12)/2 > 0, bulk B = (C11+2*C12)/3 > 0, C44 > 0
    #          (these three imply C11 > 0).
    #   HCP  : partial criteria from the surfaced elastics -- C11 > 0, C11 > |C12|,
    #          C44 > 0, Voigt B > 0. Full hcp Born also needs (C11+C12)*C33 > 2*C13^2
    #          and C33 > 0, but C13/C33 are not emitted; this still catches the
    #          gross instabilities (C11<0, C11<|C12|, C44<=0, B<=0).
    if all(k in preds for k in ("C11", "C12", "C44")):
        c11 = preds["C11"].detach()
        c12 = preds["C12"].detach()
        c44 = preds["C44"].detach()
        if tb.is_cubic:
            born_ok = (((c11 - c12) > BORN_EPS)
                       & ((c11 + 2.0 * c12) > BORN_EPS)
                       & (c44 > BORN_EPS))
        else:
            b_voigt = (preds["bulk_modulus"].detach() if "bulk_modulus" in preds
                       else (c11 + 2.0 * c12) / 3.0)
            born_ok = ((c11 > BORN_EPS)
                       & ((c11 - torch.abs(c12)) > BORN_EPS)
                       & (c44 > BORN_EPS)
                       & (b_voigt > BORN_EPS))
        bulk_valid = bulk_valid & born_ok

    # ---- Cauchy pressure P = C12 - C44 (cubic; SCORED, absolute sigma) ----
    if tb.score_cauchy:
        P = preds["C12"] - preds["C44"]
        preds["cauchy"] = P
        Pt = tb.cauchy_target
        finP = torch.isfinite(P.detach())
        P_safe = torch.where(finP, P, torch.full_like(P, Pt))
        resid = (P_safe - Pt) / tb.cauchy_sigma_abs      # absolute denominator
        term = resid * resid
        loss = loss + torch.where(finP, term, torch.zeros_like(term))

    # ---- surfaces (mJ/m^2 -> J/m^2) ----
    for facet in tb.surf_facets:
        if facet not in out:            # hcp: S0001/S10m10 not emitted -> skip
            continue
        pred = out[facet] * SURF_MJ_TO_J
        preds[facet] = pred
        t = float(tb.surf[facet].value)
        fin = torch.isfinite(pred.detach())
        pred_safe = torch.where(fin, pred, torch.full_like(pred, t))
        resid = (pred_safe - t) / (_sigma_surf(facet) * abs(t))
        term = resid * resid
        # a NaN surface (emulator limitation) is NOT counted against the bird
        if facet in tb.objective_surf_facets:
            loss = loss + torch.where(fin, term, torch.zeros_like(term))

    # ---- VFE (relaxed) with per-bird guard ----
    if tb.score_vfe:
        a0 = out["lattice_constant"]
        E_pa = out["E_per_atom"]
        E_v, info = vfe_call(inst, family, v, a0, E_pa, reduced=reduced)
        preds["VFE"] = E_v
        preds["_vfe_max_force"] = torch.as_tensor(float(info.get("max_force", float("nan"))))
        E_v_det = E_v.detach()
        vfe_good = torch.isfinite(E_v_det) & (E_v_det > 0.0) & (E_v_det < VFE_MAX_EV)
        t = float(tb.vfe.value)
        # value-substitute bad birds so no NaN enters the arithmetic graph
        E_v_safe = torch.where(vfe_good, E_v, torch.full_like(E_v, t))
        resid = (E_v_safe - t) / (SIGMA_VFE * abs(t))
        term = resid * resid
        term = torch.where(vfe_good, term,
                           torch.full_like(term, VFE_PENALTY))   # fixed finite penalty
        loss = loss + term
    else:
        vfe_good = torch.ones(B, dtype=torch.bool, device=v.device)

    return loss, bulk_valid, vfe_good, preds


def _strict_loss(loss, bulk_valid, preds, tb, enforce_phase=False,
                 enforce_gsfe=False, gsfe_points_override=None):
    """One predicate implementation for ranking and final prediction output."""
    loss = torch.where(bulk_valid, loss, torch.full_like(loss, REJECT_LOSS))
    if tb.gsfe_active:
        key = "_gsfe_final_valid" if gsfe_points_override is not None else "_gsfe_numerical_valid"
        loss = torch.where(preds[key], loss, torch.full_like(loss, REJECT_LOSS))
    if enforce_phase and tb.phase_guard:
        phase_valid = preds.get("_phase_valid")
        if phase_valid is None:
            phase_valid = torch.zeros_like(bulk_valid)
        loss = torch.where(phase_valid, loss, torch.full_like(loss, REJECT_LOSS))
    if enforce_gsfe and tb.gsfe_guard:
        gsfe_valid = preds.get("_gsfe_guard_valid")
        if gsfe_valid is None:
            gsfe_valid = torch.zeros_like(bulk_valid)
        loss = torch.where(gsfe_valid, loss, torch.full_like(loss, REJECT_LOSS))
    return loss.detach()


def strict_score(v: torch.Tensor, inst, family: str, tb: TargetBundle,
                 surface_method: str, reduced: bool,
                 enforce_phase: bool = False,
                 enforce_gsfe: bool = False,
                 gsfe_points_override: Optional[int] = None) -> torch.Tensor:
    """Detached loss for ranking/selection; invalid bulk -> ``+inf``.

    During Sobol selection and Adam polish, hard enforcement stays false so
    differentiable hinges can rank and repair near misses. Final post-polish
    ranking enables the native-phase and/or exact-grid GSFE predicates: a
    candidate outside either required physics band cannot be emitted as a
    finite-loss winner.

    NOTE: grad must stay ENABLED here even though we only want the numbers --
    the emulators' equilibrium_lattice / surface Newton steps call
    torch.autograd.grad(..., create_graph=True) internally, which raises under
    torch.no_grad(). We build the transient graph, read the loss, and detach so
    no graph is retained across Sobol chunks.
    """
    with torch.enable_grad():
        loss, bulk_valid, _vfe_good, preds = evaluate(
            v, inst, family, tb, surface_method, reduced,
            gsfe_points_override=gsfe_points_override)
        return _strict_loss(loss, bulk_valid, preds, tb, enforce_phase,
                            enforce_gsfe, gsfe_points_override)


def score_and_preds(v: torch.Tensor, inst, family: str, tb: TargetBundle,
                    surface_method: str, reduced: bool,
                    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """strict_score PLUS the detached raw per-property predictions, for the
    full-sweep archive. Identical loss to strict_score (bulk-invalid -> +inf);
    additionally returns evaluate()'s `preds` dict detached. `preds` values are
    in the SAME physical units the loss uses (surfaces already J/m^2, VFE eV,
    bulk raw) -- so a future reweight or target change is a pure re-score of the
    archived preds, no emulator forward pass. Also used by active fault fits
    without archiving, to retain exact numerical-rejection accounting."""
    with torch.enable_grad():
        loss, bulk_valid, _vfe_good, preds = evaluate(
            v, inst, family, tb, surface_method, reduced)
        loss = torch.where(bulk_valid, loss, torch.full_like(loss, REJECT_LOSS))
        if tb.gsfe_active:
            loss = torch.where(preds["_gsfe_numerical_valid"], loss,
                               torch.full_like(loss, REJECT_LOSS))
    loss = loss.detach()
    dpreds = {k: (val.detach() if torch.is_tensor(val) else val)
              for k, val in preds.items()}
    return loss, dpreds


def _score_with_bisection(
    v: torch.Tensor,
    score_fn,
    pred_cols: Optional[List[str]] = None,
) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]], int, int]:
    """Score a batch while isolating exceptional birds instead of losing peers.

    Batched numerical kernels (notably GSFE ``linalg.eigh``) can raise for one
    ill-conditioned row. Rejecting the whole Sobol chunk then discards dozens
    of healthy samples and makes the rejection rate an artifact of batch size.
    Recursively bisect only failed batches; a row is assigned ``+inf`` only if
    it still raises at batch size one.

    Returns ``(loss, preds, exception_events, rejected_rows)``. When
    ``pred_cols`` is supplied, prediction dictionaries are aligned and padded
    with NaN for failed leaves so the full-sweep archive remains row-exact.
    """
    try:
        loss, preds = score_fn(v)
        return loss, preds, 0, 0
    except Exception as exc:
        # Copy the diagnostic before leaving the handler so the traceback (and
        # tensors referenced by its frames) can be reclaimed before recursion.
        exc_type = type(exc).__name__
        exc_msg = str(exc)

    if "out of memory" in exc_msg.lower() and torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    b = int(v.shape[0])
    if b == 1:
        loss = torch.full((1,), REJECT_LOSS, dtype=v.dtype, device=v.device)
        preds = ({} if pred_cols is not None else None)
        # Compact diagnostics for the caller's rate-limited log, without
        # retaining the original exception/traceback.
        _score_with_bisection.last_leaf_error = (exc_type, exc_msg[:160])
        return loss, preds, 1, 1

    mid = b // 2
    left = _score_with_bisection(v[:mid], score_fn, pred_cols)
    right = _score_with_bisection(v[mid:], score_fn, pred_cols)
    loss = torch.cat([left[0], right[0]], dim=0)
    events = 1 + left[2] + right[2]
    rejected = left[3] + right[3]

    if pred_cols is None:
        preds = None
    else:
        preds = {}
        for key in pred_cols:
            pieces = []
            for part, size in ((left[1], mid), (right[1], b - mid)):
                value = None if part is None else part.get(key)
                if (not torch.is_tensor(value) or value.dim() != 1
                        or value.shape[0] != size):
                    value = torch.full(
                        (size,), float("nan"), dtype=v.dtype, device=v.device)
                pieces.append(value)
            preds[key] = torch.cat(pieces, dim=0)
    return loss, preds, events, rejected


_score_with_bisection.last_leaf_error = ("", "")

# Populated by each fresh Sobol sweep and serialized into summary/meta.  Keep
# search-time soft physics misses separate from actual hard rejections so a
# post-hoc archive scan cannot again mislabel them as "guard-rejected samples".
_SOBOL_SEARCH_STATS: Dict[str, int] = {}


# ---------------------------------------------------------------------------
# Sobol exploration with a running top-K
# ---------------------------------------------------------------------------
def _atomic_ckpt(path: str, best_v: torch.Tensor, best_loss: torch.Tensor,
                 n_done: int, names, completed: bool) -> None:
    """Atomically write the running top-K heap so a hard SLURM kill still leaves
    recoverable output (memory bayes_short_64runs: save-at-end => zero output).
    Write to a temp path then os.replace (atomic rename on the same FS)."""
    import numpy as np
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh,
                 params=best_v.detach().cpu().numpy(),
                 loss=best_loss.detach().cpu().numpy(),
                 n_evaluated=np.array([n_done]),
                 completed_all_samples=np.array([bool(completed)]),
                 param_names=np.array(list(names)))
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Full-sweep archive: stream EVERY evaluated sample's (params, raw preds, loss)
# to disk so any future reweight / target change is a free RE-SCORE of the whole
# explored design space -- not just the old-weight-selected top-K (the winner's-
# curse trap: campaign-1 kept only the top-10k under light surface/VFE sigmas, so
# surface/VFE-favorable basins outside that heap were discarded and no re-polish
# could recover them; only a fresh sweep that archived predictions can).
#
# Layout, one dir per (family, metal), append-only binary (millions of chunks ->
# a per-chunk .npz would make millions of files; raw binary + a meta sidecar is
# the streamable choice):
#   archive_params.f64  : (N, d) float64, row-major -- exact params (re-polishable)
#   archive_preds.f32   : (N, P) float32 -- raw predictions in archive_cols order
#                         (physical units; NaN where a col is unavailable/rejected)
#   archive_loss.f64    : (N,)  float64 -- loss under THIS run's sigmas (sanity;
#                         re-scores recompute from preds, never trust this column)
#   archive_meta.json   : d, P, archive_cols, param_names, dtypes, n_written, seed,
#                         completed/stopped flags, byte count.
# Rows across the three files are aligned 1:1 and in Sobol draw order, so the
# points are reproducible from (seed, box) and re-polishable.
def property_calculation_settings(tb: TargetBundle) -> Dict[str, object]:
    """Version geometry/solver contracts independently of literature weights."""
    settings: Dict[str, object] = {}
    if tb.family == "ZFS":
        settings["zfs_constraints"] = {"revision": _COMMON.ZFS_CONSTRAINT_REVISION}
    if tb.phase_property_enabled:
        settings["phase"] = {"revision": _COMMON.PHASE_CALCULATOR_REVISION}
    if tb.native_structure == "hcp":
        settings["hcp_bulk"] = {"revision": _COMMON.HCP_BULK_CALCULATOR_REVISION}
    if tb.gsfe_active:
        settings["gsfe_calculator"] = {"revision": _COMMON.GSFE_CALCULATOR_REVISION}
        settings["gsfe"] = {
            "search_points": tb.gsfe_search_points,
            "relax_layers": tb.gsfe_relax_layers,
            "newton_steps": tb.gsfe_newton_steps,
        }
    return settings


class _ArchiveWriter:
    """Append-only writer for the full-sweep design-space archive."""

    def __init__(self, out_dir: str, archive_cols: List[str], param_names: List[str],
                 d: int, seed: int, n_samples_target: int,
                 max_gb: Optional[float] = None,
                 property_settings: Optional[Dict[str, object]] = None) -> None:
        import numpy as np
        self._np = np
        self.dir = out_dir
        self.cols = list(archive_cols)
        self.param_names = list(param_names)
        self.d = int(d)
        self.P = len(self.cols)
        self.seed = int(seed)
        self.n_samples_target = int(n_samples_target)
        self.property_settings = dict(property_settings or {})
        self.n = 0
        self.bytes = 0
        self.row_bytes = self.d * 8 + self.P * 4 + 8
        self.max_bytes = None if max_gb is None else float(max_gb) * 1.0e9
        self.stopped = False           # disk cap hit -> stop archiving, keep sweeping
        self._pth = {
            "params": os.path.join(out_dir, "archive_params.f64"),
            "preds": os.path.join(out_dir, "archive_preds.f32"),
            "loss": os.path.join(out_dir, "archive_loss.f64"),
            "meta": os.path.join(out_dir, "archive_meta.json"),
        }
        # truncate any stale archive from a previous run in this out_dir
        self.fp = open(self._pth["params"], "wb")
        self.fq = open(self._pth["preds"], "wb")
        self.fl = open(self._pth["loss"], "wb")
        self.flush_meta(completed=False)

    def write(self, v_dev: torch.Tensor, dpreds: Optional[Dict[str, torch.Tensor]],
              loss_dev: torch.Tensor) -> None:
        """Append one chunk. v_dev (b,d), loss_dev (b,) on device; dpreds detached
        (or None for a rejected chunk -> all-NaN preds row, loss already +inf)."""
        if self.stopped:
            return
        np = self._np
        b = int(v_dev.shape[0])
        params = v_dev.detach().to("cpu", dtype=torch.float64).numpy()
        loss = loss_dev.detach().to("cpu", dtype=torch.float64).numpy()
        M = np.full((b, self.P), np.nan, dtype=np.float32)
        if dpreds is not None:
            for j, c in enumerate(self.cols):
                t = dpreds.get(c)
                if torch.is_tensor(t) and t.dim() == 1 and t.shape[0] == b:
                    M[:, j] = t.to("cpu", dtype=torch.float32).numpy()
        # Any +inf-loss row is a REJECT (bulk-invalid, ZFS rs>=r0_cut hard-
        # constraint, or a crashed chunk). Every such condition is target/sigma-
        # INDEPENDENT -> no future reweight can ever make the bird selectable, so
        # its preds must not survive as finite (else a re-score would resurrect a
        # constraint-invalid bird). NaN the whole row so "finite preds <=>
        # selectable" holds exactly for any re-score. dpreds may still be finite
        # here (vmask reject happens AFTER score_and_preds), which is the bug this
        # guards. Matches the documented "NaN pred row == rejected" contract.
        rej = ~np.isfinite(loss)
        if rej.any():
            M[rej, :] = np.nan
        params.astype(np.float64, copy=False).tofile(self.fp)
        M.tofile(self.fq)
        loss.astype(np.float64, copy=False).tofile(self.fl)
        self.n += b
        self.bytes += b * self.row_bytes
        if self.max_bytes is not None and self.bytes >= self.max_bytes:
            self.stopped = True
            self._flush_files()
            print(f"[archive] disk cap {self.max_bytes/1e9:.0f} GB reached at "
                  f"n={self.n:,}; archiving STOPPED (sweep continues, top-K heap "
                  f"unaffected). Re-score coverage is capped at these {self.n:,} "
                  f"samples -- NOT the full sweep.", flush=True)

    def _flush_files(self) -> None:
        for f in (self.fp, self.fq, self.fl):
            f.flush()
            os.fsync(f.fileno())

    def flush_meta(self, completed: bool) -> None:
        meta = {
            "n_written": self.n,
            "d": self.d, "P": self.P,
            "archive_cols": self.cols,
            "param_names": self.param_names,
            "seed": self.seed,
            "n_samples_target": self.n_samples_target,
            "property_settings": self.property_settings,
            "dtypes": {"params": "float64", "preds": "float32", "loss": "float64"},
            "files": {"params": "archive_params.f64", "preds": "archive_preds.f32",
                      "loss": "archive_loss.f64"},
            "row_bytes": self.row_bytes,
            "bytes_written": self.bytes,
            "completed_all_samples": bool(completed),
            "archiving_stopped_on_cap": bool(self.stopped),
            "note": ("Rows aligned 1:1 across params/preds/loss, Sobol draw order. "
                     "preds are RAW physical units (surfaces J/m^2, VFE eV) -> a "
                     "future reweight/target change is a pure re-score of preds. "
                     "loss column is under this run's sigmas only (do not reuse). "
                     "NaN pred row == rejected/invalid chunk (loss is +inf there)."),
        }
        tmp = self._pth["meta"] + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(meta, fh, indent=2)
        os.replace(tmp, self._pth["meta"])

    def tick(self, completed: bool = False) -> None:
        """Periodic durability flush (called on the ckpt cadence)."""
        if not self.stopped:
            self._flush_files()
        self.flush_meta(completed=completed)

    def close(self, completed: bool) -> None:
        if not self.stopped:
            self._flush_files()
        for f in (self.fp, self.fq, self.fl):
            try:
                f.close()
            except Exception:
                pass
        self.flush_meta(completed=completed)


_SURF_FACET_SET = {"S100", "S110", "S111", "S0001", "S10m10"}


def select_topk_from_archive(archive_dir: str, tb: TargetBundle, topk: int,
                             dev: torch.device, chunk_rows: int = 4_000_000,
                             ) -> Tuple[torch.Tensor, torch.Tensor, int, bool]:
    """Re-score EVERY archived sample under the CURRENT sigmas (module globals
    SIGMA_SURFACE / SIGMA_VFE for surfaces/VFE, sigma_for() for bulk) purely from
    the stored RAW preds -- NO emulator forward pass -- and return the top-`topk`
    (params, loss, n_evaluated, completed_all).

    This is the "select the basins under the NEW weights from the WHOLE explored
    space" step. sobol_ckpt.npz holds only the heap ranked under the OLD loss, so
    surface/VFE-favorable basins that the old elastics-first loss discarded are
    invisible to a --from-ckpt re-polish. The full-sweep archive is not: it kept
    (params, raw preds, loss) for every evaluated Sobol point, so a reweight is a
    pure re-score of those preds. The loss formula here MIRRORS evaluate() exactly
    (bulk any-non-finite -> +inf reject; NaN surface facet -> 0; VFE guard ->
    VFE_PENALTY), verified against archive_loss.f64 to <1e-4 rel on every path."""
    import numpy as np
    meta = json.load(open(os.path.join(archive_dir, "archive_meta.json")))
    cols = list(meta["archive_cols"])
    P = int(meta["P"]); d = int(meta["d"]); n = int(meta["n_written"])
    completed = bool(meta.get("completed_all_samples", False))
    if P != len(cols):
        raise ValueError(f"archive P={P} != len(cols)={len(cols)} in {archive_dir}")

    settings = meta.get("property_settings") or {}
    for key, expected in property_calculation_settings(tb).items():
        if key == "gsfe":  # explicit grid/relaxation check below
            continue
        if settings.get(key) != expected:
            raise ValueError(
                f"archive {key} calculator revision does not match this run: "
                f"archive={settings.get(key)!r}, required={expected!r}. "
                "Recompute predictions from the existing parameter vectors; "
                "new sampling is not required.")
    if tb.phase_property_enabled and "phase_numerical_valid" not in cols:
        raise ValueError("archive lacks phase_numerical_valid; recompute phase predictions")
    if tb.family == "ZFS" and "zfs_embedding_valid" not in cols:
        raise ValueError("archive lacks ZFS integrity diagnostics; recompute predictions")

    structural_by_key = {t.prediction_key: t for t in tb.structural_targets}
    missing_structural = sorted(set(structural_by_key) - set(cols))
    if missing_structural:
        raise ValueError(
            "archive cannot be re-scored under the current quantitative "
            "structure objective; missing raw prediction column(s): "
            + ", ".join(missing_structural)
            + ". Run a fresh sweep (or disable structural targets explicitly).")
    gsfe_by_key = {t.prediction_key: t for t in tb.gsfe_guard_targets}
    fault_fit_by_key = {t.prediction_key: (t, s) for t, s in tb.fault_fit_terms}
    required_gsfe = {t.prediction_key for t in tb.gsfe_scored_targets}
    if tb.gsfe_active:
        required_gsfe.update(GSFE_ARCHIVE_DIAGNOSTICS)
    missing_gsfe = sorted(required_gsfe - set(cols))
    if missing_gsfe:
        raise ValueError(
            "archive cannot be re-scored under the explicit GSFE guard; "
            "missing raw prediction/diagnostic column(s): "
            + ", ".join(missing_gsfe)
            + ". Recompute predictions from the existing parameter vectors; "
              "new sampling is not required.")
    if tb.gsfe_active:
        archived = (meta.get("property_settings") or {}).get("gsfe")
        expected = {
            "search_points": tb.gsfe_search_points,
            "relax_layers": tb.gsfe_relax_layers,
            "newton_steps": tb.gsfe_newton_steps,
        }
        if archived != expected:
            raise ValueError(
                "archive GSFE numerical convention does not match this run: "
                f"archive={archived!r}, requested={expected!r}")

    # per-column target value, relative sigma, and kind (bulk/surf/vfe)
    tval = np.empty(P, dtype=np.float64)
    tsig = np.empty(P, dtype=np.float64)
    kind = np.empty(P, dtype=object)
    for j, c in enumerate(cols):
        if c == "VFE":
            tval[j] = float(tb.vfe.value); tsig[j] = SIGMA_VFE; kind[j] = "vfe"
        elif c in structural_by_key:
            target = structural_by_key[c]
            tval[j] = target.value
            tsig[j] = target.sigma_abs
            kind[j] = "structural"
        elif c in gsfe_by_key:
            target = gsfe_by_key[c]
            tval[j] = target.value
            tsig[j] = target.sigma_abs
            kind[j] = "gsfe"
        elif c in fault_fit_by_key:
            target, scale = fault_fit_by_key[c]
            tval[j] = target.value; tsig[j] = scale; kind[j] = "fault_fit"
        elif c in GSFE_ARCHIVE_DIAGNOSTICS:
            tval[j] = 0.0; tsig[j] = 1.0
            kind[j] = "report"
        elif c in ZFS_ARCHIVE_DIAGNOSTICS:
            # Integrity is an invariant, not a bulk fitting target. Apply the
            # stored validity predicate below, after ordinary loss assembly.
            tval[j] = 0.0; tsig[j] = 1.0; kind[j] = "report"
        elif c in GSFE_ARCHIVE_PREDICTIONS:
            # A GSFE-bearing archive remains replayable under the explicit
            # legacy escape hatch. Stored fault predictions become report-only
            # rather than falling through to the bulk-target dispatcher.
            tval[j] = 0.0; tsig[j] = 1.0; kind[j] = "report"
        elif c == "phase_margin":
            tval[j] = PHASE_MARGIN_MIN_EV
            tsig[j] = PHASE_MARGIN_SIGMA_EV
            kind[j] = "phase" if tb.phase_guard else "report"
        elif c.startswith("phase_") or c == "gamma_isf_annni":
            # Structural energies and the ANNNI diagnostic are archived for
            # provenance/reporting. Only the native-phase margin is a guard.
            tval[j] = 0.0; tsig[j] = 1.0; kind[j] = "report"
        elif c in _SURF_FACET_SET:
            tval[j] = float(tb.surf[c].value); tsig[j] = _sigma_surf(c)
            kind[j] = "surf" if c in tb.objective_surf_facets else "surf_report"
        elif c == "bulk_modulus" and tb.is_cubic:
            # cubic B is DERIVED (=(C11+2*C12)/3), reported-only -> NOT scored here.
            tval[j] = float(tb.bulk[c].value); tsig[j] = sigma_for(c, tb.metal); kind[j] = "report"
        else:
            tval[j] = float(tb.bulk[c].value); tsig[j] = sigma_for(c, tb.metal); kind[j] = "bulk"
    bulk_j = np.where(kind == "bulk")[0]
    surf_j = np.where(kind == "surf")[0]
    vfe_j = np.where(kind == "vfe")[0]
    phase_j = np.where(kind == "phase")[0]
    structural_j = np.where(kind == "structural")[0]
    gsfe_j = np.where(kind == "gsfe")[0]
    fault_fit_j = np.where(kind == "fault_fit")[0]
    denom = tsig * np.abs(tval)
    denom[structural_j] = tsig[structural_j]  # structural sigmas are absolute
    denom[gsfe_j] = tsig[gsfe_j]              # GSFE sigmas are absolute
    denom[fault_fit_j] = tsig[fault_fit_j]    # explicitly policy-weighted
    # Cauchy pressure P = C12 - C44 (cubic only), scored from the archived C12/C44
    # columns with the SAME absolute sigma as the emulator path (tb.cauchy_sigma_abs).
    c12_col = cols.index("C12") if "C12" in cols else None
    c44_col = cols.index("C44") if "C44" in cols else None
    score_cauchy = (tb.score_cauchy and c12_col is not None and c44_col is not None)

    preds_mm = np.memmap(os.path.join(archive_dir, "archive_preds.f32"),
                         dtype="<f4", mode="r", shape=(n, P))
    best_loss = np.full(topk, np.inf, dtype=np.float64)
    best_idx = np.full(topk, -1, dtype=np.int64)
    for a in range(0, n, chunk_rows):
        b = min(a + chunk_rows, n)
        blk = np.asarray(preds_mm[a:b], dtype=np.float64)     # (m, P)
        loss = np.zeros(blk.shape[0], dtype=np.float64)
        if bulk_j.size:
            bb = blk[:, bulk_j]
            r = (bb - tval[bulk_j]) / denom[bulk_j]
            loss += np.where(np.isfinite(bb), r * r, 0.0).sum(axis=1)
            loss[~np.isfinite(bb).all(axis=1)] = np.inf       # bulk_valid gate
        # cubic Born mechanical-stability gate (mirror of evaluate()): reject
        # finite-but-unstable basins so they cannot be re-selected from the archive.
        if tb.is_cubic and (c11_col := (cols.index("C11") if "C11" in cols else None)) \
                is not None and c12_col is not None and c44_col is not None:
            c11 = blk[:, c11_col]; c12 = blk[:, c12_col]; c44 = blk[:, c44_col]
            born_bad = ~(((c11 - c12) > BORN_EPS)
                         & ((c11 + 2.0 * c12) > BORN_EPS)
                         & (c44 > BORN_EPS))
            loss[born_bad] = np.inf
        if surf_j.size:
            sb = blk[:, surf_j]
            r = (sb - tval[surf_j]) / denom[surf_j]
            loss += np.where(np.isfinite(sb), r * r, 0.0).sum(axis=1)  # NaN facet -> 0
        if tb.family == "ZFS":
            valid_zfs = blk[:, cols.index("zfs_embedding_valid")]
            loss[~(np.isfinite(valid_zfs) & (valid_zfs > 0.5))] = np.inf
        if vfe_j.size:
            vb = blk[:, vfe_j[0]]
            good = np.isfinite(vb) & (vb > 0.0) & (vb < VFE_MAX_EV)
            r = (vb - tval[vfe_j[0]]) / denom[vfe_j[0]]
            loss += np.where(good, r * r, VFE_PENALTY)
        if phase_j.size:
            pm = blk[:, phase_j[0]]
            numeric = blk[:, cols.index("phase_numerical_valid")]
            good = np.isfinite(pm) & np.isfinite(numeric) & (numeric > 0.5)
            violation = np.maximum(PHASE_MARGIN_MIN_EV - pm, 0.0)
            loss += np.where(good,
                             (violation / PHASE_MARGIN_SIGMA_EV) ** 2,
                             PHASE_INVALID_PENALTY)
        if structural_j.size:
            st = blk[:, structural_j]
            r = (st - tval[structural_j]) / denom[structural_j]
            numeric = blk[:, cols.index("phase_numerical_valid")]
            good = np.isfinite(st) & (np.isfinite(numeric) & (numeric > 0.5))[:, None]
            loss += np.where(
                good, r * r, PHASE_INVALID_PENALTY).sum(axis=1)
        if gsfe_j.size:
            gt = blk[:, gsfe_j]
            z = (gt - tval[gsfe_j]) / denom[gsfe_j]
            hinge = np.maximum(np.abs(z) - tb.gsfe_guard_sigma, 0.0)
            loss += np.where(np.isfinite(gt), hinge * hinge, 0.0).sum(axis=1)
        if fault_fit_j.size:
            gt = blk[:, fault_fit_j]
            z = (gt - tval[fault_fit_j]) / denom[fault_fit_j]
            loss += np.where(np.isfinite(gt), z*z, 0.0).sum(axis=1)
        if tb.gsfe_active:
            flag = blk[:, cols.index("_gsfe_numerical_valid")]
            force = blk[:, cols.index("gsfe_normal_force_residual")]
            numerical = np.isfinite(flag) & (flag == 1)
            # Match the stored f32 rounding of the force cutoff; the boolean
            # flag was computed in f64 and is the authoritative curve check.
            numerical &= (np.isfinite(force) & (force >= 0)
                          & (force <= float(np.float32(GO.NORMAL_FORCE_TOL_EV_A))))
            for key in required_gsfe:
                numerical &= np.isfinite(blk[:, cols.index(key)])
            loss[~numerical] = np.inf
        if score_cauchy:
            Pc = blk[:, c12_col] - blk[:, c44_col]
            finP = np.isfinite(Pc)
            rc = (Pc - tb.cauchy_target) / tb.cauchy_sigma_abs
            loss += np.where(finP, rc * rc, 0.0)   # rejected rows already +inf via bulk gate
        cat_loss = np.concatenate([best_loss, loss])
        cat_idx = np.concatenate([best_idx, np.arange(a, b, dtype=np.int64)])
        keep = np.argpartition(cat_loss, topk - 1)[:topk]     # smallest topk (unsorted)
        best_loss = cat_loss[keep]; best_idx = cat_idx[keep]
    order = np.argsort(best_loss)
    best_loss = best_loss[order]; best_idx = best_idx[order]  # ascending loss

    params_mm = np.memmap(os.path.join(archive_dir, "archive_params.f64"),
                          dtype="<f8", mode="r", shape=(n, d))
    srt = np.argsort(best_idx)                                # sorted read = sequential mmap access
    gathered = np.asarray(params_mm[best_idx[srt]], dtype=np.float64)
    inv = np.empty_like(srt); inv[srt] = np.arange(len(best_idx))
    params_sel = gathered[inv]                                # realign to ascending loss
    n_finite = int(np.isfinite(best_loss).sum())
    print(f"[archive-select] {archive_dir}: rescored {n:,} samples under "
          f"sigmas(surf={SIGMA_SURFACE:.3f}, vfe={SIGMA_VFE:.3f}); kept top-{topk} "
          f"({n_finite:,} finite); best re-score loss={best_loss[0]:.6g}", flush=True)
    topk_v = torch.as_tensor(params_sel, dtype=torch.get_default_dtype(), device=dev)
    topk_loss = torch.as_tensor(best_loss, dtype=torch.get_default_dtype(), device=dev)
    return topk_v, topk_loss, n, completed


def sobol_search(inst, family: str, metal: str, box: BoxSpec, tb: TargetBundle,
                 surface_method: str, reduced: bool,
                 n_samples: int, batch: int, topk: int, seed: int,
                 device,
                 max_seconds: Optional[float] = None,
                 ckpt_path: Optional[str] = None,
                 ckpt_every_sec: float = 120.0,
                 archive: Optional["_ArchiveWriter"] = None,
                 ) -> Tuple[torch.Tensor, torch.Tensor, int, bool]:
    """Return (topk_params (K,d), topk_loss (K,), n_evaluated, completed_all).

    Wall-aware: if ``max_seconds`` is set, the loop stops GRACEFULLY once the
    Sobol phase has spent its wall budget, returning the best-so-far top-K (the
    caller reserves separate time for Adam polish + writing outputs, so this
    early stop is the primary defense against a walltime SIGKILL). ``ckpt_path``
    (if set) receives an atomic checkpoint of the running heap every
    ``ckpt_every_sec`` seconds as a belt-and-suspenders fallback."""
    global _SOBOL_SEARCH_STATS
    _SOBOL_SEARCH_STATS = {}
    eng = torch.quasirandom.SobolEngine(dimension=box.d, scramble=True, seed=seed)
    best_v = torch.full((topk, box.d), float("nan"), device=device)
    best_loss = torch.full((topk,), float("inf"), device=device)

    t_start = time.perf_counter()
    last_ckpt = t_start
    n_done = 0
    n_exception_chunks = 0
    n_exception_events = 0
    n_exception_birds = 0
    n_score_nonfinite = 0
    n_constraint_bad = 0
    n_hard_rejected = 0
    n_phase_numerical_bad = 0
    n_phase_soft_miss = 0
    n_phase_soft_pass = 0
    n_gsfe_numerical_bad = 0
    n_gsfe_soft_miss = 0
    n_gsfe_soft_pass = 0
    completed = True
    while n_done < n_samples:
        b = min(batch, n_samples - n_done)
        u = eng.draw(b).to(device=device, dtype=torch.float64)
        v = box.scale(u)                                  # box + Xdens:=beta
        dpreds = None                                     # only populated when archiving
        def _score(sub_v):
            if archive is not None or tb.gsfe_active:
                return score_and_preds(
                    sub_v, inst, family, tb, surface_method, reduced)
            return (strict_score(
                sub_v, inst, family, tb, surface_method, reduced), None)

        # First try the requested throughput batch. On a numerical exception,
        # recursively isolate only the offending row(s); do not discard every
        # healthy peer merely because it shared a batch with one bad Hessian.
        recovery_cols = None
        if archive is not None:
            recovery_cols = list(archive.cols)
            # Internal boolean is not persisted as a physical prediction, but
            # retaining it across exception bisection gives exact GSFE
            # numerical accounting for the reconstructed batch.
            recovery_cols.append("_gsfe_numerical_valid")
        elif tb.gsfe_active:
            recovery_cols = list(GSFE_ARCHIVE_PREDICTIONS + GSFE_ARCHIVE_DIAGNOSTICS)
        loss, dpreds, _events, _rejected = _score_with_bisection(
            v, _score, recovery_cols)
        if _events:
            n_exception_chunks += 1
            n_exception_events += _events
            n_exception_birds += _rejected
            if n_exception_chunks <= 5 or n_exception_chunks % 100 == 0:
                et, em = _score_with_bisection.last_leaf_error
                print(
                    f"[sobol_search] recovered failed batch "
                    f"({n_exception_chunks} initial batches total) at "
                    f"n_done={n_done}: {_rejected}/{b} irreducible row(s) "
                    f"rejected after bisection; last={et}: {em[:100]}",
                    flush=True)
        score_finite = torch.isfinite(loss)
        n_score_nonfinite += int((~score_finite).sum().item())
        # These are search-time diagnostics, not hard phase rejections. Count
        # only rows that survived the pre-existing score/bulk gate, and retain
        # float64 tensors before the archive's float32 cast.
        if (tb.phase_guard and dpreds is not None
                and all(k in dpreds for k in (
                    "phase_E_bcc", "phase_E_fcc", "phase_E_hcp",
                    "phase_margin"))):
            phase_finite = score_finite.clone()
            for key in ("phase_E_bcc", "phase_E_fcc", "phase_E_hcp",
                        "phase_margin"):
                phase_finite &= torch.isfinite(dpreds[key])
            numerical = dpreds.get("phase_numerical_valid")
            if torch.is_tensor(numerical):
                phase_finite &= torch.isfinite(numerical) & (numerical > 0.5)
            else:
                phase_finite &= False
            n_phase_numerical_bad += int(
                (score_finite & ~phase_finite).sum().item())
            miss = phase_finite & (dpreds["phase_margin"] < PHASE_MARGIN_MIN_EV)
            n_phase_soft_miss += int(miss.sum().item())
            n_phase_soft_pass += int(
                (phase_finite & ~miss).sum().item())
        if tb.gsfe_active and dpreds is not None:
            numerical = torch.ones_like(score_finite)
            solver_valid = dpreds.get("_gsfe_numerical_valid")
            if torch.is_tensor(solver_valid) and solver_valid.shape == loss.shape:
                # A bisection-reconstructed failed leaf is padded with NaN;
                # finite-and-positive handles native bool and padded float
                # diagnostics without treating NaN->bool as true.
                numerical &= (torch.isfinite(solver_valid)
                              & (solver_valid == 1))
            else:
                numerical &= False
            force = dpreds.get("gsfe_normal_force_residual")
            if torch.is_tensor(force) and force.shape == loss.shape:
                numerical &= (torch.isfinite(force)
                              & (force >= 0)
                              & (force <= GO.NORMAL_FORCE_TOL_EV_A))
            else:
                numerical &= False
            within = numerical.clone()
            for target in tb.gsfe_scored_targets:
                pred = dpreds.get(target.prediction_key)
                if not torch.is_tensor(pred) or pred.shape != loss.shape:
                    numerical &= False
                    within &= False
                    continue
                finite = torch.isfinite(pred)
                numerical &= finite
                if target in tb.gsfe_guard_targets:
                    within &= (finite & (((pred - target.value)
                                          / target.sigma_abs).abs()
                                         <= tb.gsfe_guard_sigma))
            within &= numerical
            n_gsfe_numerical_bad += int((~numerical).sum().item())
            if tb.gsfe_guard:
                n_gsfe_soft_miss += int((numerical & ~within).sum().item())
                n_gsfe_soft_pass += int(within.sum().item())
        # hard-constraint rejection (ZFS rs<r0_cut) -> exclude from selection
        vmask = box.valid_mask(v)
        n_constraint_bad += int((~vmask).sum().item())
        loss = torch.where(vmask, loss, torch.full_like(loss, REJECT_LOSS))
        n_hard_rejected += int((~torch.isfinite(loss)).sum().item())

        # full-sweep archive (params + raw preds + loss for THIS chunk). Written
        # BEFORE the heap update so every evaluated sample is captured, not just
        # the retained top-K. Rejected chunks pass dpreds=None -> NaN preds row.
        if archive is not None:
            archive.write(v, dpreds, loss)

        cat_loss = torch.cat([best_loss, loss])
        cat_v = torch.cat([best_v, v], dim=0)
        order = torch.argsort(cat_loss)[:topk]
        best_loss = cat_loss[order].clone()
        best_v = cat_v[order].clone()
        n_done += b

        # Host-RAM hygiene. The wide (+/-50%) box makes the surface forward a
        # large HOST allocator (a 4-chunk local run OOM'd a 64G box), and ZFS's
        # frequent caught exceptions (rs<r0_cut / unphysical draws) leave cyclic
        # garbage (traceback -> frame -> tensor) that only gc.collect() reclaims.
        # Over a ~40k-chunk sweep this climbed to 251 GiB and SLURM-OOM-killed
        # ZFS Ni fcc (job 6645281_10, MaxRSS 251G > 240G) while lighter bcc-ZFS
        # survived. Drop this chunk's refs and periodically force a collection +
        # CUDA cache release so RSS stays flat. With explicit GSFE, failed
        # Hessians are common enough that 256 chunks still exceeded a 32-GiB
        # T4 host allocation (job 587835_2); collect every 64 chunks.
        del u, v, loss, dpreds, cat_loss, cat_v, order
        if (n_done // batch) % 64 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        now = time.perf_counter()
        if ckpt_path is not None and (now - last_ckpt) >= ckpt_every_sec:
            _atomic_ckpt(ckpt_path, best_v, best_loss, n_done, box.names, False)
            if archive is not None:
                archive.tick(completed=False)
            last_ckpt = now
        if max_seconds is not None and (now - t_start) >= max_seconds:
            completed = (n_done >= n_samples)
            break

    if ckpt_path is not None:
        _atomic_ckpt(ckpt_path, best_v, best_loss, n_done, box.names, completed)
    if archive is not None:
        archive.tick(completed=completed)
    if n_exception_chunks:
        print(
            f"[sobol_search] recovered {n_exception_chunks} failed initial "
            f"batch(es) via recursive bisection ({n_exception_events} caught "
            f"exceptions); rejected {n_exception_birds} irreducible individual "
            f"row(s), healthy batch peers retained.", flush=True)
    _SOBOL_SEARCH_STATS = {
        "n_rows": int(n_done),
        "n_hard_rejected_total": int(n_hard_rejected),
        "n_score_nonfinite_before_parameter_constraints": int(n_score_nonfinite),
        "n_parameter_constraint_bad": int(n_constraint_bad),
        "n_exception_initial_batches": int(n_exception_chunks),
        "n_exception_events_during_bisection": int(n_exception_events),
        "n_exception_rows_rejected": int(n_exception_birds),
        "n_phase_search_numerical_bad_among_score_finite": int(n_phase_numerical_bad),
        "n_phase_search_soft_miss_among_score_finite": int(n_phase_soft_miss),
        "n_phase_search_soft_pass_among_score_finite": int(n_phase_soft_pass),
        "n_gsfe_search_numerical_rejected": int(n_gsfe_numerical_bad),
        "n_gsfe_search_soft_band_miss_among_numerical_valid": int(n_gsfe_soft_miss),
        "n_gsfe_search_soft_band_pass_among_numerical_valid": int(n_gsfe_soft_pass),
    }
    return best_v, best_loss, n_done, completed


# ---------------------------------------------------------------------------
# Adam polish (best-K), in normalized [0,1]^d space for scale robustness
# ---------------------------------------------------------------------------
_ADAM_SCHEDULE_STATS: List[Dict[str, float]] = []


def _adam_polish_chunk(cv: torch.Tensor, cl: torch.Tensor,
                       inst, family: str, box: BoxSpec, tb: TargetBundle,
                       surface_method: str, reduced: bool,
                       adam_steps: int, lr: float,
                       lr_schedule: str = "constant", lr_min: float = 1.0e-5,
                       lr_factor: float = 0.5, lr_patience: int = 100,
                       deadline: Optional[float] = None,
                       ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Adam-polish ONE chunk of birds; keep the better of (Sobol, polished)."""
    # optimize u = (v - lo)/(hi - lo); Adam's per-param step ~= lr is then a
    # uniform fraction of every box edge regardless of raw param scale.
    u = box.to_u(cv).detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=lr)
    scheduler = None
    if lr_schedule == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=lr_factor, patience=lr_patience,
            threshold=1.0e-5, threshold_mode="rel", min_lr=lr_min)
    elif lr_schedule != "constant":
        raise ValueError(f"unknown Adam LR schedule {lr_schedule!r}")
    reductions = 0
    last_lr = float(opt.param_groups[0]["lr"])
    steps_completed = 0
    for step_idx in range(adam_steps):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        opt.zero_grad(set_to_none=True)
        v = box.scale(u)                                  # in-graph, Xdens:=beta
        loss_vec, _bulk_valid, _vfe_good, _preds = evaluate(
            v, inst, family, tb, surface_method, reduced)
        # out-of-box quadratic penalty (memory polish_cube_lesson: clamp AND penalize)
        below = torch.clamp(0.0 - u, min=0.0)
        above = torch.clamp(u - 1.0, min=0.0)
        pen = (below * below + above * above).sum(dim=1)
        total = (loss_vec + BOX_PENALTY_W * pen).sum()
        if scheduler is not None:
            monitor = float(torch.nan_to_num(
                loss_vec.detach(), nan=1.0e30, posinf=1.0e30,
                neginf=1.0e30).sum().item())
        total.backward()
        if u.grad is not None:                            # neutralize any NaN from bad birds
            u.grad = torch.nan_to_num(u.grad, nan=0.0, posinf=0.0, neginf=0.0)
        opt.step()
        with torch.no_grad():
            v_proj = box.project(box.scale(u))            # hard clamp + ZFS constraints
            u.data = box.to_u(v_proj)
        if scheduler is not None:
            scheduler.step(monitor)
            current_lr = float(opt.param_groups[0]["lr"])
            if current_lr < last_lr:
                reductions += 1
                print(f"[adam_lr] plateau reduction at step {step_idx + 1}: "
                      f"{last_lr:.6g} -> {current_lr:.6g}", flush=True)
                last_lr = current_lr
        # Release the previous step's forward tensors before allocating the
        # next graph (or the much larger fine-grid final evaluations).
        del v, loss_vec, _bulk_valid, _vfe_good, _preds
        del below, above, pen, total, v_proj
        steps_completed += 1

    with torch.no_grad():
        polished_v = box.project(box.scale(u.detach()))
    if tb.gsfe_active or tb.phase_guard or family == "ZFS":
        # Adam follows differentiable soft guards, but the per-bird choice must
        # never discard a physics-valid original for a lower-soft-loss polished
        # bird that the final hard gate will reject. Compare both members under
        # the same hard predicates used for promotion. This adds only 2*K final
        # evaluations, never N_sobol evaluations.
        original_loss = strict_score(
            cv, inst, family, tb, surface_method, reduced,
            enforce_phase=tb.phase_guard, enforce_gsfe=tb.gsfe_guard,
            gsfe_points_override=(tb.gsfe_final_points
                                  if tb.gsfe_active else None))
        polished_loss = strict_score(
            polished_v, inst, family, tb, surface_method, reduced,
            enforce_phase=tb.phase_guard, enforce_gsfe=tb.gsfe_guard,
            gsfe_points_override=(tb.gsfe_final_points
                                  if tb.gsfe_active else None))
    else:
        original_loss = cl
        polished_loss = strict_score(
            polished_v, inst, family, tb, surface_method, reduced)

    take_polish = polished_loss < original_loss
    out_loss = torch.where(take_polish, polished_loss, original_loss)
    out_v = torch.where(take_polish.unsqueeze(1), polished_v, cv)
    _ADAM_SCHEDULE_STATS.append({
        "initial_lr": float(lr),
        "final_lr": float(opt.param_groups[0]["lr"]),
        "reductions": float(reductions),
        "steps": float(steps_completed),
    })
    return out_v, out_loss


def _adam_polish_chunk_safe(cv: torch.Tensor, cl: torch.Tensor,
                            inst, family: str, box: BoxSpec, tb: TargetBundle,
                            surface_method: str, reduced: bool,
                            adam_steps: int, lr: float,
                            lr_schedule: str = "constant", lr_min: float = 1.0e-5,
                            lr_factor: float = 0.5, lr_patience: int = 100,
                            deadline: Optional[float] = None,
                            ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Adam-polish a chunk, SUBDIVIDING on CUDA OOM instead of crashing.

    The Sobol loop catches per-chunk OOM (unphysical draws / rare spikes) and
    penalises, but the polish pass did NOT -- so the wide (+/-50%) box, whose
    top-K survivors can reach large cutoff/lattice, crashed the whole run in
    ``_adam_polish_chunk`` (job 6642622 ZFS Cr, driver.py:869: an uncaught
    ``torch.cuda.OutOfMemoryError`` after a ~3.5h sweep, no summary written).
    Here an OOM releases its exception traceback BEFORE recursion on halves;
    retrying inside the except block retains the failed graph and can exhaust
    the device even when allocating/concatenating a singleton. A lone bird
    that still OOMs is kept UN-polished (its Sobol loss stands) rather than
    killing the job; final ranking still re-evaluates its actual predicates.
    The no-OOM path is unchanged. Splitting can affect floating-point behavior
    and chunk-level plateau scheduling, so no bitwise equivalence is claimed."""
    try:
        kwargs = {} if deadline is None else {"deadline": deadline}
        return _adam_polish_chunk(cv, cl, inst, family, box, tb,
                                  surface_method, reduced, adam_steps, lr,
                                  lr_schedule, lr_min, lr_factor, lr_patience, **kwargs)
    except Exception as exc:
        if "out of memory" not in str(exc).lower():
            raise
        pass  # Leave the handler so Python clears exc and its retained frames.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    n = cv.shape[0]
    if n <= 1:
        print("[adam_polish] single-bird OOM -> kept un-polished "
              "(requires final re-evaluation)", flush=True)
        return cv, cl
    mid = n // 2
    av, al = _adam_polish_chunk_safe(cv[:mid], cl[:mid], inst, family, box,
                                     tb, surface_method, reduced,
                                     adam_steps, lr, lr_schedule, lr_min,
                                     lr_factor, lr_patience, deadline)
    bv, bl = _adam_polish_chunk_safe(cv[mid:], cl[mid:], inst, family, box,
                                     tb, surface_method, reduced,
                                     adam_steps, lr, lr_schedule, lr_min,
                                     lr_factor, lr_patience, deadline)
    return torch.cat([av, bv], dim=0), torch.cat([al, bl], dim=0)


def adam_polish(topk_v: torch.Tensor, topk_loss: torch.Tensor,
                inst, family: str, box: BoxSpec, tb: TargetBundle,
                surface_method: str, reduced: bool,
                adam_steps: int, lr: float, batch: Optional[int] = None,
                lr_schedule: str = "constant", lr_min: float = 1.0e-5,
                lr_factor: float = 0.5, lr_patience: int = 100,
                ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Polish, keep the better of (Sobol bird, polished bird). Returns kept
    (params (K,d), loss (K,)) sorted ascending by loss.

    When K exceeds ``batch`` (the case for the >=5k-distinct-Adam campaign,
    topk 10000), the top-K is polished in CHUNKS of ``batch`` birds. Under Adam
    each bird's gradient and moments are independent for a fixed LR schedule,
    subject to calculator floating-point/batch behavior. Chunking bounds peak
    memory. Plateau schedules monitor each chunk's summed loss, so their LR
    histories CAN change with chunk composition; do not claim batch-invariant
    optimization in that mode. Historical memory probes must be repeated after
    calculator/geometry changes."""
    global _ADAM_SCHEDULE_STATS
    _ADAM_SCHEDULE_STATS = []
    if adam_steps <= 0:
        v = topk_v
        loss = topk_loss
    else:
        K = topk_v.shape[0]
        step = K if (batch is None or batch >= K) else int(batch)
        parts_v, parts_loss = [], []
        for a in range(0, K, step):
            cv = topk_v[a:a + step]
            cl = topk_loss[a:a + step]
            ov, ol = _adam_polish_chunk_safe(
                cv, cl, inst, family, box, tb, surface_method, reduced,
                adam_steps, lr, lr_schedule, lr_min, lr_factor, lr_patience)
            parts_v.append(ov)
            parts_loss.append(ol)
        v = torch.cat(parts_v, dim=0)
        loss = torch.cat(parts_loss, dim=0)

    order = torch.argsort(loss)
    return v[order].clone(), loss[order].clone()


# ---------------------------------------------------------------------------
# Output builders
# ---------------------------------------------------------------------------
def _final_score_and_preds(v, inst, family, tb, surface_method, reduced, batch=None):
    """Evaluate final ranking and output together, without retaining any graph.

    This is evaluation-local reuse, NOT a memo of potential values. Every call
    recomputes all properties and the independent GSFE refinement checks.
    Per-row predictions are subsequently sorted with their exact scored
    parameters. VFE's batch-scalar force diagnostic is the worst over all
    evaluated chunks, not an arbitrary chunk selected by the sorting order.
    """
    K = len(v)
    step = K if batch is None else min(K, max(1, int(batch)))
    override = tb.gsfe_final_points if tb.gsfe_active else None
    losses, acc, scalar_last, nontensor = [], {}, {}, {}
    for start in range(0, K, step):
        with torch.enable_grad():
            loss, bv, vg, preds = evaluate(
                v[start:start + step], inst, family, tb, surface_method, reduced,
                gsfe_points_override=override)
        losses.append(_strict_loss(loss, bv, preds, tb, tb.phase_guard,
                                   tb.gsfe_guard, override))
        val = None
        for key, val in preds.items():
            if not torch.is_tensor(val):
                nontensor[key] = val
            elif val.ndim == 0:
                d = val.detach()
                scalar_last[key] = (torch.maximum(scalar_last[key], d)
                                    if key == "_vfe_max_force" and key in scalar_last
                                    else d)
            else:
                acc.setdefault(key, []).append(val.detach())
        del loss, bv, vg, preds, val
        if v.is_cuda:
            torch.cuda.empty_cache()
    result = {k: torch.cat(parts, dim=0) for k, parts in acc.items()}
    result.update(scalar_last)
    result.update(nontensor)
    return torch.cat(losses), result


def _preds_for(v: torch.Tensor, inst, family: str, tb: TargetBundle,
               surface_method: str, reduced: bool,
               batch: Optional[int] = None) -> Dict[str, torch.Tensor]:
    # grad enabled (emulators need it internally); detach the outputs.
    # Chunked over `batch` so recomputing preds for a 10000-bird kept set does
    # not OOM (the fcc `newton` path is the same memory hog as the Sobol/Adam
    # passes). Per-bird preds are concatenated; the lone batch-scalar diagnostic
    # (`_vfe_max_force`) keeps the last chunk's value.
    K = v.shape[0]
    step = K if (batch is None or batch >= K) else int(batch)
    if step >= K:
        with torch.enable_grad():
            _loss, _bv, _vg, preds = evaluate(
                v, inst, family, tb, surface_method, reduced,
                gsfe_points_override=(tb.gsfe_final_points
                                      if tb.gsfe_property_enabled else None))
        return {k: (val.detach() if torch.is_tensor(val) else val) for k, val in preds.items()}

    acc: Dict[str, list] = {}
    scalar_last: Dict[str, torch.Tensor] = {}
    nontensor: Dict[str, object] = {}
    for a in range(0, K, step):
        with torch.enable_grad():
            _loss, _bv, _vg, preds = evaluate(
                v[a:a + step], inst, family, tb, surface_method, reduced,
                gsfe_points_override=(tb.gsfe_final_points
                                      if tb.gsfe_property_enabled else None))
        for key, val in preds.items():
            if not torch.is_tensor(val):
                nontensor[key] = val
                continue
            d = val.detach()
            if d.dim() == 0:                    # batch-scalar diagnostic (_vfe_max_force)
                scalar_last[key] = d
            else:
                acc.setdefault(key, []).append(d)
        # Drop THIS chunk's retained autograd graph BEFORE the next chunk's
        # forward runs. evaluate() runs under enable_grad and there is no
        # backward() here to free the graph (unlike adam_polish), so without
        # this the next iteration's evaluate() on line ~537 executes while the
        # previous `preds` graph is still referenced -> TWO full graphs alive at
        # once -> ~2x peak memory, which OOMs the 80GB A100 on the heavy fcc
        # `newton` surface-relax path (job 6426189 killed all 8 fcc Zhou here).
        # Deleting the references (and emptying the CUDA cache) makes the
        # per-chunk peak match adam_polish's single-graph peak, which fits.
        del _loss, _bv, _vg, preds
        if v.is_cuda:
            torch.cuda.empty_cache()
    out: Dict[str, torch.Tensor] = {k: torch.cat(parts, dim=0) for k, parts in acc.items()}
    out.update(scalar_last)
    out.update(nontensor)
    return out


def run(family: str, metal: str, n_samples: int, batch: int, topk: int,
        seed: int, adam_steps: int, out_root: str, lr: float = 0.02,
        adam_lr_schedule: str = "constant", adam_min_lr: float = 1.0e-5,
        adam_lr_factor: float = 0.5, adam_lr_patience: int = 100,
        device: Optional[str] = None,
        max_seconds: Optional[float] = None,
        sobol_reserve_sec: float = 1800.0,
        from_ckpt: bool = False,
        ckpt_root: Optional[str] = None,
        from_archive: bool = False,
        archive_root: Optional[str] = None,
        archive: bool = False,
        archive_max_gb: Optional[float] = None,
        adam_batch: Optional[int] = None,
        seed_params: Optional[str] = None,
        seed_params_n: int = 10_000,
        box_from: Optional[str] = None,
        targets_from: Optional[str] = None,
        objective_exclude_surfaces: Optional[List[str]] = None,
        phase_guard: bool = True,
        structural_targets: bool = True,
        gsfe_guard: bool = True,
        allow_report_only_gsfe: bool = False,
        fault_fit: bool = False,
        fault_fit_sigma_floor: float = 0.10,
        gsfe_guard_sigma: float = GO.DEFAULT_GUARD_SIGMA,
        gsfe_search_points: int = 5,
        gsfe_final_points: int = 17,
        gsfe_relax_layers: int = 12,
        gsfe_newton_steps: int = 10,
        gsfe_properties: str = "auto",
        gsfe_final_relax_layers: Optional[int] = None,
        gsfe_check_convergence: bool = True,
        gsfe_convergence_layers: Optional[int] = None,
        gsfe_convergence_atol: float = 1.0,
        gsfe_convergence_rtol: float = 0.01) -> str:
    global _SOBOL_SEARCH_STATS
    _SOBOL_SEARCH_STATS = {}
    if adam_lr_schedule not in {"constant", "plateau"}:
        raise ValueError(f"unknown Adam LR schedule {adam_lr_schedule!r}")
    if adam_steps < 0 or lr <= 0.0 or not (0.0 < adam_min_lr <= lr):
        raise ValueError("Adam requires steps>=0, lr>0, and 0<min_lr<=lr")
    if not (0.0 < adam_lr_factor < 1.0) or adam_lr_patience < 1:
        raise ValueError("adaptive Adam requires 0<lr_factor<1 and lr_patience>=1")
    if adam_batch is not None and adam_batch < 1:
        raise ValueError("adam_batch must be >=1 when provided")
    if family not in BOXES_MOD.FAMILY_PARAM_NAMES:
        raise ValueError(f"unknown family {family!r}")
    if metal not in BOXES_MOD.FAMILY_METALS[family]:
        raise ValueError(f"{metal!r} not a {family} metal ({BOXES_MOD.FAMILY_METALS[family]})")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)

    structure = "fcc" if family == "DawBaskes" else STRUCTURE[metal]
    reduced = structure in ("bcc", "fcc")              # hcp -> full path
    surface_method = SURFACE_METHOD[family]

    # Search domain: today's boxes.py by default, or the exact box of the run
    # being superseded (see BoxSpec.__doc__ for why that is not the same thing).
    box_json = None
    if box_from:
        bp = os.path.join(box_from, "config.json") if os.path.isdir(box_from) else box_from
        if not os.path.exists(bp):
            raise FileNotFoundError(f"--box-from: no such file {bp}")
        _bc = json.load(open(bp))
        if _bc.get("family") != family or _bc.get("metal") != metal:
            raise ValueError(f"--box-from: {bp} is {_bc.get('family')}/{_bc.get('metal')}, "
                             f"not {family}/{metal}")
        box_json = _bc["box"]
    box = BoxSpec(family, metal, dev, box_json=box_json)
    if box_json is not None:
        _w = [float((box.upper[i] - box.center[i]) / abs(box.center[i]))
              for i in range(box.d) if float(box.center[i]) != 0.0
              and box.kinds[box.names[i]] == "fractional"]
        print(f"[box] adopted from {bp}: fractional half-width(s) "
              f"{sorted({round(x, 3) for x in _w})}", flush=True)
    # Target values: today's targets.py by default, or the ones the superseded
    # run scored against (see TargetBundle.__doc__). Its sigmas are applied by
    # main() BEFORE this call, since they are module globals read at score time.
    targets_json = None
    if targets_from:
        tp = (os.path.join(targets_from, "config.json")
              if os.path.isdir(targets_from) else targets_from)
        if not os.path.exists(tp):
            raise FileNotFoundError(f"--targets-from: no such file {tp}")
        _tc = json.load(open(tp))
        if _tc.get("family") != family or _tc.get("metal") != metal:
            raise ValueError(f"--targets-from: {tp} is {_tc.get('family')}/"
                             f"{_tc.get('metal')}, not {family}/{metal}")
        targets_json = _tc["targets"]
    tb = TargetBundle(family, metal, targets_json=targets_json,
                      objective_exclude_surfaces=objective_exclude_surfaces,
                      phase_guard=phase_guard,
                      structural_targets=structural_targets,
                      gsfe_guard=gsfe_guard,
                      gsfe_guard_sigma=gsfe_guard_sigma,
                      gsfe_search_points=gsfe_search_points,
                      gsfe_final_points=gsfe_final_points,
                      gsfe_relax_layers=gsfe_relax_layers,
                      gsfe_newton_steps=gsfe_newton_steps,
                      fault_fit=fault_fit,
                      fault_fit_sigma_floor=fault_fit_sigma_floor,
                      gsfe_properties=gsfe_properties,
                      gsfe_final_relax_layers=gsfe_final_relax_layers,
                      gsfe_check_convergence=gsfe_check_convergence,
                      gsfe_convergence_layers=gsfe_convergence_layers,
                      gsfe_convergence_atol=gsfe_convergence_atol,
                      gsfe_convergence_rtol=gsfe_convergence_rtol)
    if gsfe_guard and not tb.gsfe_guard and not allow_report_only_gsfe:
        raise ValueError(
            f"{metal}: no primary-verified protocol-compatible cross-reference "
            "GSFE sigma; fault evidence is report-only. Complete curation, or "
            "explicitly use --allow-report-only-gsfe for a diagnostic run "
            "without a literature sigma guard. No output directory was created.")
    inst = build_emulator(family, metal, structure).to(dev)

    # ---- output dir (created BEFORE search so the Sobol heap can checkpoint) ----
    out_dir = os.path.join(out_root, structure, family, metal)
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "sobol_ckpt.npz")
    # Where --from-ckpt READS the saved top-K heap. Defaults to this run's own
    # out_dir (plain recovery). Set ckpt_root to READ from a PRIOR campaign's
    # out-root while WRITING fresh outputs here -- used to re-polish an existing
    # top-K under a DIFFERENT loss (e.g. reweighted surface/VFE sigmas) without
    # clobbering the reference run.
    ckpt_read_path = (os.path.join(ckpt_root, structure, family, metal, "sobol_ckpt.npz")
                      if ckpt_root is not None else ckpt_path)

    # Wall budget for the Sobol phase: total budget minus a reserve for Adam
    # polish + writing all outputs, so the process finishes GRACEFULLY before
    # SLURM's walltime SIGKILL (memory bayes_short_64runs).
    sobol_budget = None
    if max_seconds is not None:
        sobol_budget = max(60.0, float(max_seconds) - float(sobol_reserve_sec))

    t0 = time.perf_counter()
    if from_ckpt or from_archive:
        # RECOVERY / RESELECT MODE: skip the 22h Sobol phase and obtain the raw
        # top-K birds either (a) --from-ckpt: load the heap ranked under the OLD
        # loss from a prior sobol_ckpt.npz, or (b) --from-archive: RE-SELECT the
        # top-K from the WHOLE explored space by re-scoring the full-sweep archive
        # under the CURRENT (reweighted) sigmas. (b) is the correct path when the
        # reweight changes which basins matter -- the OLD heap can't surface a
        # surface/VFE-favorable basin the old elastics-first loss discarded.
        import numpy as np
        if from_archive:
            arch_read = (os.path.join(archive_root, structure, family, metal)
                         if archive_root is not None else out_dir)
            if not os.path.exists(os.path.join(arch_read, "archive_meta.json")):
                raise FileNotFoundError(
                    f"--from-archive set but no archive_meta.json at {arch_read}")
            topk_v, topk_loss, n_eval, completed_all = select_topk_from_archive(
                arch_read, tb, topk, dev)
        else:
            if not os.path.exists(ckpt_read_path):
                raise FileNotFoundError(f"--from-ckpt set but no checkpoint at {ckpt_read_path}")
            z = np.load(ckpt_read_path)
            topk_v = torch.as_tensor(z["params"], dtype=torch.get_default_dtype(), device=dev)
            topk_loss = torch.as_tensor(z["loss"], dtype=torch.get_default_dtype(), device=dev)
            n_eval = int(z["n_evaluated"][0])
            completed_all = bool(z["completed_all_samples"][0])
            print(f"[recover] loaded {topk_v.shape[0]} top-K birds from {ckpt_read_path} "
                  f"(n_evaluated={n_eval}, completed_all={completed_all})", flush=True)
        # RE-SCORE the loaded top-K under the CURRENT loss (sigmas). The saved
        # `loss` was computed with whatever sigmas the checkpoint run used; if we
        # are re-polishing under DIFFERENT sigmas (reweighted surface/VFE), that
        # stale loss must NOT be trusted -- adam_polish keeps the better of
        # (Sobol bird, polished bird) via `polished_loss < cl`, and both sides of
        # that comparison must use the SAME loss. Re-score in chunks of `batch`
        # (a 10000-bird strict_score in one shot OOMs the same way the polish
        # does). No-op numerically when sigmas are unchanged (plain recovery).
        _step = topk_v.shape[0] if batch is None or batch >= topk_v.shape[0] else int(batch)
        _parts = []
        for _a in range(0, topk_v.shape[0], _step):
            _parts.append(strict_score(topk_v[_a:_a + _step], inst, family, tb,
                                       surface_method, reduced))
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        topk_loss = torch.cat(_parts, dim=0)
        _order = torch.argsort(topk_loss)
        topk_v = topk_v[_order].clone()
        topk_loss = topk_loss[_order].clone()
        print(f"[recover] re-scored top-K under current sigmas "
              f"(surface={SIGMA_SURFACE:.3f}, vfe={SIGMA_VFE:.3f}); "
              f"best re-scored loss={float(topk_loss[0]):.4g}", flush=True)
    else:
        # Full-sweep archive (params + raw preds + loss for EVERY evaluated
        # sample), enabling a FREE future re-score under any sigmas/targets. Only
        # in a fresh sweep (from_ckpt has no sweep to archive). archive_cols is
        # the fixed per-pair set of per-bird prediction keys: the REPORTED bulk
        # props (incl. cubic bulk_modulus so a future reweight can re-derive B or
        # Cauchy for free), the emitted surface facets, then VFE.
        #
        # The facet list is taken from tb.surf_facets for EVERY structure,
        # including hcp. It previously hard-coded [] for hcp on the premise that
        # forward() emits no hcp facet keys; forward() does emit S0001/S10m10 and
        # evaluate() scores them, so that premise dropped the only surface
        # predictions an hcp archive holds and made a later --from-archive
        # reselect for hcp silently surface-blind.
        arch_writer = None
        if archive:
            emitted_facets = list(tb.surf_facets)
            gsfe_cols = list(dict.fromkeys(
                t.prediction_key for t in tb.gsfe_targets))
            archive_cols = list(tb.bulk_report_props) + emitted_facets + (
                ["VFE"] if tb.score_vfe else []) + (
                list(PHASE_ARCHIVE_COLS) if tb.phase_property_enabled else []) + (
                gsfe_cols + list(GSFE_ARCHIVE_DIAGNOSTICS)
                if tb.gsfe_active else []) + (
                list(ZFS_ARCHIVE_DIAGNOSTICS) if family == "ZFS" else [])
            arch_writer = _ArchiveWriter(
                out_dir, archive_cols, list(box.names), box.d, seed, n_samples,
                max_gb=archive_max_gb,
                property_settings=property_calculation_settings(tb))
            print(f"[archive] ON -> {out_dir} (cols={archive_cols}, "
                  f"d={box.d}, ~{(box.d*8 + len(archive_cols)*4 + 8)} B/sample"
                  + (f", cap={archive_max_gb} GB)" if archive_max_gb else ")"),
                  flush=True)
        try:
            topk_v, topk_loss, n_eval, completed_all = sobol_search(
                inst, family, metal, box, tb, surface_method, reduced,
                n_samples, batch, topk, seed, dev,
                max_seconds=sobol_budget, ckpt_path=ckpt_path,
                archive=arch_writer)
        finally:
            if arch_writer is not None:
                arch_writer.close(completed=locals().get("completed_all", False))
                print(f"[archive] closed: {arch_writer.n:,} samples archived "
                      f"({arch_writer.bytes/1e9:.2f} GB)"
                      + (" [CAPPED]" if arch_writer.stopped else ""), flush=True)
    t_sobol = time.perf_counter() - t0

    # ---- warm start: merge known-good parameter sets into the top-K heap ----
    # A fresh sweep under a CHANGED loss (here: relaxed instead of unrelaxed hcp
    # surfaces) explores a different landscape, so it can land in a different
    # basin and finish WORSE than the archived run it supersedes. Injecting the
    # prior run's kept candidates into the heap removes that risk: they are
    # re-scored under the CURRENT loss and compete on equal terms, so the new
    # run's best is by construction no worse than the old best re-scored here.
    # This is a starting-point injection, not a constraint -- Sobol birds that
    # beat the seeds displace them, and the polish treats both identically.
    n_seeded = 0
    if seed_params:
        import numpy as np
        sp = (os.path.join(seed_params, "best.npz")
              if os.path.isdir(seed_params) else seed_params)
        if not os.path.exists(sp):
            raise FileNotFoundError(f"--seed-params: no such file {sp}")
        zs = np.load(sp, allow_pickle=True)
        if "params" not in zs:
            raise KeyError(f"--seed-params: {sp} has no 'params' array "
                           f"(keys: {list(zs.keys())})")
        # Column order is a hard contract: a silently permuted parameter vector
        # would score as a garbage bird rather than fail, so mismatches raise.
        if "param_names" in zs:
            got = [str(x) for x in zs["param_names"]]
            if got != list(box.names):
                raise ValueError(
                    f"--seed-params: param_names in {sp} do not match the "
                    f"{family} box order.\n  file: {got}\n  box : {list(box.names)}")
        sv = torch.as_tensor(np.asarray(zs["params"], dtype=np.float64),
                             dtype=torch.get_default_dtype(), device=dev)
        if sv.dim() != 2 or sv.shape[1] != box.d:
            raise ValueError(f"--seed-params: expected (n,{box.d}) params, got "
                             f"{tuple(sv.shape)}")
        sv = sv[:max(1, min(seed_params_n, sv.shape[0]))]
        # The box may have moved since the seeds were written. Clamp rather than
        # drop, so a seed just outside an edge still contributes its basin, and
        # report the count so a box change is never silent.
        n_out = int(((sv < box.lower) | (sv > box.upper)).any(dim=1).sum().item())
        sv = box.apply_derived(torch.clamp(sv, box.lower, box.upper))
        # Score under the CURRENT loss in chunks -- a 10k-bird strict_score in one
        # shot OOMs exactly as the polish does.
        _step = sv.shape[0] if batch is None or batch >= sv.shape[0] else int(batch)
        _sp = []
        for _a in range(0, sv.shape[0], _step):
            _sp.append(strict_score(sv[_a:_a + _step], inst, family, tb,
                                    surface_method, reduced))
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        sl = torch.cat(_sp, dim=0)
        best_seed = float(sl.min()) if sl.numel() else float("inf")
        best_sobol = float(topk_loss.min()) if topk_loss.numel() else float("inf")
        cat_v = torch.cat([topk_v, sv], dim=0)
        cat_l = torch.cat([topk_loss, sl], dim=0)
        _order = torch.argsort(cat_l)[:topk]
        topk_v = cat_v[_order].clone()
        topk_loss = cat_l[_order].clone()
        # Seeds occupy the tail rows of cat_v, so an index at or past that offset
        # names a surviving seed.
        n_seeded = int((_order >= (cat_v.shape[0] - sv.shape[0])).sum().item())
        print(f"[seed] merged {sv.shape[0]} candidates from {sp} "
              f"({n_out} clamped into the box); best seed loss={best_seed:.6g} vs "
              f"best Sobol loss={best_sobol:.6g}; {n_seeded} seeds survive into "
              f"the top-{topk}", flush=True)

    # The wide (+/-50%) box inflates surface memory, so the polish / preds passes
    # run at a smaller batch than the Sobol sweep when adam_batch is set; the
    # OOM-safe polish subdivides further if even that overflows.
    poll_batch = adam_batch if adam_batch is not None else batch
    t1 = time.perf_counter()
    kept_v, kept_loss = adam_polish(
        topk_v, topk_loss, inst, family, box, tb, surface_method, reduced,
        adam_steps, lr, batch=poll_batch, lr_schedule=adam_lr_schedule,
        lr_min=adam_min_lr, lr_factor=adam_lr_factor,
        lr_patience=adam_lr_patience)

    # Search uses a smooth one-sided hinge so Adam can cross a phase boundary.
    # Promotion/output is stricter: candidates that remain on the wrong side
    # are assigned +inf and sorted behind every phase-valid candidate.  This is
    # deliberately delayed until after polish; hard-rejecting them in the
    # Sobol heap would discard the near-boundary basins Adam is meant to repair.
    preds = None
    if tb.phase_guard or tb.gsfe_active:
        _hard_parts = []
        _step = kept_v.shape[0] if poll_batch is None else int(poll_batch)
        if tb.gsfe_active or not tb.gsfe_property_enabled:
            kept_loss, preds = _final_score_and_preds(
                kept_v, inst, family, tb, surface_method, reduced, batch=poll_batch)
        else:
            # Report-only faults use a different output evaluation contract.
            # Keep that separate instead of reusing search-grid diagnostics.
            for _a in range(0, kept_v.shape[0], _step):
                _hard_parts.append(strict_score(
                    kept_v[_a:_a + _step], inst, family, tb, surface_method,
                    reduced, enforce_phase=tb.phase_guard,
                    enforce_gsfe=tb.gsfe_guard))
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            kept_loss = torch.cat(_hard_parts, dim=0)
        _order = torch.argsort(kept_loss)
        kept_v = kept_v[_order].clone()
        kept_loss = kept_loss[_order].clone()
        if preds is not None:
            preds = {k: (val[_order].clone() if torch.is_tensor(val) and val.ndim > 0
                         else val) for k, val in preds.items()}
        _n_physics_veto = int((~torch.isfinite(kept_loss)).sum().item())
        print(f"[physics_guard] final hard veto: {_n_physics_veto}/"
              f"{kept_loss.numel()} candidates", flush=True)
    t_polish = time.perf_counter() - t1
    wall = time.perf_counter() - t0

    # ---- reuse the exact final-scored predictions, or evaluate diagnostics ----
    if preds is None:
        preds = _preds_for(kept_v, inst, family, tb, surface_method, reduced, batch=poll_batch)

    # ---- distinct-Adam-sample count (>=5k-distinct requirement, user 2026-07-18) ----
    # Count how many kept birds are (a) finite-loss and (b) DISTINCT parameter
    # vectors, so the reported "distinct Adam samples" is honest even if some
    # polished birds converged to a shared optimum. Distinctness is judged on
    # params normalized to box width, rounded to 1e-4 of an edge.
    finite_mask = torch.isfinite(kept_loss)
    n_finite = int(finite_mask.sum().item())
    if n_finite > 0:
        u_kept = box.to_u(kept_v[finite_mask])
        u_round = torch.round(u_kept * 1.0e4)
        n_distinct = int(torch.unique(u_round, dim=0).shape[0])
    else:
        n_distinct = 0

    # ---- guard stats over the kept set ----
    vfe_max_force = float("nan")
    n_vfe_bad = 0
    if tb.score_vfe and "VFE" in preds:
        E_v = preds["VFE"]
        good = torch.isfinite(E_v) & (E_v > 0.0) & (E_v < VFE_MAX_EV)
        n_vfe_bad = int((~good).sum().item())
        vfe_max_force = float(preds.get("_vfe_max_force", torch.tensor(float("nan"))))

    n_phase_bad = 0
    phase_margin_min = float("nan")
    if tb.phase_guard and "phase_margin" in preds:
        pm = preds["phase_margin"].detach()
        phase_good = torch.isfinite(pm) & (pm >= PHASE_MARGIN_MIN_EV)
        n_phase_bad = int((~phase_good).sum().item())
        finite_pm = pm[torch.isfinite(pm)]
        if finite_pm.numel():
            phase_margin_min = float(finite_pm.min().item())

    n_gsfe_bad = 0
    gsfe_force_max = float("nan")
    if tb.gsfe_property_enabled:
        gsfe_good = preds.get("_gsfe_guard_valid")
        if tb.gsfe_active and gsfe_good is None:
            n_gsfe_bad = int(kept_v.shape[0])
        elif tb.gsfe_active:
            n_gsfe_bad = int((~gsfe_good).sum().item())
        if "gsfe_normal_force_residual" in preds:
            force = preds["gsfe_normal_force_residual"]
            finite_force = force[torch.isfinite(force)]
            if finite_force.numel():
                gsfe_force_max = float(finite_force.max().item())

    names = box.names
    best_v = kept_v[0]
    best_loss = float(kept_loss[0].item())

    # scored-property residual/%-error table for the best bird
    def pred_val(key):
        return float(preds[key][0].item()) if key in preds else float("nan")

    prop_report = {}
    for prop in tb.bulk_props:
        p = pred_val(prop)
        t = float(tb.bulk[prop].value)
        prop_report[prop] = {
            "pred": p, "target": t, "tier": tb.bulk[prop].tier,
            "sigma_rel": tb.bulk_sigma[prop], "scored": True,
            "pct_error": 100.0 * (p - t) / abs(t) if abs(t) > 0 else float("nan"),
            "source": tb.bulk[prop].source,
        }
    # derived (reported-only) cubic bulk modulus B = (C11+2*C12)/3
    if tb.derive_B and "bulk_modulus" in preds:
        p = pred_val("bulk_modulus")
        t = float(tb.bulk["bulk_modulus"].value)
        prop_report["bulk_modulus"] = {
            "pred": p, "target": t, "tier": tb.bulk["bulk_modulus"].tier,
            "sigma_rel": tb.bulk_sigma.get("bulk_modulus"), "scored": False,
            "derived": "(C11 + 2*C12)/3",
            "pct_error": 100.0 * (p - t) / abs(t) if abs(t) > 0 else float("nan"),
            "source": tb.bulk["bulk_modulus"].source,
        }
    # scored Cauchy pressure P = C12 - C44 (cubic; absolute sigma)
    if tb.score_cauchy and "cauchy" in preds:
        p = pred_val("cauchy")
        t = float(tb.cauchy_target)
        prop_report["cauchy"] = {
            "pred": p, "target": t, "scored": True,
            "definition": "C12 - C44", "unit": "GPa",
            "sigma_abs": tb.cauchy_sigma_abs,
            "sigma_abs_rule": "0.02 * |C44_target|",
            "pct_error": 100.0 * (p - t) / abs(t) if abs(t) > 0 else float("nan"),
        }
    for facet in tb.surf_facets:
        if facet not in preds:
            prop_report[facet] = {
                "pred": None, "target": float(tb.surf[facet].value), "tier": tb.surf[facet].tier,
                "sigma_rel": SIGMA_SURFACE, "pct_error": None, "scored": False,
                "note": "facet key not emitted by forward() for this structure (hcp) -- not scored",
            }
            continue
        p = pred_val(facet)
        t = float(tb.surf[facet].value)
        prop_report[facet] = {
            "pred": p, "target": t, "tier": tb.surf[facet].tier,
            "sigma_rel": SIGMA_SURFACE,
            # `scored` is a long-standing downstream/LAMMPS contract. Keep it
            # true and describe the surrogate loss separately so an objective
            # exception can never make a facet disappear from validation.
            "scored": True,
            "objective_scored": facet in tb.objective_surf_facets,
            "lammps_scored": True,
            "pct_error": 100.0 * (p - t) / abs(t) if abs(t) > 0 else float("nan"),
            "unit": "J/m^2 (forward mJ/m^2 converted)",
        }
    if tb.score_vfe:
        p = pred_val("VFE")
        t = float(tb.vfe.value)
        prop_report["VFE"] = {
            "pred": p, "target": t, "tier": tb.vfe.tier, "relaxed": tb.vfe.relaxed,
            "reduced_path": reduced, "sigma_rel": SIGMA_VFE,
            "pct_error": 100.0 * (p - t) / abs(t) if abs(t) > 0 else float("nan"),
            "fitted_status": TG.VFE_FITTED_STATUS[family],
        }
    if tb.phase_property_enabled and "phase_margin" in preds:
        preferred_i = int(preds["phase_preferred_index"][0].item()) if (
            "phase_preferred_index" in preds) else -1
        prop_report["phase_guard"] = {
            "scored": tb.phase_guard,
            "kind": ("one-sided physics guard; quantitative literature targets "
                     "are reported separately"),
            "calculator_revision": _COMMON.PHASE_CALCULATOR_REVISION,
            "numerical_valid": pred_val("phase_numerical_valid") == 1.0,
            "hcp_nested_energy_valid": pred_val("phase_hcp_nested_valid") == 1.0,
            "hcp_local_minimum_valid": pred_val("phase_hcp_minimum_valid") == 1.0,
            "hcp_gradient_norm": pred_val("phase_hcp_grad_norm"),
            "native_structure": structure,
            "preferred_structure": (_COMMON.PHASE_STRUCTURES[preferred_i]
                                    if 0 <= preferred_i < len(_COMMON.PHASE_STRUCTURES)
                                    else None),
            "margin_eV_per_atom": pred_val("phase_margin"),
            "required_margin_eV_per_atom": (PHASE_MARGIN_MIN_EV
                                             if tb.phase_guard else None),
            "E_bcc_eV_per_atom": pred_val("phase_E_bcc"),
            "E_fcc_eV_per_atom": pred_val("phase_E_fcc"),
            "E_hcp_free_ca_eV_per_atom": pred_val("phase_E_hcp"),
            "hcp_free_ca": pred_val("phase_hcp_ca"),
            "E_hcp_close_packed_eV_per_atom": pred_val("phase_E_hcp_close_packed"),
            "gamma_isf_annni_mJ_per_m2": pred_val("gamma_isf_annni"),
            "annni_note": ("uses the separate ideal-c/a close-packed HCP branch; "
                           "the free-c/a HCP branch is used for phase stability "
                           "and explicitly labelled thermodynamic targets"),
        }
    for target in tb.structural_targets:
        p = pred_val(target.prediction_key)
        prop_report[f"structural_target:{target.name}"] = {
            "pred": p,
            "target": target.value,
            "unit": target.unit,
            "sigma_abs": target.sigma_abs,
            "scored": True,
            "prediction_key": target.prediction_key,
            "residual_sigma": (p - target.value) / target.sigma_abs,
            "pct_error": 100.0 * (p - target.value) / abs(target.value),
            "evidence": target.evidence,
            "source": target.source,
            "doi": target.doi,
            "temperature": target.temperature,
            "geometry": target.geometry,
            "uncertainty_basis": target.uncertainty_basis,
            "notes": target.notes,
        }
    gsfe_numerical_best = bool(
        preds.get("_gsfe_numerical_valid", torch.tensor([False]))[0].item())
    fit_scales = {t.name: s for t, s in tb.fault_fit_terms}
    for target in tb.gsfe_targets:
        p = pred_val(target.prediction_key)
        guarded = target in tb.gsfe_guard_targets
        fitted = target.name in fit_scales
        z = ((p - target.value) / target.sigma_abs) if guarded else None
        label = "gsfe_guard" if guarded else "gsfe_validation"
        prop_report[f"{label}:{target.name}"] = {
            "pred": p,
            "target": target.value,
            "unit": target.unit,
            "sigma_abs": target.sigma_abs,
            "guard_sigma_limit": (tb.gsfe_guard_sigma if guarded else None),
            "sigma_kind": ("verified independent-literature sample SD" if target.guard_eligible
                           else "uncertified registry spread; NOT a guard sigma"),
            "residual_sigma": z,
            "guard_passed": (bool(preds.get("_gsfe_final_valid", torch.tensor([False]))[0].item()
                                  and abs(z) <= tb.gsfe_guard_sigma)
                             if guarded else None),
            "scored": guarded or fitted,
            "score_kind": ("outside-band hinge; zero inside band" if guarded
                           else "policy-weighted quadratic; NOT literature sigma" if fitted
                           else "validation-only; no loss and no veto"),
            "fit_scale_policy_abs": fit_scales.get(target.name),
            "fit_residual_policy": ((p-target.value)/fit_scales[target.name]
                                    if fitted else None),
            "numerical_valid": gsfe_numerical_best,
            "prediction_key": target.prediction_key,
            "evidence": target.evidence,
            "source": target.source,
            "doi": target.doi,
            "temperature": target.temperature,
            "geometry": target.geometry,
            "uncertainty_basis": target.uncertainty_basis,
            "notes": target.notes,
            "preferred_reference_id": target.preferred_reference_id,
            "references": [asdict(ref) for ref in target.references],
        }
    tension_values = {key: pred_val(key) for key in TENSION_DIAGNOSTIC_COLS
                      if key in preds}
    if tension_values:
        prop_report["tension_modulus_diagnostic"] = {
            "scored": False,
            "unit": "GPa",
            "tensor_0K": tension_values,
            "comparison": ("compare with the <=1% strain slope of a 300 K MD "
                           "tension run; thermal softening is expected, but an "
                           "anisotropy-ordering inversion is a pathology"),
        }

    # provenance: hash of the CSV center vector for this box
    center_bytes = box.center.detach().cpu().numpy().tobytes()
    center_hash = hashlib.sha256(center_bytes).hexdigest()[:16]

    config = {
        "family": family, "metal": metal, "structure": structure,
        "param_names": names,
        "box": {n: {"lower": float(box.lower[i]), "upper": float(box.upper[i]),
                    "center": float(box.center[i]), "kind": box.kinds[n]}
                for i, n in enumerate(names)},
        "sigmas": {
            "bulk": {p: tb.bulk_sigma[p] for p in tb.bulk_props},
            "cauchy_sigma_abs": (tb.cauchy_sigma_abs if tb.score_cauchy else None),
            "surface": SIGMA_SURFACE, "vfe": SIGMA_VFE,
            "phase_margin_abs_eV": PHASE_MARGIN_SIGMA_EV,
            "structural_absolute": {
                t.name: t.sigma_abs for t in tb.structural_targets
            },
            "gsfe_absolute": {
                t.name: t.sigma_abs for t in tb.gsfe_targets
            },
            "mo_c44_special": (metal == "Mo"),
        },
        "loss_spec": {
            "bulk_scored": list(tb.bulk_props),
            "bulk_modulus_scored": (not tb.derive_B),   # cubic: derived/reported only
            "bulk_modulus_note": ("cubic B = (C11+2*C12)/3 DERIVED, reported not "
                                  "scored" if tb.derive_B else "hcp B scored (independent Voigt)"),
            "cauchy_scored": tb.score_cauchy,
            "cauchy_target": (tb.cauchy_target if tb.score_cauchy else None),
            "cauchy_definition": "C12 - C44",
            "phase_guard_scored": tb.phase_guard,
            "phase_margin_min_eV_per_atom": PHASE_MARGIN_MIN_EV,
            "phase_guard_note": ("one-sided native-ground-state invariant; "
                                 "separate numerical terms are sourced and "
                                 "serialized under targets.structural"),
            "structural_targets_scored": [
                t.name for t in tb.structural_targets
            ],
            "gsfe_guard_enabled": tb.gsfe_guard,
            "gsfe_guard_requested": tb.gsfe_guard_requested,
            "allow_report_only_gsfe": bool(allow_report_only_gsfe),
            "fault_fit": bool(fault_fit),
            "fault_fit_sigma_floor": float(fault_fit_sigma_floor),
            "gsfe_properties": tb.gsfe_properties,
            "gsfe_selected_keys": list(tb.gsfe_selected_keys),
            "gsfe_numerical_guard_enabled": tb.gsfe_active,
            "fault_fit_terms": [
                {"name": t.name, "target": t.value, "sigma_policy": s}
                for (t, s) in tb.fault_fit_terms],
            "gsfe_guard_sigma_limit": tb.gsfe_guard_sigma,
            "gsfe_guard_targets": [t.name for t in tb.gsfe_guard_targets],
            "gsfe_validation_only_targets": [
                t.name for t in tb.gsfe_targets if t not in tb.gsfe_scored_targets],
            "gsfe_guard_note": (
                "relu(abs(residual_sigma)-limit)^2 in Sobol/Adam; exact-grid "
                "hard veto after Adam; zero fitting pull inside the band; sigma "
                "is sample standard deviation across serialized independent "
                "primary-verified, protocol-compatible independent literature "
                "values. Explicit --fault-fit uses a separately labelled policy "
                "scale, never a literature sigma. Numerical failures are always "
                "rejected when faults are scored."),
            "gsfe_replaced_structural_targets": (
                tb.gsfe_replaced_structural_names),
            "tension_modulus_scored": False,
            "tension_modulus_note": ("0 K tensor-derived diagnostic only; compare "
                                      "with a separately run finite-temperature MD slope"),
            "surface_objective_scored": list(tb.objective_surf_facets),
            "surface_objective_excluded": list(tb.objective_exclude_surfaces),
            "surface_objective_note": ("surrogate search only; LAMMPS validation and "
                                       "promotion still score every target"),
        },
        "targets": {
            "bulk": {p: {"value": tb.bulk[p].value, "unit": tb.bulk[p].unit,
                         "tier": tb.bulk[p].tier, "source": tb.bulk[p].source,
                         "scored": (p in tb.bulk_props)}
                     for p in tb.bulk_report_props},
            "surfaces": {f: {"value": tb.surf[f].value, "unit": tb.surf[f].unit,
                             "tier": tb.surf[f].tier, "source": tb.surf[f].source,
                             "scored": True,
                             "objective_scored": f in tb.objective_surf_facets}
                         for f in tb.surf_facets},
            "vfe": {"value": tb.vfe.value, "unit": tb.vfe.unit, "tier": tb.vfe.tier,
                    "relaxed": tb.vfe.relaxed, "source": tb.vfe.source,
                    "fitted_status": TG.VFE_FITTED_STATUS[family]},
            "structural": [t.record() for t in tb.structural_targets],
            "gsfe": [t.record() for t in tb.gsfe_targets],
        },
        "gsfe_numerics": {
            "search_points": tb.gsfe_search_points,
            "final_points": tb.gsfe_final_points,
            "relax_layers_per_side": tb.gsfe_relax_layers,
            "final_relax_layers_per_side": tb.gsfe_final_relax_layers,
            "convergence_check_enabled": tb.gsfe_check_convergence,
            "refinement_points": 2*tb.gsfe_final_points-1,
            "refinement_layers_per_side": tb.gsfe_convergence_layers,
            "convergence_atol_mJ_m2": tb.gsfe_convergence_atol,
            "convergence_rtol": tb.gsfe_convergence_rtol,
            "convergence_tolerance_kind": "numerical error budget, NOT literature sigma",
            "newton_steps": tb.gsfe_newton_steps,
            "normal_force_tol_eV_A": GO.NORMAL_FORCE_TOL_EV_A,
            "boundary": "one fault in infinite neighbor lattice; finite relaxed layer region",
        },
        "surface_method": surface_method,
        "vfe_reduced": reduced,
        "n_samples": n_samples, "batch": batch, "adam_batch": poll_batch,
        "topk": topk, "seed": seed,
        "adam_steps": adam_steps, "adam_lr": lr,
        "adam_lr_schedule": adam_lr_schedule,
        "adam_min_lr": adam_min_lr,
        "adam_lr_factor": adam_lr_factor,
        "adam_lr_patience": adam_lr_patience,
        # Warm start, recorded so a run's lineage is readable from its own config:
        # which archive its seeds came from and how many survived selection.
        "seed_params": seed_params,
        "seed_params_survived_topk": n_seeded,
        # None => the box came from today's boxes.py; a path => it was adopted
        # from that run, which is what makes the two runs comparable.
        "box_from": box_from,
        "provenance": {
            "csv_center_sha256_16": center_hash,
            "csv": os.path.basename(BOXES_MOD.FAMILY_CSV[family]),
            "torch_version": torch.__version__,
            "python": sys.version.split()[0],
            "driver": os.path.basename(__file__),
        },
        "zfs_constraints": ({
            "revision": _COMMON.ZFS_CONSTRAINT_REVISION,
            "derived_parameters": list(_COMMON.ZFS_DERIVED_PARAMETERS),
            "dependent_parameter_box_bounds_active": False,
            "note": ("Raw archived EAM functions unchanged. New candidates enforce "
                     "Eq.(6) C2/F(0), fixed splices and f1=0; rho_e remains a "
                     "fitted reference, not enforced as actual equilibrium density."),
        } if family == "ZFS" else None),
    }
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(config, fh, indent=2)

    # ---- best.npz: top-K params + preds + residuals + loss ----
    import numpy as np
    npz: Dict[str, "np.ndarray"] = {
        "param_names": np.array(names),
        "params": kept_v.detach().cpu().numpy(),
        "loss": kept_loss.detach().cpu().numpy(),
    }
    for prop in tb.bulk_props:
        pv = preds[prop].detach().cpu().numpy()
        t = float(tb.bulk[prop].value)
        npz[f"pred_{prop}"] = pv
        npz[f"resid_{prop}"] = (pv - t) / (tb.bulk_sigma[prop] * abs(t))
    # derived (reported-only) cubic B and scored Cauchy pressure
    if tb.derive_B and "bulk_modulus" in preds:
        npz["pred_bulk_modulus"] = preds["bulk_modulus"].detach().cpu().numpy()
    if tb.score_cauchy and "cauchy" in preds:
        pv = preds["cauchy"].detach().cpu().numpy()
        npz["pred_cauchy"] = pv
        npz["resid_cauchy"] = (pv - float(tb.cauchy_target)) / tb.cauchy_sigma_abs
    for facet in tb.surf_facets:
        if facet not in preds:
            continue
        pv = preds[facet].detach().cpu().numpy()
        t = float(tb.surf[facet].value)
        npz[f"pred_{facet}"] = pv
        npz[f"resid_{facet}"] = (pv - t) / (SIGMA_SURFACE * abs(t))
    if tb.score_vfe and "VFE" in preds:
        pv = preds["VFE"].detach().cpu().numpy()
        t = float(tb.vfe.value)
        npz["pred_VFE"] = pv
        npz["resid_VFE"] = (pv - t) / (SIGMA_VFE * abs(t))
    if tb.phase_property_enabled:
        for key in PHASE_ARCHIVE_COLS:
            if key in preds:
                npz[f"pred_{key}"] = preds[key].detach().cpu().numpy()
        if tb.phase_guard and "phase_margin" in preds:
            pv = preds["phase_margin"].detach().cpu().numpy()
            npz["resid_phase_guard"] = (
                np.maximum(PHASE_MARGIN_MIN_EV - pv, 0.0)
                / PHASE_MARGIN_SIGMA_EV)
    for target in tb.structural_targets:
        pv = preds[target.prediction_key].detach().cpu().numpy()
        npz[f"resid_structural_{target.name}"] = (
            pv - target.value) / target.sigma_abs
    for key in dict.fromkeys(t.prediction_key for t in tb.gsfe_targets):
        npz[f"pred_{key}"] = preds[key].detach().cpu().numpy()
    for target in tb.gsfe_targets:
        pv = preds[target.prediction_key].detach().cpu().numpy()
        npz[f"delta_gsfe_{target.name}"] = pv - target.value
        if target.guard_eligible:
            npz[f"resid_gsfe_{target.name}"] = (
                pv - target.value) / target.sigma_abs
    for key in ("gamma_usf_fraction_explicit",
                "gsfe_normal_force_residual"):
        if key in preds:
            npz[f"pred_{key}"] = preds[key].detach().cpu().numpy()
    for key, val in preds.items():
        if key.startswith(("gsfe_", "_gsfe_", "fault_fit_z_")) and torch.is_tensor(val):
            npz[f"pred_{key.lstrip('_')}"] = val.detach().cpu().numpy()
    for key in TENSION_DIAGNOSTIC_COLS:
        if key in preds:
            npz[f"pred_{key}"] = preds[key].detach().cpu().numpy()
    for key in ZFS_ARCHIVE_DIAGNOSTICS:
        if key in preds:
            npz[f"pred_{key}"] = preds[key].detach().cpu().numpy()
    np.savez(os.path.join(out_dir, "best.npz"), **npz)

    summary = {
        "family": family, "metal": metal, "structure": structure,
        "property_settings": property_calculation_settings(tb),
        "best_loss": best_loss,
        "best_params": {n: float(best_v[i]) for i, n in enumerate(names)},
        "properties": prop_report,
        "guard": {
            "zfs_embedding": ({key: pred_val(key) for key in ZFS_ARCHIVE_DIAGNOSTICS}
                              if family == "ZFS" else None),
            "vfe_scored": tb.score_vfe,
            "vfe_reduced_path": reduced,
            "n_kept": int(kept_v.shape[0]),
            "n_vfe_guard_rejected_in_kept": n_vfe_bad,
            "vfe_batch_max_force_last_eval": vfe_max_force,
            "vfe_penalty_value": VFE_PENALTY,
            "phase_guard_enabled": tb.phase_guard,
            "phase_required_margin_eV_per_atom": PHASE_MARGIN_MIN_EV,
            "quantitative_structural_targets_enabled": bool(tb.structural_targets),
            "quantitative_structural_target_names": [
                t.name for t in tb.structural_targets
            ],
            "gsfe_guard_enabled": tb.gsfe_guard,
            "gsfe_property_enabled": tb.gsfe_property_enabled,
            "gsfe_numerical_guard_enabled": tb.gsfe_active,
            "best_gsfe_numerical_valid": gsfe_numerical_best,
            "best_fault_usable": bool((not tb.gsfe_active) or
                preds.get("_gsfe_final_valid", torch.tensor([False]))[0].item()),
            "gsfe_convergence_checked": bool(tb.gsfe_active and tb.gsfe_check_convergence),
            "best_gsfe_converged": (bool(preds["gsfe_converged"][0].item())
                                    if "gsfe_converged" in preds else None),
            "gsfe_guard_sigma_limit": tb.gsfe_guard_sigma,
            "gsfe_guard_target_names": [
                t.name for t in tb.gsfe_guard_targets],
            "gsfe_validation_only_target_names": [
                t.name for t in tb.gsfe_targets if t not in tb.gsfe_scored_targets],
            "n_gsfe_guard_rejected_in_kept": n_gsfe_bad,
            "gsfe_normal_force_max_eV_A": gsfe_force_max,
            "gsfe_normal_force_tol_eV_A": GO.NORMAL_FORCE_TOL_EV_A,
            "best_gsfe_guard_passed": bool(
                (not tb.gsfe_guard)
                or preds["_gsfe_guard_valid"][0].item()),
            "n_phase_guard_rejected_in_kept": n_phase_bad,
            "phase_margin_min_in_kept_eV_per_atom": phase_margin_min,
            "best_phase_guard_passed": bool(
                (not tb.phase_guard)
                or preds["_phase_valid"][0].item()),
            "note": ("Per-bird guard = finite & 0<E_v<%g. Batch-scalar max_force "
                     "recorded but not per-bird; max|d*| not in the relaxer's public "
                     "return so criterion (c) is not computed (documented)." % VFE_MAX_EV),
        },
        "n_samples_evaluated": n_eval,
        "sobol_search_accounting": dict(_SOBOL_SEARCH_STATS),
        "surfaces_scored": [f for f in tb.surf_facets if f in preds],
        "surfaces_objective_scored": [f for f in tb.objective_surf_facets if f in preds],
        "surfaces_predicted": [f for f in tb.surf_facets if f in preds],
        "surfaces_objective_excluded": list(tb.objective_exclude_surfaces),
        "surfaces_unscored_structural": [f for f in tb.surf_facets if f not in preds],
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    meta = {
        "family": family, "metal": metal, "structure": structure,
        "wall_seconds": wall, "sobol_seconds": t_sobol, "polish_seconds": t_polish,
        "n_samples_evaluated": n_eval,
        "sobol_search_accounting": dict(_SOBOL_SEARCH_STATS),
        "n_samples_target": n_samples,
        "completed_all_samples": bool(completed_all),
        "stopped_on_walltime": bool(not completed_all),
        "max_seconds_budget": max_seconds,
        "sobol_reserve_sec": sobol_reserve_sec,
        "device": str(dev),
        "cuda_device_name": (torch.cuda.get_device_name(0) if dev.type == "cuda" else None),
        "throughput_birds_per_sec": (n_eval / t_sobol) if t_sobol > 0 else None,
        "n_vfe_guard_rejected_in_kept": n_vfe_bad,
        "n_phase_guard_rejected_in_kept": n_phase_bad,
        "phase_guard_enabled": tb.phase_guard,
        "quantitative_structural_targets_enabled": bool(tb.structural_targets),
        "n_quantitative_structural_targets": len(tb.structural_targets),
        "gsfe_guard_enabled": tb.gsfe_guard,
        "gsfe_property_enabled": tb.gsfe_property_enabled,
        "gsfe_guard_sigma_limit": tb.gsfe_guard_sigma,
        "n_gsfe_guard_targets": len(tb.gsfe_guard_targets),
        "n_gsfe_validation_only_targets": (
            len(tb.gsfe_targets) - len(tb.gsfe_scored_targets)),
        "n_gsfe_guard_rejected_in_kept": n_gsfe_bad,
        "gsfe_search_points": tb.gsfe_search_points,
        "gsfe_final_points": tb.gsfe_final_points,
        "gsfe_relax_layers_per_side": tb.gsfe_relax_layers,
        "gsfe_newton_steps": tb.gsfe_newton_steps,
        "surface_method": surface_method,
        "best_loss": best_loss,
        "topk": topk,
        "adam_steps": adam_steps,
        "adam_batch": poll_batch,
        "adam_lr": lr,
        "adam_lr_schedule": adam_lr_schedule,
        "adam_min_lr": adam_min_lr,
        "adam_lr_factor": adam_lr_factor,
        "adam_lr_patience": adam_lr_patience,
        "adam_lr_reductions": int(sum(x["reductions"] for x in _ADAM_SCHEDULE_STATS)),
        "adam_final_lr_min": (min((x["final_lr"] for x in _ADAM_SCHEDULE_STATS),
                                  default=float(lr))),
        "adam_final_lr_max": (max((x["final_lr"] for x in _ADAM_SCHEDULE_STATS),
                                  default=float(lr))),
        "n_kept": int(kept_v.shape[0]),
        "n_adam_finite_loss": n_finite,
        "n_adam_distinct": n_distinct,
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    return out_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _default_n_samples(family: str) -> int:
    # Campaign sizing = n_params * 2M (user decision 2026-07-17 "increase samples
    # from 1M/param to 2M/param": Zhou 28M, ZFS 56M, DawBaskes 14M). Feasible
    # n_samples is a CAP; the wall budget is the real limit and the run writes
    # best-so-far if it stops early. The legacy-property batch was previously
    # raised after GPU probes; explicit GSFE has a separate conservative default
    # below until that materially larger graph is probed on the target GPU.
    return len(BOXES_MOD.FAMILY_PARAM_NAMES[family]) * 2_000_000


# Per-(family, structure) batch, PROBE-VERIFIED peak GPU memory on the 80GB A100
# 2026-07-17 (bench/probe_mem.py, chunks=3, real strict_score path). ALL 21 runs
# on A100 (h200 partition was starved -- user 2026-07-17). Set to the largest
# batch that fits 80GB with real headroom (not >90%, to survive allocator
# fragmentation over millions of Sobol chunks):
#   Zhou  bcc 3072=24GB(1372 b/s) | fcc 1024=57GB (2048 OOMs @113GB!) |
#         hcp 3072=29GB(173 b/s). Zhou's fcc `newton` surface-relax is the hog.
#   ZFS   bcc 3072=19GB(2156 b/s) | fcc 1024 (was 1536 -> OOMed job 6409274_17 at
#         8.5min: the VFE-relaxed backward `autograd.grad(E_probe,d_probe)` in
#         vacancy_formation_relaxed_reduced is DATA-DEPENDENT and spiked +3.16GB on
#         a Sobol draw the 3-chunk probe never sampled; 1536 itself was NEVER probed,
#         only inferred from 2048=77.8GB -- an extrapolation that violated probe-don't-
#         extrapolate. 1024 leaves ~28GB headroom for the VFE spike). slab_unrel
#         surface is light; the VFE relaxer, not surfaces, is the ZFS-fcc memory hog.
#   DawBaskes fcc 512 (Pd 39.9GB, Ni 33.6GB). HEAVIEST family per bird -- Pd OOMs
#         at 1024, Ni fits 1024 (66.8GB) but they share this key so use the
#         Pd-safe 512. Probed AFTER the device-placement fix (vecs/eye/zeros now
#         carry device=p.device); the cuda-vs-cpu crash is gone (clean OOMs only).
#         Wall-limited at 2M/param regardless (~10M reached, 1.4M/param).
_BATCH_TABLE = {
    ("Zhou", "bcc"): 3072,
    ("Zhou", "fcc"): 1024,
    ("Zhou", "hcp"): 3072,
    ("ZFS", "bcc"): 3072,
    ("ZFS", "fcc"): 1024,
    ("DawBaskes", "fcc"): 512,
}
# Fallback per family if a (family, structure) pair is missing from the table.
_DEFAULT_BATCH = {"Zhou": 1024, "ZFS": 2048, "DawBaskes": 2048}
# No legacy batch measurement includes the explicit 5-point/12-layer GSFE
# graph. Eight is an intentionally conservative launch-safe default, not a
# throughput recommendation. Production jobs must override it with the largest
# batch demonstrated by a probe of this exact guarded objective and GPU class.
_GSFE_UNBENCHMARKED_BATCH = 8


def default_batch(family: str, structure: str, *, gsfe_guard: bool = False) -> int:
    if gsfe_guard:
        return _GSFE_UNBENCHMARKED_BATCH
    return _BATCH_TABLE.get((family, structure), _DEFAULT_BATCH.get(family, 512))


def main(argv=None):
    # declared up-front: the --sigma-* help strings below read these globals, and
    # they are reassigned after parsing to apply a reweight.
    global SIGMA_SURFACE, SIGMA_VFE, SIGMA_S110, SIGMA_A0
    ap = argparse.ArgumentParser(description="Sobol+Adam driver for one (family,metal) EAM pair.")
    ap.add_argument("--family", required=True, choices=list(BOXES_MOD.FAMILY_PARAM_NAMES))
    ap.add_argument("--metal", required=True)
    ap.add_argument("--n-samples", type=int, default=None,
                    help="default = n_params * 2_000_000 (campaign 2M/param sizing)")
    ap.add_argument("--batch", type=int, default=None,
                    help="default with GSFE guard = conservative unbenchmarked 8; "
                         "override only with a probe of the exact guarded objective. "
                         "With --no-gsfe-guard, use legacy probe-verified defaults: "
                         "Zhou bcc/hcp 3072, Zhou fcc 1024, ZFS fcc 1024/bcc 3072, "
                         "DawBaskes 512")
    ap.add_argument("--adam-batch", type=int, default=None,
                    help="independent Adam/output batch; default reuses --batch. "
                         "Use the lower backward-pass batch measured for a "
                         "memory-limited GPU without slowing the Sobol sweep")
    ap.add_argument("--topk", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--adam-steps", type=int, default=50)
    ap.add_argument("--adam-lr", type=float, default=0.02)
    ap.add_argument("--adam-lr-schedule", choices=("constant", "plateau"),
                    default="constant")
    ap.add_argument("--adam-min-lr", type=float, default=1.0e-5)
    ap.add_argument("--adam-lr-factor", type=float, default=0.5)
    ap.add_argument("--adam-lr-patience", type=int, default=100)
    ap.add_argument("--out-root", default=os.path.join(_HERE, "runs"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="total wall budget (s); Sobol stops gracefully at "
                         "(max_seconds - sobol_reserve) leaving time to polish+write")
    ap.add_argument("--sobol-reserve", type=float, default=1800.0,
                    help="seconds reserved for Adam polish + writing outputs (default 1800)")
    ap.add_argument("--from-ckpt", action="store_true",
                    help="RECOVERY: skip Sobol; load the completed top-K heap from "
                         "the existing sobol_ckpt.npz in the out dir, then polish + "
                         "write. Use to finish a run that crashed after Sobol.")
    ap.add_argument("--ckpt-root", default=None,
                    help="with --from-ckpt: READ the top-K heap from THIS root "
                         "(<ckpt-root>/<struct>/<fam>/<metal>/sobol_ckpt.npz) while "
                         "WRITING outputs under --out-root. Use to re-polish a prior "
                         "campaign's top-K under a different loss without clobbering it.")
    ap.add_argument("--sigma-surface", type=float, default=None,
                    help="override relative surface sigma (default %.3f). Loss weight "
                         "on each surface facet = 1/sigma^2; LOWER = higher priority." % SIGMA_SURFACE)
    ap.add_argument("--sigma-vfe", type=float, default=None,
                    help="override relative VFE sigma (default %.3f). Loss weight on "
                         "VFE = 1/sigma^2; LOWER = higher priority." % SIGMA_VFE)
    ap.add_argument("--sigma-a0", type=float, default=None,
                    help="Override the a0 relative sigma (default 0.005). Use a "
                         "tighter value (e.g. 0.002) to up-weight a0 when lattice_x "
                         "is hard-pinned to a0.")
    ap.add_argument("--sigma-s110", type=float, default=None,
                    help="override relative sigma for the (110) facet ONLY (default: "
                         "use --sigma-surface). Form-limit probe: set very low to "
                         "up-weight S110 in isolation.")
    ap.add_argument("--from-archive", action="store_true",
                    help="RESELECT: skip Sobol; re-score the WHOLE full-sweep "
                         "archive under the current sigmas (a pure re-score of the "
                         "stored raw preds, no forward pass), pick the top-K basins, "
                         "then polish. Use after a reweight so the 10k selected are "
                         "the best under the NEW weights -- not the old heap's "
                         "elastics-first selection. Reads archive from --archive-root.")
    ap.add_argument("--archive-root", default=None,
                    help="with --from-archive: READ archive_* from "
                         "<archive-root>/<struct>/<fam>/<metal>/ while WRITING "
                         "polished outputs under --out-root. Defaults to --out-root.")
    ap.add_argument("--box-from", default=None,
                    help="adopt the search box recorded in a prior run's "
                         "config.json (or a run directory containing one) instead "
                         "of recomputing it from boxes.py. REQUIRED to supersede an "
                         "archived run: boxes.DEFAULT_HALF_WIDTH is a single knob "
                         "that was retuned between campaign submissions, so "
                         "boxes.py no longer reproduces the per-run domains "
                         "(archived runs span 0.10/0.25/0.50/0.60).")
    ap.add_argument("--targets-from", default=None,
                    help="adopt the target VALUES and the surface/VFE sigmas "
                         "recorded in a prior run's config.json (or a run "
                         "directory containing one). REQUIRED to supersede an "
                         "archived run whose curated targets were later revised: "
                         "without it the new best_loss is on a different scale "
                         "than the archived one and the two cannot be compared. "
                         "Explicit --sigma-* flags still override.")
    ap.add_argument("--seed-params", default=None,
                    help="WARM START: path to a best.npz (or a run directory "
                         "containing one) whose params are merged into the top-K "
                         "heap after the sweep, re-scored under the CURRENT loss. "
                         "Guarantees a re-run under a changed loss cannot finish "
                         "worse than the run it supersedes. Column order must "
                         "match the family box (checked against param_names).")
    ap.add_argument("--seed-params-n", type=int, default=10_000,
                    help="with --seed-params: use at most this many leading rows "
                         "(best.npz is stored best-first). Default 10000 = all.")
    ap.add_argument("--objective-exclude-surfaces", default="",
                    help="comma-separated facets omitted from the emulator search "
                         "loss only; predictions remain archived and LAMMPS "
                         "validation/promotion still score every target. The "
                         "agentic submit gate admits this only for an accepted, "
                         "surrogate-blind facet while another faithful target fails.")
    ap.add_argument("--no-phase-guard", action="store_true",
                    help="legacy/reproduction escape hatch: disable the relaxed "
                         "fcc/bcc/hcp differentiable 1 meV/atom native-phase "
                         "margin guard. Quantitative structural targets remain "
                         "active unless --no-structural-targets is also set.")
    ap.add_argument("--no-structural-targets", action="store_true",
                    help="legacy/reproduction escape hatch: disable the sourced "
                         "experimental/DFT structure-energy and intrinsic-SFE "
                         "terms. New searches score every curated target available "
                         "for the metal by default.")
    ap.add_argument("--no-gsfe-guard", action="store_true",
                    help="legacy/reproduction escape hatch: disable the explicit "
                         "BCC/FCC/HCP USFE/ISFE sigma-band physics guard. New "
                         "production searches enable it when curated evidence exists.")
    ap.add_argument("--allow-report-only-gsfe", action="store_true",
                    help="explicitly permit a diagnostic run without a GSFE "
                         "sigma guard when compatible independent evidence is "
                         "insufficient; comparisons remain report-only")
    ap.add_argument("--gsfe-guard-sigma", type=float,
                    default=GO.DEFAULT_GUARD_SIGMA,
                    help="maximum absolute evidence-normalized residual allowed by "
                         "the final GSFE hard guard (default 3.0 sigma)")
    ap.add_argument("--gsfe-search-points", type=int, default=5,
                    help="odd displacement-grid size for differentiable Sobol/Adam "
                         "GSFE hinge (default 5; recorded screening approximation)")
    ap.add_argument("--gsfe-final-points", type=int, default=17,
                    help="odd displacement-grid size for final GSFE hard gate and "
                         "reporting (default 17; LAMMPS-validated fidelity grid)")
    ap.add_argument("--gsfe-relax-layers", type=int, default=12,
                    help="search normal-relaxed layers per side (default 12)")
    ap.add_argument("--gsfe-properties", choices=("auto", "isfe", "usfe", "both"),
                    default="auto", help="scored scalar faults: auto = FCC/HCP ISFE, "
                    "BCC USFE. All available values remain reportable. This does "
                    "not fit a full BCC gamma curve.")
    ap.add_argument("--gsfe-final-relax-layers", type=int, default=None,
                    help="final layers per side; default max(12, search layers)")
    ap.add_argument("--no-gsfe-convergence-check", action="store_true",
                    help="diagnostic-only escape hatch: do not require final "
                    "grid/layer refinement; outputs are NOT convergence-certified")
    ap.add_argument("--gsfe-convergence-layers", type=int, default=None,
                    help="layer refinement count; default final layers + 8")
    ap.add_argument("--gsfe-convergence-atol", type=float, default=1.0,
                    help="absolute numerical error budget in mJ/m2; NOT sigma")
    ap.add_argument("--gsfe-convergence-rtol", type=float, default=0.01,
                    help="relative numerical error budget; NOT sigma")
    ap.add_argument("--fault-fit", action="store_true",
                    help="faults are not report-only: add a soft quadratic "
                         "objective term for each selected GSFE fault target "
                         "that has no sigma-guarded evidence pair. The z "
                         "denominator is a POLICY sigma "
                         "(--fault-fit-sigma-floor * |target|), not a "
                         "literature sigma; final sigma-band compliance is "
                         "reported in the summary for review.")
    ap.add_argument("--fault-fit-sigma-floor", type=float, default=0.10,
                    help="policy sigma floor fraction for --fault-fit "
                         "(default 0.10; acceptance reviewed at |z|<=1,2,3)")
    ap.add_argument("--gsfe-newton-steps", type=int, default=10,
                    help="maximum detached inner Newton iterations for GSFE "
                         "normal relaxation (default 10)")
    ap.add_argument("--archive", action="store_true",
                    help="stream EVERY evaluated sample's (params, raw preds, loss) "
                         "to archive_{params.f64,preds.f32,loss.f64} in the out dir, "
                         "so a future reweight/target change is a FREE re-score of "
                         "the whole explored space (not just the top-K heap). "
                         "Fresh sweeps only (ignored with --from-ckpt).")
    ap.add_argument("--archive-max-gb", type=float, default=None,
                    help="disk cap for the archive; if exceeded, archiving stops "
                         "(logged) while the sweep + top-K heap continue. Default: "
                         "unlimited.")
    args = ap.parse_args(argv)

    # --targets-from carries the archived run's SIGMAS as well as its target
    # values, because both define the loss. The sigmas are module globals read at
    # score time, so they must be set here, before run() builds anything. An
    # explicit --sigma-* flag still wins: it is applied after this block, so a
    # deliberate reweight can be layered on top of a faithful replay.
    if args.targets_from is not None:
        _tp = (os.path.join(args.targets_from, "config.json")
               if os.path.isdir(args.targets_from) else args.targets_from)
        _sg = (json.load(open(_tp)) or {}).get("sigmas") or {}
        if _sg.get("surface") is not None and float(_sg["surface"]) != SIGMA_SURFACE:
            print(f"[sigmas] surface {SIGMA_SURFACE} -> {float(_sg['surface'])} "
                  f"(from {_tp})", flush=True)
            SIGMA_SURFACE = float(_sg["surface"])
        if _sg.get("vfe") is not None and float(_sg["vfe"]) != SIGMA_VFE:
            print(f"[sigmas] vfe {SIGMA_VFE} -> {float(_sg['vfe'])} (from {_tp})",
                  flush=True)
            SIGMA_VFE = float(_sg["vfe"])
        # Bulk sigmas come from sigma_for(), a pure function of (prop, metal) that
        # no flag overrides. Compare rather than override: a mismatch would change
        # the loss scale invisibly, so it is surfaced and left to a code change.
        for _p, _s in (_sg.get("bulk") or {}).items():
            try:
                _cur = sigma_for(_p, args.metal)
            except KeyError:
                continue
            if float(_s) != _cur:
                print(f"[sigmas] WARNING bulk {_p}: archived {float(_s)} != current "
                      f"{_cur}; sigma_for() is not overridable, so this run's loss "
                      f"is NOT on the archived scale for {_p}.", flush=True)

    # Reweight surfaces/VFE by overriding the module-level relative sigmas BEFORE
    # any evaluate()/run() call reads them (evaluate() and config.json both read
    # these globals, so the recorded sigmas auto-document the reweight).
    if args.sigma_surface is not None:
        SIGMA_SURFACE = float(args.sigma_surface)
    if args.sigma_vfe is not None:
        SIGMA_VFE = float(args.sigma_vfe)
    if args.sigma_s110 is not None:
        SIGMA_S110 = float(args.sigma_s110)
    if args.sigma_a0 is not None:
        SIGMA_A0 = float(args.sigma_a0)

    n_samples = args.n_samples if args.n_samples is not None else _default_n_samples(args.family)
    _structure = "fcc" if args.family == "DawBaskes" else STRUCTURE[args.metal]
    batch = (args.batch if args.batch is not None else default_batch(
        args.family, _structure, gsfe_guard=not args.no_gsfe_guard))
    objective_exclude_surfaces = [x.strip() for x in
                                  args.objective_exclude_surfaces.split(",") if x.strip()]
    out_dir = run(
        family=args.family, metal=args.metal, n_samples=n_samples,
        batch=batch, topk=args.topk, seed=args.seed,
        adam_steps=args.adam_steps, out_root=args.out_root,
        lr=args.adam_lr, device=args.device,
        adam_lr_schedule=args.adam_lr_schedule,
        adam_min_lr=args.adam_min_lr,
        adam_lr_factor=args.adam_lr_factor,
        adam_lr_patience=args.adam_lr_patience,
        max_seconds=args.max_seconds, sobol_reserve_sec=args.sobol_reserve,
        from_ckpt=args.from_ckpt, ckpt_root=args.ckpt_root,
        from_archive=args.from_archive, archive_root=args.archive_root,
        archive=args.archive, archive_max_gb=args.archive_max_gb,
        seed_params=args.seed_params, seed_params_n=args.seed_params_n,
        box_from=args.box_from, targets_from=args.targets_from,
        objective_exclude_surfaces=objective_exclude_surfaces,
        phase_guard=not args.no_phase_guard,
        structural_targets=not args.no_structural_targets,
        gsfe_guard=not args.no_gsfe_guard,
        allow_report_only_gsfe=args.allow_report_only_gsfe,
        fault_fit=args.fault_fit,
        fault_fit_sigma_floor=args.fault_fit_sigma_floor,
        gsfe_guard_sigma=args.gsfe_guard_sigma,
        gsfe_search_points=args.gsfe_search_points,
        gsfe_final_points=args.gsfe_final_points,
        gsfe_relax_layers=args.gsfe_relax_layers,
        gsfe_newton_steps=args.gsfe_newton_steps,
        gsfe_properties=args.gsfe_properties,
        gsfe_final_relax_layers=args.gsfe_final_relax_layers,
        gsfe_check_convergence=not args.no_gsfe_convergence_check,
        gsfe_convergence_layers=args.gsfe_convergence_layers,
        gsfe_convergence_atol=args.gsfe_convergence_atol,
        gsfe_convergence_rtol=args.gsfe_convergence_rtol,
        adam_batch=args.adam_batch,
    )
    print(f"[driver] {args.family}/{args.metal}: wrote {out_dir}")


if __name__ == "__main__":
    main()
