"""Curated quantitative structure-energy and stacking-fault targets.

The native-phase sign is a physics invariant, not a numerical target.  This
module supplies the separate, quantitative evidence used to keep a fit from
merely crossing that sign boundary by an arbitrary 1 meV/atom.  Experimental
evidence is preferred.  Where an alternative polymorph is not experimentally
observable, a primary first-principles result is used and labelled as such.

Every uncertainty below is an *objective sigma*, not a claim that the source
reported that exact standard deviation.  It includes source scatter and the
model mismatch between finite-temperature experiment and a static 0 K EAM
energy.  That distinction is deliberately serialized with every result.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass(frozen=True)
class StructuralTarget:
    """One scalar target evaluated from ``eam_common`` phase properties."""

    name: str
    prediction_key: str
    value: float
    sigma_abs: float
    unit: str
    evidence: str
    source: str
    doi: str
    temperature: str
    geometry: str
    uncertainty_basis: str
    notes: str = ""

    def record(self) -> Dict[str, object]:
        return asdict(self)


# Hartford et al. directly tabulate an experimental comparison column alongside
# their converged DFT ANNNI/slab calculations (PRB 58, Table I).  Their
# experimental source is Hirth & Lothe, Theory of Dislocations, 2nd ed.  We use
# that experimental column rather than their LDA predictions.  The source warns
# that uncertainties are large for high-SFE metals, so the objective uses a 15%
# sigma with a 5 mJ/m^2 floor instead of treating the tabulated integer as exact.
_HARTFORD_SOURCE = (
    "Hartford et al., Phys. Rev. B 58, 2487 (1998), Table I experimental "
    "column (compiled from Hirth & Lothe, Theory of Dislocations, 2nd ed.)"
)
_HARTFORD_DOI = "https://doi.org/10.1103/PhysRevB.58.2487"
_SFE_EXP = {"Ag": 16.0, "Al": 166.0, "Cu": 45.0, "Ni": 125.0, "Pd": 180.0}


def _sfe_target(metal: str, value: float) -> StructuralTarget:
    return StructuralTarget(
        name="fcc_intrinsic_stacking_fault_energy",
        prediction_key="gamma_isf_annni",
        value=value,
        sigma_abs=max(5.0, 0.15 * value),
        unit="mJ/m^2",
        evidence="experiment_compilation",
        source=_HARTFORD_SOURCE,
        doi=_HARTFORD_DOI,
        temperature="ambient / source compilation",
        geometry="fcc intrinsic (111) fault; emulator uses ideal-close-packed HCP ANNNI",
        uncertainty_basis=(
            "15% objective sigma (5 mJ/m^2 floor) covers experimental scatter "
            "and the ANNNI-vs-explicit-fault approximation"
        ),
        notes="Direct experimental magnitude; no Tran-style rescaling is required.",
    )


TARGETS: Dict[str, List[StructuralTarget]] = {
    metal: [_sfe_target(metal, value)] for metal, value in _SFE_EXP.items()
}


def _add(metal: str, target: StructuralTarget) -> None:
    TARGETS.setdefault(metal, []).append(target)


# Additional experimental FCC SFE targets required by the poor-SFE refinement
# campaign.  These are kept explicit rather than folded into _SFE_EXP because
# their evidence and uncertainty bases differ from Hartford's uniform table.
#
# Weinberg's Table II reports Au = 43 +/- 11 erg/cm^2 (numerically identical to
# mJ/m^2) from the Kronmueller experimental compilation.  Li et al.'s explicit
# supercell DFT value (32.7 mJ/m^2) and experimental range (32--50) independently
# support that scale; importantly, their first-order ANNNI value is within ~5%
# of the explicit-supercell result for Au.
_add("Au", StructuralTarget(
    name="fcc_intrinsic_stacking_fault_energy",
    prediction_key="gamma_isf_annni",
    value=43.0,
    sigma_abs=11.0,
    unit="mJ/m^2",
    evidence="experimental_measurement_compilation",
    source=(
        "Weinberg, Canadian Journal of Physics 45, 1189 (1967), Table II; "
        "Au experimental compilation 43+/-11 erg/cm^2"
    ),
    doi="https://doi.org/10.1139/p67-087",
    temperature="room-temperature experimental compilation",
    geometry="fcc intrinsic (111) fault; emulator uses ideal-close-packed HCP ANNNI",
    uncertainty_basis=(
        "reported +/-11 experimental spread; Li et al. 2016 independently "
        "place explicit-supercell DFT at 32.7 and experiments at 32--50 mJ/m^2"
    ),
    notes=(
        "Li et al., doi:10.1088/0953-8984/28/39/395001, find first-order "
        "ANNNI within about 5% of their explicit-supercell Au SFE."
    ),
))


# Bolling, Hays & Wiedersich obtained 25 erg/cm^2 directly from the stage-III
# behaviour of zone-refined Pb single crystals over 4.2--273 K.  The objective
# sigma is deliberately much broader than the printed value: the experiment is
# an inference from work hardening, and our adopted Zhou/Pb vector shows a 19.6%
# first-order-ANNNI versus explicit M5 slab difference.
_add("Pb", StructuralTarget(
    name="fcc_intrinsic_stacking_fault_energy",
    prediction_key="gamma_isf_annni",
    value=25.0,
    sigma_abs=12.5,
    unit="mJ/m^2",
    evidence="primary_single_crystal_experiment",
    source=(
        "Bolling, Hays & Wiedersich, Acta Metallurgica 10, 185 (1962); "
        "stage-III deformation of zone-refined lead single crystals"
    ),
    doi="https://doi.org/10.1016/0001-6160(62)90115-3",
    temperature="4.2--273 K deformation study",
    geometry="fcc intrinsic fault inferred from stage-III work hardening; emulator uses ideal-close-packed HCP ANNNI",
    uncertainty_basis=(
        "50% objective sigma covers the indirect mechanical inference, "
        "temperature range, and observed 19.6% ANNNI-vs-explicit-slab mismatch"
    ),
))


# Pt is the known hard case for a first-order axial-Ising approximation.  Li et
# al. compile the 322 mJ/m^2 experiment and obtain 308.0 mJ/m^2 with a fully
# explicit fault supercell, but show that first-order ANNNI overestimates the
# latter by >15%.  Preserve the preferred experimental target and absorb that
# documented approximation error in the objective sigma.
_add("Pt", StructuralTarget(
    name="fcc_intrinsic_stacking_fault_energy",
    prediction_key="gamma_isf_annni",
    value=322.0,
    sigma_abs=48.3,
    unit="mJ/m^2",
    evidence="experiment_compilation_supported_by_primary_DFT_supercell",
    source=(
        "Li et al., Journal of Physics: Condensed Matter 28, 395001 (2016), "
        "Table III: experiment 322 and explicit-supercell DFT 308.0 mJ/m^2"
    ),
    doi="https://doi.org/10.1088/0953-8984/28/39/395001",
    temperature="experimental literature value; DFT corroboration at 0 K static",
    geometry="fcc intrinsic (111) fault; emulator uses ideal-close-packed HCP ANNNI",
    uncertainty_basis=(
        "15% objective sigma covers source scatter and Li et al.'s documented "
        ">15% first-order-ANNNI error for Pt"
    ),
    notes="Use explicit-fault validation for any final Pt claim; ANNNI is only the search surrogate.",
))


# Primary self-consistent LDA calculations.  Chan et al. relaxed the equation
# of state of each phase and used ideal c/a for HCP.  Table III gives both
# competitor gaps explicitly.  The broad 50--70 meV sigma acknowledges method
# age/functional scatter while retaining the physically important scale.
_CHAN_SOURCE = (
    "Chan, Vanderbilt, Louie & Chelikowsky, Phys. Rev. B 33, 7941 (1986), "
    "Table III"
)
_CHAN_DOI = "https://doi.org/10.1103/PhysRevB.33.7941"
for _metal, _fcc, _hcp, _sigma in (
    ("Mo", 0.410, 0.410, 0.050),
    ("W", 0.550, 0.600, 0.070),
):
    _add(_metal, StructuralTarget(
        name="fcc_minus_bcc_energy",
        prediction_key="phase_delta_fcc_minus_bcc",
        value=_fcc,
        sigma_abs=_sigma,
        unit="eV/atom",
        evidence="primary_DFT_LDA",
        source=_CHAN_SOURCE,
        doi=_CHAN_DOI,
        temperature="0 K static",
        geometry="each cubic phase relaxed to its equilibrium volume",
        uncertainty_basis="absolute objective sigma covering functional/method scatter",
    ))
    _add(_metal, StructuralTarget(
        name="ideal_hcp_minus_bcc_energy",
        prediction_key="phase_delta_hcp_cp_minus_bcc",
        value=_hcp,
        sigma_abs=_sigma,
        unit="eV/atom",
        evidence="primary_DFT_LDA",
        source=_CHAN_SOURCE,
        doi=_CHAN_DOI,
        temperature="0 K static",
        geometry="HCP fixed at ideal c/a and relaxed in volume; BCC fully relaxed",
        uncertainty_basis="absolute objective sigma covering functional/method scatter",
    ))


# Cr needs a magnitude target as well as the native-BCC sign guard.  A
# full-potential LAPW/LDA calculation puts relaxed FCC Cr about 0.4 eV/atom
# above relaxed BCC Cr.  An independent PAW/GGA equation-of-state study gives
# E_FCC(NM)=-9.1224 and E_BCC(AFM)=-9.5245 eV/atom, i.e. 0.4021 eV/atom, so the
# older result is not an isolated method artifact.  The deliberately broad
# 60 meV sigma covers magnetic-state and functional uncertainty.  We do not
# fit an HCP gap here: the corroborating HCP calculation does not establish the
# exact fixed-ideal-c/a geometry used by phase_delta_hcp_cp_minus_bcc.
_add("Cr", StructuralTarget(
    name="fcc_minus_bcc_energy",
    prediction_key="phase_delta_fcc_minus_bcc",
    value=0.400,
    sigma_abs=0.060,
    unit="eV/atom",
    evidence="primary_DFT_LDA_corroborated_GGA",
    source=(
        "Mattheiss & Hamann, Phys. Rev. B 33, 823 (1986); corroborated by "
        "Yang, Wang, Liu & Zhong, arXiv:2108.06379 (2021), Table 1"
    ),
    doi="https://doi.org/10.1103/PhysRevB.33.823",
    temperature="0 K static",
    geometry="FCC and BCC each relaxed to its equilibrium volume; AFM BCC reference",
    uncertainty_basis=(
        "60 meV absolute objective sigma covering functional and magnetic-state scatter"
    ),
    notes=(
        "The corroborating PAW/GGA EOS energies imply 0.4021 eV/atom. HCP is "
        "report-only until its c/a protocol is proven identical to the shared "
        "ideal-close-packed branch."
    ),
))


# Fe has an experimental thermodynamic estimate, so it supersedes the authors'
# PBE value (156 meV).  The paper explicitly reports 60 meV/atom from a
# low-temperature extrapolation and 9 meV/atom at 1185 K.  The larger 20 meV
# objective sigma records that this is an extrapolated metastable-phase value.
_add("Fe", StructuralTarget(
    name="fcc_minus_bcc_energy",
    prediction_key="phase_delta_fcc_minus_bcc",
    value=0.060,
    sigma_abs=0.020,
    unit="eV/atom",
    evidence="experimental_thermodynamic_extrapolation",
    source=(
        "Fu & Singh, Phys. Rev. Lett. 121, 207201 (2018), Table I/text; "
        "low-temperature estimate from assessed calorimetry/thermodynamics"
    ),
    doi="https://doi.org/10.1103/PhysRevLett.121.207201",
    temperature="low-temperature extrapolation (paper also reports 9 meV/atom at 1185 K)",
    geometry="relaxed ferromagnetic BCC reference; metastable FCC thermodynamic branch",
    uncertainty_basis="20 meV objective sigma for extrapolation and magnetic-state ambiguity",
))


# The allotropic transformation enthalpy is the closest direct experimental
# constraint on the tiny Co HCP/FCC splitting.  It is not falsely labelled a
# 0 K measurement: the sigma covers mapping the finite-T transformation
# enthalpy to this static energy objective.
_add("Co", StructuralTarget(
    name="fcc_minus_hcp_energy",
    prediction_key="phase_delta_fcc_minus_hcp_free",
    value=0.00519,
    sigma_abs=0.0010,
    unit="eV/atom",
    evidence="experimental_transformation_enthalpy_proxy",
    source=(
        "Bauer et al., Philosophical Magazine 91, 437 (2011): DSC "
        "HCP->FCC enthalpy 501+/-7 J/mol (converted with 1 eV/atom = 96485 J/mol)"
    ),
    doi="https://doi.org/10.1080/14786435.2010.525541",
    temperature="DSC allotropic transition near 690 K; used as a static-gap proxy",
    geometry="FCC and free-c/a HCP equilibrium branches",
    uncertainty_basis="1 meV objective sigma includes finite-temperature-to-0 K model mismatch",
    notes="The independent room-temperature HCP I2 SFE (~31+/-5 mJ/m^2) is report-only: it requires DHCP/SPT energies, not a two-phase ANNNI shortcut.",
))


# These values are particularly strong provenance for the Daw--Baskes resamples:
# they are the experimental inputs of the original family paper.  Table I says
# explicitly that the 0.06 eV bcc-fcc number is derived from a model of
# experimental binary phase diagrams.  A 25% sigma reflects that indirect route.
_DB_SOURCE = (
    "Daw & Baskes, Phys. Rev. B 29, 6443 (1984), Table I; experimental "
    "bcc-fcc value derived from a model of experimental binary phase diagrams"
)
for _metal in ("Ni", "Pd"):
    _add(_metal, StructuralTarget(
        name="bcc_minus_fcc_energy",
        prediction_key="phase_delta_bcc_minus_fcc",
        value=0.060,
        sigma_abs=0.015,
        unit="eV/atom",
        evidence="experiment_informed_phase_diagram_model",
        source=_DB_SOURCE,
        doi="https://doi.org/10.1103/PhysRevB.29.6443",
        temperature="phase-diagram model / effective 0 K lattice stability",
        geometry="relaxed BCC minus relaxed FCC",
        uncertainty_basis="25% objective sigma for the indirect phase-diagram derivation",
    ))


def get_structural_targets(metal: str) -> List[StructuralTarget]:
    """Return a copy so callers cannot mutate the curated registry."""

    return list(TARGETS.get(metal, ()))


def _validate() -> None:
    seen = set()
    for metal, targets in TARGETS.items():
        for target in targets:
            ident = (metal, target.name)
            if ident in seen:
                raise ValueError(f"duplicate structural target {ident}")
            seen.add(ident)
            if not target.prediction_key or target.sigma_abs <= 0.0:
                raise ValueError(f"invalid structural target {ident}: {target}")


_validate()
