"""
campaign/boxes.py
==================
Sobol-sampling parameter boxes (lower/upper bound per parameter) for the
21-run campaign:

    Zhou       (ZW2004)              14 params x 16 metals
    ZFS        (Zhou-Foster-Sills)   28 params x  3 metals  (Fe, Ni, Cr)
    DawBaskes  (Daw-Baskes 1984)      7 params x  2 metals  (Ni, Pd)

Johnson is deliberately excluded (see wiki/Johnson-Oh 1989 Rebuild.md +
sessions/2026-07-17 ... .md: its parameters ARE its properties -- there is
nothing to explore).

THIS FILE OWNS ONLY box construction. It does not implement Sobol sampling,
does not touch emulators/, properties_core.py, parameters/*.csv or tests/ --
it only *reads* parameters/eam_*.csv to find the published center of each box.

--------------------------------------------------------------------------
THE RULE (single sentence): every box is [center*(1-w), center*(1+w)] where
w is a per-parameter fractional half-width, DEFAULT_HALF_WIDTH = 0.10 (this
project's existing +-10% precedent -- see wiki "Widened-box confirmation
Bayesian" / memory note widen_confirm_bayesian.md), overridable per
(family, metal, param) via HALF_WIDTH_OVERRIDES, with two exceptions:

  1. Parameters whose published center is EXACTLY 0 (a fractional width around
     0 is a zero-width degenerate box) get an ABSOLUTE half-width instead
     (ZERO_CENTER_ABS_HALF_WIDTH). This hits exactly two cells in this
     campaign: ZFS eps for Ni, and ZFS f1 for every metal (see below).
  2. HARD PHYSICAL FLOORS/CEILINGS (below) clip the box on whichever side
     physics forbids crossing, regardless of what the fractional rule would
     otherwise produce.

Widened-box precedent for WHY the default is not always enough: a prior
+-10% widened-prior re-run (Ta_b5, jobs 6341568-6341574) found Ta's `beta`
and `lamda` pile at the +10% high rail with a monotone decile rise to ~26%
of posterior mass -- i.e. +-10% was too tight for those two specific
(family=Zhou, metal=Ta) cells. We do not have a Sobol re-run to re-derive a
better number here, so we pre-emptively widen exactly those two cells to
+-25% (documented, not silently guessed) rather than repeat the same
under-coverage. Every other (family, metal, param) cell uses the default
until a similar rail is observed.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Dict, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
_PARAMS_DIR = os.path.join(_REPO_ROOT, "parameters")

# ---------------------------------------------------------------------------
# PARAM_NAMES -- copied verbatim from the emulator source (not re-derived):
#   emulators/eam_emulator_Zhou.py            :103  (CrEAM_Bulk.PARAM_NAMES)
#   emulators/eam_emulator_ZhouFosterSills.py :109  (module-level PARAM_NAMES)
#   emulators/eam_emulator_DawBaskes.py       :227  (DawBaskesEAM.PARAM_NAMES)
# Verified by hand against those files 2026-07-17; lengths asserted in
# __main__ below so a future emulator edit that changes the signature trips
# an assertion here instead of silently drifting.
# ---------------------------------------------------------------------------
ZHOU_PARAM_NAMES: Tuple[str, ...] = (
    "rhoe", "alpha", "beta", "A", "B", "lamda", "kappa",
    "Fn3", "F2", "Fe", "etha", "rhom", "lattice_x", "fe",
)
ZFS_PARAM_NAMES: Tuple[str, ...] = (
    "fn0", "fn1", "fn2", "fn3",
    "f0", "f1", "f2", "f3",
    "fe0", "fe1", "fe2",
    "eta",
    "rho_e", "rho_n", "rho_m",
    "s1", "s2",
    "Eb", "alpha", "beta", "r0", "rho_0",
    "Xdens",
    "rs", "r0_cut",
    "eps", "lam", "delta",
)
DAWBASKES_PARAM_NAMES: Tuple[str, ...] = (
    "a0_init", "Z_043", "Z_065", "Z_071", "F_05", "F_10", "F_20",
)

# CSV column name -> PARAM_NAMES entry, where they differ (DawBaskes only;
# Zhou's and ZFS's CSV headers already match PARAM_NAMES exactly, verified
# against parameters/eam_Zhou.csv and parameters/eam_zhoufostersills.csv
# header rows).
_DAWBASKES_CSV_COL = {
    "a0_init": "a0_ref",   # Newton-solve start; CSV calls it a0_ref
    "Z_043": "Z_043", "Z_065": "Z_065", "Z_071": "Z_071",
    "F_05": "F_05", "F_10": "F_10", "F_20": "F_20",
}

ZHOU_METALS = ["Fe", "Mo", "Ta", "W", "Cu", "Ag", "Au", "Ni", "Pd", "Pt",
               "Al", "Pb", "Mg", "Co", "Ti", "Zr",
               # --- EXTENSION metals (no published Zhou params; added to test the
               # form's reach). 4 bcc + 4 fcc + 4 hcp (Eu/Yb/Gd rare-earth). Their
               # CSV rows in eam_Zhou.csv carry CLASS-MEDIAN param centers so
               # _load_csv_centers can build a (nominal) box; campaign runs pass an
               # explicit wide box via --box-from seeds_new_ext/wide_box_<M>.json.
               "V", "Nb", "Cr", "Eu",                    # bcc
               "Rh", "Ir", "Th", "Yb",                    # fcc
               "Be", "Ru", "Re", "Gd"]                    # hcp
ZFS_METALS = ["Fe", "Ni", "Cr"]
DAWBASKES_METALS = ["Ni", "Pd"]

FAMILY_PARAM_NAMES = {
    "Zhou": ZHOU_PARAM_NAMES,
    "ZFS": ZFS_PARAM_NAMES,
    "DawBaskes": DAWBASKES_PARAM_NAMES,
}
FAMILY_METALS = {
    "Zhou": ZHOU_METALS,
    "ZFS": ZFS_METALS,
    "DawBaskes": DAWBASKES_METALS,
}
FAMILY_CSV = {
    "Zhou": os.path.join(_PARAMS_DIR, "eam_Zhou.csv"),
    "ZFS": os.path.join(_PARAMS_DIR, "eam_zhoufostersills.csv"),
    "DawBaskes": os.path.join(_PARAMS_DIR, "eam_dawbaskes.csv"),
}

# ---------------------------------------------------------------------------
# THE TUNABLE KNOB (single number, per-parameter overridable below).
# ---------------------------------------------------------------------------
DEFAULT_HALF_WIDTH = 0.10

# Absolute (not fractional) half-width used ONLY when a published center is
# exactly 0.0, where a fractional box collapses to zero width. Chosen as
# "same order of magnitude as the smallest nonzero values this family's
# fitted parameters actually take" (ZFS eps is -0.02 for Fe/Cr, so 1e-2 gives
# Ni's box comparable scale to its sibling metals' nonzero values) rather
# than an arbitrary epsilon.
ZERO_CENTER_ABS_HALF_WIDTH = 1e-2

# Parameters that are fixed CONSTRAINTS of the functional form rather than
# free per-element fit results -- verified by every metal in the family
# sharing the identical published value (not a coincidence of the fit).
# These get a much narrower absolute band: wide enough to satisfy the
# strict lower<upper self-check, narrow enough that Sobol cannot wander
# into functional-form variants the original paper never validated.
# `None` for f1 means "every metal in the family", since f1=0 is universal.
FIXED_CONSTRAINT_ABS_HALF_WIDTH = {
    ("Zhou", None, "rhom"): 1e-3,   # rhom==0.500000 for all 16 Zhou metals
                                     # (parameters/eam_Zhou.csv, verified);
                                     # this is the branch-3 matching fraction
                                     # rho_l = rhom*rho_e baked into ZW2004's
                                     # functional form (Eq. A6/A7 boundary),
                                     # not a per-metal fit result.
    ("Zhou", "Mg", "kappa"): 1e-3,   # kappa==0.5, lamda==1.0 for ALL FOUR hcp
    ("Zhou", "Co", "kappa"): 1e-3,   # Zhou metals (Mg/Co/Ti/Zr), verified in
    ("Zhou", "Ti", "kappa"): 1e-3,   # parameters/eam_Zhou.csv -- unlike
    ("Zhou", "Zr", "kappa"): 1e-3,   # bcc/fcc rows where kappa/lamda DO vary
    ("Zhou", "Mg", "lamda"): 1e-3,   # per metal and are genuine fit results.
    ("Zhou", "Co", "lamda"): 1e-3,
    ("Zhou", "Ti", "lamda"): 1e-3,
    ("Zhou", "Zr", "lamda"): 1e-3,
    ("Zhou", "Be", "kappa"): 1e-3,   # EXTENSION hcp metals: same class constants
    ("Zhou", "Ru", "kappa"): 1e-3,   # (kappa=0.5, lamda=1.0) as the 4 production
    ("Zhou", "Re", "kappa"): 1e-3,   # hcp metals -- pin them the same way for the
    ("Zhou", "Gd", "kappa"): 1e-3,   # nominal boxes.py box (campaign uses an
    ("Zhou", "Be", "lamda"): 1e-3,   # explicit wide box via --box-from that also
    ("Zhou", "Ru", "lamda"): 1e-3,   # pins these two).
    ("Zhou", "Re", "lamda"): 1e-3,
    ("Zhou", "Gd", "lamda"): 1e-3,
    ("ZFS", None, "f1"): 1e-6,       # f1==0 exactly for Fe/Ni/Cr (verified);
                                     # required by Eq. 6 (p.6): F'(rho_e)=0.
                                     # Structural constraint, not a fit datum.
}

# Per-(family, metal, param) fractional half-width overrides. Anything not
# listed here uses DEFAULT_HALF_WIDTH.
HALF_WIDTH_OVERRIDES: Dict[Tuple[str, str, str], float] = {
    # Ta_b5 rail (see module docstring): +-10% was demonstrably too tight for
    # these two cells in a real widened-prior re-run. Pre-emptive fix, not a
    # guess -- this project's own prior evidence for exactly this cell.
    ("Zhou", "Ta", "beta"): 0.25,
    ("Zhou", "Ta", "lamda"): 0.25,
}

# ---------------------------------------------------------------------------
# ASYMMETRIC per-(family, metal, param) half-widths -- widen ONE side only.
# Format: (family, metal, param) -> (low_w, high_w). The box becomes
#   [center - low_w*|center|, center + high_w*|center|].
# When present this OVERRIDES the symmetric fractional rule (and any
# HALF_WIDTH_OVERRIDES entry) for that exact cell; floors/ceilings still clip.
#
# Provenance (user directive 2026-07-17, after the 2M/param Sobol run
# job 6409274 tasks 1/3 = Zhou Mo/W completed): "any parameter flagged with a
# best-fit move >8% from the published ZW2004 center gets +3% more room
# (10% -> 13%) ON THE SIDE IT MOVED TOWARD, for both metals, resubmit."
# DIRECTION is by VALUE, not by the printed %-change sign: W's Fn3 %chg reads
# "+10%" only because its center is negative -- the fitted value went MORE
# negative (toward the LOWER bound), so Fn3's widened side is the LOW side.
# Best-fit values, |move|, and the rail they approached (center*(1 -+ 0.10)):
#   Mo rhoe  +8.46% up   -> high 0.13   (best 31.838, +10% rail 32.289)
#   Mo beta  -8.92% down -> low  0.13   (best  4.077, -10% rail  4.029)
#   Mo A     +9.55% up   -> high 0.13   (best  0.7765, +10% rail 0.7797)
#   Mo lamda +8.21% up   -> high 0.13   (best  0.2979, +10% rail 0.3028)
#   Mo etha  -8.31% down -> low  0.13   (best  0.7252, -10% rail 0.7118)
#   W  rhoe +10.00% up   -> high 0.13   (best 40.958, ON the +10% rail 40.958)
#   W  Fn3  down(val)    -> low  0.13   (best -4.8756, ON the -10% rail -4.8757)
#   W  F2    +8.69% up   -> high 0.13   (best  0.7195, +10% rail 0.7281)
#   W  etha  -9.77% down -> low  0.13   (best  0.5258, -10% rail 0.5244)
# fe (Mo -7.90%, W -7.13%) is NOT flagged (|move| < 8%). etha is provably
# non-identifiable (note above) so its widening is harmless but inconsequential
# -- included only because it mechanically clears the 8% threshold.
ASYM_HALF_WIDTH_OVERRIDES: Dict[Tuple[str, str, str], Tuple[float, float]] = {
    ("Zhou", "Mo", "rhoe"):  (0.10, 0.13),
    ("Zhou", "Mo", "beta"):  (0.13, 0.10),
    ("Zhou", "Mo", "A"):     (0.10, 0.13),
    ("Zhou", "Mo", "lamda"): (0.10, 0.13),
    ("Zhou", "Mo", "etha"):  (0.13, 0.10),
    ("Zhou", "W",  "rhoe"):  (0.10, 0.13),
    ("Zhou", "W",  "Fn3"):   (0.13, 0.10),
    ("Zhou", "W",  "F2"):    (0.10, 0.13),
    ("Zhou", "W",  "etha"):  (0.13, 0.10),
}

# ---------------------------------------------------------------------------
# HARD PHYSICAL FLOORS / CEILINGS.
# Format: (family, param) -> (floor, ceiling); either side may be None.
# Applies to every metal in the family unless a (family, metal, param) entry
# also exists in FIXED_CONSTRAINT_ABS_HALF_WIDTH (that already pins the box
# so narrowly the floor/ceiling is moot).
# ---------------------------------------------------------------------------
_POS = 1e-6  # "must stay strictly positive" epsilon floor

ZHOU_FLOORS_CEILINGS = {
    # rhoe: equilibrium electron density -- a density, must stay positive.
    "rhoe": (_POS, None),
    # lattice_x: literally the lattice constant (re = lattice_x*sqrt(3)/2 for
    # bcc, structure-dependent factor otherwise) -- a length, must stay > 0.
    "lattice_x": (_POS, None),
    # alpha, beta: Born-Mayer-style exponential DECAY rates in phi(r). If
    # either goes <=0 the corresponding term stops decaying with r (grows or
    # flattens instead), which is not a fit variant, it's a different
    # (unbounded) functional form entirely.
    "alpha": (_POS, None),
    "beta": (_POS, None),
    # A, B: prefactors of the repulsive (A) and attractive (B) Born-Mayer
    # terms in phi(r) = A*exp(...)/(...) - B*exp(...)/(...). The MINUS sign
    # between them is what makes B's term attractive; if A or B crosses zero
    # the repulsive/attractive roles invert and the pair potential can become
    # unbounded below at short range. Both are positive in all 16 published
    # rows (parameters/eam_Zhou.csv) -- floor at 0 preserves that structure.
    "A": (0.0, None),
    "B": (0.0, None),
    # fe: electron density function value at r=re -- density magnitude,
    # must stay positive (all 16 published rows are positive).
    "fe": (_POS, None),
    # Fn3, F2, Fe(embed-const), etha: embedding-function coefficients; sign
    # varies genuinely across the 16 metals (e.g. Fn3 is negative for Cu but
    # positive for Pt) -- no physical floor/ceiling applies.
    # etha: SEE THE NON-IDENTIFIABILITY NOTE BELOW. No floor -- sampling it
    # wide (including sign flips) is harmless, just uninformative.
}

# etha is provably NON-IDENTIFIABLE from equilibrium properties (a0, E_coh,
# C11, C12, C44 all shift <0.005% across a FULL SIGN FLIP of W's etha --
# verified this project, see param_identifiability_ABLEK memory note). This
# is not "fixed" here and should not be: sampling it over the default +-10%
# box is physically harmless (it does not create an unbound or ill-posed
# model) and a wide box costs nothing except that etha will not be
# constrained by the fit -- a data statement, not a bug to chase.

ZFS_FLOORS_CEILINGS = {
    "rho_e": (_POS, None),   # equilibrium density -- must stay positive
    "rho_n": (_POS, None),   # branch-1/2 density boundary -- positive
    "rho_m": (_POS, None),   # branch-2/3 density boundary -- positive
    "alpha": (_POS, None),   # pair-potential exponential decay rate
    "beta": (_POS, None),    # pair-potential exponential decay rate
    "r0": (_POS, None),      # equilibrium pair spacing -- a length
    "rho_0": (_POS, None),   # density-function prefactor -- positive
    # Xdens IS beta_II by construction (Eq. 5 reuses the pair beta; see
    # eam_emulator_ZhouFosterSills.py:184-191, "a gate asserts Xdens==beta
    # for every row"). It is NOT an independently free parameter -- it is
    # DERIVED. We still expose a box (the strict self-check below requires
    # lower<upper for every PARAM_NAMES entry), but pin it to the SAME
    # numeric bounds as beta so an independent Sobol draw at least stays on
    # the same scale. *** THE ACTUAL SOBOL DRIVER MUST SET Xdens := beta
    # AFTER DRAWING, NOT SAMPLE IT INDEPENDENTLY, OR THE Xdens==beta
    # INVARIANT WILL BREAK. *** This cannot be enforced by a box alone --
    # flagged here, not fixed here (out of this file's scope).
    "Xdens": (_POS, None),
    "rs": (_POS, None),      # inner cutoff-switch radius -- a length
    "r0_cut": (_POS, None),  # outer cutoff radius -- a length
    # rs < r0_cut is a REQUIRED ORDERING (the erfc switch runs from rs to
    # r0_cut; Eq. 4). Independent +-10% boxes on rs and r0_cut can overlap
    # (verified for Fe: rs in [4.23,5.16], r0_cut in [5.04,6.16] -- a small
    # window where a rs draw could exceed an r0_cut draw). A box format
    # cannot express a joint (rs < r0_cut) constraint by construction --
    # *** THE SOBOL DRIVER MUST REJECT/RESAMPLE ANY POINT WHERE rs >=
    # r0_cut ***. Flagged, not fixable here.
    "lam": (_POS, None),     # Eq.(3) Gaussian inverse-width -- must be
                             # positive for exp(-lam*(r-delta)^2) to be a
                             # decaying (not diverging) Gaussian.
    "delta": (0.0, None),    # Eq.(3) Gaussian center -- a position
                             # (distance from the origin), kept non-negative.
    # Eb: the paper's own construction makes phi(r0) == Eb exactly (see
    # eam_emulator_ZhouFosterSills.py:169, "phi(r0)=Eb ... a Morse-like well
    # of depth Eb"), i.e. Eb is a WELL DEPTH and must stay negative (a
    # positive Eb would make r0 a potential-energy BARRIER, not a bound
    # minimum). All 3 published rows are negative. Ceiling at -eps.
    "Eb": (None, -_POS),
    # eps: Gaussian amplitude in Eq.(3); genuinely 0 for Ni, -0.02 for Fe/Cr
    # (a real physical value, not a structural constraint) -- no
    # floor/ceiling, but Ni's center of exactly 0 goes through the
    # ZERO_CENTER_ABS_HALF_WIDTH path above, not a fractional width.
}

DAWBASKES_FLOORS_CEILINGS = {
    "a0_init": (_POS, None),  # Newton-solve start for the equilibrium
                              # lattice constant -- a length, must be > 0.
                              # NOTE: this is only a SOLVER SEED, not a fit
                              # parameter (see eam_emulator_DawBaskes.py:62,
                              # "Newton start ... not a potential param").
                              # Sampling it widely only affects how many
                              # Newton iterations converge, not the physics;
                              # kept at the default fractional width anyway
                              # since a bad seed just costs solver robustness,
                              # never correctness (the equilibrium a0 the
                              # solver converges to depends on Z(r)/rho^a(r),
                              # not on a0_init).
    "Z_043": (0.0, None),     # Z(r) is a decreasing screened-charge function
    "Z_065": (0.0, None),     # from Z(0)=atomic number to Z(0.85 a0)=0; all
    "Z_071": (0.0, None),     # 3 knots are positive in both published rows
                              # (Ni, Pd) -- floor at 0 keeps that structure
                              # (phi=e^2 Z(r)^2/r does not itself require
                              # Z>=0 since it is squared, but a spline that
                              # crosses zero between knots can oscillate
                              # unphysically; keeping all three knots >=0
                              # avoids that).
    # F_05, F_10, F_20: embedding-function VALUES at 3 density knots -- all
    # negative in both published rows (bonding contribution), but embedding
    # functions in general EAM are not sign-constrained (can turn positive
    # at high density, representing electronic repulsion) -- no floor set.
}

FAMILY_FLOORS_CEILINGS = {
    "Zhou": ZHOU_FLOORS_CEILINGS,
    "ZFS": ZFS_FLOORS_CEILINGS,
    "DawBaskes": DAWBASKES_FLOORS_CEILINGS,
}


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------
def _load_csv_centers(family: str) -> Dict[str, Dict[str, float]]:
    """Return {metal: {param_name: center_value}} read from parameters/eam_*.csv."""
    path = FAMILY_CSV[family]
    param_names = FAMILY_PARAM_NAMES[family]
    col_map = _DAWBASKES_CSV_COL if family == "DawBaskes" else {n: n for n in param_names}
    out: Dict[str, Dict[str, float]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            el = row["element"]
            if el not in FAMILY_METALS[family]:
                continue
            out[el] = {name: float(row[col_map[name]]) for name in param_names}
    missing = set(FAMILY_METALS[family]) - set(out)
    if missing:
        raise ValueError(f"{family}: CSV {path} is missing rows for {missing}")
    return out


@dataclass(frozen=True)
class Box:
    lower: float
    upper: float
    center: float
    half_width_kind: str  # "fractional" | "absolute_zero_center" | "fixed_constraint"


def _build_box(family: str, metal: str, param: str, center: float) -> Box:
    floors_ceilings = FAMILY_FLOORS_CEILINGS[family]

    # 1. fixed-constraint absolute band (checked before the zero-center rule,
    #    since e.g. rhom=0.5 is not itself zero but is still a constraint).
    fc_key_specific = (family, metal, param)
    fc_key_wild = (family, None, param)
    if fc_key_specific in FIXED_CONSTRAINT_ABS_HALF_WIDTH:
        hw = FIXED_CONSTRAINT_ABS_HALF_WIDTH[fc_key_specific]
        lower, upper = center - hw, center + hw
        kind = "fixed_constraint"
    elif fc_key_wild in FIXED_CONSTRAINT_ABS_HALF_WIDTH:
        hw = FIXED_CONSTRAINT_ABS_HALF_WIDTH[fc_key_wild]
        lower, upper = center - hw, center + hw
        kind = "fixed_constraint"
    # 2. zero-center absolute band
    elif center == 0.0:
        lower, upper = -ZERO_CENTER_ABS_HALF_WIDTH, ZERO_CENTER_ABS_HALF_WIDTH
        kind = "absolute_zero_center"
    # 3. asymmetric fractional rule (widen one side only) -- takes precedence
    #    over the symmetric rule for the listed cells.
    elif (family, metal, param) in ASYM_HALF_WIDTH_OVERRIDES:
        w_lo, w_hi = ASYM_HALF_WIDTH_OVERRIDES[(family, metal, param)]
        lower = center - w_lo * abs(center)
        upper = center + w_hi * abs(center)
        kind = "fractional_asym"
    # 4. default fractional rule, with per-cell (symmetric) override
    else:
        w = HALF_WIDTH_OVERRIDES.get((family, metal, param), DEFAULT_HALF_WIDTH)
        delta = w * abs(center)
        lower, upper = center - delta, center + delta
        kind = "fractional"

    # 5. hard physical floor/ceiling clip (overrides whatever came out above,
    #    on whichever side is specified).
    floor, ceiling = floors_ceilings.get(param, (None, None))
    if floor is not None and lower < floor:
        lower = floor
    if ceiling is not None and upper > ceiling:
        upper = ceiling

    if not (lower < upper):
        raise ValueError(
            f"{family}/{metal}/{param}: degenerate box [{lower}, {upper}] "
            f"(center={center}) -- floor/ceiling clipped it to zero width"
        )
    return Box(lower=lower, upper=upper, center=center, half_width_kind=kind)


def build_all_boxes() -> Dict[str, Dict[str, Dict[str, Box]]]:
    """Return {family: {metal: {param: Box}}} for all 21 (family, metal) pairs."""
    out: Dict[str, Dict[str, Dict[str, Box]]] = {}
    for family in FAMILY_PARAM_NAMES:
        centers = _load_csv_centers(family)
        out[family] = {}
        for metal in FAMILY_METALS[family]:
            out[family][metal] = {
                p: _build_box(family, metal, p, centers[metal][p])
                for p in FAMILY_PARAM_NAMES[family]
            }
    return out


# Built once at import time -- BOXES[family][metal][param] -> Box
BOXES = build_all_boxes()


# ---------------------------------------------------------------------------
# Self-check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    n_pairs = 0
    n_params_total = 0
    n_fixed_constraint = 0
    n_zero_center = 0
    n_floor_clipped = 0

    expected_lengths = {"Zhou": 14, "ZFS": 28, "DawBaskes": 7}

    print(f"{'family':10} {'metal':4} {'n_params':>8} {'len==expected':>14}")
    for family, metals in BOXES.items():
        expected = expected_lengths[family]
        assert len(FAMILY_PARAM_NAMES[family]) == expected, (
            f"{family} PARAM_NAMES length {len(FAMILY_PARAM_NAMES[family])} != {expected}"
        )
        for metal, box_dict in metals.items():
            n_pairs += 1
            assert set(box_dict) == set(FAMILY_PARAM_NAMES[family]), (
                f"{family}/{metal}: box params {set(box_dict)} != "
                f"PARAM_NAMES {set(FAMILY_PARAM_NAMES[family])}"
            )
            assert len(box_dict) == expected, (
                f"{family}/{metal}: {len(box_dict)} params, expected {expected}"
            )
            for pname, box in box_dict.items():
                n_params_total += 1
                assert box.lower < box.upper, (
                    f"{family}/{metal}/{pname}: lower={box.lower} !< upper={box.upper}"
                )
                if box.half_width_kind == "fixed_constraint":
                    n_fixed_constraint += 1
                elif box.half_width_kind == "absolute_zero_center":
                    n_zero_center += 1
            print(f"{family:10} {metal:4} {expected:8d} {'OK':>14}")

    print()
    print(f"Total (family, metal) pairs      : {n_pairs}  (expected 16+3+2=21)")
    assert n_pairs == 21, f"expected 21 (family,metal) pairs, got {n_pairs}"
    print(f"Total parameter boxes            : {n_params_total}")
    print(f"  fixed-constraint (narrow) boxes: {n_fixed_constraint}")
    print(f"  zero-center (absolute) boxes   : {n_zero_center}")
    print(f"  fractional (default/override)  : "
          f"{n_params_total - n_fixed_constraint - n_zero_center}")
    print()
    print("All boxes well-formed (lower < upper) and PARAM_NAMES lengths verified. PASS")
