"""
campaign/targets.py
====================
Per-metal LITERATURE / EXPERIMENT targets for the 21-run Sobol campaign
(Zhou x16, ZFS x3, DawBaskes x2 -- see campaign/boxes.py for the exact
(family, metal) roster).

THIS IS THE OPPOSITE CONVENTION FROM THIS PROJECT'S SEC-4 FIDELITY AUDIT.
The audit (communication_paper/paper.tex Sec 4, wiki/VFE vs NIST and
Experiment.md) asks "does potential X reproduce ITS OWN paper's published
numbers?" -- a fidelity check, near-tautological for whatever the potential
was fit to. This file asks a different question: "what does INDEPENDENT
LITERATURE (experiment, or DFT literature distinct from the fitting paper)
say the property actually is?" -- the number a Sobol/Bayesian re-fit should
be scored against. The two numbers often agree closely (that's expected --
most EAM papers fit to real experimental data) but are not the same thing,
and for at least one family (ZFS, see below) they visibly disagree.

THIS FILE OWNS ONLY target data + a self-check. It does not touch
emulators/, properties_core.py, parameters/*.csv, tests/, wiki/, Home.md --
parameters/eam_*.csv is *read* (never written) purely as one candidate
data source, cross-checked against independently-opened sources before
being trusted (see PROVENANCE NOTES below).

--------------------------------------------------------------------------
FORMAT CHOICE (.py module, not .json+loader): matches the sibling
campaign/boxes.py convention already established in this repo (dataclasses
built at import time, a __main__ self-check, no separate loader/schema
layer to keep in sync). Values are plain Python literals so they are
diffable in `git log -p` the same way boxes.py's are.

--------------------------------------------------------------------------
TIER VOCABULARY (required on every Target):
  "primary"   -- read directly from an opened primary paper/PDF this
                 project's sessions can point to (page/table cited).
  "nist"      -- NIST Interatomic Potentials Repository (an independent
                 CODE-PATH cross-check, not literature ground truth --
                 ipr1 vs ipr2 decks of the SAME potential can disagree
                 materially, e.g. Pt VFE 1.557 vs 1.427 eV; always state
                 which deck).
  "websearch" -- corroborated via WebSearch/WebFetch this session (or a
                 verified prior session), not from an opened primary PDF.
                 This is the tier for MOST elastic-constant/lattice/VFE
                 numbers below -- disclosed honestly, not dressed up.
  "NOT_FOUND" -- genuinely not locatable. A correct, required answer;
                 never replaced with a guess.

RELAXED FIELD (VFE only): "true" | "false" | "unknown". Mishin (2001)
documents that within ONE paper, one EAM parameterization can target
RELAXED vacancy formation energy while a different parameterization in
the same paper targets UNRELAXED -- so this is tracked PER (family, metal)
pair, never assumed constant across a family.

--------------------------------------------------------------------------
PROVENANCE NOTES (read this before trusting any single number):

1. Zhou (ZW2004) CSV `rep_a0/rep_E_coh/rep_C11/rep_C12/rep_C44/rep_B`
   columns in parameters/eam_Zhou.csv ARE genuine literature/experimental
   fit-target values (not the potential's own fitted OUTPUT) -- spot-
   checked this session: Fe rep_C11/C12/C44 = 229.653/135.503/116.763 GPa
   vs an independently WebSearched Simmons & Wang-consistent value of
   228.1/135.0/113.2 GPa (<3% agreement); Ni/Pd rep_* cross-validate to
   <1% against the INDEPENDENTLY-sourced DawBaskes CSV `rep_*` (which
   itself carries an explicit rep_source = "Table I 'Expt.' column (the
   fit inputs)"). Used as one input source below, tier="websearch".

2. ZFS (ZhouFosterSills2018) CSV `rep_*` columns are EXPLICITLY NOT
   literature values -- the CSV's own `notes` field says so in plain
   language: "rep_* from paper Table III MS predictions" (MS = the
   potential's own molecular-statics OUTPUT), and for Ni the notes go
   further: "For fcc Ni the paper states MS elastics 'exactly match the
   experimental values' ... unlike bcc Fe/Cr where MS != exp." This was
   verified directly against that CSV file this session. CONCRETE PROOF
   this matters: ZFS's own rep_C11 for Fe is 336.5 GPa -- 47% higher than
   the real experimental bcc-Fe C11 (~228-230 GPa, confirmed independently
   twice below). ZFS's rep_* for Fe/Cr are therefore EXCLUDED as a source
   here; Fe uses the Zhou-family canonical value instead (same real metal,
   shared across families by design -- see FAMILY_METALS overlap), and Cr
   uses independently-sourced literature (see CR_NOTES below).

3. A dedicated background research pass (agent a10c97330e2e157c5, 140 tool
   uses, ~1.5M tokens of live WebSearch/WebFetch) independently re-derived
   a0/E_coh/C11/C12/C44/B for all 17 metals from named historical papers
   (Featherston & Neighbours 1963 for Mo/Ta/W, read via an archive.org OCR
   of the original thesis -- ** the Mo ROW of that read is REFUTED, see note 6 **;
   Ledbetter & Naimon 1974 for Cu; Simmons & Wang
   1971 reproductions for Ag/Au/Ni/Pd/Pt/Al/Pb; Landolt-Bornstein III/13a
   via Steinle-Neumann et al. arXiv:cond-mat/9904431 for Co; CRC Handbook
   for bulk moduli). Cross-checked against (1) above metal-by-metal --
   agreement is excellent for Fe/Ta/W/Cu/Al/Pd (<5%), moderate for
   Mo/Ni/Ag/Pb (5-13%, disclosed per-metal below), and Pt/Mg/Co/Cr show
   the largest spreads (12-25%, disclosed). Where the two sources
   disagree, the value with the more specific, independently-opened
   citation is used as primary and the other is kept in `notes`.

4. Fe VACANCY FORMATION ENERGY CITATION CORRECTION: the pre-existing wiki
   (wiki/VFE vs NIST and Experiment.md) attributes Fe's 1.4-1.75 eV
   experimental VFE range to "Korhonen, Puska & Nieminen, PRB 51, 9526
   (1995), Table III". This is WRONG -- Korhonen et al. explicitly scope
   their own paper to SIX bcc metals (V, Cr, Nb, Mo, Ta, W) and SIX fcc
   metals (Ni, Cu, Pd, Ag, Pt, Au); Fe appears in NEITHER list (confirmed
   via WebSearch of the paper's own stated scope). A related paper,
   Korzhavyi et al., PRB 59, 11693 (1999), WAS opened directly this
   session (curl + pdftotext -layout on the DTU-hosted PDF, since WebFetch
   could not parse its FlateDecode compression) -- its Table IV lists
   Fe(p)=2.65 eV (fcc, LSGF-ASA1M) and Fe(p)/Fe(f)=1.30/2.25 eV (bcc,
   LSGF-ASA1M), but EVERY column in that table is a CALCULATED value
   (LSGF-ASA1M = the paper's own method; FP = OTHER groups' full-potential
   calculations) -- there is no experimental numeric column for Fe in that
   paper's text, only a graphical Fig. 1 ("crosses" = experimental data,
   not tabulated). So Korzhavyi 1999 cannot supply a citable Fe
   experimental number either. The 1.4-1.75 eV RANGE ITSELF remains
   independently corroborated (WebSearch this session): positron-
   annihilation studies report 1.4 +/- 0.1 eV (alpha-Fe) / 1.7 +/- 0.2 eV
   (gamma-Fe) and 1.60 +/- 0.10 eV (alpha-Fe) / 1.40 +/- 0.15 eV (gamma-Fe)
   via the coincidence-count-rate technique, and 2.0 +/- 0.2 eV via a
   carbon-vacancy-pair trapping method (ScienceDirect, "Determination of
   the ferromagnetic vacancy-formation enthalpy in alpha-iron..."). Fe's
   VFE entry below is therefore kept at 1.4-1.75 eV but RE-ATTRIBUTED to
   the positron-annihilation literature, NOT Korhonen 1995.

5. [RESOLVED 2026-07-17 -- superseded by note 6; retained because the
   REASONING below is still correct about why Cr is hard, and because the
   adjudicating source it says is missing did exist all along, locally.]
   Cr ELASTIC CONSTANTS (C11/C12/C44) ARE GENUINELY UNRESOLVED AT ROOM
   TEMPERATURE, not just under-searched. The background research agent
   (note 3) explicitly reports "NOT FOUND (RT)" for all three after
   extensive search, with only a 4.2 K alternative located (Palmer & Lee
   1971 via Bienvenu, Fu & Clouet 2021 arXiv:2105.09651: C11=394,
   C12=88, C44=104 GPa -- NOT room temperature, disclosed only as
   context). Independently, this session's own WebSearches surfaced TWO
   MUTUALLY INCONSISTENT RT figures attributed (loosely) to Bolef & de
   Klerk 1963 -- one path returned C11~347-351/C44~100 GPa (ultrasonic,
   RUS-SC methods), another returned C11=428/C12=51/C44=96 GPa -- a >20%
   spread on C11 alone, with no single source openable to adjudicate.
   This is consistent with Cr being explicitly called out by Korzhavyi
   et al. 1999 as one of the metals ("Ti, Cr, Fe, Nb, Mo, and Re") where
   "the agreement between theory and experiment is rather poor," and with
   Cr's Neel antiferromagnetic transition (311 K) sitting essentially AT
   room temperature, producing genuine measurement-condition-dependent
   scatter in the literature itself. Cr's C11/C12/C44 are therefore marked
   NOT_FOUND here rather than forcing a false-precision number; a0, E_coh
   and the CRC-tabulated aggregate bulk modulus ARE solid and populated.

6. ** 2026-07-17: Cr RESOLVED and Mo CORRECTED, both from sources that were
   on local disk the whole time. ** The user directed a check of
   PEUQSE_Runs/literature_data/ and CG_EAM_Vault/ -- neither had been
   consulted when this file was written, and between them they settle both
   open questions that notes 3 and 5 spent a research agent and ~1.5M tokens
   of WebSearch failing to settle:

   (a) Cr (note 5): literature_data/metals_literature_tidy.csv carries TWO
       independent curated primary rows -- Bolef & de Klerk 1963 Phys. Rev.
       129, 1063 -> 350/67/100 and Simmons & Wang 1971 -> 350/68/101. These
       ADJUDICATE the "mutually inconsistent" pair note 5 could not resolve:
       the ~347-351 cluster is real and doubly-sourced; the rival C11=428
       figure appears in NO curated row and is dropped. Note 5's physics
       reasoning (Neel transition at 311 K ~ RT) was right about WHY Cr
       scatters, and its refusal to guess was right -- it just lacked the
       local file. Cr now: 350/67.8/101, B derived = 161.87.

   (b) Mo: the archive.org OCR read in note 3 (428.25/172.43/121.65) is
       REFUTED. CG_EAM_Vault/Results/Bulk Modulus Target Consistency.md shows
       the parent CG project ALREADY made this correction on 2026-06-23 and
       validated it in production; the vault also quarantines a contaminated
       rival row (450/172.9/125) as "our CG target values, NOT FN1963" --
       circular, and the lineage the refuted numbers sit in. Mo now:
       464/163/109, B derived = 263.33.

   THE DISCRIMINATOR that settled (b) -- worth remembering, it is reusable:
   Mo, Ta and W all came from the SAME OCR read of the SAME F&N table (the
   paper is "Elastic Constants of Tantalum, Tungsten, and Molybdenum"). Against
   the vault's F&N values, W agrees to 0.01-0.25% and Ta to ~2%, but Mo alone
   diverged -7.7%/+5.8%/+11.6%. A sound read of a table matches on ALL its
   rows; one row diverging while its neighbours match is a per-row misread, not
   a source disagreement. When a multi-row source is in doubt, check the rows
   you are NOT arguing about -- they calibrate the read.

   ALSO: an advisor gate independently "re-verified" the refuted Mo triple as
   "arithmetic exact" (428.25 == the C_L column identity of 440.77/172.43/121.65).
   It was exact -- and irrelevant. Internal arithmetic self-consistency of a
   triple is NOT evidence that the triple is what the source printed; a
   consistently-misread row stays consistent. Do not mistake a self-consistency
   check for a source check.

   LESSON (cost: one research agent, ~1.5M tokens, and a wrong Mo target that
   would have shipped): CHECK LOCAL PROJECT DATA BEFORE THE WEB. Same class as
   wiki/Local Literature Holdings.md ("check literature/ before declaring a
   paper inaccessible"). The parent project had already solved both of these.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
_PARAMS_DIR = os.path.join(_REPO_ROOT, "parameters")

NOT_FOUND = "NOT_FOUND"
TIERS = ("primary", "nist", "websearch", "franken_v3", "NOT_FOUND")
# "franken_v3": cell from paper_quality/TARGETS_V2/FRANKEN_TARGETS.csv (2026-08-28): three
# independent builders reconciled, automated review adversarial review, compiler rulings, Tran 2016
# database check. Each cell's CSV row carries the full provenance; the Target here keeps a
# shortened source, the state label and the CSV's relative sigma (informational).
# Which registry is live is chosen by EAM_TARGET_SET (default "franken_v3"; "legacy" restores
# the hand-curated dicts below unchanged). See the FRANKEN block after the VFE section.
RELAXED_VALUES = ("true", "false", "unknown")


@dataclass(frozen=True)
class Target:
    """One sourced number. value=None <=> tier == NOT_FOUND."""
    value: Optional[float]
    unit: str
    tier: str
    source: str
    notes: str = ""
    sigma_rel: Optional[float] = None   # CSV-stated relative uncertainty (franken_v3 only); driver.py owns loss sigmas

    def __post_init__(self) -> None:
        if self.tier not in TIERS:
            raise ValueError(f"bad tier {self.tier!r}")
        if self.tier == "NOT_FOUND":
            if self.value is not None:
                raise ValueError("NOT_FOUND target must have value=None")
        else:
            if self.value is None:
                raise ValueError(f"tier {self.tier!r} target must have a value")


@dataclass(frozen=True)
class VFETarget(Target):
    """Vacancy-formation-energy target: carries the extra relaxed flag,
    tracked per (family, metal) -- see module docstring point 4/Mishin2001."""
    relaxed: str = "unknown"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.relaxed not in RELAXED_VALUES:
            raise ValueError(f"bad relaxed flag {self.relaxed!r}")


def not_found(unit: str, notes: str = "") -> Target:
    return Target(value=None, unit=unit, tier="NOT_FOUND", source="", notes=notes)


def vfe_not_found(notes: str = "") -> "VFETarget":
    return VFETarget(value=None, unit="eV", tier="NOT_FOUND", source="", notes=notes,
                      relaxed="unknown")


# ---------------------------------------------------------------------------
# Family / metal roster -- the 21-pair PRODUCTION set. boxes.py's ZHOU_METALS
# additionally lists 12 EXTENSION metals (V/Nb/Cr/Eu/Rh/Ir/Th/Yb/Be/Ru/Re/Gd)
# so the driver can build search boxes for them; those are kept OUT of the
# rosters here on purpose, so the strict production invariants below (0 bulk
# NOT_FOUND, 0 VFE NOT_FOUND, 21 pairs) stay exact. Extension targets live in
# the separate EXT_* registry lower in this file and are reached via get_*.
ZHOU_METALS = ["Fe", "Mo", "Ta", "W", "Cu", "Ag", "Au", "Ni", "Pd", "Pt",
               "Al", "Pb", "Mg", "Co", "Ti", "Zr"]
ZFS_METALS = ["Fe", "Ni", "Cr"]
DAWBASKES_METALS = ["Ni", "Pd"]
FAMILY_METALS = {"Zhou": ZHOU_METALS, "ZFS": ZFS_METALS, "DawBaskes": DAWBASKES_METALS}

# Union of every real metal appearing anywhere in the campaign (17 distinct
# metals across the 21 (family, metal) pairs -- Fe/Ni/Cr/Pd shared).
ALL_METALS = sorted(set(ZHOU_METALS) | set(ZFS_METALS) | set(DAWBASKES_METALS))
assert ALL_METALS == sorted(["Fe", "Mo", "Ta", "W", "Cu", "Ag", "Au", "Ni", "Pd",
                              "Pt", "Al", "Pb", "Mg", "Co", "Ti", "Zr", "Cr"])

HCP_METALS = {"Mg", "Co", "Ti", "Zr"}
CUBIC_METALS = set(ALL_METALS) - HCP_METALS
BULK_PROPS = ("a0", "E_coh", "C11", "C12", "C44", "bulk_modulus")


# ---------------------------------------------------------------------------
# Bulk lattice/elastic targets (a0 in Angstrom, E_coh in eV/atom [negative =
# bound, matching this project's existing sign convention in
# parameters/eam_*.csv rep_E_coh], C11/C12/C44/bulk_modulus in GPa).
#
# Primary source per metal noted inline; "cf. Zhou-CSV" / "cf. DB-CSV" marks
# where the independently-opened background-agent number and the (already
# cross-validated, see docstring note 1) Zhou/DawBaskes CSV rep_* columns
# were compared -- agreement noted, disagreement disclosed, never hidden.
# Sentinel: for a CUBIC metal, B is NOT an independent target -- it is fixed exactly by
# B = (C11 + 2*C12)/3 (Voigt = Reuss = Hill all agree; C44 does not enter). Storing a
# separately-sourced B alongside C11/C12 OVER-DETERMINES the fit: if the three numbers come
# from inconsistent sources no force field can hit all three at once, and the residual shows
# up as a fake "modulus floor". Writing _DERIVE_B here makes _derive_cubic_B() fill it in
# below, so the identity holds BY CONSTRUCTION and cannot silently drift.
#
# This implements a standing directive of the parent CG project (user, 2026-06-23, recorded in
# CG_EAM_Vault/Results/Bulk Modulus Target Consistency.md): "Never target B independently...
# set bulk_modulus = (C11 + 2*C12)/3. This guarantees self-consistency automatically and
# removes a spurious DOF." That project measured the payoff: fixing Eu's single inconsistent B
# target collapsed its bulk error from a fake ~10% floor to ~0% (8000+ basins <=1%).
# It also matches what the emulator itself computes -- eam_common.py:1057, B=(C11+2*C12)/3.
#
# HCP metals (Mg/Co/Ti/Zr) are correctly EXEMPT: Zhou routes hcp to _elastic_constants_hcp,
# where Voigt B needs C13/C33 as well, so B is genuinely independent information there.
_DERIVE_B = "__DERIVE_B__"

BULK_TARGETS: Dict[str, Dict[str, object]] = {
    "Fe": {
        "a0": Target(2.856, "Ang", "primary",
                     "Davey 1925 (a0); cf. Zhou-CSV rep_a0=2.8660 -- 0.1% agreement",
                     "bcc, room temperature"),
        "E_coh": Target(-4.28, "eV", "primary",
                         "Kittel ISSP 8th ed. cohesive-energy table; cf. Zhou-CSV rep_E_coh=-4.290",
                         ""),
        "C11": Target(230.0, "GPa", "primary",
                       "Simmons & Wang 1971/75 via MIT OCW 12.108 Lec.9; cf. Zhou-CSV rep_C11=229.653",
                       "independent WebSearch spot-check this session: 228.1 GPa -- 3-way agreement <1%"),
        "C12": Target(135.0, "GPa", "primary",
                       "Simmons & Wang 1971/75 via MIT OCW 12.108 Lec.9; cf. Zhou-CSV rep_C12=135.503",
                       "independent spot-check: 135.0 GPa -- exact agreement"),
        "C44": Target(117.0, "GPa", "primary",
                       "Simmons & Wang 1971/75 via MIT OCW 12.108 Lec.9; cf. Zhou-CSV rep_C44=116.763",
                       "independent spot-check: 113.2 GPa -- within 3%"),
        "bulk_modulus": _DERIVE_B,  # was 170.0 GPa (CRC-via-Wikipedia aggregate); now derived
    },
    "Mo": {
        "a0": Target(3.142, "Ang", "primary", "Davey 1925 (a0); cf. Zhou-CSV rep_a0=3.1501", "bcc"),
        "E_coh": Target(-6.82, "eV", "primary", "Kittel ISSP; cf. Zhou-CSV rep_E_coh=-6.810", ""),
        # CORRECTED 2026-07-17. This row previously held 428.25/172.43/121.65, read from an
        # archive.org OCR of an F&N thesis scan. That read is REFUTED on four independent lines:
        #  1. CG_EAM_Vault/Results/Bulk Modulus Target Consistency.md records that the parent CG
        #     project already made exactly this correction on 2026-06-23 and validated it in
        #     production: "Mo: C11 446.2->464, C12 159.2->163, C44 110->109, B->263.33
        #     (Featherston 1963 room-T exp; old 446 a non-experimental outlier; data median
        #     C11=470.95 confirms). FREE WIN -- 1676 basins <=5%, best bulk 1.3%."
        #  2. PEUQSE_Runs/literature_data (two independent agents, reconciled + Opus-verified)
        #     gives F&N 1963 -> 464/163/109, self-consistent with its own printed B=263.
        #     The vault also QUARANTINES a contaminated rival row (450/172.9/125): "these are our
        #     CG target values, NOT FN1963" -- i.e. circular. The refuted 172.43/121.65 sits in
        #     that contaminated lineage, not in F&N's.
        #  3. Provenance discriminator (this session): Mo, Ta and W all came from the SAME OCR read
        #     of the SAME F&N table (the paper is "Elastic Constants of Tantalum, Tungsten, and
        #     Molybdenum"). Against the vault's F&N values, W agrees to 0.01-0.25% and Ta to ~2%,
        #     but Mo alone diverged -7.7%/+5.8%/+11.6%. A sound read matches on all three rows;
        #     this is a per-row misread of Mo, NOT a genuine source disagreement.
        #  4. Zhou-CSV rep_* (independent code path) sits 1.7% from 464 but 6.5% from 428.25.
        # Corroborated by Materials Project mp-129 DFT (472/158/106) -- kept as context only,
        # since experiment outranks DFT per the project's target-setting principles.
        "C11": Target(464.0, "GPa", "primary",
                       "Featherston & Neighbours 1963, Phys. Rev. 130, 1324 (exp. ultrasonic, room-T), "
                       "via PEUQSE_Runs/literature_data + CG_EAM_Vault applied-target record",
                       "Zhou-CSV rep_C11=456.300 -- 1.7% agreement (was 6.5% under the refuted OCR read)"),
        "C12": Target(163.0, "GPa", "primary", "Featherston & Neighbours 1963, ibid.",
                       "Zhou-CSV rep_C12=167.400 -- 2.7% agreement"),
        "C44": Target(109.0, "GPa", "primary", "Featherston & Neighbours 1963, ibid.",
                       "Zhou-CSV rep_C44=115.300 -- 5.8%. NOTE the Zhou emulator's own 7-shell "
                       "truncation carries a disclosed ~1.9% error on Mo C44 specifically -- "
                       "inflate sigma_C44 for Mo rather than chasing this residual."),
        "bulk_modulus": _DERIVE_B,  # -> (464.0 + 2*163.0)/3 = 263.33; see _derive_cubic_B()
    },
    "Ta": {
        "a0": Target(3.306, "Ang", "websearch", "background-agent pull; cf. Zhou-CSV rep_a0=3.3025", "bcc"),
        "E_coh": Target(-8.10, "eV", "primary", "Kittel ISSP; cf. Zhou-CSV rep_E_coh=-8.090", ""),
        "C11": Target(260.91, "GPa", "primary", "Featherston & Neighbours 1963, ibid.",
                       "Zhou-CSV rep_C11=262.587 -- <1% agreement"),
        "C12": Target(157.43, "GPa", "primary", "Featherston & Neighbours 1963, ibid.",
                       "Zhou-CSV rep_C12=157.737 -- <1% agreement"),
        "C44": Target(81.82, "GPa", "primary", "Featherston & Neighbours 1963, ibid.",
                       "Zhou-CSV rep_C44=82.329 -- <1% agreement"),
        "bulk_modulus": _DERIVE_B,  # was 200.0 GPa (CRC-via-Wikipedia aggregate); now derived
    },
    "W": {
        "a0": Target(3.155, "Ang", "websearch", "background-agent pull; cf. Zhou-CSV rep_a0=3.1648", "bcc"),
        "E_coh": Target(-8.90, "eV", "primary", "Kittel ISSP; cf. Zhou-CSV rep_E_coh=-8.760", ""),
        "C11": Target(524.62, "GPa", "primary", "Featherston & Neighbours 1963, ibid.",
                       "Zhou-CSV rep_C11=522.500 -- <1% agreement"),
        "C12": Target(204.53, "GPa", "primary", "Featherston & Neighbours 1963, ibid.",
                       "Zhou-CSV rep_C12=204.200 -- <1% agreement"),
        "C44": Target(160.72, "GPa", "primary", "Featherston & Neighbours 1963, ibid.",
                       "Zhou-CSV rep_C44=160.800 -- <1% agreement"),
        "bulk_modulus": _DERIVE_B,  # was 310.0 GPa (CRC-via-Wikipedia aggregate); now derived
    },
    "Cu": {
        "a0": Target(3.597, "Ang", "websearch", "background-agent pull; cf. Zhou-CSV rep_a0=3.6147", "fcc"),
        "E_coh": Target(-3.49, "eV", "primary", "Kittel ISSP; cf. Zhou-CSV rep_E_coh=-3.540", ""),
        "C11": Target(168.4, "GPa", "primary", "Ledbetter & Naimon 1974 (J. Phys. Chem. Ref. Data 3, 897)",
                       "Zhou-CSV rep_C11=169.989 -- <1% agreement"),
        "C12": Target(121.4, "GPa", "primary", "Ledbetter & Naimon 1974, ibid.",
                       "Zhou-CSV rep_C12=122.225 -- <1% agreement"),
        "C44": Target(75.4, "GPa", "primary", "Ledbetter & Naimon 1974, ibid.",
                       "Zhou-CSV rep_C44=75.927 -- <1% agreement"),
        "bulk_modulus": _DERIVE_B,  # was 140.0 GPa (CRC-via-Wikipedia aggregate); now derived
    },
    "Ag": {
        "a0": Target(4.079, "Ang", "websearch", "background-agent pull; cf. Zhou-CSV rep_a0=4.0896", "fcc"),
        "E_coh": Target(-2.95, "eV", "websearch", "background-agent pull (knowledgedoor.com); cf. Zhou-CSV rep_E_coh=-2.850",
                         "3% spread, disclosed"),
        "C11": Target(131.5, "GPa", "websearch", "Simmons & Wang 1971 reproduction (jakubmikula.com)",
                       "Zhou-CSV rep_C11=124.459 -- 5.6% lower, disclosed"),
        "C12": Target(97.3, "GPa", "websearch", "Simmons & Wang 1971 reproduction (jakubmikula.com)",
                       "Zhou-CSV rep_C12=93.779 -- 3.7% lower"),
        "C44": Target(51.1, "GPa", "websearch", "Simmons & Wang 1971 reproduction (jakubmikula.com)",
                       "Zhou-CSV rep_C44=46.150 -- 10.7% lower, disclosed"),
        "bulk_modulus": _DERIVE_B,  # was 100.0 GPa (CRC-via-Wikipedia aggregate); now derived
    },
    "Au": {
        "a0": Target(4.065, "Ang", "websearch", "background-agent pull; cf. Zhou-CSV rep_a0=4.0801", "fcc"),
        "E_coh": Target(-3.81, "eV", "websearch", "background-agent pull; cf. Zhou-CSV rep_E_coh=-3.930", ""),
        "C11": Target(191.0, "GPa", "websearch",
                       "Simmons & Wang 1971, alt. reproduction (MIT OCW table); cf. Zhou-CSV rep_C11=186.378 (2.4% closer to this alt. value)",
                       "GENUINE CROSS-SOURCE DISCREPANCY: one jakubmikula.com reproduction of "
                       "'Simmons & Wang 1971' gives C11=201/C12=170/C44=46 GPa, an MIT OCW table "
                       "attributed to the SAME handbook gives 191/162/42 -- the latter is closer "
                       "to the Zhou-CSV literature value and is used here; disclosed, not resolved"),
        "C12": Target(162.0, "GPa", "websearch", "Simmons & Wang 1971, alt. reproduction (MIT OCW table)",
                       "Zhou-CSV rep_C12=157.343 -- 3% agreement; other repro gives 170"),
        "C44": Target(42.0, "GPa", "websearch", "Simmons & Wang 1971, alt. reproduction (MIT OCW table)",
                       "Zhou-CSV rep_C44=42.071 -- essentially exact; other repro gives 46"),
        "bulk_modulus": _DERIVE_B,  # was 180.0 GPa (CRC-via-Wikipedia aggregate); now derived
    },
    "Ni": {
        "a0": Target(3.499, "Ang", "websearch", "background-agent pull; cf. Zhou/DawBaskes CSV rep_a0=3.5195/3.52", "fcc"),
        "E_coh": Target(-4.44, "eV", "websearch", "background-agent pull; cf. Zhou/DawBaskes rep_E_coh=-4.450/-4.45", "excellent 3-way agreement"),
        "C11": Target(261.0, "GPa", "websearch", "Simmons & Wang 1971 reproduction (jakubmikula.com)",
                       "Zhou-CSV rep_C11=247.294, DawBaskes-CSV rep_C11=246.5 (the latter two agree with "
                       "EACH OTHER to <0.3%, both ~5.5% below this value) -- real literature scatter, disclosed"),
        "C12": Target(151.0, "GPa", "websearch", "Simmons & Wang 1971 reproduction (jakubmikula.com)",
                       "Zhou/DawBaskes CSV rep_C12=147.504/147.3 -- ~2.5% lower"),
        "C44": Target(132.0, "GPa", "websearch", "Simmons & Wang 1971 reproduction (jakubmikula.com)",
                       "Zhou/DawBaskes CSV rep_C44=124.953/124.7 -- ~5.6% lower"),
        "bulk_modulus": _DERIVE_B,  # was 180.0 GPa (CRC-via-Wikipedia aggregate); now derived
    },
    "Pd": {
        "a0": Target(3.859, "Ang", "websearch", "background-agent pull; cf. Zhou/DawBaskes rep_a0=3.8903/3.89", "fcc"),
        "E_coh": Target(-3.89, "eV", "websearch", "background-agent pull; cf. Zhou/DawBaskes rep_E_coh=-3.910/-3.91", "excellent agreement"),
        "C11": Target(232.0, "GPa", "websearch", "Simmons & Wang 1971 reproduction (jakubmikula.com)",
                       "Zhou/DawBaskes CSV rep_C11=234.240/234.1 -- <1% agreement, 3-way corroborated"),
        "C12": Target(176.0, "GPa", "websearch", "Simmons & Wang 1971 reproduction (jakubmikula.com)",
                       "Zhou/DawBaskes CSV rep_C12=175.934/176.1 -- <1% agreement"),
        "C44": Target(71.2, "GPa", "websearch", "Simmons & Wang 1971 reproduction (jakubmikula.com)",
                       "Zhou/DawBaskes CSV rep_C44=71.359/71.2 -- essentially exact"),
        "bulk_modulus": _DERIVE_B,  # was 180.0 GPa (CRC-via-Wikipedia aggregate); now derived
    },
    "Pt": {
        "a0": Target(3.912, "Ang", "websearch", "background-agent pull; cf. Zhou-CSV rep_a0=3.9200", "fcc"),
        "E_coh": Target(-5.84, "eV", "websearch", "background-agent pull; cf. Zhou-CSV rep_E_coh=-5.770", ""),
        "C11": Target(358.0, "GPa", "websearch", "Simmons & Wang 1971 reproduction (jakubmikula.com)",
                       "Zhou-CSV rep_C11=347.700 -- 3% agreement (background agent itself flagged this "
                       "table's overall reliability as uncertain because its Au entry disagreed with an "
                       "alt. reproduction; C11/C12/C44 for Pt specifically DO cross-validate against Zhou-CSV)"),
        "C12": Target(253.0, "GPa", "websearch", "Simmons & Wang 1971 reproduction (jakubmikula.com)",
                       "Zhou-CSV rep_C12=251.200 -- <1% agreement"),
        "C44": Target(77.5, "GPa", "websearch", "Simmons & Wang 1971 reproduction (jakubmikula.com)",
                       "Zhou-CSV rep_C44=76.600 -- <2% agreement"),
        "bulk_modulus": _DERIVE_B,  # was 230.0 GPa (CRC-via-Wikipedia aggregate); now derived
    },
    "Al": {
        "a0": Target(4.046, "Ang", "websearch", "background-agent pull; cf. Zhou-CSV rep_a0=4.0502", "fcc"),
        "E_coh": Target(-3.39, "eV", "primary", "Kittel ISSP; cf. Zhou-CSV rep_E_coh=-3.580 (5.6% higher, disclosed)", ""),
        "C11": Target(114.0, "GPa", "websearch", "Simmons & Wang 1971 reproduction (jakubmikula.com)",
                       "Zhou-CSV rep_C11=106.992 -- 6.6% lower"),
        "C12": Target(62.0, "GPa", "websearch", "Simmons & Wang 1971 reproduction (jakubmikula.com)",
                       "Zhou-CSV rep_C12=60.481 -- 2.4% lower"),
        "C44": Target(28.3, "GPa", "websearch",
                       "Kamm & Alers 1964 (J. Appl. Phys. 35, 327), room-temperature single crystal; "
                       "CORRECTED 2026-07-19 (was 32.0, a 0K-ish high value)",
                       "two independent research agents (agy + web-fcc) both returned 28.2-28.3 GPa "
                       "for RT Al C44; matches Zhou-CSV rep_C44=28.296 to <0.1% -- the old 32.0 was "
                       "the outlier, forcing a fake 13% elastic gap the potential cannot close"),
        "bulk_modulus": _DERIVE_B,  # was 76.0 GPa (CRC-via-Wikipedia aggregate); now derived
    },
    "Pb": {
        "a0": Target(4.920, "Ang", "websearch", "background-agent pull; cf. Zhou-CSV rep_a0=4.9494", "fcc"),
        "E_coh": Target(-2.03, "eV", "websearch", "background-agent pull; cf. Zhou-CSV rep_E_coh=-2.020", "excellent agreement"),
        "C11": Target(49.6, "GPa", "websearch",
                       "Waldorf & Alers 1962 (J. Appl. Phys. 33, 3266), room-temperature single "
                       "crystal; CORRECTED 2026-07-19 (was 55.6, a low-T value)",
                       "two independent research agents (agy + web-fcc) both returned ~49.6 GPa for "
                       "RT Pb C11; matches Zhou-CSV rep_C11=49.644 to <0.1%"),
        "C12": Target(45.4, "GPa", "websearch", "Simmons & Wang 1971 reproduction (jakubmikula.com)",
                       "Zhou-CSV rep_C12=42.362 -- 7% lower. NOT in the 2026-07-19 correction set "
                       "(agents did not converge on a replacement); left as-is"),
        "C44": Target(14.95, "GPa", "websearch",
                       "Waldorf & Alers 1962, ibid., room-temperature single crystal; "
                       "CORRECTED 2026-07-19 (was 19.4, a low-T value)",
                       "two independent research agents both returned ~14.9-15.0 GPa for RT Pb C44; "
                       "matches Zhou-CSV rep_C44=14.974 to <0.2% -- the old 19.4 forced a fake 30% gap"),
        "bulk_modulus": _DERIVE_B,  # was 46.0 GPa (CRC-via-Wikipedia aggregate); now derived
    },
    "Mg": {
        "a0": Target(3.209, "Ang", "primary", "Arblaster 2018 (hcp a-lattice, via Wikipedia element page); cf. Zhou-CSV rep_a0=3.1969", "hcp"),
        "E_coh": Target(-1.51, "eV", "primary", "Kittel ISSP; cf. Zhou-CSV rep_E_coh=-1.550", ""),
        "C11": Target(58.601, "GPa", "websearch",
                       "parameters/eam_Zhou.csv rep_C11 (Zhou-family fit-input, internally Voigt-consistent -- see bulk_modulus)",
                       "background research agent explicitly could NOT confirm any Mg Cij via an opened "
                       "source this session (rejected an unverified 59.8/23.2/16.4 search-engine paraphrase "
                       "per its own 'must open a source' rule) -- genuine unresolved gap, using the "
                       "Zhou-CSV value as best available with this caveat attached"),
        "C12": Target(26.902, "GPa", "websearch", "parameters/eam_Zhou.csv rep_C12", "see C11 caveat"),
        "C44": Target(16.4, "GPa", "websearch",
                       "Slutsky & Garland 1957 (Phys. Rev. 107, 972), room-temperature single crystal; "
                       "CORRECTED 2026-07-19 (was 13.293, the Zhou-CSV fit-input, ~20% low)",
                       "independently cross-checked this session against the Slutsky & Garland 1957 "
                       "single-crystal set (C11 59.3 / C12 25.7 / C13 21.4 / C33 61.5 / C44 16.4 GPa); "
                       "web-hcp research agent returned C44~16.4-18.4, 16.4 is the primary-source value"),
        "bulk_modulus": Target(35.4, "GPa", "websearch",
                                "Voigt B from the Slutsky & Garland 1957 single-crystal Cij "
                                "(B_V=[2(C11+C12)+C33+4C13]/9 = 35.2 GPa); CORRECTED 2026-07-19 "
                                "(was 45.0, a CRC polycrystalline aggregate inconsistent with the Cij)",
                                "independently recomputed this session: B_V=35.2 from the S&G57 set -- "
                                "the old CRC 45.0 was 27% high vs the Voigt B its own Cij imply, a fake "
                                "modulus floor; Zhou-CSV rep_B=37.468 sits between"),
        "c_over_a": Target(1.6236, "ratio", "primary",
                            "Arblaster 2018 hcp Mg a=3.2094 c=5.2107 A -> c/a=1.6236 (near-ideal 1.6330)",
                            "hcp axial ratio; scored so the 2-D (a,c/a) relaxation is pulled to experiment "
                            "instead of the emulator's former pinned ideal sqrt(8/3)=1.6330"),
    },
    "Co": {
        "a0": Target(2.507, "Ang", "primary", "Arblaster 2018 (hcp a-lattice); cf. Zhou-CSV rep_a0=2.5048", "hcp, ferromagnetic"),
        "E_coh": Target(-4.39, "eV", "primary", "Kittel ISSP; cf. Zhou-CSV rep_E_coh=-4.410", ""),
        "C11": Target(306.0, "GPa", "primary",
                       "Landolt-Bornstein III/13a (Schober & Dederichs 1981), read via Steinle-Neumann, "
                       "Stixrude & Cohen 1999 (arXiv:cond-mat/9904431) Table II 'Ultrasonic Experiment'",
                       "Zhou-CSV rep_C11=271.393 -- 11.3% lower, disclosed (not reconciled)"),
        "C12": Target(165.0, "GPa", "primary", "Landolt-Bornstein III/13a, ibid.",
                       "Zhou-CSV rep_C12=163.605 -- <1% agreement"),
        "C44": Target(75.0, "GPa", "primary", "Landolt-Bornstein III/13a, ibid.",
                       "Zhou-CSV rep_C44=61.159 -- 18.4% lower, LARGEST spread for this metal, disclosed"),
        "bulk_modulus": Target(190.0, "GPa", "primary", "Landolt-Bornstein III/13a (exp. K0), ibid.",
                                "CRC alt. value 180 GPa; Zhou-CSV rep_B=199.534 (Voigt-computed) -- all "
                                "three within 10%"),
        "c_over_a": Target(1.6231, "ratio", "primary",
                            "Arblaster 2018 hcp Co a=2.5071 c=4.0695 A -> c/a=1.6231 (near-ideal 1.6330)",
                            "hcp axial ratio; scored so the 2-D (a,c/a) relaxation is pulled to experiment "
                            "instead of the emulator's former pinned ideal sqrt(8/3)=1.6330"),
    },
    "Ti": {
        "a0": Target(2.951, "Ang", "primary", "Arblaster 2018 (hcp a-lattice); cf. Zhou-CSV rep_a0=2.9405", "hcp"),
        "E_coh": Target(-4.85, "eV", "primary", "Kittel ISSP; cf. Zhou-CSV rep_E_coh=-4.870", ""),
        "C11": Target(161.608, "GPa", "websearch", "parameters/eam_Zhou.csv rep_C11",
                       "background research agent could not confirm via an opened source this session "
                       "(Fisher & Renken 1964, Phys. Rev. 135, A482, is the classic reference but was "
                       "not reachable) -- disclosed gap, using Zhou-CSV value"),
        "C12": Target(92.0, "GPa", "websearch",
                       "Fisher & Renken 1964 (Phys. Rev. 135, A482), room-temperature single crystal; "
                       "CORRECTED 2026-07-19 (was 75.052, the Zhou-CSV fit-input, ~19% low)",
                       "web-hcp research agent located Fisher & Renken 1964, the classic alpha-Ti "
                       "reference (C11 162.4 / C12 92.0 / C13 69.0 / C33 180.7 / C44 46.7 GPa); "
                       "independently cross-checked this session -- its Voigt B (107.3) matches the "
                       "existing Ti B target (110) to 3%, corroborating the set"),
        "C44": Target(46.7, "GPa", "websearch",
                       "Fisher & Renken 1964, ibid., room-temperature single crystal; "
                       "CORRECTED 2026-07-19 (was 33.632, the Zhou-CSV fit-input, ~39% low)",
                       "see C12 note -- same Fisher & Renken 1964 single-crystal set"),
        "bulk_modulus": Target(110.0, "GPa", "websearch", "CRC Handbook via Wikipedia data page",
                                "Zhou-CSV rep_B=103.904 (Voigt-computed, internally consistent with the "
                                "Cij above) -- 6% agreement, reasonably solid despite the Cij gap"),
        "c_over_a": Target(1.5873, "ratio", "primary",
                            "alpha-Ti a=2.9506 c=4.6835 A (Arblaster 2018) -> c/a=1.5873, WELL below ideal "
                            "1.6330 -- the largest hcp axial deviation in the roster",
                            "hcp axial ratio; scored so the 2-D (a,c/a) relaxation is pulled to experiment "
                            "instead of the emulator's former pinned ideal sqrt(8/3)=1.6330"),
    },
    "Zr": {
        "a0": Target(3.232, "Ang", "primary", "Arblaster 2018 (hcp a-lattice); cf. Zhou-CSV rep_a0=3.2082", "hcp"),
        "E_coh": Target(-6.25, "eV", "primary", "Kittel ISSP; cf. Zhou-CSV rep_E_coh=-6.360", ""),
        "C11": Target(142.400, "GPa", "websearch", "parameters/eam_Zhou.csv rep_C11",
                       "background research agent could not confirm via an opened source this session "
                       "(only inconsistent, unconfirmed search snippets found) -- disclosed gap"),
        "C12": Target(71.424, "GPa", "websearch", "parameters/eam_Zhou.csv rep_C12", "see C11 caveat"),
        "C44": Target(32.0, "GPa", "websearch",
                       "Fisher & Renken 1964 (Phys. Rev. 135, A482), room-temperature single crystal; "
                       "CORRECTED 2026-07-19 (was 25.008, the Zhou-CSV fit-input, ~22% low)",
                       "web-hcp research agent located Fisher & Renken 1964 alpha-Zr set "
                       "(C11 143.4 / C12 72.8 / C13 65.3 / C33 164.8 / C44 32.0 GPa); independently "
                       "cross-checked this session -- its Voigt B (95.4) matches the existing Zr B "
                       "target (95.083) to <0.4%, strongly corroborating the set"),
        "bulk_modulus": Target(95.083, "GPa", "websearch",
                                "parameters/eam_Zhou.csv rep_B (Voigt-computed from the Cij above)",
                                "independently cross-checked this session via WebSearch: reported "
                                "experimental range 92-102 GPa (single-crystal-derived); a separate, "
                                "much higher 160 GPa compression-EOS figure also circulates in the "
                                "literature and is NOT used here -- disclosed. No CRC aggregate B is "
                                "tabulated for Zr on the Wikipedia elastic-properties data page (checked "
                                "this session: entry absent)."),
        "c_over_a": Target(1.5929, "ratio", "primary",
                            "alpha-Zr a=3.2317 c=5.1476 A (Arblaster 2018) -> c/a=1.5929, below ideal 1.6330",
                            "hcp axial ratio; scored so the 2-D (a,c/a) relaxation is pulled to experiment "
                            "instead of the emulator's former pinned ideal sqrt(8/3)=1.6330"),
    },
    "Cr": {
        "a0": Target(2.885, "Ang", "primary", "Arblaster 2018 (via Wikipedia Chromium element page); "
                     "matches ZFS-CSV rep_a0=2.88 to 3 s.f. (uncontroversial, well-established value)", "bcc"),
        "E_coh": Target(-4.10, "eV", "primary", "Kittel ISSP; matches ZFS-CSV rep_E_coh=-4.094",
                         "NOTE: ZFS-CSV rep_* is elsewhere flagged as the potential's own MS output, not "
                         "literature, for THIS metal (see module docstring pt. 2) -- but a0/E_coh happen "
                         "to be well-established, uncontroversial numbers independently confirmed here, "
                         "so the close match is corroboration, not circularity"),
        # RESOLVED 2026-07-17 (was NOT_FOUND). The ~347-351 GPa cluster this session's
        # WebSearches saw "loosely attributed to Bolef & de Klerk 1963" is CONFIRMED by two
        # independent curated primary rows in PEUQSE_Runs/literature_data (compiled by two
        # agents, reconciled + Opus-verified -- see CG_EAM_Vault/Results/Literature Reference
        # Table.md): Bolef & de Klerk 1963, Phys. Rev. 129, 1063 -> 350/67/100, and Simmons &
        # Wang 1971 -> 350/68/101. The rival "428 GPa" figure appears in NO curated row and is
        # dropped. C12=67.8 is the reconciled value the parent CG project actually applied and
        # validated in production (vault: "V/Cr/Nb/Ta untouched (Bolef/Featherston room-T exp
        # + consistent)"); it sits inside the Bolef(67)-S&W(68) spread.
        # NOT Materials Project mp-90 (499/139/259): Cr is antiferromagnetic and DFT is
        # unreliable for it -- the vault flags this explicitly. Experiment wins per the
        # project's target-setting principle "Experimental > DFT".
        "C11": Target(350.0, "GPa", "primary",
                       "Bolef & de Klerk 1963, Phys. Rev. 129, 1063 (exp. ultrasonic, RT); "
                       "independently confirmed by Simmons & Wang 1971 (350) -- both via "
                       "PEUQSE_Runs/literature_data/metals_literature_tidy.csv",
                       "room temperature; ZFS-CSV rep_C11=427.8 still EXCLUDED (potential's own "
                       "MS fit output, not literature). Matches parent Cr_PEUQSE/UserSettings.py."),
        "C12": Target(67.8, "GPa", "primary",
                       "Bolef & de Klerk 1963 (67) / Simmons & Wang 1971 (68), reconciled to the "
                       "value the parent CG project applied and validated; see "
                       "CG_EAM_Vault/Results/Bulk Modulus Target Consistency.md audit table",
                       "room temperature; ZFS-CSV rep_C12=182.6 excluded (MS output, not literature)"),
        "C44": Target(101.0, "GPa", "primary",
                       "Simmons & Wang 1971 (101); Bolef & de Klerk 1963 gives 100 -- 1% spread, "
                       "via PEUQSE_Runs/literature_data/metals_literature_tidy.csv",
                       "room temperature; matches parent Cr_PEUQSE/UserSettings.py. "
                       "ZFS-CSV rep_C44=133.0 excluded (MS output, not literature)."),
        "bulk_modulus": _DERIVE_B,  # -> (350.0 + 2*67.8)/3 = 161.87; see _derive_cubic_B()
    },
}


def _check_bulk_targets() -> None:
    missing_metals = set(ALL_METALS) - set(BULK_TARGETS)
    if missing_metals:
        raise ValueError(f"BULK_TARGETS missing metals: {sorted(missing_metals)}")
    for metal, props in BULK_TARGETS.items():
        missing_props = set(BULK_PROPS) - set(props)
        if missing_props:
            raise ValueError(f"BULK_TARGETS[{metal}] missing properties: {sorted(missing_props)}")


_check_bulk_targets()


# ---------------------------------------------------------------------------
# Surface energies (J/m^2). Cubic metals: S100/S110/S111. HCP metals use the
# Miller-Bravais basal/prismatic facets (S0001, S10m10) since (100)/(110)/(111)
# are not the physically meaningful low-index facets for a hexagonal lattice.
#
# Source convention (matches this project's already-established sibling
# project surface_unified/src/build_surface_targets.py): mean(Vitos1998,
# Tran2016) for the 5 bcc metals with DUAL literature coverage (Fe, Mo, Ta,
# W, Cr); Tran2016-ONLY for the other 12 metals (single-source coverage --
# this asymmetry is a real, disclosed limitation, not smoothed over).
#
# Tran2016 numbers below were self-extracted THIS SESSION directly from the
# raw Dryad dataset underlying Tran et al., Sci. Data 3:160080 (2016)
# (DOI 10.5061/dryad.f2n6f, ground-state polymorph = minimum e_above_hull
# per metal) -- NOT recalled from training, pulled live via the Dryad REST
# API. Cross-validated against the sibling project's independently-derived
# Tran2016MP numbers for the 5 dual-coverage bcc metals: agreement to 3
# decimal digits on all 15 values (5 metals x 3 facets) -- strong mutual
# corroboration of both extractions.
SurfaceSet = Dict[str, Target]

_TRAN2016 = {  # (S100, S110, S111) J/m^2, or (S0001, S10m10) for hcp
    "Fe": (2.499285, 2.447094, 2.730021), "Mo": (3.181784, 2.797350, 2.962147),
    "Ta": (2.470786, 2.342068, 2.700187), "W": (3.953919, 3.228356, 3.465528),
    "Cu": (1.467679, 1.561012, 1.314153), "Ag": (0.810118, 0.866118, 0.772537),
    "Au": (0.860598, 0.827326, 0.741947), "Ni": (2.208421, 2.286246, 1.923548),
    "Pd": (1.525549, 1.573936, 1.338106), "Pt": (1.841610, 1.680641, 1.478738),
    "Al": (0.915130, 0.977128, 0.795266), "Pb": (0.284833, 0.331070, 0.253282),
    "Cr": (3.632294, 3.201335, 3.435750),
}
_TRAN2016_HCP = {  # (S0001, S10m10) J/m^2
    "Mg": (0.544806, 0.596701), "Co": (2.107861, 2.257036),
    "Ti": (2.152215, 2.219034), "Zr": (1.610151, 1.659649),
}
def _derive_cubic_B() -> None:
    """Replace every _DERIVE_B sentinel with B = (C11 + 2*C12)/3, in place.

    Runs at import. Enforces the exact cubic identity structurally, so a cubic
    metal's B target can never disagree with its own C11/C12 -- the defect this
    replaced, where every cubic B was a CRC-via-Wikipedia polycrystalline
    aggregate sourced independently of the Simmons&Wang / Featherston&Neighbours
    C11/C12 next to it. Measured spread of that defect when it was live:
    Pt -20.1%, Mo -12.7%, Ag -8.0%, Pd -7.5%, Pb -5.7%.

    Pt was the proof that this is not cosmetic: C11=358 and C12=253 FORCE
    B=288.0, so the CRC target of 230 was not merely inconsistent, it was
    STRUCTURALLY UNREACHABLE -- no parameter vector of any EAM form could have
    hit C11, C12 and B together. A Sobol+Adam run would have burned its whole
    budget pulling against an identity and reported the residual as a modulus
    floor.
    """
    for metal, props in BULK_TARGETS.items():
        if props.get("bulk_modulus") is not _DERIVE_B:
            continue
        if metal in HCP_METALS:
            raise AssertionError(
                f"{metal} is HCP: B is independent information there (Voigt B needs "
                f"C13/C33), so it must carry a sourced Target, not _DERIVE_B")
        c11, c12 = props["C11"], props["C12"]
        if c11.value is None or c12.value is None:
            raise AssertionError(
                f"{metal}: _DERIVE_B requires C11 and C12, but one is NOT_FOUND. "
                f"Either source them or give B its own sourced Target.")
        # Provenance is inherited: a derived quantity is exactly as primary as
        # the two numbers it is derived from, so tier is the WEAKER of the two.
        tier = "websearch" if "websearch" in (c11.tier, c12.tier) else c11.tier
        props["bulk_modulus"] = Target(
            round((c11.value + 2.0 * c12.value) / 3.0, 2), "GPa", tier,
            f"DERIVED, not sourced: B=(C11+2*C12)/3 from C11={c11.value} "
            f"({c11.source.split(';')[0].split(',')[0]}) and C12={c12.value}",
            "Exact cubic identity (Voigt=Reuss=Hill; C44 does not enter). This is also "
            "precisely what the emulator computes at eam_common.py:1057, so target and "
            "model agree by construction. Never replace with a handbook aggregate.")


_derive_cubic_B()


_VITOS1998 = {  # (S100, S110, S111) J/m^2, bcc-only, from surface_unified/src/build_surface_targets.py
    "Fe": (2.44, 2.40, 2.80), "Mo": (3.00, 2.89, 3.19),
    "Ta": (3.10, 2.94, 3.19), "W": (3.435, 3.24, 3.56), "Cr": (3.24, 2.98, 3.47),
}
_DUAL_COVERAGE_BCC = set(_VITOS1998)  # Fe, Mo, Ta, W, Cr


def _build_surfaces() -> Dict[str, SurfaceSet]:
    out: Dict[str, SurfaceSet] = {}
    for metal in HCP_METALS:
        s0001, s10m10 = _TRAN2016_HCP[metal]
        out[metal] = {
            "S0001": Target(s0001, "J/m^2", "websearch",
                             "Tran et al. 2016 Sci. Data 3:160080, raw Dryad dataset (self-extracted this session)",
                             "hcp basal facet; single-source coverage (no independent 2nd literature source)"),
            "S10m10": Target(s10m10, "J/m^2", "websearch",
                              "Tran et al. 2016 Sci. Data 3:160080, raw Dryad dataset (self-extracted this session)",
                              "hcp prismatic facet; single-source coverage"),
        }
    for metal in CUBIC_METALS:
        tran = _TRAN2016[metal]
        if metal in _DUAL_COVERAGE_BCC:
            vitos = _VITOS1998[metal]
            means = tuple((v + t) / 2.0 for v, t in zip(vitos, tran))
            notes = (f"mean(Vitos1998={vitos}, Tran2016={tran}) J/m^2 per facet -- "
                     "dual-literature-coverage bcc metal, project-established convention")
            source = "mean(Vitos, Ruban, Skriver & Kollar 1998, Surf. Sci. 411, 186; " \
                     "Tran et al. 2016 Sci. Data 3:160080)"
            tier = "primary"  # Vitos1998 numbers reused verbatim from an already-vetted sibling extraction
        else:
            means = tran
            notes = "single-source coverage (Tran2016 only) -- no independent 2nd literature source for this metal"
            source = "Tran et al. 2016 Sci. Data 3:160080, raw Dryad dataset (self-extracted this session)"
            tier = "websearch"
        out[metal] = {
            "S100": Target(means[0], "J/m^2", tier, source, notes),
            "S110": Target(means[1], "J/m^2", tier, source, notes),
            "S111": Target(means[2], "J/m^2", tier, source, notes),
        }
    return out


SURFACE_TARGETS: Dict[str, SurfaceSet] = _build_surfaces()


def _check_surface_targets() -> None:
    missing = set(ALL_METALS) - set(SURFACE_TARGETS)
    if missing:
        raise ValueError(f"SURFACE_TARGETS missing metals: {sorted(missing)}")
    for metal in HCP_METALS:
        if set(SURFACE_TARGETS[metal]) != {"S0001", "S10m10"}:
            raise ValueError(f"SURFACE_TARGETS[{metal}] (hcp) has wrong facet keys")
    for metal in CUBIC_METALS:
        if set(SURFACE_TARGETS[metal]) != {"S100", "S110", "S111"}:
            raise ValueError(f"SURFACE_TARGETS[{metal}] (cubic) has wrong facet keys")


_check_surface_targets()


# ---------------------------------------------------------------------------
# Vacancy formation energy (VFE), per (family, metal) -- fitted-status and
# relaxed-vs-unrelaxed convention are potential-specific (Mishin 2001), so
# this is NOT a plain per-metal dict like BULK_TARGETS/SURFACE_TARGETS.
#
# All ranges below marked tier="websearch" (none independently opened as a
# primary PDF THIS session for the numeric VFE value itself, though the
# Fe citation-correction investigation DID open Korzhavyi 1999 directly --
# see module docstring point 4 for why that paper turns out NOT to supply
# a usable numeric value after all).
#
# relaxed="unknown" throughout: no direct evidence this session pins down
# relaxed-vs-unrelaxed convention for any of these three potentials'
# vacancy-formation-energy fits specifically (prior sessions established
# fitted=true for all three families in general -- see wiki/VFE vs NIST
# and Experiment.md -- but not the relaxed/unrelaxed axis). Marking
# "unknown" honestly rather than assuming either answer.
_CANONICAL_VFE: Dict[str, VFETarget] = {
    "Fe": VFETarget(1.575, "eV", "websearch",
                     "positron-annihilation experimental literature (RE-ATTRIBUTED this session -- "
                     "see module docstring pt. 4; NOT Korhonen 1995, which explicitly excludes Fe "
                     "from its own stated scope)",
                     "range 1.4-1.75 eV across techniques (1.4+-0.1 alpha-Fe / 1.7+-0.2 gamma-Fe; "
                     "1.60+-0.10 alpha-Fe / 1.40+-0.15 gamma-Fe via CCR method; midpoint stored, "
                     "full range in notes -- Fe has known experimental scatter partly from "
                     "vacancy-carbon-impurity interactions, per Korzhavyi et al. 1999 sec. discussion)",
                     relaxed="unknown"),
    "Mo": VFETarget(3.1, "eV", "websearch", "Korhonen, Puska & Nieminen, PRB 51, 9526 (1995), Table III",
                     "range 3.0-3.2 eV; Mo IS within Korhonen's stated 6-bcc scope (V,Cr,Nb,Mo,Ta,W)",
                     relaxed="unknown"),
    "Ta": VFETarget(2.95, "eV", "websearch", "Korhonen, Puska & Nieminen, PRB 51, 9526 (1995), Table III",
                     "range 2.8-3.1 eV; in-scope for Korhonen", relaxed="unknown"),
    "W": VFETarget(3.85, "eV", "websearch", "Korhonen, Puska & Nieminen, PRB 51, 9526 (1995), Table III",
                    "range 3.6-4.1 eV; in-scope for Korhonen", relaxed="unknown"),
    "Cu": VFETarget(1.265, "eV", "websearch", "Korhonen, Puska & Nieminen, PRB 51, 9526 (1995), Table III",
                     "range 1.21-1.32 eV; in-scope for Korhonen (fcc list)", relaxed="unknown"),
    "Ag": VFETarget(1.11, "eV", "websearch", "Korhonen, Puska & Nieminen, PRB 51, 9526 (1995), Table III",
                     "single point value, in-scope for Korhonen (fcc list)", relaxed="unknown"),
    "Au": VFETarget(0.91, "eV", "websearch", "Korhonen, Puska & Nieminen, PRB 51, 9526 (1995), Table III",
                     "range 0.89-0.93 eV; in-scope for Korhonen (fcc list)", relaxed="unknown"),
    "Ni": VFETarget(1.725, "eV", "websearch", "Korhonen, Puska & Nieminen, PRB 51, 9526 (1995), Table III",
                     "range 1.65-1.8 eV; in-scope for Korhonen (fcc list). NOTE: DawBaskes1984's own "
                     "contemporaneous fit-input for Ni (rep_E_1v=1.4 eV, parameters/eam_dawbaskes.csv, "
                     "rep_source='Table I Expt. column') is notably LOWER than this modern consensus -- "
                     "a real, disclosed historical-vintage discrepancy (1984 vs 1995 experimental estimates)",
                     relaxed="unknown"),
    "Pd": VFETarget(1.775, "eV", "websearch", "Korhonen, Puska & Nieminen, PRB 51, 9526 (1995), Table III",
                     "range 1.70-1.85 eV; in-scope for Korhonen (fcc list). NOTE: DawBaskes1984's own "
                     "fit-input for Pd is ALSO 1.4 eV (identical to its Ni fit-input) -- notably lower "
                     "than this modern consensus, same disclosed discrepancy as Ni above",
                     relaxed="unknown"),
    "Pt": VFETarget(1.335, "eV", "websearch", "Korhonen, Puska & Nieminen, PRB 51, 9526 (1995), Table III",
                     "range 1.32-1.35 eV; in-scope for Korhonen (fcc list). CROSS-CHECK: NIST IPR's own "
                     "two decks of a Pt EAM potential disagree with EACH OTHER on computed VFE (ipr1=1.557, "
                     "ipr2=1.427 eV) -- a >9% same-potential deck discrepancy, disclosed as context for "
                     "why 'the NIST number' is not a single unambiguous fidelity reference either",
                     relaxed="unknown"),
    "Al": VFETarget(0.715, "eV", "websearch", "websearch literature compilation (not Korhonen-scope: Al is "
                     "in neither of Korhonen's 6-bcc/6-fcc lists)",
                     "range 0.66-0.77 eV", relaxed="unknown"),
    "Pb": VFETarget(0.53, "eV", "websearch", "websearch literature compilation (not Korhonen-scope)",
                     "LOWER BOUND ONLY (>= 0.53 eV) -- no upper bound located; stored value is that lower bound",
                     relaxed="unknown"),
    # HCP VFE basis switched EXPERIMENT -> DFT-PBE (user decision 2026-08-20). Rationale:
    # experimental hcp VFE is indirect (positron/dilatometry, +-0.2-0.5 eV), and our four
    # prior values were weakly sourced (Co likely fcc-allotrope data; Zr a LOWER BOUND;
    # Ti/Mg secondary citations). DFT-PBE is the consistent 0 K reference for a 0 K
    # relaxed-vacancy emulator and is what the potential community fits to. Source:
    # arXiv:2505.19341 (2025) hcp point-defect review, PBE relaxed monovacancy table,
    # stated to agree with Shang et al., Acta Mater. (2016) within 0.2 eV;
    # cross-checked vs independent DFT (Zr 1.86-2.07, Ti ~2.0). Old EXPERIMENTAL values
    # retained inline for disclosure/paper (report exp AND DFT).
    "Mg": VFETarget(0.73, "eV", "websearch",
                     "DFT-PBE relaxed monovacancy, arXiv:2505.19341 (2025) review; consistent w/ Shang 2016 <0.2 eV",
                     "hcp; DFT-PBE 0.730 eV. Prior EXPERIMENTAL target was 0.79 eV (positron/DFT "
                     "compilation, moderate confidence); switched to DFT 2026-08-20 for consistency.",
                     relaxed="true"),
    "Co": VFETarget(1.93, "eV", "websearch",
                     "DFT-PBE relaxed monovacancy (hcp-Co), arXiv:2505.19341 (2025) review; consistent w/ Shang 2016 <0.2 eV",
                     "hcp; DFT-PBE 1.930 eV. Prior EXPERIMENTAL target 1.34 eV was flagged as possibly "
                     "fcc-Co-allotrope positron data (NOT confirmed hcp); DFT resolves the allotrope "
                     "ambiguity. Switched 2026-08-20.", relaxed="true"),
    "Ti": VFETarget(2.03, "eV", "websearch",
                     "DFT-PBE relaxed monovacancy, arXiv:2505.19341 (2025) review; consistent w/ Shang 2016 <0.2 eV",
                     "hcp; DFT-PBE 2.030 eV. Prior EXPERIMENTAL target 1.55 eV (Shestopal 1966, secondary); "
                     "note a standard Ti potential fits VFE to 1.85 eV, i.e. the community already moved off "
                     "the low experimental value. Switched to DFT 2026-08-20.", relaxed="true"),
    "Zr": VFETarget(1.94, "eV", "websearch",
                     "DFT-PBE relaxed monovacancy, arXiv:2505.19341 (2025) review; consistent w/ Shang 2016 <0.2 eV "
                     "and independent DFT (1.90-2.07 eV)",
                     "hcp; DFT-PBE 1.940 eV. Prior EXPERIMENTAL target 1.35 eV was a LOWER BOUND ONLY "
                     "(>=1.35, positron); DFT gives a definite value. Switched 2026-08-20.",
                     relaxed="true"),
    "Cr": VFETarget(2.135, "eV", "websearch",
                     "Korhonen, Puska & Nieminen, PRB 51, 9526 (1995), Table III, via ZFS2018's own "
                     "paper comparison row (Cr IS in Korhonen's stated 6-bcc scope)",
                     "range 2.0-2.27 eV. NOTE: this is DIFFERENT from ZFS-CSV's own rep_E_coh/rep_C11 "
                     "etc. for Cr, which are that potential's own MS fit OUTPUT, not this experimental "
                     "comparison value -- see module docstring pt. 2 for why the two must not be conflated",
                     relaxed="unknown"),
}

# Per-(family, metal) VFE lookup. Same canonical experimental number is used
# across every family that shares a metal (Fe: Zhou+ZFS; Ni: Zhou+ZFS+DawBaskes;
# Cr: ZFS only; Pd: Zhou+DawBaskes) -- the "fitted vs predicted" question is a
# separate, PER-POTENTIAL fact layered on top (VFE_FITTED_STATUS below), not a
# different literature number per family.
VFE_TARGETS: Dict[Tuple[str, str], VFETarget] = {}
for _family, _metals in FAMILY_METALS.items():
    for _metal in _metals:
        VFE_TARGETS[(_family, _metal)] = _CANONICAL_VFE[_metal]

# Fitted-status per family (from prior verified sessions -- wiki/VFE vs NIST
# and Experiment.md -- all three families explicitly DO fit VFE; relaxed-vs-
# unrelaxed specifically is NOT resolved, hence relaxed="unknown" above for
# every entry rather than guessing per Mishin 2001's documented risk).
VFE_FITTED_STATUS: Dict[str, str] = {
    "Zhou": "true",       # ZW2004 -- fitted=true, verified via OSTI (prior session)
    "ZFS": "true",        # ZFS2018 -- fitted=true, verified via OSTI (prior session)
    "DawBaskes": "true",  # DB84 -- fitted=true; explicit rep_E_1v=1.4 eV fit-input in CSV (this session)
}


def _check_vfe_targets() -> None:
    for family, metals in FAMILY_METALS.items():
        for metal in metals:
            if (family, metal) not in VFE_TARGETS:
                raise ValueError(f"VFE_TARGETS missing ({family}, {metal})")
    missing_status = set(FAMILY_METALS) - set(VFE_FITTED_STATUS)
    if missing_status:
        raise ValueError(f"VFE_FITTED_STATUS missing families: {sorted(missing_status)}")


_check_vfe_targets()


# ===========================================================================
# FRANKEN v3 TARGET SET (default since 2026-08-28; user decision "set the target values
# for this, it's easier to defend").
# ---------------------------------------------------------------------------
# The hand-curated dicts above mixed conventions (0 K vs 298 K), carried a fake "Vitos 1998"
# table, a miscited Mo row, hcp Cij copied from the potential's own rep_* columns, and Ti hcp
# surfaces that were Tran's omega-Ti entry (paper_quality/AUDIT_2026-08-28, TARGETS_V2/
# FINAL_VERDICT.md). FRANKEN_TARGETS.csv replaces every production cell with a uniform
# static-0 K reference: ZPE-corrected a0, 0 K/4 K ultrasonic Cij, Kittel E_coh, LB III/25 VFE
# (DFT-PBE for Ti/Zr/Co), and surfaces = Tyson & Miller polycrystalline magnitude x Tran 2016
# PBE facet anisotropy normalised by Tran's own Wulff-weighted mean (a CONSTRUCT, labelled;
# Cr now scaled too, added 2026-09-08 per the scaled-everything decision). The literal module campaign/targets_franken_v3.py is generated from the
# CSV by campaign/build_targets_franken_v3.py; regenerate it whenever the CSV changes.
# EAM_TARGET_SET=legacy restores the dicts above unchanged (kept for archived-run rescoring).
TARGET_SET = os.environ.get("EAM_TARGET_SET", "franken_v3")
if TARGET_SET not in ("franken_v3", "legacy"):
    raise ValueError(f"EAM_TARGET_SET must be 'franken_v3' or 'legacy', got {TARGET_SET!r}")
LEGACY_BULK_TARGETS: Dict[str, Dict[str, object]] = BULK_TARGETS
LEGACY_SURFACE_TARGETS: Dict[str, SurfaceSet] = SURFACE_TARGETS
LEGACY_CANONICAL_VFE: Dict[str, VFETarget] = _CANONICAL_VFE
FRANKEN_CSV_MD5: Optional[str] = None

if TARGET_SET == "franken_v3":
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("targets_franken_v3", os.path.join(_THIS_DIR, "targets_franken_v3.py"))
    _FV3 = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_FV3)
    FRANKEN_CSV_MD5 = _FV3.CSV_MD5
    assert sorted(_FV3.METALS) == ALL_METALS, "targets_franken_v3.py metal roster != ALL_METALS"

    def _fv3_target(d: dict, extra: str = "") -> Target:
        notes = f"{d['target_type']}; state={d['state']}; adjudication={d['adjudication']}"
        if d.get("note"): notes += f"; {d['note']}"
        if extra: notes += f"; {extra}"
        return Target(d["value"], d["unit"], "franken_v3", d["source"], notes, d.get("sigma_rel"))

    def _build_franken_bulk() -> Dict[str, Dict[str, object]]:
        out: Dict[str, Dict[str, object]] = {}
        for metal in ALL_METALS:
            props: Dict[str, object] = {p: _fv3_target(d) for p, d in _FV3.BULK[metal].items()}
            if metal in HCP_METALS:
                assert {"C13", "C33", "c_over_a", "bulk_modulus"} <= set(props), metal
            else:
                assert "bulk_modulus" not in props, f"{metal}: cubic B must be derived, not listed"
                props["bulk_modulus"] = _DERIVE_B
            out[metal] = props
        return out

    def _build_franken_surfaces() -> Dict[str, SurfaceSet]:
        out: Dict[str, SurfaceSet] = {}
        for metal in ALL_METALS:
            out[metal] = {f: _fv3_target(d, extra=f"CSV row {d['row']}; {d['scaling_basis']}" if d.get("scaling_basis") else f"CSV row {d['row']}")
                          for f, d in _FV3.SURF[metal].items()}
        return out

    def _build_franken_vfe() -> Dict[str, VFETarget]:
        out: Dict[str, VFETarget] = {}
        for metal in ALL_METALS:
            d = _FV3.VFE[metal]
            out[metal] = VFETarget(d["value"], d["unit"], "franken_v3", d["source"],
                                   f"{d['target_type']}; state={d['state']}; adjudication={d['adjudication']}; {d.get('note','')}",
                                   d.get("sigma_rel"), relaxed=d["relaxed"])
        return out

    BULK_TARGETS = _build_franken_bulk()
    _check_bulk_targets()
    _derive_cubic_B()          # fills the cubic _DERIVE_B sentinels from the franken C11/C12
    SURFACE_TARGETS = _build_franken_surfaces()
    _check_surface_targets()
    _CANONICAL_VFE = _build_franken_vfe()
    VFE_TARGETS = {}
    for _family, _metals in FAMILY_METALS.items():
        for _metal in _metals:
            VFE_TARGETS[(_family, _metal)] = _CANONICAL_VFE[_metal]
    _check_vfe_targets()


# ===========================================================================
# ZHOU-WADLEY EXTENSION METALS (Task: extend the form to new materials)
# ---------------------------------------------------------------------------
# 12 materials that have reliable experimental/DFT properties but NO published
# Zhou-Wadley parameters, added to TEST the form's reach across 4 bcc, 4 fcc,
# 4 hcp (incl. 3 rare-earth: Eu/Yb/Gd). DELIBERATELY SEPARATE from the 21-pair
# production registry above: their invariants are RELAXED -- a genuinely-missing
# surface or VFE is stored NOT_FOUND and left UNSCORED (TargetBundle skips it),
# never faked. Folding them into the production ALL_METALS -- which asserts 0
# NOT_FOUND -- would force a false number. Cr is ALREADY a production metal
# (ZFS Cr); its targets are REUSED via the get_* fallbacks, not duplicated, so
# this registry holds the other 11.
EXT_ZHOU_METALS = ["V", "Nb", "Cr", "Eu", "Rh", "Ir", "Th", "Yb", "Be", "Ru", "Re", "Gd"]
EXT_HCP_METALS = {"Be", "Ru", "Re", "Gd"}
# Structure classification superset used by the driver's is_cubic test so the
# 4 extension hcp metals route to the hcp elastic path. HCP_METALS itself stays
# the 4-metal PRODUCTION set (it drives the strict _build_surfaces/_derive_cubic_B
# builders, which must not see extension metals).
ALL_HCP_METALS = HCP_METALS | EXT_HCP_METALS

EXT_BULK_TARGETS: Dict[str, Dict[str, object]] = {
    'V': {
        "a0": Target(3.03, 'Ang', 'websearch', 'a0/Ecoh Kittel+CRC; Cij Bolef 1961+1971; surf Tran2016/Vitos1998; VFE Korzhavyi1999/positron', 'bcc; DFT C44=16 is a spurious outlier -> use exp 43'),
        "E_coh": Target(-5.31, 'eV', 'websearch', 'a0/Ecoh Kittel+CRC; Cij Bolef 1961+1971; surf Tran2016/Vitos1998; VFE Korzhavyi1999/positron', 'DFT C44=16 is a spurious outlier -> use exp 43'),
        "C11": Target(228.0, 'GPa', 'websearch', 'a0/Ecoh Kittel+CRC; Cij Bolef 1961+1971; surf Tran2016/Vitos1998; VFE Korzhavyi1999/positron', 'DFT C44=16 is a spurious outlier -> use exp 43'),
        "C12": Target(119.0, 'GPa', 'websearch', 'a0/Ecoh Kittel+CRC; Cij Bolef 1961+1971; surf Tran2016/Vitos1998; VFE Korzhavyi1999/positron', 'DFT C44=16 is a spurious outlier -> use exp 43'),
        "C44": Target(43.0, 'GPa', 'websearch', 'a0/Ecoh Kittel+CRC; Cij Bolef 1961+1971; surf Tran2016/Vitos1998; VFE Korzhavyi1999/positron', 'DFT C44=16 is a spurious outlier -> use exp 43'),
        "bulk_modulus": Target(155.33, 'GPa', 'websearch', 'DERIVED a0/Ecoh Kittel+CRC; Cij Bolef 1961+1971; surf Tran2016/Vitos1998; VFE Korzhavyi1999/positron', 'DERIVED B=(C11+2C12)/3=155.33 from C11=228.0,C12=119.0 (exact cubic identity; matches emulator). Reported only -- cubic loss drops B.'),
    },
    'Nb': {
        "a0": Target(3.3, 'Ang', 'websearch', 'a0/Ecoh Kittel+CRC; Cij Bolef1961+CRC; surf Tran2016 (Vitos ~20% higher); VFE positron 2.6-3.0', 'bcc; Vitos surf ~20% higher than Tran; DFT C44=11 spurious -> use exp 28.7'),
        "E_coh": Target(-7.57, 'eV', 'websearch', 'a0/Ecoh Kittel+CRC; Cij Bolef1961+CRC; surf Tran2016 (Vitos ~20% higher); VFE positron 2.6-3.0', 'Vitos surf ~20% higher than Tran; DFT C44=11 spurious -> use exp 28.7'),
        "C11": Target(246.0, 'GPa', 'websearch', 'a0/Ecoh Kittel+CRC; Cij Bolef1961+CRC; surf Tran2016 (Vitos ~20% higher); VFE positron 2.6-3.0', 'Vitos surf ~20% higher than Tran; DFT C44=11 spurious -> use exp 28.7'),
        "C12": Target(134.0, 'GPa', 'websearch', 'a0/Ecoh Kittel+CRC; Cij Bolef1961+CRC; surf Tran2016 (Vitos ~20% higher); VFE positron 2.6-3.0', 'Vitos surf ~20% higher than Tran; DFT C44=11 spurious -> use exp 28.7'),
        "C44": Target(28.7, 'GPa', 'websearch', 'a0/Ecoh Kittel+CRC; Cij Bolef1961+CRC; surf Tran2016 (Vitos ~20% higher); VFE positron 2.6-3.0', 'Vitos surf ~20% higher than Tran; DFT C44=11 spurious -> use exp 28.7'),
        "bulk_modulus": Target(171.33, 'GPa', 'websearch', 'DERIVED a0/Ecoh Kittel+CRC; Cij Bolef1961+CRC; surf Tran2016 (Vitos ~20% higher); VFE positron 2.6-3.0', 'DERIVED B=(C11+2C12)/3=171.33 from C11=246.0,C12=134.0 (exact cubic identity; matches emulator). Reported only -- cubic loss drops B.'),
    },
    'Eu': {
        "a0": Target(4.59, 'Ang', 'websearch', 'local literature_data (Simmons&Wang1971); surf Tran2016+Vitos1998 agree; VFE ESTIMATE (analogue)', 'bcc; RARE-EARTH; Cij single-source; {100} lowest facet (divalent); VFE 0.55 is an estimate'),
        "E_coh": Target(-1.86, 'eV', 'websearch', 'local literature_data (Simmons&Wang1971); surf Tran2016+Vitos1998 agree; VFE ESTIMATE (analogue)', 'RARE-EARTH; Cij single-source; {100} lowest facet (divalent); VFE 0.55 is an estimate'),
        "C11": Target(14.1, 'GPa', 'websearch', 'local literature_data (Simmons&Wang1971); surf Tran2016+Vitos1998 agree; VFE ESTIMATE (analogue)', 'RARE-EARTH; Cij single-source; {100} lowest facet (divalent); VFE 0.55 is an estimate'),
        "C12": Target(8.7, 'GPa', 'websearch', 'local literature_data (Simmons&Wang1971); surf Tran2016+Vitos1998 agree; VFE ESTIMATE (analogue)', 'RARE-EARTH; Cij single-source; {100} lowest facet (divalent); VFE 0.55 is an estimate'),
        "C44": Target(8.0, 'GPa', 'websearch', 'local literature_data (Simmons&Wang1971); surf Tran2016+Vitos1998 agree; VFE ESTIMATE (analogue)', 'RARE-EARTH; Cij single-source; {100} lowest facet (divalent); VFE 0.55 is an estimate'),
        "bulk_modulus": Target(10.5, 'GPa', 'websearch', 'DERIVED local literature_data (Simmons&Wang1971); surf Tran2016+Vitos1998 agree; VFE ESTIMATE (analogue)', 'DERIVED B=(C11+2C12)/3=10.5 from C11=14.1,C12=8.7 (exact cubic identity; matches emulator). Reported only -- cubic loss drops B.'),
    },
    'Rh': {
        "a0": Target(3.803, 'Ang', 'websearch', 'Cij Simmons&Wang1971; a0/Ecoh Kittel+CRC; surf Vitos1998; VFE DFT ~2.0-2.6 (weak)', 'fcc; VFE DFT-only, down-weight'),
        "E_coh": Target(-5.75, 'eV', 'websearch', 'Cij Simmons&Wang1971; a0/Ecoh Kittel+CRC; surf Vitos1998; VFE DFT ~2.0-2.6 (weak)', 'VFE DFT-only, down-weight'),
        "C11": Target(413.0, 'GPa', 'websearch', 'Cij Simmons&Wang1971; a0/Ecoh Kittel+CRC; surf Vitos1998; VFE DFT ~2.0-2.6 (weak)', 'VFE DFT-only, down-weight'),
        "C12": Target(194.0, 'GPa', 'websearch', 'Cij Simmons&Wang1971; a0/Ecoh Kittel+CRC; surf Vitos1998; VFE DFT ~2.0-2.6 (weak)', 'VFE DFT-only, down-weight'),
        "C44": Target(184.0, 'GPa', 'websearch', 'Cij Simmons&Wang1971; a0/Ecoh Kittel+CRC; surf Vitos1998; VFE DFT ~2.0-2.6 (weak)', 'VFE DFT-only, down-weight'),
        "bulk_modulus": Target(267.0, 'GPa', 'websearch', 'DERIVED Cij Simmons&Wang1971; a0/Ecoh Kittel+CRC; surf Vitos1998; VFE DFT ~2.0-2.6 (weak)', 'DERIVED B=(C11+2C12)/3=267.0 from C11=413.0,C12=194.0 (exact cubic identity; matches emulator). Reported only -- cubic loss drops B.'),
    },
    'Ir': {
        "a0": Target(3.839, 'Ang', 'websearch', 'Cij MacFarlane1966; a0/Ecoh Kittel+CRC; surf Vitos1998; VFE DFT ~2.0-2.8 (weak)', 'fcc; VFE DFT-only; Vitos (100)>(110) inversion real'),
        "E_coh": Target(-6.94, 'eV', 'websearch', 'Cij MacFarlane1966; a0/Ecoh Kittel+CRC; surf Vitos1998; VFE DFT ~2.0-2.8 (weak)', 'VFE DFT-only; Vitos (100)>(110) inversion real'),
        "C11": Target(580.0, 'GPa', 'websearch', 'Cij MacFarlane1966; a0/Ecoh Kittel+CRC; surf Vitos1998; VFE DFT ~2.0-2.8 (weak)', 'VFE DFT-only; Vitos (100)>(110) inversion real'),
        "C12": Target(242.0, 'GPa', 'websearch', 'Cij MacFarlane1966; a0/Ecoh Kittel+CRC; surf Vitos1998; VFE DFT ~2.0-2.8 (weak)', 'VFE DFT-only; Vitos (100)>(110) inversion real'),
        "C44": Target(256.0, 'GPa', 'websearch', 'Cij MacFarlane1966; a0/Ecoh Kittel+CRC; surf Vitos1998; VFE DFT ~2.0-2.8 (weak)', 'LARGE NEGATIVE CAUCHY C12=242<C44=256 (P_C=-14 GPa): run w820601 did NOT reach it (pred C12-C44=+3.7, 127% off) -- EAM negative-Cauchy magnitude is bounded by F"<0 depth vs Born-stability, so this deep P_C at high absolute elastics is MAGNITUDE/form-limited (small -5 GPa IS reachable, cf Yb). Target NOT error; DOWN-WEIGHT this component. VFE DFT-only; Vitos (100)>(110) inversion real'),
        "bulk_modulus": Target(354.67, 'GPa', 'websearch', 'DERIVED Cij MacFarlane1966; a0/Ecoh Kittel+CRC; surf Vitos1998; VFE DFT ~2.0-2.8 (weak)', 'DERIVED B=(C11+2C12)/3=354.67 from C11=580.0,C12=242.0 (exact cubic identity; matches emulator). Reported only -- cubic loss drops B.'),
    },
    'Th': {
        "a0": Target(5.084, 'Ang', 'websearch', 'Cij Armstrong1959 (single primary); a0/Ecoh Kittel+CRC; surf Vitos1998; VFE positron 1.28', 'fcc; alpha-Th fcc at RT; Cij single-source; surfaces nearly isotropic'),
        "E_coh": Target(-6.2, 'eV', 'websearch', 'Cij Armstrong1959 (single primary); a0/Ecoh Kittel+CRC; surf Vitos1998; VFE positron 1.28', 'alpha-Th fcc at RT; Cij single-source; surfaces nearly isotropic'),
        "C11": Target(75.3, 'GPa', 'websearch', 'Cij Armstrong1959 (single primary); a0/Ecoh Kittel+CRC; surf Vitos1998; VFE positron 1.28', 'alpha-Th fcc at RT; Cij single-source; surfaces nearly isotropic'),
        "C12": Target(48.9, 'GPa', 'websearch', 'Cij Armstrong1959 (single primary); a0/Ecoh Kittel+CRC; surf Vitos1998; VFE positron 1.28', 'alpha-Th fcc at RT; Cij single-source; surfaces nearly isotropic'),
        "C44": Target(47.8, 'GPa', 'websearch', 'Cij Armstrong1959 (single primary); a0/Ecoh Kittel+CRC; surf Vitos1998; VFE positron 1.28', 'alpha-Th fcc at RT; Cij single-source; surfaces nearly isotropic'),
        "bulk_modulus": Target(57.7, 'GPa', 'websearch', 'DERIVED Cij Armstrong1959 (single primary); a0/Ecoh Kittel+CRC; surf Vitos1998; VFE positron 1.28', 'DERIVED B=(C11+2C12)/3=57.7 from C11=75.3,C12=48.9 (exact cubic identity; matches emulator). Reported only -- cubic loss drops B.'),
    },
    'Yb': {
        "a0": Target(5.4846, 'Ang', 'websearch', 'a0/Ecoh Kittel+CRC; Cij DFT-only (MP mp-162); B~15; facet surf NOT resolved; VFE none', 'fcc; RARE-EARTH; Cij DFT-only low-conf; facet surfaces + VFE NOT_FOUND'),
        "E_coh": Target(-1.6, 'eV', 'websearch', 'a0/Ecoh Kittel+CRC; Cij DFT-only (MP mp-162); B~15; facet surf NOT resolved; VFE none', 'RARE-EARTH; Cij DFT-only low-conf; facet surfaces + VFE NOT_FOUND'),
        "C11": Target(20.0, 'GPa', 'websearch', 'a0/Ecoh Kittel+CRC; Cij DFT-only (MP mp-162); B~15; facet surf NOT resolved; VFE none', 'RARE-EARTH; Cij DFT-only low-conf; facet surfaces + VFE NOT_FOUND'),
        "C12": Target(13.0, 'GPa', 'websearch', 'a0/Ecoh Kittel+CRC; Cij DFT-only (MP mp-162); B~15; facet surf NOT resolved; VFE none', 'RARE-EARTH; Cij DFT-only low-conf; facet surfaces + VFE NOT_FOUND'),
        "C44": Target(18.0, 'GPa', 'websearch', 'a0/Ecoh Kittel+CRC; Cij DFT-only (MP mp-162); B~15; facet surf NOT resolved; VFE none', 'NEGATIVE CAUCHY C12=13<C44=18 (P_C=-5 GPa): Zhou EAM REACHED it -- run w820801 pred C12-C44=-4.95 (0.9%); EAM embedding F"<0 CAN give small negative Cauchy, so NOT unreachable (earlier "form-limited" note REFUTED by data 2026-08-21). RARE-EARTH; Cij DFT-only low-conf; facet surfaces + VFE NOT_FOUND'),
        "bulk_modulus": Target(15.33, 'GPa', 'websearch', 'DERIVED a0/Ecoh Kittel+CRC; Cij DFT-only (MP mp-162); B~15; facet surf NOT resolved; VFE none', 'DERIVED B=(C11+2C12)/3=15.33 from C11=20.0,C12=13.0 (exact cubic identity; matches emulator). Reported only -- cubic loss drops B.'),
    },
    'Be': {
        "a0": Target(2.2858, 'Ang', 'websearch', 'Cij Smith&Arbogast1960; a,c arXiv1602.06192; Ecoh Kittel; surf Tran2016; VFE 0.72-0.8', 'hcp; below-ideal c/a 1.568; VFE lit scatter 0.16-0.95'),
        "E_coh": Target(-3.32, 'eV', 'websearch', 'Cij Smith&Arbogast1960; a,c arXiv1602.06192; Ecoh Kittel; surf Tran2016; VFE 0.72-0.8', 'below-ideal c/a 1.568; VFE lit scatter 0.16-0.95'),
        "C11": Target(292.3, 'GPa', 'websearch', 'Cij Smith&Arbogast1960; a,c arXiv1602.06192; Ecoh Kittel; surf Tran2016; VFE 0.72-0.8', 'below-ideal c/a 1.568; VFE lit scatter 0.16-0.95'),
        "C12": Target(26.7, 'GPa', 'websearch', 'Cij Smith&Arbogast1960; a,c arXiv1602.06192; Ecoh Kittel; surf Tran2016; VFE 0.72-0.8', 'below-ideal c/a 1.568; VFE lit scatter 0.16-0.95'),
        "C44": Target(162.5, 'GPa', 'websearch', 'Cij Smith&Arbogast1960; a,c arXiv1602.06192; Ecoh Kittel; surf Tran2016; VFE 0.72-0.8', 'below-ideal c/a 1.568; VFE lit scatter 0.16-0.95'),
        "bulk_modulus": Target(114.0, 'GPa', 'websearch', 'Cij Smith&Arbogast1960; a,c arXiv1602.06192; Ecoh Kittel; surf Tran2016; VFE 0.72-0.8', 'hcp hexagonal Voigt B (C13=14.0,C33=336.4 reported); scored directly (not (C11+2C12)/3)'),
        "c_over_a": Target(1.568, 'ratio', 'websearch', 'Cij Smith&Arbogast1960; a,c arXiv1602.06192; Ecoh Kittel; surf Tran2016; VFE 0.72-0.8', 'relaxed axial ratio c/a; scored for hcp only (SIGMA_COA). below-ideal c/a 1.568; VFE lit scatter 0.16-0.95'),
    },
    'Ru': {
        "a0": Target(2.7058, 'Ang', 'websearch', 'Cij Fisher&Dever1967/Simmons&Wang; a,c CRC; Ecoh Kittel; surf Stampfl-Scheffler GGA; VFE Angsten2014', 'hcp; B=315 Voigt (REJECT wiki 220); surf/VFE effectively single-source'),
        "E_coh": Target(-6.74, 'eV', 'websearch', 'Cij Fisher&Dever1967/Simmons&Wang; a,c CRC; Ecoh Kittel; surf Stampfl-Scheffler GGA; VFE Angsten2014', 'B=315 Voigt (REJECT wiki 220); surf/VFE effectively single-source'),
        "C11": Target(563.0, 'GPa', 'websearch', 'Cij Fisher&Dever1967/Simmons&Wang; a,c CRC; Ecoh Kittel; surf Stampfl-Scheffler GGA; VFE Angsten2014', 'B=315 Voigt (REJECT wiki 220); surf/VFE effectively single-source'),
        "C12": Target(188.0, 'GPa', 'websearch', 'Cij Fisher&Dever1967/Simmons&Wang; a,c CRC; Ecoh Kittel; surf Stampfl-Scheffler GGA; VFE Angsten2014', 'B=315 Voigt (REJECT wiki 220); surf/VFE effectively single-source'),
        "C44": Target(181.0, 'GPa', 'websearch', 'Cij Fisher&Dever1967/Simmons&Wang; a,c CRC; Ecoh Kittel; surf Stampfl-Scheffler GGA; VFE Angsten2014', 'B=315 Voigt (REJECT wiki 220); surf/VFE effectively single-source'),
        "bulk_modulus": Target(315.0, 'GPa', 'websearch', 'Cij Fisher&Dever1967/Simmons&Wang; a,c CRC; Ecoh Kittel; surf Stampfl-Scheffler GGA; VFE Angsten2014', 'hcp hexagonal Voigt B (C13=168.0,C33=624.0 reported); scored directly (not (C11+2C12)/3)'),
        "c_over_a": Target(1.582, 'ratio', 'websearch', 'Cij Fisher&Dever1967/Simmons&Wang; a,c CRC; Ecoh Kittel; surf Stampfl-Scheffler GGA; VFE Angsten2014', 'relaxed axial ratio c/a; scored for hcp only (SIGMA_COA). B=315 Voigt (REJECT wiki 220); surf/VFE effectively single-source'),
    },
    'Re': {
        "a0": Target(2.761, 'Ang', 'websearch', 'Cij Manghnani1974+Katahara1979; a,c CRC; Ecoh Kittel; surf Tran2016; VFE Angsten2014 ~3.1-3.4', 'hcp; highest new-hcp c/a 1.614; REJECT spurious C33~1017 (use 683)'),
        "E_coh": Target(-8.03, 'eV', 'websearch', 'Cij Manghnani1974+Katahara1979; a,c CRC; Ecoh Kittel; surf Tran2016; VFE Angsten2014 ~3.1-3.4', 'highest new-hcp c/a 1.614; REJECT spurious C33~1017 (use 683)'),
        "C11": Target(617.7, 'GPa', 'websearch', 'Cij Manghnani1974+Katahara1979; a,c CRC; Ecoh Kittel; surf Tran2016; VFE Angsten2014 ~3.1-3.4', 'highest new-hcp c/a 1.614; REJECT spurious C33~1017 (use 683)'),
        "C12": Target(274.9, 'GPa', 'websearch', 'Cij Manghnani1974+Katahara1979; a,c CRC; Ecoh Kittel; surf Tran2016; VFE Angsten2014 ~3.1-3.4', 'highest new-hcp c/a 1.614; REJECT spurious C33~1017 (use 683)'),
        "C44": Target(160.5, 'GPa', 'websearch', 'Cij Manghnani1974+Katahara1979; a,c CRC; Ecoh Kittel; surf Tran2016; VFE Angsten2014 ~3.1-3.4', 'highest new-hcp c/a 1.614; REJECT spurious C33~1017 (use 683)'),
        "bulk_modulus": Target(366.0, 'GPa', 'websearch', 'Cij Manghnani1974+Katahara1979; a,c CRC; Ecoh Kittel; surf Tran2016; VFE Angsten2014 ~3.1-3.4', 'hcp hexagonal Voigt B (C13=205.6,C33=682.8 reported); scored directly (not (C11+2C12)/3)'),
        "c_over_a": Target(1.614, 'ratio', 'websearch', 'Cij Manghnani1974+Katahara1979; a,c CRC; Ecoh Kittel; surf Tran2016; VFE Angsten2014 ~3.1-3.4', 'relaxed axial ratio c/a; scored for hcp only (SIGMA_COA). highest new-hcp c/a 1.614; REJECT spurious C33~1017 (use 683)'),
    },
    'Gd': {
        "a0": Target(3.6337, 'Ang', 'websearch', 'Cij Fisher&Dever/Palmer1974 (Voigt-B consistent, not opened verbatim); a,c CRC; B 37.9-38.3', 'hcp; RARE-EARTH; surfaces ABSENT from DFT DBs (NOT_FOUND); VFE none (NOT_FOUND); Cij paywalled'),
        "E_coh": Target(-4.14, 'eV', 'websearch', 'Cij Fisher&Dever/Palmer1974 (Voigt-B consistent, not opened verbatim); a,c CRC; B 37.9-38.3', 'RARE-EARTH; surfaces ABSENT from DFT DBs (NOT_FOUND); VFE none (NOT_FOUND); Cij paywalled'),
        "C11": Target(66.7, 'GPa', 'websearch', 'Cij Fisher&Dever/Palmer1974 (Voigt-B consistent, not opened verbatim); a,c CRC; B 37.9-38.3', 'RARE-EARTH; surfaces ABSENT from DFT DBs (NOT_FOUND); VFE none (NOT_FOUND); Cij paywalled'),
        "C12": Target(25.6, 'GPa', 'websearch', 'Cij Fisher&Dever/Palmer1974 (Voigt-B consistent, not opened verbatim); a,c CRC; B 37.9-38.3', 'RARE-EARTH; surfaces ABSENT from DFT DBs (NOT_FOUND); VFE none (NOT_FOUND); Cij paywalled'),
        "C44": Target(20.7, 'GPa', 'websearch', 'Cij Fisher&Dever/Palmer1974 (Voigt-B consistent, not opened verbatim); a,c CRC; B 37.9-38.3', 'RARE-EARTH; surfaces ABSENT from DFT DBs (NOT_FOUND); VFE none (NOT_FOUND); Cij paywalled'),
        "bulk_modulus": Target(37.9, 'GPa', 'websearch', 'Cij Fisher&Dever/Palmer1974 (Voigt-B consistent, not opened verbatim); a,c CRC; B 37.9-38.3', 'hcp hexagonal Voigt B (C13=21.3,C33=71.2 reported); scored directly (not (C11+2C12)/3)'),
        "c_over_a": Target(1.591, 'ratio', 'websearch', 'Cij Fisher&Dever/Palmer1974 (Voigt-B consistent, not opened verbatim); a,c CRC; B 37.9-38.3', 'relaxed axial ratio c/a; scored for hcp only (SIGMA_COA). RARE-EARTH; surfaces ABSENT from DFT DBs (NOT_FOUND); VFE none (NOT_FOUND); Cij paywalled'),
    },
}

EXT_SURFACE_TARGETS: Dict[str, SurfaceSet] = {
    'V': {  # mp-146 gamma_poly 2.62 (T&M), Tran gbar 2.4716, k=1.06006; scaled-PBE construct 2026-09-08
        'S100': Target(2.524074, 'J/m^2', 'franken_v3', 'SCALED-PBE: T&M 0K poly 2.62 x Tran2016 PBE 2.3811 (mp-146) / Tran gbar 2.4716 (k=1.06006)', 'CONSTRUCT (scaled-PBE), NOT a measurement; scaled 2026-09-08 per campaign decision (scaled for everything, target for experimental properties); single-source anisotropy; disclosed; Tran DFT S100<S110 (bcc (110) not lowest) preserved', 0.10),
        'S110': Target(2.566813, 'J/m^2', 'franken_v3', 'SCALED-PBE: T&M 0K poly 2.62 x Tran2016 PBE 2.4214 (mp-146) / Tran gbar 2.4716 (k=1.06006)', 'CONSTRUCT (scaled-PBE), NOT a measurement; scaled 2026-09-08 per campaign decision (scaled for everything, target for experimental properties); single-source anisotropy; disclosed', 0.10),
        'S111': Target(2.862769, 'J/m^2', 'franken_v3', 'SCALED-PBE: T&M 0K poly 2.62 x Tran2016 PBE 2.7006 (mp-146) / Tran gbar 2.4716 (k=1.06006)', 'CONSTRUCT (scaled-PBE), NOT a measurement; scaled 2026-09-08 per campaign decision (scaled for everything, target for experimental properties); single-source anisotropy; disclosed', 0.10),
    },
    'Nb': {  # mp-75 gamma_poly 2.67 (T&M), Tran gbar 2.1632, k=1.23427; scaled-PBE construct 2026-09-08
        'S100': Target(2.808195, 'J/m^2', 'franken_v3', 'SCALED-PBE: T&M 0K poly 2.67 x Tran2016 PBE 2.2752 (mp-75) / Tran gbar 2.1632 (k=1.23427)', 'CONSTRUCT (scaled-PBE), NOT a measurement; scaled 2026-09-08 per campaign decision (scaled for everything, target for experimental properties); single-source anisotropy; disclosed', 0.10),
        'S110': Target(2.559669, 'J/m^2', 'franken_v3', 'SCALED-PBE: T&M 0K poly 2.67 x Tran2016 PBE 2.0738 (mp-75) / Tran gbar 2.1632 (k=1.23427)', 'CONSTRUCT (scaled-PBE), NOT a measurement; scaled 2026-09-08 per campaign decision (scaled for everything, target for experimental properties); single-source anisotropy; disclosed', 0.10),
        'S111': Target(2.886729, 'J/m^2', 'franken_v3', 'SCALED-PBE: T&M 0K poly 2.67 x Tran2016 PBE 2.3388 (mp-75) / Tran gbar 2.1632 (k=1.23427)', 'CONSTRUCT (scaled-PBE), NOT a measurement; scaled 2026-09-08 per campaign decision (scaled for everything, target for experimental properties); single-source anisotropy; disclosed', 0.10),
    },
    'Eu': {
        # FACET ORDERING CORRECTED 2026-08-20: bcc close-packed (110) MUST be the
        # lowest surface (Jin 2022 Indian J Phys; Wang 2000 JPCS; Zhang 2003 SIA;
        # Aghemenloh 2011 CMS -- universal bcc gamma(110)<gamma(100)<gamma(111)).
        # Previous table had (100)=0.42 lowest (inverted) -- a polycrystalline avg
        # mis-split into facets. Magnitude anchored to de Boer 1988 poly gamma~0.45.
        # NOTE: no facet-resolved DFT exists for open-f Eu (Tran 2016 excludes the
        # lanthanides), so the facet split itself is an ESTIMATE, disclosed.
        'S100': Target(0.49, 'J/m^2', 'websearch', 'de Boer1988 poly gamma~0.45 (magnitude); bcc facet order gamma(110)<gamma(100)<gamma(111) [Jin2022/Wang2000/Zhang2003/Aghemenloh2011]; Cij Simmons&Wang1971', 'RARE-EARTH divalent; facet ORDERING corrected 2026-08-20; facet split ESTIMATE (no open-f facet DFT); disclosed'),
        'S110': Target(0.42, 'J/m^2', 'websearch', 'de Boer1988 poly gamma~0.45 (magnitude); bcc facet order gamma(110)<gamma(100)<gamma(111) [Jin2022/Wang2000/Zhang2003/Aghemenloh2011]; Cij Simmons&Wang1971', 'RARE-EARTH divalent; LOWEST facet (bcc 110); facet ORDERING corrected 2026-08-20; facet split ESTIMATE; disclosed'),
        'S111': Target(0.53, 'J/m^2', 'websearch', 'de Boer1988 poly gamma~0.45 (magnitude); bcc facet order gamma(110)<gamma(100)<gamma(111) [Jin2022/Wang2000/Zhang2003/Aghemenloh2011]; Cij Simmons&Wang1971', 'RARE-EARTH divalent; HIGHEST facet (bcc 111); facet ORDERING corrected 2026-08-20; facet split ESTIMATE; disclosed'),
    },
    'Rh': {  # mp-74 gamma_poly 2.66 (T&M), Tran gbar 2.1198, k=1.25481; scaled-PBE construct 2026-09-08
        'S100': Target(2.918287, 'J/m^2', 'franken_v3', 'SCALED-PBE: T&M 0K poly 2.66 x Tran2016 PBE 2.3257 (mp-74) / Tran gbar 2.1198 (k=1.25481)', 'CONSTRUCT (scaled-PBE), NOT a measurement; scaled 2026-09-08 per campaign decision (scaled for everything, target for experimental properties); single-source anisotropy; disclosed', 0.10),
        'S110': Target(2.924613, 'J/m^2', 'franken_v3', 'SCALED-PBE: T&M 0K poly 2.66 x Tran2016 PBE 2.3307 (mp-74) / Tran gbar 2.1198 (k=1.25481)', 'CONSTRUCT (scaled-PBE), NOT a measurement; scaled 2026-09-08 per campaign decision (scaled for everything, target for experimental properties); single-source anisotropy; disclosed', 0.10),
        'S111': Target(2.496115, 'J/m^2', 'franken_v3', 'SCALED-PBE: T&M 0K poly 2.66 x Tran2016 PBE 1.9892 (mp-74) / Tran gbar 2.1198 (k=1.25481)', 'CONSTRUCT (scaled-PBE), NOT a measurement; scaled 2026-09-08 per campaign decision (scaled for everything, target for experimental properties); single-source anisotropy; disclosed', 0.10),
    },
    'Ir': {  # mp-101 T&M not tabulated (Lee2018) -> gamma_poly 3.0 (de Boer), Tran gbar 2.4211, k=1.23910; scaled-PBE construct 2026-09-08
        'S100': Target(3.491438, 'J/m^2', 'franken_v3', 'SCALED-PBE: de Boer 0K poly 3.0 x Tran2016 PBE 2.8177 (mp-101) / Tran gbar 2.4211 (k=1.23910)', 'CONSTRUCT (scaled-PBE), NOT a measurement; scaled 2026-09-08 per campaign decision (scaled for everything, target for experimental properties); single-source anisotropy; disclosed', 0.10),
        'S110': Target(3.434793, 'J/m^2', 'franken_v3', 'SCALED-PBE: de Boer 0K poly 3.0 x Tran2016 PBE 2.772 (mp-101) / Tran gbar 2.4211 (k=1.23910)', 'CONSTRUCT (scaled-PBE), NOT a measurement; scaled 2026-09-08 per campaign decision (scaled for everything, target for experimental properties); single-source anisotropy; disclosed; Tran (110) is the 2x1 RECONSTRUCTED surface', 0.10),
        'S111': Target(2.830698, 'J/m^2', 'franken_v3', 'SCALED-PBE: de Boer 0K poly 3.0 x Tran2016 PBE 2.2845 (mp-101) / Tran gbar 2.4211 (k=1.23910)', 'CONSTRUCT (scaled-PBE), NOT a measurement; scaled 2026-09-08 per campaign decision (scaled for everything, target for experimental properties); single-source anisotropy; disclosed', 0.10),
    },
    'Th': {  # mp-37 fcc gamma_poly 1.50 (T&M), Tran gbar 1.2475, k=1.20238; ONLY (111) scalable
        'S100': not_found('J/m^2', 'scaled-PBE needs Tran PBE anisotropy; Tran2016 (mp-37) has ONLY the (111) low-index facet, so (100)/(110) are not derivable from the relationship; left UNSCORED (was a Vitos/deBoer estimate; dropped 2026-09-08 per scaled-everything decision)'),
        'S110': not_found('J/m^2', 'scaled-PBE needs Tran PBE anisotropy; Tran2016 (mp-37) has ONLY the (111) low-index facet, so (100)/(110) are not derivable from the relationship; left UNSCORED (was a Vitos/deBoer estimate; dropped 2026-09-08 per scaled-everything decision)'),
        'S111': Target(1.605067, 'J/m^2', 'franken_v3', 'SCALED-PBE: T&M 0K poly 1.5 x Tran2016 PBE 1.3349 (mp-37) / Tran gbar 1.2475 (k=1.20238)', 'CONSTRUCT (scaled-PBE), NOT a measurement; scaled 2026-09-08 per campaign decision (scaled for everything, target for experimental properties); single-source anisotropy; disclosed; ONLY facet with Tran anisotropy', 0.10),
    },
    'Yb': {
        'S100': not_found('J/m^2', 'surface energy NOT_FOUND for this metal (no reliable DFT/exp facet value located); left UNSCORED'),
        'S110': not_found('J/m^2', 'surface energy NOT_FOUND for this metal (no reliable DFT/exp facet value located); left UNSCORED'),
        'S111': not_found('J/m^2', 'surface energy NOT_FOUND for this metal (no reliable DFT/exp facet value located); left UNSCORED'),
    },
    'Be': {
        'S0001': Target(1.8, 'J/m^2', 'websearch', 'Cij Smith&Arbogast1960; a,c arXiv1602.06192; Ecoh Kittel; surf Tran2016; VFE 0.72-0.8', 'single-source coverage; disclosed'),
        'S10m10': Target(1.9, 'J/m^2', 'websearch', 'Cij Smith&Arbogast1960; a,c arXiv1602.06192; Ecoh Kittel; surf Tran2016; VFE 0.72-0.8', 'single-source coverage; disclosed'),
    },
    'Ru': {  # mp-33 hcp gamma_poly 3.04 (T&M, Lee2018), Tran gbar 2.8766, k=1.05682; scaled-PBE construct 2026-09-08
        'S0001': Target(2.723674, 'J/m^2', 'franken_v3', 'SCALED-PBE: T&M 0K poly 3.04 x Tran2016 PBE 2.5772 (mp-33) / Tran gbar 2.8766 (k=1.05682)', 'CONSTRUCT (scaled-PBE), NOT a measurement; scaled 2026-09-08 per campaign decision (scaled for everything, target for experimental properties); single-source anisotropy; disclosed', 0.10),
        'S10m10': Target(3.0712, 'J/m^2', 'franken_v3', 'SCALED-PBE: T&M 0K poly 3.04 x Tran2016 PBE 2.9061 (mp-33) / Tran gbar 2.8766 (k=1.05682)', 'CONSTRUCT (scaled-PBE), NOT a measurement; scaled 2026-09-08 per campaign decision (scaled for everything, target for experimental properties); single-source anisotropy; disclosed', 0.10),
    },
    'Re': {  # mp-8 hcp gamma_poly 3.63 (T&M, Lee2018), Tran gbar 2.9737, k=1.22070; scaled-PBE construct 2026-09-08
        'S0001': Target(3.150419, 'J/m^2', 'franken_v3', 'SCALED-PBE: T&M 0K poly 3.63 x Tran2016 PBE 2.5808 (mp-8) / Tran gbar 2.9737 (k=1.22070)', 'CONSTRUCT (scaled-PBE), NOT a measurement; scaled 2026-09-08 per campaign decision (scaled for everything, target for experimental properties); single-source anisotropy; disclosed', 0.10),
        'S10m10': Target(3.490558, 'J/m^2', 'franken_v3', 'SCALED-PBE: T&M 0K poly 3.63 x Tran2016 PBE 2.8595 (mp-8) / Tran gbar 2.9737 (k=1.22070)', 'CONSTRUCT (scaled-PBE), NOT a measurement; scaled 2026-09-08 per campaign decision (scaled for everything, target for experimental properties); single-source anisotropy; disclosed', 0.10),
    },
    'Gd': {
        'S0001': not_found('J/m^2', 'surface energy NOT_FOUND for this metal (no reliable DFT/exp facet value located); left UNSCORED'),
        'S10m10': not_found('J/m^2', 'surface energy NOT_FOUND for this metal (no reliable DFT/exp facet value located); left UNSCORED'),
    },
}

# VFE for extension metals (websearch tier or NOT_FOUND). relaxed='unknown'.
EXT_VFE: Dict[str, VFETarget] = {
    'V': VFETarget(2.15, "eV", "websearch", 'a0/Ecoh Kittel+CRC; Cij Bolef 1961+1971; surf Tran2016/Vitos1998; VFE Korzhavyi1999/positron', 'websearch literature value', relaxed="unknown"),
    'Nb': VFETarget(2.75, "eV", "websearch", 'a0/Ecoh Kittel+CRC; Cij Bolef1961+CRC; surf Tran2016 (Vitos ~20% higher); VFE positron 2.6-3.0', 'websearch literature value', relaxed="unknown"),
    'Eu': VFETarget(0.55, "eV", "websearch", 'VFE ESTIMATE (~1/3 |E_coh|, divalent-metal analogue); no experiment located', 'range/estimate; RARE-EARTH divalent; Cij single-source Simmons&Wang1971; VFE 0.55 is an ESTIMATE (unscored-quality); surfaces: bcc gamma(110) lowest [ordering corrected 2026-08-20]', relaxed="unknown"),
    'Rh': VFETarget(2.3, "eV", "websearch", 'Cij Simmons&Wang1971; a0/Ecoh Kittel+CRC; surf Vitos1998; VFE DFT ~2.0-2.6 (weak)', 'websearch literature value', relaxed="unknown"),
    'Ir': VFETarget(2.4, "eV", "websearch", 'Cij MacFarlane1966; a0/Ecoh Kittel+CRC; surf Vitos1998; VFE DFT ~2.0-2.8 (weak)', 'websearch literature value', relaxed="unknown"),
    'Th': VFETarget(1.28, "eV", "websearch", 'Cij Armstrong1959 (single primary); a0/Ecoh Kittel+CRC; surf Vitos1998; VFE positron 1.28', 'websearch literature value', relaxed="unknown"),
    'Yb': vfe_not_found("vacancy formation energy NOT_FOUND for this metal; left UNSCORED"),
    'Be': VFETarget(0.75, "eV", "websearch", 'Cij Smith&Arbogast1960; a,c arXiv1602.06192; Ecoh Kittel; surf Tran2016; VFE DFT-FORMATION 0.72-0.8 eV (Ganchenkova/Zhang) -- VERIFIED 2026-08-20 this IS the formation energy, NOT the migration barrier (migration ~0.66-0.89); big literature spread down to 0.16 (arXiv:2505.19341 flags Be pathological)', 'websearch literature value; VFE 0.75 corroborated as FORMATION; disclose spread', relaxed="unknown"),
    'Ru': VFETarget(2.68, "eV", "websearch", 'Cij Fisher&Dever1967/Simmons&Wang; a,c CRC; Ecoh Kittel; surf Stampfl-Scheffler GGA; VFE Angsten2014', 'websearch literature value', relaxed="unknown"),
    'Re': VFETarget(3.3, "eV", "websearch", 'Cij Manghnani1974+Katahara1979; a,c CRC; Ecoh Kittel; surf Tran2016; VFE Angsten2014 ~3.1-3.4', 'range/estimate; highest new-hcp c/a 1.614; REJECT spurious C33~1017 (use 683)', relaxed="unknown"),
    'Gd': vfe_not_found("vacancy formation energy NOT_FOUND for this metal; left UNSCORED"),
    # Cr is a PRODUCTION metal (ZFS): its bulk/surfaces already resolve via the
    # metal-keyed production dicts, but VFE is (family,metal)-keyed as ("ZFS","Cr"),
    # so get_vfe("Zhou","Cr") misses it. Reuse the SAME production object (2.135 eV,
    # Korhonen1995) so the reused Cr target is exact, not re-typed. _check skips Cr.
    'Cr': VFE_TARGETS[('ZFS', 'Cr')],
}


def _check_ext_targets() -> None:
    """Relaxed self-check for the EXTENSION registry. Unlike the production
    _check_* functions this ALLOWS NOT_FOUND surfaces/VFE (stored, left unscored).
    It asserts: every ext metal is reachable, bulk carries the 6 core props,
    cubic ext B honours (C11+2C12)/3, hcp ext carries c_over_a, and every object
    is well-formed."""
    for m in EXT_ZHOU_METALS:
        if m == "Cr":                      # production metal, targets reused
            continue
        b = EXT_BULK_TARGETS[m]
        missing = set(BULK_PROPS) - set(b)
        if missing:
            raise ValueError(f"EXT_BULK_TARGETS[{m}] missing {sorted(missing)}")
        for p in BULK_PROPS:
            b[p].__post_init__()
        if m in EXT_HCP_METALS:
            if "c_over_a" not in b or b["c_over_a"].value is None:
                raise ValueError(f"EXT hcp metal {m} must carry a scored c_over_a")
        else:                               # cubic: B must equal the identity
            c11, c12, bb = b["C11"].value, b["C12"].value, b["bulk_modulus"].value
            if abs(bb - (c11 + 2.0 * c12) / 3.0) > 0.02:
                raise ValueError(f"EXT cubic {m}: B={bb} != (C11+2C12)/3")
        for t in EXT_SURFACE_TARGETS[m].values():
            t.__post_init__()
        EXT_VFE[m].__post_init__()


_check_ext_targets()


# ---------------------------------------------------------------------------
# Public accessors (fall back to the EXTENSION registry for the new metals)
def get_bulk(metal: str) -> Dict[str, object]:
    if metal in BULK_TARGETS:
        return BULK_TARGETS[metal]
    return EXT_BULK_TARGETS[metal]


def get_surfaces(metal: str) -> SurfaceSet:
    if metal in SURFACE_TARGETS:
        return SURFACE_TARGETS[metal]
    return EXT_SURFACE_TARGETS[metal]


def get_vfe(family: str, metal: str) -> VFETarget:
    if (family, metal) in VFE_TARGETS:
        return VFE_TARGETS[(family, metal)]
    return EXT_VFE[metal]


def all_pairs() -> Tuple[Tuple[str, str], ...]:
    return tuple((family, metal) for family, metals in FAMILY_METALS.items() for metal in metals)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pairs = all_pairs()
    n_pairs = len(pairs)
    assert n_pairs == 16 + 3 + 2 == 21, f"expected 21 (family, metal) pairs, got {n_pairs}"

    print(f"TARGET_SET                            : {TARGET_SET}"
          + (f"  (FRANKEN_TARGETS.csv md5 {FRANKEN_CSV_MD5})" if FRANKEN_CSV_MD5 else ""))
    print(f"Total (family, metal) pairs           : {n_pairs}  (expected 16+3+2=21)")
    print(f"Distinct metals across the campaign    : {len(ALL_METALS)}  {ALL_METALS}")
    print()

    # --- Bulk + surface coverage (per metal, not per pair -- these are
    # shared canonically across families) ---
    bulk_surf_props = list(BULK_PROPS) + ["surfaces"]
    tier_counts: Dict[str, int] = {t: 0 for t in TIERS}
    print(f"{'metal':6}" + "".join(f"{p:>13}" for p in bulk_surf_props))
    for metal in ALL_METALS:
        row = [metal]
        for prop in BULK_PROPS:
            t = BULK_TARGETS[metal][prop]
            tier_counts[t.tier] += 1
            row.append(t.tier if t.tier != "NOT_FOUND" else "NOT_FOUND")
        # surfaces: report worst-case tier across this metal's facets
        facet_tiers = {tgt.tier for tgt in SURFACE_TARGETS[metal].values()}
        surf_tier = "NOT_FOUND" if "NOT_FOUND" in facet_tiers else (
            "websearch" if "websearch" in facet_tiers else
            "franken_v3" if "franken_v3" in facet_tiers else "primary")
        for _ in facet_tiers:
            pass
        tier_counts[surf_tier] += 1
        row.append(surf_tier)
        print(f"{row[0]:6}" + "".join(f"{v:>13}" for v in row[1:]))

    print()
    print("Bulk+surface tier totals:", {k: v for k, v in tier_counts.items() if v})
    n_bulk_not_found = sum(
        1 for metal in ALL_METALS for prop in BULK_PROPS
        if BULK_TARGETS[metal][prop].tier == "NOT_FOUND"
    )
    print(f"Bulk property NOT_FOUND count: {n_bulk_not_found} "
          f"(expected 0 -- Cr C11/C12/C44 RESOLVED 2026-07-17 from PEUQSE_Runs/literature_data "
          f"+ CG_EAM_Vault; was 3, see docstring pt. 5)")
    assert n_bulk_not_found == 0, f"expected 0 bulk NOT_FOUND cells, got {n_bulk_not_found}"

    # --- GATE: B must equal (C11+2*C12)/3 for every CUBIC metal ---------------
    # Not decoration. Before this gate existed every cubic B was an independently
    # sourced CRC aggregate that contradicted its own C11/C12 by up to 20% (Pt),
    # over-determining the fit and making Pt's B literally unreachable. _DERIVE_B
    # + _derive_cubic_B() enforce it at import; this asserts it never regresses --
    # including if someone "helpfully" pastes a handbook B back in.
    for metal in sorted(CUBIC_METALS):
        props = BULK_TARGETS[metal]
        c11, c12, b = props["C11"].value, props["C12"].value, props["bulk_modulus"].value
        implied = (c11 + 2.0 * c12) / 3.0
        assert abs(b - implied) <= 0.005, (
            f"{metal}: B={b} contradicts its own C11/C12 (identity gives {implied:.2f}). "
            f"B is NOT independent for a cubic crystal -- use _DERIVE_B, never a "
            f"handbook aggregate. See CG_EAM_Vault/Results/Bulk Modulus Target Consistency.md")
    print(f"Cubic B=(C11+2*C12)/3 identity: OK for all {len(CUBIC_METALS)} cubic metals "
          f"(HCP {sorted(HCP_METALS)} correctly exempt -- Voigt B needs C13/C33 there)")

    # --- VFE coverage per (family, metal) pair ---
    print()
    print(f"{'family':10}{'metal':6}{'VFE(eV)':>10}{'tier':>12}{'relaxed':>10}{'fitted':>9}")
    vfe_not_found = 0
    for family, metal in pairs:
        vfe = get_vfe(family, metal)
        val = f"{vfe.value:.3f}" if vfe.value is not None else "NOT_FOUND"
        if vfe.tier == "NOT_FOUND":
            vfe_not_found += 1
        print(f"{family:10}{metal:6}{val:>10}{vfe.tier:>12}{vfe.relaxed:>10}{VFE_FITTED_STATUS[family]:>9}")
    print(f"\nVFE NOT_FOUND count: {vfe_not_found} (expected 0 -- every (family, metal) pair has at least "
          "a websearch-tier VFE range)")
    assert vfe_not_found == 0

    # --- Sanity: every Target/VFETarget object is well-formed (frozen
    # dataclass __post_init__ already enforces tier/value/relaxed
    # consistency at construction time; re-touch every object here so the
    # self-check would fail loudly if that ever stopped being true). ---
    n_targets_checked = 0
    for metal in ALL_METALS:
        for prop in BULK_PROPS:
            BULK_TARGETS[metal][prop].__post_init__()
            n_targets_checked += 1
        for facet_tgt in SURFACE_TARGETS[metal].values():
            facet_tgt.__post_init__()
            n_targets_checked += 1
    for family, metal in pairs:
        get_vfe(family, metal).__post_init__()
        n_targets_checked += 1

    print(f"\n{n_targets_checked} Target/VFETarget objects re-validated (tier/value/relaxed consistency).")
    print("All 21 (family, metal) pairs have bulk + surface + VFE coverage. PASS")
