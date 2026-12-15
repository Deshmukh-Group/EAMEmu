"""eam_alloy.py -- ordered binary alloys for the Zhou-Wadley EAM emulator.

Extends the single-metal emulator to ordered binary compounds (B2, L1_2, L1_0)
using the alloy model published as Eq. (A5) of Zhou-Wadley 2004 (PRB 69, 144113;
held locally at ``literature/zw2004.txt:1101``):

    phi_ab(r) = 1/2 * [ (f_b(r)/f_a(r)) * phi_aa(r) + (f_a(r)/f_b(r)) * phi_bb(r) ]

Density and embedding stay elemental: a site of species ``t`` embeds in the
density its neighbours donate, ``rho_t = sum_u sum_s n^{tu}_s f_u(r_s)``.

CONSEQUENCE WORTH STATING PLAINLY: a binary introduces **no new free
parameters**.  The compound's properties are a pure prediction of the two
14-parameter elemental sets, so adding alloy targets to a search constrains the
same parameters harder rather than opening new degrees of freedom.

The module deliberately supplies nothing but energy closures.  Equilibrium,
cohesive energy and the elastic constants all come from the existing
``properties_core`` / ``eam_common`` machinery, so the alloy inherits the
IFT-differentiable equilibrium and the byte-identical strain stencils rather
than re-deriving them.  See ``wiki/Alloy Extension Design.md``.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import eam_common as _c                                    # noqa: E402
from eam_emulator_Zhou import CrEAM_Bulk                   # noqa: E402


# ---------------------------------------------------------------------------
# Prototype registry
# ---------------------------------------------------------------------------
# Each prototype is a conventional CUBIC cell plus a basis of (species, frac).
# ``parent`` names the elemental lattice the prototype degenerates to when both
# species are the same element -- the identity the test suite gates on.
ALLOY_PROTOTYPES: Dict[str, Dict] = {
    # CsCl.  A on the simple-cubic corners, B in the body centre.
    "B2": {
        "parent": "bcc",
        "sites": (("A", (0.0, 0.0, 0.0)),
                  ("B", (0.5, 0.5, 0.5))),
    },
    # Cu3Au / Ni3Al.  A on the corners, B on the three face centres.
    "L12": {
        "parent": "fcc",
        "sites": (("A", (0.0, 0.0, 0.0)),
                  ("B", (0.5, 0.5, 0.0)),
                  ("B", (0.5, 0.0, 0.5)),
                  ("B", (0.0, 0.5, 0.5))),
    },
    # CuAu.  Alternating (001) planes of A and B.  Genuinely tetragonal; this
    # module pins c/a = 1, which is why its parent is plain fcc.  A relaxable
    # c/a is deferred, exactly as the hcp c/a was first pinned then relaxed.
    "L10": {
        "parent": "fcc",
        "sites": (("A", (0.0, 0.0, 0.0)),
                  ("A", (0.5, 0.5, 0.0)),
                  ("B", (0.5, 0.0, 0.5)),
                  ("B", (0.0, 0.5, 0.5))),
    },
}

# Enumeration radius, in units of a.  These are NOT arbitrary: they are the
# outermost shell of the corresponding ELEMENTAL table in
# eam_common.LatticeShells (bcc sqrt(5) ~ 2.236, fcc 2.0).  Matching them is
# what makes two things exact at once:
#   * the degenerate-alloy identity (A == B reproduces the elemental energy), and
#   * the formation energy, which subtracts elemental references computed on
#     those very tables -- a wider alloy sum would leave a truncation offset in
#     every formation energy, small but systematic and entirely artificial.
# Override only if the elemental side is widened to match.
PARENT_RMAX_OVER_A: Dict[str, float] = {"bcc": math.sqrt(5.0), "fcc": 2.0}

_POS_TOL = 1e-9


# ---------------------------------------------------------------------------
# Geometry: species-resolved neighbour vectors
# ---------------------------------------------------------------------------
def alloy_neighbor_vectors(
    prototype: str,
    rmax_over_a: Optional[float] = None,
    dtype=torch.float64,
) -> Tuple[Tuple[str, Dict[str, torch.Tensor]], ...]:
    """Neighbour vectors of every basis site, split by NEIGHBOUR species.

    Returns one entry per basis site -- not per inequivalent site.  Averaging
    the site energies over the full basis is correct whether or not the sites of
    one species are symmetry-equivalent, so this sidesteps having to prove
    equivalence for each prototype (in L1_2 the three B sites are equivalent; in
    L1_0 they are too, but the code does not depend on it).

    Vectors are in units of the cubic lattice constant a.
    """
    if prototype not in ALLOY_PROTOTYPES:
        raise ValueError(f"unknown prototype {prototype!r}; "
                         f"have {sorted(ALLOY_PROTOTYPES)}")
    proto = ALLOY_PROTOTYPES[prototype]
    sites = proto["sites"]
    rmax = (PARENT_RMAX_OVER_A[proto["parent"]] if rmax_over_a is None
            else float(rmax_over_a))
    rmax2 = rmax ** 2 + _POS_TOL
    nmax = int(math.ceil(rmax)) + 1

    out = []
    for spec_self, origin in sites:
        buckets: Dict[str, list] = {}
        for i in range(-nmax, nmax + 1):
            for j in range(-nmax, nmax + 1):
                for k in range(-nmax, nmax + 1):
                    for spec_n, b in sites:
                        v = (i + b[0] - origin[0],
                             j + b[1] - origin[1],
                             k + b[2] - origin[2])
                        d2 = v[0] ** 2 + v[1] ** 2 + v[2] ** 2
                        if _POS_TOL < d2 <= rmax2:
                            buckets.setdefault(spec_n, []).append(v)
        out.append((spec_self,
                    {s: torch.tensor(v, dtype=dtype) for s, v in buckets.items()}))
    return tuple(out)


def neighbor_counts(prototype: str, rmax_over_a: Optional[float] = None
                    ) -> Tuple[Dict, ...]:
    """Per-BASIS-SITE shell census, for tests and for reading the
    crystallography off the code instead of off a hand-typed table.

    One entry per basis site, NOT per species: L1_2 has three B sites and L1_0
    two of each, and merging them would report 3x (or 2x) the true coordination
    -- a diagnostic that looks like a counting bug in the energy when the energy
    is fine.  Each entry is
    ``{"site": index, "species": s, "by_species": {u: {r_over_a: count}},
       "total": {r_over_a: count}}``.
    """
    out = []
    for idx, (spec_self, byspec) in enumerate(
            alloy_neighbor_vectors(prototype, rmax_over_a)):
        by: Dict[str, Dict[float, int]] = {}
        tot: Dict[float, int] = {}
        for spec_n, vecs in byspec.items():
            shells = by.setdefault(spec_n, {})
            for val in torch.linalg.norm(vecs, dim=-1).tolist():
                key = round(val, 9)
                shells[key] = shells.get(key, 0) + 1
                tot[key] = tot.get(key, 0) + 1
        out.append({"site": idx, "species": spec_self,
                    "by_species": by, "total": tot})
    return tuple(out)


# ---------------------------------------------------------------------------
# Per-species parameter bundle
# ---------------------------------------------------------------------------
@dataclass
class SpeciesTerms:
    """One element's unpacked parameters plus everything derived from them.

    ``re`` is the element's OWN equilibrium 1NN spacing -- ``lattice_x`` times
    the re/a ratio of the element's OWN reference structure.  Eq. (A5) mixes
    phi_aa and phi_bb evaluated at a common real-space r, each through its own
    re; it does not renormalise either element's length scale onto the other.
    """
    p: Dict[str, torch.Tensor]
    C: Dict[str, torch.Tensor]
    re: torch.Tensor            # (B,)
    structure: str
    cutoff: torch.Tensor        # (B,)

    @staticmethod
    def build(model: CrEAM_Bulk, params: torch.Tensor,
              structure: Optional[str] = None) -> "SpeciesTerms":
        p = model._unpack(params if params.dim() == 2 else params.unsqueeze(0))
        C = model.derived_F_constants(p)
        s = (structure or model._effective_structure()).lower()
        re = p["lattice_x"] * _c.LatticeShells.RE_OVER_A[s]
        return SpeciesTerms(p=p, C=C, re=re, structure=s,
                            cutoff=model._cutoff_per_bird(p))

    def f_of(self, r: torch.Tensor) -> torch.Tensor:
        """Electron density f(r); r is (B,M), broadcast against (B,1) params."""
        return CrEAM_Bulk.electron_density(
            r, self.re.unsqueeze(-1), self.p["fe"].unsqueeze(-1),
            self.p["beta"].unsqueeze(-1), self.p["lamda"].unsqueeze(-1))

    def phi_of(self, r: torch.Tensor) -> torch.Tensor:
        """Elemental pair potential phi_aa(r)."""
        return CrEAM_Bulk.pair_potential(
            r, self.re.unsqueeze(-1),
            self.p["A"].unsqueeze(-1), self.p["alpha"].unsqueeze(-1),
            self.p["kappa"].unsqueeze(-1), self.p["B"].unsqueeze(-1),
            self.p["beta"].unsqueeze(-1), self.p["lamda"].unsqueeze(-1))


def cross_pair_potential(r: torch.Tensor, sa: SpeciesTerms, sb: SpeciesTerms
                         ) -> torch.Tensor:
    """Zhou-Wadley Eq. (A5) cross pair potential phi_ab(r).

    Symmetric in a<->b by construction.  f(r) is strictly positive for every
    finite r (fe > 0, a positive exponential over 1 + x^20), so the ratios are
    never 0/0 for a physical parameter set; the caller is nonetheless expected
    to hand in an r that has already been made safe (see ``_masked_r``), because
    a far-tail r can drive exp(-beta*(r/re - 1)) to a magnitude where the ratio
    overflows to inf and then multiplies a phi that has underflowed to 0 --
    inf * 0 = NaN, which would silently poison the whole batch's autograd.
    """
    fa, fb = sa.f_of(r), sb.f_of(r)
    return 0.5 * ((fb / fa) * sa.phi_of(r) + (fa / fb) * sb.phi_of(r))


def _masked_r(r: torch.Tensor, rcut: torch.Tensor, r_safe: torch.Tensor):
    """Split r into (r_eval, keep): beyond the cutoff, evaluate at a benign
    radius instead of the true one and zero the result afterwards.  Replacing
    rather than post-masking is what keeps inf/NaN out of the graph entirely --
    masking after the fact still backprops through the inf."""
    keep = (r < rcut)
    r_eval = torch.where(keep, r, r_safe.expand_as(r))
    return r_eval, keep.to(r.dtype)


# ---------------------------------------------------------------------------
# Energy
# ---------------------------------------------------------------------------
class OrderedAlloy:
    """Energy closures for one ordered binary compound.

    ``species_terms`` maps the prototype's site labels ("A", "B") onto built
    :class:`SpeciesTerms`.  Everything else -- equilibrium, cohesive energy,
    elastic constants -- is obtained by handing these closures to
    ``properties_core``; nothing about the property math is re-derived here.
    """

    def __init__(self, prototype: str,
                 species_terms: Dict[str, SpeciesTerms],
                 rmax_over_a: Optional[float] = None):
        if prototype not in ALLOY_PROTOTYPES:
            raise ValueError(f"unknown prototype {prototype!r}")
        missing = {s for s, _ in ALLOY_PROTOTYPES[prototype]["sites"]} - set(species_terms)
        if missing:
            raise ValueError(f"{prototype}: no SpeciesTerms for {sorted(missing)}")
        self.prototype = prototype
        self.parent = ALLOY_PROTOTYPES[prototype]["parent"]
        self.terms = species_terms
        self.sites = alloy_neighbor_vectors(prototype, rmax_over_a)
        # ONE cutoff for the compound.  A per-species cutoff would count a bond
        # for one species and drop it for the other, which breaks the a<->b
        # symmetry of Eq. (A5) -- phi_ab would stop equalling phi_ba.  The max
        # is the choice that never silently deletes a bond.
        self.cutoff = torch.stack([t.cutoff for t in species_terms.values()],
                                  dim=0).max(dim=0).values                  # (B,)

    # -- composition -------------------------------------------------------
    @property
    def composition(self) -> Dict[str, float]:
        n = len(self.sites)
        out: Dict[str, float] = {}
        for spec, _ in self.sites:
            out[spec] = out.get(spec, 0.0) + 1.0 / n
        return out

    # -- the two closures properties_core wants ----------------------------
    def energy_of_a(self, a: torch.Tensor) -> torch.Tensor:
        """Per-atom energy of the undeformed compound at lattice constant a."""
        return self._energy(a.reshape(-1, 1), F=None)

    def energy_at_strain(self, a0: torch.Tensor, F: torch.Tensor) -> torch.Tensor:
        """Per-atom energy at fixed a0 under deformation gradient F, (B,3,3)."""
        return self._energy(a0.reshape(-1, 1), F=F)

    # -- the shared kernel -------------------------------------------------
    def _energy(self, a: torch.Tensor, F: Optional[torch.Tensor]) -> torch.Tensor:
        dtype, device = a.dtype, a.device
        rcut = self.cutoff.unsqueeze(-1)                                    # (B,1)
        E_sites = []
        for spec_self, byspec in self.sites:
            t_self = self.terms[spec_self]
            r_safe = t_self.re.unsqueeze(-1)          # benign radius: r/re = 1
            pair_sum = torch.zeros_like(a[:, 0])
            rho = torch.zeros_like(a[:, 0])
            for spec_n, vecs in byspec.items():
                v = vecs.to(dtype=dtype, device=device)                     # (M,3)
                if F is None:
                    r = a * torch.linalg.norm(v, dim=-1).unsqueeze(0)       # (B,M)
                else:
                    rv = a.unsqueeze(-1) * torch.einsum(
                        "bij,mj->bmi", F.to(dtype=dtype, device=device), v)
                    r = torch.linalg.norm(rv, dim=-1)                       # (B,M)
                r_eval, keep = _masked_r(r, rcut, r_safe)
                t_n = self.terms[spec_n]
                phi = (t_self.phi_of(r_eval) if spec_n == spec_self
                       else cross_pair_potential(r_eval, t_self, t_n))
                pair_sum = pair_sum + (phi * keep).sum(dim=-1)
                rho = rho + (t_n.f_of(r_eval) * keep).sum(dim=-1)
            E_sites.append(0.5 * pair_sum + CrEAM_Bulk.embedding_F(rho, t_self.C))
        # Plain mean over BASIS SITES -- which is the composition-weighted mean
        # over species, since each species contributes as many terms as it has
        # sites.  For L1_2 that is (1*E_A + 3*E_B)/4, not (E_A + E_B)/2.
        return torch.stack(E_sites, dim=0).mean(dim=0)


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------
def elemental_reference(model: CrEAM_Bulk, params: torch.Tensor,
                        structure: Optional[str] = None) -> torch.Tensor:
    """Per-atom energy of a pure element at ITS OWN relaxed ground state, (B,).

    This is the reference every formation energy is measured against, and it is
    deliberately computed through the element's own ``total_energy`` on the same
    shell table the alloy enumeration was sized to match -- see
    ``PARENT_RMAX_OVER_A``.  Computing it any other way puts a truncation offset
    into every formation energy.
    """
    v = params if params.dim() == 2 else params.unsqueeze(0)
    if structure is not None and structure.lower() != model._effective_structure():
        model = model.__class__(atoms_per_bead=model.atoms_per_bead,
                                mass_amu=getattr(model, "mass_amu", 1.0))
        model.set_structure(structure)
    p = model._unpack(v)
    C = model.derived_F_constants(p)
    a0 = model.equilibrium_lattice(p, C)
    return model.total_energy(a0, p, C)


TETRAGONAL_PROTOTYPES = frozenset({"L10"})


def _species_degenerate(terms: Dict[str, "SpeciesTerms"]) -> bool:
    """True when every site species carries identical parameters.

    A degenerate L1_0 really IS cubic (it is just fcc with relabelled sites),
    so the cubic elastic engine is exact there -- which is what lets the
    degenerate-identity gate cover L1_0 at all.
    """
    ts = list(terms.values())
    if len(ts) < 2:
        return True
    ref = ts[0]
    return all(
        set(t.p) == set(ref.p)
        and all(torch.equal(t.p[k], ref.p[k]) for k in ref.p)
        and t.structure == ref.structure
        for t in ts[1:]
    )


def alloy_properties(
    prototype: str,
    models: Dict[str, CrEAM_Bulk],
    params: Dict[str, torch.Tensor],
    structures: Optional[Dict[str, str]] = None,
    a_guess: Optional[torch.Tensor] = None,
    rmax_over_a: Optional[float] = None,
    eps: float = 1e-3,
    want_elastic: bool = True,
) -> Dict[str, torch.Tensor]:
    """Full property dict for one ordered binary compound.

    ``models`` / ``params`` / ``structures`` are keyed by the prototype's site
    labels ("A", "B").  ``structures[s]`` is the element's OWN elemental
    reference structure (bcc/fcc/hcp), which sets its ``re`` and its elemental
    reference energy -- it is NOT the compound's structure.

    Returns ``lattice_constant``, ``E_per_atom``, ``formation_energy`` and, for
    the cubic prototypes, ``C11/C12/C44/bulk_modulus``.  Everything is (B,) and
    autograd-connected to every elemental parameter: equilibrium goes through
    ``eam_common.equilibrium_lattice_scan``, whose final Newton step is taken
    with the graph live, so ``da0/dtheta`` is the implicit-function-theorem
    derivative rather than a backprop-through-iterations approximation.
    """
    structures = structures or {}
    terms = {s: SpeciesTerms.build(models[s], params[s], structures.get(s))
             for s in models}
    alloy = OrderedAlloy(prototype, terms, rmax_over_a=rmax_over_a)

    if a_guess is None:
        # Mean of the species' own lattice_x is a neutral, parameter-derived
        # start; the scan brackets +/-20% around it, so it only has to be close.
        a_guess = torch.stack([t.p["lattice_x"] for t in terms.values()],
                              dim=0).mean(dim=0)

    a0 = _c.equilibrium_lattice_scan(alloy.energy_of_a, a_guess)
    E = alloy.energy_of_a(a0)

    comp = alloy.composition
    E_ref = sum(comp[s] * elemental_reference(models[s], params[s],
                                              structures.get(s))
                for s in comp)

    out: Dict[str, torch.Tensor] = {
        "lattice_constant": a0,
        "E_per_atom": E,
        "cohesive_energy": E,
        "formation_energy": E - E_ref,
    }
    if want_elastic:
        if prototype in TETRAGONAL_PROTOTYPES and not _species_degenerate(terms):
            # L1_0 is TETRAGONAL (P4/mmm): its independent constants are
            # C11, C12, C13, C33, C44, C66, and this module pins c/a = 1.  A
            # cubic C11/C12/C44 triplet does not describe it, so emitting one
            # would be a silently-wrong number of exactly the kind
            # ``wiki/Silent-Wrong Elastic Bug.md`` exists to prevent, and the
            # project convention (``wiki/Surface Energy Methods.md``) is to
            # return NaN by design instead.  Note this is a LABELLING limit,
            # not a numerical one: a0, E_per_atom and formation_energy above
            # are still the honest c/a = 1 constrained values.
            nan = torch.full_like(a0, float("nan"))
            out.update(C11=nan, C12=nan, C44=nan, bulk_modulus=nan,
                       elastic_valid=False,
                       elastic_note="L1_0 is tetragonal; cubic Cij not defined "
                                    "(c/a pinned to 1, no tetragonal engine)")
        else:
            # The parent lattice supplies the volume per atom (B2 -> 2 atoms
            # per cubic cell like bcc; L1_2 / L1_0 -> 4 like fcc), which is all
            # elastic_constants_cubic needs the structure name for.
            el = _c.elastic_constants_cubic(
                a0, alloy.parent, lambda F: alloy.energy_at_strain(a0, F),
                eps=eps)
            out.update(C11=el["C11"], C12=el["C12"], C44=el["C44"],
                       bulk_modulus=el["BM"], elastic_valid=True)
    return out
