"""
eam_common.py
=============
Shared infrastructure for the EAM-emulator family.

Provides
--------
* `LatticeShells` — multiplicity + |r|/a tables for BCC, FCC, HCP-ideal.
* `equilibrium_lattice_scan(...)` — robust 1D lattice minimisation
  (golden-section + Newton polish) that does NOT need a hand-built
  Newton solver per emulator.
* `relaxed_structure_energies(...)` — shared relaxed BCC/FCC/free-c/a-HCP
  energies, native-phase margin, and ideal-HCP ANNNI diagnostic.
* `generalized_stacking_fault_line(...)` — shared differentiable BCC/FCC/HCP
  explicit GSFE curve, USFE/ISFE and normal-relaxation diagnostics.
* `directional_youngs_modulus_cubic(...)` / `youngs_modulus_hcp_c_axis(...)`
  — tensor-derived moduli for comparison with finite-temperature MD tension.
* `elastic_constants_cubic(...)` — closed-form finite-difference
  C11/C12/C44 evaluator given a callable E(F) for any cubic lattice.
* Unit constants (EV_PER_A3_TO_GPA, AMU_TO_G, etc.).
* `density_g_cm3(structure, a, mass_amu)` — convenience density formula.

All routines are pure-torch, batched, and autograd-safe.
"""
from __future__ import annotations
import itertools
import math
import os
import sys
import types
import inspect
import hashlib
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock
from functools import lru_cache, wraps
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch


# Family adapters load this file under several importlib aliases. Share the
# cache ONLY between aliases of this exact source path, never with an immutable
# campaign snapshot. Entries contain read-only geometry, not potential values,
# fitted lattice constants, relaxation solutions, or autograd graphs.
_cache_module_name = "_eam_geometry_" + hashlib.sha256(
    os.path.realpath(__file__).encode()).hexdigest()[:24]
if _cache_module_name not in sys.modules:
    _state = types.ModuleType(_cache_module_name)
    _state.entries = OrderedDict()
    _state.bytes = 0
    _state.hits = _state.misses = 0
    _state.max_bytes = 128 * 1024 * 1024
    _state.max_entries = 64
    _state.disabled = ContextVar(_cache_module_name + "_disabled", default=False)
    _state.lock = RLock()
    sys.modules[_cache_module_name] = _state
_geometry_state = sys.modules[_cache_module_name]


def clear_geometry_cache():
    """Release cached geometry (including device tensors); never caller data."""
    with _geometry_state.lock:
        _geometry_state.entries.clear()
        _geometry_state.bytes = _geometry_state.hits = _geometry_state.misses = 0


def geometry_cache_info():
    """Resident storage is bounded across all properties and device indices."""
    s = _geometry_state
    return dict(entries=len(s.entries), bytes=s.bytes, hits=s.hits,
                misses=s.misses, max_bytes=s.max_bytes, max_entries=s.max_entries)


@contextmanager
def geometry_cache_disabled():
    """Uncached reference path for parity tests and memory diagnostics."""
    token = _geometry_state.disabled.set(True)
    try:
        yield
    finally:
        _geometry_state.disabled.reset(token)


def _geometry_storage_bytes(value):
    storages = {}
    def visit(v):
        if torch.is_tensor(v):
            if v.requires_grad or v.grad_fn is not None:
                raise ValueError("geometry cache cannot retain an autograd graph")
            storage = v.untyped_storage()
            storages[(str(v.device), storage.data_ptr())] = storage.nbytes()
        elif isinstance(v, dict):
            for item in v.values():
                visit(item)
        elif isinstance(v, (tuple, list)):
            for item in v:
                visit(item)
    visit(value)
    return sum(storages.values())


def _cached_geometry(builder):
    """Private pure-geometry builders only; callers must not mutate results.

    Full scalar keys include dtype and resolved CUDA index. Oversized entries
    are computed normally but not retained. The byte accounting deliberately
    overcounts storage shared across entries, keeping the bound conservative.
    """
    signature = inspect.signature(builder)
    builder_path = os.path.realpath(builder.__code__.co_filename)
    def cached(*args, **kwargs):
        s = _geometry_state
        if s.disabled.get() or os.environ.get("EAM_GEOMETRY_CACHE", "1") == "0":
            return builder(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if any(torch.is_tensor(v) for v in bound.arguments.values()):
            raise TypeError("geometry cache keys must be scalar metadata, not tensors")
        if "device" in bound.arguments:
            dev = torch.device(bound.arguments["device"] or "cpu")
            if dev.type == "cuda" and dev.index is None:
                dev = torch.device("cuda", torch.cuda.current_device())
            bound.arguments["device"] = dev
        key = (builder_path, builder.__qualname__, tuple(bound.arguments.items()))
        if key in s.entries:
            s.hits += 1
            value, size = s.entries.pop(key)
            s.entries[key] = value, size
            return value
        s.misses += 1
        # An inference-only caller must not poison later autograd calls with
        # inference tensors (which cannot be saved for backward).
        with torch.inference_mode(False):
            value = builder(*bound.args, **bound.kwargs)
        size = _geometry_storage_bytes(value)
        if size <= s.max_bytes and s.max_entries > 0:
            while s.entries and (s.bytes + size > s.max_bytes
                                 or len(s.entries) >= s.max_entries):
                _, (_, old_size) = s.entries.popitem(last=False)
                s.bytes -= old_size
            s.entries[key] = value, size
            s.bytes += size
        return value
    @wraps(builder)
    def wrapped(*args, **kwargs):
        # Reentrant because geometry builders can reuse other cached builders.
        with _geometry_state.lock:
            return cached(*args, **kwargs)
    return wrapped

# ---------------------------------------------------------------------
# Unit constants
# ---------------------------------------------------------------------
EV_PER_A3_TO_GPA       = 160.21766208
EV_PER_A2_TO_MJ_PER_M2 = 16021.76620
AMU_TO_G               = 1.66053906660e-24
A3_TO_CM3              = 1.0e-24


# ---------------------------------------------------------------------
# Surface geometry (single source of truth)
# ---------------------------------------------------------------------
# Plane normal (unnormalised) and the area one surface atom occupies on each
# (hkl) plane, in units of a^2.  Lives here rather than in the emulators or in
# properties_core because BOTH consume it, and a silently divergent planar
# density is invisible: it rescales every S(hkl) for that plane by a constant
# and still looks like a plausible surface energy.
#
# Validated by a reference-free identity requiring no literature:
#
#     A_per_atom(hkl) * d_interplanar(hkl) == Omega_per_atom
#
# which holds to machine precision for all six rows (see tests/test_surfaces).
SURFACE_GEOMETRY: Dict[str, Dict[str, tuple]] = {
    "bcc": {                                     # Omega = a^3/2
        "S100": ((1.0, 0.0, 0.0), 1.0),
        "S110": ((1.0, 1.0, 0.0), math.sqrt(2.0) / 2.0),
        "S111": ((1.0, 1.0, 1.0), math.sqrt(3.0)),
    },
    "fcc": {                                     # Omega = a^3/4
        "S100": ((1.0, 0.0, 0.0), 0.5),
        "S110": ((1.0, 1.0, 0.0), math.sqrt(2.0) / 2.0),
        "S111": ((1.0, 1.0, 1.0), math.sqrt(3.0) / 4.0),
    },
    # HCP (ideal c/a = sqrt(8/3)), Omega = a^3 * sqrt(2)/2 -- see LatticeShells.
    # Both rows and their interplanar spacings below were derived from the
    # ACTUAL 4-atom orthorhombic basis in _SUPERCELL_CELL["hcp"] (never assumed),
    # cross-checked by the same reference-free A*d == Omega identity used for
    # bcc/fcc -- see scratchpad/hcp_slab_geom.py and test_geometry_identity.
    #
    # S0001 (basal): normal = c-axis. The two sublattices (A at z=0, B at z=c/2)
    # interleave into a SINGLE uniform grid, step c/2 -- the standard ABAB
    # close-packed stacking, no surprises.
    #
    # S10m10 (first-order prism): normal = a1's in-plane perpendicular (the
    # y-edge of the orthorhombic cell). Unlike basal, the A and B sublattices
    # do NOT interleave evenly here: within one y-period (sqrt(3)a) the four
    # basis atoms sit at y/a = 0(A), 0.28868(B), 0.86603(A), 1.15470(B) --
    # alternating gaps of 0.28868a and 0.57735a, NOT a uniform step. This is
    # real hcp crystallography (the prism plane is a "puckered" double sheet),
    # not a modelling choice -- see `_hcp_slab_pattern` below, which reads these
    # positions directly off the basis instead of assuming uniformity.
    "hcp": {
        "S0001":  ((0.0, 0.0, 1.0), math.sqrt(3.0) / 2.0),
        "S10m10": ((0.0, 1.0, 0.0), math.sqrt(8.0 / 3.0)),
    },
}

# Interplanar spacings d(hkl) in units of a -- kept beside the areas because
# they are what makes the identity above checkable. For HCP these are the
# AVERAGE spacing (period / atoms-per-period), since S10m10's real spacing is
# non-uniform (see above) -- the identity A*d == Omega only needs the average.
INTERPLANAR_SPACING: Dict[str, Dict[str, float]] = {
    "bcc": {"S100": 0.5,
            "S110": 1.0 / math.sqrt(2.0),
            "S111": 1.0 / (2.0 * math.sqrt(3.0))},
    "fcc": {"S100": 0.5,
            "S110": 1.0 / (2.0 * math.sqrt(2.0)),
            "S111": 1.0 / math.sqrt(3.0)},
    "hcp": {"S0001":  math.sqrt(2.0 / 3.0),          # c/(2a), 2 layers / period c
            "S10m10": math.sqrt(3.0) / 4.0},          # sqrt(3)a/4, 4 layers / period sqrt(3)a
}

# Neighbour-enumeration radius for the half-space surface sum, in units of a.
# BCC 2.20 spans shells 1..7 and reproduces the flagship's explicit 7-shell set
# byte-for-byte -- it is fixed by back-compatibility, not by physics.  FCC has
# no such legacy, so it enumerates far enough (shells 1..12) that the
# *potential's own* cutoff decides which bonds count instead of this constant
# silently truncating them; the tests assert the sum is converged in rmax.
# HCP uses the complete default bulk radius. Production adapters further size
# it from each potential's cutoff; legacy 2.20 HCP sums omitted active tails.
SURFACE_RMAX_OVER_A: Dict[str, float] = {"bcc": 2.20, "fcc": 2.60, "hcp": 3.60}

# Neighbour-enumeration radius for the VACANCY sums, in units of a.  Split from
# SURFACE_RMAX_OVER_A on purpose: the two ask different questions -- kept as two
# tables (not merged back now that hcp has both) so a future divergence between
# them stays visible instead of silently coupled. HCP's legacy 2.20 is only a
# minimum: the production adapter expands to the actual potential cutoff and,
# for relaxation, adds a neighbor skin and enlarges the periodic cell.
VACANCY_RMAX_OVER_A: Dict[str, float] = {"bcc": 2.20, "fcc": 2.60, "hcp": 2.20}


# ---------------------------------------------------------------------
# Multi-layer slab surface energies (generalises the flagship's uniform-grid
# layer sum to structures with more than one sublattice, i.e. HCP)
# ---------------------------------------------------------------------
# The flagship's `surface_energies_slab` (BCC/FCC) truncates ONE neighbour-
# vector set at n_layers uniformly-spaced positions (k+0.5)*d_norm and keeps
# whichever neighbours land inside the absolute window [0, n_layers*d_norm] --
# BCC/FCC are single-sublattice Bravais lattices, so every atom is
# crystallographically identical and one neighbour set is enough.
#
# HCP has a 2-atom basis: an A-atom's neighbour-vector set is NOT the same as
# a B-atom's (see `all_neighbor_vectors`'s docstring), and its S10m10 facet's
# atomic layers are not even uniformly spaced (see SURFACE_GEOMETRY above).
# `_hcp_slab_pattern` below reads both facts directly off the real 4-atom basis
# (never hand-derived) and returns, per facet: the actual layer positions
# within one structural period, which SUBLATTICE FLAVOUR occupies each one,
# and each flavour's own full neighbour-vector set. BCC/FCC are handled by the
# trivial one-flavour / one-position-per-period case of the same machinery, so
# there is one code path, not an hcp-only special case -- checked against the
# flagship's own BCC reference numbers as a regression (test_surfaces_vacancy).
#
# A rigid choice of coordinate origin for the window (atom position vs. window
# edge) does not change which neighbours are in or out of a finite slab -- only
# the RELATIVE atom-to-edge distance does. Placing each window edge at the
# midpoint between the outermost included layer and the next one (using the
# ACTUAL, possibly non-uniform, gap there) reproduces the flagship's
# (k+0.5)*d_norm convention for the uniform BCC/FCC case up to that harmless
# origin shift, and generalises correctly to HCP's non-uniform gaps.
@_cached_geometry
def _hcp_slab_pattern(dtype, device, rmax_over_a=None):
    """S0001/S10m10 -> (positions (K,), flavor_ids (list[int]), period, vecs_by_flavor).

    Flavour 0/1 = the A/B sublattice basis atoms in `_SUPERCELL_CELL["hcp"]`
    (indices 0,1 = A at z=0; indices 2,3 = B at z=c/2). Positions are the
    ACTUAL (z or y) coordinates of those basis atoms, in units of a -- read
    off the basis table, not assumed uniform.
    """
    cell, basis = _SUPERCELL_CELL["hcp"]
    axis_of = {"S0001": 2, "S10m10": 1}
    flavor_of_index = {0: 0, 1: 0, 2: 1, 3: 1}
    radius = SURFACE_RMAX_OVER_A["hcp"] if rmax_over_a is None else rmax_over_a
    e = enumerate_neighbor_vectors("hcp", rmax_over_a=radius, dtype=dtype)
    vecs_AA = e["vecs_AA"].to(device=device)
    vecs_AB = e["vecs_AB"].to(device=device)
    # `enumerate_neighbor_vectors` builds hcp in a HEXAGONAL frame (a2 =
    # (-1/2, +sqrt(3)/2, 0), B-offset b = a1/3 + 2a2/3 + c/2 = (0, +0.57735,
    # c/2)); `_SUPERCELL_CELL["hcp"]` is ORTHORHOMBIC, with its B atom at
    # y = +0.28868. Those two frames are MIRRORED in y: the hexagonal B
    # sublattice has y = 0.57735 + 0.86603 j, which cannot equal +0.28868 for
    # any integer j. So the AB vectors must be negated to express them in the
    # frame the POSITIONS above are read from -- flavour 0 (A, y=0) is
    # cat(AA, -AB) and flavour 1 (B, y=0.28868) is cat(AA, +AB), each verified
    # as a full 56-vector set against a brute-force lattice out to rmax=2.2.
    #
    # Getting this backwards mirrors the puckered (10-11) stack: flavour 0 then
    # carries its wide 0.57735 gap ABOVE instead of below, the slab cuts the
    # narrow side, and the top prism layer keeps Z=10 where it must be Z=8 --
    # 4 broken bonds per a*c cell instead of 6, i.e. gamma(10-10) 33% too low
    # and BELOW gamma(0001), inverting the physical facet ordering.
    # Neither the zero-vacuum control nor the basal facet can catch this:
    # negating AB preserves every bond LENGTH (so the untruncated bulk sum is
    # unchanged to 0.0), and basal's stack is uniform with the two sublattices
    # mirror-equivalent along z. Only the puckered prism facet is sensitive.
    vecs_by_flavor = {0: torch.cat([vecs_AA, -vecs_AB], dim=0),
                      1: torch.cat([vecs_AA, vecs_AB], dim=0)}
    out = {}
    for key, axis in axis_of.items():
        raw = sorted({(round(basis[i][axis] * cell[axis], 9), flavor_of_index[i])
                      for i in range(4)})
        positions = torch.tensor([p for p, _ in raw], dtype=dtype, device=device)
        flavor_ids = [f for _, f in raw]
        period = cell[axis]
        out[key] = (positions, flavor_ids, period, vecs_by_flavor)
    return out


@_cached_geometry
def _slab_pattern(s: str, rmax: float, dtype, device):
    """facet -> (positions (K,), flavor_ids, period, vecs_by_flavor) for any structure.

    The single source of slab stacking geometry, shared by the unrelaxed
    :func:`surface_energies_slab` and the relaxed
    :func:`surface_energies_slab_relaxed` so the two cannot drift apart.

    A cubic facet is the degenerate case of the HCP pattern: one atom type per
    plane (``K=1``, one flavour, one shared neighbour set) on a uniform grid
    whose period IS the interplanar spacing, so ``pos(k) = k * d_norm``.

    The caller's radius is honored for every structure. A truncated HCP slab
    cannot be subtracted from a complete bulk reference: its spurious excess
    grows with layer count even in the zero-vacuum control.
    """
    if s == "hcp":
        return _hcp_slab_pattern(dtype, device, rmax)
    vecs = enumerate_neighbor_vectors(s, rmax_over_a=rmax, dtype=dtype)["vecs"].to(device)
    pattern = {}
    for key in SURFACE_GEOMETRY[s]:
        d_norm = INTERPLANAR_SPACING[s][key]
        pattern[key] = (torch.tensor([0.0], dtype=dtype, device=device), [0], d_norm,
                        {0: vecs})
    return pattern


def _layer_positions(positions, flavor_ids, period, K):
    """``pos(k)`` -> the absolute stacking coordinate of layer ``k``, in units of a.

    Layers are indexed by a single running integer that walks the K-atom
    stacking motif and advances one period every K steps, so negative and
    beyond-the-slab indices stay meaningful (the window edges in
    :func:`surface_energies_slab` and the neighbour-plane table in
    :func:`surface_energies_slab_relaxed` both evaluate it out of range).
    """
    host_positions = positions.detach().cpu().tolist()
    def pos(k: int) -> float:
        return period * (k // K) + host_positions[k % K]
    return pos


# A neighbour's coordinate along the stacking axis must coincide with one of the
# lattice planes, since every neighbour IS a lattice atom. This is the tolerance
# for that match, in units of a; a miss means the stacking motif is incomplete
# rather than that the neighbour sits between planes, so it is raised, not masked.
_SLAB_POS_TOL = 1e-6


def surface_energies_slab(
    closures,
    a0: torch.Tensor,
    E_bulk_per_atom: torch.Tensor,
    structure: str,
    n_layers: int = 10,
    rmax_over_a: Optional[float] = None,
    zero_vacuum: bool = False,
) -> Dict[str, torch.Tensor]:
    """Multi-layer slab S(hkl) (mJ/m^2), driven by ``closures.energy_of_neighbors``.

    Generalises the flagship's per-class BCC/FCC ``surface_energies_slab`` to
    any structure with a facet row in :data:`SURFACE_GEOMETRY`, including HCP.

    ``zero_vacuum=True`` disables the slab window entirely (every layer's
    reference atom keeps its FULL neighbour set, i.e. the true bulk
    environment for that sublattice flavour) -- this is the reference-free
    "zero vacuum" control: with no truncation, ``E_slab`` must equal
    ``n_layers * E_bulk_per_atom`` exactly, since the untruncated neighbour
    sets are (by construction, via ``all_neighbor_vectors``) the same full
    environment the bulk energy is computed from. A nonzero residual here
    means the slab neighbour geometry disagrees with the bulk reference, not a
    surface-physics effect -- see the project's prior bulk-reference bugs.
    """
    dtype, device = a0.dtype, a0.device
    s = structure.lower()
    nan = torch.full_like(a0, float("nan"))
    if s not in SURFACE_GEOMETRY:
        return {k: nan.clone() for k in ("S100", "S110", "S111")}
    if closures.energy_of_neighbors is None:
        return {k: nan.clone() for k in SURFACE_GEOMETRY[s]}

    rmax = rmax_over_a if rmax_over_a is not None else SURFACE_RMAX_OVER_A[s]
    out: Dict[str, torch.Tensor] = {}

    pattern = _slab_pattern(s, rmax, dtype, device)

    for key, (nhat_dir, _area) in SURFACE_GEOMETRY[s].items():
        positions, flavor_ids, period, vecs_by_flavor = pattern[key]
        nhat = torch.tensor(nhat_dir, dtype=dtype, device=device)
        nhat = nhat / torch.linalg.norm(nhat)
        K = positions.shape[0]
        pos = _layer_positions(positions, flavor_ids, period, K)

        # ONE fixed absolute window for the whole slab, shared by every layer
        # -- not a per-layer local window. This mirrors the flagship's own
        # convention exactly: z_layers[k] = (k+0.5)*d_norm, window=[0,
        # n_layers*d_norm], i.e. the window edges sit half a period beyond the
        # first and last real layer. Using the *actual* (possibly non-uniform)
        # gap before layer 0 and after layer n_layers-1 generalises this to
        # HCP without changing the BCC/FCC uniform-grid answer (verified
        # against the flagship's own reference numbers as a regression).
        #
        # An earlier version of this function computed z_lo/z_hi PER k around
        # pos(k) itself -- a bug that truncated every layer as if it were a
        # surface layer, not just the true boundary ones (found via the BCC
        # regression check: it did not reproduce the flagship's numbers, and
        # the resulting "surface energy" grew exactly linearly with n_layers
        # instead of converging -- both symptoms of every layer losing bonds).
        z_lo = float(0.5 * (pos(-1) + pos(0)))
        z_hi = float(0.5 * (pos(n_layers - 1) + pos(n_layers)))

        E_slab = torch.zeros_like(a0)
        for k in range(n_layers):
            flav = flavor_ids[k % K]
            vecs_k = vecs_by_flavor[flav]
            z_offs = (vecs_k * nhat.unsqueeze(0)).sum(dim=-1)     # (Nv,)
            if zero_vacuum:
                kept = vecs_k
            else:
                z_neigh = float(pos(k)) + z_offs
                keep = (z_neigh >= z_lo - 1e-9) & (z_neigh <= z_hi + 1e-9)
                kept = vecs_k[keep]
            E_slab = E_slab + closures.energy_of_neighbors(a0, kept)

        A_atom = SURFACE_GEOMETRY[s][key][1] * a0 ** 2
        E_excess = E_slab - n_layers * E_bulk_per_atom
        out[key] = E_excess / (2.0 * A_atom) * EV_PER_A2_TO_MJ_PER_M2
    return out


@_cached_geometry
def _surface_layer_geometry(s, rmax, facet, n_layers, dtype, device):
    """Fixed slab neighbors and planes; independent of relaxation/parameters."""
    positions, flavors, period, vectors = _slab_pattern(s, rmax, dtype, device)[facet]
    nhat = torch.tensor(SURFACE_GEOMETRY[s][facet][0], dtype=dtype, device=device)
    nhat = nhat / torch.linalg.norm(nhat)
    K = positions.shape[0]
    pos = _layer_positions(positions, flavors, period, K)
    z_lay0 = torch.tensor([pos(k) for k in range(n_layers)], dtype=dtype, device=device)
    n_tab = list(range(-n_layers, 2 * n_layers))
    z_tab = torch.tensor([pos(n) for n in n_tab], dtype=dtype, device=device)
    n_tab_t = torch.tensor(n_tab, dtype=torch.long, device=device)
    layer_map = []
    for k in range(n_layers):
        vecs_k = vectors[flavors[k % K]]
        z_offs = (vecs_k * nhat.unsqueeze(0)).sum(dim=-1)
        r_sq = (vecs_k ** 2).sum(dim=-1)
        lat_sq = (r_sq - z_offs ** 2).clamp(min=0.0)
        gap = ((pos(k) + z_offs).unsqueeze(-1) - z_tab.unsqueeze(0)).abs()
        best = gap.argmin(dim=-1)
        hit = gap.gather(-1, best.unsqueeze(-1)).squeeze(-1)
        if bool((hit > _SLAB_POS_TOL).any()):
            raise ValueError(
                f"{s} {facet}: {int((hit > _SLAB_POS_TOL).sum())} of {len(hit)} "
                f"neighbours of layer {k} do not sit on any plane of the "
                f"stacking motif (worst miss {float(hit.max()):.3e} a). The "
                f"motif in _slab_pattern is incomplete for this facet.")
        k_ns = n_tab_t[best]
        valid = (k_ns >= 0) & (k_ns < n_layers)
        layer_map.append((k_ns.clamp(0, n_layers - 1), valid, lat_sq))
    return z_lay0, tuple(layer_map)


def surface_energies_slab_relaxed(
    make_pair_terms,
    a0: torch.Tensor,
    E_bulk_per_atom: torch.Tensor,
    structure: str,
    n_layers: int = 10,
    n_relax: int = 2,
    rmax_over_a: Optional[float] = None,
    dz_clamp: float = 0.15,
    n_newton: int = 1,
    newton_tol: float = 1e-9,
) -> Dict[str, torch.Tensor]:
    """Multi-layer slab S(hkl) (mJ/m^2) WITH one-Newton-step outer relaxation.

    ``n_newton``: damped Newton iterations for the inner solve. Default 1 is
    the historical single step (bit-identical path, plus the variational floor
    below). n_newton > 1 iterates with |H|-regularized steps, per-bird
    monotone-descent backtracking, and a total-|dz| cap at 0.45x the smallest
    interlayer gap -- converging the rigid-layer relaxation instead of
    stopping ~1 step from it (the single step captured only 2-73% of the true
    relaxation vs LAMMPS full CG; see the flagship's
    surface_energies_slab_newton docstring for the measurements).

    Structure-agnostic generalisation of the flagship's
    ``CrEAM_Bulk.surface_energies_slab_newton``: it reproduces that method's
    numerics byte-for-byte on cubic lattices, but drives the physics through
    the *same* factored-closure factory the relaxed vacancy energy already uses
    (``make_pair_terms(detach) -> (pair_terms, embedding)``), so any potential
    class exposing that factory -- Zhou, ZhouFosterSills, DawBaskes -- gets the
    identical relaxed-surface pipeline instead of a per-class copy hard-wired to
    one energy form.

    The relaxed degree of freedom is a rigid outward/inward displacement of the
    ``n_relax`` outermost layers on each face (antisymmetric across the slab).
    The inner Newton step is taken on *detached* parameters; the returned energy
    is one full-graph evaluation at the Newton fixed point ``dz*``, so by the
    envelope theorem (``dE/d(dz)=0`` there) ``dE/dtheta`` is exact to first order
    -- no backprop through the optimiser, matching the vacancy relaxer's
    contract.

    HCP is supported alongside bcc/fcc. The layer bookkeeping runs on the shared
    :func:`_slab_pattern` motif rather than the flagship's cubic ``round(z/d)``
    map, which assumed one atom type per plane on a uniformly spaced grid and so
    could not express either HCP facet: basal stacks two mirror sublattices on a
    uniform grid, and prism stacks four planes at the non-uniform gaps
    ``0.289 a`` and ``0.577 a``. Each neighbour is instead matched to the plane
    it actually sits on, by coordinate, against the padded motif table. For a
    cubic facet the motif degenerates to ``pos(k) = k*d_norm`` and the match
    returns ``k + round(z_offs/d_norm)``, so bcc and fcc stay bit-identical to
    the flagship.

    The relaxed coordinate stays the rigid displacement of the ``n_relax``
    outermost planes, which for HCP moves whole A or B planes and therefore
    preserves the ideal ``c/a = sqrt(8/3)`` the emulator's HCP supercell pins:
    this relaxes the surface normal profile, not the internal ``c/a``, and it
    does not sample the basal-plane buckling that a full ionic relaxation would.
    Both HCP faces are cut on the wide ``0.577 a`` gap at ``n_layers=10``
    (layer 0 opens one and layer 9 closes one), so the two terminations are
    equivalent and the antisymmetric pairing below is well posed.

    ``make_pair_terms(detach)`` must return ``(pair_terms, embedding)`` where
    ``pair_terms(a0, r) -> (phi_masked, f_e_masked)`` are the cutoff-masked pair
    and electron-density terms at radii ``r`` (shape ``(B, Nv)``), and
    ``embedding(rho) -> F(rho)`` is the embedding function (it broadcasts the
    ``(B,)`` embedding constants against a trailing site axis, so ``rho`` is
    passed as ``(B, 1)`` here and squeezed back).
    """
    dtype, device = a0.dtype, a0.device
    s = structure.lower()
    B = a0.shape[0]
    nan = torch.full_like(a0, float("nan"))
    if s not in SURFACE_GEOMETRY:
        return {k: nan.clone() for k in ("S100", "S110", "S111")}
    rmax = rmax_over_a if rmax_over_a is not None else SURFACE_RMAX_OVER_A[s]
    pair_terms_d, embed_d = make_pair_terms(True)     # detached inner Newton
    pair_terms_f, embed_f = make_pair_terms(False)    # full-graph envelope

    def _embed(embed, rho):
        # embedding constants carry a (B,1) site axis; feed rho as (B,1).
        return embed(rho.unsqueeze(-1)).squeeze(-1)

    out: Dict[str, torch.Tensor] = {}
    for key, (ndir, area_units) in SURFACE_GEOMETRY[s].items():
        z_lay0, layer_map = _surface_layer_geometry(
            s, rmax, key, n_layers, dtype, device)

        def slab_E(dz_outer, pair_terms, embed):
            dz_full = torch.zeros(B, n_layers, dtype=dtype, device=device)
            dz_full[:, :n_relax] = dz_outer
            dz_full[:, n_layers - n_relax:] = -dz_outer.flip(-1)
            z_layers = z_lay0.unsqueeze(0) + dz_full                # (B, N)
            E_slab = torch.zeros(B, dtype=dtype, device=device)
            for k in range(n_layers):
                k_ns_safe, valid, lat_sq = layer_map[k]
                z_neigh = z_layers[:, k_ns_safe]                    # (B, Nv)
                z_atom = z_layers[:, k].unsqueeze(-1)               # (B, 1)
                delta_z = z_neigh - z_atom
                r_sq_a2 = lat_sq.unsqueeze(0) + delta_z ** 2
                r = a0.unsqueeze(-1) * torch.sqrt(r_sq_a2 + 1e-20)  # (B, Nv)
                in_layer = valid.unsqueeze(0).to(r.dtype).expand(B, -1)
                phi_m, f_m = pair_terms(a0, r)                      # cutoff already applied
                pair = 0.5 * (phi_m * in_layer).sum(dim=-1)
                rho = (f_m * in_layer).sum(dim=-1)
                E_slab = E_slab + pair + _embed(embed, rho)
            return E_slab

        if n_newton <= 1:
            # ---- inner Newton step on detached params (diagonal Hessian) ----
            with torch.enable_grad():
                dz0 = torch.zeros(B, n_relax, dtype=dtype, device=device,
                                  requires_grad=True)
                E0 = slab_E(dz0, pair_terms_d, embed_d)
                g = torch.autograd.grad(E0.sum(), dz0, create_graph=True)[0]
                H_diag = torch.zeros_like(g)
                for j in range(n_relax):
                    H_diag[:, j] = torch.autograd.grad(
                        g[:, j].sum(), dz0, retain_graph=(j < n_relax - 1),
                    )[0][:, j]
            dz_star = (-g.detach() / (H_diag.detach() + 1e-6)).clamp(-dz_clamp, dz_clamp)
        else:
            # ---- damped iterated Newton (detached params) ----
            # Same contract as the flagship's n_newton>1 path: |H|-regularized
            # steps, per-bird monotone-descent backtracking, total-|dz| capped
            # at 0.45x the smallest interlayer gap (hcp stacking is
            # non-uniform, so use the minimum).
            gaps = (z_lay0[1:] - z_lay0[:-1])
            dz_total_cap = 0.45 * float(gaps.min())
            dz = torch.zeros(B, n_relax, dtype=dtype, device=device)
            with torch.no_grad():
                E_cur = slab_E(dz, pair_terms_d, embed_d)
            for _it in range(n_newton):
                with torch.enable_grad():
                    dzv = dz.clone().requires_grad_(True)
                    E0 = slab_E(dzv, pair_terms_d, embed_d)
                    g = torch.autograd.grad(E0.sum(), dzv, create_graph=True)[0]
                    H_diag = torch.zeros_like(g)
                    for j in range(n_relax):
                        H_diag[:, j] = torch.autograd.grad(
                            g[:, j].sum(), dzv, retain_graph=(j < n_relax - 1),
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
                        E_c = slab_E(cand, pair_terms_d, embed_d)
                        better = (~accepted) & (E_c < E_cur - 1e-14)
                        if bool(better.any().item()):
                            new_dz[better] = cand[better]
                            new_E[better] = E_c[better]
                            accepted |= better
                        t *= 0.5
                if not bool(accepted.any().item()):
                    break
                dz, E_cur = new_dz, new_E
            dz_star = dz

        # ---- outer envelope evaluation on the full parameter graph ----
        E_relax = slab_E(dz_star, pair_terms_f, embed_f)

        # Variational floor: relaxation can only LOWER the slab energy. The inner
        # Newton step is unguarded against non-convexity -- if the rigid-layer
        # coordinate has non-positive curvature (H_diag <= 0), Newton steps to a
        # *maximum* and E_relax > E(dz=0). The Zhou form is convex here (all bcc/
        # fcc metals relax downhill, so this branch is inactive and the result
        # stays bit-identical to the flagship newton), but other energy forms
        # (e.g. Daw-Baskes) and pathological wide-box parameter draws can hit
        # negative curvature. Clamp to the unrelaxed (dz=0) energy per bird so a
        # failed Newton step degrades to "no relaxation", never to a wrong
        # (higher) surface energy that would corrupt the campaign loss. Both
        # branches are on the full graph, so gradients flow through whichever
        # is selected (envelope theorem still holds at dz*; at the floor dz=0 is
        # a valid stationary-free evaluation).
        E_zero = slab_E(torch.zeros_like(dz_star), pair_terms_f, embed_f)
        E_relax = torch.minimum(E_relax, E_zero)

        A_face = area_units * a0 ** 2
        E_excess = E_relax - n_layers * E_bulk_per_atom
        out[key] = E_excess / (2.0 * A_face) * EV_PER_A2_TO_MJ_PER_M2
    return out


# ---------------------------------------------------------------------
# Vacancy formation energy
# ---------------------------------------------------------------------
def all_neighbor_vectors(structure: str, rmax_over_a: float = 2.60,
                         dtype=torch.float64) -> torch.Tensor:
    """Full neighbour set of ONE reference atom, in units of a -- any structure.

    HCP has a 2-atom basis, so `enumerate_neighbor_vectors` hands its A- and
    B-sublattice neighbours back separately: callers that relax the internal
    sublattice displacement need to tell them apart.  A vacancy does not care
    which sublattice a neighbour sits on -- only |d| enters the shell sum -- so
    they are concatenated here.  BCC/FCC already return a single set.
    """
    e = enumerate_neighbor_vectors(structure, rmax_over_a=rmax_over_a, dtype=dtype)
    if "vecs" in e:
        return e["vecs"]
    return torch.cat([e["vecs_AA"], e["vecs_AB"]], dim=0)


def vacancy_formation_unrelaxed(
    energy_of_neighbors: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    a0: torch.Tensor,
    E_bulk_per_atom: torch.Tensor,
    structure: str,
    rmax_over_a: float = 2.60,
    dtype=torch.float64,
) -> torch.Tensor:
    """Unrelaxed vacancy formation energy E_v^unrel (eV), batched over birds.

    Definition
    ----------
    Remove one atom from a perfect crystal of N atoms, holding every other atom
    fixed, and reference the removed atom to the bulk reservoir:

        E_v = E(N-1, vacancy) - (N-1)/N * E(N, perfect)
            = sum_{i != v} E_i  -  (N-1) * E_bulk
            = sum_{i != v} (E_i - E_bulk)

    Only atoms that had the vacancy site v as a neighbour have E_i != E_bulk, so
    the sum is finite and *exact* -- no supercell size convergence is involved.

    The trick that makes it cheap
    -----------------------------
    An atom i sitting at displacement d from the vacancy loses exactly ONE bond --
    the one pointing back at v -- and that bond has length |d|. An EAM site energy

        E_i = 1/2 sum_j phi(r_ij) + F(sum_j f(r_ij))

    depends only on the MULTISET of neighbour distances, never on their directions.
    So E_i = E(M \\ {|d|}), where M is atom i's own distance multiset, and

        E_v = sum_{d in neighbours(v)} [ E(M \\ {|d|}) - E_bulk ].

    Everything at the same |d| therefore contributes identically: evaluate ONE
    representative per shell, weight by the shell multiplicity. ~90 closure calls
    become ~10 with no approximation.

    Preconditions (both verified, not assumed)
    ------------------------------------------
    (P1) every site has the same neighbour-distance multiset M -- site equivalence;
    (P2) the energy is a function of distances alone -- true of EAM by construction.

    NOTE: an earlier revision of this docstring justified the trick by *centro-
    symmetry* ("as d runs over the neighbour set so does -d"). That is not the real
    requirement, and stating it as such would wrongly exclude HCP: an HCP site has
    point symmetry D3h, which contains no inversion, yet P1 holds there (its A and
    B sublattice atoms are related by a space-group operation and see identical
    distance multisets -- checked by brute force). Cubic lattices satisfy both the
    old and the new statement, so nothing about BCC/FCC changes.

    Note this is the *unrelaxed* value; real VFE relaxes the neighbours inward
    and is lower (typically by 1-5% in EAM metals). Literature VFE is relaxed,
    so compare accordingly -- see vacancy_formation_relaxed().
    """
    s = structure.lower()
    vecs = all_neighbor_vectors(s, rmax_over_a=rmax_over_a, dtype=dtype)
    vecs = vecs.to(device=a0.device)
    r = torch.linalg.norm(vecs, dim=-1)

    # Group neighbours into shells by |r| (units of a).
    r_round = torch.round(r * 1e6) / 1e6
    shells = torch.unique(r_round)

    E_v = torch.zeros_like(a0)
    for rs in shells:
        idx = torch.nonzero(r_round == rs, as_tuple=False).squeeze(-1)
        mult = int(idx.numel())
        keep = torch.ones(vecs.shape[0], dtype=torch.bool, device=vecs.device)
        keep[idx[0]] = False                      # drop ONE representative bond
        E_i = energy_of_neighbors(a0, vecs[keep])  # (B,)
        E_v = E_v + mult * (E_i - E_bulk_per_atom)
    return E_v


# ---------------------------------------------------------------------
# Relaxed vacancy formation energy (explicit periodic supercell)
# ---------------------------------------------------------------------
# The unrelaxed sum above is exact and costs ~10 closure calls.  Relaxation is
# a different animal: the neighbours move, so there is no symmetry shortcut and
# no way around building a real supercell and minimising it.  That is ~2-3
# orders of magnitude more expensive -- see the benchmark in the module docs and
# `wiki/FCC Surfaces and Vacancy Formation.md`.  Use the unrelaxed value to
# screen and this one to report.
#
# Why this needs its own closure contract
# ---------------------------------------
# `energy_of_neighbors(a0, u)` takes u as (Nk,3) *shared across the bird batch*.
# Under relaxation every bird moves its atoms differently, so the shared-u
# contract cannot express the problem.  Rather than widen it to (B,Nk,3) -- which
# still would not give per-atom energies in one call -- this function asks for
# a factory
#
#     make_closures(detach: bool) -> (pair_terms, embedding)
#         pair_terms(a0, r) -> (phi, f_e)   both (B,M), ALREADY cutoff-masked
#         embedding(rho)    -> (B,A)        the F(rho) branch
#
# so the site sum E_i = 1/2 sum_j phi_ij + F(sum_j f_ij) is assembled here while
# the *physics* stays in the potential.
#
# It is a factory, not a closure pair, because relaxation must run on parameters
# that are detached from the autograd graph.  Otherwise every LBFGS line-search
# step backpropagates into the parameter graph and frees it -- the second call
# then dies with "backward through the graph a second time".  Detaching is not a
# workaround for that error; it is what the envelope theorem requires anyway, so
# the factory hands out a detached bundle to relax with and an attached one for
# the single final evaluation.

@_cached_geometry
def _build_vacancy_supercell(
    structure: str,
    L: int,
    rmax_over_a: float,
    dtype: torch.dtype,
    device,
):
    """Site list + minimum-image pair list for the vacancy supercell.

    Shared by :func:`vacancy_formation_relaxed` (full-DOF) and
    :func:`vacancy_formation_relaxed_reduced` (symmetry-reduced) so the two
    relaxers cannot silently drift onto different geometries -- a defect here
    would otherwise show up as a fake "symmetry reduction changed the answer"
    rather than what it actually is (a supercell-construction bug).

    Returns ``(x, box, idx_i, idx_j, base)``:
      x    -- (A,3) site positions in units of a, vacancy (site 0) removed.
      box  -- (3,) supercell edge lengths in units of a.
      idx_i, idx_j, base -- minimum-image pair list: ``base[k]`` is the
      (fixed) image of the bond from site ``idx_i[k]`` to ``idx_j[k]``.
    """
    s = structure.lower()
    # Minimum image is safe only if HALF the SHORTEST box edge exceeds rmax.  For
    # bcc/fcc every edge is L*a; for the hcp orthorhombic cell the edges are
    # L*(a, sqrt(3)a, sqrt(8/3)a), so the x edge -- length L*a -- is the binding
    # one and the condition is numerically the same.
    _min_edge = L * min(_SUPERCELL_CELL[s][0])
    assert 0.5 * _min_edge > rmax_over_a, (
        f"L={L} too small for rmax={rmax_over_a} a (shortest box edge {_min_edge} a): "
        f"minimum image would double-count"
    )
    cell, basis = _SUPERCELL_CELL[s]
    cell_t = torch.tensor(cell, dtype=dtype, device=device)   # (3,) edge lengths / a

    # Sites of the perfect cell, in units of a.  Site 0 is the origin.  The
    # conventional cell is orthorhombic for all three structures, so a site is
    # (integer + fractional) * edge length, per axis.
    sites = torch.tensor(
        [(i + bx, j + by, k + bz)
         for i in range(L) for j in range(L) for k in range(L)
         for bx, by, bz in basis],
        dtype=dtype, device=device,
    ) * cell_t
    x = sites[1:]                                    # remove the atom at origin

    # Pair list under the minimum image convention, from the unrelaxed geometry.
    box = L * cell_t                                 # (3,) supercell edges
    # Cutoff-complete HCP can require L>6. Construct in row blocks instead of
    # allocating an A*A*3 displacement tensor; row/pair ordering is unchanged.
    first, second, bonds = [], [], []
    for start in range(0, len(x), 128):
        dx = x[start:start+128].unsqueeze(1) - x.unsqueeze(0)
        dx = dx - torch.round(dx / box) * box
        dist = torch.linalg.norm(dx, dim=-1)
        pair = (dist > 1e-9) & (dist <= rmax_over_a + 1e-9)
        ii, jj = torch.nonzero(pair, as_tuple=True)
        first.append(ii + start)
        second.append(jj)
        bonds.append(dx[ii, jj])
    idx_i, idx_j, base = torch.cat(first), torch.cat(second), torch.cat(bonds)
    return x, box, idx_i, idx_j, base


def vacancy_formation_relaxed(
    make_closures,
    a0: torch.Tensor,
    E_bulk_per_atom: torch.Tensor,
    structure: str,
    L: int = 6,
    rmax_over_a: float = 2.20,
    n_steps: int = 60,
    dtype: torch.dtype = torch.float64,
):
    """Relaxed vacancy formation energy (eV), via an explicit L^3 supercell.

        E_v = E_cell(A atoms, relaxed) - A * E_bulk_per_atom,     A = N - 1

    Returns ``(E_v, info)`` where ``info`` carries the convergence evidence:
    ``max_force`` (max |dE/dd| over birds/atoms at the end, eV/a), ``E_v_unrelaxed``
    (the same cell at d=0) and ``relaxation`` (how far relaxation lowered it).

    Gradients
    ---------
    Relaxation runs on a detached displacement field; the returned energy is one
    differentiable evaluation at the converged d*.  By the envelope theorem
    dE/dtheta at fixed d* is the correct total derivative to first order, because
    dE/dd = 0 at the minimum -- so we get exact parameter gradients without
    backpropagating through the optimiser.

    Size and the minimum image
    --------------------------
    The pair list is built once from the *unrelaxed* geometry under the minimum
    image convention and its periodic images are then held fixed while the atoms
    move -- standard, and safe here because vacancy relaxation displacements are
    a few percent of a bond.  ``L`` must satisfy ``L/2 > rmax_over_a`` or an atom
    would see two images of the same neighbour; this is asserted, not assumed.

    ``L`` also controls the physical finite-size error: the vacancy interacts
    with its own images.  At ``L=6`` no atom is within ``rmax`` of two vacancies,
    which is exactly why the ``d=0`` value reproduces the analytic unrelaxed sum
    -- that agreement is the gate on this whole construction (see
    ``tests/test_surfaces_vacancy.py``).  Elastic image interaction survives and
    is a real, separate finite-size error on the *relaxed* number.
    """
    s = structure.lower()
    dev = a0.device
    x, box, idx_i, idx_j, base = _build_vacancy_supercell(s, L, rmax_over_a, dtype, dev)
    A = x.shape[0]

    B = a0.shape[0]

    def cell_energy(d: torch.Tensor, a: torch.Tensor, closures) -> torch.Tensor:
        """(B,) total energy of the defect cell at displacement field d (B,A,3)."""
        pair_terms, embedding = closures
        rvec = base.unsqueeze(0) + d[:, idx_j] - d[:, idx_i]        # (B,M,3)
        r = torch.linalg.norm(rvec, dim=-1) * a.unsqueeze(-1)       # (B,M)
        phi, f_e = pair_terms(a, r)                                 # (B,M) each
        z = torch.zeros(B, A, dtype=r.dtype, device=dev)
        phisum = z.index_add(1, idx_i, phi)
        rho = z.index_add(1, idx_i, f_e)
        return (0.5 * phisum + embedding(rho)).sum(dim=-1)

    # --- relax, fully detached from the parameter graph ---
    relax_cl = make_closures(True)
    a0_d = a0.detach()
    d = torch.zeros(B, A, 3, dtype=dtype, device=dev, requires_grad=True)
    with torch.no_grad():
        E0 = cell_energy(d.detach(), a0_d, relax_cl)
    opt = torch.optim.LBFGS([d], max_iter=n_steps, history_size=20,
                            tolerance_grad=1e-10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(set_to_none=True)
        # Birds are independent, so the sum's gradient wrt each bird's d is that
        # bird's own force -- summing is a batching device, not a coupling.
        E = cell_energy(d, a0_d, relax_cl).sum()
        E.backward()
        return E

    opt.step(closure)

    d_star = d.detach()
    # Report the force actually left at d*, so "converged" is evidence not hope.
    d_probe = d_star.clone().requires_grad_(True)
    E_probe = cell_energy(d_probe, a0_d, relax_cl).sum()
    (force,) = torch.autograd.grad(E_probe, d_probe)
    max_force = float(force.abs().max())

    # --- one differentiable evaluation at the frozen d* (envelope theorem) ---
    E_cell = cell_energy(d_star, a0, make_closures(False))
    E_v = E_cell - A * E_bulk_per_atom
    E_v_unrel = E0 - A * E_bulk_per_atom.detach()

    info = {
        "max_force": max_force,
        "E_v_unrelaxed": E_v_unrel,
        "relaxation": (E_v.detach() - E_v_unrel),
        "n_atoms": A,
        "n_pairs": int(idx_i.numel()),
    }
    return E_v, info


# Conventional orthorhombic cells, in units of a -- the supercell builder's
# ground truth.  Each entry is (edge lengths, fractional basis).
#
# bcc/fcc use the cubic conventional cell, edges (1,1,1)a, so `cell` is a no-op
# there and this table reduces bit-for-bit to the older cubic-only builder.
#
# hcp has no cubic cell.  Its ORTHORHOMBIC cell -- edges (a, sqrt(3)a, c) with 4
# atoms -- is the standard orthogonal setting, and orthogonality is what the
# per-axis minimum image above requires.  At the ideal c/a = sqrt(8/3) the basis
#     (0,0,0)  (1/2,1/2,0)  (1/2,1/6,1/2)  (0,2/3,1/2)
# reproduces the 12 nearest neighbours at exactly r = a; verified by hand, e.g.
#     (0,0,0) -> (1/2, sqrt(3)/6, c/2):  r^2 = 1/4 + 1/12 + 2/3 = 1  OK
#     (0,0,0) -> (1/2, sqrt(3)/2, 0):    r^2 = 1/4 + 3/4        = 1  OK
# and by the d=0 gate against the analytic shell sum.
#
# LIMITATION: c/a is pinned to the IDEAL sqrt(8/3) = 1.633, matching
# RE_OVER_A["hcp"] = 1.0 and the hcp shell table.  Real Mg/Co/Ti/Zr are
# 1.624/1.623/1.588/1.593, so hcp VFE here is an ideal-c/a number.  Disclosed,
# not silently approximated.
_SUPERCELL_CELL: Dict[str, tuple] = {
    "bcc": ((1.0, 1.0, 1.0),
            [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)]),
    "fcc": ((1.0, 1.0, 1.0),
            [(0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)]),
    "hcp": ((1.0, math.sqrt(3.0), math.sqrt(8.0 / 3.0)),
            [(0.0, 0.0, 0.0), (0.5, 0.5, 0.0),
             (0.5, 1.0 / 6.0, 0.5), (0.0, 2.0 / 3.0, 0.5)]),
}


# ---------------------------------------------------------------------
# Symmetry-reduced relaxed vacancy formation energy (cubic point group)
# ---------------------------------------------------------------------
# The full-DOF relaxer above optimises 3*A displacement components (A ~= 431
# for L=6). The vacancy configuration -- perfect bcc/fcc lattice with one atom
# removed -- is invariant under the full cubic point group m-3m (48 signed
# coordinate permutations): the vacancy sits at a site every group element
# fixes, so the group maps the defect problem onto itself. That symmetry
# means the true energy minimiser is itself invariant under the group's
# combined action on sites and displacement vectors, so it lies inside the
# (much smaller) subspace the projector below picks out -- restricting the
# optimiser to that subspace cannot miss the true minimum.
#
# This is a numerically EXACT reformulation, not an approximation: relaxation
# is variational, so an under-dimensioned or wrong basis could only ever land
# HIGHER than the full-DOF answer, never silently agree with it by accident.
# Landing at the same energy (see tests/test_surfaces_vacancy.py,
# test_symmetry_reduced_matches_full) is therefore the gate on this
# construction, not a hoped-for coincidence.
#
# Restricted to bcc/fcc: their conventional-cell supercell (built with
# _SUPERCELL_CELL's isotropic edges (1,1,1)a) is genuinely cubic, so m-3m
# applies. HCP's orthorhombic cell (edges a, sqrt(3)a, sqrt(8/3)a) is NOT
# cubic -- the three axes have different lengths, so no signed coordinate
# permutation maps the cell onto itself -- and callers must use
# `vacancy_formation_relaxed` there instead.
#
# Prototyped and hand-verified in a prior session at
# scratchpad/symbasis.py (orbit + projector construction, checked against a
# brute-force orbit search) and scratchpad/reduced.py (staged relax: DOF
# reduction alone, then + orbit-representative energy sum, both gated against
# the full-DOF optimum). This promotes that prototype verbatim in spirit; the
# supercell/pair-list construction is now shared with the full-DOF path via
# `_build_vacancy_supercell` instead of being re-derived.

def _cubic_point_group_ops(dtype=torch.float64, device=None) -> List[torch.Tensor]:
    """The 48 operations of m-3m: every signed permutation of (x, y, z)."""
    ops = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            R = torch.zeros(3, 3, dtype=dtype, device=device)
            for row, (col, sgn) in enumerate(zip(perm, signs)):
                R[row, col] = sgn
            ops.append(R)
    return ops                                        # 6 perms * 8 signs = 48


def _cubic_site_permutation(x: torch.Tensor, R: torch.Tensor, L_box: float) -> torch.Tensor:
    """Permutation ``perm`` with ``(x @ R.T mod L_box)[i] == x[perm[i]]``.

    Valid only for the isotropic cubic box (edge ``L_box`` along all three
    axes) that bcc/fcc use. Site coordinates on the conventional-cell lattice
    are multiples of 1/2 (units of a), so scaling by 4 gives an exact,
    collision-free integer key -- verified by the `assert` below, which fires
    if an operation does NOT map the site set onto itself (it would, for any
    lattice/box combination this function is fed that is not actually cubic).
    """
    y = x @ R.T
    y = y - torch.floor(y / L_box) * L_box
    mod = int(round(4.0 * L_box))

    def _enc(v: torch.Tensor) -> torch.Tensor:
        k = torch.round(v * 4.0).long() % mod
        return (k[:, 0] * mod + k[:, 1]) * mod + k[:, 2]

    ex, ey = _enc(x), _enc(y)
    order = torch.argsort(ex)
    perm = order[torch.searchsorted(ex[order], ey)]
    assert torch.equal(ex[perm], ey), (
        "cubic point-group operation does not map the site set onto itself "
        "-- the supercell is not actually cubic-symmetric"
    )
    return perm


def _symmetric_subspace_and_orbits(
    x: torch.Tensor,
    ops: List[torch.Tensor],
    perms: List[torch.Tensor],
    n_probe: int = 160,
    seed: int = 0,
    tol: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetry-invariant displacement basis + orbit representatives.

    Returns ``(Bas, rep_idx, mult)``:
      Bas     -- (A,3,ndof) orthonormal basis of the subspace of displacement
                 fields invariant under the group's combined site-permutation
                 + vector-rotation action (the projector's range).
      rep_idx -- (n_orbits,) index of one representative site per orbit.
      mult    -- (n_orbits,) number of sites in each orbit (float, for the
                 weighted energy sum).

    ``Bas`` is built by applying the group-averaging projector
    ``P = (1/|G|) sum_g Perm_g^{-1} . R_g`` to random probe fields and taking
    an orthonormal basis of the result via SVD -- the range of an orthogonal
    projector, found numerically rather than hand-derived per shell (hand-
    deriving point-group stabilisers is exactly the kind of silent-wrong move
    this project has been burned by before).
    """
    A = x.shape[0]
    dtype, device = x.dtype, x.device

    # --- orbits: connected components under the site permutations ---------
    label = torch.arange(A, device=device)
    for _ in range(16):
        new = label.clone()
        for perm in perms:
            tmp = new.clone()
            tmp[perm] = torch.minimum(tmp[perm], new)
            new = torch.minimum(tmp, tmp[perm])
        if torch.equal(new, label):
            break
        label = new
    reps, inv = torch.unique(label, return_inverse=True)
    mult = torch.bincount(inv).to(dtype)
    rep_idx = torch.stack([(label == r).nonzero(as_tuple=False)[0, 0] for r in reps])

    # --- symmetric subspace: range of the group-averaging projector --------
    def apply_P(D: torch.Tensor) -> torch.Tensor:                # D: (A,3,k)
        out = torch.zeros_like(D)
        for R, perm in zip(ops, perms):
            out[perm] += torch.einsum("ab,ibk->iak", R, D)
        return out / len(ops)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    probes = torch.randn(A, 3, n_probe, generator=gen, dtype=dtype).to(device=device)
    Pp = apply_P(probes).reshape(3 * A, -1)
    U, S, _ = torch.linalg.svd(Pp, full_matrices=False)
    ndof = int((S > tol * S[0]).sum())
    Bas = U[:, :ndof].reshape(A, 3, ndof).contiguous()
    return Bas, rep_idx, mult


@_cached_geometry
def _vacancy_reduced_geometry(s, L, rmax_over_a, dtype, device, n_probe, seed):
    x, box, idx_i, idx_j, base = _build_vacancy_supercell(
        s, L, rmax_over_a, dtype, device)
    ops = _cubic_point_group_ops(dtype=dtype, device=device)
    perms = [_cubic_site_permutation(x, R, float(box[0])) for R in ops]
    Bas, rep_idx, mult = _symmetric_subspace_and_orbits(
        x, ops, perms, n_probe=n_probe, seed=seed)
    is_rep = torch.zeros(len(x), dtype=torch.bool, device=device)
    is_rep[rep_idx] = True
    sel = is_rep[idx_i]
    ii, jj, bb = idx_i[sel], idx_j[sel], base[sel]
    slot = torch.full((len(x),), -1, dtype=torch.long, device=device)
    slot[rep_idx] = torch.arange(rep_idx.numel(), device=device)
    return Bas, rep_idx, mult, slot[ii], ii, jj, bb


def vacancy_formation_relaxed_reduced(
    make_closures,
    a0: torch.Tensor,
    E_bulk_per_atom: torch.Tensor,
    structure: str,
    L: int = 6,
    rmax_over_a: float = 2.20,
    n_steps: int = 60,
    n_probe: int = 160,
    seed: int = 0,
    dtype: torch.dtype = torch.float64,
):
    """Symmetry-reduced relaxed VFE (eV) -- same contract and return shape as
    :func:`vacancy_formation_relaxed`, restricted to bcc/fcc.

    Relaxation runs over the ``ndof`` symmetry-invariant displacement
    coefficients (typically far fewer than ``3*A``) instead of the raw
    per-atom displacement field, and the LBFGS energy/gradient evaluation
    sums over orbit representatives weighted by orbit multiplicity instead
    of every atom -- both restrictions are exact (see module notes above),
    not approximations. The reported ``max_force`` is still measured on the
    FULL, unconstrained per-atom displacement field at the converged point,
    so a wrong or over-constrained basis cannot self-certify as converged.

    Raises ``AssertionError`` for hcp (no cubic point group over its cell) --
    use :func:`vacancy_formation_relaxed` there instead.
    """
    s = structure.lower()
    assert s in ("bcc", "fcc"), (
        f"symmetry-reduced VFE only supports cubic structures (bcc/fcc); "
        f"{s!r} has no cubic (m-3m) point group over its supercell -- use "
        f"vacancy_formation_relaxed for hcp"
    )
    dev = a0.device
    x, box, idx_i, idx_j, base = _build_vacancy_supercell(s, L, rmax_over_a, dtype, dev)
    A = x.shape[0]
    Bas, rep_idx, mult, ii_s, ii, jj, bb = _vacancy_reduced_geometry(
        s, L, rmax_over_a, dtype, dev, n_probe, seed)
    ndof = Bas.shape[-1]
    mult = mult.to(device=dev)

    # Restrict the pair list to bonds whose FIRST atom is an orbit
    # representative, weighted by orbit multiplicity (the orbit-sum trick
    # that turns the ~A-site energy sum into an ~n_orbits-site one).
    n_orbits = rep_idx.numel()

    B = a0.shape[0]

    def expand(c: torch.Tensor) -> torch.Tensor:
        return torch.einsum("iak,bk->bia", Bas, c)     # (B,A,3)

    def energy_full(d: torch.Tensor, a: torch.Tensor, closures) -> torch.Tensor:
        """(B,) total energy over ALL sites -- used for E_v itself and for
        the unconstrained force check, so neither can be fooled by a basis
        that only looks stationary from inside the reduced subspace."""
        pair_terms, embedding = closures
        rvec = base.unsqueeze(0) + d[:, idx_j] - d[:, idx_i]
        r = torch.linalg.norm(rvec, dim=-1) * a.unsqueeze(-1)
        phi, f_e = pair_terms(a, r)
        z = torch.zeros(B, A, dtype=r.dtype, device=dev)
        phisum = z.index_add(1, idx_i, phi)
        rho = z.index_add(1, idx_i, f_e)
        return (0.5 * phisum + embedding(rho)).sum(dim=-1)

    def energy_orbit(d: torch.Tensor, a: torch.Tensor, closures) -> torch.Tensor:
        """(B,) total energy via orbit representatives -- the cheap path
        the optimiser actually runs on."""
        pair_terms, embedding = closures
        rvec = bb.unsqueeze(0) + d[:, jj] - d[:, ii]
        r = torch.linalg.norm(rvec, dim=-1) * a.unsqueeze(-1)
        phi, f_e = pair_terms(a, r)
        z = torch.zeros(B, n_orbits, dtype=r.dtype, device=dev)
        e_rep = 0.5 * z.index_add(1, ii_s, phi) + embedding(z.index_add(1, ii_s, f_e))
        return (e_rep * mult.unsqueeze(0)).sum(dim=-1)

    # --- relax, fully detached from the parameter graph ---
    relax_cl = make_closures(True)
    a0_d = a0.detach()
    c = torch.zeros(B, ndof, dtype=dtype, device=dev, requires_grad=True)
    with torch.no_grad():
        E0 = energy_full(expand(c.detach()), a0_d, relax_cl)
    opt = torch.optim.LBFGS([c], max_iter=n_steps, history_size=20,
                            tolerance_grad=1e-10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(set_to_none=True)
        E = energy_orbit(expand(c), a0_d, relax_cl).sum()
        E.backward()
        return E

    opt.step(closure)

    c_star = c.detach()
    d_star = expand(c_star)
    # Report the force on the FULL displacement field, so a basis that is
    # merely stationary WITHIN the reduced subspace cannot pass as converged.
    d_probe = d_star.clone().requires_grad_(True)
    E_probe = energy_full(d_probe, a0_d, relax_cl).sum()
    (force,) = torch.autograd.grad(E_probe, d_probe)
    max_force = float(force.abs().max())

    # --- one differentiable evaluation at the frozen d* (envelope theorem) ---
    E_cell = energy_full(d_star, a0, make_closures(False))
    E_v = E_cell - A * E_bulk_per_atom
    E_v_unrel = E0 - A * E_bulk_per_atom.detach()

    info = {
        "max_force": max_force,
        "E_v_unrelaxed": E_v_unrel,
        "relaxation": (E_v.detach() - E_v_unrel),
        "n_atoms": A,
        "n_pairs": int(idx_i.numel()),
        "n_dof": ndof,
        "n_orbits": n_orbits,
    }
    return E_v, info


# ---------------------------------------------------------------------
# Neighbour-shell tables (multiplicity, r/a)
# ---------------------------------------------------------------------
class LatticeShells:
    """Static neighbour-shell tables for cubic lattices.

    BCC and FCC are 1-atom primitive cells; HCP is 2-atom (basis), so the
    shells listed are for the primitive A-atom — A-B and A-A intra-basal
    distances are mixed.
    """

    BCC_N = (8, 6, 12, 24, 8, 6, 24, 24)
    BCC_R = (
        math.sqrt(3) / 2.0, 1.0, math.sqrt(2),
        math.sqrt(11) / 2.0, math.sqrt(3), 2.0,
        math.sqrt(19) / 2.0, math.sqrt(5),
    )

    FCC_N = (12, 6, 24, 12, 24, 8, 48, 6)
    FCC_R = (
        math.sqrt(2) / 2.0, 1.0, math.sqrt(6) / 2.0, math.sqrt(2),
        math.sqrt(10) / 2.0, math.sqrt(3), math.sqrt(14) / 2.0, 2.0,
    )

    # HCP (ideal c/a = sqrt(8/3)) — A-atom sees:
    #  shell 1: 12 atoms at a   (6 in-plane + 3 above + 3 below)
    #  shell 2: 6 atoms at a*sqrt(2)
    #  shell 3: 2 atoms at c    (~ a*sqrt(8/3))
    #  LEGACY six-shell table, retained to reproduce old calculations only.
    #  get("hcp") enumerates the complete default radius below.
    # (shells 5-6 verified against brute-force enumeration: 12 @ sqrt(11/3),
    #  6 @ 2.0 — an earlier revision had these two multiplicities swapped)
    HCP_N = (12, 6, 2, 18, 12, 6)
    HCP_R = (1.0, math.sqrt(2), math.sqrt(8.0 / 3.0),
             math.sqrt(3), math.sqrt(11.0 / 3.0), 2.0)

    @classmethod
    def get(cls, structure: str, dtype=torch.float64, device=None):
        s = structure.lower()
        if s == "bcc":
            n, r = cls.BCC_N, cls.BCC_R
        elif s == "fcc":
            n, r = cls.FCC_N, cls.FCC_R
        elif s == "hcp":
            return complete_lattice_shells("hcp", 3.6, dtype=dtype, device=device)
        else:
            raise ValueError(f"Unknown structure {structure!r}")
        kw = dict(dtype=dtype)
        if device is not None:
            kw["device"] = device
        return torch.tensor(n, **kw), torch.tensor(r, **kw)

    # 1NN bond distance in units of a (re = re_over_a * a)
    RE_OVER_A = {"bcc": math.sqrt(3) / 2.0, "fcc": math.sqrt(2) / 2.0, "hcp": 1.0}

    # Atoms per conventional cubic cell (used for density)
    ATOMS_PER_CELL = {"bcc": 2, "fcc": 4, "hcp": 2}
    # For HCP we treat a "cell" as the primitive 2-atom cell.

    # Volume per atom in units of a^3
    @classmethod
    def v_per_atom(cls, structure: str, a: torch.Tensor) -> torch.Tensor:
        s = structure.lower()
        if s == "bcc":
            return a ** 3 / 2.0
        if s == "fcc":
            return a ** 3 / 4.0
        if s == "hcp":
            # ideal c/a: V_cell = (sqrt(3)/2) * a^2 * c, 2 atoms/cell
            c = a * math.sqrt(8.0 / 3.0)
            return (math.sqrt(3.0) / 2.0) * a * a * c / 2.0
        raise ValueError(structure)


# ---------------------------------------------------------------------
# Density
# ---------------------------------------------------------------------
def density_g_cm3(structure: str, a: torch.Tensor, mass_amu: float) -> torch.Tensor:
    V = LatticeShells.v_per_atom(structure, a)
    return (mass_amu * AMU_TO_G) / (V * A3_TO_CM3)


# ---------------------------------------------------------------------
# 1D lattice minimisation (golden-section + Newton polish)
# ---------------------------------------------------------------------
def equilibrium_lattice_scan(
    energy_fn: Callable[[torch.Tensor], torch.Tensor],
    a_guess: torch.Tensor,
    bracket: float = 0.20,
    n_grid: int = 41,
    n_newton: int = 6,
) -> torch.Tensor:
    """Robust 1-D minimisation of E(a) per atom.

    Steps:
      1. Build a uniform grid of n_grid points in [a_guess*(1-bracket),
         a_guess*(1+bracket)].
      2. Pick the min-energy point per bird.
      3. Run Newton polishing on E'(a)=0 with autograd.

    Returns an autograd-tracked tensor of shape a_guess.shape.
    """
    a_guess = a_guess.detach().clone()
    B = a_guess.shape[0]
    device = a_guess.device
    dtype = a_guess.dtype

    # 1) Grid search (no grad)
    with torch.no_grad():
        ts = torch.linspace(1.0 - bracket, 1.0 + bracket, n_grid,
                            dtype=dtype, device=device)
        # (B, G)
        a_grid = a_guess.unsqueeze(-1) * ts.unsqueeze(0)
        # Evaluate per-grid-column; energy_fn expects shape (B,) so flatten.
        E_grid = torch.empty(B, n_grid, dtype=dtype, device=device)
        for j in range(n_grid):
            E_grid[:, j] = energy_fn(a_grid[:, j])
        # Mask NaN energies (some splice points may blow up)
        E_grid = torch.where(torch.isfinite(E_grid), E_grid,
                             torch.full_like(E_grid, 1e30))
        jmin = E_grid.argmin(dim=-1)
        a_star = a_grid[torch.arange(B, device=device), jmin]

    # 2) Newton polish
    a = a_star.clone()
    for _ in range(n_newton):
        a_g = a.detach().requires_grad_(True)
        E = energy_fn(a_g).sum()
        (dE,) = torch.autograd.grad(E, a_g, create_graph=True)
        (d2E,) = torch.autograd.grad(dE.sum(), a_g)
        step = dE.detach() / (d2E.detach().abs() + 1e-12)
        # Clamp step to ±5% of a to prevent blow-up on flat E(a).
        step = torch.clamp(step, -0.05 * a.abs(), 0.05 * a.abs())
        # Avoid Newton on maxima (d2E<0)
        bad = d2E.detach() <= 0
        step = torch.where(bad, torch.zeros_like(step), step)
        a = a - step

    # 3) Final differentiable Newton step (envelope thm, makes a0 differentiable in params)
    a_var = a.detach().requires_grad_(True)
    E = energy_fn(a_var).sum()
    (dE,) = torch.autograd.grad(E, a_var, create_graph=True)
    (d2E,) = torch.autograd.grad(dE.sum(), a_var, create_graph=True)
    return a - dE / (d2E.abs() + 1e-12)


# ---------------------------------------------------------------------
# Competing-structure energies and the ground-state phase invariant
# ---------------------------------------------------------------------
ZFS_CONSTRAINT_REVISION = "2026-09-18-c2-zero-isolated-atom-v1"
ZFS_SPLICE_FRACTIONS = {"Fe": (0.90, 1.10), "Ni": (0.85, 1.15),
                        "Cr": (0.90, 1.10)}
# Numerical allowance for five-decimal published coefficients, NOT a target
# uncertainty. All residuals below have energy units (derivatives scaled by rho).
ZFS_CONTINUITY_ATOL_EV = 1.0e-4
ZFS_DERIVED_PARAMETERS = ("s1", "s2", "rho_n", "rho_m", "f1",
                          "fn0", "fn1", "fn2", "fn3", "fe0", "fe1", "fe2",
                          "Xdens")


def zfs_continuous_parameters(p: Dict[str, torch.Tensor], metal: str):
    """Explicit candidate construction on the ZFS Eq.(6) constraint manifold.

    Keep the central polynomial f0/f2/f3, eta, rho_e and all pair/density
    parameters. Derive the low/high branches from C2 matching, F(0)=0, the
    paper's f1=0 gauge and fixed element-specific splice fractions. Xdens=beta
    is Eq.(5). No call to the raw emulator silently applies this migration.
    Source: Zhou/Foster/Sills, DOI 10.1002/jcc.25573, OSTI 1498764, p.6.
    rho_e remains the fitted density reference; this does not re-normalize the
    density gauge or refit a checkpoint's bulk/defect properties.
    """
    s1, s2 = ZFS_SPLICE_FRACTIONS[metal]
    q = dict(p)
    q["s1"], q["s2"] = torch.full_like(p["rho_e"], s1), torch.full_like(p["rho_e"], s2)
    q["rho_n"], q["rho_m"] = s1*p["rho_e"], s2*p["rho_e"]
    q["f1"] = torch.zeros_like(p["f1"])
    q["Xdens"] = p["beta"]
    def jet(s):
        x = s-1.0
        return (p["f0"] + p["f2"]*x*x + p["f3"]*x*x*x,
                s*(2*p["f2"]*x + 3*p["f3"]*x*x),
                s*s*(p["f2"] + 3*p["f3"]*x))
    q["fn0"], q["fn1"], q["fn2"] = jet(s1)
    q["fn3"] = q["fn0"] - q["fn1"] + q["fn2"]
    q["fe0"], q["fe1"], q["fe2"] = jet(s2)
    return q


def zfs_embedding_diagnostics(p: Dict[str, torch.Tensor], metal: str):
    """Non-mutating differentiable integrity residuals for raw ZFS vectors.

    Energy/first-/second-derivative jumps are evaluated analytically, even if
    branches overlap or the old torch.where happens to hide one junction.
    Numeric validity is separate from fitting quality and phase stability.
    """
    re = p["rho_e"].clamp_min(1e-30)
    rn = p["rho_n"].clamp_min(1e-30)
    rm = p["rho_m"].clamp_min(1e-30)
    def mid_jet(r):
        x, s = r/re-1, r/re
        return (p["f0"] + p["f1"]*x + p["f2"]*x*x + p["f3"]*x*x*x,
                s*(p["f1"] + 2*p["f2"]*x + 3*p["f3"]*x*x),
                s*s*(2*p["f2"] + 6*p["f3"]*x))
    n0, n1, n2 = mid_jet(rn)
    m0, m1, m2 = mid_jet(rm)
    jumps = torch.stack((p["fn0"]-n0, p["fn1"]-n1, 2*p["fn2"]-n2,
                         p["fe0"]-m0, p["fe1"]-m1, 2*p["fe2"]-m2), dim=-1)
    zero = p["fn0"]-p["fn1"]+p["fn2"]-p["fn3"]
    s1, s2 = ZFS_SPLICE_FRACTIONS[metal]
    definitions = torch.stack((p["rho_n"]/re-s1, p["rho_m"]/re-s2,
                               p["s1"]-s1, p["s2"]-s2,
                               p["Xdens"]-p["beta"]), dim=-1)
    finite = torch.stack([torch.isfinite(v) for v in p.values()], dim=-1).all(-1)
    domain = (finite & (p["rho_e"] > 0) & (p["rho_n"] > 0)
              & (p["rho_n"] < p["rho_e"]) & (p["rho_e"] < p["rho_m"])
              & (p["eta"] > 0) & (p["rs"] > 0) & (p["rs"] < p["r0_cut"]))
    jump_max = jumps.abs().amax(-1)
    definition_max = definitions.abs().amax(-1)
    valid = (domain & (jump_max <= ZFS_CONTINUITY_ATOL_EV)
             & (zero.abs() <= ZFS_CONTINUITY_ATOL_EV)
             & (p["f1"].abs() <= ZFS_CONTINUITY_ATOL_EV)
             & (definition_max <= 1e-5))
    return {"zfs_embedding_valid": valid, "zfs_embedding_domain_valid": domain,
            "zfs_embedding_jump_max_eV": jump_max,
            "zfs_embedding_zero_eV": zero,
            "zfs_embedding_definition_residual": definition_max}


PHASE_STRUCTURES: Tuple[str, ...] = ("bcc", "fcc", "hcp")
IDEAL_HCP_CA = math.sqrt(8.0 / 3.0)
PHASE_CALCULATOR_REVISION = "2026-09-18-volume-basin-v2"
HCP_BULK_CALCULATOR_REVISION = "2026-09-18-complete-shells-v2"
GSFE_CALCULATOR_REVISION = "2026-09-21-numerical-contract-v3"
PHASE_STATIONARITY_TOL = 1.0e-6
MAX_BULK_ENUMERATION_RADIUS = 6.0


def cutoff_covering_radius(a_min: torch.Tensor, cutoff: Optional[torch.Tensor],
                           minimum: float = 3.6) -> float:
    """Cover every row's radial cutoff, rather than using row zero's scale.

    Round UP to quarter-lattice buckets for reusable topology. Extra vectors
    contribute zero through the potential's own cutoff. Invalid geometries
    are not certified here: the caller's numerical-validity guard owns them.
    """
    if cutoff is None:
        return float(minimum)
    ratio = cutoff.detach().reshape(-1) / a_min.detach().reshape(-1)
    finite = torch.isfinite(ratio) & (ratio > 0.0)
    radius = max(float(minimum), float(ratio[finite].max()) if finite.any() else 0.0)
    return math.ceil(radius * 4.0) / 4.0


def bounded_cutoff_topology(a_min: torch.Tensor, cutoff: torch.Tensor,
                            minimum: float = 3.6):
    """Return (complete radius, per-row usability) without outlier OOMs.

    The cap is a disclosed numerical resource limit, not a physical cutoff:
    callers MUST invalidate rows needing a larger radius, never accept their
    truncated energy. Healthy rows still get a complete enumeration.
    """
    a_min, cutoff = a_min.reshape(-1), cutoff.reshape(-1)
    ratio = cutoff.detach() / a_min.detach()
    valid = (torch.isfinite(ratio) & (a_min.detach() > 0)
             & (cutoff.detach() > 0) & (ratio <= MAX_BULK_ENUMERATION_RADIUS))
    safe_a = torch.where(valid, a_min.detach(), torch.ones_like(a_min))
    safe_cutoff = torch.where(valid, cutoff.detach(), torch.zeros_like(cutoff))
    return cutoff_covering_radius(safe_a, safe_cutoff, minimum), valid


@lru_cache(maxsize=64)
def _complete_shell_table(structure: str, radius: float):
    vectors = all_neighbor_vectors(structure, radius, dtype=torch.float64)
    r2 = vectors.square().sum(-1)
    # Rounded keys group symmetry-equivalent bonds; never round the physical
    # radii themselves. A tiny per-atom rounding error becomes an extensive
    # offset when subtracting a thousand-atom vacancy cell from bulk.
    keys = torch.round(r2 * 1e10)
    _, inverse, counts = torch.unique(keys, sorted=True, return_inverse=True,
                                      return_counts=True)
    sums = torch.zeros(len(counts), dtype=r2.dtype).scatter_add_(0, inverse, r2)
    return tuple(counts.tolist()), tuple(torch.sqrt(sums/counts).tolist())


def complete_lattice_shells(structure: str, radius: float, *,
                            dtype=torch.float64, device=None):
    """Complete radial sum, including shells absent from legacy shell tables."""
    counts, radii = _complete_shell_table(structure.lower(), float(radius))
    return (torch.tensor(counts, dtype=dtype, device=device),
            torch.tensor(radii, dtype=dtype, device=device))


def _phase_lattice_minimum(energy, a_guess, *, bracket=0.30,
                           n_grid=21, n_newton=16):
    """Bounded, energy-monotone phase-volume solve; detached coordinates.

    Never discard a lower initial/grid energy or jump outside the declared
    domain in an unchecked final Newton step.
    """
    lo, hi = (1.0 - bracket)*a_guess.detach(), (1.0 + bracket)*a_guess.detach()
    a = a_guess.detach().clone()
    with torch.no_grad():
        e_best = energy(a)
        e_best = torch.where(torch.isfinite(e_best), e_best, torch.full_like(e_best, torch.inf))
        for scale in torch.linspace(1-bracket, 1+bracket, n_grid,
                                    dtype=a.dtype, device=a.device):
            candidate = a_guess.detach()*scale
            ec = energy(candidate)
            good = torch.isfinite(ec) & (ec < e_best)
            a = torch.where(good, candidate, a)
            e_best = torch.where(good, ec, e_best)
    for _ in range(n_newton):
        with torch.enable_grad():
            av = a.detach().requires_grad_(True)
            ev = energy(av)
            g = torch.autograd.grad(ev.sum(), av, create_graph=True)[0]
            h = torch.autograd.grad(g.sum(), av)[0]
        g, h = g.detach(), h.detach()
        step = (g / h.abs().clamp_min(1e-8)).clamp(-0.08*a, 0.08*a)
        usable = torch.isfinite(g) & torch.isfinite(h) & (g.abs() > 1e-9)
        accepted = torch.zeros_like(usable)
        a_old = a.clone()
        with torch.no_grad():
            for ls in range(10):
                candidate = (a_old - (0.5**ls)*step).clamp(min=lo, max=hi)
                ec = energy(candidate)
                tiny = (candidate-a_old).abs() < 1e-7*a_old.abs()
                good = (usable & ~accepted & torch.isfinite(ec)
                        & ((ec < e_best) | (tiny & (ec <= e_best + 1e-14))))
                a = torch.where(good, candidate, a)
                e_best = torch.where(good, ec, e_best)
                accepted |= good
        if not bool(accepted.any()):
            break
    return a.detach()


def _phase_lattice_response(energy, a_star):
    """Implicit volume response without changing the solved numeric value.

    Phase energies use the envelope theorem, but ANNNI's area also depends on
    equilibrium volume. Detaching that area used to omit its response term.
    """
    with torch.enable_grad():
        av = a_star.detach().requires_grad_(True)
        ev = energy(av)
        g = torch.autograd.grad(ev.sum(), av, create_graph=True)[0]
        h = torch.autograd.grad(g.sum(), av, create_graph=True)[0]
        good = torch.isfinite(g.detach()) & torch.isfinite(h.detach()) & (h.detach() > 1e-10)
        safe_g = torch.where(good, g, torch.zeros_like(g))
        safe_h = torch.where(good, h, torch.ones_like(h))
        response = -safe_g / safe_h
    return a_star + (response - response.detach()), g.detach(), good.detach()


def _site_energy_from_pair_terms(
    pair_terms,
    embedding,
    a: torch.Tensor,
    vectors: torch.Tensor,
    geometric_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """One-site EAM energy for shared or per-bird neighbour vectors.

    ``vectors`` is expressed in units of the basal/cubic lattice constant and
    may be ``(N,3)`` (shared cubic geometry) or ``(B,N,3)`` (the HCP geometry,
    whose z component changes with c/a). The potential-specific callback owns
    only ``phi(r)``, ``f(r)`` and ``F(rho)``; lattice geometry stays here.

    ``geometric_mask`` is distinct from the potential cutoff. It keeps the
    finite neighbour enumeration at ``rmax_over_a`` when HCP c/a changes per
    bird. Potential cutoffs remain inside ``pair_terms``.
    """
    if vectors.dim() == 2:
        norms = torch.linalg.norm(vectors, dim=-1).unsqueeze(0)
    elif vectors.dim() == 3:
        norms = torch.linalg.norm(vectors, dim=-1)
    else:
        raise ValueError(f"vectors must be (N,3) or (B,N,3), got {tuple(vectors.shape)}")
    r = a.reshape(-1, 1) * norms
    phi, dens = pair_terms(a, r)
    if geometric_mask is not None:
        mask = geometric_mask.to(dtype=phi.dtype, device=phi.device)
        phi = phi * mask
        dens = dens * mask
    rho = dens.sum(dim=-1)
    # Every family closure accepts a trailing site axis. Supplying one here
    # also avoids the B>1 broadcasting trap documented by the vacancy code.
    emb = embedding(rho.unsqueeze(-1)).squeeze(-1)
    return 0.5 * phi.sum(dim=-1) + emb


def _relax_hcp_a_ca(
    pair_terms,
    embedding,
    a_guess: torch.Tensor,
    rmax_over_a: float,
    ca_bounds: Tuple[float, float],
    ca_starts: Sequence[float],
    n_newton: int,
    a_seed: Optional[torch.Tensor] = None,
    n_volume_grid: int = 21,
    return_minimum_valid: bool = False,
):
    """Detached multi-start 2-D HCP relaxation over ``(a,c/a)``.

    The inner solve is detached from potential parameters. The caller
    re-evaluates the energy once with the full parameter graph at the selected
    stationary geometry, matching the envelope-theorem path used by the
    surface and vacancy relaxers elsewhere in this module.

    HCP vectors are enumerated once at the lower c/a bound and their z
    components are scaled per bird. At that lower bound the list is a superset
    of every vector that can enter the fixed ``rmax_over_a`` sphere at a larger
    c/a; the per-bird geometric mask removes vectors after scaling.
    """
    ca_lo, ca_hi = map(float, ca_bounds)
    if not (0.0 < ca_lo < ca_hi):
        raise ValueError(f"invalid HCP c/a bounds {ca_bounds!r}")
    if n_newton < 1:
        raise ValueError("n_newton must be positive")
    if not ca_starts or n_volume_grid < 3:
        raise ValueError("HCP relaxation needs c/a starts and at least three volume points")

    dtype, device = a_guess.dtype, a_guess.device
    enum = enumerate_neighbor_vectors(
        "hcp", rmax_over_a=rmax_over_a, ca_ratio=ca_lo, dtype=dtype)
    base = torch.cat([enum["vecs_AA"], enum["vecs_AB"]], dim=0).to(device)
    xy = base[:, :2]
    z_frac = base[:, 2] / ca_lo

    a_floor = 0.65 * a_guess.detach()
    a_ceil = 1.35 * a_guess.detach()

    def energy(q: torch.Tensor) -> torch.Tensor:
        a = q[:, 0]
        ca = q[:, 1]
        vec = torch.cat([
            xy.unsqueeze(0).expand(q.shape[0], -1, -1),
            (ca.unsqueeze(-1) * z_frac.unsqueeze(0)).unsqueeze(-1),
        ], dim=-1)
        norms = torch.linalg.norm(vec, dim=-1)
        mask = norms <= (float(rmax_over_a) + 1e-12)
        return _site_energy_from_pair_terms(pair_terms, embedding, a, vec, mask)

    candidates_q: List[torch.Tensor] = []
    candidates_e: List[torch.Tensor] = []
    starts = []
    for start in ca_starts:
        ca0 = min(max(float(start), ca_lo), ca_hi)
        ca = torch.full_like(a_guess, ca0)
        starts.append(torch.stack([a_guess.detach(), ca], dim=-1))
        # Changing only c/a missed distinct volume basins. Scan volume at
        # EVERY c/a start, retaining the original starts as well.
        scanned = _phase_lattice_minimum(
            lambda a: energy(torch.stack([a, ca], dim=-1)), a_guess,
            bracket=0.35, n_grid=n_volume_grid, n_newton=n_newton)
        starts.append(torch.stack([scanned, ca], dim=-1))
    if a_seed is not None and ca_lo <= IDEAL_HCP_CA <= ca_hi:
        starts.append(torch.stack([
            a_seed.detach().clamp(min=a_floor, max=a_ceil),
            torch.full_like(a_guess, IDEAL_HCP_CA)], dim=-1))

    for q in starts:
        with torch.no_grad():
            e_cur = energy(q)
        # Every supplied candidate is a variational upper bound, even if a
        # subsequent Newton solve is numerically unusable.
        candidates_q.append(q.detach().clone())
        candidates_e.append(e_cur.detach().clone())
        for _ in range(n_newton):
            with torch.enable_grad():
                qv = q.detach().requires_grad_(True)
                e = energy(qv)
                g = torch.autograd.grad(e.sum(), qv, create_graph=True)[0]
                h0 = torch.autograd.grad(g[:, 0].sum(), qv, retain_graph=True)[0]
                h1 = torch.autograd.grad(g[:, 1].sum(), qv)[0]
            g = g.detach()
            h00, h01 = h0[:, 0].detach(), h0[:, 1].detach()
            h10, h11 = h1[:, 0].detach(), h1[:, 1].detach()
            h01s = 0.5 * (h01 + h10)
            # Positive-definite damping instead of freezing at indefinite
            # Hessians. The analytic 2x2 eigenvalue avoids a batch eigensolve.
            eig_min = 0.5 * (h00 + h11 - torch.sqrt(
                (h00-h11).square() + 4*h01s.square()))
            ridge = torch.relu(1e-8 - eig_min)
            h00, h11 = h00 + ridge, h11 + ridge
            det = h00 * h11 - h01s * h01s
            good = (torch.isfinite(g).all(-1) & torch.isfinite(det)
                    & (det > 1e-14))
            da = (h11 * g[:, 0] - h01s * g[:, 1]) / det.clamp_min(1e-12)
            dc = (-h01s * g[:, 0] + h00 * g[:, 1]) / det.clamp_min(1e-12)
            da = torch.clamp(da, -0.08 * q[:, 0].abs(), 0.08 * q[:, 0].abs())
            dc = torch.clamp(dc, -0.08, 0.08)
            step = torch.stack([da, dc], dim=-1)
            fallback = torch.stack([
                (0.08*q[:, 0]*g[:, 0].sign()), 0.08*g[:, 1].sign()], dim=-1)
            step = torch.where(good.unsqueeze(-1), step, fallback)
            usable = (torch.isfinite(step).all(-1) & torch.isfinite(g).all(-1)
                      & (g.abs().max(dim=-1).values > 1e-9))

            accepted = torch.zeros(q.shape[0], dtype=torch.bool, device=device)
            q_new, e_new = q.clone(), e_cur.clone()
            scale = 1.0
            with torch.no_grad():
                for _ls in range(10):
                    cand = q - scale * step
                    cand = torch.stack([
                        torch.max(torch.min(cand[:, 0], a_ceil), a_floor),
                        cand[:, 1].clamp(ca_lo, ca_hi),
                    ], dim=-1)
                    e_cand = energy(cand)
                    tiny = ((cand-q).abs() < 1e-7).all(-1)
                    better = (usable & (~accepted) & torch.isfinite(e_cand)
                              & ((e_cand < e_cur)
                                 | (tiny & (e_cand <= e_cur + 1e-14))))
                    if bool(better.any().item()):
                        q_new[better] = cand[better]
                        e_new[better] = e_cand[better]
                        accepted |= better
                    scale *= 0.5
            if not bool(accepted.any().item()):
                break
            q, e_cur = q_new, e_new
        candidates_q.append(q.detach())
        candidates_e.append(e_cur.detach())

    q_all = torch.stack(candidates_q, dim=1)
    e_all = torch.stack(candidates_e, dim=1)
    finite_e = torch.where(torch.isfinite(e_all), e_all,
                           torch.full_like(e_all, torch.inf))
    # Prefer later (polished) candidates for roundoff-equivalent energies.
    near_best = finite_e <= finite_e.min(dim=1, keepdim=True).values + 1e-13
    choose = near_best.shape[1] - 1 - torch.argmax(
        near_best.flip(1).to(torch.int64), dim=1)
    rows = torch.arange(a_guess.shape[0], device=device)
    best = q_all[rows, choose]

    # Stationarity is necessary but NOT sufficient for the lowest basin.
    # Values within roundoff of the best energy can have better stationarity;
    # the retained initial candidates are only fallbacks for failed solves.
    with torch.enable_grad():
        q_probe = best.detach().requires_grad_(True)
        e_probe = energy(q_probe)
        grad_graph = torch.autograd.grad(e_probe.sum(), q_probe, create_graph=True)[0]
        h0 = torch.autograd.grad(grad_graph[:, 0].sum(), q_probe, retain_graph=True)[0]
        h1 = torch.autograd.grad(grad_graph[:, 1].sum(), q_probe)[0]
        grad = grad_graph.detach()
        h00, h11 = h0[:, 0].detach(), h1[:, 1].detach()
        h01 = 0.5*(h0[:, 1].detach() + h1[:, 0].detach())
        minimum = (torch.isfinite(h00) & torch.isfinite(h11) & torch.isfinite(h01)
                   & (h00 > 0) & (h11 > 0) & (h00*h11 - h01.square() > 1e-12))
    result = (best[:, 0], best[:, 1], e_all[rows, choose], torch.linalg.norm(grad, dim=-1))
    return (*result, minimum) if return_minimum_valid else result


def relaxed_structure_energies(
    make_pair_terms: Callable[[bool], Tuple[Callable, Callable]],
    native_a0: torch.Tensor,
    native_structure: str,
    rmax_over_a: float = 3.60,
    lattice_bracket: float = 0.30,
    lattice_grid: int = 21,
    lattice_newton: int = 16,
    hcp_ca_bounds: Tuple[float, float] = (1.35, 1.90),
    hcp_ca_starts: Sequence[float] = (1.42, IDEAL_HCP_CA, 1.82),
    hcp_newton: int = 20,
    radial_cutoff: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Relax one EAM potential in BCC, FCC and HCP and compare energies.

    This shared ground-state property accepts the same factored EAM closure as
    the surface/vacancy machinery, so Zhou, ZFS and Daw--Baskes use one geometry
    and relaxation implementation.

    Potential parameters stay fixed while the crystal changes. In particular,
    Zhou's ``r_e`` keeps the native parameterisation's bond length; changing
    structure here must not reinterpret ``lattice_x`` as a competing-phase
    lattice constant.

    Energies are eV/atom. ``phase_margin = min(E_competing)-E_native``; positive
    means the requested native structure is the ground state. HCP is relaxed in
    both ``a`` and ``c/a`` for that test. A separate HCP energy at ideal
    close-packed c/a feeds ANNNI, avoiding the invalid shortcut for a distorted
    branch such as Zhou/Al at c/a about 1.44. Canonically signed pairwise
    differences are also returned here so search, archive re-scoring and
    reporting cannot silently use different subtraction conventions.
    """
    native = native_structure.lower()
    if native not in PHASE_STRUCTURES:
        raise ValueError(f"native_structure must be one of {PHASE_STRUCTURES}, got {native!r}")
    if native_a0.dim() != 1:
        native_a0 = native_a0.reshape(-1)
    if lattice_grid < 3:
        raise ValueError("lattice_grid must be at least 3")
    if not (0.0 < lattice_bracket < 1.0) or rmax_over_a <= 0.0:
        raise ValueError("phase lattice bracket and enumeration radius must be positive")

    dtype, device = native_a0.dtype, native_a0.device
    input_valid = torch.isfinite(native_a0.detach()) & (native_a0.detach() > 0.0)
    if radial_cutoff is not None:
        radial_cutoff = radial_cutoff.reshape(-1)
        input_valid &= torch.isfinite(radial_cutoff.detach()) & (radial_cutoff.detach() > 0.0)
        _, geometry_valid = bounded_cutoff_topology(
            min(0.65, 1-lattice_bracket)*native_a0*LatticeShells.RE_OVER_A[native],
            radial_cutoff, rmax_over_a)
        input_valid &= geometry_valid
        radial_cutoff = torch.where(input_valid, radial_cutoff,
                                     torch.zeros_like(radial_cutoff))
    native_a0 = torch.where(input_valid, native_a0, torch.ones_like(native_a0))
    pair_d, embed_d = make_pair_terms(True)
    pair_f, embed_f = make_pair_terms(False)
    native_nn = native_a0.detach() * LatticeShells.RE_OVER_A[native]

    energies: Dict[str, torch.Tensor] = {}
    lattice: Dict[str, torch.Tensor] = {}
    numerical_valid = input_valid.clone()
    gradients: Dict[str, torch.Tensor] = {}
    for structure in ("bcc", "fcc"):
        guess = native_nn / LatticeShells.RE_OVER_A[structure]
        radius = cutoff_covering_radius((1-lattice_bracket)*guess,
                                         radial_cutoff, rmax_over_a)
        vecs = all_neighbor_vectors(structure, rmax_over_a=radius,
                                    dtype=dtype).to(device)
        a_star = _phase_lattice_minimum(
            lambda a: _site_energy_from_pair_terms(pair_d, embed_d, a, vecs),
            guess, bracket=lattice_bracket, n_grid=lattice_grid,
            n_newton=lattice_newton).detach()
        lattice[structure], grad, minimum = _phase_lattice_response(
            lambda a: _site_energy_from_pair_terms(pair_f, embed_f, a, vecs), a_star)
        gradients[structure] = grad.abs()
        numerical_valid &= minimum & (grad.abs() <= PHASE_STATIONARITY_TOL)
        energies[structure] = _site_energy_from_pair_terms(pair_f, embed_f, a_star, vecs)

    hcp_guess = native_nn / LatticeShells.RE_OVER_A["hcp"]
    # Compute the ideal branch FIRST and insert it into the more flexible
    # relaxation. Its domain is nested whenever its optimum lies inside the
    # free-HCP bounds; it cannot then have a lower energy than free HCP.
    hcp_radius = cutoff_covering_radius(
        torch.minimum(0.65*hcp_guess, (1-lattice_bracket)*hcp_guess),
        radial_cutoff, rmax_over_a)
    ideal_enum = enumerate_neighbor_vectors(
        "hcp", rmax_over_a=hcp_radius, ca_ratio=IDEAL_HCP_CA, dtype=dtype)
    ideal_vec = torch.cat([ideal_enum["vecs_AA"], ideal_enum["vecs_AB"]], dim=0).to(device)
    a_hcp_cp = _phase_lattice_minimum(
        lambda a: _site_energy_from_pair_terms(pair_d, embed_d, a, ideal_vec),
        hcp_guess, bracket=lattice_bracket, n_grid=lattice_grid,
        n_newton=lattice_newton).detach()
    e_hcp_cp = _site_energy_from_pair_terms(pair_f, embed_f, a_hcp_cp, ideal_vec)
    _, cp_grad, cp_minimum = _phase_lattice_response(
        lambda a: _site_energy_from_pair_terms(pair_f, embed_f, a, ideal_vec), a_hcp_cp)
    numerical_valid &= cp_minimum & (cp_grad.abs() <= PHASE_STATIONARITY_TOL)
    hcp_a, hcp_ca, _hcp_e_det, hcp_grad, hcp_minimum = _relax_hcp_a_ca(
        pair_d, embed_d, hcp_guess, hcp_radius, hcp_ca_bounds,
        hcp_ca_starts, hcp_newton, a_seed=a_hcp_cp,
        n_volume_grid=lattice_grid, return_minimum_valid=True)
    ca_lo = float(hcp_ca_bounds[0])
    hcp_enum = enumerate_neighbor_vectors(
        "hcp", rmax_over_a=hcp_radius, ca_ratio=ca_lo, dtype=dtype)
    hcp_base = torch.cat([hcp_enum["vecs_AA"], hcp_enum["vecs_AB"]], dim=0).to(device)
    hcp_xy = hcp_base[:, :2]
    hcp_zfrac = hcp_base[:, 2] / ca_lo
    hcp_vec = torch.cat([
        hcp_xy.unsqueeze(0).expand(native_a0.shape[0], -1, -1),
        (hcp_ca.unsqueeze(-1) * hcp_zfrac.unsqueeze(0)).unsqueeze(-1),
    ], dim=-1)
    hcp_norm = torch.linalg.norm(hcp_vec, dim=-1)
    hcp_mask = hcp_norm <= (hcp_radius + 1e-12)
    energies["hcp"] = _site_energy_from_pair_terms(
        pair_f, embed_f, hcp_a, hcp_vec, hcp_mask)
    lattice["hcp"] = hcp_a

    nested = ((a_hcp_cp >= 0.65*hcp_guess) & (a_hcp_cp <= 1.35*hcp_guess)
              & (hcp_ca_bounds[0] <= IDEAL_HCP_CA)
              & (IDEAL_HCP_CA <= hcp_ca_bounds[1]))
    consistent = ~nested | (energies["hcp"].detach() <= e_hcp_cp.detach() + 1e-10)
    numerical_valid &= (consistent & hcp_minimum & torch.isfinite(hcp_grad)
                        & (hcp_grad <= PHASE_STATIONARITY_TOL))

    e_stack = torch.stack([energies[s] for s in PHASE_STRUCTURES], dim=-1)
    numerical_valid &= torch.isfinite(e_stack.detach()).all(-1) & torch.isfinite(e_hcp_cp.detach())
    native_i = PHASE_STRUCTURES.index(native)
    competitors = [i for i in range(len(PHASE_STRUCTURES)) if i != native_i]
    margin = e_stack[:, competitors].min(dim=-1).values - e_stack[:, native_i]
    preferred = torch.argmin(e_stack.detach(), dim=-1)

    area_fcc_111 = (math.sqrt(3.0) / 4.0) * lattice["fcc"] ** 2
    gamma_annni = (2.0 * (e_hcp_cp - energies["fcc"]) / area_fcc_111
                   * EV_PER_A2_TO_MJ_PER_M2)

    # ``A_minus_B`` always means E_A - E_B, in eV/atom. The free-c/a HCP
    # branch belongs to phase stability and Co thermodynamics; the ideal
    # close-packed branch is the counterpart of fixed-c/a DFT and ANNNI.
    delta_fcc_bcc = energies["fcc"] - energies["bcc"]
    delta_hcp_cp_bcc = e_hcp_cp - energies["bcc"]
    delta_fcc_hcp_free = energies["fcc"] - energies["hcp"]

    return {
        "phase_E_bcc": energies["bcc"],
        "phase_E_fcc": energies["fcc"],
        "phase_E_hcp": energies["hcp"],
        "phase_a_bcc": lattice["bcc"],
        "phase_a_fcc": lattice["fcc"],
        "phase_a_hcp": lattice["hcp"],
        "phase_hcp_ca": hcp_ca,
        "phase_hcp_grad_norm": hcp_grad,
        "phase_bcc_grad_abs": gradients["bcc"],
        "phase_fcc_grad_abs": gradients["fcc"],
        "phase_hcp_cp_grad_abs": cp_grad.abs(),
        "phase_hcp_nested_valid": consistent,
        "phase_hcp_minimum_valid": hcp_minimum,
        "phase_numerical_valid": numerical_valid,
        "phase_E_hcp_close_packed": e_hcp_cp,
        "phase_a_hcp_close_packed": a_hcp_cp,
        "phase_margin": margin,
        "phase_preferred_index": preferred,
        "phase_delta_fcc_minus_bcc": delta_fcc_bcc,
        "phase_delta_bcc_minus_fcc": -delta_fcc_bcc,
        "phase_delta_hcp_cp_minus_bcc": delta_hcp_cp_bcc,
        "phase_delta_fcc_minus_hcp_free": delta_fcc_hcp_free,
        "gamma_isf_annni": gamma_annni,
    }


# ---------------------------------------------------------------------
# Directional Young's moduli for MD-tension consistency diagnostics
# ---------------------------------------------------------------------
def directional_youngs_modulus_cubic(
    C11: torch.Tensor,
    C12: torch.Tensor,
    C44: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Return cubic ``E[100]``, ``E[110]`` and ``E[111]`` in Cij units.

    This is a derived tensor property, not an independent fitting target.  It
    is kept here so every EAM family uses the same compliance conversion when
    its 0 K elastic tensor is compared with a finite-temperature MD tension
    slope.  The MD modulus is normally lower because of thermal softening.
    """
    denom = (C11 - C12) * (C11 + 2.0 * C12)
    s11 = (C11 + C12) / denom
    s12 = -C12 / denom
    s44 = 1.0 / C44
    anisotropic = s11 - s12 - 0.5 * s44

    def along(j: float) -> torch.Tensor:
        return 1.0 / (s11 - 2.0 * anisotropic * j)

    return {
        "youngs_E100": along(0.0),
        "youngs_E110": along(0.25),
        "youngs_E111": along(1.0 / 3.0),
    }


def youngs_modulus_hcp_c_axis(
    C11: torch.Tensor,
    C12: torch.Tensor,
    C13: torch.Tensor,
    C33: torch.Tensor,
) -> torch.Tensor:
    """Return the stress-free-transverse HCP c-axis Young's modulus.

    Inverting the hexagonal normal-stiffness block gives
    ``E_c = C33 - 2*C13**2/(C11+C12)``.  Units match the supplied Cij.
    """
    return C33 - 2.0 * C13 * C13 / (C11 + C12)


# ---------------------------------------------------------------------
# Cubic elastic constants from E(F) closure
# ---------------------------------------------------------------------
def elastic_constants_cubic(
    a0: torch.Tensor,
    structure: str,
    energy_F_fn: Callable[[torch.Tensor], torch.Tensor],
    eps: float = 1e-3,
) -> Dict[str, torch.Tensor]:
    """C11, C12, C44 by 2nd-order FD on energy_F_fn(F) -> E_per_atom.

    `energy_F_fn(F)` must take a (B,3,3) deformation gradient and return
    a (B,) per-atom energy of the lattice deformed by F (with a held at a0).
    """
    B = a0.shape[0]
    device = a0.device
    dtype = a0.dtype

    def diag_F(dx, dy, dz):
        return torch.diag_embed(torch.stack([
            torch.full_like(a0, 1.0 + dx),
            torch.full_like(a0, 1.0 + dy),
            torch.full_like(a0, 1.0 + dz),
        ], dim=-1))

    I3 = diag_F(0.0, 0.0, 0.0)
    E0 = energy_F_fn(I3)

    # Uniaxial: F = diag(1+e, 1, 1)
    E_pu = energy_F_fn(diag_F(+eps, 0, 0))
    E_mu = energy_F_fn(diag_F(-eps, 0, 0))
    d2_uni = (E_pu + E_mu - 2.0 * E0) / (eps ** 2)

    # Orthorhombic: F = diag(1+e, 1-e, 1) -- 2*(C11-C12)
    E_po = energy_F_fn(diag_F(+eps, -eps, 0))
    E_mo = energy_F_fn(diag_F(-eps, +eps, 0))
    d2_ortho = (E_po + E_mo - 2.0 * E0) / (eps ** 2)

    # Shear xy
    Fp = I3.clone(); Fp[:, 0, 1] = +eps; Fp[:, 1, 0] = +eps
    Fm = I3.clone(); Fm[:, 0, 1] = -eps; Fm[:, 1, 0] = -eps
    E_ps = energy_F_fn(Fp)
    E_ms = energy_F_fn(Fm)
    d2_shear = (E_ps + E_ms - 2.0 * E0) / (eps ** 2)

    V_per_atom = LatticeShells.v_per_atom(structure, a0)
    inv = EV_PER_A3_TO_GPA / V_per_atom

    C11 = d2_uni * inv
    C12 = C11 - 0.5 * d2_ortho * inv
    C44 = 0.25 * d2_shear * inv
    B_mod = (C11 + 2.0 * C12) / 3.0
    return dict(C11=C11, C12=C12, C44=C44, BM=B_mod)


# ---------------------------------------------------------------------
# Explicit BCC / FCC neighbour vectors (multiplicity x 3) — for elastic
# constants & surface energies in batched code.
# ---------------------------------------------------------------------
def _signs3():
    return [(s1, s2, s3) for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)]


def bcc_shell_vecs(shell_idx: int) -> torch.Tensor:
    """Return tensor (mult, 3) of BCC shell vectors in units of a."""
    if shell_idx == 1:    # 1/2 (+-1, +-1, +-1) -- 8 vectors
        base = [(s1 / 2.0, s2 / 2.0, s3 / 2.0) for s1, s2, s3 in _signs3()]
    elif shell_idx == 2:  # +-(1,0,0) etc -- 6
        base = [(s, 0, 0) for s in (1, -1)] + [(0, s, 0) for s in (1, -1)] + [(0, 0, s) for s in (1, -1)]
    elif shell_idx == 3:  # +-(1,1,0) perms -- 12
        base = ([(s1, s2, 0.0) for s1 in (1, -1) for s2 in (1, -1)]
                + [(s1, 0.0, s2) for s1 in (1, -1) for s2 in (1, -1)]
                + [(0.0, s1, s2) for s1 in (1, -1) for s2 in (1, -1)])
    elif shell_idx == 4:  # 1/2 (+-3, +-1, +-1) perms -- 24
        half = 0.5
        base = []
        for ax in range(3):
            for ss in [(3 * half, half, half), (3 * half, half, -half),
                       (3 * half, -half, half), (3 * half, -half, -half),
                       (-3 * half, half, half), (-3 * half, half, -half),
                       (-3 * half, -half, half), (-3 * half, -half, -half)]:
                if ax == 0:
                    base.append(ss)
                elif ax == 1:
                    base.append((ss[1], ss[0], ss[2]))
                else:
                    base.append((ss[1], ss[2], ss[0]))
        base = list(set(base))
    elif shell_idx == 5:  # +-(1,1,1) -- 8
        base = [(s1, s2, s3) for s1, s2, s3 in _signs3()]
    elif shell_idx == 6:  # +-(2,0,0) perms -- 6
        base = [(2.0 * s, 0, 0) for s in (1, -1)] + [(0, 2.0 * s, 0) for s in (1, -1)] + [(0, 0, 2.0 * s) for s in (1, -1)]
    else:
        raise ValueError(shell_idx)
    return torch.tensor(base, dtype=torch.float64)


def enumerate_neighbor_vectors(
    structure: str,
    rmax_over_a: float = 2.6,
    ca_ratio: Optional[float] = None,
    dtype=torch.float64,
) -> Dict[str, torch.Tensor]:
    """Complete neighbor enumeration; return caller-owned copies of cached data.

    See `_enumerate_neighbor_vectors` for the crystallographic construction.
    Public callers historically could mutate these tensors, so never expose
    the cache's backing tensors through this API.
    """
    data = _enumerate_neighbor_vectors(
        structure.lower(), float(rmax_over_a), ca_ratio, dtype)
    return {k: v.clone() for k, v in data.items()}


@_cached_geometry
def _enumerate_neighbor_vectors(
    structure: str,
    rmax_over_a: float = 2.6,
    ca_ratio: Optional[float] = None,
    dtype=torch.float64,
) -> Dict[str, torch.Tensor]:
    """Brute-force neighbour vectors of one reference atom, in units of a.

    Enumerates every lattice site (conventional cell + basis) within
    `rmax_over_a` of the origin atom. Unlike the hand-coded shell-vector
    helpers above, this covers ALL shells out to the cutoff, so it can feed
    deformation-gradient energy evaluations for any of the three structures.

    Returns
    -------
    bcc / fcc : {"vecs": (M,3)} — all neighbours of the single-atom basis.
    hcp       : {"vecs_AA": (M,3), "vecs_AB": (K,3), "basis_offset": (3,)}
                — A-sublattice and B-sublattice neighbours of an A atom,
                kept separate so callers can relax the internal (sublattice)
                displacement. Uses ideal c/a = sqrt(8/3) unless `ca_ratio`
                is given. z is the hexagonal c axis.
    """
    s = structure.lower()
    rmax2 = rmax_over_a ** 2
    nmax = int(math.ceil(rmax_over_a)) + 1

    if s in ("bcc", "fcc"):
        basis = ([(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)] if s == "bcc" else
                 [(0.0, 0.0, 0.0), (0.5, 0.5, 0.0),
                  (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)])
        vecs = []
        for i in range(-nmax, nmax + 1):
            for j in range(-nmax, nmax + 1):
                for k in range(-nmax, nmax + 1):
                    for bx, by, bz in basis:
                        v = (i + bx, j + by, k + bz)
                        d2 = v[0] ** 2 + v[1] ** 2 + v[2] ** 2
                        if 1e-12 < d2 <= rmax2:
                            vecs.append(v)
        return {"vecs": torch.tensor(vecs, dtype=dtype)}

    if s == "hcp":
        ca = float(ca_ratio) if ca_ratio is not None else math.sqrt(8.0 / 3.0)
        a1 = (1.0, 0.0, 0.0)
        a2 = (-0.5, math.sqrt(3.0) / 2.0, 0.0)
        a3 = (0.0, 0.0, ca)
        # B-sublattice offset (fractional 1/3, 2/3, 1/2)
        b = (a1[0] / 3.0 + 2.0 * a2[0] / 3.0,
             a1[1] / 3.0 + 2.0 * a2[1] / 3.0,
             a3[2] / 2.0)
        vecs_AA, vecs_AB = [], []
        for i in range(-2 * nmax, 2 * nmax + 1):
            for j in range(-2 * nmax, 2 * nmax + 1):
                for k in range(-nmax, nmax + 1):
                    t = (i * a1[0] + j * a2[0] + k * a3[0],
                         i * a1[1] + j * a2[1] + k * a3[1],
                         i * a1[2] + j * a2[2] + k * a3[2])
                    d2 = t[0] ** 2 + t[1] ** 2 + t[2] ** 2
                    if 1e-12 < d2 <= rmax2:
                        vecs_AA.append(t)
                    v = (t[0] + b[0], t[1] + b[1], t[2] + b[2])
                    d2 = v[0] ** 2 + v[1] ** 2 + v[2] ** 2
                    if 1e-12 < d2 <= rmax2:
                        vecs_AB.append(v)
        return {"vecs_AA": torch.tensor(vecs_AA, dtype=dtype),
                "vecs_AB": torch.tensor(vecs_AB, dtype=dtype),
                "basis_offset": torch.tensor(b, dtype=dtype)}

    raise ValueError(f"Unknown structure {structure!r}")


def fcc_shell_vecs(shell_idx: int) -> torch.Tensor:
    """Return tensor (mult, 3) of FCC shell vectors in units of a."""
    half = 0.5
    if shell_idx == 1:    # 1/2 (+-1, +-1, 0) perms -- 12
        base = ([(s1 * half, s2 * half, 0.0) for s1 in (1, -1) for s2 in (1, -1)]
                + [(s1 * half, 0.0, s2 * half) for s1 in (1, -1) for s2 in (1, -1)]
                + [(0.0, s1 * half, s2 * half) for s1 in (1, -1) for s2 in (1, -1)])
    elif shell_idx == 2:  # +-(1,0,0) etc -- 6
        base = [(s, 0, 0) for s in (1, -1)] + [(0, s, 0) for s in (1, -1)] + [(0, 0, s) for s in (1, -1)]
    elif shell_idx == 3:  # 1/2 (+-1, +-1, +-2) perms -- 24
        base = []
        for ax in range(3):
            for s1 in (1, -1):
                for s2 in (1, -1):
                    for s3 in (1, -1):
                        v = [s1 * half, s2 * half, s3 * 1.0]
                        # rotate 1 (the magnitude=1 component) to axis ax
                        if ax == 1:
                            v = [v[2], v[0], v[1]]
                        elif ax == 2:
                            v = [v[1], v[2], v[0]]
                        base.append(tuple(v))
        base = list(set(base))
    elif shell_idx == 4:  # +-(1,1,0) perms -- 12
        base = ([(s1, s2, 0.0) for s1 in (1, -1) for s2 in (1, -1)]
                + [(s1, 0.0, s2) for s1 in (1, -1) for s2 in (1, -1)]
                + [(0.0, s1, s2) for s1 in (1, -1) for s2 in (1, -1)])
    else:
        raise ValueError(shell_idx)
    return torch.tensor(base, dtype=torch.float64)


# ---------------------------------------------------------------------
# Explicit generalized stacking-fault property (public shared API)
# ---------------------------------------------------------------------
def canonical_gsfe_fractions(
    structure: str,
    n_points: int = 17,
    *,
    full_period: bool = False,
    dtype: torch.dtype = torch.float64,
    device=None,
) -> torch.Tensor:
    """Return the canonical BCC/FCC/HCP gamma-line displacement grid.

    The crystallographic implementation lives in the private ``eam_gsfe``
    kernel.  This lazy import keeps ``eam_common`` as the public property API
    without creating an import-time cycle (the kernel reuses common neighbour
    and surface geometry).
    """
    from eam_gsfe import canonical_gsfe_fractions as _impl
    return _impl(structure, n_points=n_points, full_period=full_period,
                 dtype=dtype, device=device)


def generalized_stacking_fault_line(
    make_pair_terms: Callable[[bool], Tuple[Callable, Callable]],
    a0: torch.Tensor,
    structure: str,
    *,
    c_over_a: Optional[torch.Tensor] = None,
    fractions: Optional[torch.Tensor] = None,
    n_points: int = 17,
    full_period: bool = False,
    rmax_over_a: float = 4.0,
    relax_normal: bool = True,
    n_relax_layers: int = 12,
    n_newton: int = 10,
    dz_step_clamp: float = 0.05,
    radial_cutoff: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Evaluate the shared surface-free, autograd-safe GSFE property.

    See ``eam_gsfe.generalized_stacking_fault_line`` for the crystallographic
    construction.  Keeping this explicit signature here makes the numerical
    convention reviewable at the common-property boundary used by every EAM
    family and by the campaign driver.
    """
    from eam_gsfe import generalized_stacking_fault_line as _impl
    a0 = a0.reshape(-1)
    if c_over_a is not None:
        c_over_a = c_over_a.reshape(-1)
    valid = torch.isfinite(a0.detach()) & (a0.detach() > 0)
    if radial_cutoff is not None:
        rmax_over_a, covered = bounded_cutoff_topology(a0, radial_cutoff, rmax_over_a)
        valid &= covered
    if structure.lower() == "hcp" and c_over_a is not None:
        # The private HCP topology is enumerated at c/a=1.35. More-compressed
        # cells are outside that complete-neighbor contract, not valid faults.
        valid &= torch.isfinite(c_over_a.detach()) & (c_over_a.detach() >= 1.35)
    result = _impl(
        make_pair_terms, a0, structure, c_over_a=c_over_a,
        fractions=fractions, n_points=n_points, full_period=full_period,
        rmax_over_a=rmax_over_a, relax_normal=relax_normal,
        n_relax_layers=n_relax_layers, n_newton=n_newton,
        dz_step_clamp=dz_step_clamp,
    )
    result["gsfe_numerical_valid"] &= valid
    result["gsfe_normal_force_residual"] = torch.where(
        valid[:, None], result["gsfe_normal_force_residual"],
        torch.full_like(result["gsfe_normal_force_residual"], torch.inf))
    result["gsfe_max_normal_force_residual"] = torch.where(
        valid, result["gsfe_max_normal_force_residual"],
        torch.full_like(a0, torch.inf))
    return result


def gsfe_numerical_mask(
    curve: torch.Tensor,
    normal_force: torch.Tensor,
    solver_valid: Optional[torch.Tensor] = None,
    *,
    values: Sequence[torch.Tensor] = (),
    force_tol: float = 1.0e-6,
) -> torch.Tensor:
    """Per-row inner-solve validity, independent of literature eligibility.

    This does NOT certify grid/thickness convergence. NaN validity flags must
    not become true by casting to bool. The acceptance mask is detached.
    """
    if not math.isfinite(force_tol) or force_tol <= 0:
        raise ValueError("GSFE force tolerance must be finite and positive")
    if curve.ndim != 2 or normal_force.shape != curve.shape[:1]:
        raise ValueError("GSFE curve/force diagnostics have inconsistent batch shapes")
    good = torch.isfinite(curve.detach()).all(dim=1)
    f = normal_force.detach()
    good &= torch.isfinite(f) & (f >= 0) & (f <= force_tol)
    diagnostics = list(values) + ([solver_valid] if solver_valid is not None else [])
    for v in diagnostics:
        if not torch.is_tensor(v) or v.shape != f.shape:
            raise ValueError("GSFE scalar/validity diagnostic has wrong batch shape")
        good &= torch.isfinite(v.detach())
    if solver_valid is not None:
        good &= solver_valid.detach() == 1
    return good


def gsfe_convergence_diagnostics(
    base: Dict[str, torch.Tensor],
    grid_refined: Dict[str, torch.Tensor],
    layers_refined: Dict[str, torch.Tensor],
    *,
    property_keys: Sequence[str] = ("gamma_usf", "gamma_isf"),
    force_key: str = "gsfe_max_normal_force_residual",
    absolute_tol: float = 1.0,
    relative_tol: float = 0.01,
    force_tol: float = 1.0e-6,
) -> Dict[str, torch.Tensor]:
    """Independent bounded grid/layer checks; energies in mJ/m2.

    Compare n versus 2*n-1 points at the SAME thickness, and two thicknesses
    at the SAME n-point grid. Check scalars and shared curve points; all three
    inner solves must converge. Budget = abs_tol + rel_tol*abs(refined value).
    These numerical-policy tolerances are NEVER literature sigma. One passing
    refinement does not prove a global minimum or an infinite-thickness limit.
    Callers must record actual grids/layers and repeat refinement as needed.
    """
    if (not math.isfinite(absolute_tol) or absolute_tol <= 0
            or not math.isfinite(relative_tol) or relative_tol < 0):
        raise ValueError("GSFE convergence tolerances must be finite; abs>0, rel>=0")
    if not property_keys:
        raise ValueError("GSFE convergence requires at least one observable")
    fractions = base["gsfe_fractions"]
    if (grid_refined["gsfe_fractions"].numel() != 2*fractions.numel()-1
            or not torch.allclose(grid_refined["gsfe_fractions"][::2], fractions,
                                  atol=1e-12, rtol=0)
            or layers_refined["gsfe_fractions"].shape != fractions.shape
            or not torch.allclose(layers_refined["gsfe_fractions"], fractions,
                                  atol=1e-12, rtol=0)):
        raise ValueError("GSFE convergence requires matching nested displacement grids")
    valid = [gsfe_numerical_mask(
        x["gsfe_curve"], x[force_key], x.get("gsfe_numerical_valid"),
        values=[x[k] for k in property_keys], force_tol=force_tol)
        for x in (base, grid_refined, layers_refined)]
    result = {}
    for label, other, good in (("grid", grid_refined, valid[0] & valid[1]),
                               ("layers", layers_refined, valid[0] & valid[2])):
        old = base["gsfe_curve"].detach()
        new = other["gsfe_curve"].detach()
        if label == "grid":
            new = new[:, ::2]
        delta = (new-old).abs()
        good &= (delta <= absolute_tol + relative_tol*new.abs()).all(dim=1)
        result[f"gsfe_{label}_curve_delta_max"] = delta.amax(dim=1)
        for key in property_keys:
            delta = (other[key].detach()-base[key].detach()).abs()
            good &= delta <= absolute_tol + relative_tol*other[key].detach().abs()
            result[f"gsfe_{label}_delta_{key}"] = delta
        result[f"gsfe_{label}_converged"] = good
    result["gsfe_converged"] = (
        result["gsfe_grid_converged"] & result["gsfe_layers_converged"])
    return result
