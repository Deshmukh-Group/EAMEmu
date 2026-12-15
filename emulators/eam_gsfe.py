"""Differentiable generalized stacking-fault lines for monoatomic EAM models.

This is the private crystallographic kernel behind the public ``eam_common``
GSFE API.  Campaign code calls ``eam_common.generalized_stacking_fault_line``;
this separate module reuses common neighbour/surface geometry without making
the large implementation part of every common-property import path.

The construction contains *no free surface*.  It sums the change in EAM site
energy for the finite set of infinite-crystal layers whose environments cross
one planar cut.  The upper half crystal is translated parallel to the cut and
all neighbours remain present.  Consequently this measures a bulk gamma line,
not cleavage plus a fault, and its zero/full-period identities are exact gates.

Canonical paths (Cartesian conventional-cell frame)
----------------------------------------------------
``bcc``: (110)[1 -1 1], period a/2[1 -1 1]
``fcc``: (111)[1 1 -2], period a/2[1 1 -2], ISF at period/3
``hcp``: (0001)[1 -1 0 0], orthorhombic-frame period (0,sqrt(3)a,0),
         basal I2 fault at period/3 = 1/3<1 -1 0 0>

For optional normal relaxation, a few layers on either side move only normal
to the fault.  The inner damped-Newton solve uses detached potential parameters;
the returned energy is re-evaluated once with the full parameter graph at the
frozen minimum.  The envelope theorem therefore supplies the parameter gradient
without differentiating through the optimiser, matching ``eam_common``'s
relaxed surface and vacancy contract.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

import torch

import eam_common as _common


@dataclass(frozen=True)
class GSFEPath:
    """One canonical gamma-line geometry in the conventional Cartesian frame."""

    structure: str
    name: str
    plane: str
    direction: str
    facet_key: str
    normal: Tuple[float, float, float]
    period_shift_over_a: Tuple[float, float, float]
    intrinsic_fraction: Optional[float]
    default_stop_fraction: float
    fault_kind: str


GSFE_PATHS: Dict[str, GSFEPath] = {
    "bcc": GSFEPath(
        structure="bcc",
        name="bcc_110_111",
        plane="(110)",
        direction="[1 -1 1]",
        facet_key="S110",
        normal=(1.0, 1.0, 0.0),
        period_shift_over_a=(0.5, -0.5, 0.5),
        intrinsic_fraction=None,
        default_stop_fraction=1.0,
        fault_kind="unstable barrier; no intrinsic minimum expected",
    ),
    "fcc": GSFEPath(
        structure="fcc",
        name="fcc_111_112",
        plane="(111)",
        direction="[1 1 -2]",
        facet_key="S111",
        normal=(1.0, 1.0, 1.0),
        # a/2[11-2] is the shortest lattice translation parallel to this line;
        # the Shockley a/6[11-2] intrinsic fault is exactly period/3.
        period_shift_over_a=(0.5, 0.5, -1.0),
        intrinsic_fraction=1.0 / 3.0,
        default_stop_fraction=1.0 / 3.0,
        fault_kind="intrinsic (111) Shockley fault and preceding unstable barrier",
    ),
    "hcp": GSFEPath(
        structure="hcp",
        name="hcp_0001_10m10",
        plane="(0001)",
        direction="[1 -1 0 0]",
        facet_key="S0001",
        normal=(0.0, 0.0, 1.0),
        # The shared HCP orthorhombic frame has y-period sqrt(3)*a.  One third
        # is the basal I2 Shockley displacement 1/3<1 -1 0 0> (magnitude a/sqrt3).
        period_shift_over_a=(0.0, math.sqrt(3.0), 0.0),
        intrinsic_fraction=1.0 / 3.0,
        default_stop_fraction=1.0 / 3.0,
        fault_kind="basal I2 intrinsic fault and preceding unstable barrier",
    ),
}


def canonical_gsfe_fractions(
    structure: str,
    n_points: int = 17,
    *,
    full_period: bool = False,
    dtype: torch.dtype = torch.float64,
    device=None,
) -> torch.Tensor:
    """Return a grid including both zero and the physically relevant endpoint.

    FCC/HCP default to the intrinsic-fault endpoint (one third of the full
    translation); BCC defaults to a complete lattice-translation period.  Set
    ``full_period=True`` to gate translational closure for any structure.
    """
    s = structure.lower()
    if s not in GSFE_PATHS:
        raise ValueError(f"unsupported GSFE structure {structure!r}")
    if n_points < 3:
        raise ValueError("n_points must be >= 3")
    stop = 1.0 if full_period else GSFE_PATHS[s].default_stop_fraction
    return torch.linspace(0.0, stop, n_points, dtype=dtype, device=device)


def _hcp_basal_pattern(rmax: float, shift_padding: float, dtype, device):
    """Basal HCP layer motif and neighbour sets with variable-c/a topology.

    Enumeration is performed at a deliberately compressed reference c/a so
    every neighbour that could enter a current potential's cutoff is present.
    The z component is stored as a fraction of c and rescaled by each bird's
    actual c/a during evaluation.  Over-enumeration is harmless because every
    family closure applies its own radial cutoff.
    """
    ca_ref = 1.35
    # A shear can shorten a cross-fault vector.  Enumerate through the requested
    # cutoff plus a complete lattice-translation period, so this remains exact
    # not only on the default I2 segment but also for full-period closure calls.
    enum = _common.enumerate_neighbor_vectors(
        "hcp", rmax_over_a=float(rmax) + float(shift_padding),
        ca_ratio=ca_ref, dtype=dtype)
    aa = enum["vecs_AA"].to(device=device)
    ab = enum["vecs_AB"].to(device=device)
    # Same orthorhombic-frame mirror convention as eam_common._hcp_slab_pattern.
    by_flavor = {0: torch.cat([aa, -ab], dim=0),
                 1: torch.cat([aa, ab], dim=0)}
    positions = torch.tensor([0.0, 0.5], dtype=dtype, device=device)  # units c
    return positions, [0, 1], 1.0, by_flavor, ca_ref


def _geometry(structure: str, rmax: float, max_fraction: float, dtype, device):
    """Return path, layer motif, full neighbour sets, and coordinate scale."""
    s = structure.lower()
    path = GSFE_PATHS.get(s)
    if path is None:
        raise ValueError(f"unsupported GSFE structure {structure!r}")
    shift_padding = (math.sqrt(sum(x * x for x in path.period_shift_over_a))
                     * float(max_fraction))
    if s == "hcp":
        positions, flavors, period, vecs, ca_ref = _hcp_basal_pattern(
            rmax, shift_padding, dtype, device)
        coord_kind = "fractional_c"
    else:
        pattern = _common._slab_pattern(
            s, float(rmax) + shift_padding, dtype, device)
        positions, flavors, period, vecs = pattern[path.facet_key]
        ca_ref = None
        coord_kind = "over_a"
    return path, positions, flavors, period, vecs, ca_ref, coord_kind


def _layer_positioner(positions: torch.Tensor, period: float):
    K = int(positions.numel())
    host_positions = positions.detach().cpu().tolist()

    def pos(k: int) -> float:
        return period * (k // K) + host_positions[k % K]

    return pos, K


def _embed_site(embed: Callable, rho: torch.Tensor) -> torch.Tensor:
    """Call a family embedding closure on one site's (B,) density safely."""
    return embed(rho.unsqueeze(-1)).squeeze(-1)


def _quadratic_grid_max(
    fractions: torch.Tensor,
    curve: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable three-point peak refinement around a detached grid index.

    The chosen interval is discrete (and therefore detached), but the parabola's
    height remains differentiable with respect to all three energy ordinates.
    Degenerate/non-concave neighbourhoods safely fall back to the grid maximum.
    """
    B, Q = curve.shape
    idx = torch.argmax(curve.detach(), dim=1)
    peak = curve.gather(1, idx[:, None]).squeeze(1)
    fpeak = fractions[idx]
    interior = (idx > 0) & (idx < Q - 1)
    if not bool(interior.any()):
        return peak, fpeak

    rows = torch.arange(B, device=curve.device)
    im = (idx - 1).clamp(0, Q - 1)
    ip = (idx + 1).clamp(0, Q - 1)
    ym, y0, yp = curve[rows, im], curve[rows, idx], curve[rows, ip]
    # Fit the local parabola in physical fraction coordinates.  Canonical
    # grids are uniform, but callers may provide any strictly increasing grid;
    # using the actual three abscissae avoids a silently biased peak there.
    xm, x0, xp = fractions[im], fractions[idx], fractions[ip]
    sm = (y0 - ym) / (x0 - xm).clamp_min(torch.finfo(curve.dtype).eps)
    sp = (yp - y0) / (xp - x0).clamp_min(torch.finfo(curve.dtype).eps)
    quad = (sp - sm) / (xp - xm).clamp_min(torch.finfo(curve.dtype).eps)
    good = interior & torch.isfinite(quad.detach()) & (quad.detach() < -1e-14)
    safe = torch.where(good, quad, -torch.ones_like(quad))
    linear = sm - safe * (xm + x0)
    xv = (-linear / (2.0 * safe)).clamp(xm, xp)
    slope0 = sm + safe * (x0 - xm)
    dx = xv - x0
    yv = y0 + slope0 * dx + safe * dx * dx
    fv = xv.detach()
    return torch.where(good, yv, peak), torch.where(good, fv, fpeak)


def _roundoff_force_recovery(energy_before,energy_after,gradient_before,gradient_after,displacement,valid):
    """Accept a descent Newton step hidden by extensive-energy roundoff only.

    Energy must agree within eight floating-point epsilons of its scale,
    predicted first-order change must be negative, and the maximum force must
    fall by at least 20%. This does NOT change the final 1e-6 eV/A force gate.
    All decisions belong to the detached inner solve, not the outer gradient.
    """
    scale=torch.maximum(torch.ones_like(energy_before),torch.maximum(energy_before.abs(),energy_after.abs()))
    band=8*torch.finfo(energy_before.dtype).eps*scale
    before=gradient_before.abs().amax(dim=1);after=gradient_after.abs().amax(dim=1)
    finite=(torch.isfinite(energy_before)&torch.isfinite(energy_after)&
        torch.isfinite(gradient_before).all(dim=1)&torch.isfinite(gradient_after).all(dim=1)&torch.isfinite(displacement).all(dim=1))
    descent=(gradient_before*displacement).sum(dim=1)<0
    return valid & finite & ((energy_after-energy_before).abs()<=band) & descent & (before>0) & (after<=.8*before)


def _safe_abs_hessian_step(
    hess: torch.Tensor,
    grad: torch.Tensor,
    *,
    ridge: float = 1.0e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Solve the small batched Newton systems without batch-wide failure.

    ``torch.linalg.eigh`` raises for the complete batch when even one Hessian
    fails to converge.  Sampling routinely includes a few pathological trial
    potentials, so allowing that exception to escape discards every healthy
    sibling in the scoring chunk.  Try the fast batched solve first and bisect
    only a failing subset; an irreducible bad row receives a zero step and a
    false validity flag.  The inner GSFE optimiser is deliberately detached,
    so this recovery does not alter the outer parameter-gradient contract.
    """
    if hess.dim() != 3 or hess.shape[1] != hess.shape[2]:
        raise ValueError("hess must have shape (B,D,D)")
    if grad.shape != hess.shape[:2]:
        raise ValueError("grad must have shape (B,D) matching hess")
    if ridge <= 0.0:
        raise ValueError("ridge must be positive")

    batch = int(hess.shape[0])
    step = torch.zeros_like(grad)
    valid = (torch.isfinite(hess).all(dim=(1, 2))
             & torch.isfinite(grad).all(dim=1))
    initial = torch.nonzero(valid, as_tuple=False).reshape(-1)

    def solve(indices: torch.Tensor) -> None:
        if indices.numel() == 0:
            return
        hs = hess.index_select(0, indices)
        gs = grad.index_select(0, indices)
        try:
            evals, evecs = torch.linalg.eigh(hs)
        except torch.linalg.LinAlgError:
            if indices.numel() == 1:
                valid[indices] = False
                return
            middle = int(indices.numel()) // 2
            solve(indices[:middle])
            solve(indices[middle:])
            return

        projected = torch.einsum(
            "bij,bj->bi", evecs.transpose(1, 2), gs)
        candidate = -torch.einsum(
            "bij,bj->bi", evecs,
            projected / (evals.abs() + float(ridge)))
        finite = (torch.isfinite(evals).all(dim=1)
                  & torch.isfinite(evecs).all(dim=(1, 2))
                  & torch.isfinite(candidate).all(dim=1))
        good_indices = indices[finite]
        if good_indices.numel():
            step.index_copy_(0, good_indices, candidate[finite])
        bad_indices = indices[~finite]
        if bad_indices.numel():
            valid[bad_indices] = False

    solve(initial)
    return step, valid


@_common._cached_geometry
def _gsfe_layer_geometry(s, rmax_over_a, max_fraction, n_relax_layers,
                         dtype, device):
    """Read-only topology, shared by every grid with the same path endpoint.

    Construct on CPU once: Python layer bookkeeping must not repeatedly read
    CUDA scalars. HCP stores fractional-c normal offsets, NOT a fitted c/a.
    Actual c/a and lattice constants stay in the differentiable energy path.
    """
    (path, positions, flavor_ids, period, vecs_by_flavor,
     ca_ref, coord_kind) = _geometry(s, rmax_over_a, max_fraction, dtype, "cpu")
    pos, motif_K = _layer_positioner(positions, period)
    nhat = torch.tensor(path.normal, dtype=dtype)
    nhat = nhat / torch.linalg.norm(nhat)
    shift_period = torch.tensor(path.period_shift_over_a, dtype=dtype)
    cut = 0.5 * (pos(-1) + pos(0))
    min_gap_coord = min(pos(k + 1) - pos(k) for k in range(motif_K))
    min_gap_a = (min_gap_coord * 1.35 if coord_kind == "fractional_c"
                 else min_gap_coord)
    shift_padding = float(torch.linalg.norm(shift_period)) * max_fraction
    reach = int(math.ceil((float(rmax_over_a) + shift_padding) / min_gap_a))
    half = reach + int(n_relax_layers) + 2
    relax_slot = {k: i for i, k in enumerate(range(-n_relax_layers, n_relax_layers))}
    pad = half + reach + 3
    tab_k = list(range(-pad, pad + 1))
    tab_z = torch.tensor([pos(k) for k in tab_k], dtype=dtype)
    tab_kt = torch.tensor(tab_k, dtype=torch.long)
    records = []
    for k in range(-half, half):
        vec = vecs_by_flavor[flavor_ids[k % motif_K]]
        if coord_kind == "fractional_c":
            qoff = vec[:, 2] / float(ca_ref)
            lateral = vec.clone()
            lateral[:, 2] = 0.0
        else:
            qoff = (vec * nhat.unsqueeze(0)).sum(dim=-1)
            lateral = vec - qoff.unsqueeze(-1) * nhat.unsqueeze(0)
        q_neigh = float(pos(k)) + qoff
        delta = (q_neigh.unsqueeze(-1) - tab_z.unsqueeze(0)).abs()
        near = delta.argmin(dim=-1)
        miss = delta.gather(1, near[:, None]).squeeze(1)
        if bool((miss > _common._SLAB_POS_TOL).any()):
            raise ValueError(
                f"{path.name}: neighbour/layer topology miss "
                f"{float(miss.max()):.3e}; enumeration and layer motif disagree")
        neigh_k = tab_kt[near]
        cross = (q_neigh > cut).to(dtype) - (1.0 if pos(k) > cut else 0.0)
        neigh_slots = torch.tensor(
            [relax_slot.get(int(x), -1) for x in neigh_k.tolist()], dtype=torch.long)
        records.append((qoff.to(device), lateral.to(device), cross.to(device),
                        relax_slot.get(k, -1), neigh_slots.to(device)))
    return (coord_kind, min_gap_coord, nhat.to(device), shift_period.to(device),
            tuple(records))


@_common._cached_geometry
def _gsfe_layer_groups(s, rmax_over_a, max_fraction, n_relax_layers,
                       dtype, device, layer_chunk):
    geometry = _gsfe_layer_geometry(
        s, rmax_over_a, max_fraction, n_relax_layers, dtype, device)
    records = geometry[-1]
    groups = []
    start = 0
    while start < len(records):
        stop = start + 1
        # No padded neighbors: arbitrary closures need not be finite at a
        # dummy radius. Only join adjacent layers with equal neighbor counts.
        while (stop < min(start + layer_chunk, len(records))
               and records[stop][0].shape == records[start][0].shape):
            stop += 1
        group = records[start:stop]
        qoff, lateral, cross = (torch.stack([r[i] for r in group]) for i in range(3))
        atom = torch.tensor([r[3] for r in group], dtype=torch.long, device=device)
        neigh = torch.stack([r[4] for r in group])
        groups.append((qoff, lateral, cross, atom.clamp_min(0), atom >= 0,
                       neigh.clamp_min(0), neigh >= 0))
        start = stop
    return tuple(groups)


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
) -> Dict[str, torch.Tensor]:
    """Evaluate a canonical bulk GSFE line with autograd-safe normal relaxation.

    Parameters
    ----------
    make_pair_terms
        Family closure factory used throughout ``eam_common``:
        ``factory(detach) -> (pair_terms, embedding)``.
    a0
        Cubic lattice constant for BCC/FCC or basal ``a`` for HCP, shape ``(B,)``.
    c_over_a
        Required for HCP unless ideal close packing is intended explicitly.
    fractions
        Fractions of the path's full lattice-translation period.  The default
        covers the first physically relevant segment with 17 points.
    relax_normal
        If true, independently relax ``n_relax_layers`` on each side normal to
        the fault using detached inner Newton iterations and a full-graph outer
        evaluation. In-plane displacement is always fixed.  The default of 12
        layers per side is the validated fidelity setting.  Three layers is a
        diagnostic approximation only: it shifts the relaxed FCC barrier by
        up to about 28% in the adopted-potential canary and must not be used for
        the physics guard.

    Returns
    -------
    A dict containing ``gsfe_curve`` (B,Q, mJ/m^2), ``gamma_usf`` (B,),
    ``gamma_isf`` (B; NaN for BCC), peak location, normal-force residual, and
    geometry metadata encoded as tensors where appropriate.
    """
    s = structure.lower()
    if rmax_over_a <= 0.0:
        raise ValueError("rmax_over_a must be positive")
    if n_relax_layers < 0:
        raise ValueError("n_relax_layers must be non-negative")
    if n_newton < 1:
        raise ValueError("n_newton must be positive")
    if dz_step_clamp <= 0.0:
        raise ValueError("dz_step_clamp must be positive")
    if a0.dim() != 1:
        a0 = a0.reshape(-1)
    B = int(a0.shape[0])
    dtype, device = a0.dtype, a0.device
    if s == "hcp":
        if c_over_a is None:
            c_over_a = torch.full_like(a0, math.sqrt(8.0 / 3.0))
        c_over_a = c_over_a.reshape(-1).to(dtype=dtype, device=device)
        if c_over_a.shape != a0.shape:
            raise ValueError("c_over_a must have the same batch shape as a0")
    else:
        c_over_a = torch.ones_like(a0)

    if fractions is None:
        fractions = canonical_gsfe_fractions(
            s, n_points=n_points, full_period=full_period,
            dtype=dtype, device=device)
    else:
        fractions = torch.as_tensor(fractions, dtype=dtype, device=device).reshape(-1)
        if fractions.numel() < 2:
            raise ValueError("fractions must contain at least two points")
        if not bool(torch.isfinite(fractions).all()):
            raise ValueError("fractions must be finite")
        if bool((fractions[1:] <= fractions[:-1]).any()):
            raise ValueError("fractions must be strictly increasing")
        if float(fractions[0]) < -1e-12 or float(fractions[-1]) > 1.0 + 1e-12:
            raise ValueError("fractions must lie inside one translation period [0,1]")

    path_meta = GSFE_PATHS[s]
    eval_fractions = fractions
    isf_eval_index = None
    target_isf = path_meta.intrinsic_fraction
    if (target_isf is not None
            and float(fractions[0]) <= target_isf <= float(fractions[-1])):
        delta = (fractions.detach() - float(target_isf)).abs()
        if bool((delta < 1e-12).any()):
            isf_eval_index = int(torch.argmin(delta))
        else:
            # Do not linearly interpolate a nonlinear gamma curve.  Evaluate
            # the crystallographic intrinsic displacement explicitly while
            # keeping the caller's returned curve/grid unchanged.
            eval_fractions = torch.sort(torch.cat([
                fractions,
                torch.tensor([target_isf], dtype=dtype, device=device),
            ])).values
            isf_eval_index = int(torch.argmin(
                (eval_fractions.detach() - float(target_isf)).abs()))

    path = path_meta
    max_fraction = float(eval_fractions[-1])
    coord_kind, min_gap_coord, nhat, shift_period, records = _gsfe_layer_geometry(
        s, rmax_over_a, max_fraction, n_relax_layers, dtype, device)
    D = 2 * int(n_relax_layers)
    # Bound the temporary pair axis as well as layer count. This is not a
    # bound on total autograd memory; the existing campaign OOM bisection still
    # applies. Chunk=1 retains the original per-layer energy reference path.
    layer_chunk = int(os.environ.get("EAM_GSFE_LAYER_CHUNK", "8"))
    if layer_chunk < 1:
        raise ValueError("EAM_GSFE_LAYER_CHUNK must be positive")
    max_neighbors = max(r[0].numel() for r in records)
    layer_chunk = min(layer_chunk, max(1, 65536 // max(1, B * max_neighbors)))
    groups = (_gsfe_layer_groups(s, rmax_over_a, max_fraction, n_relax_layers,
                                 dtype, device, layer_chunk)
              if layer_chunk > 1 else ())

    def energy(dz, frac, pair_terms, embed):
        """Total site energy of all affected layers, shape (B,)."""
        total = torch.zeros(B, dtype=dtype, device=device)
        if groups:
            for qoff, lateral, cross, atom, atom_valid, neigh, neigh_valid in groups:
                L, N = qoff.shape
                base_normal = qoff.unsqueeze(0).expand(B, -1, -1)
                if coord_kind == "fractional_c":
                    base_normal = c_over_a[:, None, None] * base_normal
                if D:
                    atom_dz = torch.where(atom_valid, dz[:, atom], 0.0)
                    neigh_dz = dz[:, neigh.reshape(-1)].reshape(B, L, N)
                    neigh_dz = torch.where(neigh_valid, neigh_dz, 0.0)
                    dnormal = neigh_dz - atom_dz.unsqueeze(-1)
                else:
                    dnormal = torch.zeros_like(base_normal)
                rv = (lateral.unsqueeze(0)
                      + (base_normal + dnormal).unsqueeze(-1) * nhat
                      + (cross * frac)[None, :, :, None] * shift_period)
                r = a0[:, None] * torch.linalg.norm(rv, dim=-1).reshape(B, L * N)
                phi, rho_n = pair_terms(a0, r)
                pair = 0.5 * phi.reshape(B, L, N).sum(dim=-1)
                embedded = embed(rho_n.reshape(B, L, N).sum(dim=-1))
                # Preserve original addition order instead of changing a
                # cancellation-sensitive extensive energy into a tree sum.
                for k in range(L):
                    total = total + pair[:, k] + embedded[:, k]
            return total
        for qoff, lateral, cross, atom_slot, neigh_slots in records:
            if coord_kind == "fractional_c":
                base_normal = c_over_a.unsqueeze(-1) * qoff.unsqueeze(0)
            else:
                base_normal = qoff.unsqueeze(0).expand(B, -1)

            if D:
                atom_dz = (dz[:, atom_slot].unsqueeze(-1)
                           if atom_slot >= 0 else torch.zeros(
                               B, 1, dtype=dtype, device=device))
                safe = neigh_slots.clamp(min=0)
                neigh_dz = dz[:, safe]
                neigh_dz = torch.where(
                    (neigh_slots >= 0).unsqueeze(0), neigh_dz,
                    torch.zeros_like(neigh_dz))
                dnormal = neigh_dz - atom_dz
            else:
                dnormal = torch.zeros_like(base_normal)

            rv = lateral.unsqueeze(0) \
                + (base_normal + dnormal).unsqueeze(-1) * nhat.view(1, 1, 3) \
                + (cross * frac).view(1, -1, 1) * shift_period.view(1, 1, 3)
            r = a0.unsqueeze(-1) * torch.linalg.norm(rv, dim=-1)
            phi, rho_n = pair_terms(a0, r)
            rho = rho_n.sum(dim=-1)
            total = total + 0.5 * phi.sum(dim=-1) + _embed_site(embed, rho)
        return total

    pair_d, embed_d = make_pair_terms(True)
    pair_f, embed_f = make_pair_terms(False)
    dz_zero = torch.zeros(B, D, dtype=dtype, device=device)
    with torch.no_grad():
        Eref_d = energy(dz_zero, torch.zeros((), dtype=dtype, device=device),
                        pair_d, embed_d)
    Eref_f = energy(dz_zero, torch.zeros((), dtype=dtype, device=device),
                    pair_f, embed_f)

    curve = []
    force_resid = []
    roundoff_recovery_steps = torch.zeros(B,dtype=torch.long,device=device)
    numerical_valid = (torch.isfinite(Eref_d)
                       & torch.isfinite(Eref_f.detach()))
    min_gap_physical = (min_gap_coord * c_over_a.detach()
                        if coord_kind == "fractional_c"
                        else torch.full_like(a0, min_gap_coord))
    total_cap = 0.45 * min_gap_physical

    for frac in eval_fractions:
        dz = dz_zero
        if relax_normal and D and float(frac) > 1e-14:
            Ecur = None
            with torch.no_grad():
                Ecur = energy(dz, frac, pair_d, embed_d)
            for _ in range(int(n_newton)):
                with torch.enable_grad():
                    zv = dz.clone().requires_grad_(True)
                    Ez = energy(zv, frac, pair_d, embed_d)
                    grad = torch.autograd.grad(Ez.sum(), zv, create_graph=True)[0]
                    if bool((grad.detach().abs().max() < 1e-9).item()):
                        grad = grad.detach()
                        del Ez, zv  # no Hessian backward to free this graph
                        break
                    hess = torch.zeros(B, D, D, dtype=dtype, device=device)
                    for j in range(D):
                        hess[:, j, :] = torch.autograd.grad(
                            grad[:, j].sum(), zv,
                            retain_graph=(j < D - 1))[0]
                grad, hess = grad.detach(), hess.detach()
                # The layer coordinates are strongly coupled, so a diagonal
                # Newton approximation stalls with sizeable residual forces.
                # Use the tiny full Hessian (D is normally six), replace each
                # eigenvalue by its magnitude to obtain a guaranteed descent
                # metric even at a non-convex trial point, then backtrack.
                hess = 0.5 * hess + 0.5 * hess.transpose(1, 2)
                # Exclude rows already known to be unusable, and isolate a new
                # eigensolver failure to its irreducible row.  This avoids the
                # old whole-chunk exception/retry path while retaining the fast
                # batched solve for the overwhelmingly common healthy case.
                numerical_valid &= torch.isfinite(Ecur)
                active_idx = torch.nonzero(
                    numerical_valid, as_tuple=False).reshape(-1)
                step = torch.zeros_like(grad)
                eig_valid = torch.zeros(B, dtype=torch.bool, device=device)
                if active_idx.numel():
                    active_step, active_valid = _safe_abs_hessian_step(
                        hess.index_select(0, active_idx),
                        grad.index_select(0, active_idx))
                    step.index_copy_(0, active_idx, active_step)
                    eig_valid[active_idx] = active_valid
                numerical_valid &= eig_valid
                step = step.clamp(-float(dz_step_clamp), float(dz_step_clamp))
                accepted = torch.zeros(B, dtype=torch.bool, device=device)
                znew, enew = dz.clone(), Ecur.clone()
                scale = 1.0
                with torch.no_grad():
                    for _ls in range(5):
                        cand = dz + scale * step
                        cand = torch.maximum(
                            torch.minimum(cand, total_cap.unsqueeze(-1)),
                            -total_cap.unsqueeze(-1))
                        Ec = energy(cand, frac, pair_d, embed_d)
                        better = (numerical_valid & (~accepted)
                                  & torch.isfinite(Ec)
                                  & (Ec < Ecur - 1e-14))
                        energy_scale=torch.maximum(torch.ones_like(Ecur),torch.maximum(Ecur.abs(),Ec.abs()))
                        unresolved=(numerical_valid & ~accepted & ~better & torch.isfinite(Ec)
                            & ((Ec-Ecur).abs()<=8*torch.finfo(dtype).eps*energy_scale))
                        if bool(unresolved.any()):
                            with torch.enable_grad():
                                cv=cand.detach().requires_grad_(True)
                                ce=energy(cv,frac,pair_d,embed_d)
                                cg=torch.autograd.grad(ce.sum(),cv)[0].detach()
                            recovered=_roundoff_force_recovery(Ecur,Ec,grad,cg,cand-dz,unresolved)
                            roundoff_recovery_steps += recovered.to(torch.long)
                            better |= recovered
                        if bool(better.any()):
                            znew[better] = cand[better]
                            enew[better] = Ec[better]
                            accepted |= better
                        if bool((accepted | ~numerical_valid).all()):
                            break
                        scale *= 0.5
                if not bool(accepted.any()):
                    break
                dz, Ecur = znew, enew

        # Envelope evaluation on the full graph.
        Ef = energy(dz.detach(), frac, pair_f, embed_f)
        excess = Ef - Eref_f
        area = _common.SURFACE_GEOMETRY[s][path.facet_key][1] * a0 ** 2
        gamma = excess / area * _common.EV_PER_A2_TO_MJ_PER_M2
        numerical_valid &= torch.isfinite(gamma.detach())
        curve.append(gamma)

        if D and relax_normal:
            zp = dz.detach().clone().requires_grad_(True)
            Ep = energy(zp, frac, pair_d, embed_d)
            gp = torch.autograd.grad(Ep.sum(), zp)[0]
            residual = gp.abs().max(dim=1).values / a0.detach()
            numerical_valid &= torch.isfinite(residual)
            force_resid.append(residual)
        else:
            force_resid.append(torch.zeros_like(a0))

    curve_eval = torch.stack(curve, dim=1)
    force_eval = torch.stack(force_resid, dim=1)
    # A failed inner solve must be explicit to the physics guard even when the
    # frozen trial position happens to yield a finite energy and force.  The
    # guard already rejects non-finite/excess residuals, so +inf is the natural
    # per-row diagnostic and cannot be mistaken for a converged GSFE line.
    force_eval = torch.where(
        numerical_valid.unsqueeze(1), force_eval,
        torch.full_like(force_eval, float("inf")))
    requested_idx = torch.searchsorted(eval_fractions.detach(), fractions.detach())
    curve_t = curve_eval[:, requested_idx]
    force_t = force_eval[:, requested_idx]
    # Intrinsic points inserted for exact evaluation belong to the same path.
    # Omitting them could report USFE < ISFE or hide their unconverged force.
    gamma_usf, frac_usf = _quadratic_grid_max(eval_fractions, curve_eval)

    if isf_eval_index is None:
        gamma_isf = torch.full_like(a0, float("nan"))
    else:
        gamma_isf = curve_eval[:, isf_eval_index]

    return {
        "gsfe_fractions": fractions,
        "gsfe_curve": curve_t,
        "gamma_usf": gamma_usf,
        "gamma_isf": gamma_isf,
        "gamma_usf_fraction": frac_usf,
        "gsfe_normal_force_residual": force_t,
        "gsfe_max_normal_force_residual": force_eval.max(dim=1).values,
        "gsfe_numerical_valid": numerical_valid,
        "gsfe_roundoff_recovery_steps": roundoff_recovery_steps,
        "gsfe_period_length": torch.linalg.norm(shift_period) * a0,
        "gsfe_reference_energy_detached": Eref_d,
    }


__all__ = [
    "GSFEPath", "GSFE_PATHS", "canonical_gsfe_fractions",
    "generalized_stacking_fault_line", "_safe_abs_hessian_step",
]
