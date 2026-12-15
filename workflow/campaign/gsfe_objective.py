"""Family adapter for the shared explicit GSFE property.

This module contains no lattice geometry and no target data.  It only converts
the three family-specific factored EAM closures to the single shared API and
names the scalar predictions consumed by the campaign driver.  The driver uses
the predictions in a differentiable sigma-band hinge during Sobol and Adam and
applies the same evidence-aware band as a final hard physics guard.
"""
from __future__ import annotations

import os
from typing import Dict, Iterable, Optional

import torch

import eam_common as _COMMON


DEFAULT_GUARD_SIGMA = 3.0
NORMAL_FORCE_TOL_EV_A = 1.0e-6
INVALID_GUARD_PENALTY = 1.0e6


def relaxation_settings() -> tuple[int, int]:
    """Return (layers per side, Newton iterations), defaulting to fidelity."""
    raw = os.environ.get("EAM_GSFE_NEWTON", "12,10")
    try:
        layers, steps = (int(x.strip()) for x in raw.split(",", 1))
    except Exception as exc:  # pragma: no cover - defensive environment gate
        raise ValueError("EAM_GSFE_NEWTON must be 'layers,steps'") from exc
    if layers < 1 or steps < 1:
        raise ValueError("EAM_GSFE_NEWTON values must be positive")
    return layers, steps


def _closure_factory(inst, family: str, v: torch.Tensor):
    if family == "Zhou":
        p = inst._unpack(v)
        constants = inst.derived_F_constants(p)
        return lambda detach: inst._pair_terms(p, constants, detach=detach)
    if family == "ZFS":
        p = inst._unpack(v)
        return lambda detach: inst._pair_terms(p, detach=detach)
    if family == "DawBaskes":
        return lambda detach: inst._pair_terms(v, detach=detach)
    raise ValueError(family)


def explicit_gsfe_call(
    inst,
    family: str,
    v: torch.Tensor,
    structure: str,
    forward_out: Dict[str, torch.Tensor],
    *,
    n_points: int = 17,
    rmax_over_a: float = 4.0,
    relax_normal: bool = True,
    n_relax_layers: Optional[int] = None,
    n_newton: Optional[int] = None,
    full_period: bool = False,
) -> Dict[str, torch.Tensor]:
    """Return target-ready explicit USFE/ISFE scalars plus diagnostics.

    FCC/HCP normally end at the intrinsic fault (one third of a translation);
    BCC already spans a full period. `full_period=True` is for closure/shape
    diagnostics: its FCC/HCP global maximum is NOT the leading-partial USFE.
    The kernel evaluates an omitted intrinsic-fault point exactly.
    """
    default_layers, default_steps = relaxation_settings()
    layers = default_layers if n_relax_layers is None else int(n_relax_layers)
    steps = default_steps if n_newton is None else int(n_newton)
    if layers < 1 or steps < 1:
        raise ValueError("GSFE relaxation layers and Newton steps must be positive")
    a0 = forward_out.get("a_basal", forward_out["lattice_constant"])
    ca = forward_out.get("c_over_a")
    if family == "Zhou":
        cutoff = inst._cutoff_per_bird(inst._unpack(v))
    elif family == "ZFS":
        cutoff = inst._unpack(v)["r0_cut"]
    else:
        cutoff = None
    raw = _COMMON.generalized_stacking_fault_line(
        _closure_factory(inst, family, v), a0, structure,
        c_over_a=ca, n_points=n_points, rmax_over_a=rmax_over_a,
        relax_normal=relax_normal, n_relax_layers=layers,
        n_newton=steps, radial_cutoff=cutoff, full_period=full_period)
    return {
        "gamma_usf_explicit": raw["gamma_usf"],
        "gamma_isf_explicit": raw["gamma_isf"],
        "gamma_usf_fraction_explicit": raw["gamma_usf_fraction"],
        "gsfe_normal_force_residual": raw["gsfe_max_normal_force_residual"],
        "gsfe_numerical_valid": raw.get(
            "gsfe_numerical_valid",
            torch.ones_like(raw["gamma_usf"], dtype=torch.bool)),
        "gsfe_curve": raw["gsfe_curve"],
        "gsfe_fractions": raw["gsfe_fractions"],
    }


def safe_explicit_gsfe_call(inst, family, v, structure, forward_out, **kwargs):
    """Isolate numerical RuntimeErrors to a row, never drop an active term.

    OOM propagates to whole-forward batch-size recovery in the driver. API/
    programming errors (e.g. ValueError) propagate rather than being hidden.
    """
    try:
        out = explicit_gsfe_call(inst, family, v, structure, forward_out, **kwargs)
        out["gsfe_exception"] = torch.zeros(v.shape[0], dtype=torch.bool, device=v.device)
        return out
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            raise
    # Outside the handler: release traceback-held graphs before recursion.
    n = v.shape[0]
    if n == 1:
        q = kwargs.get("n_points", 17)
        nan = torch.full_like(v[:, 0], float("nan"))
        return {
            "gamma_usf_explicit": nan.clone(), "gamma_isf_explicit": nan.clone(),
            "gamma_usf_fraction_explicit": nan.clone(),
            "gsfe_normal_force_residual": torch.full_like(nan, float("inf")),
            "gsfe_numerical_valid": torch.zeros_like(nan, dtype=torch.bool),
            "gsfe_exception": torch.ones_like(nan, dtype=torch.bool),
            "gsfe_curve": nan[:, None].expand(1, q).clone(),
            "gsfe_fractions": _COMMON.canonical_gsfe_fractions(
                structure, q, full_period=kwargs.get("full_period", False),
                dtype=v.dtype, device=v.device),
        }
    mid = n // 2
    parts = []
    for start, stop in ((0, mid), (mid, n)):
        sliced = {k: (x[start:stop] if torch.is_tensor(x) and x.ndim > 0
                      and x.shape[0] == n else x) for k, x in forward_out.items()}
        parts.append(safe_explicit_gsfe_call(
            inst, family, v[start:stop], structure, sliced, **kwargs))
    return {k: (parts[0][k] if k == "gsfe_fractions" else
                torch.cat([p[k] for p in parts], dim=0)) for k in parts[0]}


def numerical_mask(predictions, targets=()):
    return _COMMON.gsfe_numerical_mask(
        predictions["gsfe_curve"], predictions["gsfe_normal_force_residual"],
        predictions.get("gsfe_numerical_valid"),
        values=[predictions[t.prediction_key] for t in targets],
        force_tol=NORMAL_FORCE_TOL_EV_A)


def sigma_band_guard(
    predictions: Dict[str, torch.Tensor],
    targets: Iterable[object],
    *,
    max_sigma: float = DEFAULT_GUARD_SIGMA,
    force_tol: float = NORMAL_FORCE_TOL_EV_A,
) -> Dict[str, object]:
    """Return one differentiable evidence-band physics guard per bird.

    The loss is zero anywhere inside the allowed sigma band and rises as the
    squared distance beyond it.  Thus uncertain DFT values are not treated as
    exact fit points.  A non-finite curve or target prediction, or a normal
    relaxation residual above ``force_tol``, receives one fixed detached
    penalty.  ``guard_valid`` is the corresponding hard predicate for final
    post-optimization ranking.
    """
    if not (max_sigma > 0.0) or not (force_tol > 0.0):
        raise ValueError("GSFE max_sigma and force_tol must be positive")
    targets = list(targets)
    curve = predictions["gsfe_curve"]
    force = predictions["gsfe_normal_force_residual"]
    if curve.dim() != 2 or force.dim() != 1 or curve.shape[0] != force.shape[0]:
        raise ValueError("GSFE curve/force diagnostics have inconsistent batch shapes")

    batch = curve.shape[0]
    numerical = _COMMON.gsfe_numerical_mask(
        curve, force, predictions.get("gsfe_numerical_valid"),
        values=[predictions[t.prediction_key] for t in targets], force_tol=force_tol)
    hinge_loss = torch.zeros(batch, dtype=curve.dtype, device=curve.device)
    within = torch.ones(batch, dtype=torch.bool, device=curve.device)
    residuals: Dict[str, torch.Tensor] = {}
    for target in targets:
        pred = predictions[target.prediction_key]
        finite = torch.isfinite(pred.detach())
        numerical &= finite
        safe = torch.where(finite, pred, torch.full_like(pred, float(target.value)))
        z = (safe - float(target.value)) / float(target.sigma_abs)
        residuals[target.name] = z
        outside = torch.relu(z.abs() - float(max_sigma))
        hinge_loss = hinge_loss + outside * outside
        within &= finite & (z.detach().abs() <= float(max_sigma))

    loss = torch.where(
        numerical,
        hinge_loss,
        torch.full_like(hinge_loss, float(INVALID_GUARD_PENALTY)),
    )
    return {
        "loss": loss,
        "numerical_valid": numerical,
        "guard_valid": numerical & within,
        "residual_sigma": residuals,
    }


__all__ = [
    "DEFAULT_GUARD_SIGMA", "NORMAL_FORCE_TOL_EV_A",
    "INVALID_GUARD_PENALTY", "relaxation_settings",
    "explicit_gsfe_call", "sigma_band_guard",
    "safe_explicit_gsfe_call", "numerical_mask",
]
