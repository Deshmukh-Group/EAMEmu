#!/usr/bin/env python3
"""Exact-cell LAMMPS GSFE fidelity runner for one FRANKEN-v3 potential."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import periodic_cells as CELLS
import run_lammps_gsfe as BASE


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUT = HERE / "emulator_predictions.json"
TEMPLATE = HERE / "lammps_exact_single_fault.in"
BUILDER = HERE / "periodic_cells.py"


def run_point(*, lmp: Path, potential: Path, metal: str, fraction: float,
              period: float, slip_axis: str, data_path: Path, work: Path,
              timeout: int) -> dict:
    key = f"{fraction:.12f}".rstrip("0").rstrip(".") or "0"
    log = work / f"lammps_frac_{key.replace('.', 'p')}.log"
    screen = work / f"screen_frac_{key.replace('.', 'p')}.txt"
    dxhat, dyhat = ((1.0, 0.0) if slip_axis == "x" else (0.0, 1.0))
    cmd = [
        str(lmp), "-in", str(TEMPLATE), "-log", str(log),
        "-var", "data", str(data_path), "-var", "pot", str(potential),
        "-var", "elem", metal, "-var", "frac", repr(fraction),
        "-var", "period", repr(period), "-var", "dxhat", repr(dxhat),
        "-var", "dyhat", repr(dyhat),
    ]
    proc = subprocess.run(
        cmd, cwd=work, capture_output=True, text=True, timeout=timeout)
    screen.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr)
    if proc.returncode:
        raise RuntimeError(
            f"LAMMPS failed for frac={fraction:g}, rc={proc.returncode}; "
            f"see {screen}")
    values = BASE.parse_tag(proc.stdout)
    values["fraction_requested"] = fraction
    values["lammps_log"] = str(log.relative_to(HERE))
    values["screen_log"] = str(screen.relative_to(HERE))
    return values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, default=None)
    parser.add_argument("--lmp", default=os.environ.get(
        "LMP", "/home/parva1510/mylammps/build/lmp"))
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument(
        "--work-tag", default="work_single_n12",
        help="checkpoint directory basename (use a fresh tag after method changes)")
    args = parser.parse_args()
    if (Path(args.work_tag).name != args.work_tag
            or args.work_tag in {"", ".", ".."}):
        parser.error("--work-tag must be a non-empty directory basename")
    task_id = args.task_id
    if task_id is None:
        value = os.environ.get("SLURM_ARRAY_TASK_ID")
        if value is None:
            parser.error("--task-id or SLURM_ARRAY_TASK_ID is required")
        task_id = int(value)

    payload = json.loads(INPUT.read_text())
    try:
        pair = next(p for p in payload["pairs"] if p["task_id"] == task_id)
    except StopIteration:
        raise SystemExit(f"no task_id={task_id} in {INPUT}")
    family, metal, structure = (
        pair["family"], pair["metal"], pair["structure"])
    slug = f"{task_id:02d}_{family}_{metal}"
    # Keep the converged-relaxation campaign separate from the earlier
    # three-layer canary checkpoints.  A checkpoint is deliberately
    # immutable, so reusing the old directory would (correctly) refuse the
    # changed emulator input rather than silently mixing the two campaigns.
    work = HERE / args.work_tag / slug
    work.mkdir(parents=True, exist_ok=True)
    result_path = HERE / "results_exact" / f"{slug}.json"
    checkpoint_path = work / "checkpoint.json"
    potential = ROOT / pair["potential"]["path"]
    lmp = Path(args.lmp)
    if not lmp.is_file():
        raise SystemExit(f"LAMMPS executable does not exist: {lmp}")
    if BASE.sha256(potential) != pair["potential"]["sha256"]:
        raise SystemExit(f"potential hash changed: {potential}")

    a0 = float(pair["equilibrium"]["a0_A"])
    ca = pair["equilibrium"]["c_over_a"]
    data_path = work / "perfect_periodic.data"
    cell = CELLS.write_lammps_data(data_path, structure, a0, ca)
    expected_period = math.sqrt(3.0) * a0 / 2.0 if structure == "bcc" else (
        math.sqrt(6.0) * a0 / 2.0 if structure == "fcc" else
        math.sqrt(3.0) * a0)
    if not math.isclose(cell["period_A"], expected_period, rel_tol=2e-14):
        raise SystemExit("cell builder returned the wrong slip period")

    identity = {
        "schema": "eam-gsfe-lammps-single-fault-checkpoint-v3",
        "task_id": task_id,
        "family": family,
        "metal": metal,
        "structure": structure,
        "input_sha256": BASE.sha256(INPUT),
        "template_sha256": BASE.sha256(TEMPLATE),
        "builder_sha256": BASE.sha256(BUILDER),
        "cell_data_sha256": BASE.sha256(data_path),
        "potential_sha256": BASE.sha256(potential),
    }
    checkpoint = {**identity, "cell": cell, "points": {}}
    if checkpoint_path.exists():
        old = json.loads(checkpoint_path.read_text())
        mismatch = [k for k, value in identity.items() if old.get(k) != value]
        if mismatch:
            raise SystemExit(
                f"refusing stale checkpoint {checkpoint_path}; identity changed: "
                + ", ".join(mismatch))
        checkpoint = old

    fractions = [float(x) for x in pair["emulator"]["fractions_of_period"]]
    requested = list(fractions)
    if not math.isclose(requested[-1], 1.0, abs_tol=1e-14):
        requested.append(1.0)
    slip_axis = "y" if structure == "hcp" else "x"
    print(
        f"GSFE-LAMMPS-EXACT {slug} {structure} a0={a0:.9g} ca={ca} "
        f"nat={cell['n_atoms']}", flush=True)
    for i, fraction in enumerate(requested, 1):
        key = f"{fraction:.17g}"
        if key not in checkpoint["points"]:
            point = run_point(
                lmp=lmp, potential=potential, metal=metal, fraction=fraction,
                period=cell["period_A"], slip_axis=slip_axis,
                data_path=data_path, work=work, timeout=args.timeout)
            checkpoint["points"][key] = point
            checkpoint["updated_utc"] = datetime.now(timezone.utc).isoformat()
            BASE.atomic_json(checkpoint_path, checkpoint)
        point = checkpoint["points"][key]
        print(
            f"  [{i:02d}/{len(requested)}] f={fraction:.9g} "
            f"rigid={point['gamma_rigid']:.4f} "
            f"relaxed={point['gamma_relaxed']:.4f} "
            f"fz={point['force_residual']:.3e}", flush=True)

    points = [checkpoint["points"][f"{f:.17g}"] for f in fractions]
    closure = checkpoint["points"][f"{1.0:.17g}"]
    rigid = [p["gamma_rigid"] for p in points]
    relaxed = [p["gamma_relaxed"] for p in points]
    usf_rigid, usf_rigid_fraction = BASE.refined_max(fractions, rigid)
    usf_relaxed, usf_relaxed_fraction = BASE.refined_max(fractions, relaxed)
    intrinsic = pair["path"]["intrinsic_fraction"]
    isf_rigid = rigid[-1] if intrinsic is not None else None
    isf_relaxed = relaxed[-1] if intrinsic is not None else None

    all_points = list(checkpoint["points"].values())
    finite = all(math.isfinite(p[k]) for p in all_points for k in (
        "gamma_rigid", "gamma_relaxed", "force_residual"))
    upper_fractions = [p["nup"] / p["nat"] for p in all_points]
    max_force = max(p["force_residual"] for p in all_points)
    gates = {
        "finite": finite,
        "zero_rigid_abs_lt_2_mJ_m2": abs(rigid[0]) < 2.0,
        "zero_relaxed_abs_lt_2_mJ_m2": abs(relaxed[0]) < 2.0,
        "full_period_rigid_abs_lt_5_mJ_m2": abs(closure["gamma_rigid"]) < 5.0,
        "full_period_relaxed_abs_lt_5_mJ_m2": abs(closure["gamma_relaxed"]) < 5.0,
        "normal_force_residual_lt_1e-6_eV_A": max_force < 1.0e-6,
        "upper_group_is_exactly_half": all(
            abs(value - 0.5) < 1e-12 for value in upper_fractions),
    }
    emu_rigid = [float(x) for x in pair["emulator"]["gamma_rigid_mJ_m2"]]
    emu_relaxed = [float(x) for x in pair["emulator"]["gamma_relaxed_mJ_m2"]]
    result = {
        "schema": "eam-gsfe-fidelity-pair-v3-single-fault-periodic",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "task_id": task_id, "family": family, "metal": metal,
        "structure": structure, "path": pair["path"],
        "equilibrium": pair["equilibrium"],
        "method": {
            "cell": "explicit commensurate orthogonal lattice-translation cell",
            "cell_metadata": cell,
            "cuts": "z=Lz/2 is halfway between atomic layers",
            "faults": (
                "one mid-plane bulk fault; matching xz/yz cell tilt heals the "
                "periodic z boundary; no free surfaces"),
            "relaxation": (
                "all atoms normal-only; in-plane shift fixed; six consecutive "
                "CG minimize passes protect against an alpha-zero early stop"),
            "energy_normalization": "(E_fault-E_perfect)/(lx*ly)",
            "lammps_executable": str(lmp),
            "template": str(TEMPLATE.relative_to(ROOT)),
            "template_sha256": BASE.sha256(TEMPLATE),
            "builder_sha256": BASE.sha256(BUILDER),
            "cell_data_sha256": BASE.sha256(data_path),
            "potential": pair["potential"],
            "input_sha256": BASE.sha256(INPUT),
        },
        "lammps": {
            "fractions_of_period": fractions,
            "gamma_rigid_mJ_m2": rigid,
            "gamma_relaxed_mJ_m2": relaxed,
            "gamma_usf_rigid_mJ_m2": usf_rigid,
            "gamma_usf_relaxed_mJ_m2": usf_relaxed,
            "gamma_usf_rigid_fraction_of_period": usf_rigid_fraction,
            "gamma_usf_relaxed_fraction_of_period": usf_relaxed_fraction,
            "gamma_isf_rigid_mJ_m2": isf_rigid,
            "gamma_isf_relaxed_mJ_m2": isf_relaxed,
            "full_period_closure_rigid_mJ_m2": closure["gamma_rigid"],
            "full_period_closure_relaxed_mJ_m2": closure["gamma_relaxed"],
            "max_normal_force_residual_eV_A": max_force,
            "raw_points": points, "closure_point": closure,
        },
        "emulator": pair["emulator"],
        "literature_targets": pair.get("literature_targets", []),
        "fidelity": {
            "rigid_curve": BASE.curve_metrics(emu_rigid, rigid),
            "relaxed_curve": BASE.curve_metrics(emu_relaxed, relaxed),
            "gamma_usf_relaxed_error_mJ_m2": (
                usf_relaxed - pair["emulator"]["gamma_usf_relaxed_mJ_m2"]),
            "gamma_isf_relaxed_error_mJ_m2": (
                None if isf_relaxed is None else
                isf_relaxed - pair["emulator"]["gamma_isf_relaxed_mJ_m2"]),
        },
        "geometry_gates": gates,
        "all_geometry_gates_pass": all(gates.values()),
        "original_nine_property_validation": pair[
            "original_nine_property_validation"],
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    BASE.atomic_json(result_path, result)
    print(f"wrote {result_path}", flush=True)
    if not result["all_geometry_gates_pass"]:
        print("FAILED GEOMETRY GATES: " + ", ".join(
            key for key, passed in gates.items() if not passed), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
