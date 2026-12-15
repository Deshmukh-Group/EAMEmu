#!/usr/bin/env python3
"""LAMMPS fidelity calculation for one adopted FRANKEN-v3 GSFE curve.

The numerical experiment intentionally mirrors the differentiable emulator:
periodic bulk, a single canonical gamma line, fixed in-plane shift, and atomic
relaxation only normal to the fault.  The periodic cell contains two faults, so
LAMMPS excess energies are divided by twice the in-plane area.

Every curve is checkpointed point-by-point.  A result is accepted only after
the perfect and full-translation endpoints heal, the minimizer force residual
is small, and both halves of the periodic cell contain atoms.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUT = HERE / "emulator_predictions.json"
TEMPLATES = {
    "bcc": HERE / "lammps_bcc_110.in",
    "fcc": HERE / "lammps_fcc_111.in",
    "hcp": HERE / "lammps_hcp_0001.in",
}
TAG = re.compile(r"^GSFE\s+")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def parse_tag(stdout: str) -> dict:
    lines = [line for line in stdout.splitlines() if TAG.match(line)]
    if not lines:
        raise ValueError("LAMMPS output contained no GSFE result line")
    values = {}
    for token in lines[-1].split()[1:]:
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        values[key] = float(value)
    required = {
        "frac", "period", "shift", "nat", "nup", "area", "E0",
        "Erigid", "Erelaxed", "gamma_rigid", "gamma_relaxed",
        "force_residual",
    }
    missing = required - values.keys()
    if missing:
        raise ValueError(f"incomplete GSFE line; missing {sorted(missing)}")
    return values


def refined_max(fracs: list[float], values: list[float]) -> tuple[float, float]:
    """Same detached-index three-point parabola used by the emulator."""
    i = max(range(len(values)), key=values.__getitem__)
    if i == 0 or i == len(values) - 1:
        return values[i], fracs[i]
    ym, y0, yp = values[i - 1], values[i], values[i + 1]
    denom = ym - 2.0 * y0 + yp
    if not math.isfinite(denom) or denom >= -1.0e-14:
        return y0, fracs[i]
    delta = max(-1.0, min(1.0, 0.5 * (ym - yp) / denom))
    yvertex = y0 - 0.25 * (ym - yp) * delta
    return yvertex, fracs[i] + delta * (fracs[1] - fracs[0])


def curve_metrics(reference: list[float], observed: list[float]) -> dict:
    diff = [o - r for r, o in zip(reference, observed)]
    return {
        "signed_error_mJ_m2": diff,
        "mae_mJ_m2": sum(abs(x) for x in diff) / len(diff),
        "rmse_mJ_m2": math.sqrt(sum(x * x for x in diff) / len(diff)),
        "max_abs_error_mJ_m2": max(abs(x) for x in diff),
    }


def run_point(*, lmp: Path, template: Path, potential: Path, metal: str,
              a0: float, ca: float | None, fraction: float,
              work: Path, timeout: int) -> dict:
    key = f"{fraction:.12f}".rstrip("0").rstrip(".") or "0"
    log = work / f"lammps_frac_{key.replace('.', 'p')}.log"
    screen = work / f"screen_frac_{key.replace('.', 'p')}.txt"
    cmd = [
        str(lmp), "-in", str(template), "-log", str(log),
        "-var", "Lat", repr(a0), "-var", "frac", repr(fraction),
        "-var", "elem", metal, "-var", "pot", str(potential),
    ]
    if ca is not None:
        cmd += ["-var", "CA", repr(ca)]
    proc = subprocess.run(
        cmd, cwd=work, capture_output=True, text=True, timeout=timeout)
    screen.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr)
    if proc.returncode:
        raise RuntimeError(
            f"LAMMPS failed for frac={fraction:g}, rc={proc.returncode}; "
            f"see {screen}")
    values = parse_tag(proc.stdout)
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
    args = parser.parse_args()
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
    work = HERE / "work" / slug
    work.mkdir(parents=True, exist_ok=True)
    result_path = HERE / "results" / f"{slug}.json"
    checkpoint_path = work / "checkpoint.json"
    template = TEMPLATES[structure]
    potential = ROOT / pair["potential"]["path"]
    lmp = Path(args.lmp)
    if not lmp.is_file():
        raise SystemExit(f"LAMMPS executable does not exist: {lmp}")
    if sha256(potential) != pair["potential"]["sha256"]:
        raise SystemExit(f"potential hash changed: {potential}")

    identity = {
        "schema": "eam-gsfe-lammps-checkpoint-v1",
        "task_id": task_id,
        "family": family,
        "metal": metal,
        "structure": structure,
        "input_sha256": sha256(INPUT),
        "template_sha256": sha256(template),
        "potential_sha256": sha256(potential),
    }
    checkpoint = {**identity, "points": {}}
    if checkpoint_path.exists():
        old = json.loads(checkpoint_path.read_text())
        mismatch = [k for k, v in identity.items() if old.get(k) != v]
        if mismatch:
            raise SystemExit(
                f"refusing stale checkpoint {checkpoint_path}; identity changed: "
                + ", ".join(mismatch))
        checkpoint = old

    fractions = [float(x) for x in pair["emulator"]["fractions_of_period"]]
    requested = list(fractions)
    if not math.isclose(requested[-1], 1.0, abs_tol=1e-14):
        requested.append(1.0)
    a0 = float(pair["equilibrium"]["a0_A"])
    ca = pair["equilibrium"]["c_over_a"]

    print(f"GSFE-LAMMPS {slug} {structure} a0={a0:.9g} ca={ca}", flush=True)
    for i, fraction in enumerate(requested, 1):
        key = f"{fraction:.17g}"
        if key not in checkpoint["points"]:
            point = run_point(
                lmp=lmp, template=template, potential=potential, metal=metal,
                a0=a0, ca=ca, fraction=fraction, work=work,
                timeout=args.timeout)
            checkpoint["points"][key] = point
            checkpoint["updated_utc"] = datetime.now(timezone.utc).isoformat()
            atomic_json(checkpoint_path, checkpoint)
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
    usf_rigid, usf_rigid_fraction = refined_max(fractions, rigid)
    usf_relaxed, usf_relaxed_fraction = refined_max(fractions, relaxed)
    intrinsic = pair["path"]["intrinsic_fraction"]
    isf_rigid = rigid[-1] if intrinsic is not None else None
    isf_relaxed = relaxed[-1] if intrinsic is not None else None

    all_points = list(checkpoint["points"].values())
    finite = all(math.isfinite(p[k]) for p in all_points for k in (
        "gamma_rigid", "gamma_relaxed", "force_residual"))
    min_upper_fraction = min(p["nup"] / p["nat"] for p in all_points)
    max_upper_fraction = max(p["nup"] / p["nat"] for p in all_points)
    max_force = max(p["force_residual"] for p in all_points)
    gates = {
        "finite": finite,
        "zero_rigid_abs_lt_2_mJ_m2": abs(rigid[0]) < 2.0,
        "zero_relaxed_abs_lt_2_mJ_m2": abs(relaxed[0]) < 2.0,
        "full_period_rigid_abs_lt_5_mJ_m2": abs(closure["gamma_rigid"]) < 5.0,
        "full_period_relaxed_abs_lt_5_mJ_m2": abs(closure["gamma_relaxed"]) < 5.0,
        "normal_force_residual_lt_1e-4_eV_A": max_force < 1.0e-4,
        "upper_group_fraction_between_0p35_0p65": (
            min_upper_fraction > 0.35 and max_upper_fraction < 0.65),
    }

    emu_rigid = [float(x) for x in pair["emulator"]["gamma_rigid_mJ_m2"]]
    emu_relaxed = [float(x) for x in pair["emulator"]["gamma_relaxed_mJ_m2"]]
    result = {
        "schema": "eam-gsfe-fidelity-pair-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "task_id": task_id,
        "family": family,
        "metal": metal,
        "structure": structure,
        "path": pair["path"],
        "equilibrium": pair["equilibrium"],
        "method": {
            "cell": "fully periodic; two separated faults; no free surfaces",
            "relaxation": "all atoms normal-only; in-plane shift fixed",
            "energy_normalization": "(E_fault-E_perfect)/(2*lx*ly)",
            "lammps_executable": str(lmp),
            "template": str(template.relative_to(ROOT)),
            "template_sha256": sha256(template),
            "potential": pair["potential"],
            "input_sha256": sha256(INPUT),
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
            "raw_points": points,
            "closure_point": closure,
        },
        "emulator": pair["emulator"],
        "fidelity": {
            "rigid_curve": curve_metrics(emu_rigid, rigid),
            "relaxed_curve": curve_metrics(emu_relaxed, relaxed),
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
    atomic_json(result_path, result)
    print(f"wrote {result_path}", flush=True)
    if not result["all_geometry_gates_pass"]:
        print("FAILED GEOMETRY GATES: " + ", ".join(
            k for k, passed in gates.items() if not passed), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
