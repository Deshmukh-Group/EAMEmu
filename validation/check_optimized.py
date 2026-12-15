"""Check shipped potentials and compare bulk equilibrium with LAMMPS."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PARAMETER_DIRS = (ROOT / "parameters",)


def release_parameters():
    cases = {}
    for folder in PARAMETER_DIRS:
        for path in sorted(folder.glob("cdhm_*.params.json")):
            params = json.loads(path.read_text())
            case = f"{params['family']}_{params['metal']}"
            if case in cases:
                raise ValueError(f"Duplicate optimized parameter metadata for {case}")
            cases[case] = path
    return cases


def check_setfl(path):
    metadata = json.loads(path.read_text())
    table = path.parent.parent / metadata["setfl"]
    actual = hashlib.md5(table.read_bytes()).hexdigest()
    if actual != metadata["setfl_md5"]:
        raise ValueError(f"{table}: checksum differs from the release record")
    return metadata, table


def compare_bulk(case, params, table, lmp, out):
    # Use the exact-release model, including the full Zhou and split density variants.
    sys.path.insert(0, str(ROOT / "tools"))
    import torch
    from write_setfl import ETS

    torch.set_num_threads(1)
    vector = torch.tensor([params["parameters"][name] for name in params["param_order"]],
                          dtype=torch.float64)
    bundle = ETS.prepare(params["family"], params["metal"], vector)
    a0 = float(bundle.a0.detach().item())
    energy = float(bundle.E_bulk.detach().item())
    deck = ROOT / "validation" / "decks" / "optimized" / case / "bulk" / "equil.in"
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(table, out / "POT.eam.alloy")
    variables = {
        "ainit": a0, "pot": "POT.eam.alloy", "elem": params["metal"],
        "lat": params["structure"], "ofile": "cohesive.dat",
    }
    command = [lmp, "-in", str(deck), "-log", "log.lammps"]
    for name, value in variables.items():
        command.extend(("-var", name, str(value)))
    with (out / "screen.txt").open("w") as screen:
        run = subprocess.run(command, cwd=out, stdout=screen, stderr=subprocess.STDOUT, timeout=1800)
    if run.returncode:
        raise RuntimeError(f"LAMMPS exited with {run.returncode}; see {out / 'screen.txt'}")
    lines = (out / "cohesive.dat").read_text().splitlines()
    fields = dict(word.split("=", 1) for word in lines[-1].split()[1:])
    reference = json.loads((ROOT / "reference" / "optimized" / "by_set" / f"{case}.json").read_text())
    result = {
        "set": case, "structure": params["structure"],
        "emulator_table_reference": {"a0_A": a0, "E_coh_eV_per_atom": energy},
        "lammps_relaxed_cell": {"a0_A": float(fields["a0"]), "E_coh_eV_per_atom": float(fields["ecoh"])},
    }
    if params["structure"] == "hcp":
        result["note"] = "The emulator table reference uses ideal c/a. LAMMPS relaxes c/a."
    for method in ("emulator_table_reference", "lammps_relaxed_cell"):
        if not all(math.isfinite(value) for value in result[method].values()):
            raise ValueError(f"{case}: non-finite bulk result")
    # Compare LAMMPS to the archived LAMMPS result from the same potential.
    historical = reference.get("bulk", {}).get("lammps", {})
    if "a0" in historical and "E_coh" in historical:
        a_diff = abs(historical["a0"] - result["lammps_relaxed_cell"]["a0_A"])
        e_diff = abs(historical["E_coh"] - result["lammps_relaxed_cell"]["E_coh_eV_per_atom"])
        result["difference_from_archived_lammps"] = {"a0_A": a_diff, "E_coh_eV_per_atom": e_diff}
    (out / "bulk.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parameters = release_parameters()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", choices=sorted(parameters),
                        help="run a bulk comparison for this optimized set")
    parser.add_argument("--lmp", default=os.environ.get("LMP"),
                        help="LAMMPS executable (default: LMP, lmp, or lmp_mpi)")
    parser.add_argument("--out", type=Path, help="new output directory for the bulk run")
    args = parser.parse_args()
    if args.case is None:
        if len(parameters) != 19:
            parser.error(f"expected 19 release parameter files; found {len(parameters)}")
        for path in parameters.values():
            check_setfl(path)
        print("Verified checksums for all 19 optimized potentials.")
        return
    executable = args.lmp or shutil.which("lmp") or shutil.which("lmp_mpi")
    if not executable or not shutil.which(executable):
        parser.error("could not find LAMMPS; pass --lmp with a LAMMPS executable")
    params, table = check_setfl(parameters[args.case])
    result = compare_bulk(args.case, params, table, str(Path(shutil.which(executable)).resolve()),
                          args.out or ROOT / "runs" / args.case)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
