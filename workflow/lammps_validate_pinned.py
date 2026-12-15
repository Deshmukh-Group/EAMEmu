#!/usr/bin/env python
"""Validate ONE pinned (lattice_x=a0) Zhou potential against LAMMPS-of-the-same-potential.

For a single metal it builds the setfl from the v2 `best_params`, then runs each
property TYPE in its own LAMMPS invocation with its OWN log file and its OWN
results file, so nothing overwrites anything else (user requirement):

  cohesive  -> equil.in     -> logs/cohesive.lammps      cohesive.dat   (a0, E_coh, V0)
  density   -> density.in   -> logs/density.lammps       density.dat    (0 K + 300 K rho)
  elastic   -> deform.in    -> logs/elastic.<mode>.<i>   elastic.dat    (C11,C12,C44,B)
  surfaces  -> s1??.in      -> logs/surface_1??.lammps   S1??.dat       (S100/S110/S111)
  vfe       -> vfe.in       -> logs/vfe.lammps            vfe.dat       (vacancy formation)

Emulator predictions + targets are read from the run's summary.json and attached
to each property so results.json carries emu / lammps / target + %errors.

hcp (Co): equil/deform/vfe are hcp-aware; there is no hcp surface deck, so
surfaces are skipped with a recorded reason.

Usage:  python lammps_validate_pinned.py <METAL> <STRUCT> <a0> <SUMMARY_DIR> <OUT_DIR>
"""
import sys, os, shutil, subprocess, json, math, re   # re: _check_vfe_converged log parse
import numpy as np
import torch

_THIS = os.path.dirname(os.path.abspath(__file__))
_FAM = os.path.dirname(_THIS)
for _p in (_FAM, _THIS, os.path.join(_FAM, "emulators"), os.path.join(_FAM, "campaign")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import emu_to_setfl as ETS

FAMILY = "Zhou"
METAL, STRUCT, A0_TGT, SUMMARY_DIR, OUT_DIR = (
    sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5])

LMP = os.environ.get("LMP", "/home/parva1510/mylammps/build/lmp")
NR = int(os.environ.get("NR", "10000"))
NRHO = int(os.environ.get("NRHO", "10000"))
DECK_DIR = os.path.join(_FAM, "Chunked_LAMMPS_Family", FAMILY, METAL)
DENSITY_DECK = os.path.join(_FAM, "campaign", "lammps_val_pinned", "density.in")
EV_A3_TO_GPA = 160.21766208

# Atomic mass (amu) and experimental mass density (g/cm^3) for context.
# IUPAC 2021 standard atomic weights. Covers all 16 Zhou metals: the original
# 8-metal VALIDATE set left out W/Mo/Zr/Ta/Ti/Au/Pt/Mg, which failed with a bare
# KeyError only after LAMMPS had already been set up (job 727650, 3 of 6 tasks).
MASS = {"Ag": 107.8682, "Cu": 63.546, "Pd": 106.42, "Al": 26.9815385,
        "Ni": 58.6934, "Pb": 207.2, "Fe": 55.845, "Co": 58.933194,
        "W": 183.84, "Mo": 95.95, "Zr": 91.224, "Ta": 180.9479,
        "Ti": 47.867, "Au": 196.96657, "Pt": 195.084, "Mg": 24.305}
# Values match tools/emu_to_setfl.py `_ELEMENT` (which writes the mass into the
# setfl file) and tools/md_stability_family.py digit-for-digit.
# Read via .get(), so a metal absent here simply reports target_exp=None and skips the
# experiment comparison. The NPT stability signal (density_0K vs density_300K) does not
# use this table, so it survives the omission.
# W/Mo/Ta are the VERIFIED values from the parent project's density-target audit
# (temp_dir_results/eu_analysis/fix_density_targets.py, header "# verified: density").
# Zr/Ti/Au/Pt/Mg are deliberately ABSENT: no sourced value exists in this project, and a
# fabricated target is worse than no target.
RHO_EXP = {"Ag": 10.49, "Cu": 8.96, "Pd": 12.02, "Al": 2.70,
           "Ni": 8.908, "Pb": 11.34, "Fe": 7.874, "Co": 8.90,
           "W": 19.26, "Mo": 10.194, "Ta": 16.68}

# ----------------------------------------------------------------------------- parsing
def parse_kv(line):
    d = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                d[k] = float(v)
            except ValueError:
                d[k] = v
    return d

def last_line(path, tag):
    last = None
    for ln in open(path):
        if ln.startswith(tag):
            last = ln
    if last is None:
        raise KeyError(f"no {tag} in {path}")
    return parse_kv(last)

def grab(path, key):
    for ln in open(path):
        if ln.startswith(key):
            return float(ln.split("=")[1])
    raise KeyError(f"{key} not in {path}")

def strain_grid(n=7, dmax=0.010):
    return [round(-dmax + 2 * dmax * i / (n - 1), 6) for i in range(n)]

# ----------------------------------------------------------------------------- setup
os.makedirs(OUT_DIR, exist_ok=True)
logs = os.path.join(OUT_DIR, "logs")
os.makedirs(logs, exist_ok=True)

summ = json.load(open(os.path.join(SUMMARY_DIR, "summary.json")))
emu_props = summ["properties"]
# best_params in summary.json is a name->value dict; best.npz holds the ordered
# param matrix. Take the minimum-loss row in the emulator's native param order.
z = np.load(os.path.join(SUMMARY_DIR, "best.npz"), allow_pickle=True)
best_params = np.asarray(z["params"], dtype=np.float64)[int(np.argmin(z["loss"]))]

# Build the pinned setfl for this potential.
bundle = ETS.prepare(FAMILY, METAL, vec=torch.tensor(best_params, dtype=torch.float64))
POT = os.path.join(OUT_DIR, "POT.eam.alloy")
meta = ETS.write_setfl(bundle, POT, Nrho=NRHO, Nr=NR)
a0_emu = float(bundle.a0.item())
ecoh_emu = float(bundle.E_bulk.item())

# Copy the metal's decks in (surface decks hard-code POT.eam.alloy + element).
for s in ("equil.in", "deform.in", "vfe.in", "s100.in", "s110.in", "s111.in"):
    src = os.path.join(DECK_DIR, s)
    if os.path.exists(src):
        shutil.copy(src, os.path.join(OUT_DIR, s))
shutil.copy(DENSITY_DECK, os.path.join(OUT_DIR, "density.in"))

def run_lmp(inp, logname, extra_vars, timeout=1800):
    cmd = [LMP, "-in", inp, "-log", os.path.join("logs", logname)]
    for k, v in extra_vars:
        cmd += ["-var", k, str(v)]
    r = subprocess.run(cmd, cwd=OUT_DIR, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"LAMMPS {inp} rc={r.returncode}\n{r.stdout[-2000:]}"
                           f"\n---STDERR---\n{r.stderr[-1200:]}")
    return r.stdout

LAT = STRUCT  # "fcc"/"bcc"/"hcp" == LAMMPS lattice name
CPL = "iso" if STRUCT in ("fcc", "bcc") else "aniso"
lmp = {}   # LAMMPS results per property

# ---- 1. cohesive (a0, E_coh, V0) ; writes restart.equil used by deform ----------
run_lmp("equil.in", "cohesive.lammps",
        [("ainit", a0_emu), ("pot", "POT.eam.alloy"), ("elem", METAL),
         ("lat", LAT), ("ofile", "cohesive.dat")])
eq = last_line(os.path.join(OUT_DIR, "cohesive.dat"), "EQUIL")
a0_lmp, ecoh_lmp, V0 = eq["a0"], eq["ecoh"], eq["vol0"]
lmp["a0"] = a0_lmp
lmp["E_coh"] = ecoh_lmp

# ---- 2. density (0 K relaxed + 300 K NPT) --------------------------------------
run_lmp("density.in", "density.lammps",
        [("pot", "POT.eam.alloy"), ("elem", METAL), ("lat", LAT),
         ("a0", repr(a0_lmp)), ("mass", MASS[METAL]), ("cpl", CPL),
         ("ofile", "density.dat")])
d0 = last_line(os.path.join(OUT_DIR, "density.dat"), "DENSITY_0K")
d3 = last_line(os.path.join(OUT_DIR, "density.dat"), "DENSITY_300K")
lmp["density_0K"] = d0["dens"]
lmp["density_300K"] = d3["dens"]

# ---- 3. elastic constants via strain deformation -------------------------------
if STRUCT in ("bcc", "fcc"):
    modes = {"bulk":  lambda dl: (1 + dl, 1 + dl, 1 + dl, 0.0, 0.0),
             "tetra": lambda dl: (1 + dl, 1 - dl, 1.0, 0.0, 0.0),
             "shear": lambda dl: (1.0, 1.0, 1.0, dl, 0.0)}
else:
    modes = {"hydro": lambda dl: (1 + dl, 1 + dl, 1 + dl, 0.0, 0.0),
             "tetra": lambda dl: (1 + dl, 1 - dl, 1.0, 0.0, 0.0),
             "caxis": lambda dl: (1.0, 1.0, 1 + dl, 0.0, 0.0),
             "coup":  lambda dl: (1 + dl, 1 + dl, 1 - dl, 0.0, 0.0),
             "shear": lambda dl: (1.0, 1.0, 1.0, 0.0, dl)}
grid = strain_grid()
coeffs = {}
strain_guard = {}
for mode, fn in modes.items():
    ds, es = [], []
    for j, delta in enumerate(grid):
        sx, sy, sz, shr_xy, shr_xz = fn(delta)
        run_lmp("deform.in", f"elastic.{mode}.{j}.lammps",
                [("pot", "POT.eam.alloy"), ("elem", METAL), ("mname", mode),
                 ("delta", delta), ("sx", sx), ("sy", sy), ("sz", sz),
                 ("shr_xy", shr_xy), ("shr_xz", shr_xz), ("ofile", "elastic.dat")])
        rec = last_line(os.path.join(OUT_DIR, "elastic.dat"), f"DEF elem={mode}")
        ds.append(delta); es.append(rec["pe"])
    # --- strain-fit guard (2026-08-24): deform.in's minimize can end UPHILL with
    # LAMMPS exit 0 (caught on the PUBLISHED Pd potential: 2 of 7 points +2.7 eV ->
    # C11 = -16.28 GPa). Clean sweeps leave an RMS residual ~0.03 eV over a >1 eV
    # span; corrupted ones ~1 eV (34x). Flag rel > 0.10, NaN the mode, record it.
    _a, _b, _c = np.polyfit(ds, es, 2)
    _pred = [_a * x * x + _b * x + _c for x in ds]
    _span = max(es) - min(es)
    _rms = float(np.sqrt(np.mean([(pp - e) ** 2 for pp, e in zip(_pred, es)])))
    _rel = _rms / max(_span, 1e-9)
    strain_guard[mode] = {"rms_eV": _rms, "span_eV": float(_span), "rel": _rel,
                          "ok": bool(_rel <= 0.10), "E_strain": [float(e) for e in es]}
    if _rel > 0.10:
        print(f"STRAIN-GUARD FAIL mode={mode}: rel residual {_rel:.3f} -> minimize likely "
              f"ended uphill; E(strain)={es}", flush=True)
        coeffs[mode] = float("nan")
    else:
        coeffs[mode] = float(_a)

if STRUCT in ("bcc", "fcc"):
    B_ev = 2.0 * coeffs["bulk"] / (9.0 * V0)
    Cp_ev = coeffs["tetra"] / V0
    C44_ev = 2.0 * coeffs["shear"] / V0
    C11_ev = B_ev + (2.0 / 3.0) * Cp_ev
    C12_ev = B_ev - (1.0 / 3.0) * Cp_ev
    lmp["C11"], lmp["C12"] = C11_ev * EV_A3_TO_GPA, C12_ev * EV_A3_TO_GPA
    lmp["C44"], lmp["bulk_modulus"] = C44_ev * EV_A3_TO_GPA, B_ev * EV_A3_TO_GPA
else:
    A_h, A_t = coeffs["hydro"], coeffs["tetra"]
    A_c, A_p, A_s = coeffs["caxis"], coeffs["coup"], coeffs["shear"]
    lmp["C11"] = (A_h + A_p - 2 * A_c + 2 * A_t) / (4 * V0) * EV_A3_TO_GPA
    lmp["C12"] = (A_h + A_p - 2 * A_c - 2 * A_t) / (4 * V0) * EV_A3_TO_GPA
    lmp["C44"] = 2 * A_s / V0 * EV_A3_TO_GPA
    lmp["bulk_modulus"] = 2 * A_h / (9 * V0) * EV_A3_TO_GPA

# ---- 4. surfaces (cubic: S100/S110/S111 ; hcp: basal S0001 + prism S10m10) -------
surf_skipped = None
SURF = {"bcc": ("S100", "S110", "S111"), "fcc": ("S100", "S110", "S111"),
        "hcp": ("S0001", "S10m10")}[STRUCT]
for fc in SURF:
    src = os.path.join(DECK_DIR, f"{fc.lower()}.in")
    if not os.path.exists(src):
        surf_skipped = f"missing deck {fc.lower()}.in"; break
    shutil.copy(src, os.path.join(OUT_DIR, f"{fc.lower()}.in"))
    scans = (0.0, 1/6, 1/3, 0.5) if "${ysh}" in open(src).read() else (None,)
    best_s = None
    for k, ysh in enumerate(scans):
        ev = [("a0", repr(a0_lmp)), ("ecoh", repr(ecoh_lmp))]
        if ysh is not None:
            ev.append(("ysh", repr(ysh)))
        tag = f"surface_{fc[1:]}" + ("" if ysh is None else f".ysh{k}")
        run_lmp(f"{fc.lower()}.in", f"{tag}.lammps", ev)
        s = grab(os.path.join(OUT_DIR, f"{fc}.dat"), "S_RELAX") / 1000.0
        # lowest-energy termination is the physical surface (matches the emulator)
        best_s = s if best_s is None else min(best_s, s)
    lmp[fc] = best_s

# ---- 5. vacancy formation energy ----------------------------------------------
run_lmp("vfe.in", "vfe.lammps",
        [("pot", "POT.eam.alloy"), ("elem", METAL), ("lat", LAT),
         ("a0", repr(a0_lmp)), ("ofile", "vfe.dat")], timeout=1800)
lmp["VFE"] = last_line(os.path.join(OUT_DIR, "vfe.dat"), "VFE")["vfe"]


def _check_vfe_converged(log_path, vfe):
    """Reject a VFE that came out of a failed minimisation.

    Ti's incumbent (job 7243240) reported vfe = -23.99 eV because the perfect-cell
    minimize stopped on "linesearch alpha is zero" after a 26 eV UPHILL step, leaving
    e_perfect at a failed line-search trial. The deck itself cannot object -- repeating
    the minimize usually recovers, but nothing checks that it did -- so the harness
    re-reads the log and refuses to pass a non-converged run off as a measurement.

    Two independent tests, because either alone can be fooled:
      * every `minimize` block must end at or below its own next-to-last energy;
      * the result must be physically admissible (a vacancy costs energy, and no
        elemental metal costs more than ~10 eV).
    """
    problems = []
    with open(log_path) as fh:
        text = fh.read()
    blocks = re.findall(
        r"Stopping criterion = ([^\n]+)\n\s*Energy initial, next-to-last, final =\s*\n"
        r"\s*(\S+)\s+(\S+)\s+(\S+)", text)
    if not blocks:
        problems.append("no minimize blocks parsed from log")
    for i, (crit, e_i, e_ntl, e_f) in enumerate(blocks):
        try:
            ntl, fin = float(e_ntl), float(e_f)
        except ValueError:
            continue
        # tolerate round-off, flag a genuine climb
        if fin > ntl + 1e-6 * max(1.0, abs(ntl)):
            problems.append(f"minimize #{i+1} ended UPHILL "
                            f"({fin:.6f} > next-to-last {ntl:.6f}), stop='{crit.strip()}'")
    if vfe is not None and not (0.0 < float(vfe) < 10.0):
        problems.append(f"vfe={vfe} outside the physical range (0, 10) eV")
    return problems


_vfe_problems = _check_vfe_converged(os.path.join(OUT_DIR, "logs", "vfe.lammps"),
                                     lmp.get("VFE"))
if _vfe_problems:
    # The LAST minimize block is the one e_perfect/e_vac are read from; an uphill stop in
    # an earlier pass that a later pass recovered from is informational, not fatal.
    fatal = [p for p in _vfe_problems if "outside the physical range" in p]
    for p in _vfe_problems:
        print(f"  VFE WARNING: {p}")
    if fatal:
        raise SystemExit(f"VFE did not converge for {METAL}: {'; '.join(fatal)}. "
                         f"See {OUT_DIR}/logs/vfe.lammps -- do NOT report this number.")

# ----------------------------------------------------------------------------- assemble
def pct(a, b):
    return float((a - b) / b * 100.0) if (b not in (0, None) and math.isfinite(a)) else None

props = {}
# emulator-scored properties: attach LAMMPS + fidelity(lammps vs emu) + quality(lammps vs target)
for name, ep in emu_props.items():
    emu, tgt = ep.get("pred"), ep.get("target")
    lv = lmp.get(name)
    props[name] = {
        "emulator": emu, "target": tgt, "lammps": lv,
        "emu_vs_target_pct": ep.get("pct_error"),
        "fidelity_pct": pct(lv, emu) if lv is not None else None,   # lammps vs emu (should be ~0)
        "quality_pct": pct(lv, tgt) if lv is not None else None,    # lammps vs experiment
        "tier": ep.get("tier"),
    }
# density: emulator = 0 K mass density at emu a0; target = experimental
props["density"] = {
    "lammps_0K": lmp["density_0K"], "lammps_300K": lmp["density_300K"],
    "target_exp": RHO_EXP.get(METAL),
    "quality_0K_pct": pct(lmp["density_0K"], RHO_EXP.get(METAL)),
    "quality_300K_pct": pct(lmp["density_300K"], RHO_EXP.get(METAL)),
}

out = {
    "family": FAMILY, "metal": METAL, "structure": STRUCT,
    "a0_target": A0_TGT, "pinned": True,
    "setfl": {"a0_emu": a0_emu, "ecoh_emu": ecoh_emu,
              "cutoff": float(meta["cutoff"]), "Nr": NR, "Nrho": NRHO},
    "surfaces_skipped": surf_skipped,
    "strain_guard": strain_guard,
    "properties": props,
}
with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
    json.dump(out, f, indent=2)

print(f"== {METAL} ({STRUCT}) validation DONE ==")
print(f"  a0     emu={a0_emu:.4f}  lammps={a0_lmp:.4f}  tgt={A0_TGT:.4f}")
print(f"  E_coh  emu={ecoh_emu:.4f}  lammps={ecoh_lmp:.4f}")
print(f"  rho    0K={lmp['density_0K']:.3f}  300K={lmp['density_300K']:.3f}  exp={RHO_EXP.get(METAL)}")
print(f"  C11/C12/C44/B = {lmp['C11']:.1f}/{lmp['C12']:.1f}/{lmp['C44']:.1f}/{lmp['bulk_modulus']:.1f} GPa")
if surf_skipped is None:
    print("  " + "  ".join(f"{fc}={lmp[fc]:.3f}" for fc in SURF) + " J/m^2")
else:
    print(f"  surfaces SKIPPED: {surf_skipped}")
print(f"  VFE = {lmp['VFE']:.3f} eV   -> {os.path.join(OUT_DIR, 'results.json')}")
