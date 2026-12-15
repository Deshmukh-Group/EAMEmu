# EAMEmu

EAMEmu is a physics-based differentiable PyTorch emulator for embedded-atom method (EAM) interatomic potentials. This repository provides the nine EAM functional-form implementations used in the study, their shared crystal and property-evaluation routines, and all 19 optimized single-element LAMMPS potentials reported in **Tables 4-7** of the main manuscript and **Tables S60-S78** of the Supporting Information.

The `cdhm_` filename prefix identifies potentials parameterized by the Computational Design of Hierarchical Materials (CDHM) group using EAMEmu, distinguishing them from the original published Zhou-Johnson-Wadley (ZJW) and Zhou-Foster-Sills (ZFS) parameter sets.

## Optimized Potentials (19 Single-Element Sets)

All 19 LAMMPS `eam/alloy` (DYNAMO `setfl`) tables live in [`potentials/`](potentials/) and their matching parameter metadata files live in [`parameters/`](parameters/), using a uniform `cdhm_{family}_{metal}` naming convention (`16` ZJW sets and `3` ZFS sets).

### Zhou-Johnson-Wadley (ZJW) Potentials (Tables 4-6)

| Crystal | Metals | LAMMPS potentials | Parameter files |
| --- | --- | --- | --- |
| FCC (8) | Ag, Al, Au, Cu, Ni, Pb, Pd, Pt | `potentials/cdhm_ZJW_{metal}.eam.alloy` | `parameters/cdhm_ZJW_{metal}.params.json` |
| BCC (4) | Fe, Mo, Ta, W | `potentials/cdhm_ZJW_{metal}.eam.alloy` | `parameters/cdhm_ZJW_{metal}.params.json` |
| HCP (4) | Co, Mg, Ti, Zr | `potentials/cdhm_ZJW_{metal}.eam.alloy` | `parameters/cdhm_ZJW_{metal}.params.json` |

### Zhou-Foster-Sills (ZFS) Potentials (Table 7)

| Metal | Structure | LAMMPS potential | Optimized parameters | Validation results |
| --- | --- | --- | --- | --- |
| Ni | FCC | [cdhm_ZFS_Ni.eam.alloy](potentials/cdhm_ZFS_Ni.eam.alloy) | [cdhm_ZFS_Ni.params.json](parameters/cdhm_ZFS_Ni.params.json) | [ZFS_Ni.json](reference/optimized/by_set/ZFS_Ni.json) |
| Cr | BCC | [cdhm_ZFS_Cr.eam.alloy](potentials/cdhm_ZFS_Cr.eam.alloy) | [cdhm_ZFS_Cr.params.json](parameters/cdhm_ZFS_Cr.params.json) | [ZFS_Cr.json](reference/optimized/by_set/ZFS_Cr.json) |
| Fe | BCC | [cdhm_ZFS_Fe.eam.alloy](potentials/cdhm_ZFS_Fe.eam.alloy) | [cdhm_ZFS_Fe.params.json](parameters/cdhm_ZFS_Fe.params.json) | [ZFS_Fe.json](reference/optimized/by_set/ZFS_Fe.json) |

The ZFS Fe and Ni sets are independent parameterizations from the ZJW Fe and Ni sets. Each released file is a single-element potential; multi-element alloys require cross-interaction terms. See [`provenance/cdhm_potentials.tsv`](provenance/cdhm_potentials.tsv) for the complete index and MD5 checksums.

## Quick Start

Requires Python 3.10 or later. EAMEmu and the `setfl` exporter run on CPU or GPU. To run the LAMMPS checks, install a LAMMPS executable built with the `MANYBODY` package on your `PATH`.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 1. Verify MD5 checksums for all 19 shipped potential files (no PyTorch needed).
python validation/check_optimized.py

# 2. Run an EAMEmu vs. LAMMPS bulk check on an archived input deck.
python validation/check_optimized.py Zhou_Ag --lmp lmp --out runs/Ag

# 3. Rebuild all 19 setfl tables from JSON parameters and verify numeric agreement (<1e-9).
OMP_NUM_THREADS=1 python tools/regenerate_setfl.py regenerated
```

To use a shipped potential directly in LAMMPS (`units metal`), map the atom type to the element in the `setfl` file:

```lammps
pair_style eam/alloy
pair_coeff * * potentials/cdhm_ZJW_Ag.eam.alloy Ag
```

To export a new `setfl` table from a parameter JSON file:

```sh
mkdir -p regenerated
python tools/write_setfl.py parameters/cdhm_ZJW_Ti.params.json regenerated/cdhm_ZJW_Ti.eam.alloy
```

## Repository Contents & Manuscript Mapping

- [`emulators/`](emulators/): Differentiable PyTorch implementations of all nine EAM functional forms (`eam_emulator_Zhou.py`, `eam_emulator_ZhouFosterSills.py`, `eam_emulator_DawBaskes.py`, `eam_emulator_Johnson.py`, `eam_emulator_FoilesHoyt.py`, `eam_emulator_Wadley.py`, `eam_emulator_Mishin.py`, `eam_emulator_Mendelev.py`, `eam_emulator_Ackland.py`), shared geometry/property routines (`eam_common.py`), and generalized stacking-fault routines (`eam_gsfe.py`).
- [`potentials/`](potentials/) and [`parameters/`](parameters/): All 19 optimized `cdhm_{ZJW,ZFS}_{metal}.eam.alloy` tables, matching `.params.json` files, and published reference parameter inputs (`parameters/published/`).
- [`validation/`](validation/README.md): Verification and validation drivers and LAMMPS input decks for all 19 optimized sets, 21 analytic published comparisons, and 20 tabulated published comparisons (Tables S17-S59).
- [`reference/`](reference/): Archived LAMMPS and EAMEmu results backing the manuscript and SI:
  - `reference/optimized/`: Per-set static property tables (Tables S60-S78, Table S86) and emulator-vs.-LAMMPS fidelity summaries.
  - `reference/sensitivity/`: Local parameter-property sensitivity Jacobians and finite-perturbation checks backing **Fig. 6** (ZJW), **Fig. S23** (ZFS), **Figs. S2-S22**, and Sec. S9.
  - `reference/finite_temperature/`: 300 K uniaxial-tension stress-strain fits (**Table 8**, `tension_300K/`) and 300 K polycrystalline Hill Young's moduli (**Table S79**, `hill_300K/`).
  - `reference/derivatives/table_S80/`: Automatic-differentiation vs. central finite-difference checks (**Table S80**).
  - `reference/throughput_A100/`: Single-A100 GPU throughput and batch-size scaling benchmarks (**Tables S4-S5**).
- [`provenance/`](provenance/): Checksum indexes (`cdhm_potentials.tsv`, `optimized_potentials_md5.tsv`) and per-potential provenance manifests.
- [`workflow/`](workflow/): Optimization and validation scripts used during parameter search.

## Citation

The EAMEmu framework and optimized `cdhm_` potentials accompany the manuscript:

> Patel, P. K.; Wang, F.; Deshmukh, S. A. *EAMEmu: Physics-Based Differentiable Emulators for Embedded-Atom Method Parameterization.*

Please cite the EAMEmu manuscript for the emulator and optimized potentials, along with the original EAM publications for the underlying functional forms and published reference parameters.
