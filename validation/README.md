# Validation

Run the commands from the repository root with the dependencies described in the main README. For an MPI-only LAMMPS build, use the executable or launcher provided by your installation. Independent LAMMPS runs write restarts and logs, so give each run its own work directory.

## Published potential emulator

The 20-case driver evaluates bulk and elastic properties, relaxed surface and vacancy energies, and the stacking-fault curve using the native family implementations and the shared geometry code.

```sh
python validation/published/emu_run.py --list
EMU_THREADS=1 python validation/published/emu_run.py 0 runs/Mishin_Cu
```

Read `runs/Mishin_Cu/emu.json` alongside `reference/published/comparison/0_Mishin_Cu/emu.json`. The matching LAMMPS reference and its archived setfl, decks, and input data are in `reference/published/comparison` and `validation/decks/published/comparison`. The 21 analytic comparisons are under the sibling `analytic` directories. Their original campaign driver and result processing are under `workflow`.

## Optimized potential decks

Run the bulk example first to create `restart.equil` if a strain deck needs it. Most other inputs declare their LAMMPS variables in the opening comment or use `${pot}` for the potential path. Some cubic surface decks read a file named `POT.eam.alloy` from the work directory. Copy the applicable shipped table under that name for those decks. The archived validation runs passed property-specific strain grids, slab sizes, and minimization settings. Consult the deck, the recorded JSON result, and `workflow/optimized/md_validate.py` for each method.

To run a phase energy calculation from an archived input:

```sh
lmp -in validation/decks/optimized/Zhou_Ag/phase/fcc.in \
    -var pot potentials/cdhm_ZJW_Ag.eam.alloy -log none
```

The single-fault template in `validation/gsfe` uses `perfect_periodic.data` from the case's `fault/work` directory. For FCC Ag, the z1 cell and the intrinsic displacement at fraction 1/3 give the following calculation. The slip period is √6·a0/2, and the output energies per area are in mJ/m².

```sh
lmp -in validation/gsfe/lammps_exact_single_fault.in \
    -var data validation/decks/optimized/Zhou_Ag/fault/work/Zhou_Ag/z1/perfect_periodic.data \
    -var pot potentials/cdhm_ZJW_Ag.eam.alloy -var elem Ag \
    -var frac 0.3333333333333333 -var period 4.983195440664564 \
    -var dxhat 1 -var dyhat 0 -log none
```

Production fault values use two thicknesses and the recorded path for the crystal structure. The JSON record gives the z1 and z2 values and the extrapolated value 2·z2 − z1. The GSFE runner, cell builder, and templates preserve the calculation behind those values.

## Tension at 300 K

The inputs, starting cells, logs, and stress–strain records of the Table 8 runs are in `decks/finite_temperature/table7`, with one folder per set and axis. Its README gives the rerun steps. The fits are in `reference/finite_temperature/tension_300K`. The four HCP decks directly under `decks/finite_temperature` (`Zhou_Co.in`, `Zhou_Mg.in`, `Zhou_Ti.in`, `Zhou_Zr.in`) belong to an earlier tension run set and are not the source of Table 8. The source archive contains candidate trajectories for the SI tension figure, but the exact frame selection was not recorded. Large trajectories, intermediate fit archives, and job outputs are outside this repository.
