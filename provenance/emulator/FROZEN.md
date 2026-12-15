# Frozen property calculator

These files are the EAM property calculator that `campaign/driver.py` imports.
They are frozen so a sampling round cannot change how properties are computed
mid-campaign. The same version is used from sampling through the final
validation and selection stage.

## Frozen files

- `eam_common.py` — shared PE core (energies, elastic constants, relaxed slabs)
- `eam_emulator_Zhou.py` — Zhou family calculator
- `eam_emulator_ZhouFosterSills.py` — ZhouFosterSills (ZFS) family calculator
- `eam_emulator_DawBaskes.py` — DawBaskes family calculator

`EMULATOR_FREEZE.json` records each file's md5, sha256, size, and mtime.
`SHA256SUMS.frozen` is the same sha256 list in `sha256sum -c` format.
The frozen version is the franken_v3 canonical code (the same code the 21/21
LAMMPS-validated campaign used).

## How the freeze is enforced

1. On disk: the four files are read-only (`chmod a-w`, mode `r-xr-xr-x`). A
   write, `sed -i`, or redirect is refused by the filesystem.
2. In the harness: `emulators/` is in `path_guard` `PROTECTED_ROOTS`, so a pi
   agent cannot write, `sed -i`, or redirect into these files. Reading them
   (`cat`, `sed -n`, `grep`) is still allowed.

Both layers block writes and allow reads. The driver imports the files
(read-only is enough for `import`), so the running campaign is unaffected.

## Verify at any stage

Run before a round or before final validation to prove the emulator is the
frozen version:

    ./verify_freeze.sh

It prints OK or DRIFT per file and exits non-zero on any drift.

## Unfreeze (only at the very end, if the calculator must change)

Editing the frozen calculator changes every result computed with it. Do this
only when you intend to recompute, and record why.

1. Restore write permission:  `chmod u+w <file>`
2. Edit the file.
3. Re-freeze:  `chmod a-w <file>`, then regenerate `EMULATOR_FREEZE.json` and
   `SHA256SUMS.frozen` so the manifest matches the new code.
4. To also let the harness edit `emulators/`, remove the `${PROJ}/emulators`
   (shared) / `${SHARED}/emulators` (per-pair copies) entry from
   `PROTECTED_ROOTS` in every `pi_ext/path_guard.ts`.
