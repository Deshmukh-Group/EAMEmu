# Table S80: automatic-differentiation derivatives against central finite differences

This folder is a copy of `EAMEmu_JCTC_Final/07_Benchmarks_and_derivatives/derivative_check_S77/s77_audit13`, which carries the earlier table number S77.

- `audit_rows13.json` holds the 2000 compared entries for the 13 optimized cubic sets: ZJW Ag, Al, Au, Cu, Fe, Mo, Ni, Pd, Ta, and W, and ZFS Cr, Fe, and Ni.
- `summarize13.py` writes `summarize13_out.txt`, which summarizes the entries by property class. The scaled difference is |S_AD − S_FD| / max(1, |S_FD|). Its maximum is 0.0292, and all 2000 entries are within 0.03.
- `audit_ad2.py` is the audit script. `out/` and `log_*.txt` hold the outputs and logs of the four sets that were run in this folder (ZJW Al, Fe, Ni, and Pd). The rows of the other nine sets come from earlier audit runs and are included in `audit_rows13.json`.

The script imports the campaign code and the stored finite-difference Jacobians from their original cluster paths. It is a record of the calculation, not a portable command.
