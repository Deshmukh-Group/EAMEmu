# Tension refit: valrep_final_1009, all 19 systems, 1.2 ps averages, 0–1% strain (2026-11-13)

Table 8 Young's moduli refit from one LAMMPS run set for all 19 shipped potentials (author decision, round 24).

- `stress_strain_valrep1009/`: copies of `Y:\PEUQSE_Runs\temp_dir_results\eam_emulator_family\campaign\sharedpool_20260923\valrep_final_1009\runs\<row>\m9\<axis>\ss.txt`. These are LAMMPS (2 Aug 2023, Update 3) 300 K uniaxial-tension runs at 10⁹ s⁻¹, written as 1.2 ps block averages with columns TimeStep, strain, axial stress (GPa). This is the **new source of Table 8**.
- `stress_strain_best_of_trails/`: copies of `Y:\...\Best_of_Trails\validation_runs\<system>\tension\<axis>\*.def1.txt` plus `tension.json`. This is the **old source of Table 8** for 18 systems, kept for comparison. Zhou_Pb there is the 14-input set, not the paper's Pb.
- `scripts/refit.py`: fits slopes by OLS with a free intercept over 0–1% strain (plus 0–2% and the old method), compared with the old Table 8. Run it from `scripts/`.
- `scripts/independent_check.py`: a separate re-fit written independently by a second agent. It agrees on all 49 values to 0.1 GPa.
- `refit_results.json`, `table7_new.csv`: the numbers.
- `table7_refit.md`: the old → new table, the protocol, and the manuscript text that must change.
