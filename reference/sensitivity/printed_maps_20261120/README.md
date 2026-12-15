# Sensitivity maps as printed (SI Figs. S1–S19, S22), added 2026-11-20

The 19 `sensitivity_<family>_<metal>.json` files here hold the values shown in the printed heat maps of SI Sec. S9.
They differ from `../section_3_2_data/` (stored 2026-10-05 and 2026-10-09) in these places:

- **VFE and SFE rows, all 19 sets:** two-step central finite differences (rerun of 2026-11-11, `campaign/reruns_20261111/fd_sensitivity`), not the envelope values of the stored files. For ZFS Fe and ZFS Ni the β cells keep the density decay equal to β.
- **ZFS Fe and ZFS Ni, γ(100), γ(110), γ(111) rows:** iterated slab relaxation (30 Newton iterations, four layers per face, 14-layer slab), from `../../derivative_check_S77/adaudit/out/ZFS_Fe.json` and `ZFS_Ni_ownfd.json` (`own_fd_fine`, `own_fd_coarse`, `ad_base`). The stored files hold the single-step slab for these two sets. The old rows are kept inside the two files under `surface_rows_single_step_20261005`.
- **ZJW Au, three γ(111) cells; ZJW W, one γ(100) cell:** the reruns described in SI Sec. S9.

`S22_S23_plot_data.json` and `Figure_S22_sensitivity_summary.png` are the plot data and the image of SI Fig. S22 after the ZFS Fe and Ni surface points of panel (c) were brought to the same values (2026-11-20).

Numbers that follow from these files: rank 8–11 and condition numbers 1.9 × 10² (ZFS Fe) to 1.7 × 10⁴ (ZJW Al) for the 19 matrices. Check: `00_README/verification/figcheck62_printed_maps.txt`.
