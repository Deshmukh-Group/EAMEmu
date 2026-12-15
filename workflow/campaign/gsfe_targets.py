"""Literature-derived targets for the differentiable explicit-GSFE guard.

No uncertainty is chosen in this module.  A target's literature sigma is certified only when
at least two primary-verified, independent, protocol-compatible references exist, and
``sigma_abs`` is then the ordinary sample standard deviation (``n - 1``) of
their stored values.  A single-source datum is still calculated, archived and
reported, but cannot define a literature-sigma veto. An explicitly requested
soft fit may use a separately labelled policy scale, never an invented sigma.
Literature certification and production guard activation are distinct: a guard
may be held pending numerical precision and cross-code fidelity checks.

Historical experimental stable-fault centers are report-only until verified
within a compatible uncertainty stratum; they never borrow DFT scatter.
USFE centers use compatible verified DFT anchors when available. Every value and its
provenance is serialized into ``config.json`` and ``summary.json``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from statistics import mean, stdev
from typing import Dict, List, Optional, Sequence, Tuple


GSFE_TARGET_REVISION = "2026-09-21-primary-sigma-certification-v2"
# Verified primary extraction, not a licence to pool different protocols.
# PDFs/metadata: reports/sfe_sources_20260918/verified_primary_records.json
_PRIMARY_AUDIT = {
    "jin2011_ag_usfe": {
        "value": 91,
        "primary_verified": True,
        "verification_status": "primary_table_verified",
        "doi": "https://doi.org/10.1016/j.scriptamat.2010.11.033",
        "source_url": "https://dunham.ece.uw.edu/pubs/SM11.pdf",
        "file_sha256": "8c767abe05125cf507f89ea757c65d1f90343deaa96618a7287bbb43778e9abb",
        "locator": "{\"pdf_page_1_based\":2,\"journal_page\":606,\"table\":\"Table 1\"}",
        "lineage": "jin2011_ciNEB_DFT_Ag",
        "compatibility_class": "",
        "exclusion_reason": "Relaxation/magnetic contract does not match the normal-only emulator.",
        "protocol": "fully converged CI-NEB minimum-energy paths; essentially no limitation on ionic/atomic relaxation",
        "magnetic_state": "not specified in the extracted record"
    },
    "jin2011_au_usfe": {
        "value": 68,
        "primary_verified": True,
        "verification_status": "primary_table_verified",
        "doi": "https://doi.org/10.1016/j.scriptamat.2010.11.033",
        "source_url": "https://dunham.ece.uw.edu/pubs/SM11.pdf",
        "file_sha256": "8c767abe05125cf507f89ea757c65d1f90343deaa96618a7287bbb43778e9abb",
        "locator": "{\"pdf_page_1_based\":2,\"journal_page\":606,\"table\":\"Table 1\"}",
        "lineage": "jin2011_ciNEB_DFT_Au",
        "compatibility_class": "",
        "exclusion_reason": "Relaxation/magnetic contract does not match the normal-only emulator.",
        "protocol": "fully converged CI-NEB minimum-energy paths; essentially no limitation on ionic/atomic relaxation",
        "magnetic_state": "not specified in the extracted record"
    },
    "jin2011_cu_usfe": {
        "value": 158,
        "primary_verified": True,
        "verification_status": "primary_table_verified",
        "doi": "https://doi.org/10.1016/j.scriptamat.2010.11.033",
        "source_url": "https://dunham.ece.uw.edu/pubs/SM11.pdf",
        "file_sha256": "8c767abe05125cf507f89ea757c65d1f90343deaa96618a7287bbb43778e9abb",
        "locator": "{\"pdf_page_1_based\":2,\"journal_page\":606,\"table\":\"Table 1\"}",
        "lineage": "jin2011_ciNEB_DFT_Cu",
        "compatibility_class": "",
        "exclusion_reason": "Relaxation/magnetic contract does not match the normal-only emulator.",
        "protocol": "fully converged CI-NEB minimum-energy paths; essentially no limitation on ionic/atomic relaxation",
        "magnetic_state": "not specified in the extracted record"
    },
    "jin2011_ni_usfe": {
        "value": 258,
        "primary_verified": True,
        "verification_status": "primary_table_verified",
        "doi": "https://doi.org/10.1016/j.scriptamat.2010.11.033",
        "source_url": "https://dunham.ece.uw.edu/pubs/SM11.pdf",
        "file_sha256": "8c767abe05125cf507f89ea757c65d1f90343deaa96618a7287bbb43778e9abb",
        "locator": "{\"pdf_page_1_based\":2,\"journal_page\":606,\"table\":\"Table 1\"}",
        "lineage": "jin2011_ciNEB_DFT_Ni",
        "compatibility_class": "",
        "exclusion_reason": "Relaxation/magnetic contract does not match the normal-only emulator.",
        "protocol": "fully converged CI-NEB minimum-energy paths; essentially no limitation on ionic/atomic relaxation",
        "magnetic_state": "not specified in the extracted record"
    },
    "jin2011_pd_usfe": {
        "value": 202,
        "primary_verified": True,
        "verification_status": "primary_table_verified",
        "doi": "https://doi.org/10.1016/j.scriptamat.2010.11.033",
        "source_url": "https://dunham.ece.uw.edu/pubs/SM11.pdf",
        "file_sha256": "8c767abe05125cf507f89ea757c65d1f90343deaa96618a7287bbb43778e9abb",
        "locator": "{\"pdf_page_1_based\":2,\"journal_page\":606,\"table\":\"Table 1\"}",
        "lineage": "jin2011_ciNEB_DFT_Pd",
        "compatibility_class": "",
        "exclusion_reason": "Relaxation/magnetic contract does not match the normal-only emulator.",
        "protocol": "fully converged CI-NEB minimum-energy paths; essentially no limitation on ionic/atomic relaxation",
        "magnetic_state": "not specified in the extracted record"
    },
    "jin2011_pt_usfe": {
        "value": 286,
        "primary_verified": True,
        "verification_status": "primary_table_verified",
        "doi": "https://doi.org/10.1016/j.scriptamat.2010.11.033",
        "source_url": "https://dunham.ece.uw.edu/pubs/SM11.pdf",
        "file_sha256": "8c767abe05125cf507f89ea757c65d1f90343deaa96618a7287bbb43778e9abb",
        "locator": "{\"pdf_page_1_based\":2,\"journal_page\":606,\"table\":\"Table 1\"}",
        "lineage": "jin2011_ciNEB_DFT_Pt",
        "compatibility_class": "",
        "exclusion_reason": "Relaxation/magnetic contract does not match the normal-only emulator.",
        "protocol": "fully converged CI-NEB minimum-energy paths; essentially no limitation on ionic/atomic relaxation",
        "magnetic_state": "not specified in the extracted record"
    },
    "jin2011_al_usfe": {
        "value": 140,
        "primary_verified": True,
        "verification_status": "primary_table_verified",
        "doi": "https://doi.org/10.1016/j.scriptamat.2010.11.033",
        "source_url": "https://dunham.ece.uw.edu/pubs/SM11.pdf",
        "file_sha256": "8c767abe05125cf507f89ea757c65d1f90343deaa96618a7287bbb43778e9abb",
        "locator": "{\"pdf_page_1_based\":2,\"journal_page\":606,\"table\":\"Table 1\"}",
        "lineage": "jin2011_ciNEB_DFT_Al",
        "compatibility_class": "",
        "exclusion_reason": "Relaxation/magnetic contract does not match the normal-only emulator.",
        "protocol": "fully converged CI-NEB minimum-energy paths; essentially no limitation on ionic/atomic relaxation",
        "magnetic_state": "not specified in the extracted record"
    },
    "jin2011_pb_usfe": {
        "value": 55,
        "primary_verified": True,
        "verification_status": "primary_table_verified",
        "doi": "https://doi.org/10.1016/j.scriptamat.2010.11.033",
        "source_url": "https://dunham.ece.uw.edu/pubs/SM11.pdf",
        "file_sha256": "8c767abe05125cf507f89ea757c65d1f90343deaa96618a7287bbb43778e9abb",
        "locator": "{\"pdf_page_1_based\":2,\"journal_page\":606,\"table\":\"Table 1\"}",
        "lineage": "jin2011_ciNEB_DFT_Pb",
        "compatibility_class": "",
        "exclusion_reason": "Relaxation/magnetic contract does not match the normal-only emulator.",
        "protocol": "fully converged CI-NEB minimum-energy paths; essentially no limitation on ionic/atomic relaxation",
        "magnetic_state": "not specified in the extracted record"
    },
    "su2019_ag_usfe": {
        "value": 92.01,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1063/1.5115282",
        "source_url": "https://shuozhixu.github.io/publications/dft/su_dft.gamma.surface_jap.2019.pdf",
        "file_sha256": "1e621b5d2bf57591db10222d7fc643b6b5c5950d57a414f874c587be88151259",
        "locator": "{\"pdf_page_1_based\":6,\"journal_page\":5,\"table\":\"Table III\"}",
        "lineage": "su2019_full_gamma_surface_DFT_Ag",
        "compatibility_class": "Ag:usfe:0K:PBE:normal_only:NM",
        "exclusion_reason": "",
        "protocol": "12-layer slab with 8 Angstrom vacuum; top/bottom two layers fixed and middle eight relaxed only along the fault normal; 101x65 displacement grid",
        "magnetic_state": "non-spin-polarized"
    },
    "su2019_au_usfe": {
        "value": 76.68,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1063/1.5115282",
        "source_url": "https://shuozhixu.github.io/publications/dft/su_dft.gamma.surface_jap.2019.pdf",
        "file_sha256": "1e621b5d2bf57591db10222d7fc643b6b5c5950d57a414f874c587be88151259",
        "locator": "{\"pdf_page_1_based\":6,\"journal_page\":5,\"table\":\"Table III\"}",
        "lineage": "su2019_full_gamma_surface_DFT_Au",
        "compatibility_class": "Au:usfe:0K:PBE:normal_only:NM",
        "exclusion_reason": "",
        "protocol": "12-layer slab with 8 Angstrom vacuum; top/bottom two layers fixed and middle eight relaxed only along the fault normal; 101x65 displacement grid",
        "magnetic_state": "non-spin-polarized"
    },
    "su2019_cu_usfe": {
        "value": 160.52,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1063/1.5115282",
        "source_url": "https://shuozhixu.github.io/publications/dft/su_dft.gamma.surface_jap.2019.pdf",
        "file_sha256": "1e621b5d2bf57591db10222d7fc643b6b5c5950d57a414f874c587be88151259",
        "locator": "{\"pdf_page_1_based\":6,\"journal_page\":5,\"table\":\"Table III\"}",
        "lineage": "su2019_full_gamma_surface_DFT_Cu",
        "compatibility_class": "Cu:usfe:0K:PBE:normal_only:NM",
        "exclusion_reason": "",
        "protocol": "12-layer slab with 8 Angstrom vacuum; top/bottom two layers fixed and middle eight relaxed only along the fault normal; 101x65 displacement grid",
        "magnetic_state": "non-spin-polarized"
    },
    "su2019_ni_usfe": {
        "value": 300.89,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1063/1.5115282",
        "source_url": "https://shuozhixu.github.io/publications/dft/su_dft.gamma.surface_jap.2019.pdf",
        "file_sha256": "1e621b5d2bf57591db10222d7fc643b6b5c5950d57a414f874c587be88151259",
        "locator": "{\"pdf_page_1_based\":6,\"journal_page\":5,\"table\":\"Table III\"}",
        "lineage": "su2019_full_gamma_surface_DFT_Ni",
        "compatibility_class": "Ni:usfe:0K:PBE:normal_only:FM",
        "exclusion_reason": "",
        "protocol": "12-layer slab with 8 Angstrom vacuum; top/bottom two layers fixed and middle eight relaxed only along the fault normal; 101x65 displacement grid",
        "magnetic_state": "spin-polarized ferromagnetic; NiNM also reported"
    },
    "su2019_pd_usfe": {
        "value": 214.93,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1063/1.5115282",
        "source_url": "https://shuozhixu.github.io/publications/dft/su_dft.gamma.surface_jap.2019.pdf",
        "file_sha256": "1e621b5d2bf57591db10222d7fc643b6b5c5950d57a414f874c587be88151259",
        "locator": "{\"pdf_page_1_based\":6,\"journal_page\":5,\"table\":\"Table III\"}",
        "lineage": "su2019_full_gamma_surface_DFT_Pd",
        "compatibility_class": "Pd:usfe:0K:PBE:normal_only:NM",
        "exclusion_reason": "",
        "protocol": "12-layer slab with 8 Angstrom vacuum; top/bottom two layers fixed and middle eight relaxed only along the fault normal; 101x65 displacement grid",
        "magnetic_state": "non-spin-polarized"
    },
    "su2019_pt_usfe": {
        "value": 297.92,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1063/1.5115282",
        "source_url": "https://shuozhixu.github.io/publications/dft/su_dft.gamma.surface_jap.2019.pdf",
        "file_sha256": "1e621b5d2bf57591db10222d7fc643b6b5c5950d57a414f874c587be88151259",
        "locator": "{\"pdf_page_1_based\":6,\"journal_page\":5,\"table\":\"Table III\"}",
        "lineage": "su2019_full_gamma_surface_DFT_Pt",
        "compatibility_class": "Pt:usfe:0K:PBE:normal_only:NM",
        "exclusion_reason": "",
        "protocol": "12-layer slab with 8 Angstrom vacuum; top/bottom two layers fixed and middle eight relaxed only along the fault normal; 101x65 displacement grid",
        "magnetic_state": "non-spin-polarized"
    },
    "liu2025_al_usfe": {
        "value": 189.4,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.3390/ma18030485",
        "source_url": "https://pdfs.semanticscholar.org/a043/b68ed58ea15683558fae5df3df886d68ed5c.pdf",
        "file_sha256": "c7404cb18b0aee15dec77e78a5afcf7e1087fb5765af97cc20ca32e0538a84d0",
        "locator": "{\"pdf_page_1_based\":4,\"table\":\"Table 1\"}",
        "lineage": "liu2025_anti_alias_DFT_Al",
        "compatibility_class": "",
        "exclusion_reason": "Relaxation/magnetic contract does not match the normal-only emulator.",
        "protocol": "15-layer, 9-atoms-per-layer supercell; all atoms completely relaxed to force <= 0.01 eV/Angstrom",
        "magnetic_state": "not reported; Al nonmagnetic"
    },
    "tu2019_fe_usfe": {
        "value": 956,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1016/j.commatsci.2018.12.013",
        "source_url": "https://sites.gc.sjtu.edu.cn/hong-zhu/wp-content/uploads/sites/8/2020/10/pdf-23.pdf",
        "file_sha256": "63db4e97f1520916d3dbfb4b67a133cef989e15b886a60d25bab912b1a50f628",
        "locator": "{\"pdf_page_1_based\":6,\"journal_page\":362,\"table\":\"Table 1\"}",
        "lineage": "tu2019_high_throughput_CI_NEB_Fe",
        "compatibility_class": "",
        "exclusion_reason": "Relaxation/magnetic contract does not match the normal-only emulator.",
        "protocol": "CI-NEB MEP with endpoint force tolerance 10 meV/Angstrom, image force tolerance 30 meV/Angstrom, 12 atomic layers and 15 Angstrom vacuum; not normal-only",
        "magnetic_state": "not stated in the primary methods; do not label the Fe result ferromagnetic without an additional source check"
    },
    "tu2019_mo_usfe": {
        "value": 1404,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1016/j.commatsci.2018.12.013",
        "source_url": "https://sites.gc.sjtu.edu.cn/hong-zhu/wp-content/uploads/sites/8/2020/10/pdf-23.pdf",
        "file_sha256": "63db4e97f1520916d3dbfb4b67a133cef989e15b886a60d25bab912b1a50f628",
        "locator": "{\"pdf_page_1_based\":6,\"journal_page\":362,\"table\":\"Table 1\"}",
        "lineage": "tu2019_high_throughput_CI_NEB_Mo",
        "compatibility_class": "",
        "exclusion_reason": "Relaxation/magnetic contract does not match the normal-only emulator.",
        "protocol": "CI-NEB MEP with endpoint force tolerance 10 meV/Angstrom, image force tolerance 30 meV/Angstrom, 12 atomic layers and 15 Angstrom vacuum; not normal-only",
        "magnetic_state": "not stated in the primary methods; do not label the Fe result ferromagnetic without an additional source check"
    },
    "tu2019_ta_usfe": {
        "value": 723,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1016/j.commatsci.2018.12.013",
        "source_url": "https://sites.gc.sjtu.edu.cn/hong-zhu/wp-content/uploads/sites/8/2020/10/pdf-23.pdf",
        "file_sha256": "63db4e97f1520916d3dbfb4b67a133cef989e15b886a60d25bab912b1a50f628",
        "locator": "{\"pdf_page_1_based\":6,\"journal_page\":362,\"table\":\"Table 1\"}",
        "lineage": "tu2019_high_throughput_CI_NEB_Ta",
        "compatibility_class": "",
        "exclusion_reason": "Relaxation/magnetic contract does not match the normal-only emulator.",
        "protocol": "CI-NEB MEP with endpoint force tolerance 10 meV/Angstrom, image force tolerance 30 meV/Angstrom, 12 atomic layers and 15 Angstrom vacuum; not normal-only",
        "magnetic_state": "not stated in the primary methods; do not label the Fe result ferromagnetic without an additional source check"
    },
    "tu2019_w_usfe": {
        "value": 1674,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1016/j.commatsci.2018.12.013",
        "source_url": "https://sites.gc.sjtu.edu.cn/hong-zhu/wp-content/uploads/sites/8/2020/10/pdf-23.pdf",
        "file_sha256": "63db4e97f1520916d3dbfb4b67a133cef989e15b886a60d25bab912b1a50f628",
        "locator": "{\"pdf_page_1_based\":6,\"journal_page\":362,\"table\":\"Table 1\"}",
        "lineage": "tu2019_high_throughput_CI_NEB_W",
        "compatibility_class": "",
        "exclusion_reason": "Relaxation/magnetic contract does not match the normal-only emulator.",
        "protocol": "CI-NEB MEP with endpoint force tolerance 10 meV/Angstrom, image force tolerance 30 meV/Angstrom, 12 atomic layers and 15 Angstrom vacuum; not normal-only",
        "magnetic_state": "not stated in the primary methods; do not label the Fe result ferromagnetic without an additional source check"
    },
    "xu2020_cr_usfe": {
        "value": 1489.65,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1016/j.jmps.2020.104017",
        "source_url": "https://shuozhixu.github.io/publications/pf/xu_pfdd.fr.source.bcc_jmps.2020.pdf",
        "file_sha256": "b41bb5b74a20c53e6c8ec80de64f61d9c99f3c085b09b5a39c432e1446b3ee1d",
        "locator": "{\"pdf_page_1_based\":7,\"journal_page\":7,\"table\":\"Table 4\"}",
        "lineage": "xu2020_normal_only_slab_DFT_Cr",
        "compatibility_class": "Cr:usfe:0K:PBE:normal_only:AFM",
        "exclusion_reason": "",
        "protocol": "12-layer (110) slab, 12 Angstrom vacuum, top/bottom two layers fixed and middle atoms relaxed only along the plane normal; 41 displacements",
        "magnetic_state": "antiferromagnetic (AFM); CrNM also reported separately"
    },
    "xu2020_mo_usfe": {
        "value": 1443.39,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1016/j.jmps.2020.104017",
        "source_url": "https://shuozhixu.github.io/publications/pf/xu_pfdd.fr.source.bcc_jmps.2020.pdf",
        "file_sha256": "b41bb5b74a20c53e6c8ec80de64f61d9c99f3c085b09b5a39c432e1446b3ee1d",
        "locator": "{\"pdf_page_1_based\":7,\"journal_page\":7,\"table\":\"Table 4\"}",
        "lineage": "xu2020_normal_only_slab_DFT_Mo",
        "compatibility_class": "Mo:usfe:0K:PBE:normal_only:NM",
        "exclusion_reason": "",
        "protocol": "12-layer (110) slab, 12 Angstrom vacuum, top/bottom two layers fixed and middle atoms relaxed only along the plane normal; 41 displacements",
        "magnetic_state": "nonmagnetic assumption not explicitly contrasted; no spin-polarization reported"
    },
    "xu2020_ta_usfe": {
        "value": 724.46,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1016/j.jmps.2020.104017",
        "source_url": "https://shuozhixu.github.io/publications/pf/xu_pfdd.fr.source.bcc_jmps.2020.pdf",
        "file_sha256": "b41bb5b74a20c53e6c8ec80de64f61d9c99f3c085b09b5a39c432e1446b3ee1d",
        "locator": "{\"pdf_page_1_based\":7,\"journal_page\":7,\"table\":\"Table 4\"}",
        "lineage": "xu2020_normal_only_slab_DFT_Ta",
        "compatibility_class": "Ta:usfe:0K:PBE:normal_only:NM",
        "exclusion_reason": "",
        "protocol": "12-layer (110) slab, 12 Angstrom vacuum, top/bottom two layers fixed and middle atoms relaxed only along the plane normal; 41 displacements",
        "magnetic_state": "nonmagnetic assumption not explicitly contrasted; no spin-polarization reported"
    },
    "xu2020_w_usfe": {
        "value": 1772.74,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1016/j.jmps.2020.104017",
        "source_url": "https://shuozhixu.github.io/publications/pf/xu_pfdd.fr.source.bcc_jmps.2020.pdf",
        "file_sha256": "b41bb5b74a20c53e6c8ec80de64f61d9c99f3c085b09b5a39c432e1446b3ee1d",
        "locator": "{\"pdf_page_1_based\":7,\"journal_page\":7,\"table\":\"Table 4\"}",
        "lineage": "xu2020_normal_only_slab_DFT_W",
        "compatibility_class": "W:usfe:0K:PBE:normal_only:NM",
        "exclusion_reason": "",
        "protocol": "12-layer (110) slab, 12 Angstrom vacuum, top/bottom two layers fixed and middle atoms relaxed only along the plane normal; 41 displacements",
        "magnetic_state": "nonmagnetic assumption not explicitly contrasted; no spin-polarization reported"
    },
    "yan2004_fe_usfe": {
        "value": 470,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1103/PhysRevB.70.174105",
        "source_url": "https://journals.aps.org/prb/pdf/10.1103/PhysRevB.70.174105",
        "file_sha256": "4e3c2cb684f73c73a3d51b47a95330340323c4d663b136392616b0bc1a0150c7",
        "locator": "{\"pdf_page_1_based\":3,\"journal_page\":\"174105-3\",\"table\":\"Table I\"}",
        "lineage": "yan2004_unrelaxed_spin_state_comparison_Fe",
        "compatibility_class": "",
        "exclusion_reason": "Relaxation/magnetic contract does not match the normal-only emulator.",
        "protocol": "rigid/unrelaxed slab gamma line; paper states no structural optimization",
        "magnetic_state": "SGGA spin-polarized; paper explains SGGA predicts ferromagnetic bcc Fe and reports strong spin-state sensitivity"
    },
    "su2019_ag_isfe": {
        "value": 14.49,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1063/1.5115282",
        "source_url": "https://shuozhixu.github.io/publications/dft/su_dft.gamma.surface_jap.2019.pdf",
        "file_sha256": "1e621b5d2bf57591db10222d7fc643b6b5c5950d57a414f874c587be88151259",
        "locator": "{\"pdf_page_1_based\":6,\"journal_page\":5,\"table\":\"Table III\"}",
        "lineage": "su2019_full_gamma_surface_DFT_Ag",
        "compatibility_class": "Ag:isfe:0K:PBE:normal_only:NM",
        "exclusion_reason": "",
        "protocol": "12-layer slab with 8 Angstrom vacuum; top/bottom two layers fixed and middle eight relaxed only along the fault normal; 101x65 displacement grid",
        "magnetic_state": "non-spin-polarized"
    },
    "su2019_au_isfe": {
        "value": 26.79,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1063/1.5115282",
        "source_url": "https://shuozhixu.github.io/publications/dft/su_dft.gamma.surface_jap.2019.pdf",
        "file_sha256": "1e621b5d2bf57591db10222d7fc643b6b5c5950d57a414f874c587be88151259",
        "locator": "{\"pdf_page_1_based\":6,\"journal_page\":5,\"table\":\"Table III\"}",
        "lineage": "su2019_full_gamma_surface_DFT_Au",
        "compatibility_class": "Au:isfe:0K:PBE:normal_only:NM",
        "exclusion_reason": "",
        "protocol": "12-layer slab with 8 Angstrom vacuum; top/bottom two layers fixed and middle eight relaxed only along the fault normal; 101x65 displacement grid",
        "magnetic_state": "non-spin-polarized"
    },
    "su2019_cu_isfe": {
        "value": 41.83,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1063/1.5115282",
        "source_url": "https://shuozhixu.github.io/publications/dft/su_dft.gamma.surface_jap.2019.pdf",
        "file_sha256": "1e621b5d2bf57591db10222d7fc643b6b5c5950d57a414f874c587be88151259",
        "locator": "{\"pdf_page_1_based\":6,\"journal_page\":5,\"table\":\"Table III\"}",
        "lineage": "su2019_full_gamma_surface_DFT_Cu",
        "compatibility_class": "Cu:isfe:0K:PBE:normal_only:NM",
        "exclusion_reason": "",
        "protocol": "12-layer slab with 8 Angstrom vacuum; top/bottom two layers fixed and middle eight relaxed only along the fault normal; 101x65 displacement grid",
        "magnetic_state": "non-spin-polarized"
    },
    "su2019_ni_isfe": {
        "value": 152.13,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1063/1.5115282",
        "source_url": "https://shuozhixu.github.io/publications/dft/su_dft.gamma.surface_jap.2019.pdf",
        "file_sha256": "1e621b5d2bf57591db10222d7fc643b6b5c5950d57a414f874c587be88151259",
        "locator": "{\"pdf_page_1_based\":6,\"journal_page\":5,\"table\":\"Table III\"}",
        "lineage": "su2019_full_gamma_surface_DFT_Ni",
        "compatibility_class": "Ni:isfe:0K:PBE:normal_only:FM",
        "exclusion_reason": "",
        "protocol": "12-layer slab with 8 Angstrom vacuum; top/bottom two layers fixed and middle eight relaxed only along the fault normal; 101x65 displacement grid",
        "magnetic_state": "spin-polarized ferromagnetic; NiNM also reported"
    },
    "su2019_pd_isfe": {
        "value": 135.54,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1063/1.5115282",
        "source_url": "https://shuozhixu.github.io/publications/dft/su_dft.gamma.surface_jap.2019.pdf",
        "file_sha256": "1e621b5d2bf57591db10222d7fc643b6b5c5950d57a414f874c587be88151259",
        "locator": "{\"pdf_page_1_based\":6,\"journal_page\":5,\"table\":\"Table III\"}",
        "lineage": "su2019_full_gamma_surface_DFT_Pd",
        "compatibility_class": "Pd:isfe:0K:PBE:normal_only:NM",
        "exclusion_reason": "",
        "protocol": "12-layer slab with 8 Angstrom vacuum; top/bottom two layers fixed and middle eight relaxed only along the fault normal; 101x65 displacement grid",
        "magnetic_state": "non-spin-polarized"
    },
    "su2019_pt_isfe": {
        "value": 280.87,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_verified",
        "doi": "https://doi.org/10.1063/1.5115282",
        "source_url": "https://shuozhixu.github.io/publications/dft/su_dft.gamma.surface_jap.2019.pdf",
        "file_sha256": "1e621b5d2bf57591db10222d7fc643b6b5c5950d57a414f874c587be88151259",
        "locator": "{\"pdf_page_1_based\":6,\"journal_page\":5,\"table\":\"Table III\"}",
        "lineage": "su2019_full_gamma_surface_DFT_Pt",
        "compatibility_class": "Pt:isfe:0K:PBE:normal_only:NM",
        "exclusion_reason": "",
        "protocol": "12-layer slab with 8 Angstrom vacuum; top/bottom two layers fixed and middle eight relaxed only along the fault normal; 101x65 displacement grid",
        "magnetic_state": "non-spin-polarized"
    }
}


# HCP audit: verified_hcp_records.json; unmatched protocols remain report-only.
_PRIMARY_AUDIT.update({
    "liu2016_mg_usfe": {
        "value": 95.8,
        "primary_verified": True,
        "verification_status": "primary_numeric_and_geometry_verified; relaxation_class_unresolved",
        "doi": "https://doi.org/10.1155/2016/7365906",
        "source_url": "https://onlinelibrary.wiley.com/doi/pdf/10.1155/2016/7365906",
        "file_sha256": "",
        "locator": "{\"pdf_page_1_based\":5,\"table\":\"Table 2\",\"figure\":\"Fig. 3/4\",\"web_sections\":\"2.1, Fig. 3 description, Table 2\"}",
        "lineage": "liu2016_mg_gpfes",
        "compatibility_class": "",
        "exclusion_reason": "The source is often transcribed as normal-only, but that is not explicit in the accessible methods text; no inference is promoted to eligibility.",
        "protocol": "unknown from accessible primary text; force convergence is stated for all atomic sites, but the per-displacement in-plane/normal constraints are not stated",
        "magnetic_state": "NM for pure Mg; authors compare spin/nonspin for MgEr and use nonpolarized calculations"
    },
    "liu2016_mg_isfe": {
        "value": 33.5,
        "primary_verified": True,
        "verification_status": "primary_numeric_and_geometry_verified; relaxation_class_unresolved",
        "doi": "https://doi.org/10.1155/2016/7365906",
        "source_url": "https://onlinelibrary.wiley.com/doi/pdf/10.1155/2016/7365906",
        "file_sha256": "",
        "locator": "{\"pdf_page_1_based\":5,\"table\":\"Table 2\",\"figure\":\"Fig. 3/4\",\"web_sections\":\"2.1, Fig. 3 description, Table 2\"}",
        "lineage": "liu2016_mg_gpfes",
        "compatibility_class": "",
        "exclusion_reason": "The source is often transcribed as normal-only, but that is not explicit in the accessible methods text; no inference is promoted to eligibility.",
        "protocol": "unknown from accessible primary text; force convergence is stated for all atomic sites, but the per-displacement in-plane/normal constraints are not stated",
        "magnetic_state": "NM for pure Mg; authors compare spin/nonspin for MgEr and use nonpolarized calculations"
    },
    "wu2024_mg_usfe": {
        "value": 93.8,
        "primary_verified": True,
        "verification_status": "primary_numeric_path_and_methods_verified",
        "doi": "https://doi.org/10.1038/s41598-024-75299-z",
        "source_url": "https://www.nature.com/articles/s41598-024-75299-z.pdf",
        "file_sha256": "ba6be45138f56a559558fe383db7bfc5b28cf8844c5e5bb091b80a032f08e05c",
        "locator": "{\"pdf_page_1_based\":5,\"figure\":\"Fig. 2\",\"methods_locator\":\"Methods, First-principles calculations, PDF p. 5\"}",
        "lineage": "wu2024_mg_gsfe",
        "compatibility_class": "Mg:usfe:0K:PW91:normal_only:NM",
        "exclusion_reason": "",
        "protocol": "normal_only: all lattice vectors/positions first fully relaxed; during GSFE lattice vectors/volume fixed and atom positions relaxed only vertical to glide plane",
        "magnetic_state": "NM/nonmagnetic Mg"
    },
    "wu2024_mg_isfe": {
        "value": 36.4,
        "primary_verified": True,
        "verification_status": "primary_numeric_path_and_methods_verified",
        "doi": "https://doi.org/10.1038/s41598-024-75299-z",
        "source_url": "https://www.nature.com/articles/s41598-024-75299-z.pdf",
        "file_sha256": "ba6be45138f56a559558fe383db7bfc5b28cf8844c5e5bb091b80a032f08e05c",
        "locator": "{\"pdf_page_1_based\":5,\"figure\":\"Fig. 2\",\"methods_locator\":\"Methods, First-principles calculations, PDF p. 5\"}",
        "lineage": "wu2024_mg_gsfe",
        "compatibility_class": "Mg:isfe:0K:PW91:normal_only:NM",
        "exclusion_reason": "",
        "protocol": "normal_only: all lattice vectors/positions first fully relaxed; during GSFE lattice vectors/volume fixed and atom positions relaxed only vertical to glide plane",
        "magnetic_state": "NM/nonmagnetic Mg"
    },
    "qiu2023_mg_isfe": {
        "value": 32.5,
        "primary_verified": True,
        "verification_status": "primary_numeric_and_relaxation_verified; exact_four-index_direction_unresolved",
        "doi": "https://doi.org/10.1002/adem.202300049",
        "source_url": "https://advanced.onlinelibrary.wiley.com/doi/pdf/10.1002/adem.202300049",
        "file_sha256": "",
        "locator": "{\"pdf_page_1_based\":null,\"table\":\"Table 1\",\"figure\":\"Fig. 2\",\"web_sections\":\"2 Methodology and 3 Results and Discussion\"}",
        "lineage": "qiu2023_mg_binary_gsfe",
        "compatibility_class": "",
        "exclusion_reason": "Do not treat the generic basal b/3 wording as an exact path match without recovering the figure or author data.",
        "protocol": "normal_only for GSFE: shifted upper half followed by relaxation normal to fault; source also states internal coordinates and cell shape fully relaxed for baseline calculations",
        "magnetic_state": "not reported; elemental Mg treated as nonmagnetic"
    },
    "yang2022_ti_usfe": {
        "value": 411,
        "primary_verified": True,
        "verification_status": "primary_numeric_path_and_methods_verified",
        "doi": "https://doi.org/10.3390/met12101607",
        "source_url": "https://mdpi-res.com/d_attachment/metals/metals-12-01607/article_deploy/metals-12-01607-v2.pdf",
        "file_sha256": "dd9d3a01049861d0e1631c196526af1a462200a412b93689b74fcf72b8e7a639",
        "locator": "{\"pdf_page_1_based\":10,\"figure\":\"Fig. 9\",\"methods_page_1_based\":3}",
        "lineage": "yu2022_ti_interstitial_gsfe",
        "compatibility_class": "Ti:usfe:0K:PBE:normal_only:NM",
        "exclusion_reason": "",
        "protocol": "normal_only: during GSFE only atoms in the upper half are shifted and atoms are allowed to relax in z direction; full periodic boundary",
        "magnetic_state": "not reported; elemental Ti treated as nonmagnetic"
    },
    "yang2022_ti_isfe": {
        "value": 309,
        "primary_verified": True,
        "verification_status": "primary_numeric_path_and_methods_verified",
        "doi": "https://doi.org/10.3390/met12101607",
        "source_url": "https://mdpi-res.com/d_attachment/metals/metals-12-01607/article_deploy/metals-12-01607-v2.pdf",
        "file_sha256": "dd9d3a01049861d0e1631c196526af1a462200a412b93689b74fcf72b8e7a639",
        "locator": "{\"pdf_page_1_based\":10,\"figure\":\"Fig. 9\",\"methods_page_1_based\":3}",
        "lineage": "yu2022_ti_interstitial_gsfe",
        "compatibility_class": "Ti:isfe:0K:PBE:normal_only:NM",
        "exclusion_reason": "",
        "protocol": "normal_only: during GSFE only atoms in the upper half are shifted and atoms are allowed to relax in z direction; full periodic boundary",
        "magnetic_state": "not reported; elemental Ti treated as nonmagnetic"
    },
    "kwasniak2016_ti_usfe": {
        "value": 401,
        "primary_verified": False,
        "verification_status": "protocol_verified_from_primary_abstract; numeric_values_registry_transcribed_not_primary_table_verified",
        "doi": "https://doi.org/10.1016/j.actamat.2015.09.041",
        "source_url": "https://doi.org/10.1016/j.actamat.2015.09.041",
        "file_sha256": "",
        "locator": "{\"pdf_page_1_based\":null,\"journal_page\":308,\"table\":\"Table 1 (registry-transcribed; primary PDF not obtained in this pass)\"}",
        "lineage": "kwasniak2016_ti_neb",
        "compatibility_class": "",
        "exclusion_reason": "Direct primary PDF and Table 1 extraction remain unresolved; values must not be presented as newly PDF-verified.",
        "protocol": "full_ionic/NEB_MEP; abstract and bibliographic record state full atomic relaxation and True minimum-energy path",
        "magnetic_state": "not reported; Ti nonmagnetic"
    },
    "kwasniak2016_ti_isfe": {
        "value": 306,
        "primary_verified": False,
        "verification_status": "protocol_verified_from_primary_abstract; numeric_values_registry_transcribed_not_primary_table_verified",
        "doi": "https://doi.org/10.1016/j.actamat.2015.09.041",
        "source_url": "https://doi.org/10.1016/j.actamat.2015.09.041",
        "file_sha256": "",
        "locator": "{\"pdf_page_1_based\":null,\"journal_page\":308,\"table\":\"Table 1 (registry-transcribed; primary PDF not obtained in this pass)\"}",
        "lineage": "kwasniak2016_ti_neb",
        "compatibility_class": "",
        "exclusion_reason": "Direct primary PDF and Table 1 extraction remain unresolved; values must not be presented as newly PDF-verified.",
        "protocol": "full_ionic/NEB_MEP; abstract and bibliographic record state full atomic relaxation and True minimum-energy path",
        "magnetic_state": "not reported; Ti nonmagnetic"
    },
    "liyanage2024_zr_usfe": {
        "value": 271,
        "primary_verified": True,
        "verification_status": "primary_2024_table_verified; same numeric DFT lineage as Liyanage2022 independently verified",
        "doi": "https://doi.org/10.1016/j.jnucmat.2024.155341",
        "source_url": "https://infoscience.epfl.ch/server/api/core/bitstreams/f5a8d53f-3ee0-44cf-9f51-e6ffee01af06/content",
        "file_sha256": "c6b2682acb510bc6bc3ad660f722c9cf0aa30bc7dafd912ecdb0b79ed91754d9",
        "locator": "{\"pdf_page_1_based\":6,\"table\":\"Table 1\",\"figure\":\"Fig. 7\"}",
        "lineage": "liyanage2022_zr_nnp_training_dft",
        "compatibility_class": "",
        "exclusion_reason": "Do not count as an independent mate or use alongside Liyanage2022 to form sigma; both are the same DFT training lineage.",
        "protocol": "unknown pointwise; stable-fault DFT values are inherited from the 2022 Zr DFT training lineage, which explicitly calls stable faults fully relaxed",
        "magnetic_state": "not reported; Zr nonmagnetic"
    },
    "liyanage2024_zr_isfe": {
        "value": 215,
        "primary_verified": True,
        "verification_status": "primary_2024_table_verified; same numeric DFT lineage as Liyanage2022 independently verified",
        "doi": "https://doi.org/10.1016/j.jnucmat.2024.155341",
        "source_url": "https://infoscience.epfl.ch/server/api/core/bitstreams/f5a8d53f-3ee0-44cf-9f51-e6ffee01af06/content",
        "file_sha256": "c6b2682acb510bc6bc3ad660f722c9cf0aa30bc7dafd912ecdb0b79ed91754d9",
        "locator": "{\"pdf_page_1_based\":6,\"table\":\"Table 1\",\"figure\":\"Fig. 7\"}",
        "lineage": "liyanage2022_zr_nnp_training_dft",
        "compatibility_class": "",
        "exclusion_reason": "Do not count as an independent mate or use alongside Liyanage2022 to form sigma; both are the same DFT training lineage.",
        "protocol": "unknown pointwise; stable-fault DFT values are inherited from the 2022 Zr DFT training lineage, which explicitly calls stable faults fully relaxed",
        "magnetic_state": "not reported; Zr nonmagnetic"
    },
    "zong2018_zr_isfe_secondary": {
        "value": 201,
        "primary_verified": False,
        "verification_status": "DOI_identity_and_numeric_transcription_verified; primary DFT lineage/value attribution unresolved",
        "doi": "https://doi.org/10.1038/s41524-018-0103-x",
        "source_url": "https://www.nature.com/articles/s41524-018-0103-x.pdf",
        "file_sha256": "560f7e1f8ef005a2c0e327e08ef98546a3c04c381cd28bf17ff58b9ebb2f1ac5",
        "locator": "{\"pdf_page_1_based\":5,\"text_locator\":\"Discussion, paragraph beginning 'There are three possible faults on the basal plane'\"}",
        "lineage": "unresolved_secondary",
        "compatibility_class": "",
        "exclusion_reason": "Zong reports ML 205.5 mJ/m2 close to a DFT counterpart 201.0 mJ/m2 and cites Hou et al.; the cited Hou primary preprint reports a pure-Zr <10-10> maximum near 276 mJ/m2, so the 201.0 comparator needs source reconciliation before use.",
        "protocol": "unknown for the cited DFT comparator",
        "magnetic_state": "not reported"
    }
})


# Verified experimental-column transcription is NOT a primary measurement.
_PRIMARY_AUDIT.update({
    "hartford1998_ag_isfe": {
        "value": 16,
        "primary_verified": False,
        "verification_status": "verified_table_identity_and_values; verified_as_compilation; original measurement records and uncertainties not resolved",
        "doi": "https://doi.org/10.1103/PhysRevB.58.2487",
        "source_url": "https://harvest.aps.org/v2/journals/articles/10.1103/PhysRevB.58.2487/fulltext",
        "file_sha256": "529a57b6671b4aa5b849e48f6a9fda2aa069d5a334361cf94e632826c96fe42f",
        "locator": "{\"pdf_page_1_based\":3,\"journal_page\":2489,\"table\":\"Table I\",\"column\":\"gamma_ISF, expt.\"}",
        "lineage": "hirth_lothe_1982_compilation (Hartford reference 4)",
        "compatibility_class": "",
        "exclusion_reason": "report_only; no independent experimental replicate and no matched normal-only 0 K protocol",
        "protocol": "Secondary experimental compilation/review; original measurement conditions and uncertainty unresolved.",
        "magnetic_state": "Not specified for the compiled experimental column.",
        "temperature": "Not specified for the compiled experimental column; do not treat it as a 0 K value.",
        "evidence": "secondary_experimental_compilation"
    },
    "hartford1998_al_isfe": {
        "value": 166,
        "primary_verified": False,
        "verification_status": "verified_table_identity_and_values; verified_as_compilation; original measurement records and uncertainties not resolved",
        "doi": "https://doi.org/10.1103/PhysRevB.58.2487",
        "source_url": "https://harvest.aps.org/v2/journals/articles/10.1103/PhysRevB.58.2487/fulltext",
        "file_sha256": "529a57b6671b4aa5b849e48f6a9fda2aa069d5a334361cf94e632826c96fe42f",
        "locator": "{\"pdf_page_1_based\":3,\"journal_page\":2489,\"table\":\"Table I\",\"column\":\"gamma_ISF, expt.\"}",
        "lineage": "hirth_lothe_1982_compilation (Hartford reference 4)",
        "compatibility_class": "",
        "exclusion_reason": "report_only; no independent experimental replicate and no matched normal-only 0 K protocol",
        "protocol": "Secondary experimental compilation/review; original measurement conditions and uncertainty unresolved.",
        "magnetic_state": "Not specified for the compiled experimental column.",
        "temperature": "Not specified for the compiled experimental column; do not treat it as a 0 K value.",
        "evidence": "secondary_experimental_compilation"
    },
    "hartford1998_cu_isfe": {
        "value": 45,
        "primary_verified": False,
        "verification_status": "verified_table_identity_and_values; verified_as_compilation; original measurement records and uncertainties not resolved",
        "doi": "https://doi.org/10.1103/PhysRevB.58.2487",
        "source_url": "https://harvest.aps.org/v2/journals/articles/10.1103/PhysRevB.58.2487/fulltext",
        "file_sha256": "529a57b6671b4aa5b849e48f6a9fda2aa069d5a334361cf94e632826c96fe42f",
        "locator": "{\"pdf_page_1_based\":3,\"journal_page\":2489,\"table\":\"Table I\",\"column\":\"gamma_ISF, expt.\"}",
        "lineage": "hirth_lothe_1982_compilation (Hartford reference 4)",
        "compatibility_class": "",
        "exclusion_reason": "report_only; no independent experimental replicate and no matched normal-only 0 K protocol",
        "protocol": "Secondary experimental compilation/review; original measurement conditions and uncertainty unresolved.",
        "magnetic_state": "Not specified for the compiled experimental column.",
        "temperature": "Not specified for the compiled experimental column; do not treat it as a 0 K value.",
        "evidence": "secondary_experimental_compilation"
    },
    "hartford1998_ni_isfe": {
        "value": 125,
        "primary_verified": False,
        "verification_status": "verified_table_identity_and_values; verified_as_compilation; original measurement records and uncertainties not resolved",
        "doi": "https://doi.org/10.1103/PhysRevB.58.2487",
        "source_url": "https://harvest.aps.org/v2/journals/articles/10.1103/PhysRevB.58.2487/fulltext",
        "file_sha256": "529a57b6671b4aa5b849e48f6a9fda2aa069d5a334361cf94e632826c96fe42f",
        "locator": "{\"pdf_page_1_based\":3,\"journal_page\":2489,\"table\":\"Table I\",\"column\":\"gamma_ISF, expt.\"}",
        "lineage": "hirth_lothe_1982_compilation (Hartford reference 4)",
        "compatibility_class": "",
        "exclusion_reason": "report_only; no independent experimental replicate and no matched normal-only 0 K protocol",
        "protocol": "Secondary experimental compilation/review; original measurement conditions and uncertainty unresolved.",
        "magnetic_state": "Not specified for the compiled experimental column.",
        "temperature": "Not specified for the compiled experimental column; do not treat it as a 0 K value.",
        "evidence": "secondary_experimental_compilation"
    },
    "hartford1998_pd_isfe": {
        "value": 180,
        "primary_verified": False,
        "verification_status": "verified_table_identity_and_values; verified_as_compilation; original measurement records and uncertainties not resolved",
        "doi": "https://doi.org/10.1103/PhysRevB.58.2487",
        "source_url": "https://harvest.aps.org/v2/journals/articles/10.1103/PhysRevB.58.2487/fulltext",
        "file_sha256": "529a57b6671b4aa5b849e48f6a9fda2aa069d5a334361cf94e632826c96fe42f",
        "locator": "{\"pdf_page_1_based\":3,\"journal_page\":2489,\"table\":\"Table I\",\"column\":\"gamma_ISF, expt.\"}",
        "lineage": "hirth_lothe_1982_compilation (Hartford reference 4)",
        "compatibility_class": "",
        "exclusion_reason": "report_only; no independent experimental replicate and no matched normal-only 0 K protocol",
        "protocol": "Secondary experimental compilation/review; original measurement conditions and uncertainty unresolved.",
        "magnetic_state": "Not specified for the compiled experimental column.",
        "temperature": "Not specified for the compiled experimental column; do not treat it as a 0 K value.",
        "evidence": "secondary_experimental_compilation"
    },
    "li2016_pt_experimental_isfe": {
        "value": 322,
        "primary_verified": False,
        "verification_status": "verified_table_identity_and_value; verified_as_compilation; the cited Hirth-Lothe source is a book-level synthesis rather than a newly verified Pt measurement here",
        "doi": "https://doi.org/10.1088/0953-8984/28/39/395001",
        "source_url": "https://arxiv.org/pdf/1511.08634",
        "file_sha256": "78ac820a5f61455cf7e2d8c49ca28d7852bb9415ec6f24db29b3110cb867b2df",
        "locator": "{\"pdf_page_1_based\":11,\"table\":\"Table 3\",\"row\":\"Expt.\",\"column\":\"Pt\"}",
        "lineage": "hirth_lothe_1982_compilation (Li et al. Table 3 reference 39)",
        "compatibility_class": "",
        "exclusion_reason": "report_only; cannot be used as an independent experimental sigma source",
        "protocol": "Secondary experimental compilation/review; original measurement conditions and uncertainty unresolved.",
        "magnetic_state": "Not specified for the compiled Pt experimental entry.",
        "temperature": "Not specified for the compiled experimental entry; do not treat it as a 0 K value.",
        "evidence": "secondary_experimental_compilation"
    },
    "partridge1967_ti_isfe": {
        "value": 300,
        "primary_verified": False,
        "verification_status": "verified_in_Kwasniak_Table_1_transcription; review_identity_verified; original experimental paper, specimen/temperature, uncertainty, and exact Partridge table page unresolved",
        "doi": "https://doi.org/10.1179/mtlr.1967.12.1.169",
        "source_url": "https://journals.sagepub.com/doi/pdf/10.1179/mtlr.1967.12.1.169",
        "file_sha256": "",
        "locator": "{\"source\":\"P. Kwasniak, H. Garbacz and K. J. Kurzydłowski, Acta Materialia 102, 304-314 (2016)\",\"doi\":\"10.1016/j.actamat.2015.09.041\",\"direct_url\":\"https://www.researchgate.net/publication/282666538_Solid_solution_strengthening_of_hexagonal_titanium_alloys_Restoring_forces_and_stacking_faults_calculated_from_first_principles\",\"pdf_page_1_based\":4,\"journal_page\":307,\"table\":\"Table 1\",\"row\":\"<a> basal Ti\",\"entry\":\"300 exp [44]\",\"reference_44\":\"P. G. Partridge, The crystallography and deformation modes of hexagonal close-packed metals, Metallurgical Reviews 12, 169 (1967).\"}",
        "lineage": "partridge1967_review_compilation; original measurement lineage unresolved",
        "compatibility_class": "",
        "exclusion_reason": "report_only; do not count Partridge/Kwasniak as an independent compatible pair",
        "protocol": "Secondary experimental compilation/review; original measurement conditions and uncertainty unresolved.",
        "magnetic_state": "Not applicable/not specified for the review entry.",
        "temperature": "Not specified in the Partridge-derived entry; registry wording should not imply a 0 K value.",
        "evidence": "secondary_experimental_compilation"
    }
})


# Fresh primary extraction: Zhang, Cao, Zhang, Yang and Hu, JMRT 22 (2023),
# 3413-3422. Only Table 1's OWN VASP results count as independent of Xu 2020;
# its VASP[52] comparison column repeats Xu and is deliberately not imported.
# Scope: descriptive between-study PBE scatter, NOT total physical uncertainty.
for _metal, _value in (("Mo", 1425.0), ("Ta", 726.0), ("W", 1786.0)):
    _PRIMARY_AUDIT[f"zhang2023_{_metal.lower()}_usfe"] = {
        "value": _value,
        "primary_verified": True,
        "verification_status": "primary_table_and_methods_visually_verified_20260921",
        "doi": "https://doi.org/10.1016/j.jmrt.2022.12.162",
        "source_url": "https://www.sciencedirect.com/science/article/pii/S2238785422020440",
        "file_sha256": "169df7161ea41320f8178b0ba9a3c4f9f262d7dd226e7bb29c2693740747ba1b",
        "locator": ('{"pdf_page_1_based":5,"journal_page":3417,"table":"Table 1",'
                    '"column":"This work, VASP, (110)","methods_pages":[2,4]}'),
        "lineage": f"zhang2023_own_vasp_{_metal.lower()}",
        "compatibility_class": f"{_metal}:usfe:0K:PBE:normal_only:NM",
        "exclusion_reason": "",
        "protocol": ("PBE/PAW VASP; periodic tilted supercell with normal c=4a<011> "
                     "for (110); in-plane ionic coordinates fixed during each "
                     "a/2<111> displacement, normal coordinates relaxed; "
                     "force threshold 1e-3 eV/Angstrom. Distinct finite-cell "
                     "realization from Xu's 12-layer vacuum slab; compare as "
                     "the same intended bulk normal-only observable, not "
                     "identical finite-cell calculations."),
        "magnetic_state": "NM; paper uses spin polarization for Fe only",
    }
del _metal, _value

# The pure-Mg numbers/path are verified, but the paper's Methods say PW91
# while Table 1 labels this work PBE (for solute/fault interaction energies).
# Do not assume the apparent discrepancy is resolved or pool it with PBE data.
for _kind in ("isfe", "usfe"):
    _PRIMARY_AUDIT[f"wu2024_mg_{_kind}"].update(
        verification_status="primary_numeric_path_verified; XC_label_ambiguity_pending",
        compatibility_class="",
        exclusion_reason=("Methods p.5 specify PW91; Table 1 p.6 labels this work "
                          "GGA-PBE. Pure-Mg values are retained but functional "
                          "identity is not certified for inter-reference pooling."))
del _kind


@dataclass(frozen=True)
class GSFEReference:
    """One independently identifiable literature value."""

    independent_id: str
    value: float
    evidence: str
    source: str
    doi: str
    temperature: str
    geometry: str
    protocol: str
    use_for_sigma: bool = True
    notes: str = ""
    primary_verified: bool = False
    verification_status: str = "pending_primary_verification"
    compatibility_class: str = ""
    source_url: str = ""
    file_sha256: str = ""
    locator: str = ""
    lineage: str = ""
    exclusion_reason: str = ""
    magnetic_state: str = "not reported"


def _matches_calculator_contract(compatibility_class: str, prediction_key: str) -> bool:
    """A mutually consistent pair must also match this 0 K normal-only model.

    Class fields are element:observable:temperature:XC:relaxation:magnetism.
    DFT functional strata stay separate; ambient experimental measurements
    need an explicit temperature-matched comparison before guard eligibility.
    Geometry/lineage/convergence are verified in the primary extraction audit.
    """
    fields = compatibility_class.split(":")
    if len(fields) != 6:
        return False
    metal, kind, temperature, xc, relaxation, magnetism = fields
    observable = {"gamma_usf_explicit": "usfe", "gamma_isf_explicit": "isfe"}.get(prediction_key)
    expected_magnetism = {"Fe": "FM", "Ni": "FM", "Cr": "AFM"}.get(metal, "NM")
    return (kind == observable and temperature == "0K" and bool(xc)
            and relaxation == "normal_only" and magnetism == expected_magnetism)


@dataclass(frozen=True)
class GSFETarget:
    name: str
    prediction_key: str
    value: float
    sigma_abs: Optional[float]
    unit: str
    evidence: str
    source: str
    doi: str
    temperature: str
    geometry: str
    uncertainty_basis: str
    notes: str
    preferred_reference_id: Optional[str]
    references: Tuple[GSFEReference, ...]
    guard_activation_hold: str = ""
    survey_values: Tuple[Tuple[float, str], ...] = ()

    @property
    def sigma_certified(self) -> bool:
        refs = [r for r in self.references if r.use_for_sigma]
        return (self.sigma_abs is not None and math.isfinite(self.sigma_abs)
                and self.sigma_abs > 0 and len(refs) >= 2
                and not self.survey_values
                and all(r.primary_verified and not r.exclusion_reason
                        and _matches_calculator_contract(r.compatibility_class, self.prediction_key)
                        for r in refs)
                and len({r.compatibility_class for r in refs}) == 1
                and len({r.lineage or r.independent_id for r in refs}) == len(refs)
                and self.sigma_abs == stdev(r.value for r in refs)
                and self.value == mean(r.value for r in refs))

    @property
    def guard_eligible(self) -> bool:
        return self.sigma_certified and not self.guard_activation_hold

    @property
    def sigma_reference_ids(self) -> Tuple[str, ...]:
        return tuple(r.independent_id for r in self.references if r.use_for_sigma)

    def record(self) -> Dict[str, object]:
        out = asdict(self)
        out["guard_eligible"] = self.guard_eligible
        out["sigma_certified"] = self.sigma_certified
        out["target_revision"] = GSFE_TARGET_REVISION
        out["guard_status_reason"] = self.guard_activation_hold or self.uncertainty_basis
        out["sigma_method"] = (
            "sample_standard_deviation_between_independent_literature_values"
            if self.sigma_certified else "validation_only_insufficient_references")
        out["sigma_scope"] = ("descriptive between-study scatter; not a confidence "
                              "interval, total physical uncertainty, or model-error allowance"
                              if self.sigma_certified else None)
        surveyed = [v for v, _ in self.survey_values]
        out["survey_sample_sd_report_only"] = stdev(surveyed) if len(surveyed) > 1 else None
        out["sigma_reference_ids"] = list(self.sigma_reference_ids)
        out["n_sigma_references"] = len(self.sigma_reference_ids)
        return out


def _ref(independent_id: str, value: float, evidence: str, source: str,
         doi: str, temperature: str, geometry: str, protocol: str,
         *, use_for_sigma: bool = True, notes: str = "") -> GSFEReference:
    audit = _PRIMARY_AUDIT.get(independent_id, {})
    if audit and (float(value) != audit["value"] or doi != audit["doi"]):
        raise ValueError(f"{independent_id}: registry value/DOI disagrees with primary extraction")
    metadata = {key: audit[key] for key in (
        "primary_verified", "verification_status", "compatibility_class", "source_url",
        "file_sha256", "locator", "lineage", "exclusion_reason", "magnetic_state") if key in audit}
    eligible = (use_for_sigma and audit.get("primary_verified", False)
                and bool(audit.get("compatibility_class"))
                and not audit.get("exclusion_reason"))
    metadata.setdefault("exclusion_reason", "Primary value/protocol verification incomplete.")
    return GSFEReference(
        independent_id=independent_id, value=float(value), evidence=audit.get("evidence", evidence),
        source=source, doi=doi, temperature=audit.get("temperature", temperature), geometry=geometry,
        protocol=audit.get("protocol", protocol), use_for_sigma=bool(eligible),
        notes=notes, **metadata)


def _target(name: str, prediction_key: str, geometry: str,
            references: Sequence[GSFEReference], *,
            preferred_reference_id: Optional[str] = None,
            notes: str = "") -> GSFETarget:
    refs = tuple(references)
    if not refs:
        raise ValueError(f"{name}: at least one literature reference is required")
    # A preferred experimental center cannot borrow the scatter of a DFT
    # stratum. Unknown/mixed methods are retained as evidence, never weights.
    preferred = next((r for r in refs if r.independent_id == preferred_reference_id), None)
    if preferred_reference_id is not None and preferred is None:
        raise ValueError(f"{name}: preferred reference is missing")
    eligible = [r for r in refs if r.use_for_sigma and r.primary_verified
                and _matches_calculator_contract(r.compatibility_class, prediction_key)
                and not r.exclusion_reason]
    groups = {r.compatibility_class for r in eligible}
    chosen_class = (preferred.compatibility_class if preferred is not None
                    else next(iter(groups)) if len(groups) == 1 else "")
    refs = tuple(replace(r, use_for_sigma=bool(
        r in eligible and chosen_class and r.compatibility_class == chosen_class))
                 for r in refs)
    contributors = [r for r in refs if r.use_for_sigma]
    ids = [r.lineage or r.independent_id for r in contributors]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{name}: duplicate independent sigma source: {ids}")

    sigma = stdev(r.value for r in contributors) if len(contributors) >= 2 else None
    if sigma is not None and (not math.isfinite(sigma) or sigma <= 0):
        sigma = None  # agreement to tabulated precision is not zero uncertainty
    if preferred_reference_id is None:
        centre = mean(r.value for r in contributors) if contributors else refs[0].value
        preferred = None
        evidence = "compatible_primary_DFT" if contributors else "report_only_unmatched_evidence"
        source = ("Mean of compatible verified primary values" if contributors
                  else "Report-only first historical reference; no matched target established")
        doi = "; ".join(dict.fromkeys(r.doi for r in contributors)) if contributors else refs[0].doi
        temperature = "as recorded per contributing reference"
    else:
        matches = [r for r in refs if r.independent_id == preferred_reference_id]
        if len(matches) != 1:
            raise ValueError(
                f"{name}: preferred reference {preferred_reference_id!r} is not unique")
        preferred = matches[0]
        centre = preferred.value
        evidence = preferred.evidence
        source = preferred.source
        doi = preferred.doi
        temperature = preferred.temperature

    if sigma is None:
        basis = (
            f"validation-only: {len(contributors)} independent, primary-verified, "
            "protocol-compatible value(s) in the center's stratum; no sigma was defined")
    else:
        basis = (
            "sample standard deviation (n-1) across independent, primary-verified, protocol-compatible "
            f"literature values {[(r.independent_id, r.value) for r in contributors]}; "
            "no numerical floor or user-chosen percentage")

    return GSFETarget(
        name=name, prediction_key=prediction_key, value=float(centre),
        sigma_abs=(float(sigma) if sigma is not None else None),
        unit="mJ/m^2", evidence=evidence, source=source, doi=doi,
        temperature=temperature, geometry=geometry, uncertainty_basis=basis,
        notes=notes, preferred_reference_id=(preferred.independent_id
                                              if preferred is not None else None),
        references=refs)


# ---------------------------------------------------------------------------
# Reusable primary literature records
# ---------------------------------------------------------------------------
_JIN_SOURCE = (
    "Jin et al., Scripta Materialia 64, 605-608 (2011), Table 1, "
    "CI-NEB DFT")
_JIN_DOI = "https://doi.org/10.1016/j.scriptamat.2010.11.033"
_JIN_PROTOCOL = (
    "CI-NEB DFT minimum-energy path; essentially unrestricted ionic relaxation; "
    "not the normal-only gamma-line convention")

_SU_SOURCE = (
    "Su et al., Journal of Applied Physics 126, 105112 (2019), Table III")
_SU_DOI = "https://doi.org/10.1063/1.5115282"
_SU_PROTOCOL = (
    "DFT 12-layer (111) slab with 8 Angstrom vacuum; outer four layers fixed "
    "and inner eight relaxed normal to the fault")

_HARTFORD_SOURCE = (
    "Hartford et al., Physical Review B 58, 2487 (1998), Table I experimental "
    "column compiled from Hirth and Lothe")
_HARTFORD_DOI = "https://doi.org/10.1103/PhysRevB.58.2487"


def _jin(metal: str, kind: str, value: float) -> GSFEReference:
    return _ref(
        f"jin2011_{metal.lower()}_{kind}", value, "primary_DFT", _JIN_SOURCE,
        _JIN_DOI, "0 K static", "fcc (111) a/6<112> leading-partial path",
        _JIN_PROTOCOL)


def _su(metal: str, kind: str, value: float) -> GSFEReference:
    return _ref(
        f"su2019_{metal.lower()}_{kind}", value, "primary_DFT", _SU_SOURCE,
        _SU_DOI, "0 K static", "fcc (111) a/6<112> leading-partial path",
        _SU_PROTOCOL,
        notes=("spin-polarized column" if metal == "Ni" else ""))


def _hartford(metal: str, value: float) -> GSFEReference:
    return _ref(
        f"hartford1998_{metal.lower()}_isfe", value,
        "experiment_compilation", _HARTFORD_SOURCE, _HARTFORD_DOI,
        "ambient / source compilation", "fcc intrinsic (111) fault",
        "experimental values tabulated for comparison with the authors' DFT")


_FCC_GEOMETRY = "fcc (111), leading a/6<112> partial from perfect lattice to ISF"
_BCC_GEOMETRY = "bcc (110), a/2<111> full-period gamma line"
_HCP_GEOMETRY = "hcp basal (0001), <10-10> path from perfect lattice to I2 fault"


def _zhang_bcc(metal: str, value: float) -> GSFEReference:
    return _ref(f"zhang2023_{metal.lower()}_usfe", value, "primary_DFT",
                "Zhang et al., Journal of Materials Research and Technology 22, "
                "3413-3422 (2023), Table 1, This work VASP (110)",
                "https://doi.org/10.1016/j.jmrt.2022.12.162", "0 K static",
                _BCC_GEOMETRY, "normal-only PBE/PAW periodic-supercell DFT")


# USFE: no direct experiment is normally available, so use the mean and sample
# scatter of geometry-matched primary DFT publications.
USFE_TARGETS: Dict[str, GSFETarget] = {
    "Ag": _target("unstable_stacking_fault_energy", "gamma_usf_explicit",
                  _FCC_GEOMETRY, (_jin("Ag", "usfe", 91.0),
                                  _su("Ag", "usfe", 92.01))),
    "Au": _target("unstable_stacking_fault_energy", "gamma_usf_explicit",
                  _FCC_GEOMETRY, (_jin("Au", "usfe", 68.0),
                                  _su("Au", "usfe", 76.68))),
    "Cu": _target("unstable_stacking_fault_energy", "gamma_usf_explicit",
                  _FCC_GEOMETRY, (_jin("Cu", "usfe", 158.0),
                                  _su("Cu", "usfe", 160.52))),
    "Ni": _target("unstable_stacking_fault_energy", "gamma_usf_explicit",
                  _FCC_GEOMETRY, (_jin("Ni", "usfe", 258.0),
                                  _su("Ni", "usfe", 300.89))),
    "Pd": _target("unstable_stacking_fault_energy", "gamma_usf_explicit",
                  _FCC_GEOMETRY, (_jin("Pd", "usfe", 202.0),
                                  _su("Pd", "usfe", 214.93))),
    "Pt": _target("unstable_stacking_fault_energy", "gamma_usf_explicit",
                  _FCC_GEOMETRY, (_jin("Pt", "usfe", 286.0),
                                  _su("Pt", "usfe", 297.92))),
    "Al": _target(
        "unstable_stacking_fault_energy", "gamma_usf_explicit", _FCC_GEOMETRY,
        (_jin("Al", "usfe", 140.0),
         _ref("liu2025_al_usfe", 189.4, "primary_DFT",
              "Liu, Han and Fan, Materials 18, 485 (2025), Table 1",
              "https://doi.org/10.3390/ma18030485", "0 K static",
              "fcc (111) a/6<112> leading-partial path",
              "periodic-supercell DFT with atomic relaxation"))),
    "Pb": _target(
        "unstable_stacking_fault_energy", "gamma_usf_explicit", _FCC_GEOMETRY,
        (_jin("Pb", "usfe", 55.0),),
        notes="One compatible primary value: archive for validation, never fit."),
    "Cr": _target(
        "unstable_stacking_fault_energy", "gamma_usf_explicit", _BCC_GEOMETRY,
        (_ref("xu2020_cr_usfe", 1489.65, "primary_AFM_DFT",
              "Xu et al., Journal of the Mechanics and Physics of Solids 141, "
              "104017 (2020)",
              "https://doi.org/10.1016/j.jmps.2020.104017", "0 K static",
              "bcc (110)[1 -1 1], full a/2<111> period; AFM reference",
              "AFM DFT gamma line"),),
        notes="One compatible primary value: archive for validation, never fit."),
    "Fe": _target(
        "unstable_stacking_fault_energy", "gamma_usf_explicit", _BCC_GEOMETRY,
        (_ref("tu2019_fe_usfe", 956.0, "primary_DFT_CI_NEB",
              "Tu et al., Computational Materials Science 159, 357-364 (2019), "
              "Table 1", "https://doi.org/10.1016/j.commatsci.2018.12.013",
              "0 K static", "bcc (110)<111>; magnetic state not reported",
              "DFT/CI-NEB high-throughput gamma line"),
         _ref("yan2004_fe_usfe", 470.0, "primary_spin_polarized_DFT",
              "Yan, Wang and Wang, Physical Review B 70, 174105 (2004), Table I "
              "SGGA 1/2[1 -1 1](110) value",
              "https://doi.org/10.1103/PhysRevB.70.174105", "0 K static",
              "ferromagnetic bcc 1/2[1 -1 1](110)",
              "UNRELAXED spin-polarized GGA gamma line; the paper explicitly "
              "states that no structural optimization was performed",
              notes="Rigid spin-state evidence; excluded from normal-only sigma.")),
        notes=("No matched normal-only Fe pair: Tu is CI-NEB with unreported "
               "magnetism; Yan is rigid SGGA. No pooled sigma.")),
    "Mo": _target(
        "unstable_stacking_fault_energy", "gamma_usf_explicit", _BCC_GEOMETRY,
        (_ref("tu2019_mo_usfe", 1404.0, "primary_DFT_CI_NEB",
              "Tu et al., Computational Materials Science 159, 357-364 (2019), "
              "Table 1", "https://doi.org/10.1016/j.commatsci.2018.12.013",
              "0 K static", "bcc (110)<111>", "DFT/CI-NEB gamma line"),
         _ref("xu2020_mo_usfe", 1443.39, "primary_DFT",
              "Xu et al., Journal of the Mechanics and Physics of Solids 141, "
              "104017 (2020), Table 4, p.7",
              "https://doi.org/10.1016/j.jmps.2020.104017", "0 K static",
              "bcc (110)<111>", "DFT gamma line"), _zhang_bcc("Mo", 1425.0))),
    "Ta": _target(
        "unstable_stacking_fault_energy", "gamma_usf_explicit", _BCC_GEOMETRY,
        (_ref("tu2019_ta_usfe", 723.0, "primary_DFT_CI_NEB",
              "Tu et al., Computational Materials Science 159, 357-364 (2019), "
              "Table 1", "https://doi.org/10.1016/j.commatsci.2018.12.013",
              "0 K static", "bcc (110)<111>", "DFT/CI-NEB gamma line"),
         _ref("xu2020_ta_usfe", 724.46, "primary_DFT",
              "Xu et al., Journal of the Mechanics and Physics of Solids 141, "
              "104017 (2020), Table 4, p.7",
              "https://doi.org/10.1016/j.jmps.2020.104017", "0 K static",
              "bcc (110)<111>", "DFT gamma line"), _zhang_bcc("Ta", 726.0))),
    "W": _target(
        "unstable_stacking_fault_energy", "gamma_usf_explicit", _BCC_GEOMETRY,
        (_ref("tu2019_w_usfe", 1674.0, "primary_DFT_CI_NEB",
              "Tu et al., Computational Materials Science 159, 357-364 (2019), "
              "Table 1", "https://doi.org/10.1016/j.commatsci.2018.12.013",
              "0 K static", "bcc (110)<111>", "DFT/CI-NEB gamma line"),
         _ref("xu2020_w_usfe", 1772.74, "primary_DFT",
              "Xu et al., Journal of the Mechanics and Physics of Solids 141, "
              "104017 (2020), Table 4, p.7",
              "https://doi.org/10.1016/j.jmps.2020.104017", "0 K static",
              "bcc (110)<111>", "DFT gamma line"), _zhang_bcc("W", 1786.0))),
    "Mg": _target(
        "unstable_stacking_fault_energy", "gamma_usf_explicit", _HCP_GEOMETRY,
        (_ref("wu2024_mg_usfe", 93.8, "primary_DFT",
              "Wu et al., Scientific Reports 14, 24028 (2024)",
              "https://doi.org/10.1038/s41598-024-75299-z", "0 K static",
              "hcp basal (0001)<10-10>, first barrier before I2",
              "relaxed first-principles basal gamma line"),
         _ref("liu2016_mg_usfe", 95.8, "primary_DFT",
              "Liu et al., Advances in Materials Science and Engineering, "
              "7365906 (2016)", "https://doi.org/10.1155/2016/7365906",
              "0 K static", "hcp basal (0001)<10-10>, first barrier before I2",
              "first-principles basal gamma line"))),
    "Ti": _target(
        "unstable_stacking_fault_energy", "gamma_usf_explicit", _HCP_GEOMETRY,
        (_ref("yang2022_ti_usfe", 411.0, "primary_DFT",
              "Yang et al., Metals 12, 1607 (2022), Fig. 9",
              "https://doi.org/10.3390/met12101607", "0 K static",
              "hcp basal (0001)<1-100>, first barrier before intrinsic fault",
              "DFT generalized stacking-fault curve"),
         _ref("kwasniak2016_ti_usfe", 401.0, "primary_DFT_CI_NEB",
              "Kwasniak, Garbacz and Kurzydlowski, Acta Materialia 102, "
              "304-314 (2016), Table 1",
              "https://doi.org/10.1016/j.actamat.2015.09.041", "0 K static",
              "hcp basal <a>, I2-forming path", "18-layer DFT/NEB model"))),
    "Zr": _target(
        "unstable_stacking_fault_energy", "gamma_usf_explicit", _HCP_GEOMETRY,
        (_ref("liyanage2024_zr_usfe", 271.0, "primary_DFT",
              "Liyanage et al., Journal of Nuclear Materials 602, 155341 "
              "(2024), Table 1", "https://doi.org/10.1016/j.jnucmat.2024.155341",
              "0 K static", "hcp basal <a> gamma line, first unstable barrier",
              "DFT reference used to validate the authors' neural potential"),),
        notes="Single DFT lineage, pointwise relaxation/path unresolved; report-only."),
}


# Stable intrinsic faults.  The centre is the ADMISSIBLE stratum -- the value
# that is primary-verified, unexcluded and matches this 0 K normal-only
# calculator.  Until 2026-09-19 seven of these pinned an EXCLUDED experimental
# value as the centre (Ag/Au/Cu/Ni/Pd/Pt/Ti) while the admissible DFT value sat
# unused in the same record, so `literature_comparison` and the goal-pass gate
# both divided by a number the record itself marks inadmissible.  Experimental
# values are retained below as provenance, never as the centre.
# The sigma still comes only from the cross-publication scatter recorded below.
ISFE_TARGETS: Dict[str, GSFETarget] = {
    "Ag": _target(
        "fcc_intrinsic_stacking_fault_energy", "gamma_isf_explicit", _FCC_GEOMETRY,
        (_hartford("Ag", 16.0), _jin("Ag", "isfe", 16.0),
         _su("Ag", "isfe", 14.49))),
    "Al": _target(
        "fcc_intrinsic_stacking_fault_energy", "gamma_isf_explicit", _FCC_GEOMETRY,
        (_hartford("Al", 166.0), _jin("Al", "isfe", 112.0),
         _ref("li2016_al_isfe", 117.54, "primary_DFT",
              "Li et al., Journal of Physics: Condensed Matter 28, 395001 "
              "(2016), explicit-supercell value",
              "https://doi.org/10.1088/0953-8984/28/39/395001", "0 K static",
              "fcc intrinsic (111) fault", "fully explicit fault supercell DFT")),
        preferred_reference_id="hartford1998_al_isfe"),
    "Au": _target(
        "fcc_intrinsic_stacking_fault_energy", "gamma_isf_explicit", _FCC_GEOMETRY,
        (_ref("weinberg1967_au_isfe", 43.0, "experimental_compilation",
              "Weinberg, Canadian Journal of Physics 45, 1189 (1967), Table II",
              "https://doi.org/10.1139/p67-087",
              "room-temperature experimental compilation",
              "fcc intrinsic (111) fault",
              "compiled experimental value; paper reports 43 +/- 11 mJ/m^2"),
         _jin("Au", "isfe", 25.0), _su("Au", "isfe", 26.79))),
    "Cu": _target(
        "fcc_intrinsic_stacking_fault_energy", "gamma_isf_explicit", _FCC_GEOMETRY,
        (_hartford("Cu", 45.0), _jin("Cu", "isfe", 36.0),
         _su("Cu", "isfe", 41.83))),
    "Ni": _target(
        "fcc_intrinsic_stacking_fault_energy", "gamma_isf_explicit", _FCC_GEOMETRY,
        (_hartford("Ni", 125.0), _jin("Ni", "isfe", 133.0),
         _su("Ni", "isfe", 152.13))),
    "Pd": _target(
        "fcc_intrinsic_stacking_fault_energy", "gamma_isf_explicit", _FCC_GEOMETRY,
        (_hartford("Pd", 180.0), _jin("Pd", "isfe", 134.0),
         _su("Pd", "isfe", 135.54))),
    "Pt": _target(
        "fcc_intrinsic_stacking_fault_energy", "gamma_isf_explicit", _FCC_GEOMETRY,
        (_ref("li2016_pt_experimental_isfe", 322.0, "experiment_compilation",
              "Li et al., Journal of Physics: Condensed Matter 28, 395001 "
              "(2016), Table III experimental value",
              "https://doi.org/10.1088/0953-8984/28/39/395001",
              "experimental literature value", "fcc intrinsic (111) fault",
              "experimental value tabulated beside explicit-supercell DFT"),
         _jin("Pt", "isfe", 286.0), _su("Pt", "isfe", 280.87))),
    "Pb": _target(
        "fcc_intrinsic_stacking_fault_energy", "gamma_isf_explicit", _FCC_GEOMETRY,
        (_ref("bolling1962_pb_isfe", 25.0, "primary_single_crystal_experiment",
              "Bolling, Hays and Wiedersich, Acta Metallurgica 10, 185 (1962)",
              "https://doi.org/10.1016/0001-6160(62)90115-3",
              "4.2-273 K deformation study", "fcc intrinsic fault",
              "inferred from stage-III deformation of zone-refined Pb crystals"),
         _jin("Pb", "isfe", 48.0)),
        preferred_reference_id="bolling1962_pb_isfe"),
    "Co": _target(
        "hcp_basal_I2_stacking_fault_energy", "gamma_isf_explicit", _HCP_GEOMETRY,
        (_ref("hitzenberger1985_co_isfe", 31.0,
              "primary_TEM_experiment",
              "Hitzenberger et al., Acta Metallurgica 33 (1985), electron "
              "microscopy of HCP cobalt",
              "https://doi.org/10.1016/0001-6160(85)90240-8", "293 K",
              "hcp basal intrinsic I2 fault",
              "electron-microscopy measurement; source reports 31 +/- 5 mJ/m^2"),),
        preferred_reference_id="hitzenberger1985_co_isfe",
        notes="Reported source error is retained in provenance, but the requested "
              "cross-literature sigma rule makes this validation-only."),
    "Mg": _target(
        "hcp_basal_I2_stacking_fault_energy", "gamma_isf_explicit", _HCP_GEOMETRY,
        (_ref("wu2024_mg_isfe", 36.4, "primary_DFT",
              "Wu et al., Scientific Reports 14, 24028 (2024)",
              "https://doi.org/10.1038/s41598-024-75299-z", "0 K static",
              "hcp basal (0001)<10-10> I2 endpoint",
              "relaxed first-principles basal gamma line"),
         _ref("liu2016_mg_isfe", 33.5, "primary_DFT",
              "Liu et al., Advances in Materials Science and Engineering, "
              "7365906 (2016)", "https://doi.org/10.1155/2016/7365906",
              "0 K static", "hcp basal (0001)<10-10> I2 endpoint",
              "first-principles basal gamma line"),
         _ref("qiu2023_mg_isfe", 32.5, "primary_DFT",
              "Qiu et al., Advanced Engineering Materials 25, 2300049 (2023)",
              "https://doi.org/10.1002/adem.202300049", "0 K static",
              "hcp basal I2 fault", "first-principles supercell calculation"))),
    "Ti": _target(
        "hcp_basal_intrinsic_stacking_fault_energy", "gamma_isf_explicit",
        _HCP_GEOMETRY,
        (_ref("partridge1967_ti_isfe", 300.0, "experimental_measurement",
              "Partridge, Metallurgical Reviews 12, 169 (1967), experimental "
              "value as identified in Kwasniak et al. 2016 Table 1",
              "https://doi.org/10.1179/mtlr.1967.12.1.169", "ambient",
              "hcp basal intrinsic fault", "experimental literature value"),
         _ref("yang2022_ti_isfe", 309.0, "primary_DFT",
              "Yang et al., Metals 12, 1607 (2022), Fig. 9",
              "https://doi.org/10.3390/met12101607", "0 K static",
              "hcp basal intrinsic endpoint", "DFT gamma curve"),
         _ref("kwasniak2016_ti_isfe", 306.0, "primary_DFT_CI_NEB",
              "Kwasniak, Garbacz and Kurzydlowski, Acta Materialia 102, "
              "304-314 (2016), Table 1",
              "https://doi.org/10.1016/j.actamat.2015.09.041", "0 K static",
              "hcp basal I2 fault", "18-layer DFT/NEB model"))),
    "Zr": _target(
        "hcp_basal_I2_stacking_fault_energy", "gamma_isf_explicit", _HCP_GEOMETRY,
        (_ref("liyanage2024_zr_isfe", 215.0, "primary_DFT",
              "Liyanage et al., Journal of Nuclear Materials 602, 155341 "
              "(2024), Table 1", "https://doi.org/10.1016/j.jnucmat.2024.155341",
              "0 K static", "hcp basal I2 endpoint",
              "DFT reference used to validate the authors' neural potential"),
         _ref("zong2018_zr_isfe_secondary", 201.0, "secondary_DFT_comparison",
              "Zong et al., npj Computational Materials 4, 48 (2018), p.5; "
              "reproduced DFT comparator with unresolved primary attribution",
              "https://doi.org/10.1038/s41524-018-0103-x", "0 K static",
              "hcp basal I2 endpoint", "secondary DFT comparison; not independently computed"))),
}


# ---------------------------------------------------------------------------
# Operator rule, 2026-09-21: centre = mean of the literature, sigma = its stdev
# ---------------------------------------------------------------------------
# Directive: "take mean from the literature and try to get within sigma ...
# A single source can become outlier and hence need to check additional
# literature here.  If we have ambiguity use this rule."
#
# Historical operator survey, preserved for traceability. Certification audit
# 2026-09-21 keeps the requested survey CENTRES, but separates unverified/mixed
# survey scatter from sigma_abs. A surveyed center is not a certified target.
#
# PROVENANCE TIER.  The values added here were read from the publications via
# web extraction on 2026-09-21, NOT from hashed PDFs with page locators.  They
# therefore carry no ``file_sha256`` and are deliberately NOT promoted into
# _PRIMARY_AUDIT. Consequently these surveys cannot supply a literature sigma.
# Their raw values/sample SD remain serialized separately for reporting only.
# The optional soft-fit policy scale remains separately labelled in the driver.
#
# HISTORICAL EXCLUSION RULE (not a certification rule): drop a value only when it is an outlier
# against two or more agreeing independent sources, and name the mechanism when
# one is known.  A two-source disagreement is NOT resolved by fiat -- it is
# averaged. Those averages are historical policy centers; incompatibility of
# methods is not resolved by averaging (notably Pb ISF and Co I2).
OPERATOR_RULE_REVISION = "2026-09-21-literature-mean-v1"

_LITERATURE_MEAN: Dict[Tuple[str, str], Dict[str, Tuple]] = {
    ("Al", "gamma_usf_explicit"): {
        "keep": ((189.40, "Liu, Han and Fan, Materials 18, 485 (2025), Table 1"),
                 (182.00, "Lu and Kaxiras, arXiv:cond-mat/0109131, Table I; "
                          "relaxed normal to the fault plane = this emulator's contract")),
        "drop": ((140.00, "Jin 2011 CI-NEB: low outlier of {140, 182, 189.4}; CI-NEB "
                          "relaxes the full minimum-energy path and returns a saddle "
                          "below a normal-only barrier"),)},
    ("Al", "gamma_isf_explicit"): {
        "keep": ((112.00, "Jin et al., Scripta Materialia 64, 605 (2011), Table 1"),
                 (117.54, "Li et al., JPCM 28, 395001 (2016), EMTO-GGA supercell"),
                 (134.00, "Lu and Kaxiras, arXiv:cond-mat/0109131, Table I")),
        "drop": ((166.00, "Hartford 1998 experimental compilation via Hirth and Lothe: "
                          "sits above the entire published 112-142 range, and the "
                          "quoted experimental value is 121"),)},
    ("Fe", "gamma_usf_explicit"): {
        "keep": ((956.00, "Tu et al., Comput. Mater. Sci. 159, 357 (2019), Table 1"),
                 (980.00, "Mori 2009 full-potential PAW, as quoted in arXiv:1505.05443"),
                 (1080.0, "EMTO-PBE, ferromagnetic, arXiv:1505.05443 Table 1")),
        "drop": ((470.00, "Yan 2004 PRB 70, 174105 SGGA: ~8 sigma below three agreeing "
                          "independent sources"),)},
    ("Zr", "gamma_usf_explicit"): {
        "keep": ((271.00, "Liyanage et al., J. Nucl. Mater. 602, 155341 (2024), Table 1"),
                 (276.00, "arXiv:1512.01163 Table 1, PBE basal <10-10>"),
                 (275.00, "prior work cited in arXiv:1512.01163")), "drop": ()},
    ("Zr", "gamma_isf_explicit"): {
        "keep": ((215.00, "Liyanage et al., J. Nucl. Mater. 602, 155341 (2024), Table 1"),
                 (201.00, "Zong et al., npj Comput. Mater. 4, 48 (2018)"),
                 (227.00, "arXiv:1512.01163 Table 1")), "drop": ()},
    ("Pb", "gamma_usf_explicit"): {
        "keep": ((55.00, "Jin et al., Scripta Materialia 64, 605 (2011), Table 1"),),
        "drop": ()},
    ("Pb", "gamma_isf_explicit"): {
        "keep": ((25.00, "Bolling, Hays and Wiedersich, Acta Metall. 10, 185 (1962), experiment"),
                 (48.00, "Jin et al., Scripta Materialia 64, 605 (2011), Table 1")),
        "drop": ()},
    ("Co", "gamma_isf_explicit"): {
        "keep": ((31.00, "Hitzenberger et al., Acta Metall. 33 (1985), TEM"),
                 (122.00, "Aas et al., arXiv:1304.1353, SKKR-LSDA with orbital polarisation")),
        "drop": ()},
    ("Ni", "gamma_isf_explicit"): {
        "keep": ((152.13, "Su et al., J. Appl. Phys. 126, 105112 (2019), Table III"),
                 (153.56, "Li et al., JPCM 28, 395001 (2016), EMTO-GGA"),
                 (136.60, "arXiv:2405.04876 Table 1, PBE supercell")), "drop": ()},
    ("Cu", "gamma_isf_explicit"): {
        "keep": ((41.83, "Su et al., J. Appl. Phys. 126, 105112 (2019), Table III"),
                 (47.45, "Li et al., JPCM 28, 395001 (2016), EMTO-GGA"),
                 (42.40, "arXiv:2405.04876 Table 1, PBE supercell")), "drop": ()},
    ("Ag", "gamma_isf_explicit"): {
        "keep": ((14.49, "Su et al., J. Appl. Phys. 126, 105112 (2019), Table III"),
                 (17.26, "Li et al., JPCM 28, 395001 (2016), EMTO-GGA"),
                 (16.90, "arXiv:2405.04876 Table 1, PBE supercell")), "drop": ()},
    ("Au", "gamma_isf_explicit"): {
        "keep": ((26.79, "Su et al., J. Appl. Phys. 126, 105112 (2019), Table III"),
                 (32.69, "Li et al., JPCM 28, 395001 (2016), EMTO-GGA"),
                 (32.60, "arXiv:2405.04876 Table 1, PBE supercell")), "drop": ()},
    ("Pt", "gamma_isf_explicit"): {
        "keep": ((280.87, "Su et al., J. Appl. Phys. 126, 105112 (2019), Table III"),
                 (307.97, "Li et al., JPCM 28, 395001 (2016), EMTO-GGA"),
                 (309.10, "arXiv:2405.04876 Table 1, PBE supercell")), "drop": ()},
    ("Pd", "gamma_isf_explicit"): {
        "keep": ((135.54, "Su et al., J. Appl. Phys. 126, 105112 (2019), Table III"),
                 (139.50, "arXiv:2405.04876 Table 1, PBE supercell")), "drop": ()},
}

LITERATURE_MEAN_EVIDENCE = "literature_mean_operator_rule"


def _apply_literature_mean(metal: str, target: GSFETarget) -> GSFETarget:
    """Preserve a policy center, never certify its mixed/unverified scatter."""
    spec = _LITERATURE_MEAN.get((metal, target.prediction_key))
    if spec is None:
        return target
    kept = list(spec["keep"])
    if not kept:
        raise ValueError(f"{metal}/{target.name}: literature-mean rule needs a value")
    values = [float(v) for v, _src in kept]
    centre = mean(values)
    basis = (
        f"operator rule {OPERATOR_RULE_REVISION}: arithmetic mean of "
        f"{len(values)} surveyed literature value(s) "
        f"{[(v, s.split(',')[0]) for v, s in kept]}; no sigma was defined "
        "for this unmatched/unverified center. Historical survey SD is report-only.")
    dropped = "; ".join(f"{v} EXCLUDED ({why})" for v, why in spec["drop"])
    notes = " | ".join(x for x in (
        target.notes,
        f"literature survey 2026-09-21: kept " + "; ".join(f"{v} [{s}]" for v, s in kept),
        (f"dropped {dropped}" if dropped else ""),
        "web-extracted tier: not promoted into _PRIMARY_AUDIT, so guard_eligible "
        "stays False; survey scatter is not literature uncertainty") if x)
    return replace(target, value=float(centre),
                   sigma_abs=None, survey_values=tuple(kept),
                   evidence=LITERATURE_MEAN_EVIDENCE, uncertainty_basis=basis,
                   notes=notes)


for _m in list(USFE_TARGETS):
    USFE_TARGETS[_m] = _apply_literature_mean(_m, USFE_TARGETS[_m])
for _m in list(ISFE_TARGETS):
    ISFE_TARGETS[_m] = _apply_literature_mean(_m, ISFE_TARGETS[_m])
del _m


# Source-certified statistics do not automatically license a production veto.
# n=2 is fragile and misses common PBE/model bias; in particular Ta's 1.089
# mJ/m2 spread is smaller than the old 1 mJ/m2 + 1% numerical budget. Re-evaluate
# saved candidates at <=0.1 sigma refinement error (a NUMERICAL policy), verify
# matched LAMMPS curves, then explicitly review activation in a versioned change.
# Never expand sigma to make a candidate pass, and never silently replace a
# 12%-scale soft objective with these narrow bands in a running campaign.
for _m in ("Mo", "Ta", "W"):
    USFE_TARGETS[_m] = replace(USFE_TARGETS[_m],
        guard_activation_hold=("Source-certified n=2 PBE scatter; production guard "
            "held pending sigma-resolved grid/layer refinement and matched LAMMPS "
            "fidelity on saved candidates. See reports/SFE_SIGMA_CERTIFICATION_20260921.md."),
        notes=USFE_TARGETS[_m].notes +
            " Xu slab and Zhang periodic cells share the intended normal-only "
            "bulk observable but differ in finite-cell realization. Two-study "
            "scatter does not measure shared DFT bias or EAM model error.")
del _m


MISSING_USFE = {
    "Co": "No geometry-matched HCP-basal barrier from two independent sources curated.",
}


def get_gsfe_targets(metal: str) -> List[GSFETarget]:
    """Return all curated explicit-fault evidence, including report-only data."""
    out: List[GSFETarget] = []
    if metal in USFE_TARGETS:
        out.append(USFE_TARGETS[metal])
    if metal in ISFE_TARGETS:
        out.append(ISFE_TARGETS[metal])
    return out


def get_guard_targets(metal: str) -> List[GSFETarget]:
    """Return only targets with a literature-derived cross-reference sigma."""
    return [t for t in get_gsfe_targets(metal) if t.guard_eligible]


def _validate() -> None:
    metals = set(USFE_TARGETS) | set(ISFE_TARGETS)
    for metal in metals:
        seen = set()
        for target in get_gsfe_targets(metal):
            if target.name in seen:
                raise ValueError(f"duplicate GSFE target {metal}/{target.name}")
            seen.add(target.name)
            if target.unit != "mJ/m^2" or not target.references:
                raise ValueError(f"invalid GSFE target {metal}: {target}")
            if target.evidence == LITERATURE_MEAN_EVIDENCE:
                # Preserve the historical center, quarantine survey scatter.
                spec = _LITERATURE_MEAN[(metal, target.prediction_key)]
                vals = [float(v) for v, _src in spec["keep"]]
                if target.value != mean(vals):
                    raise ValueError(f"literature-mean centre drift for {metal}/{target.name}")
                if target.sigma_abs is not None or target.sigma_certified:
                    raise ValueError(f"survey cannot certify sigma for {metal}/{target.name}")
                if target.survey_values != tuple(spec["keep"]):
                    raise ValueError(f"survey values drift for {metal}/{target.name}")
                continue
            contributors = [r for r in target.references if r.use_for_sigma]
            expected = stdev(r.value for r in contributors) \
                if len(contributors) >= 2 else None
            if expected is not None and (not math.isfinite(expected) or expected <= 0):
                expected = None
            if target.sigma_abs != expected:
                raise ValueError(f"non-literature sigma for {metal}/{target.name}")
            if any(not r.doi.startswith("https://doi.org/") for r in target.references):
                raise ValueError(f"non-DOI GSFE reference for {metal}/{target.name}")


_validate()


# ---------------------------------------------------------------------------
# FIT-CENTRE RULE 2026-09-22-most-cited-v1 (operator instruction, 2026-09-22):
# "I need SFE for all systems and not just few. If there is ambiguity select
# the values from most cited one but take a note of all the references used."
#
# Every system now FITS its subspace observable (fcc ISF, hcp basal I2 / ISF,
# bcc {110}<111> USF). Where no protocol-matched, sigma-certified centre was
# already admitted, the centre is the value from the MOST-CITED reference among
# every value surveyed for that observable. Citation counts: OpenAlex
# cited_by_count, retrieved 2026-09-22. This is a selection rule, not a
# certification: sigma stays None, guard_eligible stays False, and the fit uses
# the campaign's declared 12% soft scale. Already-admitted centres (Cr, Mo, Ta,
# W, Ti) are kept unchanged; what this rule would pick for them is recorded.
#
# Tuple: (value mJ/m^2, reference, DOI or arXiv id, OpenAlex citations or None,
#         what the value is). None = count unresolved (never selected).
FIT_CENTRE_RULE_REVISION = "2026-09-22-most-cited-v1"
CITATIONS_RETRIEVED = "OpenAlex cited_by_count, 2026-09-22"

_HARTFORD = ("Hartford et al., PRB 58, 2487 (1998), Table I expt. column "
             "(compiled from Hirth and Lothe)", "10.1103/PhysRevB.58.2487", 187,
             "experiment, secondary compilation, temperature unspecified")
_JIN = ("Jin et al., Scripta Mater. 64, 605 (2011), Table 1 (verified vs PDF "
        "2026-09-22)", "10.1016/j.scriptamat.2010.11.033", 157, "CI-NEB DFT, full relaxation")
_SU = ("Su et al., J. Appl. Phys. 126, 105112 (2019), Table III",
       "10.1063/1.5115282", 71, "DFT, normal-only relaxation (matched protocol)")
_LI16 = ("Li et al., JPCM 28, 395001 (2016)", "10.1088/0953-8984/28/39/395001", 65,
         "EMTO-GGA")
_LINDA = ("Linda et al., PRB 109, 214102 (2024) = arXiv:2405.04876, Table 1",
          "10.1103/PhysRevB.109.214102", 14, "PBE supercell")


def _c(value, ref):
    return (float(value),) + tuple(ref)


FIT_CANDIDATES: Dict[Tuple[str, str], Tuple[Tuple, ...]] = {
    ("Ag", "gamma_isf_explicit"): (_c(16.00, _HARTFORD), _c(16.00, _JIN), _c(14.49, _SU),
                                   _c(17.26, _LI16), _c(16.90, _LINDA)),
    ("Al", "gamma_isf_explicit"): (_c(166.0, _HARTFORD), _c(112.0, _JIN),
        (134.0, "Lu et al., PRB 65, 064102 (2002) = arXiv:cond-mat/0109131, Table I",
         "10.1103/PhysRevB.65.064102", 87, "DFT"),
        _c(117.54, _LI16)),
    ("Au", "gamma_isf_explicit"): (_c(25.00, _JIN), _c(26.79, _SU), _c(32.69, _LI16),
        _c(32.60, _LINDA),
        (43.00, "Weinberg, Can. J. Phys. 45, 1189 (1967) [registry attribution; the DOI "
         "resolves to 'Critical resolved shear stress of lead' - attribution unverified]",
         "10.1139/p67-087", 14, "experiment")),
    ("Cu", "gamma_isf_explicit"): (_c(45.00, _HARTFORD), _c(36.00, _JIN), _c(41.83, _SU),
                                   _c(47.45, _LI16), _c(42.40, _LINDA)),
    ("Ni", "gamma_isf_explicit"): (_c(125.0, _HARTFORD), _c(133.0, _JIN), _c(152.13, _SU),
                                   _c(153.56, _LI16), _c(136.60, _LINDA)),
    ("Pd", "gamma_isf_explicit"): (_c(180.0, _HARTFORD), _c(134.0, _JIN), _c(135.54, _SU),
                                   _c(139.50, _LINDA)),
    ("Pt", "gamma_isf_explicit"): (_c(286.0, _JIN), _c(280.87, _SU), _c(307.97, _LI16),
        (322.0, "Li et al., JPCM 28, 395001 (2016), expt. column",
         "10.1088/0953-8984/28/39/395001", 65, "experiment, secondary"),
        _c(309.10, _LINDA)),
    ("Pb", "gamma_isf_explicit"): (_c(48.00, _JIN),
        (25.00, "Bolling, Hays and Wiedersich, Acta Metall. 10, 185 (1962)",
         "10.1016/0001-6160(62)90115-3", 40, "experiment")),
    ("Co", "gamma_isf_explicit"): (
        (31.00, "Hitzenberger et al., Acta Metall. 33 (1985), TEM",
         "10.1016/0001-6160(85)90240-8", 43, "experiment, finite temperature"),
        (122.0, "Aas et al., JPCM 25, 296006 (2013) = arXiv:1304.1353, SKKR-LSDA+OP",
         "10.1088/0953-8984/25/29/296006", 22, "DFT")),
    ("Mg", "gamma_isf_explicit"): (
        (32.50, "Qiu et al., Adv. Eng. Mater. 25, 2300049 (2023)",
         "10.1002/adem.202300049", 8, "DFT"),
        (33.50, "Liu et al., Adv. Mater. Sci. Eng. 7365906 (2016)",
         "10.1155/2016/7365906", 5, "DFT"),
        (36.40, "Wu et al., Sci. Rep. 14, 24028 (2024)",
         "10.1038/s41598-024-75299-z", 1, "DFT")),
    ("Zr", "gamma_isf_explicit"): (
        (201.0, "Zong et al., npj Comput. Mater. 4, 48 (2018), DFT counterpart",
         "10.1038/s41524-018-0103-x", 115, "DFT"),
        (215.0, "Liyanage et al., J. Nucl. Mater. 602, 155341 (2024), Table 1",
         "10.1016/j.jnucmat.2024.155341", 7, "DFT"),
        (227.0, "Hou, Lei and Zeng, arXiv:1512.01163 (unpublished preprint), Table 1",
         "arXiv:1512.01163", 0, "PBE")),
    ("Fe", "gamma_usf_explicit"): (
        (470.0, "Yan, Wang and Wang, PRB 70, 174105 (2004), Table I SGGA",
         "10.1103/PhysRevB.70.174105", 141, "spin-polarised DFT"),
        (956.0, "Tu et al., Comput. Mater. Sci. 159, 357 (2019), Table 1",
         "10.1016/j.commatsci.2018.12.013", 33, "DFT high-throughput"),
        (1080.0, "Wang et al., PRB 91, 224203 (2015) = arXiv:1505.05443, Table 1",
         "10.1103/PhysRevB.91.224203", 29, "EMTO-PBE ferromagnetic"),
        (980.0, "Mori 2009 PAW, as quoted in arXiv:1505.05443 (primary not located)",
         "unresolved", None, "DFT")),
}

# Most-cited references that were NOT extracted, so could not compete.
UNEXTRACTED_CANDIDATES = {
    ("Mg", "Ti", "Zr"): "Yin, Wu and Curtin, Acta Mater. 123, 223 (2017), "
        "doi:10.1016/j.actamat.2016.10.042, 218 citations: more cited than every "
        "hcp source above, full atomic relaxation; paywalled, values not extracted.",
}

# Centres already admitted before this rule; kept. Value the rule would pick:
KEPT_ADMITTED = {
    ("Ti", "gamma_isf_explicit"): "kept 309.0 (Yang 2022, 10 cites); rule would pick "
        "Partridge 1967 300.0 (203 cites, secondary expt.), -2.9%",
    ("Mo", "gamma_usf_explicit"): "kept 1434.195; rule would pick Xu 2020 1443.39 (71), +0.6%",
    ("Ta", "gamma_usf_explicit"): "kept 725.23; rule would pick Xu 2020 724.46 (71), -0.1%",
    ("W", "gamma_usf_explicit"): "kept 1779.37; rule would pick Xu 2020 1772.74 (71), -0.4%",
    ("Cr", "gamma_usf_explicit"): "kept 1489.65 (Xu 2020, the only source)",
}


def _most_cited(metal: str, key: str) -> Tuple:
    cands = [c for c in FIT_CANDIDATES[(metal, key)] if c[3] is not None]
    top = max(c[3] for c in cands)
    winners = {c[0] for c in cands if c[3] == top}
    if len(winners) != 1:
        raise ValueError(f"citation tie with different values for {metal}/{key}")
    return next(c for c in cands if c[3] == top)


def get_fit_centre(metal: str, key: str) -> Dict:
    """Fitted SFE centre under FIT_CENTRE_RULE_REVISION, with full provenance."""
    if (metal, key) in KEPT_ADMITTED:
        t = next(t for t in get_gsfe_targets(metal) if t.prediction_key == key)
        return dict(value=float(t.value), rule="kept_admitted_centre",
                    note=KEPT_ADMITTED[(metal, key)], candidates=[])
    v, ref, doi, cites, kind = _most_cited(metal, key)
    return dict(value=v, rule=FIT_CENTRE_RULE_REVISION, selected_reference=ref,
                selected_doi=doi, selected_citations=cites, selected_kind=kind,
                citations_source=CITATIONS_RETRIEVED,
                candidates=[dict(value=c[0], reference=c[1], doi=c[2], citations=c[3],
                                 kind=c[4]) for c in FIT_CANDIDATES[(metal, key)]])


__all__ = [
    "GSFEReference", "GSFETarget", "USFE_TARGETS", "ISFE_TARGETS",
    "MISSING_USFE", "get_gsfe_targets", "get_guard_targets",
    "OPERATOR_RULE_REVISION", "LITERATURE_MEAN_EVIDENCE",
    "FIT_CENTRE_RULE_REVISION", "FIT_CANDIDATES", "get_fit_centre",
]
