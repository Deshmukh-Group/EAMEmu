"""SFE fit centres from the 2026-09-22 literature revalidation (rule `literature-revalidation-v1`).

Operator instruction 2026-09-22: "Use all proposed or recommended value and restart as needed."
Source: validation/sfe_literature_revalidation_20260922/CONSOLIDATED.md (one first pass plus one
critic per metal; load-bearing numbers re-checked against the local PDFs).

Observable per lattice: fcc (111) ISF, hcp basal I2, bcc {110}<111> USF, all in mJ/m^2.
`sd` is the literature spread, recorded for provenance only. The fit weight comes from the
operator tolerance policy (tolerance_policy.SFE_TOL = 10%), not from this sd.

This module supersedes gsfe_targets.get_fit_centre (rule 2026-09-22-most-cited-v1) for the
campaign inputs. gsfe_targets.py is left unchanged so that older manifests stay reproducible.
"""
RULE = 'literature-revalidation-v1'
SOURCE = 'validation/sfe_literature_revalidation_20260922/CONSOLIDATED.md'

# metal: (key, value, sd, basis)
TARGETS = {
    'Al': ('gamma_isf_explicit', 127.0, 20.0,
           'mean of 4 GGA DFT near a0=4.05 A: Jin 112, Li 117.54, Liu 2025 129.2, Brandl 146'),
    'Cu': ('gamma_isf_explicit', 45.0, 5.0, 'Hartford 1998 Table I expt (Hirth & Lothe)'),
    'Ag': ('gamma_isf_explicit', 16.0, 3.0, 'Hartford expt 16 = Jin 2011 16; SD from functional spread'),
    'Au': ('gamma_isf_explicit', 33.0, 5.0,
           'Kibey 2007 bulk-periodic GGA 33 (Li 32.69, Linda 32.6; weak-beam expt 32)'),
    'Ni': ('gamma_isf_explicit', 135.0, 12.0, 'median of 22 spin-polarised GGA values (132.5); Zhang 2018 0 K 135'),
    'Pd': ('gamma_isf_explicit', 136.0, 20.0, 'mean of PBE Jin 134, Su 135.54, Linda 139.5'),
    'Pt': ('gamma_isf_explicit', 286.0, 15.0, 'Jin 2011 Table 1'),
    'Pb': ('gamma_isf_explicit', 48.0, 12.0, 'Jin 2011 Table 1; SD = gap to Hou 2026 DFT ~60'),
    'Co': ('gamma_isf_explicit', 27.0, 5.0,
           'Korner & Karnthaler 1983 weak-beam TEM I2 27+/-4; 0 K DFT (Baeker 98.3, Aas 141) rejected: '
           'overstates hcp-fcc dE 4-8x'),
    'Mg': ('gamma_isf_explicit', 32.5, 6.7, 'Qiu 2023 32.5; 7 DFT values 21-37'),
    'Ti': ('gamma_isf_explicit', 309.0, 21.0, 'Yang 2022 PBE normal-only basal I2'),
    'Zr': ('gamma_isf_explicit', 224.0, 10.0, 'Yin/Wu/Curtin 2017 PBE; PBE-only mean 222.8'),
    'Fe': ('gamma_usf_explicit', 1013.33, 58.0,
           'mean of FM normal-only DFT: Mori 2009 980, Zhang 2023 980, Wang 2015 1080 (Yan 2004 470 is unrelaxed)'),
    'Cr': ('gamma_usf_explicit', 1630.0, 200.0, 'mean of AF DFT: Xu 2020 1489.65, Bienvenu 2020 ~1770 (digitized)'),
    'Mo': ('gamma_usf_explicit', 1434.195, 13.0, 'mean of Xu 2020 1443.39, Zhang 2023 1425'),
    'Ta': ('gamma_usf_explicit', 718.15, 12.3, 'mean of Xu 2020 724.46, Zhang 2023 726, Lin 2022 704'),
    'W': ('gamma_usf_explicit', 1779.37, 9.4, 'mean of Xu 2020 1772.74, Zhang 2023 1786'),
}


def get(metal, key):
    k, value, sd, basis = TARGETS[metal]
    if k != key:
        raise KeyError(f'{metal}: revalidated observable is {k}, input asks for {key}')
    return dict(rule=RULE, value=value, literature_sd=sd, basis=basis, source=SOURCE)
