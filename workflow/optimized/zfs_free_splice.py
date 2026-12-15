"""Free the ZFS embedding splice fractions s1 = rho_n/rho_e and s2 = rho_m/rho_e for opt-in runs.

How: eam_common.zfs_continuous_parameters fixes s1, s2 at ZFS_SPLICE_FRACTIONS[metal]. patch(C) replaces it, for the
metals in FREE, with the same construction using each row's own s1, s2; drops s1, s2 from ZFS_DERIVED_PARAMETERS so
the box samples them; and makes zfs_embedding_diagnostics check each row against its own s1, s2 (the jump, zero,
f1 and domain checks are unchanged). f1 stays 0 as a gauge choice (F -> F + k rho, phi -> phi - 2 k rho(r)).
Note: the final shipped ZFS Cr set also frees Xdens independently of beta (see parameters/cdhm_ZFS_Cr.params.json).
Call patch() before driver.Box is built. emulators/ stays unchanged.
"""
import torch

FREE = ('Cr',)


def patch(C):
    if getattr(C, '_ZFS_FREE_SPLICE', False):
        return C
    orig_diag = C.zfs_embedding_diagnostics

    def zfs_continuous_parameters(p, metal):
        if metal not in FREE:
            return orig_cont(p, metal)
        s1, s2 = p['s1'], p['s2']
        q = dict(p)
        q['rho_n'], q['rho_m'] = s1 * p['rho_e'], s2 * p['rho_e']
        q['f1'] = torch.zeros_like(p['f1'])
        q['Xdens'] = p['beta']

        def jet(s):
            x = s - 1.0
            return (p['f0'] + p['f2'] * x * x + p['f3'] * x * x * x,
                    s * (2 * p['f2'] * x + 3 * p['f3'] * x * x),
                    s * s * (p['f2'] + 3 * p['f3'] * x))
        q['fn0'], q['fn1'], q['fn2'] = jet(s1)
        q['fn3'] = q['fn0'] - q['fn1'] + q['fn2']
        q['fe0'], q['fe1'], q['fe2'] = jet(s2)
        return q

    def zfs_embedding_diagnostics(p, metal):
        if metal not in FREE:
            return orig_diag(p, metal)
        fixed = C.ZFS_SPLICE_FRACTIONS[metal]
        C.ZFS_SPLICE_FRACTIONS[metal] = (p['s1'], p['s2'])  # tensors broadcast in the definition residuals
        try:
            return orig_diag(p, metal)
        finally:
            C.ZFS_SPLICE_FRACTIONS[metal] = fixed

    orig_cont = C.zfs_continuous_parameters
    C.zfs_continuous_parameters = zfs_continuous_parameters
    C.zfs_embedding_diagnostics = zfs_embedding_diagnostics
    C.ZFS_DERIVED_PARAMETERS = tuple(n for n in C.ZFS_DERIVED_PARAMETERS if n not in ('s1', 's2'))
    C._ZFS_FREE_SPLICE = True
    print(f'[zfs_free_splice] s1, s2 searched for {FREE}; derived now {C.ZFS_DERIVED_PARAMETERS}', flush=True)
    return C
