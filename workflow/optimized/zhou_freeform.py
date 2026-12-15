"""Full Zhou form: free every per-element constant that Zhou's own database code frees (user 2026-10-06: "we simplified
the problem by assuming rhoe and rhos as same throughout. but it can be free parameter. allow it to be free as well.
Look at the other parameter we fixed and should they be allowed to be free as well?" -> "Keep all that should be
allowed to be free").

Reference: Zhou, Johnson, Wadley, PRB 69, 144113 (2004), App. A, and the database code LAMMPS tools/eam_database/create.f
(per-element card: ... rhos ... beta1 ramda1 rhol rhoh Fm4). Five parameters are added after lamda_rho (split-lamda =
create.f's ramda1), all ratios so the fe/rhoe gauge stays a gauge:

  beta_rho  density decay in f(r) = fe exp(-beta_rho (r/re-1)) / (1 + (r/re-lamda_rho)^20)      create.f beta1   (= beta)
  rhos_r    rho_s / rho_e, high-density branch F = Fe (1 - etha ln(rho/rho_s)) (rho/rho_s)^etha  paper/create.f rhos (= 1)
  rhon_r    rho_n / rho_e, lower edge of the middle branch                                       create.f rhol    (= 0.85)
  rho0_r    rho_0 / rho_e, upper edge of the middle branch                                       create.f rhoh    (= 1.15)
  q3        F3_lo / F3_hi: the middle-branch cubic below rho_e (create.f Fm3) over the one above it (create.f Fm4)  (= 1)

Defaults (in brackets) give back the 15-parameter form exactly; a 15-entry row reads them.
F1 = 0 stays fixed (paper and create.f both).

Embedding (all rho in units of rho_e; F1 = 0; middle branch C2 at rho_e by construction):
  rho >= x0          : Fe (1 - etha ln(rho/s)) (rho/s)^etha,                         s = rhos_r, x0 = rho0_r
  1 <= rho < x0      : F0 + F2 d^2 + F3_hi d^3,  d = rho - 1     (F3_hi, F0: slope and value matched at x0)
  xn <= rho < 1      : F0 + F2 d^2 + F3_lo d^3,  F3_lo = q3 F3_hi
  rhom <= rho < xn   : Fn0..Fn3 cubic in rho/xn - 1                 (Fn0..Fn2: value, slope, curvature matched at xn; Fn3 free)
  rho < rhom         : Fm0..Fm3 cubic in rho/rhom - 1               (C2 at rhom, Fm3 from F(0) = 0)  [project branch]
At defaults this is eam_emulator_Zhou.derived_F_constants / embedding_F term by term (checked by check()).
Every constant is linear in (Fe, F2, Fn3) at fixed (etha, rhom, s, xn, x0, q3), so directopt/hcpblock's linear-in-theta
rows stay exact.

patch(DR): run after zhou_split_lamda.patch(DR). Extends CrEAM_Bulk.PARAM_NAMES, replaces _unpack (defaults for the
extras), derived_F_constants and embedding_F, and recompiles every method that calls electron_density from its original
source with both substitutions (lamda -> lamda_rho, beta -> beta_rho).
"""
import inspect, math, re, textwrap
import torch

EXTRA = ('beta_rho', 'rhos_r', 'rhon_r', 'rho0_r', 'q3')
CONST = dict(rhos_r=1.0, rhon_r=0.85, rho0_r=1.15, q3=1.0)
# hard ranges (ratios); rhom must stay below rhon_r (projected in the box)
RANGE = dict(rhos_r=(0.9, 1.25), rhon_r=(0.6, 0.95), rho0_r=(1.05, 1.4), q3=(-1.0, 3.0))
_ORIG = {}


def defaults(p):
    """extras of parameter dict p (floats or tensors), filling defaults"""
    out = {k: p.get(k, CONST.get(k)) for k in EXTRA}
    if out['beta_rho'] is None: out['beta_rho'] = p['beta']
    return out


def _like(v, ref):
    if torch.is_tensor(v): return v
    return torch.full_like(ref, float(v)) if torch.is_tensor(ref) else float(v)


def derived_F_constants(p):
    """Embedding constants of the full form. Falls back to the original for the tabulated-override path (paper decks)."""
    if any(k.endswith('_tab') for k in p) or 'rhos' in p:
        return _ORIG['derived_F_constants'](p)
    Fe, etha, F2, Fn3, rhom, rhoe = p['Fe'], p['etha'], p['F2'], p['Fn3'], p['rhom'], p['rhoe']
    s, xn, x0, q3 = [_like(p.get(k, CONST[k]), Fe) for k in ('rhos_r', 'rhon_r', 'rho0_r', 'q3')]
    lg = torch.log if torch.is_tensor(Fe) else math.log
    F1 = Fe * 0.0
    d0, dn, y = x0 - 1.0, xn - 1.0, x0 / s
    slope_h = -Fe * etha ** 2 * y ** (etha - 1.0) * lg(y) / s          # dF/d(rho/rhoe) of the high branch at x0
    F3 = (slope_h - 2.0 * F2 * d0) / (3.0 * d0 ** 2)                 # F3_hi
    F0 = Fe * (1.0 - etha * lg(y)) * y ** etha - F2 * d0 ** 2 - F3 * d0 ** 3
    F3l = q3 * F3
    Fn0 = F0 + F2 * dn ** 2 + F3l * dn ** 3
    Fn1 = xn * (2.0 * F2 * dn + 3.0 * F3l * dn ** 2)
    Fn2 = xn ** 2 * (F2 + 3.0 * F3l * dn)
    u = rhom / xn - 1.0
    Fm2 = rhom ** 2 * (2.0 * Fn2 + 6.0 * Fn3 * u) / (2.0 * xn ** 2)
    Fm1 = rhom / xn * (Fn1 + 2.0 * Fn2 * u + 3.0 * Fn3 * u ** 2)
    Fm0 = Fn0 + Fn1 * u + Fn2 * u ** 2 + Fn3 * u ** 3
    Fm3 = Fm0 + Fm2 - Fm1
    return dict(F0=F0, F1=F1, F2=F2, F3=F3, F3l=F3l, Fn0=Fn0, Fn1=Fn1, Fn2=Fn2, Fn3=Fn3, Fm0=Fm0, Fm1=Fm1, Fm2=Fm2, Fm3=Fm3,
                Fe=Fe, etha=etha, rhoe=rhoe, rhos=s * rhoe, rhol=rhom * rhoe, rhon=xn * rhoe, rho0=x0 * rhoe)


def embedding_F(rho, C):
    rho = torch.clamp(rho, min=1e-12)
    rhoe, rhol, rhon, rho0, rhos = C['rhoe'], C['rhol'], C['rhon'], C['rho0'], C.get('rhos', C['rhoe'])
    xm, xn, x0, xh = rho / rhol - 1.0, rho / rhon - 1.0, rho / rhoe - 1.0, rho / rhos
    F_m = C['Fm0'] + C['Fm1'] * xm + C['Fm2'] * xm ** 2 + C['Fm3'] * xm ** 3
    F_n = C['Fn0'] + C['Fn1'] * xn + C['Fn2'] * xn ** 2 + C['Fn3'] * xn ** 3
    F3 = torch.where(x0 < 0, C.get('F3l', C['F3']) * torch.ones_like(x0), C['F3'] * torch.ones_like(x0))
    F_0 = C['F0'] + C['F1'] * x0 + C['F2'] * x0 ** 2 + F3 * x0 ** 3
    F_h = C['Fe'] * (1.0 - C['etha'] * torch.log(xh)) * xh ** C['etha']
    return torch.where(rho < rhol, F_m, torch.where(rho < rhon, F_n, torch.where(rho < rho0, F_0, F_h)))


def _br(p, ref):
    """beta_rho shaped like the beta tensor `ref` (same detach state)."""
    v = p.get('beta_rho')
    if v is None: return ref
    v = v.detach() if not ref.requires_grad and v.requires_grad else v
    return v.reshape(v.shape[0], *([1] * (ref.dim() - 1))) if ref.dim() > 1 else v.reshape(ref.shape)


_BDEF = re.compile(r'(?P<lhs>\b(?:beta_|beta_d)\b)\s*=\s*p\["beta"\](?P<det>\.detach\(\))?\.unsqueeze\(-1\)')
_BSEL = re.compile(r'_be\s*=\s*beta_d if det else beta_')
_BCALL = re.compile(r'electron_density\((?P<a>[^(),]*),(?P<b>[^(),]*),(?P<c>[^(),]*),\s*(?P<bet>beta_|_be)\s*,')


def _rewrite_beta(src):
    n_calls = len(re.findall(r'electron_density\(', src))
    src = _BDEF.sub(lambda m: m.group(0) + f'; {m.group("lhs").replace("beta", "betr")} = _br(p, {m.group("lhs")})', src)
    src = _BSEL.sub(lambda m: m.group(0) + '; _bre = betr_d if det else betr_', src)
    src, k = _BCALL.subn(lambda m: f'electron_density({m.group("a")},{m.group("b")},{m.group("c")}, '
                                     f'{"betr_" if m.group("bet") == "beta_" else "_bre"},', src)
    if k != n_calls: raise RuntimeError(f'zhou_freeform: rewrote {k} of {n_calls} electron_density beta arguments')
    return src, k


def patch(DR):
    if getattr(DR, '_FREEFORM_PATCHED', False): return DR
    import zhou_split_lamda as ZS
    ZS.patch(DR)
    Z = DR._Z; cls = Z.CrEAM_Bulk
    for n in EXTRA:
        if n not in cls.PARAM_NAMES: cls.PARAM_NAMES = tuple(cls.PARAM_NAMES) + (n,)
    names = cls.PARAM_NAMES

    def _unpack(params):
        if params.dim() == 1: params = params.unsqueeze(0)
        p = {n: params[:, i] for i, n in enumerate(names[:params.shape[1]])}
        p.setdefault('lamda_rho', p['lamda']); p.setdefault('beta_rho', p['beta'])
        for k, v in CONST.items(): p.setdefault(k, torch.full_like(p['beta'], v))
        return p
    cls._unpack = staticmethod(_unpack)
    _ORIG['derived_F_constants'] = cls.__dict__['derived_F_constants'].__func__
    _ORIG['embedding_F'] = cls.__dict__['embedding_F'].__func__
    cls.derived_F_constants = staticmethod(derived_F_constants)
    cls.embedding_F = staticmethod(embedding_F)

    g = dict(vars(Z)); g['_lr'] = ZS._lr; g['_br'] = _br; done = []
    for name, fn in list(ZS._ORIG.items()):
        if not inspect.isfunction(fn) or name.startswith('_load'): continue
        try: src = inspect.getsource(fn)
        except (OSError, TypeError): continue
        if 'electron_density(' not in src: continue
        new, k = ZS._rewrite(textwrap.dedent(src)); new, k2 = _rewrite_beta(new)
        ns = {}; exec(compile(new, f'<zhou_freeform:{name}>', 'exec'), g, ns)
        setattr(cls, name, ns[name]); done.append(f'{name}({k2})')
    DR._FREEFORM_PATCHED = True
    print(f'[zhou_freeform] +{",".join(EXTRA)}; methods rewritten: {", ".join(done)}', flush=True)
    return DR


def check(DR, n=200, seed=0):
    """(1) defaults == original constants; (2) F, F', F'' continuity at every junction for random extras."""
    rng = torch.Generator().manual_seed(seed)
    B = n; U = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=rng, dtype=torch.float64)
    p = dict(Fe=U(-8, -1), etha=U(0.2, 1.2), F2=U(0.1, 8), Fn3=U(-5, 30), rhom=U(0.3, 0.55), rhoe=U(5, 40))
    a = _ORIG['derived_F_constants'](dict(p)); b = derived_F_constants(dict(p))
    err_def = max(float((a[k] - b[k]).abs().max()) for k in a if torch.is_tensor(a[k]) and a[k].shape == b[k].shape)
    rho = torch.linspace(0.05, 1.6, 400, dtype=torch.float64)[None] * p['rhoe'][:, None]
    Ca = {k: (v[:, None] if torch.is_tensor(v) and v.dim() == 1 else v) for k, v in a.items()}
    Cb = {k: (v[:, None] if torch.is_tensor(v) and v.dim() == 1 else v) for k, v in b.items()}
    err_F = float((_ORIG['embedding_F'](rho, Ca) - embedding_F(rho, Cb)).abs().max())
    q = dict(p, rhos_r=U(0.9, 1.25), rhon_r=U(0.6, 0.95), rho0_r=U(1.05, 1.4), q3=U(-1, 3))
    q['rhom'] = torch.minimum(q['rhom'], q['rhon_r'] - 0.05)
    C = derived_F_constants(q); C = {k: (v[:, None] if torch.is_tensor(v) and v.dim() == 1 else v) for k, v in C.items()}
    jumps = {}
    for nm, x in (('rhol', C['rhol']), ('rhon', C['rhon']), ('rhoe', C['rhoe']), ('rho0', C['rho0'])):
        out = []
        for sgn in (-1, 1):
            r = (x * (1 + sgn * 1e-9)).clone().requires_grad_(True)
            F = embedding_F(r, C); d1, = torch.autograd.grad(F.sum(), r, create_graph=True); d2, = torch.autograd.grad(d1.sum(), r)
            out.append((F.detach(), d1.detach() * x, d2 * x ** 2))
        jumps[nm] = [float((out[0][i] - out[1][i]).abs().max()) for i in range(3)]
    F0 = embedding_F(torch.full_like(C['rhol'], 1e-12), C)
    return dict(defaults_max_const_diff=err_def, defaults_max_F_diff=err_F, jumps_F_dF_d2F=jumps, F_at_0=float(F0.abs().max()))
