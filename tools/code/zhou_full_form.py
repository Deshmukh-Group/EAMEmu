"""Full Zhou form: five more per-element constants as free parameters (20 in all), for the setfl writer.

The 15-parameter split-lamda form (zhou_split_lamda.py) fixes five constants that Zhou's own database code
(LAMMPS tools/eam_database/create.f) sets per element. The full form frees them; all five are ratios, so fe/rhoe
stays a gauge:

  beta_rho  density decay: f(r) = fe exp(-beta_rho (r/re-1)) / (1 + (r/re-lamda_rho)^20)       (create.f beta1; = beta)
  rhos_r    rho_s / rho_e, high-density branch F = Fe (1 - etha ln(rho/rho_s)) (rho/rho_s)^etha  (create.f rhos;  = 1)
  rhon_r    rho_n / rho_e, lower edge of the middle branch                                      (create.f rhol;  = 0.85)
  rho0_r    rho_0 / rho_e, upper edge of the middle branch                                      (create.f rhoh;  = 1.15)
  q3        middle-branch cubic below rho_e over the one above it (create.f Fm3 / Fm4)          (= 1)

The values in brackets give back the 15-parameter form. The pair function phi(r) is unchanged.

Embedding, with rho in units of rho_e (F1 = 0 as in the paper; F, F' and F'' continuous at rho_e):
  rho >= x0          : Fe (1 - etha ln(rho/s)) (rho/s)^etha,                s = rhos_r, x0 = rho0_r
  1 <= rho < x0      : F0 + F2 d^2 + F3_hi d^3,  d = rho - 1     (F3_hi and F0 match slope and value at x0)
  xn <= rho < 1      : F0 + F2 d^2 + F3_lo d^3,  F3_lo = q3 F3_hi
  rhom <= rho < xn   : Fn0 + Fn1 u + Fn2 u^2 + Fn3 u^3, u = rho/xn - 1  (value, slope, curvature matched at xn; Fn3 free)
  rho < rhom         : Fm0..Fm3 cubic in rho/rhom - 1  (C2 at rhom, Fm3 from F(0) = 0)

Rows with 20 entries use the full form. Rows with 14 or 15 entries use the original code path unchanged, so every
earlier table regenerates exactly as before. Full-form rows also use the guarded lattice solver the shipped
full-form potential was fitted and validated with (campaign hcp_a0_fix.py): Newton steps clipped to 5 % of
lattice_x, a downhill step where d2E/da2 <= 0, 40 iterations, and the final implicit step only where the curve is
convex. The solver sets the table's a0 and its density grid (rho_max = 4 rho_bulk); it does not change phi, f or F.

patch(Z) applies all of this to the module eam_emulator_Zhou (Z) in place, including the split-lamda patch, and is
safe to call twice and in either order with zhou_split_lamda.patch.
"""
import ast, inspect, math, re, textwrap
import torch
import zhou_split_lamda as ZS

EXTRA = ('beta_rho', 'rhos_r', 'rhon_r', 'rho0_r', 'q3')
CONST = dict(rhos_r=1.0, rhon_r=0.85, rho0_r=1.15, q3=1.0)
_ORIG = {}


def _full(p):
    return 'q3' in p


def _like(v, ref):
    if torch.is_tensor(v): return v
    return torch.full_like(ref, float(v)) if torch.is_tensor(ref) else float(v)


def derived_F_constants(p):
    """Embedding constants. 14/15-entry rows (and tabulated-override decks) take the original method."""
    if not _full(p) or any(k.endswith('_tab') for k in p) or 'rhos' in p:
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
    """F(rho). Constants from a 14/15-entry row (no 'F3l') take the original method."""
    if 'F3l' not in C:
        return _ORIG['embedding_F'](rho, C)
    rho = torch.clamp(rho, min=1e-12)
    rhoe, rhol, rhon, rho0, rhos = C['rhoe'], C['rhol'], C['rhon'], C['rho0'], C.get('rhos', C['rhoe'])
    xm, xn, x0, xh = rho / rhol - 1.0, rho / rhon - 1.0, rho / rhoe - 1.0, rho / rhos
    F_m = C['Fm0'] + C['Fm1'] * xm + C['Fm2'] * xm ** 2 + C['Fm3'] * xm ** 3
    F_n = C['Fn0'] + C['Fn1'] * xn + C['Fn2'] * xn ** 2 + C['Fn3'] * xn ** 3
    F3 = torch.where(x0 < 0, C.get('F3l', C['F3']) * torch.ones_like(x0), C['F3'] * torch.ones_like(x0))
    F_0 = C['F0'] + C['F1'] * x0 + C['F2'] * x0 ** 2 + F3 * x0 ** 3
    F_h = C['Fe'] * (1.0 - C['etha'] * torch.log(xh)) * xh ** C['etha']
    return torch.where(rho < rhol, F_m, torch.where(rho < rhon, F_n, torch.where(rho < rho0, F_0, F_h)))


# guarded lattice solver (campaign hcp_a0_fix.py), full-form rows only
N_STEPS, CLIP, DESCENT = 40, 0.05, 0.005


def equilibrium_lattice(self, p, C, n_steps=25):
    if not _full(p):
        return _ORIG['equilibrium_lattice'](self, p, C, n_steps)
    a_init = p["lattice_x"].detach().clone()
    a = a_init.clone()
    p_det = {k: v.detach() for k, v in p.items()}
    C_det = {k: v.detach() for k, v in C.items()}
    hmax, hdesc = CLIP * a_init.abs(), DESCENT * a_init.abs()
    for _ in range(max(n_steps, N_STEPS)):
        with torch.enable_grad():
            a_g = a.detach().requires_grad_(True)
            E = self.total_energy(a_g, p_det, C_det).sum()
            (dE,) = torch.autograd.grad(E, a_g, create_graph=True)
            (d2E,) = torch.autograd.grad(dE.sum(), a_g)
        dE, d2E = dE.detach(), d2E.detach()
        newton = torch.maximum(torch.minimum(dE / (d2E + 1e-12), hmax), -hmax)
        step = torch.where(d2E > 0, newton, torch.sign(dE) * hdesc)
        step = torch.where(torch.isfinite(step), step, torch.zeros_like(step))
        a = a - step
    a_star = a.detach()
    a_var = a_star.clone().requires_grad_(True)
    E = self.total_energy(a_var, p, C).sum()
    (dE,) = torch.autograd.grad(E, a_var, create_graph=True)
    (d2E,) = torch.autograd.grad(dE.sum(), a_var, create_graph=True)
    convex = d2E.detach() > 0
    return a_star - torch.where(convex, dE / (d2E + 1e-12), 0.0 * dE)


def _br(p, ref):
    """beta_rho shaped like the beta tensor `ref` (same detach state); ref itself for a 14/15-entry row."""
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
    if k != n_calls: raise RuntimeError(f'zhou_full_form: rewrote {k} of {n_calls} electron_density beta arguments')
    return src, k


def _original_sources(Z):
    """{method name: source} for every CrEAM_Bulk method that calls electron_density, read from the module file
    (so it works whether or not zhou_split_lamda has already replaced those methods)."""
    src = inspect.getsource(Z)
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == 'CrEAM_Bulk')
    out = {}
    for n in cls.body:
        if isinstance(n, ast.FunctionDef) and not n.decorator_list and n.name != 'electron_density':
            s = textwrap.dedent(ast.get_source_segment(src, n, padded=True))
            if 'electron_density(' in s: out[n.name] = s
    return out


def patch(Z):
    """Apply the full form (and the split-lamda patch) to eam_emulator_Zhou (the module object Z)."""
    cls = Z.CrEAM_Bulk
    if getattr(cls, '_FULL_FORM_PATCHED', False): return Z
    sources = _original_sources(Z)
    ZS.patch(Z)
    for n in EXTRA:
        if n not in cls.PARAM_NAMES: cls.PARAM_NAMES = tuple(cls.PARAM_NAMES) + (n,)
    _ORIG['derived_F_constants'] = cls.__dict__['derived_F_constants'].__func__
    _ORIG['embedding_F'] = cls.__dict__['embedding_F'].__func__
    _ORIG['equilibrium_lattice'] = cls.__dict__['equilibrium_lattice']
    cls.derived_F_constants = staticmethod(derived_F_constants)
    cls.embedding_F = staticmethod(embedding_F)
    cls.equilibrium_lattice = equilibrium_lattice
    g = dict(vars(Z)); g['_lr'] = ZS._lr; g['_br'] = _br
    for name, s in sources.items():
        new, _ = ZS._rewrite(s); new, _ = _rewrite_beta(new)
        ns = {}; exec(compile(new, f'<zhou_full_form:{name}>', 'exec'), g, ns)
        setattr(cls, name, ns[name])
    cls._FULL_FORM_PATCHED = True
    return Z
