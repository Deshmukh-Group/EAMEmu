"""Split-lamda Zhou form: a 15th parameter, lamda_rho, for the electron-density tail.

Zhou, Johnson and Wadley (2004) use one cutoff parameter lamda in two tails:
    phi(r) = A exp(-alpha (r/re-1)) / (1 + (r/re-kappa)^20) - B exp(-beta (r/re-1)) / (1 + (r/re-lamda)^20)
    f(r)   = fe exp(-beta (r/re-1)) / (1 + (r/re-lamda)^20)
The split form keeps lamda in phi(r) and uses lamda_rho in f(r). lamda_rho = lamda gives back the 14-parameter form,
and a 14-entry vector still reads as before (lamda_rho is set to lamda).

patch(Z) applies this to the module eam_emulator_Zhou in place: it appends lamda_rho to CrEAM_Bulk.PARAM_NAMES and
rewrites every CrEAM_Bulk method that calls electron_density so the density takes lamda_rho. Each method must have
all of its electron_density calls rewritten, or patch() raises.
"""
import inspect, re, textwrap

NAME = 'lamda_rho'


def _lr(p, ref):
    """lamda_rho shaped like the lamda tensor `ref` taken from p['lamda'] (same detach state as ref)."""
    v = p.get(NAME)
    if v is None: return ref
    v = v.detach() if not ref.requires_grad and v.requires_grad else v
    return v.reshape(v.shape[0], *([1] * (ref.dim() - 1))) if ref.dim() > 1 else v.reshape(ref.shape)


_DEF = re.compile(r'(?P<lhs>\b(?:lamda_|lamda_d)\b)\s*=\s*p\["lamda"\](?P<det>\.detach\(\))?\.unsqueeze\(-1\)')
_SEL = re.compile(r'_la\s*=\s*lamda_d if det else lamda_')
_CALL = re.compile(r'electron_density\((?P<args>[^()]*?),\s*(?P<lam>lamda_|_la)\s*\)')


def _rewrite(src):
    n_calls = len(re.findall(r'electron_density\(', src))
    src = _DEF.sub(lambda m: m.group(0) + f'; {m.group("lhs").replace("lamda", "lamdr")} = _lr(p, {m.group("lhs")})', src)
    src = _SEL.sub(lambda m: m.group(0) + '; _lr_ = lamdr_d if det else lamdr_', src)
    src, k = _CALL.subn(lambda m: f'electron_density({m.group("args")}, {"lamdr_" if m.group("lam") == "lamda_" else "_lr_"})', src)
    if k != n_calls: raise RuntimeError(f'zhou_split_lamda: rewrote {k} of {n_calls} electron_density calls')
    return src, k


def patch(Z):
    """Apply the split to eam_emulator_Zhou (the module object Z). Safe to call twice."""
    cls = Z.CrEAM_Bulk
    if getattr(cls, '_SPLIT_LAMDA_PATCHED', False): return Z
    cls.PARAM_NAMES = tuple(cls.PARAM_NAMES) + (NAME,)

    def _unpack(params):
        if params.dim() == 1: params = params.unsqueeze(0)
        names = cls.PARAM_NAMES; p = {n: params[:, i] for i, n in enumerate(names[:params.shape[1]])}
        p.setdefault(NAME, p['lamda'])
        return p
    cls._unpack = staticmethod(_unpack)

    g = dict(vars(Z)); g['_lr'] = _lr
    for name, fn in list(vars(cls).items()):
        if not inspect.isfunction(fn): continue
        try: src = inspect.getsource(fn)
        except (OSError, TypeError): continue
        if 'electron_density(' not in src or name == 'electron_density': continue
        new, _ = _rewrite(textwrap.dedent(src))
        ns = {}; exec(compile(new, f'<zhou_split_lamda:{name}>', 'exec'), g, ns)
        setattr(cls, name, ns[name])
    cls._SPLIT_LAMDA_PATCHED = True
    return Z
