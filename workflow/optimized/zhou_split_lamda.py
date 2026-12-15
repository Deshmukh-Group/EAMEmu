"""Split the Zhou cutoff lamda into a pair-tail lamda and a density-tail lamda_rho (2026-10-01; user: "Implement and
use this let's see is impact", after the lattice-sum test in wiki "Attractive Pair-Tail Cutoff Sets hcp c-a, Not the
Hard Cutoff": pair-tail lamda -0.05 alone moved Zr c/a 1.6330 -> 1.5868, density lamda -0.05 alone -> 1.6399).

Zhou 2004 uses one lamda in both tails:
    phi(r) = A exp(-alpha (r/re-1)) / (1 + (r/re-kappa)^20) - B exp(-beta (r/re-1)) / (1 + (r/re-lamda)^20)
    f(r)   = fe exp(-beta (r/re-1)) / (1 + (r/re-lamda)^20)
With HCP_SPLIT_LAMDA=1 the form gains a 15th parameter, lamda_rho, used in f(r) only; lamda keeps the pair tail.
lamda_rho = lamda reproduces the 14-parameter form exactly.

What this does, without editing the protected emulator file (patch(DR) replaces methods on the class, as
hcp_a0_fix.py and hcp_vfe_relax.py do):
- CrEAM_Bulk.PARAM_NAMES and boxes.FAMILY_PARAM_NAMES['Zhou'] gain 'lamda_rho' (last, so 15-vectors are the old
  14 plus one); _unpack accepts (B, 14) too and then sets lamda_rho = lamda; boxes._load_csv_centers gives the
  published centres lamda_rho = lamda.
- Every class method that calls electron_density is recompiled from its own source with the density's lamda argument
  replaced by the lamda_rho tensor, so pair terms, densities, surfaces, VFE, C_ij, the setfl closures (_pair_terms,
  used by tools/emu_to_setfl and lattice_scan) all see the split. The source transform is checked: each method must
  have exactly as many electron_density calls rewritten as it contains.
- DR.BoxSpec gets a lamda_rho box entry (a copy of lamda's) when the box json lacks one, written into that json.
minimax_polish.py imports this before building the box and patches its rho-band density and truncation guard.
"""
import inspect, re, textwrap

_ORIG = {}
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


def patch(DR):
    if getattr(DR, '_SPLIT_LAMDA_PATCHED', False): return DR
    Z = DR._Z; cls = Z.CrEAM_Bulk; BM = DR.BOXES_MOD
    if NAME not in cls.PARAM_NAMES: cls.PARAM_NAMES = tuple(cls.PARAM_NAMES) + (NAME,)
    names14 = BM.FAMILY_PARAM_NAMES['Zhou']
    if NAME not in names14:
        BM.FAMILY_PARAM_NAMES['Zhou'] = type(names14)(list(names14) + [NAME])
    # published CSV centres have 14 columns: read them with the 14 names, then lamda_rho = lamda
    _csv = BM._load_csv_centers
    def _load_csv_centers(family):
        if family != 'Zhou': return _csv(family)
        cur = BM.FAMILY_PARAM_NAMES['Zhou']; BM.FAMILY_PARAM_NAMES['Zhou'] = names14
        try: out = _csv(family)
        finally: BM.FAMILY_PARAM_NAMES['Zhou'] = cur
        for v in out.values(): v.setdefault(NAME, v['lamda'])
        return out
    _ORIG['_load_csv_centers'] = _csv; BM._load_csv_centers = _load_csv_centers
    for mb in BM.BOXES['Zhou'].values():   # default per-metal boxes: lamda_rho takes lamda's
        if NAME not in mb and 'lamda' in mb: mb[NAME] = mb['lamda']

    def _unpack(params):
        if params.dim() == 1: params = params.unsqueeze(0)
        names = cls.PARAM_NAMES; p = {n: params[:, i] for i, n in enumerate(names[:params.shape[1]])}
        p.setdefault(NAME, p['lamda'])
        return p
    _ORIG['_unpack'] = cls.__dict__['_unpack']; cls._unpack = staticmethod(_unpack)

    g = dict(vars(Z)); g['_lr'] = _lr; done = []
    for name, fn in list(vars(cls).items()):
        if not inspect.isfunction(fn): continue
        try: src = inspect.getsource(fn)
        except (OSError, TypeError): continue
        if 'electron_density(' not in src or name == 'electron_density': continue
        new, k = _rewrite(textwrap.dedent(src))
        ns = {}; exec(compile(new, f'<zhou_split_lamda:{name}>', 'exec'), g, ns)
        _ORIG[name] = fn; setattr(cls, name, ns[name]); done.append(f'{name}({k})')

    _init = DR.BoxSpec.__init__
    def __init__(self, family, metal, device, *a, box_json=None, **k):
        if family == 'Zhou' and box_json is not None and NAME not in box_json and 'lamda' in box_json:
            box_json[NAME] = dict(box_json['lamda'])
        _init(self, family, metal, device, *a, box_json=box_json, **k)
    DR.BoxSpec.__init__ = __init__
    DR._SPLIT_LAMDA_PATCHED = True
    print(f'[zhou_split_lamda] 15th parameter {NAME} (density-tail lamda); methods rewritten: {", ".join(done)}', flush=True)
    return DR
