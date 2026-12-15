"""Zhou emulator whose hcp relaxed vacancy is computed per supercell-size group, for opt-in runs only.

Why: CrEAM_Bulk.vacancy_formation_energy_relaxed sizes the hcp vacancy supercell for the WHOLE batch from
its smallest lattice constant (radius = cutoff / min a0 + 0.3, L = floor(2 radius) + 1, radius capped at
6 a). One collapsed row pushes every row in the batch into an L ~ 13 cell, the batch runs out of GPU
memory, and the driver bisects and re-scores it. Ti_free (54 % valid rows) samples ~5x slower than
Mg_free for this reason (wiki: "Ti Sampling Is Slow Because Invalid Rows Inflate the Vacancy Cell").

How: install() registers a copy of the published eam_emulator_Zhou module under its own name in
sys.modules, with CrEAM_Bulk replaced by a subclass. For hcp, the subclass computes the cell size each row
would get alone, groups rows by it, and calls the unchanged published method once per group. Each row's
value then no longer depends on its batch-mates. bcc/fcc are untouched (their radius is fixed).
Opt-in: call install() before `import driver`, only when env ZHOU_VAC_GROUPED=1.
"""
import importlib.util, math, sys, types
from pathlib import Path

import torch

_EMU = Path(__file__).resolve().parents[2] / 'emulators'
NAME = 'eam_emulator_Zhou'


def _load_original():
    spec = importlib.util.spec_from_file_location('_eam_emulator_Zhou_published', _EMU / f'{NAME}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _take(obj, idx, B):
    """Row-slice a params/constants dict (or tensor) along the batch dimension."""
    if isinstance(obj, dict):
        return {k: _take(v, idx, B) for k, v in obj.items()}
    if torch.is_tensor(obj) and obj.dim() >= 1 and obj.shape[0] == B:
        return obj[idx]
    return obj


def install():
    """Register the grouped-vacancy module as `eam_emulator_Zhou`. Idempotent."""
    cur = sys.modules.get(NAME)
    if cur is not None and getattr(cur, 'GROUPED_VACANCY', False):
        return cur
    if cur is not None:
        raise RuntimeError(f'{NAME} was imported before zhou_vacancy_grouped.install(); call install() first')
    orig = _load_original()
    Base = orig.CrEAM_Bulk

    class CrEAM_BulkGroupedVacancy(Base):
        def _row_cell_L(self, a0, p, L):
            common = orig._get_common()
            base_r = common.VACANCY_RMAX_OVER_A['hcp']
            cut = self._cutoff_per_bird(p).detach().reshape(-1)
            a = a0.detach().reshape(-1)
            out = []
            for i in range(a.shape[0]):
                r, _ = common.bounded_cutoff_topology(a[i:i + 1], cut[i:i + 1], minimum=base_r)
                out.append(max(L, int(math.floor(2 * (r + 0.30))) + 1))
            return out

        def vacancy_formation_energy_relaxed(self, a0, E_per_atom_bulk, p, C, L: int = 6,
                                             n_steps: int = 60, reduced: bool = False):
            if self._effective_structure() != 'hcp' or a0.reshape(-1).shape[0] == 1:
                return super().vacancy_formation_energy_relaxed(a0, E_per_atom_bulk, p, C, L=L,
                                                                n_steps=n_steps, reduced=reduced)
            B = a0.reshape(-1).shape[0]
            Ls = self._row_cell_L(a0, p, L)
            groups = {}
            for i, Li in enumerate(Ls):
                groups.setdefault(Li, []).append(i)
            if len(groups) == 1:
                return super().vacancy_formation_energy_relaxed(a0, E_per_atom_bulk, p, C, L=L,
                                                                n_steps=n_steps, reduced=reduced)
            parts, infos = [], []
            for Li, rows in sorted(groups.items()):
                idx = torch.tensor(rows, device=a0.device)
                v, info = super().vacancy_formation_energy_relaxed(
                    a0[idx], E_per_atom_bulk[idx] if torch.is_tensor(E_per_atom_bulk) and E_per_atom_bulk.dim() >= 1 and E_per_atom_bulk.shape[0] == B else E_per_atom_bulk,
                    _take(p, idx, B), _take(C, idx, B), L=L, n_steps=n_steps, reduced=reduced)
                parts.append((idx, v)); infos.append(info)
            E_v = torch.cat([v for _, v in parts])
            order = torch.cat([idx for idx, _ in parts])
            E_v = torch.empty_like(E_v).index_copy(0, order, E_v)
            info = dict(infos[-1])
            mf = [float(i.get('max_force', float('nan'))) for i in infos]
            info.update(max_force=max(mf) if all(math.isfinite(x) for x in mf) else float('nan'),
                        supercell_L=max(groups), vacancy_groups={int(k): len(v) for k, v in groups.items()})
            return E_v, info

    mod = types.ModuleType(NAME)
    mod.__dict__.update({k: v for k, v in orig.__dict__.items() if not k.startswith('__')})
    mod.__file__ = str(Path(__file__).resolve())
    mod.CrEAM_Bulk = CrEAM_BulkGroupedVacancy
    mod.CrEAM_BulkPublished = Base
    mod.GROUPED_VACANCY = True
    sys.modules[NAME] = mod
    print('[zhou_vacancy_grouped] hcp relaxed vacancy grouped by per-row supercell size', flush=True)
    return mod
