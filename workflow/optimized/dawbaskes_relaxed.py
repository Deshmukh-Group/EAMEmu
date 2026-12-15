"""Daw-Baskes emulator with converged relaxed surfaces, for DawBaskes runs only.

Why: driver.py pins DawBaskes to `slab_unrel`, and the emulator's `newton` branch takes one Newton
step, where eam_common's variational floor returns the unrelaxed value. Both score unrelaxed
surfaces, which run 3-9 % above LAMMPS's relaxed slabs. With 5-20 Newton steps on 4 relaxed layers
the emulator matches LAMMPS S_RELAX to about 0.01 % (wiki: "DawBaskes Fidelity Gap Is the Surface
Method").

How: install() registers a copy of the published module under the name `eam_emulator_DawBaskes`
in sys.modules, with DawBaskesEAM replaced by a subclass whose forward() computes relaxed surfaces
for every surface_method except 'halfspace'. driver.py, the emulator and eam_common stay unchanged;
call install() before `import driver` in any process that runs a DawBaskes pair, and only there.

Settings: env DB_SURF_NEWTON="n_newton,n_relax,n_layers" (default 5,4,12: within 0.1 % of LAMMPS relaxed Ni surfaces, 7x cheaper than 20,4,16).
"""
import importlib.util, os, sys, types
from pathlib import Path

_EMU = Path(__file__).resolve().parents[2] / 'emulators'
NAME = 'eam_emulator_DawBaskes'


def _settings():
    n_newton, n_relax, n_layers = (int(x) for x in os.environ.get('DB_SURF_NEWTON', '5,4,12').split(','))
    return n_newton, n_relax, n_layers


def _load_original():
    spec = importlib.util.spec_from_file_location('_eam_emulator_DawBaskes_published', _EMU / f'{NAME}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def install():
    """Register the relaxed-surface module as `eam_emulator_DawBaskes`. Idempotent."""
    cur = sys.modules.get(NAME)
    if cur is not None and getattr(cur, 'RELAXED_SURFACES', False):
        return cur
    if cur is not None:
        raise RuntimeError(f'{NAME} was imported before dawbaskes_relaxed.install(); call install() first')
    orig = _load_original()
    common = orig._common
    Base = orig.DawBaskesEAM

    class DawBaskesEAMRelaxed(Base):
        """DawBaskesEAM whose forward() reports relaxed slab surfaces (converged Newton)."""

        def surface_energies_converged(self, a0, E_per_atom_bulk, p):
            n_newton, n_relax, n_layers = _settings()
            return common.surface_energies_slab_relaxed(
                lambda detach: self._pair_terms(p, detach=detach), a0, E_per_atom_bulk, self.structure,
                n_layers=n_layers, n_relax=n_relax, n_newton=n_newton, rmax_over_a=self.RHO_CUT_OVER_A0)

        def forward(self, params, surface_method: str = 'slab_unrel'):
            if surface_method == 'halfspace':
                return super().forward(params, surface_method)
            # Base.forward with surfaces from the converged relaxed slab; everything else identical.
            out = super().forward(params, surface_method='slab_unrel')
            p = params.to(dtype=out['lattice_constant'].dtype)
            if p.dim() == 1:
                p = p.unsqueeze(0)
            surf = self.surface_energies_converged(out['lattice_constant'], out['E_per_atom'], p)
            out.update(S100=surf['S100'], S110=surf['S110'], S111=surf['S111'])
            return out

    mod = types.ModuleType(NAME)
    mod.__dict__.update({k: v for k, v in orig.__dict__.items() if not k.startswith('__')})
    mod.__file__ = str(Path(__file__).resolve())
    mod.DawBaskesEAM = DawBaskesEAMRelaxed
    mod.DawBaskesEAMPublished = Base
    mod.RELAXED_SURFACES = True
    sys.modules[NAME] = mod
    print(f'[dawbaskes_relaxed] relaxed surfaces on (n_newton, n_relax, n_layers) = {_settings()}', flush=True)
    return mod
