"""Exact commensurate orthogonal supercells for canonical BCC/FCC/HCP GSFE.

LAMMPS ``lattice ... orient`` reports axis-aligned *bounding-box spacings* of
the rotated conventional cell.  Arbitrary integer multiples of those spacings
need not be lattice translations and can therefore create a hidden periodic
boundary defect.  These builders instead use three explicit, mutually
orthogonal lattice-translation vectors.  Atom counts are checked against the
primitive-cell volume before a data file is written.
"""
from __future__ import annotations

import math
from pathlib import Path


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _unit(v):
    n = math.sqrt(_dot(v, v))
    return tuple(x / n for x in v)


def _cubic_atoms(structure: str, a0: float, repeats: tuple[int, int, int]):
    if structure == "bcc":
        # Orthogonal translations: a/2[1 -1 1], a[1 -1 -2], a[1 1 0].
        axes = (_unit((1, -1, 1)), _unit((1, -1, -2)), _unit((1, 1, 0)))
        base_lengths = (math.sqrt(3) * a0 / 2, math.sqrt(6) * a0,
                        math.sqrt(2) * a0)
        basis = ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5))
        atoms_per_base = 6
        plane_spacing = a0 / math.sqrt(2)
    elif structure == "fcc":
        # Orthogonal translations: a/2[1 1 -2], a/2[-1 1 0], a[1 1 1].
        axes = (_unit((1, 1, -2)), _unit((-1, 1, 0)), _unit((1, 1, 1)))
        base_lengths = (math.sqrt(6) * a0 / 2, math.sqrt(2) * a0 / 2,
                        math.sqrt(3) * a0)
        basis = ((0.0, 0.0, 0.0), (0.5, 0.5, 0.0),
                 (0.5, 0.0, 0.5), (0.0, 0.5, 0.5))
        atoms_per_base = 6
        plane_spacing = a0 / math.sqrt(3)
    else:
        raise ValueError(structure)

    lengths = tuple(n * length for n, length in zip(repeats, base_lengths))
    # A conservative conventional-coordinate enumeration box.  Projection
    # performs the exact selection into the oriented half-open cell.
    span = int(math.ceil(sum(lengths) / a0)) + 3
    tol = 2.0e-9 * a0
    atoms = []
    for i in range(-span, span + 1):
        for j in range(-span, span + 1):
            for k in range(-span, span + 1):
                for b in basis:
                    r = (a0 * (i + b[0]), a0 * (j + b[1]), a0 * (k + b[2]))
                    q = [_dot(r, axis) for axis in axes]
                    if all(-tol <= q[d] < lengths[d] - tol for d in range(3)):
                        atoms.append(tuple(0.0 if abs(x) < tol else x for x in q))

    expected = atoms_per_base * repeats[0] * repeats[1] * repeats[2]
    if len(atoms) != expected:
        raise ValueError(
            f"{structure} oriented enumeration found {len(atoms)} atoms, "
            f"expected {expected}")

    # Put z=0 and z=Lz/2 exactly halfway between crystallographic planes.  The
    # mid-plane fault and its tilt-healed periodic boundary then both lie
    # between crystallographic planes; no atom lies on either cut.
    shifted = []
    for x, y, z in atoms:
        zp = (z + 0.5 * plane_spacing) % lengths[2]
        shifted.append((x, y, zp))
    return lengths, shifted, base_lengths[0]


def _hcp_atoms(a0: float, ca: float, repeats: tuple[int, int, int]):
    c = ca * a0
    base_lengths = (a0, math.sqrt(3) * a0, c)
    lengths = tuple(n * length for n, length in zip(repeats, base_lengths))
    basis = ((0.0, 0.0, 0.0), (0.5, 0.5, 0.0),
             (0.5, 1.0 / 6.0, 0.5), (0.0, 2.0 / 3.0, 0.5))
    atoms = []
    for i in range(repeats[0]):
        for j in range(repeats[1]):
            for k in range(repeats[2]):
                for bx, by, bz in basis:
                    atoms.append(((i + bx) * base_lengths[0],
                                  (j + by) * base_lengths[1],
                                  ((k + bz) * base_lengths[2] + 0.25 * c)
                                  % lengths[2]))
    expected = 4 * repeats[0] * repeats[1] * repeats[2]
    if len(atoms) != expected:  # pragma: no cover - guards future edits
        raise ValueError(f"hcp generated {len(atoms)} atoms, expected {expected}")
    return lengths, atoms, base_lengths[1]


def build_periodic_cell(structure: str, a0: float, ca: float | None = None):
    """Return ``(box_lengths, atoms, full_slip_period)`` in Angstrom."""
    if structure == "bcc":
        return _cubic_atoms("bcc", a0, (6, 3, 12))
    if structure == "fcc":
        return _cubic_atoms("fcc", a0, (5, 6, 8))
    if structure == "hcp":
        if ca is None:
            raise ValueError("HCP requires c/a")
        return _hcp_atoms(a0, ca, (6, 4, 12))
    raise ValueError(structure)


def write_lammps_data(path: Path, structure: str, a0: float,
                      ca: float | None = None):
    lengths, atoms, period = build_periodic_cell(structure, a0, ca)
    lines = [
        f"Exact periodic {structure.upper()} GSFE cell",
        "",
        f"{len(atoms)} atoms",
        "1 atom types",
        "",
        f"0.0 {lengths[0]:.16g} xlo xhi",
        f"0.0 {lengths[1]:.16g} ylo yhi",
        f"0.0 {lengths[2]:.16g} zlo zhi",
        "",
        "Masses",
        "",
        "1 1.0",
        "",
        "Atoms # atomic",
        "",
    ]
    lines.extend(
        f"{i} 1 {x:.16g} {y:.16g} {z:.16g}"
        for i, (x, y, z) in enumerate(atoms, 1))
    path.write_text("\n".join(lines) + "\n")
    return {"lengths_A": lengths, "n_atoms": len(atoms), "period_A": period}
