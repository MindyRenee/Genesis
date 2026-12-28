"""The spatial substrate's word side — calls into the Rust math.

The math lives in ``Self_World/Rust/src/parietal_lobe/spatial.rs``
and reaches Python through the ``genesis_body`` extension; this
module is that file's word-side mirror — it says what the math is
and what it is for, and hands the calls through.

What the math is: the grid field itself and the transformation
group's pure members — rotations, reflections, recoloring,
translation, scaling, tiling, cropping, and the cell-accuracy the
verifier scores hypotheses with. Scene-dependent transforms
(gravity over perceived objects, enclosed fills, object recoloring)
stay in ``transforms.py``: they consume ``scene.py`` output, and
perception is a different faculty's work, not substrate math.

What it is for: the induction search in ``solver.py`` composes
transforms and verifies them cell-by-cell; when the substrate is
wired, the group operations and the accuracy metric run as Rust
while the search, the grounding, and the competence bookkeeping
stay here — Rust is the math, Python is the words.

When ``genesis_body`` is not built, ``wired`` is False and every
call falls back to the Python primitives in ``grid.py`` —
unwired, honestly absent, never invented.
"""

from __future__ import annotations

from typing import Any

from Self_World.Python.parietal_lobe.grid import Grid

__all__ = ["accuracy", "apply", "equal", "rust_transform", "wired"]

try:
    _body: Any = __import__("genesis_body")

    wired = True
except ImportError:
    _body = None
    wired = False


def _to_lists(grid: Grid) -> list[list[int]]:
    return [list(row) for row in grid.rows()]


def _from_lists(rows: list[list[int]]) -> Grid:
    return Grid.from_lists(rows)


def apply(op: str, grid: Grid, params: dict | None = None) -> Grid | None:
    """Apply a substrate op to *grid* through Rust; ``None`` when the
    op can't apply (same contract as the Python ``Op`` vocabulary).

    Only meaningful when ``wired`` — callers gate on it or use
    :func:`rust_transform`, which falls back transparently.
    """
    if not wired:
        raise RuntimeError("genesis_body is not built — spatial substrate unavailable")
    out = _body.spatial_apply(op, _to_lists(grid), params)
    return None if out is None else _from_lists(out)


def accuracy(a: Grid, b: Grid) -> float:
    """Cell accuracy between two grids — 0.0 on shape mismatch."""
    if not wired:
        if a.shape != b.shape:
            return 0.0
        same = sum(1 for r, c, v in a.iter_cells() if v == b.at(r, c))
        return same / (a.width * a.height)
    return float(_body.spatial_accuracy(_to_lists(a), _to_lists(b)))


def equal(a: Grid, b: Grid) -> bool:
    """Grid equality through the substrate."""
    if not wired:
        return a == b
    return bool(_body.spatial_equal(_to_lists(a), _to_lists(b)))


def rust_transform(name: str, params: dict | None, python_apply: Any) -> Any:
    """A ``TransformFn`` that runs the substrate op in Rust when
    wired, the Python primitive otherwise.

    ``python_apply`` is the fallback callable — the same grid→grid
    (or ``None``-returning) contract either way, so a ``Transform``
    built from this is honest about which substrate computed it.
    """

    def _apply(grid: Grid) -> Grid | None:
        if wired:
            try:
                out = apply(name, grid, params)
                if out is not None:
                    return out
                # Rust declined — the Python primitive may still
                # apply (bounds it checks differently).
            except Exception:  # noqa: BLE001 — fall through to Python
                pass
        return python_apply(grid)

    return _apply
