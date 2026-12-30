"""Spatial substrate — the Rust/Python math twin must agree.

``Self_World/Rust/parietal_lobe/spatial.rs`` owns the grid
field and the transformation group's pure members; the Python
primitives in ``grid.py`` are the reference semantics. Every op
the substrate claims must produce the same grid both ways — a
divergence here is a wrong mind, not a style difference.
"""

import pytest

from Self_World.Python.parietal_lobe.grid import Grid
from Self_World.Python.parietal_lobe.spatial import rust

pytestmark = pytest.mark.skipif(not rust.wired, reason="genesis_body not built")  # noqa: V107 — pytest reads pytestmark by name

SAMPLE = Grid(
    (
        (0, 1, 1, 0, 2),
        (1, 0, 0, 3, 0),
        (0, 0, 4, 0, 0),
        (2, 0, 0, 5, 1),
    )
)

PASTE_IN = Grid(((7, 7), (7, 7)))


def _shift(g: Grid, dr: int, dc: int, clamp: bool) -> Grid:
    from Self_World.Python.parietal_lobe.transforms import _apply_shift

    return _apply_shift(g, dr, dc, clamp)


def _rows(g: Grid) -> list[list[int]]:
    return g.to_lists()


@pytest.mark.parametrize(
    ("op", "params", "expected"),
    [
        ("identity", {}, SAMPLE),
        ("rotate90", {"turns": 1}, SAMPLE.rotate90(1)),
        ("rotate90", {"turns": 2}, SAMPLE.rotate90(2)),
        ("rotate90", {"turns": 3}, SAMPLE.rotate90(3)),
        ("rotate90", {"turns": 4}, SAMPLE.rotate90(4)),
        ("reflect_h", {}, SAMPLE.reflect_h()),
        ("reflect_v", {}, SAMPLE.reflect_v()),
        ("reflect_diag", {}, SAMPLE.reflect_diag()),
        ("scale", {"factor": 2}, SAMPLE.scale(2)),
        ("tile", {"reps_r": 2, "reps_c": 3}, SAMPLE.tile(2, 3)),
        ("crop_to_content", {}, SAMPLE.crop_to_content()),
        ("crop_to_content", {"background": 0}, SAMPLE.crop_to_content(background=0)),
        (
            "recolor",
            {"mapping": {1: 7, 2: 8}},
            SAMPLE.recolor({1: 7, 2: 8}),
        ),
        ("shift", {"dr": 1, "dc": -1, "clamp": False}, _shift(SAMPLE, 1, -1, False)),
        ("shift", {"dr": 1, "dc": -1, "clamp": True}, _shift(SAMPLE, 1, -1, True)),
        ("shift", {"dr": -9, "dc": 9, "clamp": False}, _shift(SAMPLE, -9, 9, False)),
        ("shift", {"dr": -9, "dc": 9, "clamp": True}, _shift(SAMPLE, -9, 9, True)),
        (
            "overlay",
            {"cells": [(0, 0), (3, 4)], "value": 9},
            SAMPLE.overlay(frozenset({(0, 0), (3, 4)}), 9),
        ),
        ("paste", {"other": PASTE_IN, "top": 1, "left": 1}, SAMPLE.paste(PASTE_IN, top=1, left=1)),
        (
            "translate_cells",
            {"cells": [(0, 1), (1, 0)], "dr": 1, "dc": 1, "background": 0},
            SAMPLE.translate_cells(frozenset({(0, 1), (1, 0)}), 1, 1, 0),
        ),
        (
            "crop_to_cells",
            {"cells": [(0, 1), (2, 3)]},
            SAMPLE.crop_to_cells(frozenset({(0, 1), (2, 3)})),
        ),
    ],
)
def test_substrate_matches_python(op: str, params: dict, expected: Grid) -> None:
    """The Rust op must reproduce the Python primitive exactly."""
    params = dict(params)
    other = params.pop("other", None)
    if other is not None:
        params["other"] = _rows(other)
    out = rust.apply(op, SAMPLE, params)
    assert out is not None
    assert _rows(out) == _rows(expected)


def test_accuracy_and_equal_parity() -> None:
    other = SAMPLE.reflect_h()  # same shape — cell-wise comparison valid
    assert rust.accuracy(SAMPLE, SAMPLE) == 1.0
    # Compare against the Python reference computation directly.
    expected = sum(1 for r, c, v in SAMPLE.iter_cells() if v == other.at(r, c)) / (
        SAMPLE.width * SAMPLE.height
    )
    assert rust.accuracy(SAMPLE, other) == pytest.approx(expected)
    # Shape mismatch → 0.0, never an exception.
    assert rust.accuracy(SAMPLE, SAMPLE.scale(2)) == 0.0
    assert rust.equal(SAMPLE, SAMPLE)
    assert not rust.equal(SAMPLE, other)


def test_unknown_op_raises_not_silent() -> None:
    with pytest.raises(ValueError, match="unknown spatial op"):
        rust.apply("not_a_real_op", SAMPLE, {})


def test_substrate_transform_routes_through_rust() -> None:
    """A Transform built by _substrate_op computes via genesis_body."""
    from Self_World.Python.parietal_lobe.transforms import _substrate_op

    fn = _substrate_op("rotate90", {"turns": 1}, lambda g: g.rotate90(1))
    assert _rows(fn(SAMPLE)) == _rows(SAMPLE.rotate90(1))
