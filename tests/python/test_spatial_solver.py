"""Spatial reasoner — the parietal grid→rule→prediction organ.

The package is held by the cognition engine (``spatial_reasoner``)
but exercised here directly: transitions in, verified rule out,
predictions on held-out grids. Covers the public surface the engine
relies on — ``solve``, ``learn``/``learned_rules``, ``perceive`` —
so a dormant organ can't rot silently.
"""

from Self_World.Python.parietal_lobe.grid import Grid
from Self_World.Python.parietal_lobe.scene import perceive
from Self_World.Python.parietal_lobe.spatial import (
    SpatialReasoner,
    SpatialSolution,
)
from Self_World.Python.parietal_lobe.transforms import Transform, Transition


def _shift_right(before: Grid) -> Grid:
    """Move every filled cell one column right (the taught rule)."""
    rows = []
    for r in range(before.height):
        row = [before.at(r, c - 1) if c > 0 else 0 for c in range(before.width)]
        rows.append(tuple(row))
    return Grid(tuple(rows))


def _pair(seed: tuple[tuple[int, ...], ...]) -> Transition:
    before = Grid(seed)
    return before, _shift_right(before)


def test_solve_induces_rule_and_predicts() -> None:
    """Two demonstrations of shift-right; a third grid gets predicted."""
    reasoner = SpatialReasoner()
    transitions = [
        _pair(((1, 0, 0), (0, 0, 0), (0, 0, 0))),
        _pair(((0, 0, 0), (0, 1, 0), (0, 0, 0))),
    ]
    query = Grid(((1, 0, 0), (0, 0, 0), (0, 0, 0)))
    solution = reasoner.solve(transitions, [query], beam_width=8, max_nodes=200)

    assert isinstance(solution, SpatialSolution)
    assert solution.solved
    assert solution.hypothesis is not None
    assert len(solution.predictions) == 1
    assert solution.predictions[0].at(0, 1) == 1
    assert solution.predictions[0].at(0, 0) == 0


def test_solve_unsolvable_returns_failure_info() -> None:
    """Contradictory evidence must not verify — no function maps one
    input to two different outputs."""
    reasoner = SpatialReasoner()
    same_in = Grid(((1, 0), (0, 0)))
    transitions = [
        (same_in, Grid(((0, 1), (1, 0)))),
        (same_in, Grid(((1, 1), (0, 0)))),
    ]
    solution = reasoner.solve(transitions, [Grid(((1, 0), (0, 0)))], beam_width=4, max_nodes=100)

    assert not solution.solved
    assert solution.predictions == []
    # hypothesis holds the best near-miss for failure analysis, not a
    # verified rule — solved=False is the verdict that matters.
    assert solution.hypothesis is None or solution.hypothesis.exact == 0


def test_learn_dedups_and_exposes_rules() -> None:
    """learn() remembers verified rules once; learned_rules is read-only."""
    reasoner = SpatialReasoner()
    identity = Transform("test:identity", lambda g: g, {})
    reasoner.learn([identity])
    reasoner.learn([identity])  # duplicate describe() must not double-store
    reasoner.learn([identity, identity])  # multi-step → also a macro-rule

    rules = reasoner.learned_rules
    assert isinstance(rules, tuple)
    names = [t.name for t in rules]
    assert names.count("test:identity") == 1
    assert any(n.startswith("macro:") for n in names)


def test_perceive_returns_scene() -> None:
    """The perceptual front end parses a grid into a Scene."""
    scene = perceive(Grid(((1, 1, 0), (0, 0, 0))))
    assert scene is not None
    assert scene.objects or scene.relations is not None


def test_package_exports_match_all() -> None:
    """Every name in __all__ resolves — the package surface is honest."""
    import Self_World.Python.parietal_lobe.spatial as spatial

    missing = [name for name in spatial.__all__ if not hasattr(spatial, name)]
    assert missing == []
