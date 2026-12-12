"""ARC-AGI-1 bridge into Genesis' existing symbolic spatial reasoner.

No external model is used. Demonstration pairs are converted into Genesis
Grid/Example objects and solved by SpatialReasoner; only exactly verified
training rules produce predictions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from parietal_lobe.arc_sources import arc1_problem_view, load_arc1_task
from parietal_lobe.grid import Grid
from parietal_lobe.spatial import SpatialReasoner
from parietal_lobe.transforms import Example


@dataclass
class ARC1SolveResult:
    """Machine-readable result for one ARC-AGI-1 task."""

    task_path: str
    solved: bool
    predictions: list[list[list[int]]] = field(default_factory=list)
    # Up to ``num_guesses`` attempts, each a prediction per test input.
    guesses: list[list[list[list[int]]]] = field(default_factory=list)
    rule: str | None = None
    verified_rules: list[str] = field(default_factory=list)
    nodes_explored: int = 0
    failure: str | None = None


def solve_arc1_task(
    task_path: str | Path,
    *,
    reasoner: SpatialReasoner | None = None,
    max_depth: int = 2,
    beam_width: int = 32,
    max_nodes: int = 2000,
    time_budget: float = 30.0,
    num_guesses: int = 2,
) -> ARC1SolveResult:
    """Solve one task with Genesis' existing spatial reasoner.

    The solver sees training outputs and test inputs only. Test outputs are
    intentionally stripped before constructing the problem presented to it.
    A prediction is returned only when a rule exactly reproduces every
    demonstration output.
    """
    payload = load_arc1_task(task_path)
    problem = arc1_problem_view(payload)
    examples: list[Example] = [
        (Grid.from_lists(pair["input"]), Grid.from_lists(pair["output"]))
        for pair in problem["train"]
    ]
    tests = [Grid.from_lists(pair["input"]) for pair in problem["test"]]
    active_reasoner = reasoner or SpatialReasoner()
    solution = active_reasoner.solve(
        examples,
        tests,
        max_depth=max_depth,
        beam_width=beam_width,
        max_nodes=max_nodes,
        time_budget=time_budget,
        num_guesses=num_guesses,
    )
    return ARC1SolveResult(
        task_path=str(task_path),
        solved=solution.solved,
        predictions=[grid.to_lists() for grid in solution.predictions],
        guesses=[
            [grid.to_lists() for grid in guess]
            for guess in (getattr(solution, "guesses", None) or [solution.predictions])
            if guess
        ],
        rule=solution.hypothesis.describe() if solution.hypothesis else None,
        verified_rules=solution.verified_rules,
        nodes_explored=solution.nodes_explored,
        failure=solution.failure.describe() if solution.failure else None,
    )


# ── The organism's induction organs ─────────────────────────────
#
# The running mind registers its persistent organs here at startup
# (mind.py). Solves and demonstrations then accumulate HER learned
# rules, family priors, and exemplar pairs — the way a person gets
# better at puzzles they've actually seen — instead of a throwaway
# reasoner born and buried per call. Nothing claimed means callers
# fall back to fresh organs, which is what the standalone scripts
# get.

_claimed_organs: dict[str, object] = {}


def claim_arc1_organs(
    *,
    spatial_reasoner: object | None = None,
    dlpfc: object | None = None,
    example_inductor: object | None = None,
) -> None:
    """Register the mind's persistent ARC-1 induction organs.

    Called once by the mind after its frontal lobe exists. Passing
    None for an organ leaves any previously claimed one in place —
    organs are claimed, never silently dropped.
    """
    for name, organ in (
        ("spatial_reasoner", spatial_reasoner),
        ("dlpfc", dlpfc),
        ("example_inductor", example_inductor),
    ):
        if organ is not None:
            _claimed_organs[name] = organ


def arc1_organ(name: str) -> object | None:
    """The claimed organ by name, or None when no mind has registered."""
    return _claimed_organs.get(name)


@dataclass
class ARC1InductionResult:
    """What the exemplar-induction organ made of one task."""

    task_path: str
    rule: str | None
    status: str
    # One entry per test input: the induced answer, or None where
    # neither the rule nor exemplar similarity could answer.
    predictions: list[list[list[int]] | None] = field(default_factory=list)


def induce_arc1_with_organs(task_path: str | Path) -> ARC1InductionResult | None:
    """Feed one task's demonstrations to her ExampleInductor.

    The inductor's pair store is persistent memory: every task she's
    seen stays a retrievable demonstration, and a rule induced on
    earlier puzzles is offered first on new ones (the same prior-
    over-hypotheses bias the spatial reasoner carries). Returns None
    when no mind has claimed an inductor — callers should treat that
    as "no exemplar route available", not as failure.
    """
    inductor = _claimed_organs.get("example_inductor")
    if inductor is None:
        return None
    # The claimed organ is the frontal lobe's ExampleInductor — the
    # bank stores it untyped so this module never imports the frontal
    # package; the duck-typed calls below are its documented API.
    inductor = cast(Any, inductor)

    payload = load_arc1_task(task_path)
    problem = arc1_problem_view(payload)
    inductor.begin_frame()
    for pair in problem["train"]:
        inductor.observe(
            Grid.from_lists(pair["input"]),
            Grid.from_lists(pair["output"]),
        )
    rule = inductor.induce()
    predictions: list[list[list[int]] | None] = []
    for pair in problem["test"]:
        pred = inductor.apply(Grid.from_lists(pair["input"]))
        predictions.append(pred.to_lists() if pred is not None else None)
    status_raw = getattr(inductor, "status", "")
    return ARC1InductionResult(
        task_path=str(task_path),
        rule=rule.describe() if rule is not None else None,
        status=str(getattr(status_raw, "value", status_raw)),
        predictions=predictions,
    )
