"""Official ARC-AGI-1 dataset adapter.

This module does not choose actions or solve tasks. It exposes validated
ARC-AGI-1 examples to Genesis' own reasoning organs (the ``arc`` tool's
solve/rules/check actions reach ``arc_solver``, which consumes these
loaders). Live ARC-AGI-3 play goes through ``worlds/games/official.py``
— the ``arc-agi`` toolkit SDK — not this module.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

DEFAULT_ARC1_ROOT = Path("data/arc/ARC-AGI-1")


class ARCSourceError(RuntimeError):
    """Raised when official ARC resources are missing or malformed."""


def arc1_root(root: str | Path | None = None) -> Path:
    """Resolve the local clone of the official ARC-AGI-1 repository."""
    if root is not None:
        return Path(root).expanduser()
    configured = os.environ.get("GENESIS_ARC1_DIR")
    return Path(configured).expanduser() if configured else DEFAULT_ARC1_ROOT


def list_arc1_tasks(split: str = "training", root: str | Path | None = None) -> list[Path]:
    """List task JSON files from the official ARC-AGI-1 data split."""
    if split not in {"training", "evaluation"}:
        raise ValueError("split must be 'training' or 'evaluation'")
    directory = arc1_root(root) / "data" / split
    if not directory.is_dir():
        raise ARCSourceError(
            f"ARC-AGI-1 {split} data not found at {directory}. "
            "Run scripts/install_arc_resources.sh or set GENESIS_ARC1_DIR."
        )
    return sorted(directory.glob("*.json"))


def _validate_grid(grid: Any, *, context: str) -> list[list[int]]:
    """Validate an ARC color grid and return it unchanged.

    Args:
        grid: Candidate grid represented as nested lists of integer colors.
        context: Location label included in validation errors.

    Raises:
        ARCSourceError: If the grid is empty, ragged, oversized, or invalid.
    """
    if not isinstance(grid, list) or not grid:
        raise ARCSourceError(f"{context}: grid must be a non-empty list")
    if any(not isinstance(row, list) or not row for row in grid):
        raise ARCSourceError(f"{context}: each grid row must be non-empty")
    width = len(grid[0])
    if any(len(row) != width for row in grid):
        raise ARCSourceError(f"{context}: grid must be rectangular")
    if len(grid) > 30 or width > 30:
        raise ARCSourceError(f"{context}: ARC grid dimensions cannot exceed 30x30")
    for row in grid:
        for cell in row:
            if isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9:
                raise ARCSourceError(f"{context}: cells must be integers in range 0..9")
    return grid


def load_arc1_task(path: str | Path) -> dict[str, Any]:
    """Load and validate an ARC task JSON file.

    Both training and test inputs are validated; outputs are validated when
    present. Test outputs remain in the loaded source payload but should be
    removed with :func:`arc1_problem_view` before solving.
    """
    task_path = Path(path)
    try:
        payload = json.loads(task_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ARCSourceError(f"Could not read ARC task {task_path}: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("train"), list):
        raise ARCSourceError(f"{task_path}: expected a task object with a train list")
    if not isinstance(payload.get("test"), list) or not payload["test"]:
        raise ARCSourceError(f"{task_path}: expected a non-empty test list")
    for section in ("train", "test"):
        for index, pair in enumerate(payload[section]):
            if not isinstance(pair, dict) or "input" not in pair:
                raise ARCSourceError(f"{task_path}: {section}[{index}] lacks input grid")
            _validate_grid(pair["input"], context=f"{task_path}:{section}[{index}].input")
            if "output" in pair:
                _validate_grid(pair["output"], context=f"{task_path}:{section}[{index}].output")
    return payload


def arc1_problem_view(
    task: dict[str, Any], *, include_test_outputs: bool = False
) -> dict[str, Any]:
    """Build the agent-facing task view without leaking test answers.

    Training input/output pairs are retained. Test inputs are always retained,
    while test outputs are included only when ``include_test_outputs`` is true.
    """
    train = [
        {"input": pair["input"], "output": pair["output"]}
        for pair in task["train"]
        if "output" in pair
    ]
    tests = []
    for pair in task["test"]:
        test_pair = {"input": pair["input"]}
        if include_test_outputs and "output" in pair:
            test_pair["output"] = pair["output"]
        tests.append(test_pair)
    return {"train": train, "test": tests}
