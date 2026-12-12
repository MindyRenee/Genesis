"""Tests for ARC-AGI-1 dataset validation."""

from __future__ import annotations

import json

import pytest
from parietal_lobe.arc_sources import (
    ARCSourceError,
    arc1_problem_view,
    list_arc1_tasks,
    load_arc1_task,
)


def test_arc1_problem_view_hides_test_outputs_by_default() -> None:
    """Ensure test answers are absent from the default problem view."""
    task = {
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[2]], "output": [[3]]}],
    }
    view = arc1_problem_view(task)
    assert view["train"] == [{"input": [[0]], "output": [[1]]}]
    assert view["test"] == [{"input": [[2]]}]


def test_arc1_problem_view_can_include_test_outputs_explicitly() -> None:
    """Allow test answers only when explicitly requested for analysis."""
    task = {"train": [], "test": [{"input": [[2]], "output": [[3]]}]}
    assert arc1_problem_view(task, include_test_outputs=True)["test"][0]["output"] == [[3]]


def test_load_arc1_task_rejects_non_rectangular_grid(tmp_path) -> None:
    """Reject malformed grids whose rows have different widths."""
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            {
                "train": [{"input": [[0, 1], [1]], "output": [[0]]}],
                "test": [{"input": [[0]]}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ARCSourceError, match="rectangular"):
        load_arc1_task(path)


def test_load_arc1_task_rejects_out_of_range_colors(tmp_path) -> None:
    """Reject cells outside ARC's valid color range."""
    path = tmp_path / "bad-color.json"
    path.write_text(
        json.dumps(
            {
                "train": [{"input": [[10]], "output": [[0]]}],
                "test": [{"input": [[0]]}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ARCSourceError, match=r"0\.\.9"):
        load_arc1_task(path)


def test_list_arc1_tasks_rejects_unknown_split() -> None:
    """Reject dataset split names not supported by the adapter."""
    with pytest.raises(ValueError, match="split"):
        list_arc1_tasks("private")
