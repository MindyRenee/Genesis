"""Baseline snapshot format + drift comparison for Genesis.

This package answers one question: **is Genesis drifting?**

:mod:`baseline` defines the :class:`Snapshot` resting-state format and
the documented genetic set-points; :mod:`drift` compares a stored or
freshly supplied snapshot against a baseline and reports per-field
drift. Both are offline — snapshots are data, captured and compared
without running the organism.
"""

from __future__ import annotations

from .baseline import (
    CIRCADIAN_SENSITIVE,
    DEFAULT_BASELINES,
    Snapshot,
)
from .drift import DriftEntry, DriftReport, check_snapshot_vs_defaults, compare_snapshots

__all__ = [
    "CIRCADIAN_SENSITIVE",
    "DEFAULT_BASELINES",
    "DriftEntry",
    "DriftReport",
    "Snapshot",
    "check_snapshot_vs_defaults",
    "compare_snapshots",
]
