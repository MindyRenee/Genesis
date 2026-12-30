"""Baseline + drift harness for Genesis.

This package answers one question:

**Is Genesis drifting?** :mod:`baseline` captures a deterministic
resting snapshot (neurochemistry, plasticity, inference, memory
gating, phase); :mod:`drift` compares a fresh
capture against a stored baseline and reports per-field drift.

All live-daemon work goes through :mod:`harness`, which spawns an
isolated daemon in a temporary data directory — never the production
instance — settles it to rest, and tears it down afterwards.
"""

from __future__ import annotations

from .baseline import (
    CIRCADIAN_SENSITIVE,
    DEFAULT_BASELINES,
    Snapshot,
    capture_snapshot,
)
from .drift import DriftEntry, DriftReport, check_snapshot_vs_defaults, compare_snapshots
from .harness import find_daemon_binary, isolated_daemon, settle

__all__ = [
    "CIRCADIAN_SENSITIVE",
    "DEFAULT_BASELINES",
    "DriftEntry",
    "DriftReport",
    "Snapshot",
    "capture_snapshot",
    "check_snapshot_vs_defaults",
    "compare_snapshots",
    "find_daemon_binary",
    "isolated_daemon",
    "settle",
]
