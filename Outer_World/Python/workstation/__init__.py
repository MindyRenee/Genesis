"""Workstation — the places and instruments she acts through.
The Rust body (``Outer_World.Rust.src.workstation``) holds the physics:
minimum-jerk pointer trajectories, critically damped spring motion,
and display/DPI coordinate geometry.
"""
# Rust mirror: ``Outer_World.Rust.src.workstation`` holds the structural
# and mathematical body; this package holds the written description.

from __future__ import annotations

from . import environment

__all__ = [
    "environment",
]
