"""Workstation — the places and instruments she acts through.
The Rust body (``Outer_World.Rust.src.workstation``) holds the physics:
minimum-jerk pointer trajectories, critically damped spring motion,
and display/DPI coordinate geometry.
Mirror map — ``Outer_World.Rust.src.workstation``:
    ``kinematics.rs``   ↔ ``desktop.py``    (pointer motion physics)
    ``display.rs``      ↔ ``desktop.py``,
                         ``vm.py``         (geometry, coordinate maps)
    ``environment.rs``  ↔ ``environment.py`` (successor map, (I−γP)⁻¹)
    ``vm.rs``           ↔ ``vm.py``          (domain state machine)
    — no counterpart: ``web_search.py``, ``project_composer.py``,
      ``project_creator.py`` (HTTP/scaffolding)

"""
# Rust mirror: ``Outer_World.Rust.src.workstation`` holds the
# structural and mathematical body (motion, display geometry, the
# successor map, the VM state machine); this package holds the
# written description.

from __future__ import annotations

from . import environment

__all__ = [
    "environment",
]
