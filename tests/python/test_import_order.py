"""Guard the import graph left behind by the ``self`` package's dissolution.

The old ``Self_World/self/`` package is gone — its modules live in
``frontal_lobe/``, ``sleep/``, and ``infrastructure/`` now. Several
modules import each other's submodules directly::

    frontal_lobe/generator.py     -> from frontal_lobe.self_model import SelfModel
    temporal_lobe/vocabulary.py   -> from frontal_lobe.self_model import PersonalityTraits
    temporal_lobe/memory_store.py -> from frontal_lobe.self_model import SelfModel
    infrastructure/narrative.py   -> from frontal_lobe.self_model import (
        PersonalityTraits, SelfModel)

Meanwhile ``frontal_lobe`` reaches the rest of the tree (its self-model
modules reach ``frontal_lobe`` and ``temporal_lobe``).

This test pins two things:

1. ``import self`` must fail — the dissolved package must not come
   back (a resurrected ``Self_World/self/`` directory, even without
   ``__init__.py``, would resolve as a namespace package and re-open
   the import ambiguity this refactor removed);
2. a fresh interpreter can ``import mind`` — the end-to-end check
   that the whole graph actually loads.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

_ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_self_package_stays_gone() -> None:
    """``import self`` must not resolve to anything on the flat path."""
    import os

    env = dict(os.environ)
    worlds = os.pathsep.join(
        str(_ROOT / d) for d in ("Self_World", "Inner_World", "Outer_World", ".")
    )
    env["PYTHONPATH"] = worlds + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", "import self"],
        capture_output=True,
        text=True,
        cwd=str(_ROOT),
        env=env,
    )
    assert result.returncode != 0, (
        "`import self` resolved — a stray self/ directory on the "
        "flat namespace would shadow the dissolved package."
    )


def test_package_imports_cleanly() -> None:
    """The whole point: a fresh interpreter must import the mind."""
    import os

    env = dict(os.environ)
    worlds = os.pathsep.join(
        str(_ROOT / d) for d in ("Self_World", "Inner_World", "Outer_World", ".")
    )
    env["PYTHONPATH"] = worlds + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", "import mind"],
        capture_output=True,
        text=True,
        cwd=str(_ROOT),
        env=env,
    )
    assert result.returncode == 0, f"import mind failed:\n{result.stderr}"
