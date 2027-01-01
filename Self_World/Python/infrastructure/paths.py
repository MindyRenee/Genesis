"""Install-layout-aware filesystem roots.

Genesis's source is organized into three worlds — ``Self_World/``
(the self and organism), ``Inner_World/`` (the non-physical
phenomena — field, waves, dreams, thoughts), and ``Outer_World/``
(the environment). Each world splits its code by language:
``World/Python/`` holds the importable packages (dotted
``World.Python.*`` off the repo root) and ``World/Rust/`` holds the
crate sources. In a source checkout all three sit under the
repository root; in a packaged install the same packages land flat in
``site-packages``, so one directory again holds them all.
"""

from __future__ import annotations

import os
from pathlib import Path


def package_root() -> Path:
    """The directory holding the top-level packages.

    In a checkout this is the repository root: its children are the
    three world directories. In an installed wheel it is
    ``site-packages``. ``infrastructure/`` sits inside
    ``Self_World/Python/`` in a checkout and flat in ``site-packages`` —
    the parent of that container is the package root in both cases.
    """
    here = Path(__file__).resolve().parent.parent
    if here.name == "Python" and here.parent.name in (
        "Self_World",
        "Inner_World",
        "Outer_World",
    ):
        return here.parent.parent
    if here.name == "Self_World":
        return here.parent
    return here


def code_root() -> Path:
    """The root of the agent's own source tree.

    This is what modules mean when they ask for ``project_root`` — the
    directory containing the three worlds, ``scripts``, ``genesis``,
    and the helper files. With the worlds as package containers, the
    checkout's repo root and the package root are the same directory,
    so the resolution is:

    1. ``GENESIS_ROOT`` — explicit override for unusual layouts.
    2. :func:`package_root` — the repo root on a checkout; the world
       roots reach sys.path via ``genesis_worlds.pth``, never an
       installed package.
    """
    env = os.environ.get("GENESIS_ROOT")
    if env:
        return Path(env).expanduser()
    return package_root()


def sys_path_roots() -> list[Path]:
    """Directories that must be on ``sys.path`` in a checkout.

    Each world's ``Python/`` directory is a package root — the region
    packages, ``genesis_client``, ``infrastructure``, and the tool
    packages inside keep their anatomical names when imported flat
    (``temporal_lobe``, ``genesis_client``, …). In an installed layout
    everything sits flat under one root and this collapses to that
    single directory.
    """
    root = package_root()
    worlds = root if (root / "Self_World" / "Python").is_dir() else None
    if worlds is None and (root.parent / "Self_World" / "Python").is_dir():
        worlds = root.parent
    if worlds is None:
        return [root]
    roots = [worlds / w / "Python" for w in ("Self_World", "Inner_World", "Outer_World")]
    for eval_root in (
        code_root() / "benchmarks" / "genesis-eval" / "benchmarks",
        code_root() / "genesis-eval" / "benchmarks",
    ):
        if eval_root.is_dir() and eval_root not in roots:
            roots.append(eval_root)
    return [r for r in roots if r.is_dir()] or [root]
