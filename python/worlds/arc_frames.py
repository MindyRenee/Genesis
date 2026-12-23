"""Shared ARC-AGI-3 frame normalization.

The engine hands frames in three shapes depending on the path:
``FrameDataRaw.frame`` is a strip of ``np.ndarray`` boards, remote
``FrameData.frame`` is a strip of nested lists, and either may nest
one strip inside another. Everything downstream — the cabinet's
repaint, the eye's pixel→grid cross-check, viewport inference —
needs the same answer to "what is the settled 64×64 board?". That
answer lives here, once.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Fallback palette (index -> #rrggbb) matching the ARC 16-color
# range, used when arc_agi.rendering can't be imported.
_GREY16 = [f"#{i * 17:02x}{i * 17:02x}{i * 17:02x}" for i in range(16)]


def board_of(frame: Any) -> list[list[int]] | None:
    """The settled 64×64 board of a frame, as lists, or None.

    Descends animation strips ([t][h][w], possibly ``ndarray``
    elements) to the last frame — the post-action state, the same
    frame the observation contract says is current. Anything that
    isn't board-shaped is a miss, not a crash.
    """
    grid = getattr(frame, "frame", frame)
    while True:
        if hasattr(grid, "tolist"):
            grid = grid.tolist()
            continue
        if not isinstance(grid, (list, tuple)) or not grid:
            return None
        first = grid[0]
        probe = first.tolist() if hasattr(first, "tolist") else first
        if isinstance(probe, (list, tuple)) and probe and isinstance(probe[0], (list, tuple)):
            # A list of frames — take the settled (last) one.
            grid = grid[-1]
            continue
        if isinstance(probe, (list, tuple)):
            return [list(row) for row in grid]  # type: ignore[union-attr]
        return None


def palette_rgb() -> np.ndarray:
    """The 16 ARC palette colors as an (16, 3) uint8 RGB array."""
    try:
        from arc_agi.rendering import COLOR_MAP

        colors = {int(k): str(v)[:7] for k, v in COLOR_MAP.items()}
    except Exception:  # noqa: BLE001 — engine optional, palette isn't
        colors = dict(enumerate(_GREY16))
    out = np.zeros((16, 3), dtype=np.uint8)
    for i in range(16):
        hexcolor = colors.get(i, _GREY16[i]).lstrip("#")
        out[i] = [int(hexcolor[j : j + 2], 16) for j in (0, 2, 4)]
    return out
