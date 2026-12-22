"""The cabinet's eye — her camera relay onto her own arcade screen.

While her hands are the XTEST keystrokes ``ArcCabinet`` emits, her
eyes are this: a capture relay pointed at the cabinet's own nested
display, so she can *see* the board her hands are playing — real
pixels from the real window, not the engine's frame buffer.

The capture descriptor comes from ``ArcCabinet.board_capture()`` —
``(window_id, w, h)`` — a window-id grab cropped to the canvas, so
the eye sees exactly the game surface wherever the window manager
parks the window. Frames are grabbed with ImageMagick ``import``,
the same path ``worlds.windowed`` uses for system games.

``grab(after=seq)`` is a change-detector: it returns the latest
frame only when its sequence number has advanced past ``after`` —
the caller polls until the board actually moved. An unreadable grab
returns ``None`` and the caller falls back to the engine's own
frame, the same degradation as a missing microphone.
"""

from __future__ import annotations

import io
import logging
import os
import subprocess
from typing import Any

logger = logging.getLogger(__name__)


class ArcEye:
    """A frame relay watching one X window on her display."""

    def __init__(self, capture: tuple[int, int, int], display: str | None = None) -> None:
        """Bind to ``(window_id, w, h)`` on ``display`` (None = inherited)."""
        self._wid, self._w, self._h = capture
        self._display = display
        self._seq = 0
        self._last: Any = None

    @property
    def display(self) -> str | None:
        """The X display being watched (None = inherited)."""
        return self._display

    def seq(self) -> int:
        """Frames captured so far — 0 until the first successful grab."""
        return self._seq

    def _grab_once(self) -> Any:
        """One PIL frame of the window, or None when unreadable."""
        cmd = ["import"]
        if self._display:
            cmd += ["-display", self._display]
        cmd += ["-window", str(self._wid), "png:-"]
        env = dict(os.environ)
        if self._display:
            env["DISPLAY"] = self._display
        try:
            out = subprocess.run(cmd, capture_output=True, timeout=3, env=env)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if not out.stdout:
            return None
        try:
            from PIL import Image

            return Image.open(io.BytesIO(out.stdout)).convert("RGB")
        except Exception:  # noqa: BLE001 — a corrupt frame is a miss, not a crash
            return None

    def grab(self, after: int | None = None) -> Any:
        """The latest frame, or None when nothing new arrived.

        ``after`` is the caller's last-seen sequence mark: the grab
        only "lands" once ``seq()`` has advanced past it, so a poll
        loop wakes on board changes instead of spinning on identical
        frames.
        """
        frame = self._grab_once()
        if frame is not None:
            self._seq += 1
            self._last = frame
        if self._last is None:
            return None
        if after is not None and self._seq <= after:
            return None
        return self._last

    def close(self) -> None:
        """Release the relay — nothing held but the descriptor."""
        self._last = None
