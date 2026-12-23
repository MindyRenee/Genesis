"""The cabinet's eye — her camera relay onto her own arcade screen.

While her hands are the XTEST keystrokes ``ArcCabinet`` emits, her
eyes are this: an XGetImage relay pointed at the cabinet's canvas —
the board window itself, so she sees exactly the game surface with
no titlebar and no RESET control, wherever the window manager parks
the window. Frames come straight off the X server as ZPixmap bytes
and are decoded with the visual's own channel masks — no subprocess,
no codec, no PNG round-trip.

The capture descriptor comes from ``ArcCabinet.board_capture()`` —
``(window_id, w, h)`` naming the canvas window and its pixel size.

``grab(after=seq)`` is a true change-detector: it returns a frame
only when the pixels actually differ from the last one seen, so the
caller polls until the board moved instead of re-learning an
identical image. An unreadable grab returns ``None`` and the caller
falls back to the engine's own frame, the same degradation as a
missing microphone.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Bytes per pixel in a 24-depth ZPixmap on the servers Genesis runs
# against (32-bit units, 8 unused). Anything else is a miss, not a
# crash — the eye is advisory.
_BPP = 4


def _visual_masks(dpy: Any, visual_id: int) -> tuple[tuple[int, int], ...] | None:
    """``(shift, mask)`` per R/G/B channel for one visual id.

    Walks the screen's allowed-depth visual list once; the cabinet's
    canvas lives on the display's TrueColor visual, whose masks are
    the standard 0xff0000/0xff00/0xff on every server she runs.
    """
    try:
        depths = dpy.screen()._data["allowed_depths"]
    except Exception:  # noqa: BLE001 — exotic server, no masks
        return None
    for depth in depths:
        for vis in depth._data.get("visuals", []):
            vd = vis._data if hasattr(vis, "_data") else vis
            if int(vd.get("visual_id", -1)) != visual_id:
                continue
            masks = []
            for key in ("red_mask", "green_mask", "blue_mask"):
                mask = int(vd.get(key, 0))
                if not mask:
                    return None
                # Lowest set bit = channel shift; mask>>shift = max.
                masks.append(((mask & -mask).bit_length() - 1, mask))
            return tuple(masks)  # type: ignore[return-value]
    return None


def _decode_zpixmap(
    data: bytes,
    width: int,
    height: int,
    depth: int,
    masks: tuple[tuple[int, int], ...],
) -> np.ndarray | None:
    """ZPixmap bytes -> HxWx3 uint8 RGB, or None when undecodable.

    Pixels arrive row-major, one little-endian uint32 each; the
    visual's masks say which bits carry R, G, B. Tightly packed —
    any padding shows up as a length mismatch and the frame is a
    miss.
    """
    if depth < 24 or len(data) != width * height * _BPP:
        return None
    px = np.frombuffer(data, dtype="<u4", count=width * height).reshape(height, width)
    if px.size != width * height:
        return None
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    for channel, (shift, mask) in enumerate(masks):
        v = (px & np.uint32(mask)) >> np.uint32(shift)
        rgb[..., channel] = ((v * np.uint32(255)) // np.uint32(mask >> shift)).astype(np.uint8)
    return rgb


class ArcEye:
    """A frame relay watching one X window on her display."""

    def __init__(self, capture: tuple[int, int, int], display: str | None = None) -> None:
        """Bind to ``(window_id, w, h)`` on ``display`` (None = inherited)."""
        self._wid, self._w, self._h = capture
        self._display = display
        self._seq = 0
        self._last: Any = None
        self._last_frame: np.ndarray | None = None
        self._dpy: Any = None
        self._win: Any = None
        self._zpixmap: Any = None
        self._masks: tuple[tuple[int, int], ...] | None = None

    @property
    def display(self) -> str | None:
        """The X display being watched (None = inherited)."""
        return self._display

    def seq(self) -> int:
        """Frames delivered so far — 0 until the first change lands."""
        return self._seq

    def _connect(self) -> bool:
        """Open the X connection and window handle once, lazily."""
        if self._dpy is not None:
            return True
        try:
            from Xlib import display as xdisplay
            from Xlib.X import ZPixmap

            dpy = xdisplay.Display(self._display) if self._display else xdisplay.Display()
            self._dpy = dpy
            self._win = dpy.create_resource_object("window", self._wid)
            self._zpixmap = ZPixmap
            return True
        except Exception as e:  # noqa: BLE001 — no X, no eyes
            logger.debug("[arc] eye cannot reach display %s: %s", self._display, e)
            self._dpy = self._win = self._zpixmap = None
            return False

    def _grab_once(self) -> np.ndarray | None:
        """One RGB frame of the window, or None when unreadable."""
        if not self._connect():
            return None
        try:
            reply = self._win.get_image(0, 0, self._w, self._h, self._zpixmap, 0xFFFFFFFF)._data
        except Exception as e:  # noqa: BLE001 — window gone is a miss
            logger.debug("[arc] eye grab failed: %s", e)
            return None
        if not reply:
            return None
        if self._masks is None:
            self._masks = _visual_masks(self._dpy, int(reply["visual"]))
            if self._masks is None:
                return None
        return _decode_zpixmap(
            bytes(reply["data"]),
            self._w,
            self._h,
            int(reply["depth"]),
            self._masks,
        )

    def grab(self, after: int | None = None) -> np.ndarray | None:
        """The latest frame, or None when nothing changed.

        ``after`` is the caller's last-seen sequence mark: a grab
        only "lands" when the pixels differ from the previous frame
        *and* ``seq()`` has advanced past ``after`` — identical
        boards return None, so polling wakes on real change, not on
        the clock.
        """
        frame = self._grab_once()
        if frame is None:
            return None
        if self._last_frame is not None and np.array_equal(frame, self._last_frame):
            return None
        self._last_frame = frame
        self._seq += 1
        self._last = frame
        if after is not None and self._seq <= after:
            return None
        return self._last

    def close(self) -> None:
        """Release the relay — connection, window handle, last frame."""
        try:
            if self._dpy is not None:
                self._dpy.close()
        except Exception:  # noqa: BLE001 — a dead display needs no ceremony
            pass
        self._dpy = self._win = self._zpixmap = None
        self._masks = None
        self._last = self._last_frame = None


def grid_from_frame(img: np.ndarray) -> np.ndarray | None:
    """Photons -> the 64×64 palette-index grid she would report.

    Samples each observation cell's center pixel and snaps it to the
    nearest ARC palette color — the same quantization the engine's
    renderer applies, recovered from what the glass actually showed.
    Comparing this against the engine's own board is how she knows
    her eyes and the world agree. Returns int8 indices, or None when
    the frame is too small to resolve cells.
    """
    if img.ndim != 3 or img.shape[2] < 3:
        return None
    h, w = img.shape[:2]
    if h < 64 or w < 64:
        return None
    from worlds.arc_frames import palette_rgb

    cell = min(h, w) / 64.0
    yi = np.clip(((np.arange(64) + 0.5) * cell).astype(int), 0, h - 1)
    xi = np.clip(((np.arange(64) + 0.5) * cell).astype(int), 0, w - 1)
    cells = img[np.ix_(yi, xi)][..., :3].astype(np.int32)
    pal = palette_rgb().astype(np.int32)
    dist = ((cells[:, :, None, :] - pal[None, None, :, :]) ** 2).sum(axis=-1)
    return dist.argmin(axis=-1).astype(np.int8)
