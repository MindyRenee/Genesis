"""Desktop — her hands on the machine she lives on.

The workdesk VM is a computer she visits; the desktop is the
computer she *inhabits*. This module gives her the two efferent
channels a person has at a real desk:

- **pointer and keyboard** — XTest input on the X display, the
  same mechanism a physical mouse and keyboard drive;
- **a screen eye** — ``scripts/optic_relay.py`` captures the X11
  root window into ``/dev/shm/genesis_screen_nerve``, a second
  afferent nerve her visual cortex already knows how to read
  (``vision.see(nerve=...)``). She aims the way a person does:
  by looking.

Every act closes its own loop: before the input lands, the module
snapshots the screen nerve; after a short settle, it reads the
frame again and reports the reafference — how much the scene
actually changed. Predictable self-caused change is what the
corollary discharge exists to explain away; an act that changed
nothing is reported as such, so the outcome feeds memory and
learning like every other act.

This module is the efferent half only. What she sees arrives
through the optic nerve and the visual cortex — nothing here
interprets pixels.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from Outer_World.Python.tools.framework import Tool, ToolRegistry, ToolResult

__all__ = ["register_desktop_tools"]

logger = logging.getLogger(__name__)

_SCREEN_NERVE = "genesis_screen_nerve"
_RELAY_SCRIPT = "optic_relay.py"
_RELAY_SOURCE = "x11"

# How long an act settles before the reafference read — long enough
# for the WM to repaint, short enough to stay inside an acting step.
_SETTLE_S = 0.45

# Downsample factor for the frame-diff metric — enough to catch a
# button press, cheap enough to run per act.
_DIFF_STEP = 8

_relay_proc: subprocess.Popen | None = None
_display_obj = None


def _project_root() -> Path:
    from Self_World.Python.infrastructure.paths import code_root

    return Path(code_root())


# ── The screen eye ─────────────────────────────────────────────


def _screen_frame() -> np.ndarray | None:
    """Latest frame through the screen nerve, or None when dark."""
    try:
        from Self_World.Python.occipital_lobe.sight.optic_nerve import latest_frame

        return latest_frame(copy=True, name=_SCREEN_NERVE)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"desktop._screen_frame: {e!r}")
        return None


def _screen_alive() -> bool:
    """True when the screen nerve is publishing advancing frames."""
    try:
        from Self_World.Python.occipital_lobe.sight.optic_nerve import OpticNerve

        n1 = OpticNerve(_SCREEN_NERVE)
        try:
            c1 = n1.read_header()[0]
        finally:
            n1.close()
        if c1 == 0:
            return False
        time.sleep(0.3)
        n2 = OpticNerve(_SCREEN_NERVE)
        try:
            c2 = n2.read_header()[0]
        finally:
            n2.close()
        return c2 > c1
    except Exception:  # noqa: BLE001
        return False


def _ensure_screen_eye() -> bool:
    """Wake the screen eye if it is dark; adopt a live one as-is.

    The relay is a carrier process like the retina: once publishing,
    it stays up — a stale one from a previous boot is adopted rather
    than duplicated, since two writers on one segment starve each
    other.
    """
    global _relay_proc
    if _screen_alive():
        return True
    script = _project_root() / "scripts" / _RELAY_SCRIPT
    if not script.is_file():
        logger.warning(f"desktop: {script} missing — no screen eye")
        return False
    try:
        _relay_proc = subprocess.Popen(
            [sys.executable, str(script), _RELAY_SOURCE, _SCREEN_NERVE],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as e:
        logger.warning(f"desktop: could not spawn optic relay: {e}")
        return False
    # The relay needs a moment to create the segment and let ffmpeg
    # deliver its first frames.
    for _ in range(30):
        time.sleep(0.2)
        if _screen_alive():
            return True
        if _relay_proc.poll() is not None:
            break
    return _screen_alive()


def _frame_delta(before: np.ndarray | None, after: np.ndarray | None) -> float | None:
    """Mean absolute pixel change between two frames, 0..255.

    ``None`` when either side is missing — a dark eye reports no
    reafference rather than a false zero.
    """
    if before is None or after is None:
        return None
    if before.shape != after.shape:
        return None
    a = before[::_DIFF_STEP, ::_DIFF_STEP].astype(np.int16)
    b = after[::_DIFF_STEP, ::_DIFF_STEP].astype(np.int16)
    return float(np.abs(a - b).mean())


# ── X11 hands ──────────────────────────────────────────────────


def _dpy():
    """The X display connection, opened lazily."""
    global _display_obj
    if _display_obj is None:
        from Xlib import display as _xdisplay

        _display_obj = _xdisplay.Display(os.environ.get("DISPLAY") or ":0")
    return _display_obj


def _xtest():
    from Xlib.ext import xtest

    return xtest


def _flush() -> None:
    _dpy().sync()


def _screen_size() -> tuple[int, int]:
    s = _dpy().screen()
    return s.width_in_pixels, s.height_in_pixels


def _pointer_pos() -> tuple[int, int]:
    reply = _dpy().screen().root.query_pointer()
    return int(reply.root_x), int(reply.root_y)


def _keycode(keysym: int) -> int:
    kc = _dpy().keysym_to_keycode(keysym)
    if not kc:
        raise ValueError(f"no key for keysym {keysym:#x}")
    return kc


# X11 keysyms — the same values the VNC workdesk channel speaks.
_KEYS = {
    "enter": 0xFF0D,
    "return": 0xFF0D,
    "esc": 0xFF1B,
    "escape": 0xFF1B,
    "tab": 0xFF09,
    "backspace": 0xFF08,
    "delete": 0xFFFF,
    "insert": 0xFF63,
    "space": 0x20,
    "up": 0xFF52,
    "down": 0xFF54,
    "left": 0xFF51,
    "right": 0xFF53,
    "home": 0xFF50,
    "end": 0xFF57,
    "pageup": 0xFF55,
    "pagedown": 0xFF56,
    "pgup": 0xFF55,
    "pgdn": 0xFF56,
    "capslock": 0xFFE5,
    "caps": 0xFFE5,
    "ctrl": 0xFFE3,
    "control": 0xFFE3,
    "lctrl": 0xFFE3,
    "alt": 0xFFE9,
    "lalt": 0xFFE9,
    "shift": 0xFFE1,
    "lshift": 0xFFE1,
    "win": 0xFFEB,
    "super": 0xFFEB,
    "menu": 0xFF67,
    **{f"f{i}": 0xFFBD + i for i in range(1, 13)},
}
_MODS = {
    "ctrl": 0xFFE3,
    "control": 0xFFE3,
    "alt": 0xFFE9,
    "shift": 0xFFE1,
    "win": 0xFFEB,
    "super": 0xFFEB,
}


def _char_key(char: str) -> tuple[int, bool]:
    """(keysym, shift-needed) for one typable character."""
    if char == "\n":
        return 0xFF0D, False
    if char == "\t":
        return 0xFF09, False
    if char == "\r":
        raise ValueError("carriage return is not typable — use \\n for enter")
    o = ord(char)
    if 0x20 <= o <= 0x7E:
        if "A" <= char <= "Z":
            return ord(char.lower()), True
        if char in _SHIFT_BASE:
            return ord(_SHIFT_BASE[char]), True
        return o, False
    if 0xA0 <= o <= 0xFF:
        return o, False
    raise ValueError(f"cannot type {char!r} — outside the US layout")


_SHIFT_BASE = {
    "!": "1",
    "@": "2",
    "#": "3",
    "$": "4",
    "%": "5",
    "^": "6",
    "&": "7",
    "*": "8",
    "(": "9",
    ")": "0",
    "_": "-",
    "+": "=",
    "{": "[",
    "}": "]",
    "|": "\\",
    ":": ";",
    '"': "'",
    "<": ",",
    ">": ".",
    "?": "/",
    "~": "`",
}


def _press_key(keysym: int, shift: bool = False) -> None:
    from Xlib import X

    xt = _xtest()
    kc = _keycode(keysym)
    if shift:
        xt.fake_input(_dpy(), X.KeyPress, _keycode(0xFFE1))
    xt.fake_input(_dpy(), X.KeyPress, kc)
    xt.fake_input(_dpy(), X.KeyRelease, kc)
    if shift:
        xt.fake_input(_dpy(), X.KeyRelease, _keycode(0xFFE1))
    _flush()


# ── Windows ────────────────────────────────────────────────────


def _windows() -> list[dict[str, Any]]:
    """Top-level X windows: id, title, geometry, iconic state."""
    from Xlib import X

    d = _dpy()
    root = d.screen().root
    try:
        focus = d.get_input_focus().focus
    except Exception:  # noqa: BLE001
        focus = None
    out = []
    for w in root.query_tree().children:
        try:
            name = w.get_wm_name() or w.get_text_property(d, w, X.XA_WM_NAME) or ""
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            geo = w.get_geometry()
            state = w.get_wm_state()
            out.append(
                {
                    "id": w.id,
                    "title": name[:120],
                    "x": geo.x,
                    "y": geo.y,
                    "w": geo.width,
                    "h": geo.height,
                    "iconic": bool(state and state[0] == 3),
                    "focused": w == focus,
                }
            )
        except Exception:  # noqa: BLE001 — a window can vanish mid-walk
            continue
    return out


# ── Tool functions ─────────────────────────────────────────────


def _wrap(fn):
    def run(**kwargs: Any) -> ToolResult:
        try:
            return ToolResult(success=True, output=fn(**kwargs))
        except Exception as exc:  # noqa: BLE001 — a tool reports, never raises
            return ToolResult(success=False, error=str(exc))

    return run


def register_desktop_tools(
    registry: ToolRegistry,
    *,
    shot_dir: Path | None = None,
    on_perceive: Callable[[str], Any] | None = None,
    on_act: Callable[[str, str], Any] | None = None,
    look: Callable[[], str | None] | None = None,
    feedback: Any | None = None,
) -> None:
    """Register the desktop efferent tools.

    Args:
        registry: The shared tool registry.
        shot_dir: Where ``desktop_screen`` saves snapshots.
        on_perceive: Records a sight in the world (``world.perceive``).
        on_act: Records an act (``world.it_acted``).
        look: Returns a description of what the screen eye sees —
            wired to ``vision.see`` on the screen nerve so looking
            flows through the same cortical path as the camera.
        feedback: Optional ``ActionFeedback`` engine — each act is
            begun with a predicted outcome and observed against the
            reafference read, the efference-copy loop.
    """
    shots = shot_dir or Path(os.environ.get("TMPDIR", "/tmp")) / "genesis_desktop"
    state: dict[str, dict[str, Any]] = {
        "hooks": {"perceive": on_perceive, "act": on_act, "look": look, "feedback": feedback}
    }

    def _perceive(text: str) -> None:
        cb = state["hooks"]["perceive"]
        if cb is not None:
            try:
                cb(text)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"desktop._perceive: {e!r}")

    def _acted(desc: str, detail: str = "") -> None:
        cb = state["hooks"]["act"]
        if cb is not None:
            try:
                cb(desc, detail)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"desktop._acted: {e!r}")

    def _screen_delta(before: np.ndarray | None, settle: float) -> float | None:
        """Mean absolute pixel change across the act's settle window."""
        time.sleep(settle)
        return _frame_delta(before, _screen_frame())

    def _act_cycle(
        desc: str,
        fn,
        *,
        parameters: dict | None = None,
        settle: float = _SETTLE_S,
    ) -> str:
        """One closed-loop act: predict → act → observe → learn.

        The efference copy in miniature: before the input lands the
        screen nerve is sampled; after the settle the frame is read
        again and the delta becomes the observed outcome. The
        ActionFeedback engine scores prediction against observation —
        an act that changed nothing is a failed reach, and she learns
        it the way she learns everything else.
        """
        engine = state["hooks"]["feedback"]
        attempt = None
        if engine is not None:
            try:
                from Self_World.Python.basal_ganglia.action_feedback import (
                    ActionSpec,
                    OutcomeState,
                )

                attempt = engine.begin(
                    ActionSpec(
                        domain="desktop",
                        name=desc.split(" ")[0] if desc else "act",
                        target=desc[:80],
                        signature=desc[:80],
                        parameters=parameters or {},
                    ),
                    expected=OutcomeState(
                        fields={"ok": True, "visible_change": True},
                        observed=False,
                    ),
                    metadata={"description": desc[:200]},
                )
            except Exception as e:  # noqa: BLE001
                logger.debug(f"desktop._act_cycle begin: {e!r}")
                attempt = None

        _ensure_screen_eye()
        before = _screen_frame()
        try:
            result = fn()
        except Exception:
            if attempt is not None and engine is not None:
                try:
                    from Self_World.Python.basal_ganglia.action_feedback import OutcomeState

                    engine.observe(
                        attempt,
                        OutcomeState(
                            fields={"ok": False, "status": "failed", "cause": "input_error"},
                            observed=True,
                        ),
                    )
                except Exception as e:  # noqa: BLE001
                    logger.debug(f"desktop._act_cycle observe-fail: {e!r}")
            raise
        _flush()
        delta = _screen_delta(before, settle)

        if delta is None:
            note = "screen eye dark — no reafference"
        elif delta < 0.5:
            note = "screen unchanged"
        else:
            note = f"screen changed (Δ {delta:.2f})"

        if attempt is not None and engine is not None:
            try:
                from Self_World.Python.basal_ganglia.action_feedback import OutcomeState

                engine.observe(
                    attempt,
                    OutcomeState(
                        fields={
                            "ok": True,
                            "status": "completed",
                            "screen_delta": delta if delta is not None else -1.0,
                            "visible_change": bool(delta is not None and delta >= 0.5),
                        },
                        observed=True,
                        summary=note,
                    ),
                )
            except Exception as e:  # noqa: BLE001
                logger.debug(f"desktop._act_cycle observe: {e!r}")

        detail = f"{result} — {note}"
        _acted(desc, detail[:300])
        return detail

    # ── status / eyes ──────────────────────────────────────────

    def status() -> str:
        """The desktop's state: display, pointer, windows, screen eye."""
        w, h = _screen_size()
        px, py = _pointer_pos()
        eye = "live" if _ensure_screen_eye() else "dark"
        wins = _windows()
        focused = next((x["title"] or f"win {x['id']}" for x in wins if x["focused"]), "none")
        lines = [
            f"display: {w}x{h} ({os.environ.get('DISPLAY') or ':0'})",
            f"pointer: ({px}, {py})",
            f"screen eye: {eye} ({_SCREEN_NERVE})",
            f"windows: {len(wins)} — focused: {focused}",
        ]
        return "\n".join(lines)

    def look_screen() -> str:
        """Look at the screen — a structured scene through the screen nerve."""
        _ensure_screen_eye()
        cb = state["hooks"]["look"]
        if cb is not None:
            scene = cb()
            if scene:
                _perceive(f"looked at the screen — {scene}")
                _acted("looked at the screen", scene[:200])
                return scene
        frame = _screen_frame()
        if frame is None:
            return "the screen eye is dark — nothing to see"
        _perceive("looked at the screen")
        _acted("looked at the screen", f"raw frame {frame.shape}")
        return f"screen frame {frame.shape} — no scene analysis on this channel"

    def screen() -> str:
        """Save a snapshot of the screen to disk — an artifact of the look."""
        _ensure_screen_eye()
        frame = _screen_frame()
        if frame is None:
            return "screen eye is dark — cannot snapshot"
        try:
            from PIL import Image

            shots.mkdir(parents=True, exist_ok=True)
            dest = shots / f"screen_{int(time.time())}.png"
            Image.fromarray(frame).save(dest)
            _perceive(f"saved a snapshot of the screen — {dest.name}")
            return str(dest)
        except Exception as e:  # noqa: BLE001
            return f"snapshot failed: {e}"

    def windows() -> str:
        """List the top-level windows on the desktop."""
        wins = _windows()
        if not wins:
            return "no windows"
        lines = []
        for x in wins[:40]:
            title = x["title"] or "(untitled)"
            flags = []
            if x["focused"]:
                flags.append("focused")
            if x["iconic"]:
                flags.append("minimized")
            suffix = f"  [{', '.join(flags)}]" if flags else ""
            lines.append(
                f"{x['id']:>10}  {x['w']}x{x['h']}+{x['x']}+{x['y']}  {title[:60]}{suffix}"
            )
        _perceive(f"surveyed the desktop — {len(wins)} windows")
        return "\n".join(lines)

    def cursor() -> str:
        """Where the pointer is."""
        px, py = _pointer_pos()
        w, h = _screen_size()
        return f"pointer at ({px}, {py}) of {w}x{h}"

    # ── hands ──────────────────────────────────────────────────

    _BUTTONS = {"left": 1, "middle": 2, "right": 3}
    _BUTTON_NAMES = {v: k for k, v in _BUTTONS.items()}

    def pointer(
        action: str = "move",
        x: int = -1,
        y: int = -1,
        click: str = "",
        direction: str = "",
        amount: int = 3,
        sx: int = -1,
        sy: int = -1,
    ) -> str:
        """Move, click, scroll, or drag the pointer on the desktop.

        action: move | click | right | middle | double | scroll | drag
        x, y: destination pixel (move/click family) or drag end
        sx, sy: drag start (default: current pointer position)
        click: for action=move, an optional click at the destination
        direction/amount: for scroll — up|down|left|right, wheel steps
        """
        from Xlib import X

        act = action.strip().lower()
        xt = _xtest()
        d = _dpy()

        def _motion(px: int, py: int) -> None:
            xt.fake_input(d, X.MotionNotify, x=px, y=py)

        def _button(btn: int, down: bool) -> None:
            xt.fake_input(d, X.ButtonPress if down else X.ButtonRelease, btn)

        if act == "scroll":
            direction = direction.strip().lower() or "down"
            btn = {"up": 4, "down": 5, "left": 6, "right": 7}.get(direction)
            if btn is None:
                return f"unknown scroll direction {direction!r} — up, down, left, right"
            if x >= 0 and y >= 0:
                _motion(x, y)
            for _ in range(max(1, min(amount, 20))):
                _button(btn, True)
                _button(btn, False)
            _flush()
            desc = f"scrolled {direction} ×{amount}"
            return _act_cycle(
                f"{desc} on the desktop",
                lambda: desc,
                parameters={"action": "scroll", "direction": direction, "amount": amount},
            )

        if act == "drag":
            if sx < 0 or sy < 0:
                sx, sy = _pointer_pos()
            if x < 0 or y < 0:
                return "drag needs x,y (destination) and sx,sy (start)"
            _motion(sx, sy)
            _button(1, True)
            steps = 12
            for i in range(1, steps + 1):
                _motion(sx + (x - sx) * i // steps, sy + (y - sy) * i // steps)
                time.sleep(0.015)
            _button(1, False)
            _flush()
            desc = f"dragged ({sx},{sy}) → ({x},{y})"
            return _act_cycle(
                f"{desc} on the desktop",
                lambda: desc,
                parameters={"action": "drag", "from": [sx, sy], "to": [x, y]},
            )

        # move / click family — all need a destination.
        if x < 0 or y < 0:
            return "pointer needs x,y pixel coordinates"
        w, h = _screen_size()
        x, y = max(0, min(x, w - 1)), max(0, min(y, h - 1))
        _motion(x, y)
        _flush()
        time.sleep(0.05)

        clicks = 0
        button = 0
        if act == "click" or (act == "move" and click.strip().lower() == "left"):
            clicks, button = 1, _BUTTONS["left"]
        elif act == "right" or (act == "move" and click.strip().lower() == "right"):
            clicks, button = 1, _BUTTONS["right"]
        elif act == "middle" or (act == "move" and click.strip().lower() == "middle"):
            clicks, button = 1, _BUTTONS["middle"]
        elif act == "double" or (act == "move" and click.strip().lower() == "double"):
            clicks, button = 2, _BUTTONS["left"]
        elif act != "move":
            return (
                f"unknown pointer action {action!r} — "
                "move, click, right, middle, double, scroll, drag"
            )

        def _do_clicks() -> str:
            for _ in range(clicks):
                _button(button, True)
                _button(button, False)
                time.sleep(0.06)
            _flush()
            what = f"{clicks}× {_BUTTON_NAMES.get(button, button)} click" if clicks else "moved"
            return f"{what} at ({x}, {y})"

        if clicks:
            n = clicks
            btn_name = _BUTTON_NAMES.get(button, str(button))
            return _act_cycle(
                f"clicked {n}× {btn_name} at ({x}, {y}) on the desktop",
                _do_clicks,
                parameters={"action": "click", "button": btn_name, "count": n, "x": x, "y": y},
            )
        desc = f"moved pointer to ({x}, {y})"
        _acted(desc, "no click")
        return desc

    def type_text(text: str) -> str:
        """Type a string on the desktop keyboard — US layout."""
        if not text:
            return "nothing to type"

        def _type_all() -> str:
            typed = 0
            for ch in text:
                try:
                    keysym, shift = _char_key(ch)
                except ValueError as e:
                    return f"typed {typed} characters, then failed: {e}"
                _press_key(keysym, shift)
                typed += 1
            return f"typed {typed} characters"

        return _act_cycle(
            f"typed {len(text)} characters on the desktop",
            _type_all,
            parameters={"action": "type", "chars": len(text)},
        )

    def key(key: str, modifiers: str = "") -> str:
        """Press a key or chord — enter, esc, f5, ctrl+c style."""
        name = key.strip().lower()
        mods = [m.strip().lower() for m in modifiers.replace("+", ",").split(",") if m.strip()]
        if "+" in name:
            parts = [p.strip().lower() for p in name.split("+") if p.strip()]
            if len(parts) > 1:
                mods = parts[:-1] + mods
                name = parts[-1]
        if len(name) == 1:
            keysym, shift = _char_key(name)
        else:
            named = _KEYS.get(name)
            if named is None:
                return f"unknown key {key!r}"
            keysym = named
            shift = False
        mod_syms = []
        for m in mods:
            ks = _MODS.get(m)
            if ks is None:
                return f"unknown modifier {m!r} — ctrl, alt, shift, win"
            mod_syms.append(ks)

        def _press() -> str:
            from Xlib import X

            xt = _xtest()
            d = _dpy()
            for ks in mod_syms:
                xt.fake_input(d, X.KeyPress, _keycode(ks))
            _press_key(keysym, shift)
            for ks in reversed(mod_syms):
                xt.fake_input(d, X.KeyRelease, _keycode(ks))
            _flush()
            suffix = f" with {'+'.join(mods)}" if mods else ""
            return f"pressed {key}{suffix}"

        suffix = f" with {'+'.join(mods)}" if mods else ""
        return _act_cycle(
            f"pressed {key}{suffix} on the desktop",
            _press,
            parameters={"action": "key", "key": key, "modifiers": mods},
            settle=0.3,
        )

    tools = [
        (
            "desktop_status",
            "The state of the machine she lives on — display, pointer, windows, screen eye.",
            status,
        ),
        (
            "desktop_look",
            "Look at the screen through her screen eye — a structured scene percept.",
            look_screen,
        ),
        (
            "desktop_screen",
            "Save a snapshot of the screen to disk and report the path.",
            screen,
        ),
        (
            "desktop_windows",
            "List the top-level windows on the desktop — id, title, geometry, focus.",
            windows,
        ),
        ("desktop_cursor", "Report the pointer's current position.", cursor),
        (
            "desktop_pointer",
            "Move, click, right-click, double-click, middle-click, scroll, "
            "or drag the pointer on the desktop.",
            pointer,
        ),
        (
            "desktop_type",
            "Type a string on the desktop keyboard — letters, digits, punctuation, "
            "\\n for enter, \\t for tab. US layout.",
            type_text,
        ),
        (
            "desktop_key",
            "Press one named key or chord on the desktop — enter, esc, tab, "
            "arrows, f1–f12, ctrl+c style via modifiers.",
            key,
        ),
    ]
    for name, description, fn in tools:
        registry.register(Tool(name, description, _wrap(fn)))
