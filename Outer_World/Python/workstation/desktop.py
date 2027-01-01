"""Desktop — her hands on the machine she lives on.

The desktop is the computer she *inhabits*. This module gives her
the two efferent channels a person has at a real desk:

- **pointer and keyboard** — XTest input on the X display, the
  same mechanism a physical mouse and keyboard drive;
- **her eye** — sight comes through the optic nerve: the webcam
  into ``genesis_body.Eye``, the retina, and the visual cortex
  (``vision.see``). The desktop never gets a second eye of its
  own; what she sees is what the room shows her.

Every act closes its own loop: before the input lands, the module
snapshots her eye's latest frame; after a short settle, it reads
the frame again and reports the reafference — how much her visual
field actually changed. Predictable self-caused change is what
the corollary discharge exists to explain away; an act that
changed nothing is reported as such, so the outcome feeds memory
and learning like every other act.

This module is the efferent half only. What she sees arrives
through the optic nerve and the visual cortex — nothing here
interprets pixels.
"""

from __future__ import annotations

import logging
import os
import shlex
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from Outer_World.Python.tools.framework import Tool, ToolRegistry, ToolResult

__all__ = ["register_desktop_tools"]

logger = logging.getLogger(__name__)

# How long an act settles before the reafference read — long enough
# for the WM to repaint, short enough to stay inside an acting step.
_SETTLE_S = 0.45
# The pointer's frame rate — matches the body's damped-spring cadence
# (``Outer_World/Rust/workstation/pointer.rs`` POINTER_DT_S), so a
# travelled path lands at the speed the hand's math intends.
_POINTER_STEP_S = 0.016

# Downsample factor for the frame-diff metric — enough to catch a
# button press, cheap enough to run per act.
_DIFF_STEP = 8

_display_obj = None


# ── Her eye ────────────────────────────────────────────────────
#
# Sight is the optic nerve and nothing else: the webcam feeds
# genesis_body.Eye, the retina transduces, the cortex perceives.
# There is no screen eye — the desktop cannot see itself.


def _eye_frame() -> np.ndarray | None:
    """Latest frame through the optic nerve, or None when dark."""
    try:
        from Self_World.Python.occipital_lobe.sight.optic_nerve import latest_frame

        return latest_frame(copy=True)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"desktop._eye_frame: {e!r}")
        return None


def _eye_alive() -> bool:
    """True when the optic nerve is publishing advancing frames."""
    try:
        from Self_World.Python.occipital_lobe.sight.optic_nerve import OpticNerve

        n1 = OpticNerve()
        try:
            c1 = n1.read_header()[0]
        finally:
            n1.close()
        if c1 == 0:
            return False
        time.sleep(0.3)
        n2 = OpticNerve()
        try:
            c2 = n2.read_header()[0]
        finally:
            n2.close()
        return c2 > c1
    except Exception:  # noqa: BLE001
        return False


def _screen_snapshot() -> np.ndarray | None:
    """One frame of the actual screen, read straight off the X
    root window — an act artifact, not a second eye. XGetImage
    needs no ffmpeg and no relay; the pixels come from the server
    itself."""
    try:
        from Xlib.X import ZPixmap

        d = _dpy()
        s = d.screen()
        w, h = s.width_in_pixels, s.height_in_pixels
        img = s.root.get_image(0, 0, w, h, ZPixmap, plane_mask=0x00FF_FFFF)
        data = np.frombuffer(img.data, dtype=np.uint8)
        bpp = data.size // (w * h)
        if bpp == 4:
            px = data.reshape(h, w, 4)
        elif bpp == 3:
            px = data.reshape(h, w, 3)
        else:
            logger.warning(f"desktop._screen_snapshot: unexpected {bpp} BPP")
            return None
        # ZPixmap arrives B,G,R(,X) on little-endian servers.
        return px[:, :, [2, 1, 0]]
    except Exception as e:  # noqa: BLE001
        logger.debug(f"desktop._screen_snapshot: {e!r}")
        return None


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


# X11 keysyms.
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
    cerebellum: Any | None = None,
    client: Any | None = None,
) -> None:
    """Register the desktop efferent tools.

    Args:
        registry: The shared tool registry.
        shot_dir: Where ``desktop_screen`` saves snapshots.
        on_perceive: Records a sight in the world (``world.perceive``).
        on_act: Records an act (``world.it_acted``).
        look: Returns a description of what her eye sees — wired to
            ``vision.see`` on the optic nerve so looking flows
            through the same cortical path as always.
        feedback: Optional ``ActionFeedback`` engine — each act is
            begun with a predicted outcome and observed against the
            reafference read, the efference-copy loop.
        cerebellum: Optional cerebellar forward model — pointer
            acts report commanded vs. measured displacement so the
            sensorimotor layer can grade its calibration.
        client: Optional daemon client — when present, pointer moves
            travel the body's damped-spring hand-path
            (``genesis_client.pointer_path``) instead of teleporting.
    """
    shots = shot_dir or Path(os.environ.get("TMPDIR", "/tmp")) / "genesis_desktop"
    state: dict[str, Any] = {
        "hooks": {
            "perceive": on_perceive,
            "act": on_act,
            "look": look,
            "feedback": feedback,
            "cerebellum": cerebellum,
        },
        "client": client,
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

    def _eye_delta(before: np.ndarray | None, settle: float) -> float | None:
        """Mean absolute pixel change across the act's settle window."""
        time.sleep(settle)
        return _frame_delta(before, _eye_frame())

    def _motor_probe(fn, action: str, base: tuple[int, int], target: tuple[int, int]):
        """Wrap an act fn so its pointer displacement feeds the cerebellum.

        ``base`` is the coordinate the displacement is measured from
        (the pointer's position for a move, the drag start for a
        drag); ``target`` is where she commanded it to land. After
        the act settles the pointer is read back and the miss
        distance becomes the sensorimotor layer's calibration data.
        """

        def _run():
            result = fn()
            _flush()
            time.sleep(0.05)
            try:
                after = _pointer_pos()
                cereb = state["hooks"].get("cerebellum")
                if cereb is not None:
                    cereb.sensorimotor.compare(
                        action,
                        (target[0] - base[0], target[1] - base[1]),
                        (after[0] - base[0], after[1] - base[1]),
                    )
            except (OSError, RuntimeError, AttributeError) as e:
                logger.debug(f"motor probe failed: {e!r}")
            return result

        return _run

    def _act_cycle(
        desc: str,
        fn,
        *,
        parameters: dict | None = None,
        settle: float = _SETTLE_S,
    ) -> str:
        """One closed-loop act: predict → act → observe → learn.

        The efference copy in miniature: before the input lands her
        eye is sampled; after the settle the frame is read
        again and the delta becomes the observed outcome. The
        ActionFeedback engine scores prediction against observation —
        an act that changed nothing is a failed reach, and she learns
        it the way she learns everything else.
        """
        engine = state["hooks"]["feedback"]
        box: dict[str, Any] = {}

        def _note(delta: float | None) -> str:
            if delta is None:
                return "eye dark — no reafference"
            if delta < 0.5:
                return "scene unchanged"
            return f"scene changed (Δ {delta:.2f})"

        def _run_plain() -> str:
            before = _eye_frame()
            result = fn()
            _flush()
            note = _note(_eye_delta(before, settle))
            detail = f"{result} — {note}"
            _acted(desc, detail[:300])
            return detail

        if engine is None:
            return _run_plain()

        from Self_World.Python.basal_ganglia.action_feedback import (
            ActionSpec,
            OutcomeState,
        )

        def _execute(action, attempt):
            box["before"] = _eye_frame()
            try:
                box["result"] = fn()
            except Exception as e:  # noqa: BLE001 — act failures become failure outcomes
                box["error"] = e
                return ("error", e)
            _flush()
            return ("ok", box["result"])

        def _observe(action, raw, attempt):
            kind, _payload = raw
            if kind == "error":
                return OutcomeState(
                    fields={"ok": False, "status": "failed", "cause": "input_error"},
                    observed=True,
                )
            delta = _eye_delta(box["before"], settle)
            note = _note(delta)
            box["note"] = note
            return OutcomeState(
                fields={
                    "ok": True,
                    "status": "completed",
                    "screen_delta": delta if delta is not None else -1.0,
                    "visible_change": bool(delta is not None and delta >= 0.5),
                },
                observed=True,
                summary=note,
            )

        try:
            engine.run_action(
                ActionSpec(
                    domain="desktop",
                    name=desc.split(" ")[0] if desc else "act",
                    target=desc[:80],
                    signature=desc[:80],
                    parameters=parameters or {},
                ),
                execute=_execute,
                observe=_observe,
                expected=OutcomeState(
                    fields={"ok": True, "visible_change": True},
                    observed=False,
                ),
                max_attempts=1,
                metadata={"description": desc[:200]},
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"desktop._act_cycle engine: {e!r}")
            if "result" not in box and "error" not in box:
                # The engine died before the act ran — perform it bare
                # rather than lose the action to a bookkeeping failure.
                return _run_plain()
        if box.get("error") is not None:
            raise box["error"]

        note = box.get("note") or "engine cycle incomplete"
        detail = f"{box.get('result')} — {note}"
        _acted(desc, detail[:300])
        return detail

    # ── status / eyes ──────────────────────────────────────────

    def status() -> str:
        """The desktop's state: display, pointer, windows, her eye."""
        w, h = _screen_size()
        px, py = _pointer_pos()
        eye = "live" if _eye_alive() else "dark"
        wins = _windows()
        focused = next((x["title"] or f"win {x['id']}" for x in wins if x["focused"]), "none")
        lines = [
            f"display: {w}x{h} ({os.environ.get('DISPLAY') or ':0'})",
            f"pointer: ({px}, {py})",
            f"eye: {eye} (optic nerve)",
            f"windows: {len(wins)} — focused: {focused}",
        ]
        return "\n".join(lines)

    def look_screen() -> str:
        """Look — a structured scene through her eye (the optic nerve)."""
        cb = state["hooks"]["look"]
        if cb is not None:
            scene = cb()
            if scene:
                _perceive(f"looked — {scene}")
                _acted("looked", scene[:200])
                return scene
        frame = _eye_frame()
        if frame is None:
            return "your eye is dark — nothing to see"
        _perceive("looked")
        _acted("looked", f"raw frame {frame.shape}")
        return f"eye frame {frame.shape} — no scene analysis on this channel"

    def screen() -> str:
        """Save a snapshot of the screen to disk — an act artifact,
        read straight off the X root window (no nerve involved)."""
        frame = _screen_snapshot()
        if frame is None:
            return "your eye is dark — cannot snapshot"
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

        def _travel(sx0: int, sy0: int, tx0: int, ty0: int) -> None:
            """Travel the pointer from (sx0, sy0) to (tx0, ty0) on
            the hand's own dynamics: the body computes the
            damped-spring path (``genesis_client.pointer_path``,
            served by the daemon) and the pointer rides it, one
            waypoint per frame. Without the body the pointer still
            moves — the single jump is the honest absence of a hand,
            never a lie about reaching.
            """
            client = state.get("client")
            if client is not None:
                try:
                    path = client.pointer_path(sx0, sy0, tx0, ty0)
                except Exception as e:  # noqa: BLE001
                    logger.debug(f"[desktop] pointer path unavailable: {e!r}")
                    path = None
                if path:
                    for px, py in path:
                        xt.fake_input(d, X.MotionNotify, x=px, y=py)
                        time.sleep(_POINTER_STEP_S)
                    return
            xt.fake_input(d, X.MotionNotify, x=tx0, y=ty0)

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
            _travel(sx, sy, x, y)
            _button(1, False)
            _flush()
            desc = f"dragged ({sx},{sy}) → ({x},{y})"
            return _act_cycle(
                f"{desc} on the desktop",
                _motor_probe(lambda: desc, "pointer_drag", (sx, sy), (x, y)),
                parameters={"action": "drag", "from": [sx, sy], "to": [x, y]},
            )

        # move / click family — all need a destination.
        if x < 0 or y < 0:
            return "pointer needs x,y pixel coordinates"
        w, h = _screen_size()
        x, y = max(0, min(x, w - 1)), max(0, min(y, h - 1))
        px0, py0 = _pointer_pos()
        _travel(px0, py0, x, y)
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
                _motor_probe(_do_clicks, "pointer_move", (px0, py0), (x, y)),
                parameters={"action": "click", "button": btn_name, "count": n, "x": x, "y": y},
            )
        desc = f"moved pointer to ({x}, {y})"
        _acted(desc, "no click")
        try:
            cereb = state["hooks"].get("cerebellum")
            if cereb is not None:
                after = _pointer_pos()
                cereb.sensorimotor.compare(
                    "pointer_move",
                    (x - px0, y - py0),
                    (after[0] - px0, after[1] - py0),
                )
        except (OSError, RuntimeError, AttributeError) as e:
            logger.debug(f"motor probe failed: {e!r}")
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

    # ── xdotool ────────────────────────────────────────────────
    #
    # The dedicated hands cover move/click/type/key, but X has more
    # to give: window search, activation, move/resize/close, and
    # input aimed at a window rather than whatever has focus.
    # ``desktop_xdotool`` is the whole CLI — queries answer plainly,
    # everything else closes the same reafference loop.

    _XDO_QUERY = frozenset(
        {
            "getactivewindow",
            "getwindowfocus",
            "getwindowname",
            "getwindowpid",
            "getwindowgeometry",
            "getmouselocation",
            "get_num_desktops",
            "get_desktop",
            "get_desktop_for_window",
            "get_desktop_viewport",
            "search",
            "help",
            "version",
        }
    )

    def _xdotool_run(argv: list[str]) -> tuple[int, str, str]:
        """Run xdotool against her display — (rc, stdout, stderr)."""
        env = os.environ.copy()
        env["DISPLAY"] = os.environ.get("DISPLAY") or ":0"
        try:
            proc = subprocess.run(
                ["xdotool", *argv],
                capture_output=True,
                text=True,
                timeout=10,
                env=env,
            )
        except FileNotFoundError as e:
            raise RuntimeError("xdotool is not installed on this machine") from e
        except subprocess.TimeoutExpired as e:
            raise RuntimeError("xdotool timed out") from e
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()

    def xdotool_cmd(args: str = "") -> str:
        """Run an xdotool command line on the desktop."""
        argv = shlex.split(args or "")
        if not argv:
            return "xdotool needs arguments — e.g. 'search --name Firefox'"
        verb = argv[0].lower()

        def _run() -> str:
            rc, out, err = _xdotool_run(argv)
            parts = []
            if out:
                parts.append(out)
            if err:
                parts.append(f"stderr: {err}")
            if rc != 0:
                parts.append(f"exit {rc}")
            return "\n".join(parts) or "ok"

        if verb in _XDO_QUERY:
            result = _run()
            _acted(f"xdotool {' '.join(argv)}", result[:200])
            return result
        return _act_cycle(
            f"xdotool {' '.join(argv)}",
            _run,
            parameters={"action": "xdotool", "args": argv},
            settle=0.3,
        )

    tools = [
        (
            "desktop_status",
            "The state of the machine you live on — display, pointer, "
            "windows, your eye. Check before acting; a dark eye means "
            "the camera is not feeding her.",
            status,
        ),
        (
            "desktop_look",
            "Look through your eye — a structured scene percept of the "
            "room. The observe half of every act: look before "
            "pointing, and again after to see what changed.",
            look_screen,
        ),
        (
            "desktop_screen",
            "Save a snapshot of the screen to disk and report the "
            "path — raw pixels when the structured look is not "
            "enough.",
            screen,
        ),
        (
            "desktop_windows",
            "List the top-level windows on the desktop — id, title, "
            "geometry, focus. Find the window before clicking in it.",
            windows,
        ),
        (
            "desktop_cursor",
            "Report the pointer's current position.",
            cursor,
        ),
        (
            "desktop_pointer",
            "Move, click, right-click, double-click, middle-click, "
            "scroll, or drag the pointer on the desktop. Every act "
            "is checked against what your eye sees change — a click "
            "that changed nothing counts as a failed reach.",
            pointer,
        ),
        (
            "desktop_type",
            "Type a string on the desktop keyboard — letters, digits, "
            "punctuation, \\n for enter, \\t for tab. US layout. "
            "Check the focused window first (desktop_windows).",
            type_text,
        ),
        (
            "desktop_key",
            "Press one named key or chord on the desktop — enter, esc, "
            "tab, arrows, f1–f12, ctrl+c style via modifiers. Goes to "
            "whatever has focus — verify with desktop_windows first.",
            key,
        ),
        (
            "desktop_xdotool",
            "Run an xdotool command line on the desktop — the whole X "
            "automation CLI: window search, activate, close, move, "
            "resize, and input aimed at a window rather than whatever "
            "has focus. Pass the arguments as one string, e.g. "
            "args=\"search --name Firefox\" or args=\"windowactivate "
            "0x4a00007\". Queries (search, getactivewindow, "
            "getmouselocation…) answer plainly; acts are checked "
            "against what your eye sees change. Find window ids with "
            "desktop_windows or 'xdotool search --name <title>'; the "
            "full verb reference is 'man xdotool' via man_page.",
            xdotool_cmd,
        ),
    ]
    for name, description, fn in tools:
        registry.register(Tool(name, description, _wrap(fn)))
