"""Workstation VM — her workdesk: a Windows 11 computer she uses.

A libvirt/QEMU domain on this machine, reached through ``virsh``.
The VM is a tool in the outer world like the easel or the arcade —
a computer she sits at — not part of her mind, and nothing runs
inside Windows for her sake.

She uses it the way a person does: eyes on the screen, hands on
the keyboard and pointer. The console is the whole interface —
``virsh screenshot`` reads the framebuffer, QMP ``input-send-event``
writes keys and absolute pointer motion into the emulated USB
tablet and keyboard. No guest agent, no SSH, no service inside
the VM: what she sees and touches is the same desktop a person
would see across the room.

The domain name comes from ``GENESIS_VM_DOMAIN`` (default
``windows11``); ``GENESIS_VM_URI`` overrides the libvirt connection.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

from tools.framework import Tool, ToolRegistry, ToolResult

__all__ = ["register_workstation_tools"]

_DOMAIN = os.environ.get("GENESIS_VM_DOMAIN", "windows11")
_URI = os.environ.get("GENESIS_VM_URI") or None
_shot_env = os.environ.get("GENESIS_VM_SHOTS", "")
_SHOT_DIR = Path(_shot_env) if _shot_env else None

_CMD_TIMEOUT = 30.0
_SHOT_TIMEOUT = 30.0

#: Absolute-pointer axis range of the QEMU USB tablet — guest
#: pixels map onto 0..32767 the way a graphics tablet's do.
_ABS_MAX = 32767

#: qcode names for the keys a text string can need. US layout —
#: shifted punctuation assumes it; other layouts may differ.
_KEY_QCODE = {
    "\n": "ret",
    "\t": "tab",
    " ": "spc",
    "\b": "backspace",
    "\x7f": "delete",
}
_PUNCT_QCODE = {
    "-": "minus",
    "=": "equal",
    "[": "bracket_left",
    "]": "bracket_right",
    "\\": "backslash",
    ";": "semicolon",
    "'": "apostrophe",
    "`": "grave",
    ",": "comma",
    ".": "dot",
    "/": "slash",
}
_SHIFTED = {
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
    "_": "minus",
    "+": "equal",
    "{": "bracket_left",
    "}": "bracket_right",
    "|": "backslash",
    ":": "semicolon",
    '"': "apostrophe",
    "~": "grave",
    "<": "comma",
    ">": "dot",
    "?": "slash",
}
_NAMED_KEYS = {
    "enter": "ret",
    "return": "ret",
    "esc": "esc",
    "escape": "esc",
    "tab": "tab",
    "backspace": "backspace",
    "delete": "delete",
    "space": "spc",
    "up": "up",
    "down": "down",
    "left": "left",
    "right": "right",
    "home": "home",
    "end": "end",
    "pageup": "pgup",
    "pagedown": "pgdn",
    "pgup": "pgup",
    "pgdn": "pgdn",
    "capslock": "caps_lock",
    "caps": "caps_lock",
    "ctrl": "ctrl",
    "control": "ctrl",
    "alt": "alt",
    "shift": "shift",
    "win": "meta",
    "super": "meta",
    "menu": "menu",
    "f1": "f1",
    "f2": "f2",
    "f3": "f3",
    "f4": "f4",
    "f5": "f5",
    "f6": "f6",
    "f7": "f7",
    "f8": "f8",
    "f9": "f9",
    "f10": "f10",
    "f11": "f11",
    "f12": "f12",
}


def _virsh(*args: str) -> list[str]:
    """The virsh argv for this workstation."""
    argv = ["virsh"]
    if _URI:
        argv += ["-c", _URI]
    return argv + list(args)


def _run(argv: list[str], timeout: float) -> tuple[int, str, str]:
    """Run a subprocess; never raises — (rc, stdout, stderr)."""
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        return (
            proc.returncode,
            proc.stdout.decode("utf-8", errors="replace"),
            proc.stderr.decode("utf-8", errors="replace"),
        )
    except FileNotFoundError:
        return 127, "", f"{argv[0]} not found"
    except subprocess.TimeoutExpired:
        return 124, "", f"timed out after {timeout:.0f}s"


def _qmp(payload: dict[str, Any], timeout: float = _CMD_TIMEOUT) -> tuple[dict | None, str]:
    """One QMP monitor command; (response, error)."""
    rc, out, err = _run(_virsh("qemu-monitor-command", _DOMAIN, json.dumps(payload)), timeout)
    if rc != 0:
        return None, (err or out or "qemu-monitor-command failed").strip()
    try:
        return json.loads(out), ""
    except ValueError:
        return None, "monitor returned non-JSON"


def _state() -> tuple[str, str]:
    """(domstate, error) — 'shut off'/'running'/... or '' on failure."""
    rc, out, err = _run(_virsh("domstate", _DOMAIN), _CMD_TIMEOUT)
    if rc != 0:
        return "", (err or out or "domstate failed").strip()
    return out.strip().splitlines()[0].strip() if out.strip() else "", ""


def _pointer_device() -> tuple[str | None, str]:
    """The absolute-pointer device's QOM path — the USB tablet."""
    resp, err = _qmp({"execute": "query-mice"})
    if resp is None:
        return None, err
    mice = resp.get("return") or []
    for mouse in mice:
        if "tablet" in str(mouse.get("name", "")).lower():
            return mouse.get("path"), ""
    if mice:
        return mice[0].get("path"), ""
    return None, "no pointer device in the VM"


def _screen_size(png: bytes) -> tuple[int, int]:
    """(width, height) from a PNG's IHDR — no imaging dependency."""
    if png[:8] != b"\x89PNG\r\n\x1a\n" or png[12:16] != b"IHDR":
        return 0, 0
    return struct.unpack(">II", png[16:24])


def _char_events(ch: str) -> list[dict] | None:
    """Key events typing one character; None if the layout can't."""

    def key(qcode: str, down: bool) -> dict:
        return {
            "type": "key",
            "data": {"key": {"type": "qcode", "data": qcode}, "down": down},
        }

    if ch in _KEY_QCODE:
        q = _KEY_QCODE[ch]
        return [key(q, True), key(q, False)]
    if "a" <= ch <= "z":
        return [key(ch, True), key(ch, False)]
    if "A" <= ch <= "Z":
        return [
            key("shift", True),
            key(ch.lower(), True),
            key(ch.lower(), False),
            key("shift", False),
        ]
    if "0" <= ch <= "9":
        # Digits sit on the number row — unshifted.
        return [key(ch, True), key(ch, False)]
    if ch in _SHIFTED:
        base = _SHIFTED[ch]
        return [key("shift", True), key(base, True), key(base, False), key("shift", False)]
    if ch in _PUNCT_QCODE:
        q = _PUNCT_QCODE[ch]
        return [key(q, True), key(q, False)]
    return None


def _send_events(device: str, events: list[dict]) -> str:
    """Push a batch of input events into the VM; report string."""
    resp, err = _qmp(
        {"execute": "input-send-event", "arguments": {"device": device, "events": events}}
    )
    if resp is None:
        return f"input-send-event failed: {err}"
    return ""


def _wrap(fn):
    def run(**kwargs: Any) -> ToolResult:
        try:
            return ToolResult(success=True, output=fn(**kwargs))
        except Exception as exc:  # noqa: BLE001 — a tool reports, never raises
            return ToolResult(success=False, error=str(exc))

    return run


def register_workstation_tools(registry: ToolRegistry, shot_dir: Path | None = None) -> None:
    """Register the workdesk's instruments in her tool registry.

    Args:
        registry: The shared tool registry.
        shot_dir: Where screenshots land. Defaults to
            ``GENESIS_VM_SHOTS`` or ``<data>/workstation`` is left to
            the caller — ``None`` writes next to the caller's cwd is
            avoided; falls back to a ``workstation_shots`` dir under
            the OS temp dir.
    """
    shots = shot_dir or _SHOT_DIR or Path(os.environ.get("TMPDIR", "/tmp")) / "genesis_workstation"
    # Cached per registration: the pointer device's QOM path and the
    # screen's pixel size are stable for a boot — re-queried only
    # until first success.
    _pointer_path: str | None = None
    _screen_wh: tuple[int, int] | None = None

    def status() -> str:
        """The workdesk's state: domain, address."""
        state, err = _state()
        if not state:
            return f"cannot reach libvirt: {err}"
        lines = [f"domain {_DOMAIN}: {state}"]
        if state != "running":
            return "\n".join(lines)
        rc, out, _err = _run(_virsh("domifaddr", _DOMAIN, "--source", "lease"), _CMD_TIMEOUT)
        if rc == 0 and out.strip():
            for row in out.strip().splitlines()[1:]:
                parts = row.split()
                if len(parts) >= 4:
                    lines.append(f"address: {parts[3]} ({parts[0]}, lease)")
        return "\n".join(lines)

    def start() -> str:
        """Power on the workdesk."""
        state, _ = _state()
        if state == "running":
            return f"{_DOMAIN} is already running"
        rc, out, err = _run(_virsh("start", _DOMAIN), _CMD_TIMEOUT * 2)
        if rc != 0:
            return f"start failed: {(err or out).strip()}"
        return f"{_DOMAIN} starting — {out.strip()}"

    def stop() -> str:
        """Ask the workdesk to shut down (ACPI — Windows may hold a prompt)."""
        state, err = _state()
        if not state:
            return f"cannot reach libvirt: {err}"
        if state != "running":
            return f"{_DOMAIN} is {state}"
        rc, out, err = _run(_virsh("shutdown", _DOMAIN), _CMD_TIMEOUT * 2)
        if rc != 0:
            return f"shutdown failed: {(err or out).strip()}"
        return f"shutdown signal sent to {_DOMAIN}"

    def screen() -> str:
        """Look at the workdesk — a screenshot of its screen, saved to disk."""
        state, err = _state()
        if state != "running":
            return f"{_DOMAIN} is {state or 'unreachable'} — nothing to look at"
        shots.mkdir(parents=True, exist_ok=True)
        dest = shots / f"screen_{int(time.time())}.png"
        rc, _out, err = _run(_virsh("screenshot", _DOMAIN, str(dest)), _SHOT_TIMEOUT)
        if rc != 0 or not dest.exists():
            return f"screenshot failed: {(err or _out).strip()}"
        png = dest.read_bytes()
        w, h = _screen_size(png)
        size = f"{w}x{h}" if w else "unknown size"
        return f"{dest} ({size}, {len(png)} bytes)"

    def _pointer() -> tuple[str | None, str]:
        nonlocal _pointer_path
        if _pointer_path is not None:
            return _pointer_path, ""
        device, err = _pointer_device()
        if device is not None:
            _pointer_path = device
        return device, err

    def _dimensions() -> tuple[int, int] | None:
        nonlocal _screen_wh
        if _screen_wh is not None:
            return _screen_wh
        shots.mkdir(parents=True, exist_ok=True)
        probe = shots / ".probe.png"
        rc, _out, _err = _run(_virsh("screenshot", _DOMAIN, str(probe)), _SHOT_TIMEOUT)
        if rc != 0 or not probe.exists():
            probe.unlink(missing_ok=True)
            return None
        wh = _screen_size(probe.read_bytes())
        probe.unlink(missing_ok=True)
        if wh[0] and wh[1]:
            _screen_wh = wh
        return _screen_wh

    def type_text(text: str) -> str:
        """Type a string on the workdesk's keyboard — US layout."""
        state, err = _state()
        if state != "running":
            return f"{_DOMAIN} is {state or 'unreachable'}"
        device, err = _pointer()
        if device is None:
            return err
        # Batch events — one monitor call per ~50 characters, not per key.
        pending: list[dict] = []
        typed = 0

        def flush() -> str:
            nonlocal pending
            if not pending:
                return ""
            problem = _send_events(device, pending)
            pending = []
            return problem

        for ch in text:
            events = _char_events(ch)
            if events is None:
                problem = flush()
                if problem:
                    return problem
                return f"cannot type {ch!r} — no key for it on this layout ({typed} chars in)"
            pending.extend(events)
            typed += 1
            if len(pending) >= 200:
                problem = flush()
                if problem:
                    return problem
        return flush() or f"typed {typed} characters"

    def press(key: str) -> str:
        """Press one named key — enter, esc, tab, f5, arrows, ctrl…"""
        state, err = _state()
        if state != "running":
            return f"{_DOMAIN} is {state or 'unreachable'}"
        device, err = _pointer()
        if device is None:
            return err
        name = key.strip().lower()
        if len(name) == 1:
            events = _char_events(name)
        else:
            qcode = _NAMED_KEYS.get(name)
            if qcode is None:
                return f"unknown key {key!r}"
            events = [
                {"type": "key", "data": {"key": {"type": "qcode", "data": qcode}, "down": d}}
                for d in (True, False)
            ]
        if events is None:
            return f"cannot press {key!r}"
        return _send_events(device, events) or f"pressed {key}"

    def pointer(x: int, y: int, click: str = "") -> str:
        """Move the pointer to screen pixel (x, y); click='left'|'right'|'middle'|'double'."""
        state, err = _state()
        if state != "running":
            return f"{_DOMAIN} is {state or 'unreachable'}"
        device, err = _pointer()
        if device is None:
            return err
        wh = _dimensions()
        if wh is None:
            return "could not determine the screen size"
        w, h = wh
        ax = max(0, min(_ABS_MAX, round(x / w * _ABS_MAX)))
        ay = max(0, min(_ABS_MAX, round(y / h * _ABS_MAX)))
        events: list[dict] = [
            {"type": "abs-mouse", "data": {"axis": "x", "value": ax}},
            {"type": "abs-mouse", "data": {"axis": "y", "value": ay}},
        ]
        kind = click.strip().lower()
        buttons = {"left": "left", "right": "right", "middle": "middle"}
        button = "left" if kind == "double" else buttons.get(kind, "")
        if kind and not button:
            return f"unknown click {click!r} — left, right, middle, double"
        presses = 2 if kind == "double" else (1 if button else 0)
        for _ in range(presses):
            assert button
            events.append({"type": "btn", "data": {"button": button, "down": True}})
            events.append({"type": "btn", "data": {"button": button, "down": False}})
        return _send_events(device, events) or f"pointer at ({x}, {y})" + (
            f", {click}" if click else ""
        )

    tools = [
        (
            "workstation_status",
            "The state of her Windows workdesk — domain, address.",
            status,
        ),
        (
            "workstation_start",
            "Power on the Windows workdesk VM.",
            start,
        ),
        (
            "workstation_stop",
            "Ask the Windows workdesk to shut down (ACPI signal).",
            stop,
        ),
        (
            "workstation_screen",
            "Look at the workdesk — a screenshot of its screen, "
            "saved to disk and reported by path.",
            screen,
        ),
        (
            "workstation_type",
            "Type a string on the workdesk's keyboard — letters, "
            "digits, punctuation, enter/tab via \\n \\t. US layout.",
            type_text,
        ),
        (
            "workstation_press",
            "Press one named key on the workdesk — enter, esc, tab, "
            "backspace, delete, space, arrows, home/end, pageup/down, "
            "f1–f12, ctrl, alt, shift.",
            press,
        ),
        (
            "workstation_pointer",
            "Move the workdesk's pointer to screen pixel (x, y); "
            "click='left'|'right'|'middle'|'double' clicks there.",
            pointer,
        ),
    ]
    for name, description, fn in tools:
        registry.register(Tool(name, description, _wrap(fn)))
