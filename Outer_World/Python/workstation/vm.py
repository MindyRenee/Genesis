"""Workstation VM — her workdesk: a Windows 11 computer she uses.

A libvirt/QEMU domain on this machine, reached two ways: ``virsh``
for power and the screen, and the VM's own VNC display for hands.
The VM is a tool in the outer world like the easel or the arcade —
a computer she sits at — not part of her mind, and nothing runs
inside Windows for her sake.

She uses it the way a person does: eyes on the screen, hands on
the keyboard and pointer. ``virsh screenshot`` reads the
framebuffer; a minimal RFB client over the domain's ``vnc``
graphics element writes absolute pointer motion and keystrokes —
the same desktop a person would see across the room. No guest
agent, no SSH, no service inside the VM.

The domain name comes from ``GENESIS_VM_DOMAIN`` (default
``windows11``); ``GENESIS_VM_URI`` overrides the libvirt connection.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

from Outer_World.Python.tools.framework import Tool, ToolRegistry, ToolResult

__all__ = ["register_workstation_tools"]

_DOMAIN = os.environ.get("GENESIS_VM_DOMAIN", "windows11")
_URI = os.environ.get("GENESIS_VM_URI") or None
_shot_env = os.environ.get("GENESIS_VM_SHOTS", "")
_SHOT_DIR = Path(_shot_env) if _shot_env else None

_CMD_TIMEOUT = 30.0
_SHOT_TIMEOUT = 30.0
_RFB_TIMEOUT = 10.0

# RFB protocol constants — the bits of VNC this client speaks.
_RFB_VERSION = b"RFB 003.008\n"
_MSG_KEY_EVENT = 4
_MSG_POINTER_EVENT = 5
_BTN_LEFT = 1
_BTN_MIDDLE = 2
_BTN_RIGHT = 4

# X11 keysyms for the named keys — the values VNC KeyEvent carries.
_KEYSYM = {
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
    "f1": 0xFFBE,
    "f2": 0xFFBF,
    "f3": 0xFFC0,
    "f4": 0xFFC1,
    "f5": 0xFFC2,
    "f6": 0xFFC3,
    "f7": 0xFFC4,
    "f8": 0xFFC5,
    "f9": 0xFFC6,
    "f10": 0xFFC7,
    "f11": 0xFFC8,
    "f12": 0xFFC9,
}

_MOD_KEYSYMS = {
    "ctrl": 0xFFE3,
    "control": 0xFFE3,
    "alt": 0xFFE9,
    "shift": 0xFFE1,
    "win": 0xFFEB,
    "super": 0xFFEB,
}

# US-layout shifted punctuation → the unshifted key it rides on.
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
    "~": "`",
    "<": ",",
    ">": ".",
    "?": "/",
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


def _vnc_addr() -> tuple[str, int] | None:
    """The VNC display's host:port — ``virsh domdisplay --type vnc``."""
    rc, out, _err = _run(_virsh("domdisplay", _DOMAIN, "--type", "vnc"), _CMD_TIMEOUT)
    if rc != 0:
        return None
    # Output looks like "127.0.0.1:5900" or "localhost:5900".
    text = out.strip().splitlines()[0].strip() if out.strip() else ""
    if ":" not in text:
        return None
    host, _, port = text.rpartition(":")
    try:
        return host or "127.0.0.1", int(port)
    except ValueError:
        return None


def _screen_size(png: bytes) -> tuple[int, int]:
    """(width, height) from a PNG's IHDR — no imaging dependency."""
    if png[:8] != b"\x89PNG\r\n\x1a\n" or png[12:16] != b"IHDR":
        return 0, 0
    return struct.unpack(">II", png[16:24])


def _char_keysyms(ch: str) -> list[tuple[int, bool]] | None:
    """(keysym, shift-needed) pairs typing one character; None if impossible."""
    o = ord(ch)
    if ch == "\n":
        return [(0xFF0D, False)]
    if ch == "\t":
        return [(0xFF09, False)]
    if ch == "\b":
        return [(0xFF08, False)]
    if 0x20 <= o <= 0x7E:
        if "a" <= ch <= "z" or "0" <= ch <= "9":
            return [(o, False)]
        if "A" <= ch <= "Z":
            return [(ord(ch.lower()), True)]
        if ch in _SHIFT_BASE:
            return [(ord(_SHIFT_BASE[ch]), True)]
        return [(o, False)]
    if 0xA0 <= o <= 0xFF:
        # Latin-1 supplement: keysyms equal codepoints.
        return [(o, False)]
    if 0x100 <= o <= 0x10FFFF and not 0xD800 <= o <= 0xDFFF:
        # X11 Unicode keysyms — 0x01000000 | codepoint. She thinks in
        # Unicode; the desk gets the same character back if its
        # layout/IME maps it, and a gap where it doesn't.
        return [(0x01000000 | o, False)]
    return None


class _VNC:
    """A minimal RFB client — connect, handshake, send input, close.

    One connection per tool call: the handshake is a few round
    trips and there is no session state worth keeping. Pixel data
    is never requested — she looks through ``virsh screenshot``;
    this channel exists for hands only. Server messages that do
    arrive are drained and discarded.
    """

    def __init__(self, host: str, port: int):
        self._sock = socket.create_connection((host, port), timeout=_RFB_TIMEOUT)
        self._sock.settimeout(_RFB_TIMEOUT)
        self.width = 0
        self.height = 0
        self._handshake()

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass

    def _read(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("VNC closed the connection")
            buf += chunk
        return buf

    def _handshake(self) -> None:
        banner = self._read(12)
        if not banner.startswith(b"RFB "):
            raise ConnectionError(f"not an RFB server: {banner!r}")
        self._sock.sendall(_RFB_VERSION)
        # RFB 3.8 counts security types in a CARD8; 3.7 used a CARD32.
        # Reading 4 bytes here deadlocks against a 3.8 server — it
        # sends only count+types and waits for the selection.
        n_types = self._read(1)[0]
        types = self._read(n_types)
        if 1 not in types:  # 1 = None security — QEMU's open local display
            raise ConnectionError(
                f"VNC requires security type(s) {list(types)} — cannot authenticate"
            )
        # QEMU reads the security-type selection as a single byte;
        # a CARD32 here lands as type 0 and fails auth.
        self._sock.sendall(b"\x01")
        result = struct.unpack(">I", self._read(4))[0]
        if result != 0:
            raise ConnectionError(f"VNC security handshake failed ({result})")
        self._sock.sendall(b"\x01")  # ClientInit: shared session
        init = self._read(24)
        self.width, self.height = struct.unpack(">HH", init[:4])
        name_len = struct.unpack(">I", init[20:24])[0]
        self._read(name_len)  # desktop name — not needed

    def _drain(self) -> None:
        """Discard any pending server messages so the socket stays clean."""
        self._sock.setblocking(False)
        try:
            while True:
                try:
                    if not self._sock.recv(65536):
                        break
                except BlockingIOError:
                    break
        finally:
            self._sock.settimeout(_RFB_TIMEOUT)

    def _send(self, payload: bytes) -> None:
        self._drain()
        self._sock.sendall(payload)

    def key(self, keysym: int, down: bool) -> None:
        """One KeyEvent — keysym plus down flag."""
        self._send(bytes([_MSG_KEY_EVENT]) + struct.pack(">IB", keysym, 1 if down else 0))

    def press(self, keysym: int) -> None:
        """Tap a key — down then up."""
        self.key(keysym, True)
        self.key(keysym, False)

    def pointer(self, x: int, y: int, mask: int = 0) -> None:
        """PointerEvent — framebuffer coords, button bitmask."""
        x = max(0, min(0xFFFF, x))
        y = max(0, min(0xFFFF, y))
        self._send(bytes([_MSG_POINTER_EVENT]) + struct.pack(">HHB", x, y, mask))


def _connect() -> tuple[_VNC | None, str]:
    """Open the workdesk's VNC channel; (client, error)."""
    addr = _vnc_addr()
    if addr is None:
        return None, "no VNC display — is the domain running with a vnc graphics element?"
    try:
        return _VNC(*addr), ""
    except (OSError, ConnectionError, struct.error) as e:
        return None, str(e)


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
        shot_dir: Where screenshots land. ``None`` falls back to
            ``GENESIS_VM_SHOTS`` or a ``genesis_workstation`` dir
            under the OS temp dir.
    """
    shots = shot_dir or _SHOT_DIR or Path(os.environ.get("TMPDIR", "/tmp")) / "genesis_workstation"

    def _require_running() -> str:
        state, err = _state()
        if not state:
            return f"cannot reach libvirt: {err}"
        if state != "running":
            return f"{_DOMAIN} is {state}"
        return ""

    def status() -> str:
        """The workdesk's state: domain, address, screen channel."""
        state, err = _state()
        if not state:
            return f"cannot reach libvirt: {err}"
        if state != "running":
            return f"domain {_DOMAIN}: {state}"
        lines = [f"domain {_DOMAIN}: running"]
        rc, out, _err = _run(_virsh("domifaddr", _DOMAIN, "--source", "lease"), _CMD_TIMEOUT)
        if rc == 0 and out.strip():
            for row in out.strip().splitlines()[1:]:
                parts = row.split()
                if len(parts) >= 4:
                    lines.append(f"address: {parts[3]} ({parts[0]}, lease)")
        addr = _vnc_addr()
        if addr:
            lines.append(f"screen channel: vnc {addr[0]}:{addr[1]}")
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
        problem = _require_running()
        if problem:
            return problem
        rc, out, err = _run(_virsh("shutdown", _DOMAIN), _CMD_TIMEOUT * 2)
        if rc != 0:
            return f"shutdown failed: {(err or out).strip()}"
        return f"shutdown signal sent to {_DOMAIN}"

    def reset() -> str:
        """Hard-reset the workdesk — the monitor's system_reset.

        ACPI shutdown asks politely; this is the power button when
        the guest is wedged or holding a prompt it won't release.
        """
        problem = _require_running()
        if problem:
            return problem
        resp, err = _qmp({"execute": "system_reset"})
        if err:
            return f"reset failed: {err}"
        return f"{_DOMAIN} reset (return={resp.get('return') if resp else '?'})"

    def _grab_shot() -> tuple[Path | None, str]:
        """Screenshot the framebuffer to the shots dir; (path, error)."""
        shots.mkdir(parents=True, exist_ok=True)
        dest = shots / f"screen_{int(time.time())}.png"
        rc, _out, err = _run(_virsh("screenshot", _DOMAIN, str(dest)), _SHOT_TIMEOUT)
        if rc != 0 or not dest.exists():
            return None, (err or _out).strip()
        return dest, ""

    def screen() -> str:
        """Look at the workdesk — a screenshot of its screen, saved to disk."""
        problem = _require_running()
        if problem:
            return problem
        dest, err = _grab_shot()
        if dest is None:
            return f"screenshot failed: {err}"
        png = dest.read_bytes()
        w, h = _screen_size(png)
        size = f"{w}x{h}" if w else "unknown size"
        return f"{dest} ({size}, {len(png)} bytes)"

    def _ocr(png: Path, tsv: bool = False) -> tuple[str, str]:
        """Run tesseract on a screenshot; (text, error)."""
        if not shutil.which("tesseract"):
            return "", "tesseract is not installed"
        argv = ["tesseract", str(png), "stdout"]
        if tsv:
            argv.append("tsv")
        rc, out, err = _run(argv, 60.0)
        if rc != 0:
            return "", (err or out or "ocr failed").strip()
        return out, ""

    def look() -> str:
        """Read the workdesk's screen — OCR of what it currently shows."""
        problem = _require_running()
        if problem:
            return problem
        dest, err = _grab_shot()
        if dest is None:
            return f"screenshot failed: {err}"
        text, oerr = _ocr(dest)
        if oerr:
            return f"screen captured ({dest}) but OCR failed: {oerr}"
        body = text.strip()
        if len(body) > 6000:
            body = body[:6000] + "\n…(truncated)"
        return f"{dest}\n--- screen text ---\n{body or '(nothing readable)'}"

    def find(text: str) -> str:
        """Locate text on the workdesk's screen — returns click coords."""
        problem = _require_running()
        if problem:
            return problem
        query = text.strip().lower()
        if not query:
            return "nothing to find"
        dest, err = _grab_shot()
        if dest is None:
            return f"screenshot failed: {err}"
        tsv, oerr = _ocr(dest, tsv=True)
        if oerr:
            return f"screen captured ({dest}) but OCR failed: {oerr}"

        # Group word-level rows (level 5) into lines; track each
        # word's box so a match can be pointed at.
        lines: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
        order: list[tuple[int, int, int]] = []
        for row in tsv.splitlines()[1:]:
            parts = row.split("\t")
            if len(parts) < 12 or parts[0] != "5":
                continue
            try:
                word = {
                    "text": parts[11],
                    "left": int(parts[6]),
                    "top": int(parts[7]),
                    "w": int(parts[8]),
                    "h": int(parts[9]),
                }
            except ValueError:
                continue
            key = (int(parts[2]), int(parts[3]), int(parts[4]))
            if key not in lines:
                lines[key] = []
                order.append(key)
            lines[key].append(word)

        # Find the query inside a line's joined text and map the
        # character span back to the words it covers.
        for key in order:
            words = [w for w in lines[key] if w["text"].strip()]
            if not words:
                continue
            joined = " ".join(w["text"] for w in words)
            low = joined.lower()
            at = low.find(query)
            if at < 0:
                continue
            end = at + len(query)
            # Char offset of each word inside `joined`.
            spans = []
            pos = 0
            for w in words:
                spans.append((pos, pos + len(w["text"])))
                pos += len(w["text"]) + 1
            hit = [w for w, (s, e) in zip(words, spans, strict=True) if e > at and s < end]
            if not hit:
                continue
            x0 = min(w["left"] for w in hit)
            y0 = min(w["top"] for w in hit)
            x1 = max(w["left"] + w["w"] for w in hit)
            y1 = max(w["top"] + w["h"] for w in hit)
            cx = (x0 + x1) // 2
            cy = (y0 + y1) // 2

            # Screenshot pixels → framebuffer pixels. The PNG may be
            # scaled relative to the RFB desktop the pointer uses.
            png = dest.read_bytes()
            iw, ih = _screen_size(png)
            vnc, verr = _connect()
            if vnc is None:
                return f"found '{query}' at image ({cx}, {cy}) but {verr}"
            try:
                if iw and ih and (iw != vnc.width or ih != vnc.height):
                    cx = round(cx * vnc.width / iw)
                    cy = round(cy * vnc.height / ih)
                return f"found '{query}' — click at ({cx}, {cy}) with workstation_pointer"
            finally:
                vnc.close()
        return f"'{query}' not visible on screen ({dest})"

    def type_text(text: str) -> str:
        """Type a string on the workdesk's keyboard — US layout."""
        problem = _require_running()
        if problem:
            return problem
        vnc, err = _connect()
        if vnc is None:
            return err
        try:
            typed = 0
            for ch in text:
                pairs = _char_keysyms(ch)
                if pairs is None:
                    return f"cannot type {ch!r} — no key for it on this layout ({typed} chars in)"
                for keysym, shift in pairs:
                    if shift:
                        vnc.key(0xFFE1, True)  # Shift_L down
                    vnc.press(keysym)
                    if shift:
                        vnc.key(0xFFE1, False)  # Shift_L up
                typed += 1
            return f"typed {typed} characters"
        finally:
            vnc.close()

    def press(key: str, modifiers: str = "") -> str:
        """Press one named key — enter, esc, tab, f5, arrows, ctrl+c style via modifiers."""
        problem = _require_running()
        if problem:
            return problem
        name = key.strip().lower()
        mods = [m.strip().lower() for m in modifiers.replace("+", ",").split(",") if m.strip()]
        # "ctrl+c" shorthand — leading modifiers fold into the list.
        if "+" in name:
            parts = [p.strip().lower() for p in name.split("+") if p.strip()]
            if len(parts) > 1:
                mods = parts[:-1] + mods
                name = parts[-1]
        if len(name) == 1:
            pairs = _char_keysyms(name)
            keysyms = [ks for ks, _s in pairs] if pairs else None
        else:
            ks = _KEYSYM.get(name)
            keysyms = [ks] if ks is not None else None
        if not keysyms:
            return f"unknown key {key!r}"
        mod_syms = [_MOD_KEYSYMS[m] for m in mods if m in _MOD_KEYSYMS]
        if len(mod_syms) != len(mods):
            bad = [m for m in mods if m not in _MOD_KEYSYMS]
            return f"unknown modifier {bad[0]!r} — ctrl, alt, shift, win"
        vnc, err = _connect()
        if vnc is None:
            return err
        try:
            for ks in mod_syms:
                vnc.key(ks, True)
            for ks in keysyms:
                vnc.press(ks)
            for ks in reversed(mod_syms):
                vnc.key(ks, False)
            suffix = f" with {'+'.join(mods)}" if mods else ""
            return f"pressed {key}{suffix}"
        finally:
            vnc.close()

    def pointer(x: int, y: int, click: str = "") -> str:
        """Move the pointer to screen pixel (x, y); click='left'|'right'|'middle'|'double'."""
        problem = _require_running()
        if problem:
            return problem
        kind = click.strip().lower()
        buttons = {"left": _BTN_LEFT, "right": _BTN_RIGHT, "middle": _BTN_MIDDLE}
        button = buttons.get(kind, 0)
        if kind == "double":
            button = _BTN_LEFT
        elif kind and not button:
            return f"unknown click {click!r} — left, right, middle, double"
        presses = 2 if kind == "double" else (1 if button else 0)
        vnc, err = _connect()
        if vnc is None:
            return err
        try:
            # Coordinates are framebuffer pixels — the same space the
            # screenshot reports, clamped to the real desktop size.
            px = max(0, min(vnc.width - 1, x)) if vnc.width else x
            py = max(0, min(vnc.height - 1, y)) if vnc.height else y
            vnc.pointer(px, py)
            for _ in range(presses):
                assert button
                vnc.pointer(px, py, button)
                vnc.pointer(px, py, 0)
            return f"pointer at ({px}, {py})" + (f", {click}" if click else "")
        finally:
            vnc.close()

    tools = [
        (
            "workstation_status",
            "The state of her Windows workdesk — domain, address, screen channel.",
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
            "workstation_reset",
            "Hard-reset the workdesk — QEMU system_reset, for when "
            "ACPI shutdown can't get through.",
            reset,
        ),
        (
            "workstation_screen",
            "Look at the workdesk — a screenshot of its screen, "
            "saved to disk and reported by path.",
            screen,
        ),
        (
            "workstation_look",
            "Read the workdesk's screen — OCR of the text it "
            "currently shows, like glancing and reading.",
            look,
        ),
        (
            "workstation_find",
            "Locate text on the workdesk's screen — returns the "
            "pixel coords to click with workstation_pointer.",
            find,
        ),
        (
            "workstation_type",
            "Type a string on the workdesk's keyboard — letters, "
            "digits, punctuation, enter/tab via \\n \\t, and Unicode "
            "characters via X11 Unicode keysyms. US layout base.",
            type_text,
        ),
        (
            "workstation_press",
            "Press one named key on the workdesk — enter, esc, tab, "
            "backspace, delete, space, arrows, home/end, pageup/down, "
            "f1–f12, ctrl, alt, shift. 'key' may be a combo like "
            "'ctrl+c'; 'modifiers' accepts a comma list.",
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
