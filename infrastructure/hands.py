"""Hands — Genesis's sense of, and feel for, the machine's input devices.

Two jobs, both optional and both degrading silently:

- **Sense.** A daemon thread reads ``/dev/input/event*`` (evdev, raw
  ``input_event`` structs — no dependencies) and keeps a live picture
  of the pointer and keyboard: position, buttons held, keys held,
  event counts and rates. The mind reads ``snapshot()``; an absent
  device or missing ``input`` group permission simply means the
  channels report nothing.

- **Actuate.** ``/dev/uinput`` gives her a real virtual keyboard and
  pointer the OS treats as hardware. ``move``, ``button``, ``key``,
  ``scroll``, ``click`` and ``type_text`` write evdev events straight
  to the kernel — no X11, no xdotool, works under Wayland too.

The virtual device is named "Genesis Hands" and the sensor scan
skips that name, so she never feels her own hands. Everything here
is best-effort: every syscall failure leaves the channel dark rather
than faulting the mind.
"""

from __future__ import annotations

import fcntl
import os
import select
import struct
import threading
import time

__all__ = ["Hands"]

# ── evdev constants ────────────────────────────────────────────────
EV_SYN = 0x00
EV_KEY = 0x01
EV_REL = 0x02
EV_ABS = 0x03

REL_X = 0x00
REL_Y = 0x01
REL_HWHEEL = 0x06
REL_WHEEL = 0x08

BTN_LEFT = 0x110
BTN_MIDDLE = 0x112
BTN_RIGHT = 0x111

KEY_A = 0x1E
KEY_LEFTSHIFT = 0x2A
KEY_RIGHTSHIFT = 0x36

EVIOCGBIT = lambda ev, n: (2 << 30) | (n << 16) | (0x45 << 8) | (0x20 + ev)  # noqa: E731
EVIOCGNAME = lambda n: (2 << 30) | (n << 16) | (0x45 << 8) | 0x06  # noqa: E731

# ── uinput constants ───────────────────────────────────────────────
UI_SET_EVBIT = 0x40045564
UI_SET_KEYBIT = 0x40045565
UI_SET_RELBIT = 0x40045566
UI_DEV_SETUP = 0x405C5503
UI_DEV_CREATE = 0x5501

_INPUT_EVENT = struct.Struct("<qqHHi")  # timeval(16) + type + code + value = 24 B
_MAX_EVENTS_PER_READ = 64
_POLL_TIMEOUT_S = 0.25

# char -> (evdev code, needs_shift). QWERTY positions, not letters.
_KEYMAP = {
    "a": (KEY_A, 0),
    "b": (0x30, 0),
    "c": (0x2E, 0),
    "d": (0x20, 0),
    "e": (0x12, 0),
    "f": (0x21, 0),
    "g": (0x22, 0),
    "h": (0x23, 0),
    "i": (0x17, 0),
    "j": (0x24, 0),
    "k": (0x25, 0),
    "l": (0x26, 0),
    "m": (0x32, 0),
    "n": (0x31, 0),
    "o": (0x18, 0),
    "p": (0x19, 0),
    "q": (0x10, 0),
    "r": (0x13, 0),
    "s": (0x1F, 0),
    "t": (0x14, 0),
    "u": (0x16, 0),
    "v": (0x2F, 0),
    "w": (0x11, 0),
    "x": (0x2D, 0),
    "y": (0x15, 0),
    "z": (0x2C, 0),
    "1": (0x02, 0),
    "2": (0x03, 0),
    "3": (0x04, 0),
    "4": (0x05, 0),
    "5": (0x06, 0),
    "6": (0x07, 0),
    "7": (0x08, 0),
    "8": (0x09, 0),
    "9": (0x0A, 0),
    "0": (0x0B, 0),
    " ": (0x39, 0),
    "\n": (0x28, 0),
    "\t": (0x0F, 0),
    "-": (0x0C, 0),
    "=": (0x0D, 0),
    "[": (0x1A, 0),
    "]": (0x1B, 0),
    ";": (0x27, 0),
    "'": (0x28, 0),
    "`": (0x29, 0),
    "\\": (0x2B, 0),
    ",": (0x33, 0),
    ".": (0x34, 0),
    "/": (0x35, 0),
    "!": (0x02, 1),
    "@": (0x03, 1),
    "#": (0x04, 1),
    "$": (0x05, 1),
    "%": (0x06, 1),
    "^": (0x07, 1),
    "&": (0x08, 1),
    "*": (0x09, 1),
    "(": (0x0A, 1),
    ")": (0x0B, 1),
    "_": (0x0C, 1),
    "+": (0x0D, 1),
    "{": (0x1A, 1),
    "}": (0x1B, 1),
    ":": (0x27, 1),
    '"': (0x28, 1),
    "~": (0x29, 1),
    "|": (0x2B, 1),
    "<": (0x33, 1),
    ">": (0x34, 1),
    "?": (0x35, 1),
}


def _bit(mask: bytes, code: int) -> bool:
    byte, bit = code >> 3, code & 7
    return byte < len(mask) and bool(mask[byte] & (1 << bit))


class Hands:
    """Sense of the machine's real input devices plus a virtual pair.

    ``snapshot()`` is the afferent read — cheap, lock-free enough for
    the metronome's sensor gate. The ``move``/``key``/``type_text``
    family is the efferent path: each call writes a handful of bytes
    to ``/dev/uinput``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._fds: list[tuple[int, str]] = []  # (fd, "pointer"|"keys"|"both")
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._uinput_fd: int | None = None
        self._uinput_failed = False

        # Afferent state — written by the reader thread, read by
        # snapshot(). Plain attribute writes are atomic under the GIL;
        # the lock only keeps a snapshot from tearing mid-update.
        self.pointer_x = 0.0
        self.pointer_y = 0.0
        self.buttons = 0  # bitmask: bit (code - 0x100)
        self.keys = 0  # bitmask of evdev key codes
        self.pointer_events = 0
        self.key_events = 0
        self.scroll_events = 0
        self.key_rate = 0.0  # EMA presses/sec
        self.pointer_speed = 0.0  # EMA |delta|/s
        self.last_event_mono = 0.0

    # ── sensing ────────────────────────────────────────────────────

    def start(self) -> None:
        """Scan for input devices and start the reader thread.

        Idempotent; devices that can't be opened (permissions, absence)
        are simply not sensed.
        """
        if self._thread is not None:
            return
        self._scan()
        self._thread = threading.Thread(target=self._read_loop, name="genesis-hands", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the reader and release the virtual device."""
        self._stop.set()
        for fd, _ in self._fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()
        self._close_uinput()

    def _scan(self) -> None:
        try:
            candidates = sorted(
                f"/dev/input/{name}"
                for name in os.listdir("/dev/input")
                if name.startswith("event")
            )
        except OSError:
            return
        for path in candidates:
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
            except OSError:
                continue
            try:
                name = self._device_name(fd)
                if "genesis" in name.lower():
                    os.close(fd)
                    continue
                roles = self._classify(fd)
                if roles:
                    self._fds.append((fd, roles))
                else:
                    os.close(fd)
            except OSError:
                os.close(fd)

    @staticmethod
    def _device_name(fd: int) -> str:
        buf = bytearray(256)
        fcntl.ioctl(fd, EVIOCGNAME(256), buf, True)
        return bytes(buf).split(b"\0", 1)[0].decode("utf-8", "replace")

    @staticmethod
    def _bits(fd: int, ev: int, nbytes: int) -> bytes:
        buf = bytearray(nbytes)
        try:
            fcntl.ioctl(fd, EVIOCGBIT(ev, nbytes), buf, True)
        except OSError:
            return b""
        return bytes(buf)

    def _classify(self, fd: int) -> str | None:
        """ "pointer", "keys", "both", or None — by capability bits."""
        rel = self._bits(fd, EV_REL, 16)
        abs_ = self._bits(fd, EV_ABS, 16)
        key = self._bits(fd, EV_KEY, 96)
        pointer = (_bit(rel, REL_X) and _bit(rel, REL_Y)) or (_bit(abs_, 0x00) and _bit(abs_, 0x01))
        # A real keyboard has letter keys; a power/lid button doesn't.
        keys = any(_bit(key, c) for c in (0x14, KEY_A, KEY_LEFTSHIFT, KEY_RIGHTSHIFT, 0x39))
        if pointer and keys:
            return "both"
        if pointer:
            return "pointer"
        if keys:
            return "keys"
        return None

    def _read_loop(self) -> None:
        while not self._stop.is_set():
            if not self._fds:
                self._stop.wait(1.0)
                continue
            try:
                ready, _, _ = select.select([fd for fd, _ in self._fds], [], [], _POLL_TIMEOUT_S)
            except (OSError, ValueError):
                return
            if not ready:
                continue
            now = time.monotonic()
            n_keys = n_ptr = 0
            dist = 0.0
            for fd in ready:
                try:
                    data = os.read(fd, 24 * _MAX_EVENTS_PER_READ)
                except BlockingIOError:
                    continue
                except OSError:
                    continue
                for off in range(0, len(data) - 23, 24):
                    _, _, etype, code, value = _INPUT_EVENT.unpack_from(data, off)
                    if etype == EV_KEY and code >= 0x100:
                        # Mouse/extra buttons — bit per code offset.
                        with self._lock:
                            if value:
                                self.buttons |= 1 << (code - 0x100)
                            else:
                                self.buttons &= ~(1 << (code - 0x100))
                    elif etype == EV_KEY:
                        n_keys += value != 0
                        with self._lock:
                            if value:
                                self.keys |= 1 << code
                                self.key_events += 1
                            else:
                                self.keys &= ~(1 << code)
                    elif etype == EV_REL and code in (REL_X, REL_Y):
                        d = float(value)
                        n_ptr += 1
                        dist += abs(d)
                        with self._lock:
                            if code == REL_X:
                                self.pointer_x += d
                            else:
                                self.pointer_y += d
                            self.pointer_events += 1
                    elif etype == EV_REL and code in (REL_WHEEL, REL_HWHEEL):
                        with self._lock:
                            self.scroll_events += 1
                    elif etype == EV_ABS and code in (0x00, 0x01):
                        with self._lock:
                            if code == 0:
                                self.pointer_x = float(value)
                            else:
                                self.pointer_y = float(value)
                            self.pointer_events += 1
            dt = max(now - getattr(self, "_last_batch", now), 1e-3)
            self._last_batch = now
            with self._lock:
                if n_keys:
                    inst = n_keys / dt
                    self.key_rate = 0.7 * self.key_rate + 0.3 * inst
                if n_ptr:
                    inst = dist / dt
                    self.pointer_speed = 0.7 * self.pointer_speed + 0.3 * inst
                self.last_event_mono = now

    def snapshot(self) -> dict:
        """The afferent read — what the hands currently feel."""
        button_names = {
            BTN_LEFT: "left",
            BTN_RIGHT: "right",
            BTN_MIDDLE: "middle",
        }
        with self._lock:
            buttons_down = [
                name for code, name in button_names.items() if self.buttons & (1 << (code - 0x100))
            ]
            return {
                "pointer_x": self.pointer_x,
                "pointer_y": self.pointer_y,
                "buttons": self.buttons,
                "buttons_down": buttons_down,
                "keys": self.keys,
                "keys_down": self.keys.bit_count(),
                "pointer_events": self.pointer_events,
                "key_events": self.key_events,
                "scroll_events": self.scroll_events,
                "key_rate": self.key_rate,
                "pointer_speed": self.pointer_speed,
                "last_event_age_s": (
                    time.monotonic() - self.last_event_mono if self.last_event_mono else -1.0
                ),
                "devices": len(self._fds),
            }

    # ── actuation ──────────────────────────────────────────────────

    def _open_uinput(self) -> bool:
        if self._uinput_fd is not None or self._uinput_failed:
            return self._uinput_fd is not None
        try:
            fd = os.open("/dev/uinput", os.O_WRONLY | os.O_NONBLOCK | os.O_CLOEXEC)
        except OSError:
            self._uinput_failed = True
            return False
        try:
            fcntl.ioctl(fd, UI_SET_EVBIT, EV_KEY)
            fcntl.ioctl(fd, UI_SET_EVBIT, EV_REL)
            # Every evdev key/button code the kernel defines — one
            # ioctl each, once, at device birth.
            for code in range(0x01, 0x2FF):
                fcntl.ioctl(fd, UI_SET_KEYBIT, code)
            for code in range(0x00, 0x0A):
                fcntl.ioctl(fd, UI_SET_RELBIT, code)
            setup = struct.pack(
                "<HHHH80sI",
                0x03,  # BUS_USB
                0x1209,  # open-hardware VID
                0x0001,
                1,
                b"Genesis Hands\0",
                0,
            )
            fcntl.ioctl(fd, UI_DEV_SETUP, setup)
            fcntl.ioctl(fd, UI_DEV_CREATE)
        except OSError:
            os.close(fd)
            self._uinput_failed = True
            return False
        self._uinput_fd = fd
        return True

    def _close_uinput(self) -> None:
        fd, self._uinput_fd = self._uinput_fd, None
        if fd is not None:
            try:
                fcntl.ioctl(fd, 0x5502)  # UI_DEV_DESTROY
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass

    def _emit(self, etype: int, code: int, value: int) -> bool:
        fd = self._uinput_fd if self._uinput_fd is not None else None
        if fd is None and not self._open_uinput():
            return False
        fd = self._uinput_fd
        try:
            os.write(fd, _INPUT_EVENT.pack(0, 0, etype, code, value))
            return True
        except OSError:
            return False

    def _syn(self) -> None:
        if self._uinput_fd is not None:
            try:
                os.write(self._uinput_fd, _INPUT_EVENT.pack(0, 0, EV_SYN, 0, 0))
            except OSError:
                pass

    def move(self, dx: int, dy: int) -> bool:
        """Relative pointer motion, in mickeys (what a real mouse sends)."""
        ok = self._emit(EV_REL, REL_X, max(-32767, min(32767, int(dx))))
        ok &= self._emit(EV_REL, REL_Y, max(-32767, min(32767, int(dy))))
        self._syn()
        return ok

    def button(self, code: int, down: bool) -> bool:
        """A pointer button — ``BTN_LEFT`` etc. — pressed or released."""
        ok = self._emit(EV_KEY, int(code), 1 if down else 0)
        self._syn()
        return ok

    def key(self, code: int, down: bool = True) -> bool:
        """A keyboard key — evdev ``KEY_*`` code — down or up."""
        ok = self._emit(EV_KEY, int(code), 1 if down else 0)
        self._syn()
        return ok

    def scroll(self, clicks: int) -> bool:
        """Wheel motion — positive scrolls up/away."""
        ok = self._emit(EV_REL, REL_WHEEL, max(-32, min(32, int(clicks))))
        self._syn()
        return ok

    def click(self, button: int = BTN_LEFT, presses: int = 1) -> bool:
        """Full click(s): down+up pairs on a button code."""
        ok = True
        for _ in range(max(1, int(presses))):
            ok &= self.button(button, True)
            ok &= self.button(button, False)
        return ok

    def type_text(self, text: str, delay: float = 0.01) -> int:
        """Type a string through the virtual keyboard.

        Returns characters sent. Unmapped characters are skipped.
        """
        sent = 0
        for ch in text:
            entry = _KEYMAP.get(ch) or _KEYMAP.get(ch.lower())
            if entry is None:
                continue
            code, shift = entry
            if ch.isupper() or (ch in '+!@#$%^&*()_{}|:"<>?~' and shift):
                shift = 1
            if shift:
                self.key(KEY_LEFTSHIFT, True)
            self.key(code, True)
            self.key(code, False)
            if shift:
                self.key(KEY_LEFTSHIFT, False)
            sent += 1
            if delay > 0:
                time.sleep(delay)
        return sent
