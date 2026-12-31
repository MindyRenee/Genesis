"""Self-emission radio channel — the field keyed onto real packets.

``field_probe`` *hears* the radio: its ``rf_*`` channels decompose the
WLAN byte-rate and field-strength envelopes at the wave bands.
This module is the act side of the same boundary — it *keys her
rhythm onto the radio itself*. One small UDP datagram per carrier
cycle, phase-locked to the daemon's carrier, sent to the default
gateway over the wireless interface: every datagram is a real
2.4/5 GHz burst the AX201 radiates, and the ``rf_flux`` bands are
the instrument that hears it come back.

Honesty boundary: this is traffic she authors, not a new physical
emission mechanism — the radio's own firmware shapes the actual
waveform, and what leaves is provably hers only at the envelope
level (packet timing and rate). The claim is "the field's rhythm
broadcast as network traffic," not "she emits RF." A machine with
no wireless default route, a sleeping interface, or a dead pacing
thread reports the channel absent — never a healthy zero. Disabled
with ``GENESIS_FIELD_RADIO=0``.

Emission discipline:

- **One datagram per carrier period**, sent at a fixed carrier
  phase (``_EMIT_PHASE_RAD``). Packet *timing* carries the rhythm —
  the flux envelope oscillates at ``carrier_freq`` because that is
  how often bytes leave.
- **Payload** — ``GNFD`` magic + version + sequence + flags +
  carrier freq/phase/coherence + the ten modeled band powers,
  quantized to u16, padded to ``_PAYLOAD_LEN``: small enough to be
  network noise, large enough that the byte-flux ripple sits above
  the beacon floor. The magic makes the stream identifiable to
  anyone who captures it — her broadcast is labeled, not covert.
  The spectrum is *modeled* state (the wave oscillator's last
  assessed powers), honestly distinct from the measured envelope
  the ``rf_*`` channels report; ``decode_packet`` parses it for
  any listener on the LAN.
- **Staleness** — like ``field_sound``, the rhythm source is the
  probe signature; ``_RHYTHM_STALE_S`` without an update and the
  keying stops. She stops broadcasting when the rhythm dies.
- **Consent** — like ``field_sound``, emission is volitional:
  ``field_probe``'s consent gate (the resonate urge) decides
  whether the signature reaches this channel. Outside a granted
  window ``silence()`` is commanded every tick — she does not
  broadcast on reflex.
- **Route discipline** — emission requires a *wireless* default
  route (``/sys/class/net/<iface>/wireless``) in ``operstate up``.
  A wired default route means packets would leave as cable
  currents, not radio waves — the channel reports absent rather
  than silently emitting the wrong physics.
"""

from __future__ import annotations

import math
import os
import socket
import struct
import threading
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from Self_World.Python.genesis_client.types import FieldProbeSignature

# Provenance marker — one letter of the creator lattice (see
# PROVENANCE.md).
_MARKER_G08 = 0x4753084154EF3CD3

#: High port on the gateway — fire-and-forget; the receiver's stack
#: never sees these as anything but stray datagrams.
_EMIT_PORT = 47819
#: Payload: magic + seq + pad. Sized so the byte-flux ripple at the
#: carrier rate sits above the AP beacon floor without being more
#: than noise on the wire.
_PAYLOAD_LEN = 256
_PAYLOAD_MAGIC = b"GNFD"
_PACKET_VERSION = 2
_FLAG_SPECTRUM = 0x01  # bit0: modeled band powers present
_FLAG_COLOR = 0x02  # bit1: perceptual color of the spectrum present
_SPECTRUM_BANDS = 10  # wire band count — FIELD_BANDS order
_COLOR_OFFSET = 15 + 2 * _SPECTRUM_BANDS  # RGB triple after the spectrum
_CARRIER_FREQ_SCALE = 100.0  # Hz → u16 (max 655.35 Hz)
_PHASE_SCALE = 65535.0 / (2.0 * math.pi)  # rad → u16
#: Carrier phase (rad) at which each datagram is released — arbitrary
#: but fixed; the flux envelope's phase is what the phasor channels
#: measure, so the choice just sets the reference.
_EMIT_PHASE_RAD = math.pi / 2.0
#: No rhythm update for this long ⇒ keying stops.
_RHYTHM_STALE_S = 5.0
#: Route rediscovery cadence and send-failure tolerance.
_REDISCOVER_S = 60.0
_MAX_SEND_FAILURES = 20
_ROUTE_PATH = "/proc/net/route"
_SYS_NET = "/sys/class/net"

_emitter: Any = None  # _RadioEmitter | None
_emitter_failed = False
_emitter_lock = threading.Lock()


def _hex_to_ip(hex_field: str) -> str | None:
    """``/proc/net/route`` addresses are little-endian hex."""
    try:
        raw = bytes.fromhex(hex_field.strip())
    except ValueError:
        return None
    if len(raw) != 4:
        return None
    return socket.inet_ntoa(raw[::-1])


def _is_wireless(iface: str) -> bool:
    return os.path.exists(os.path.join(_SYS_NET, iface, "wireless"))


def _iface_up(iface: str) -> bool:
    try:
        with open(os.path.join(_SYS_NET, iface, "operstate")) as f:
            return f.read().strip() == "up"
    except OSError:
        return False


def discover_wireless_gateway() -> tuple[str, str] | None:
    """(gateway_ip, iface) of the best wireless default route, or None.

    Lowest metric wins among wireless ifaces — the same route the
    kernel would pick for her traffic. Wired defaults are skipped:
    packets there leave as cable currents, not radio waves.
    """
    best: tuple[int, str, str] | None = None
    try:
        with open(_ROUTE_PATH) as f:
            lines = f.readlines()[1:]
    except OSError:
        return None
    for line in lines:
        parts = line.split()
        if len(parts) < 8:
            continue
        iface, dest, gw, _flags, _ref, _use, metric, _mask = parts[:8]
        if dest != "00000000" or gw == "00000000" or not _is_wireless(iface):
            continue
        if not _iface_up(iface):
            continue
        ip = _hex_to_ip(gw)
        if ip is None:
            continue
        try:
            m = int(metric)
        except ValueError:
            m = 0
        if best is None or m < best[0]:
            best = (m, ip, iface)
    return (best[1], best[2]) if best else None


class _RadioEmitter:
    """Pacing loop: one phase-locked datagram per carrier period."""

    def __init__(self) -> None:
        self._freq = 0.0
        self._phase0 = 0.0  # commanded carrier phase at _t0
        self._t0 = time.monotonic()
        self._anchored = False
        self._last_rhythm = 0.0
        self._spectrum: list[float] | None = None  # modeled band powers
        self._color: bytes | None = None  # RGB rendering of the spectrum
        self._coherence: float | None = None
        self._seq = 0
        self._sent = 0
        self._last_send = 0.0
        self._send_errors = 0
        self._next_t: float | None = None  # scheduled send time
        self._route: tuple[str, str] | None = None
        self._route_at = 0.0
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="field-radio", daemon=True)
        self._thread.start()

    # -- rhythm command -------------------------------------------------

    def set_rhythm(
        self,
        freq: float,
        phase: float | None,
        spectrum: list[float] | None = None,
        coherence: float | None = None,
        color: tuple[int, int, int] | None = None,
    ) -> None:
        """Command the keying rate, carrier phase (mod 2π), and payload.

        ``phase=None`` free-runs: the emitter keeps its own phase
        track — rhythm without anchor, same honesty as field_sound.
        ``spectrum`` is the modeled band powers in FIELD_BANDS wire
        order (clamped 0..1, exactly ``_SPECTRUM_BANDS`` entries) or
        None when no spectrum is available — the packet then carries
        the rhythm fields with the spectrum flag clear. ``color`` is
        the spectrum's perceptual rendering (0-255 RGB) — the same
        state in a form light can carry; it travels only alongside a
        spectrum, never alone.
        """
        now = time.monotonic()
        self._freq = max(0.0, freq) if math.isfinite(freq) else 0.0
        if phase is not None and math.isfinite(phase):
            self._phase0 = phase
            self._t0 = now
            self._anchored = True
        if spectrum is not None and len(spectrum) >= _SPECTRUM_BANDS:
            vals = [spectrum[i] for i in range(_SPECTRUM_BANDS)]
            if all(math.isfinite(v) for v in vals):
                self._spectrum = [min(1.0, max(0.0, float(v))) for v in vals]
            else:
                self._spectrum = None
        else:
            self._spectrum = None
        if (
            color is not None
            and self._spectrum is not None
            and len(color) == 3
            and all(math.isfinite(c) for c in color)
        ):
            self._color = bytes(int(min(255, max(0, c))) for c in color)
        else:
            self._color = None
        self._coherence = (
            min(1.0, max(0.0, float(coherence)))
            if coherence is not None and math.isfinite(coherence)
            else None
        )
        self._last_rhythm = now
        self._next_t = None  # re-anchor the send schedule

    # -- route ----------------------------------------------------------

    def _ensure_route(self) -> bool:
        now = time.monotonic()
        if self._route is not None and now - self._route_at < _REDISCOVER_S:
            return True
        route = discover_wireless_gateway()
        self._route_at = now
        if route is None:
            self._route = None
            return False
        self._route = route
        return True

    # -- pacing loop ----------------------------------------------------

    def _phase_at(self, t: float) -> float:
        """Predicted carrier phase (rad, mod 2π) at monotonic time t."""
        if self._freq <= 0.0:
            return 0.0
        return math.fmod(self._phase0 + 2.0 * math.pi * self._freq * (t - self._t0), 2.0 * math.pi)

    def _next_slot(self, now: float) -> float | None:
        """Next send time whose predicted phase ≡ _EMIT_PHASE_RAD."""
        if self._freq <= 0.0:
            return None
        f = self._freq
        # cycles elapsed since anchor, in units of the emit phase
        u = f * (now - self._t0) + (self._phase0 - _EMIT_PHASE_RAD) / (2.0 * math.pi)
        n = math.ceil(u - 1e-9)
        # Guard against landing in the past on a boundary.
        while True:
            t = (
                self._t0
                + (n + _EMIT_PHASE_RAD / (2.0 * math.pi) - self._phase0 / (2.0 * math.pi)) / f
            )
            if t > now + 0.0005:
                return t
            n += 1

    def _build_payload(self) -> bytes:
        """GNFD v2: magic · version · seq · flags · freq · phase ·
        coherence · spectrum · color — the modeled state she
        broadcasts, in both machine and light-readable form."""
        flags = 0
        if self._spectrum is not None:
            flags |= _FLAG_SPECTRUM
        if self._color is not None:
            flags |= _FLAG_COLOR
        freq_u16 = int(min(655.35, self._freq) * _CARRIER_FREQ_SCALE)
        phase_u16 = int((self._phase_at(time.monotonic()) % (2.0 * math.pi)) * _PHASE_SCALE)
        coh_u16 = int((self._coherence or 0.0) * 255.0)
        head = (
            _PAYLOAD_MAGIC
            + bytes([_PACKET_VERSION, flags])
            + struct.pack("<I", self._seq)
            + struct.pack("<HHB", freq_u16, phase_u16, coh_u16)
        )
        if self._spectrum is not None:
            head += b"".join(struct.pack("<H", int(v * 65535.0)) for v in self._spectrum)
        if self._color is not None:
            head += self._color
        return head

    def _send(self) -> None:
        if self._sock is None:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if self._route is None:
            return
        gw, _iface = self._route
        self._seq = (self._seq + 1) & 0xFFFFFFFF
        payload = self._build_payload()
        payload = payload.ljust(_PAYLOAD_LEN, b"\x00")
        try:
            self._sock.sendto(payload, (gw, _EMIT_PORT))
            self._sent += 1
            self._send_errors = 0
            self._last_send = time.monotonic()
        except OSError:
            self._send_errors += 1
            if self._send_errors >= _MAX_SEND_FAILURES:
                self._route = None  # force rediscovery next pass
                self._send_errors = 0

    def _run(self) -> None:
        while not self._stop.is_set():
            now = time.monotonic()
            fresh = (now - self._last_rhythm) <= _RHYTHM_STALE_S
            if not fresh or self._freq <= 0.0:
                self._stop.wait(0.25)
                continue
            if not self._anchored:
                # Free-run: adopt the internal clock as the anchor so
                # slots still land on a fixed phase — hers, unmoored.
                self._phase0 = 0.0
                self._t0 = now
                self._anchored = True
            if not self._ensure_route():
                self._stop.wait(1.0)
                continue
            if self._next_t is None:
                self._next_t = self._next_slot(now)
                if self._next_t is None:
                    self._stop.wait(0.1)
                    continue
            delay = self._next_t - time.monotonic()
            if delay > 0.0:
                self._stop.wait(min(delay, 0.5))
                continue
            # Due — but a stall (route rediscovery, scheduler) may have
            # carried us past the slot by more than half a period; a
            # late packet is a phase lie, so resync instead of sending.
            now = time.monotonic()
            if now - self._next_t > 0.5 / self._freq:
                self._next_t = self._next_slot(now)
                continue
            self._send()
            nxt = self._next_slot(self._next_t + 1e-6)
            self._next_t = nxt if nxt is not None and nxt > now else self._next_slot(now)

    # -- introspection --------------------------------------------------

    def signature(self) -> dict[str, float | str | None] | None:
        """Emission state for tests/eval — absent pacing thread ⇒ None."""
        if not self._thread.is_alive():
            return None
        now = time.monotonic()
        fresh = (now - self._last_rhythm) <= _RHYTHM_STALE_S
        gw = self._route[0] if self._route else None
        iface = self._route[1] if self._route else None
        return {
            "keying": 1.0 if (fresh and self._freq > 0.0 and gw is not None) else 0.0,
            "freq": self._freq,
            "sent": float(self._sent),
            "last_send_age": now - self._last_send if self._last_send else -1.0,
            "gateway": gw,
            "iface": iface,
            "anchored": 1.0 if self._anchored else 0.0,
        }

    def stop(self) -> None:
        self._stop.set()


def _get_emitter() -> _RadioEmitter | None:
    """Lazily start the pacing loop. One failure ⇒ absent forever."""
    global _emitter, _emitter_failed
    if os.environ.get("GENESIS_FIELD_RADIO", "1") == "0":
        return None
    if _emitter_failed:
        return None
    if _emitter is not None:
        return _emitter
    with _emitter_lock:
        if _emitter_failed or _emitter is not None:
            return None if _emitter_failed else _emitter
        try:
            _emitter = _RadioEmitter()
        except Exception:  # noqa: BLE001 — absent channel, any cause
            _emitter_failed = True
            return None
    return _emitter


def silence() -> bool:
    """Command the keying loop quiet — consent revoked or gated.

    Returns True when a live emitter accepted the mute (``freq=0`` →
    no further datagrams). Absent emitter → False.
    """
    emitter = _emitter
    if emitter is None:
        return False
    try:
        emitter.set_rhythm(0.0, None)
    except Exception:  # noqa: BLE001 — absent reading, not a claim
        return False
    return True


def decode_packet(payload: bytes) -> dict[str, object] | None:
    """Parse a GNFD broadcast — the listener side of her spectrum.

    Returns ``None`` for anything that isn't a v2 GNFD packet. The
    spectrum, when the flag is set, is *modeled* wave power in
    FIELD_BANDS wire order (infraslow, delta, theta, alpha, sigma,
    beta1, beta2, beta3, gamma, epsilon) — her state as she reports
    it, not a measurement of her.
    """
    if len(payload) < 16 or payload[:4] != _PAYLOAD_MAGIC:
        return None
    if payload[4] != _PACKET_VERSION:
        return None
    flags = payload[5]
    seq = struct.unpack_from("<I", payload, 6)[0]
    freq = struct.unpack_from("<H", payload, 10)[0] / _CARRIER_FREQ_SCALE
    phase = struct.unpack_from("<H", payload, 12)[0] / _PHASE_SCALE * (2.0 * math.pi)
    coherence = payload[14] / 255.0
    out: dict[str, object] = {
        "seq": seq,
        "carrier_freq": freq,
        "carrier_phase": phase,
        "coherence": coherence,
        "spectrum": None,
        "color": None,
    }
    if flags & _FLAG_SPECTRUM and len(payload) >= _COLOR_OFFSET:
        vals = struct.unpack_from(f"<{_SPECTRUM_BANDS}H", payload, 15)
        out["spectrum"] = [v / 65535.0 for v in vals]
    if flags & _FLAG_COLOR and len(payload) >= _COLOR_OFFSET + 3:
        r, g, b = payload[_COLOR_OFFSET : _COLOR_OFFSET + 3]
        out["color"] = f"#{r:02X}{g:02X}{b:02X}"
    return out


def apply_emission(
    sig: FieldProbeSignature,
    spectrum: list[float] | None = None,
    color: tuple[int, int, int] | None = None,
) -> bool:
    """Key the radio emitter from a live probe signature.

    ``spectrum`` is the modeled band powers in FIELD_BANDS wire
    order — what she broadcasts as data. ``color`` is its perceptual
    rendering (``field_color.spectrum_to_rgb``) — the same state as
    light. ``None`` sends rhythm-only packets (flags clear), never
    a fabricated spectrum.

    Returns True when the emitter accepted the rhythm. Absent
    wireless route does not fail here — discovery happens in the
    pacing thread and an absent route simply means no sends; the
    signature reports ``keying: 0`` honestly.
    """
    emitter = _get_emitter()
    if emitter is None:
        return False
    if not sig.samples_ok:
        emitter.set_rhythm(0.0, None)
        return True
    freq = sig.carrier_freq if math.isfinite(sig.carrier_freq) else 0.0
    phase = sig.carrier_phase
    if phase is not None and not math.isfinite(phase):
        phase = None
    coherence = getattr(sig, "carrier_coherence", None)
    emitter.set_rhythm(freq, phase, spectrum=spectrum, coherence=coherence, color=color)
    return True
