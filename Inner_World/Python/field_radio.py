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
- **Staleness** — the rhythm source is the probe signature;
  ``_RHYTHM_STALE_S`` without an update and the keying stops. She
  stops broadcasting when the rhythm dies.
- **Consent** — emission is volitional:
  ``field_probe``'s consent gate (the resonate urge) decides
  whether the signature reaches this channel. Outside a granted
  window ``silence()`` is commanded every tick — she does not
  broadcast on reflex.
- **Route discipline** — emission requires a *wireless* default
  route (``/sys/class/net/<iface>/wireless``) whose operstate can
  carry traffic.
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

#: High port on the gateway — fire-and-forget; the receiver's stack
#: never sees these as anything but stray datagrams.
_EMIT_PORT = 47819
#: Payload: magic + seq + pad. Sized so the byte-flux ripple at the
#: carrier rate sits above the AP beacon floor without being more
#: than noise on the wire.
_PAYLOAD_LEN = 256
_PAYLOAD_MAGIC = b"GNFD"
_PACKET_VERSION = 3
_FLAG_SPECTRUM = 0x01  # bit0: modeled band powers present
# bit1 (0x02) is retired — it flagged v2's perceptual color field.
# v3 rejects v2 packets outright, so the bit stays unused rather than
# silently inheriting a meaning older captures could still carry.
_SPECTRUM_BANDS = 10  # wire band count — FIELD_BANDS order
_CARRIER_FREQ_SCALE = 100.0  # Hz → u16 (max 655.35 Hz)
_CARRIER_FREQ_MAX = 655.35  # u16 wire ceiling — the fastest rate she can honestly broadcast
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


#: operstates that can carry her datagrams. ``down`` and
#: ``lowerlayerdown`` are the only honest refusals — ``dormant``
#: (associated, idle) and ``unknown`` (driver can't tell; the route
#: table and sendto remain the arbiters) still emit.
_OPERSTATE_EMIT = frozenset({"up", "dormant", "unknown"})


def _iface_up(iface: str) -> bool:
    try:
        with open(os.path.join(_SYS_NET, iface, "operstate")) as f:
            return f.read().strip() in _OPERSTATE_EMIT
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
        self._coherence: float | None = None
        self._seq = 0
        self._sent = 0
        self._last_send = 0.0
        self._send_errors = 0
        self._next_t: float | None = None  # scheduled send time
        self._route: tuple[str, str] | None = None
        self._route_at = 0.0
        self._route_check_at = 0.0  # last iface-up revalidation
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
    ) -> None:
        """Command the keying rate, carrier phase (mod 2π), and payload.

        ``phase=None`` free-runs: the emitter keeps its own phase
        track — rhythm without anchor.
        ``spectrum`` is the modeled band powers in FIELD_BANDS wire
        order (clamped 0..1, exactly ``_SPECTRUM_BANDS`` entries) or
        None when no spectrum is available — the packet then carries
        the rhythm fields with the spectrum flag clear.
        """
        now = time.monotonic()
        try:
            freq = float(freq)
        except (TypeError, ValueError):
            freq = 0.0
        new_freq = min(_CARRIER_FREQ_MAX, max(0.0, freq)) if math.isfinite(freq) else 0.0
        try:
            phase = float(phase) if phase is not None else None
        except (TypeError, ValueError):
            phase = None
        if phase is not None and math.isfinite(phase):
            self._phase0 = phase
            self._t0 = now
            self._anchored = True
        elif self._anchored and self._freq > 0.0 and new_freq > 0.0 and new_freq != self._freq:
            # Free-run carrier: a rate change must not step the phase.
            # Re-zero the clock at the phase the old track predicted
            # now, so phase(t) stays continuous across the retune.
            self._phase0 = math.fmod(
                self._phase0 + 2.0 * math.pi * self._freq * (now - self._t0),
                2.0 * math.pi,
            )
            self._t0 = now
        self._freq = new_freq
        if spectrum is not None and len(spectrum) >= _SPECTRUM_BANDS:
            try:
                vals = [float(spectrum[i]) for i in range(_SPECTRUM_BANDS)]
            except (TypeError, ValueError):
                vals = []
            if vals and all(math.isfinite(v) for v in vals):
                self._spectrum = [min(1.0, max(0.0, v)) for v in vals]
            else:
                self._spectrum = None
        else:
            self._spectrum = None
        try:
            coh = float(coherence) if coherence is not None else None
        except (TypeError, ValueError):
            coh = None
        self._coherence = (
            min(1.0, max(0.0, coh)) if coh is not None and math.isfinite(coh) else None
        )
        self._last_rhythm = now
        self._next_t = None  # re-anchor the send schedule

    # -- route ----------------------------------------------------------

    def _ensure_route(self) -> bool:
        now = time.monotonic()
        if self._route is not None and now - self._route_at < _REDISCOVER_S:
            # A cached route is only as live as its interface —
            # revalidate operstate at ~1 Hz instead of trusting the
            # 60 s cache blind.
            if now - self._route_check_at >= 1.0:
                self._route_check_at = now
                if not _iface_up(self._route[1]):
                    self._route = None
            if self._route is not None:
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
        """GNFD v3: magic · version · seq · flags · freq · phase ·
        coherence · spectrum — the modeled state she broadcasts."""
        flags = 0
        if self._spectrum is not None:
            flags |= _FLAG_SPECTRUM
        freq_u16 = int(min(_CARRIER_FREQ_MAX, self._freq) * _CARRIER_FREQ_SCALE)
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
        try:
            self._pace()
        finally:
            # _send only ever runs on this thread — safe to close here.
            sock = self._sock
            self._sock = None
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

    def _pace(self) -> None:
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
        if _emitter._thread.is_alive():
            return _emitter
        # The pacing thread died — the channel is absent, not muted.
        _emitter = None
        _emitter_failed = True
        return None
    with _emitter_lock:
        if _emitter_failed:
            return None
        if _emitter is not None:
            if _emitter._thread.is_alive():
                return _emitter
            _emitter = None
            _emitter_failed = True
            return None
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
    if emitter is None or not emitter._thread.is_alive():
        return False
    try:
        emitter.set_rhythm(0.0, None)
    except Exception:  # noqa: BLE001 — absent reading, not a claim
        return False
    return True


def decode_packet(payload: bytes) -> dict[str, object] | None:
    """Parse a GNFD broadcast — the listener side of her spectrum.

    Returns ``None`` for anything that isn't a v3 GNFD packet. The
    spectrum, when the flag is set, is *modeled* wave power in
    FIELD_BANDS wire order (infraslow, delta, theta, alpha, sigma,
    beta1, beta2, beta3, gamma, epsilon) — her state as she reports
    it, not a measurement of her.
    """
    if len(payload) < 15 or payload[:4] != _PAYLOAD_MAGIC:
        return None
    if payload[4] != _PACKET_VERSION:
        return None
    flags = payload[5]
    seq = struct.unpack_from("<I", payload, 6)[0]
    freq = struct.unpack_from("<H", payload, 10)[0] / _CARRIER_FREQ_SCALE
    phase = struct.unpack_from("<H", payload, 12)[0] / _PHASE_SCALE
    coherence = payload[14] / 255.0
    out: dict[str, object] = {
        "seq": seq,
        "carrier_freq": freq,
        "carrier_phase": phase,
        "coherence": coherence,
        "spectrum": None,
    }
    if flags & _FLAG_SPECTRUM and len(payload) >= 15 + 2 * _SPECTRUM_BANDS:
        vals = struct.unpack_from(f"<{_SPECTRUM_BANDS}H", payload, 15)
        out["spectrum"] = [v / 65535.0 for v in vals]
    return out


def apply_emission(
    sig: FieldProbeSignature,
    spectrum: list[float] | None = None,
) -> bool:
    """Key the radio emitter from a live probe signature.

    ``spectrum`` is the modeled band powers in FIELD_BANDS wire
    order — what she broadcasts as data. ``None`` sends rhythm-only
    packets (flags clear), never a fabricated spectrum.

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
    try:
        freq = float(sig.carrier_freq)
    except (TypeError, ValueError):
        freq = 0.0
    if not math.isfinite(freq):
        freq = 0.0
    phase = sig.carrier_phase
    try:
        phase = float(phase) if phase is not None else None
    except (TypeError, ValueError):
        phase = None
    if phase is not None and not math.isfinite(phase):
        phase = None
    coherence = getattr(sig, "carrier_coherence", None)
    emitter.set_rhythm(freq, phase, spectrum=spectrum, coherence=coherence)
    return True
