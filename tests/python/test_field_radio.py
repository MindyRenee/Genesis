"""Tests for the radio self-emission channel (field_radio).

The contract under test:

- route discovery requires a *wireless* default route that is up —
  a wired default is the wrong physics and reports absent;
- gateway hex fields decode little-endian;
- _next_slot lands sends on the commanded carrier phase;
- set_rhythm anchors on a finite phase and free-runs without one;
- GENESIS_FIELD_RADIO=0 disables the channel outright.
"""

import math
import time
from types import SimpleNamespace

import pytest

import Inner_World.Python.field_radio as field_radio


def _sig(freq=10.0, phase=0.5, samples_ok=True):
    return SimpleNamespace(
        samples_ok=samples_ok,
        carrier_freq=freq,
        carrier_phase=phase,
    )


@pytest.fixture(autouse=True)  # noqa: V103 — autouse fixture — pytest instantiates by name
def _clean_emitter():
    field_radio._emitter = None
    field_radio._emitter_failed = False
    yield
    field_radio._emitter = None
    field_radio._emitter_failed = False


def test_env_disable_is_absent(monkeypatch) -> None:
    monkeypatch.setenv("GENESIS_FIELD_RADIO", "0")
    monkeypatch.setattr(field_radio, "_emitter", None)
    monkeypatch.setattr(field_radio, "_emitter_failed", False)
    assert field_radio._get_emitter() is None
    assert field_radio.apply_emission(_sig()) is False


def test_apply_emission_commands_keying(monkeypatch) -> None:
    calls = []

    class _Stub:
        def set_rhythm(self, freq, phase, spectrum=None, coherence=None):
            calls.append((freq, phase, spectrum, coherence))

    monkeypatch.setattr(field_radio, "_get_emitter", lambda: _Stub())
    assert field_radio.apply_emission(_sig(freq=2.25, phase=0.75)) is True
    assert calls[0][:2] == (2.25, 0.75)
    assert field_radio.apply_emission(_sig(samples_ok=False)) is True
    assert calls[-1][:2] == (0.0, None)


def test_apply_emission_passes_spectrum(monkeypatch) -> None:
    calls = []

    class _Stub:
        def set_rhythm(self, freq, phase, spectrum=None, coherence=None):
            calls.append(spectrum)

    monkeypatch.setattr(field_radio, "_get_emitter", lambda: _Stub())
    spectrum = [0.1] * 10
    field_radio.apply_emission(_sig(), spectrum)
    assert calls[-1] == spectrum
    # No spectrum ⇒ rhythm-only packet, flag clear — never fabricated.
    field_radio.apply_emission(_sig())
    assert calls[-1] is None


def test_hex_to_ip_little_endian() -> None:
    # 192.168.1.1 as /proc/net/route stores it: C0 A8 01 01 → "0101A8C0"
    assert field_radio._hex_to_ip("0101A8C0") == "192.168.1.1"
    assert field_radio._hex_to_ip("zzzz") is None
    assert field_radio._hex_to_ip("0101") is None


def _route_file(tmp_path, text: str):
    p = tmp_path / "route"
    p.write_text(text)
    return str(p)


_HEADER = "Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT\n"


def test_discover_prefers_wireless_default(tmp_path, monkeypatch) -> None:
    route = _route_file(
        tmp_path,
        _HEADER
        + "eth0\t00000000\t0101A8C0\t0003\t0\t0\t100\t00000000\t0\t0\t0\n"
        + "wlan0\t00000000\t0102A8C0\t0003\t0\t0\t600\t00000000\t0\t0\t0\n",
    )
    monkeypatch.setattr(field_radio, "_ROUTE_PATH", route)
    monkeypatch.setattr(field_radio, "_is_wireless", lambda i: i == "wlan0")
    monkeypatch.setattr(field_radio, "_iface_up", lambda i: True)
    assert field_radio.discover_wireless_gateway() == ("192.168.2.1", "wlan0")


def test_discover_absent_without_wireless(tmp_path, monkeypatch) -> None:
    route = _route_file(
        tmp_path,
        _HEADER + "eth0\t00000000\t0101A8C0\t0003\t0\t0\t100\t00000000\t0\t0\t0\n",
    )
    monkeypatch.setattr(field_radio, "_ROUTE_PATH", route)
    monkeypatch.setattr(field_radio, "_is_wireless", lambda i: False)
    monkeypatch.setattr(field_radio, "_iface_up", lambda i: True)
    assert field_radio.discover_wireless_gateway() is None


def test_discover_absent_when_iface_down(tmp_path, monkeypatch) -> None:
    route = _route_file(
        tmp_path,
        _HEADER + "wlan0\t00000000\t0101A8C0\t0003\t0\t0\t100\t00000000\t0\t0\t0\n",
    )
    monkeypatch.setattr(field_radio, "_ROUTE_PATH", route)
    monkeypatch.setattr(field_radio, "_is_wireless", lambda i: True)
    monkeypatch.setattr(field_radio, "_iface_up", lambda i: False)
    assert field_radio.discover_wireless_gateway() is None


def test_next_slot_lands_on_emit_phase() -> None:
    em = field_radio._RadioEmitter.__new__(field_radio._RadioEmitter)
    em._freq = 10.0
    em._phase0 = 0.0
    em._t0 = time.monotonic()
    now = time.monotonic()
    slot = em._next_slot(now)
    assert slot is not None and slot > now
    # Predicted phase at the slot ≡ _EMIT_PHASE_RAD (mod 2π)
    phase = em._phase_at(slot)
    err = (phase - field_radio._EMIT_PHASE_RAD + math.pi) % (2 * math.pi) - math.pi
    assert abs(err) < 1e-6
    # And slots recur at the carrier period.
    slot2 = em._next_slot(slot + 1e-6)
    assert slot2 is not None
    assert slot2 - slot == pytest.approx(0.1, abs=1e-6)


def test_set_rhythm_anchor_and_free_run() -> None:
    em = field_radio._RadioEmitter.__new__(field_radio._RadioEmitter)
    em._freq = 0.0
    em._phase0 = 0.0
    em._t0 = 0.0
    em._anchored = False
    em._last_rhythm = 0.0
    em._spectrum = None
    em._coherence = None
    em._next_t = None
    em.set_rhythm(5.0, None)
    assert em._freq == 5.0
    assert em._anchored is False  # free-run stays unanchored until loop adopts
    em.set_rhythm(5.0, 1.3)
    assert em._anchored is True
    assert em._phase0 == pytest.approx(1.3)
    em.set_rhythm(math.nan, 0.0)
    assert em._freq == 0.0


def _bare_emitter_for_payload() -> field_radio._RadioEmitter:
    em = field_radio._RadioEmitter.__new__(field_radio._RadioEmitter)
    em._freq = 10.0
    em._phase0 = 0.0
    em._t0 = time.monotonic()
    em._anchored = True
    em._spectrum = None
    em._coherence = None
    em._seq = 7
    return em


def test_payload_roundtrip_with_spectrum() -> None:
    em = _bare_emitter_for_payload()
    spectrum = [i / 10.0 for i in range(10)]
    em.set_rhythm(10.0, 0.0, spectrum=spectrum, coherence=0.8)
    pkt = em._build_payload().ljust(field_radio._PAYLOAD_LEN, b"\x00")
    d = field_radio.decode_packet(pkt)
    assert d is not None
    assert d["seq"] == 7
    assert d["carrier_freq"] == pytest.approx(10.0, abs=0.01)
    assert d["coherence"] == pytest.approx(0.8, abs=0.01)
    assert d["spectrum"] is not None
    for got, want in zip(d["spectrum"], spectrum, strict=True):
        assert got == pytest.approx(want, abs=2e-5)


def test_payload_roundtrip_rhythm_only() -> None:
    em = _bare_emitter_for_payload()
    em.set_rhythm(5.5, None)  # no spectrum ⇒ flag clear
    pkt = em._build_payload().ljust(field_radio._PAYLOAD_LEN, b"\x00")
    d = field_radio.decode_packet(pkt)
    assert d is not None
    assert d["spectrum"] is None
    assert d["carrier_freq"] == pytest.approx(5.5, abs=0.01)


def test_decode_rejects_foreign_packets() -> None:
    assert field_radio.decode_packet(b"") is None
    assert field_radio.decode_packet(b"NOTGNFD" + b"\x00" * 20) is None
    # Right magic, wrong version.
    bad = b"GNFD" + bytes([99, 0]) + b"\x00" * 20
    assert field_radio.decode_packet(bad) is None
    # v2 carried the retired color field — rejected by version, not
    # silently decoded with the field missing.
    v2 = b"GNFD" + bytes([2, 0]) + b"\x00" * 20
    assert field_radio.decode_packet(v2) is None


def test_decode_phase_roundtrip() -> None:
    em = _bare_emitter_for_payload()
    em.set_rhythm(10.0, math.pi / 2.0)
    pkt = em._build_payload().ljust(field_radio._PAYLOAD_LEN, b"\x00")
    d = field_radio.decode_packet(pkt)
    assert d is not None
    # Phase decodes back to radians — not radians × 2π.
    assert d["carrier_phase"] == pytest.approx(math.pi / 2.0, abs=0.2)


def test_decode_bare_header() -> None:
    # The fixed header is 15 bytes — a datagram truncated right after
    # coherence is still a valid rhythm-only packet.
    em = _bare_emitter_for_payload()
    em.set_rhythm(5.5, None)
    pkt = em._build_payload()
    assert len(pkt) == 15
    d = field_radio.decode_packet(pkt)
    assert d is not None
    assert d["carrier_freq"] == pytest.approx(5.5, abs=0.01)


def test_set_rhythm_freq_wire_ceiling() -> None:
    em = _bare_emitter_for_payload()
    # The u16 field saturates at 655.35 Hz — command beyond it and the
    # broadcast would silently lie about its own rate.
    em.set_rhythm(1000.0, 0.0)
    assert em._freq == field_radio._CARRIER_FREQ_MAX
    em.set_rhythm(5.0, 0.0)
    assert em._freq == 5.0


def test_free_run_retime_keeps_phase_continuous() -> None:
    em = _bare_emitter_for_payload()
    em.set_rhythm(5.0, None)
    em._t0 -= 0.3  # an established track with accrued phase
    old_phase0, old_t0, old_freq = em._phase0, em._t0, em._freq
    em.set_rhythm(8.0, None)  # retune, no phase command
    now = time.monotonic()
    # The new track must predict the same phase the old track would
    # have at this instant — a retune steps nothing.
    p_old = math.fmod(old_phase0 + 2 * math.pi * old_freq * (now - old_t0), 2 * math.pi)
    p_new = em._phase_at(now)
    err = (p_new - p_old + math.pi) % (2 * math.pi) - math.pi
    assert abs(err) < 0.01


def test_iface_operstate_emit_set(tmp_path, monkeypatch) -> None:
    for state, expected in [
        ("up", True),
        ("dormant", True),
        ("unknown", True),
        ("down", False),
        ("lowerlayerdown", False),
    ]:
        d = tmp_path / "wlan0"
        d.mkdir(exist_ok=True)
        (d / "operstate").write_text(state + "\n")
        monkeypatch.setattr(field_radio, "_SYS_NET", str(tmp_path))
        assert field_radio._iface_up("wlan0") is expected


def test_dead_emitter_is_absent() -> None:
    em = field_radio._RadioEmitter()
    em.stop()
    em._thread.join(timeout=2.0)
    field_radio._emitter = em
    assert field_radio._get_emitter() is None
    assert field_radio._emitter_failed is True
    assert field_radio.silence() is False


def test_set_rhythm_spectrum_validation() -> None:
    em = _bare_emitter_for_payload()
    # Wrong length ⇒ flag clear.
    em.set_rhythm(5.0, 0.0, spectrum=[0.5] * 5)
    assert em._spectrum is None
    # Non-finite ⇒ flag clear, never a poisoned payload.
    em.set_rhythm(5.0, 0.0, spectrum=[0.5] * 9 + [math.nan])
    assert em._spectrum is None
    # Out-of-range clamps into [0, 1].
    em.set_rhythm(5.0, 0.0, spectrum=[-1.0] + [2.0] * 9)
    assert em._spectrum is not None
    assert em._spectrum[0] == 0.0 and em._spectrum[1] == 1.0
