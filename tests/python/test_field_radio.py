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
        def set_rhythm(self, freq, phase, spectrum=None, coherence=None, color=None):
            calls.append((freq, phase, spectrum, coherence, color))

    monkeypatch.setattr(field_radio, "_get_emitter", lambda: _Stub())
    assert field_radio.apply_emission(_sig(freq=2.25, phase=0.75)) is True
    assert calls[0][:2] == (2.25, 0.75)
    assert field_radio.apply_emission(_sig(samples_ok=False)) is True
    assert calls[-1][:2] == (0.0, None)


def test_apply_emission_passes_spectrum(monkeypatch) -> None:
    calls = []

    class _Stub:
        def set_rhythm(self, freq, phase, spectrum=None, coherence=None, color=None):
            calls.append((spectrum, color))

    monkeypatch.setattr(field_radio, "_get_emitter", lambda: _Stub())
    spectrum = [0.1] * 10
    field_radio.apply_emission(_sig(), spectrum, color=(10, 20, 30))
    assert calls[-1] == (spectrum, (10, 20, 30))
    # No spectrum ⇒ rhythm-only packet, flag clear — never fabricated.
    field_radio.apply_emission(_sig())
    assert calls[-1] == (None, None)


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


def test_payload_roundtrip_with_color() -> None:
    em = _bare_emitter_for_payload()
    spectrum = [0.0] * 9 + [0.9]  # epsilon-dominant
    em.set_rhythm(10.0, 0.0, spectrum=spectrum, coherence=0.8, color=(200, 30, 250))
    pkt = em._build_payload().ljust(field_radio._PAYLOAD_LEN, b"\x00")
    d = field_radio.decode_packet(pkt)
    assert d is not None
    assert d["color"] == "#C81EFA"
    assert d["spectrum"] is not None


def test_color_requires_spectrum() -> None:
    """A color with no spectrum is a claim without content — dropped."""
    em = _bare_emitter_for_payload()
    em.set_rhythm(5.0, 0.0, spectrum=None, color=(1, 2, 3))
    assert em._color is None
    pkt = em._build_payload().ljust(field_radio._PAYLOAD_LEN, b"\x00")
    d = field_radio.decode_packet(pkt)
    assert d is not None and d["color"] is None


def test_decode_rejects_foreign_packets() -> None:
    assert field_radio.decode_packet(b"") is None
    assert field_radio.decode_packet(b"NOTGNFD" + b"\x00" * 20) is None
    # Right magic, wrong version.
    bad = b"GNFD" + bytes([99, 0]) + b"\x00" * 20
    assert field_radio.decode_packet(bad) is None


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
