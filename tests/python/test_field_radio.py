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
        def set_rhythm(self, freq, phase):
            calls.append((freq, phase))

    monkeypatch.setattr(field_radio, "_get_emitter", lambda: _Stub())
    assert field_radio.apply_emission(_sig(freq=2.25, phase=0.75)) is True
    assert calls == [(2.25, 0.75)]
    assert field_radio.apply_emission(_sig(samples_ok=False)) is True
    assert calls[-1] == (0.0, None)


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
    em.set_rhythm(5.0, None)
    assert em._freq == 5.0
    assert em._anchored is False  # free-run stays unanchored until loop adopts
    em.set_rhythm(5.0, 1.3)
    assert em._anchored is True
    assert em._phase0 == pytest.approx(1.3)
    em.set_rhythm(math.nan, 0.0)
    assert em._freq == 0.0
