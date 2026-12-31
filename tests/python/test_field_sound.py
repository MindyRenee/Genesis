"""Tests for the acoustic self-emission channel (field_sound).

The contract under test:

- no output device / GENESIS_FIELD_SOUND=0 → absent channel: no
  emission claim, False, never a healthy zero;
- a live probe signature commands envelope freq + phase; carrier
  off or unwarmed rings command silence;
- the audio callback actually writes a modulated 800 Hz tone whose
  envelope follows the commanded rhythm, and fades when the rhythm
  source goes stale;
- set_rhythm phase-pulls toward the commanded carrier phase.
"""

import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

import Inner_World.Python.field_sound as field_sound


def _sig(freq=10.0, phase=0.5, samples_ok=True):
    return SimpleNamespace(
        samples_ok=samples_ok,
        carrier_freq=freq,
        carrier_phase=phase,
    )


@pytest.fixture(autouse=True)  # noqa: V103 — autouse fixture — pytest instantiates by name
def _clean_emitter():
    field_sound._emitter = None
    field_sound._emitter_failed = False
    yield
    field_sound._emitter = None
    field_sound._emitter_failed = False


def test_env_disable_is_absent(monkeypatch) -> None:
    monkeypatch.setenv("GENESIS_FIELD_SOUND", "0")
    monkeypatch.setattr(field_sound, "_emitter", None)
    monkeypatch.setattr(field_sound, "_emitter_failed", False)
    assert field_sound._get_emitter() is None
    assert field_sound.apply_emission(_sig()) is False


def test_apply_emission_commands_rhythm(monkeypatch) -> None:
    calls = []

    class _Stub:
        def set_rhythm(self, freq, phase, spectrum=None):
            calls.append((freq, phase))

        def emitted_freq(self):
            return 0.0

    monkeypatch.setattr(field_sound, "_get_emitter", lambda: _Stub())
    assert field_sound.apply_emission(_sig(freq=5.5, phase=1.25)) is True
    assert calls == [(5.5, 1.25)]


def test_apply_emission_silences_when_carrier_off(monkeypatch) -> None:
    calls = []

    class _Stub:
        def set_rhythm(self, freq, phase, spectrum=None):
            calls.append((freq, phase))

    monkeypatch.setattr(field_sound, "_get_emitter", lambda: _Stub())
    assert field_sound.apply_emission(_sig(samples_ok=False)) is True
    assert field_sound.apply_emission(_sig(freq=0.0, phase=None)) is True
    assert calls == [(0.0, None), (0.0, None)]


def test_apply_emission_rejects_nonfinite(monkeypatch) -> None:
    calls = []

    class _Stub:
        def set_rhythm(self, freq, phase, spectrum=None):
            calls.append((freq, phase))

    monkeypatch.setattr(field_sound, "_get_emitter", lambda: _Stub())
    assert field_sound.apply_emission(_sig(freq=math.nan, phase=math.inf)) is True
    assert calls == [(0.0, None)]


def _bare_emitter() -> field_sound._FieldSound:
    """A _FieldSound without the PortAudio stream — hardware-free."""
    em = field_sound._FieldSound.__new__(field_sound._FieldSound)
    em._np = np
    em._freq = 0.0
    em._phase0 = None
    em._last_rhythm = 0.0
    em._env_phase = 0.0
    em._env_level = 0.0
    em._last_cb = 0.0
    em._blocks = 0
    em._carrier_step = 2.0 * math.pi * field_sound.EMIT_CARRIER_HZ / field_sound._SAMPLE_RATE
    em._carrier_phase = 0.0
    em._band_target = np.zeros(10, dtype=np.float64)
    em._band_level = np.zeros(10, dtype=np.float64)
    em._tone_phase = np.zeros(10, dtype=np.float64)
    em._tone_steps = np.array(
        [2.0 * math.pi * f / field_sound._SAMPLE_RATE for f in field_sound._BAND_TONES_HZ]
    )
    return em


def test_callback_emits_modulated_tone() -> None:
    em = _bare_emitter()
    em.set_rhythm(5.5, 0.0)
    out = np.zeros((field_sound._BLOCK, 1), dtype=np.float32)
    # Several blocks: env attack (τ=50 ms) plus carrier cycles.
    for _ in range(20):
        em._on_block(out, field_sound._BLOCK, None, None)
    assert em._env_level > 0.3
    assert np.abs(out[:, 0]).max() > 0.001
    # The tone is at EMIT_CARRIER_HZ: a Goertzel at 800 Hz should
    # dominate the output spectrum.
    x = out[:, 0].astype(np.float64)
    n = np.arange(len(x))
    z = np.sum(
        x * np.exp(-2j * math.pi * field_sound.EMIT_CARRIER_HZ * n / field_sound._SAMPLE_RATE)
    )
    z_detune = np.sum(x * np.exp(-2j * math.pi * 400.0 * n / field_sound._SAMPLE_RATE))
    assert abs(z) > 4.0 * abs(z_detune)


def test_stale_rhythm_fades_to_silence() -> None:
    em = _bare_emitter()
    em.set_rhythm(5.5, 0.0)
    out = np.zeros((field_sound._BLOCK, 1), dtype=np.float32)
    for _ in range(10):
        em._on_block(out, field_sound._BLOCK, None, None)
    assert em._env_level > 0.2
    # Starve the rhythm source — the release τ is 0.4 s.
    em._last_rhythm = time.monotonic() - field_sound._RHYTHM_STALE_S - 1.0
    for _ in range(200):
        em._on_block(out, field_sound._BLOCK, None, None)
    assert em._env_level < 0.01


def test_set_rhythm_phase_pulls() -> None:
    em = _bare_emitter()
    em._last_cb = time.monotonic()
    em._freq = 5.0
    em._env_phase = 0.0
    em.set_rhythm(5.0, math.pi)
    # pull 0.5 toward π from 0 → ≈ π/2
    assert em._env_phase == pytest.approx(math.pi / 2, abs=0.05)
    assert em._phase0 == pytest.approx(math.pi)


def test_apply_emission_passes_spectrum(monkeypatch) -> None:
    calls = []

    class _Stub:
        def set_rhythm(self, freq, phase, spectrum=None):
            calls.append(spectrum)

        def emitted_freq(self):
            return 0.0

    monkeypatch.setattr(field_sound, "_get_emitter", lambda: _Stub())
    spectrum = [0.1] * 10
    field_sound.apply_emission(_sig(), spectrum)
    assert calls == [spectrum]
    field_sound.apply_emission(_sig())
    assert calls[-1] is None


def _goertzel(x: np.ndarray, hz: float) -> complex:
    n = np.arange(len(x), dtype=np.float64)
    return np.sum(x * np.exp(-2j * math.pi * hz * n / field_sound._SAMPLE_RATE))


def _run_blocks(em, count: int) -> np.ndarray:
    """Run the callback, returning the concatenated output."""
    xs = []
    out = np.zeros((field_sound._BLOCK, 1), dtype=np.float32)
    for _ in range(count):
        em._on_block(out, field_sound._BLOCK, None, None)
        xs.append(out[:, 0].copy())
    return np.concatenate(xs)


def test_callback_sounds_spectrum_as_band_tones() -> None:
    """A commanded spectrum ⇒ ten partials at _BAND_TONES_HZ whose
    Goertzel amplitudes recover the band powers."""
    em = _bare_emitter()
    spectrum = [0.0] * 10
    spectrum[1] = 0.8  # delta
    spectrum[9] = 0.4  # epsilon
    em.set_rhythm(5.5, 0.0, spectrum=spectrum)
    x = _run_blocks(em, 40)[-16000:].astype(np.float64)  # last 1 s
    amps = np.array([abs(_goertzel(x, f)) for f in field_sound._BAND_TONES_HZ])
    # delta and epsilon dominate; every other band stays near zero.
    assert amps[1] > 5.0 * np.median(np.delete(amps, [1, 9]))
    assert amps[9] == pytest.approx(amps[1] / 2.0, rel=0.2)
    assert em.emitted_spectrum() is not None


def test_no_spectrum_commanded_no_partials() -> None:
    em = _bare_emitter()
    em.set_rhythm(5.5, 0.0)  # rhythm only
    x = _run_blocks(em, 40)[-16000:].astype(np.float64)
    # The AM carrier's spectral splatter (its phase resets each
    # block) sets the floor — band tones must stay far below what a
    # full-scale band partial would produce: _BAND_LEVEL·N/2.
    full_scale = field_sound._BAND_LEVEL * len(x) / 2.0
    for f in field_sound._BAND_TONES_HZ:
        assert abs(_goertzel(x, f)) < 0.15 * full_scale
    assert em.emitted_spectrum() is None


def test_emission_is_one_harmonic_chord() -> None:
    """Carrier and band partials are all integer harmonics of 80 Hz —
    the whole emission stays mutually phase-locked by construction."""
    fundamental = 80.0
    assert field_sound.EMIT_CARRIER_HZ / fundamental == pytest.approx(10.0)
    for i, f in enumerate(field_sound._BAND_TONES_HZ):
        assert f / fundamental == pytest.approx(11.0 + i)


def test_stale_rhythm_silences_bands_too() -> None:
    em = _bare_emitter()
    em.set_rhythm(5.5, 0.0, spectrum=[0.9] * 10)
    _run_blocks(em, 40)
    assert em.emitted_spectrum() is not None
    em._last_rhythm = time.monotonic() - field_sound._RHYTHM_STALE_S - 1.0
    _run_blocks(em, 200)
    assert em.emitted_spectrum() is None


def test_signature_absent_without_callbacks() -> None:
    em = _bare_emitter()
    assert em.signature() is None
    em._blocks = 1
    em._last_cb = time.monotonic() - 2.0  # dead stream
    assert em.signature() is None
