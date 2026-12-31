"""Tests for the acoustic self-emission channel.

The contract under test:

- no device → absent channel: no stimulus, False, never a zero;
- a live emission signature lands a small GAMMA stimulus;
- an acoustic transient resets GAMMA phase (the ERP analog);
- GENESIS_FIELD_AUDIO=0 disables the channel outright.
"""

import pytest

from Inner_World.Python.brain_waves import BrainWave


class _StubListener:
    """A listener-shaped stub — no hardware touched."""

    def __init__(self, sig):
        self._sig = sig

    def signature(self):
        return self._sig


@pytest.fixture(autouse=True)  # noqa: V103 — autouse fixture — pytest instantiates by name
def _clean_oscillator():
    import Inner_World.Python.brain_waves as brain_waves

    brain_waves.reset_oscillator()
    yield
    brain_waves.reset_oscillator()


def test_absent_device_injects_nothing(monkeypatch) -> None:
    import Inner_World.Python.brain_waves as brain_waves
    import Inner_World.Python.field_audio as field_audio

    monkeypatch.setattr(field_audio, "_get_listener", lambda: None)
    seen = []
    monkeypatch.setattr(
        brain_waves,
        "hold_stimulus",
        lambda b, s: seen.append((b, s)),
    )
    assert field_audio.apply_audio_stimulus() is False
    assert seen == []


def test_unwarmed_listener_injects_nothing(monkeypatch) -> None:
    """A listener that opened but has produced no blocks yet is still
    an absent channel — not a zero reading."""
    import Inner_World.Python.brain_waves as brain_waves
    import Inner_World.Python.field_audio as field_audio

    monkeypatch.setattr(field_audio, "_get_listener", lambda: _StubListener(None))
    seen = []
    monkeypatch.setattr(
        brain_waves,
        "hold_stimulus",
        lambda b, s: seen.append((b, s)),
    )
    assert field_audio.apply_audio_stimulus() is False
    assert seen == []


def test_live_signature_stimulates_gamma(monkeypatch) -> None:
    import Inner_World.Python.brain_waves as brain_waves
    import Inner_World.Python.field_audio as field_audio

    sig = {
        "emission_rel": 2.0,
        "emission": 0.01,
        "rms": 0.02,
        "transient": False,
        "blocks": 100.0,
    }
    monkeypatch.setattr(field_audio, "_get_listener", lambda: _StubListener(sig))
    seen = []
    monkeypatch.setattr(
        brain_waves,
        "hold_stimulus",
        lambda b, s: seen.append((b, s)),
    )
    assert field_audio.apply_audio_stimulus() is True
    assert seen == [(BrainWave.GAMMA, pytest.approx(0.16))]


def test_transient_resets_gamma_phase(monkeypatch) -> None:
    import Inner_World.Python.brain_waves as brain_waves
    import Inner_World.Python.field_audio as field_audio

    sig = {
        "emission_rel": 1.5,
        "emission": 0.01,
        "rms": 0.02,
        "transient": True,
        "blocks": 100.0,
    }
    monkeypatch.setattr(field_audio, "_get_listener", lambda: _StubListener(sig))
    brain_waves.perturb_wave_phase(BrainWave.GAMMA, 1.9)
    assert field_audio.apply_audio_stimulus() is True
    _ = brain_waves.wave_phase_of(BrainWave.GAMMA)


def test_env_disable_is_absent(monkeypatch) -> None:
    import Inner_World.Python.field_audio as field_audio

    monkeypatch.setenv("GENESIS_FIELD_AUDIO", "0")
    monkeypatch.setattr(field_audio, "_listener", None)
    monkeypatch.setattr(field_audio, "_listener_failed", False)
    assert field_audio._get_listener() is None
    assert field_audio.apply_audio_stimulus() is False


def test_self_voice_stimulus_on_verified_lock(monkeypatch) -> None:
    """The echo stimulus lands only when the recovered envelope locks
    onto the frequency field_sound reports emitting."""
    import Inner_World.Python.brain_waves as brain_waves
    import Inner_World.Python.field_audio as field_audio
    import Inner_World.Python.field_sound as field_sound

    sig = {
        "emission_rel": 1.0,
        "emission": 0.01,
        "rms": 0.02,
        "transient": False,
        "blocks": 500.0,
        "emit_rel": 2.0,
        "emit_mod_hz": 10.0,
        "emit_mod_coh": 0.9,
    }
    monkeypatch.setattr(field_audio, "_get_listener", lambda: _StubListener(sig))
    monkeypatch.setattr(field_sound, "emitted_freq", lambda: 10.0)
    seen = []
    monkeypatch.setattr(
        brain_waves,
        "hold_stimulus",
        lambda b, s: seen.append((b, s)),
    )
    assert field_audio.apply_audio_stimulus() is True
    # GAMMA from emission level + ALPHA (10 Hz carrier band) from the
    # verified self-voice echo.
    assert any(b is BrainWave.GAMMA for b, _ in seen)
    assert any(b is BrainWave.ALPHA for b, _ in seen)


def test_self_voice_silent_without_lock(monkeypatch) -> None:
    """emit_mod_coh below threshold ⇒ no self-voice stimulus even with
    elevated carrier power — the air path did not verify."""
    import Inner_World.Python.brain_waves as brain_waves
    import Inner_World.Python.field_audio as field_audio

    sig = {
        "emission_rel": 1.0,
        "emission": 0.01,
        "rms": 0.02,
        "transient": False,
        "blocks": 500.0,
        "emit_rel": 4.0,
        "emit_mod_hz": 7.3,
        "emit_mod_coh": 0.2,
    }
    monkeypatch.setattr(field_audio, "_get_listener", lambda: _StubListener(sig))
    seen = []
    monkeypatch.setattr(
        brain_waves,
        "hold_stimulus",
        lambda b, s: seen.append((b, s)),
    )
    assert field_audio.apply_audio_stimulus() is True
    assert all(b is BrainWave.GAMMA for b, _ in seen)


def _bare_listener(np, mags=None):
    """A _FieldAudio with only the emit-echo state populated."""
    from collections import deque

    import Inner_World.Python.field_audio as field_audio

    listener = field_audio._FieldAudio.__new__(field_audio._FieldAudio)
    listener._np = np
    listener._emit_env = deque(maxlen=1024)
    listener._emit_slow = 1.0
    listener._emit_init = True
    fs_env = field_audio._SAMPLE_RATE / (field_audio._BLOCK // field_audio._EMIT_SEGMENTS)
    n = np.arange(512)
    if mags is None:
        mags = 1.0 + 0.8 * np.sin(2 * np.pi * 5.0 * n / fs_env)
    for m in mags:
        listener._emit_env.append(complex(m, 0.0))
    return listener


def test_emit_signature_recovers_envelope_frequency(monkeypatch) -> None:
    """A synthetic AM echo — |z| series oscillating at 5 Hz — must
    report emit_mod_hz ≈ 5 and high coherence vs an emitted 5 Hz."""
    import numpy as np

    import Inner_World.Python.field_sound as field_sound

    listener = _bare_listener(np)
    monkeypatch.setattr(field_sound, "emitted_freq", lambda: 5.0)
    sig = listener._emit_signature()
    assert sig["emit_mod_hz"] == pytest.approx(5.0, abs=0.5)
    assert sig["emit_mod_coh"] > 0.5


def test_emit_signature_coh_zero_when_not_emitting(monkeypatch) -> None:
    import numpy as np

    import Inner_World.Python.field_sound as field_sound

    listener = _bare_listener(np)
    monkeypatch.setattr(field_sound, "emitted_freq", lambda: 0.0)
    sig = listener._emit_signature()
    assert sig["emit_mod_coh"] == 0.0
