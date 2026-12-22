"""Cochlea tests — the auditory periphery's contract.

The claims under test:

- place coding: a tone lands on the channel tuned nearest its
  frequency, not spread uniformly;
- adaptation: a sustained level change produces drive that decays
  toward zero — the ear hears change, not level;
- deviance: an onset after adapted silence fires the MMN analog,
  with refractory;
- modulation: syllabic-rate (theta) envelope modulation is
  reported above the learned baseline while steady tones are not;
- speech hint: modulated harmonic structure reads as speech;
  diffuse steady noise does not.
"""

import numpy as np
import pytest
from temporal_lobe.cochlea import (
    FS,
    FRAME,
    HOP,
    N_CHANNELS,
    Cochlea,
    channel_freqs,
    channel_index_for,
)


def _power(sig: np.ndarray) -> np.ndarray:
    """Windowed rfft power — what EarDsp hands Cochlea.process."""
    return np.abs(np.fft.rfft(sig * np.hanning(FRAME))) ** 2


def _feed(c: Cochlea, sig: np.ndarray, hop: int = HOP):
    """Feed a signal through process() at hop rate; return frames."""
    frames = []
    pos = 0
    while pos + FRAME <= len(sig):
        frames.append(c.process(_power(sig[pos : pos + FRAME])))
        pos += hop
    return frames


def _noise(c: Cochlea, amp: float, seconds: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    _feed(c, (amp * rng.standard_normal(int(seconds * FS))).astype(np.float32))


class TestPlaceCoding:
    def test_tone_lands_on_nearest_channel(self) -> None:
        c = Cochlea()
        t = np.arange(FRAME) / FS
        frames = _feed(c, 0.1 * np.sin(2 * np.pi * 1000 * t))
        # First frame: floor == envelope, so drives are zero — read
        # envelopes, which are the un-adapted channel levels.
        peak = int(np.argmax(frames[0].envelopes))
        assert c.freqs[peak] == pytest.approx(1000, rel=0.15)

    def test_different_tones_different_channels(self) -> None:
        peaks = []
        for f0 in (300.0, 2000.0, 5000.0):
            c = Cochlea()
            t = np.arange(FRAME) / FS
            frames = _feed(c, 0.1 * np.sin(2 * np.pi * f0 * t))
            peaks.append(int(np.argmax(frames[0].envelopes)))
        assert len(set(peaks)) == 3

    def test_channel_freqs_span_speech_band(self) -> None:
        f = channel_freqs()
        assert len(f) == N_CHANNELS
        assert f[0] <= 100 and f[-1] >= 7000
        assert np.all(np.diff(f) > 0)  # ascending, apex → base

    def test_channel_index_for_nearest(self) -> None:
        c = Cochlea()
        assert channel_index_for(2000.0, c.freqs) == int(
            np.argmin(np.abs(c.freqs - 2000.0))
        )


class TestAdaptation:
    def test_step_response_decays_to_floor(self) -> None:
        """A sustained level step produces drive that decays away."""
        c = Cochlea()
        _noise(c, 0.004, 1.5, seed=0)  # quiet room, floor settles
        rng = np.random.default_rng(1)
        loud = 0.04 * rng.standard_normal(int(3 * FS))
        frames = _feed(c, loud.astype(np.float32))
        sums = np.array([f.drives.sum() for f in frames])
        early = sums[:60].max()  # ~0.5 s after the step
        late = sums[-60:].mean()
        assert early > 0
        assert late < early * 0.3

    def test_steady_state_reports_no_drive(self) -> None:
        """Long steady noise → all channels adapted → drives ~0."""
        c = Cochlea()
        _noise(c, 0.02, 5.0, seed=2)
        # One more frame after full adaptation.
        rng = np.random.default_rng(3)
        f = c.process(_power((0.02 * rng.standard_normal(FRAME)).astype(np.float32)))
        assert f.drives.sum() < f.envelopes.sum() * 0.05

    def test_onset_after_silence_is_deviant(self) -> None:
        c = Cochlea()
        _noise(c, 0.004, 2.0, seed=4)
        t = np.arange(FS) / FS
        burst = 0.2 * np.sign(np.sin(2 * np.pi * 5 * t)) * np.sin(2 * np.pi * 1500 * t)
        frames = _feed(c, burst.astype(np.float32))
        devs = [f for f in frames if f.deviance > 0]
        assert devs, "expected at least one deviance event on burst onset"
        assert devs[0].deviance_freq > 0

    def test_deviance_has_refractory(self) -> None:
        c = Cochlea()
        _noise(c, 0.004, 2.0, seed=5)
        t = np.arange(2 * FS) / FS
        am = 0.15 * (0.5 + 0.5 * np.sin(2 * np.pi * 5 * t)) * np.sin(2 * np.pi * 1000 * t)
        frames = _feed(c, am.astype(np.float32))
        dev_frames = [i for i, f in enumerate(frames) if f.deviance > 0]
        if len(dev_frames) > 1:
            assert np.diff(dev_frames).min() >= 20  # ~160 ms scale


class TestModulation:
    def test_syllabic_rate_modulation_reported(self) -> None:
        c = Cochlea()
        _noise(c, 0.004, 1.5, seed=6)
        t = np.arange(2 * FS) / FS
        am = 0.12 * (0.5 + 0.5 * np.sin(2 * np.pi * 5 * t)) * np.sin(2 * np.pi * 1000 * t)
        frames = _feed(c, am.astype(np.float32))
        # Baseline is still converging on the new level — the index
        # peaks shortly after onset, not at steady state.
        assert max(f.modulation["theta"] for f in frames) > 1.5

    def test_steady_tone_has_low_modulation(self) -> None:
        c = Cochlea()
        _noise(c, 0.004, 1.5, seed=7)
        t = np.arange(2 * FS) / FS
        tone = 0.12 * np.sin(2 * np.pi * 1000 * t)
        frames = _feed(c, tone.astype(np.float32))
        # After the onset transient settles, nothing modulates.
        tail = frames[-40:]
        assert max(m for f in tail for m in f.modulation.values()) < 1.6


class TestSpeechHint:
    def test_modulated_structure_reads_as_speech(self) -> None:
        c = Cochlea()
        _noise(c, 0.004, 1.5, seed=8)
        t = np.arange(2 * FS) / FS
        sig = sum(
            np.sin(2 * np.pi * f0 * t) / i for i, f0 in enumerate((200, 400, 800, 1600), 1)
        )
        sig = 0.1 * (0.5 + 0.5 * np.sin(2 * np.pi * 5 * t)) * sig
        frames = _feed(c, sig.astype(np.float32))
        assert max(f.speech_hint for f in frames) > 0.3

    def test_diffuse_noise_is_not_speech(self) -> None:
        c = Cochlea()
        _noise(c, 0.02, 5.0, seed=9)
        f = c.process(
            _power((0.02 * np.random.default_rng(10).standard_normal(FRAME)).astype(np.float32))
        )
        assert f.speech_hint < 0.3
