"""Auditory frontend tests — the afferent bus contract.

``EarDsp`` is pure numpy and fully offline: these tests feed it real
signals and check the efferent suppressor's actual claim — steady
noise is suppressed, speech-modulated structure survives. The bus
API (subscribe/unsubscribe/latest) is tested without a device.
"""

import numpy as np
import pytest
from temporal_lobe.auditory_frontend import EarDsp, EarFrame
from temporal_lobe.cochlea import FRAME, FS, HOP


def _run_dsp(sig: np.ndarray, denoise: bool = True) -> tuple[list[EarFrame], EarDsp]:
    """Feed a waveform through EarDsp in capture-sized blocks."""
    dsp = EarDsp(denoise=denoise)
    frames: list[EarFrame] = []
    pos = 0
    seq = 0
    while pos + FRAME <= len(sig):
        block = sig[pos : pos + FRAME].astype(np.float32)
        pos += FRAME
        for pcm, raw, cf in dsp.process_block(block):
            seq += 1
            frames.append(EarFrame(seq=seq, timestamp=0.0, pcm=pcm, raw=raw, cochlea=cf))
    return frames, dsp


class TestEarDsp:
    def test_produces_hop_rate_frames(self) -> None:
        t = np.arange(2 * FS) / FS
        sig = 0.05 * np.sin(2 * np.pi * 440 * t)
        frames, _ = _run_dsp(sig)
        # 2 s @ 16 kHz, 512-sample blocks → 4 hops per block.
        assert len(frames) == pytest.approx(2 * FS / HOP, rel=0.05)
        assert all(f.pcm.shape == (HOP,) for f in frames)

    def test_cochlea_sees_place_coded_channels(self) -> None:
        t = np.arange(2 * FS) / FS
        sig = 0.1 * np.sin(2 * np.pi * 2000 * t)
        frames, _ = _run_dsp(sig)
        peak = int(np.argmax(frames[0].cochlea.envelopes))
        assert frames[0].cochlea.envelopes[peak] > 0

    def test_efferent_suppresses_steady_noise(self) -> None:
        """After adaptation, a steady noise floor's pcm energy drops
        well below raw — the suppressor learned it as noise."""
        rng = np.random.default_rng(0)
        noise = 0.02 * rng.standard_normal(6 * FS)
        frames, _ = _run_dsp(noise.astype(np.float32))
        tail = frames[-int(2 * FS / HOP) :]
        raw_e = float(np.mean([np.mean(f.raw**2) for f in tail]))
        pcm_e = float(np.mean([np.mean(f.pcm**2) for f in tail]))
        assert pcm_e < raw_e * 0.5

    def test_efferent_preserves_onset(self) -> None:
        """A loud transient after adapted noise must not be erased —
        the noise estimator never learned it."""
        rng = np.random.default_rng(1)
        noise = 0.004 * rng.standard_normal(3 * FS)
        t = np.arange(FS) / FS
        burst = 0.3 * np.sin(2 * np.pi * 1000 * t)
        sig = np.concatenate([noise, burst]).astype(np.float32)
        frames, _ = _run_dsp(sig)
        burst_frames = frames[-int(0.8 * FS / HOP) :]
        pcm_e = float(np.mean([np.mean(f.pcm**2) for f in burst_frames]))
        raw_e = float(np.mean([np.mean(f.raw**2) for f in burst_frames]))
        # Suppression may cost some level but must not annihilate.
        assert pcm_e > raw_e * 0.05

    def test_denoise_off_passes_raw(self) -> None:
        rng = np.random.default_rng(2)
        sig = 0.01 * rng.standard_normal(2 * FS).astype(np.float32)
        frames, _ = _run_dsp(sig, denoise=False)
        for f in frames[:20]:
            np.testing.assert_allclose(f.pcm, f.raw, atol=1e-6)


class TestBusAPI:
    def test_subscribe_unsubscribe_latest(self) -> None:
        from temporal_lobe import auditory_frontend as af

        fe = af.AudioFrontEnd.__new__(af.AudioFrontEnd)
        # Minimal state for the bus methods.
        import threading
        from collections import deque

        fe._subscribers = []
        fe._subs_lock = threading.Lock()
        fe._history = deque(maxlen=10)
        fe._running = False
        fe._dropped = 0

        q = fe.subscribe(maxsize=4)
        assert fe.subscribe is not None
        frame = EarFrame(
            seq=1,
            timestamp=0.0,
            pcm=np.zeros(HOP, np.float32),
            raw=np.zeros(HOP, np.float32),
            cochlea=None,
        )
        fe._history.append(frame)
        fe._fanout(frame)
        assert q.get_nowait() is frame
        fe.unsubscribe(q)
        fe._fanout(frame)
        assert q.empty()
        assert fe.latest() is frame

    def test_env_disable(self, monkeypatch) -> None:
        from temporal_lobe import auditory_frontend as af

        monkeypatch.setenv("GENESIS_AUDIO_FRONTEND", "0")
        assert af.get_audio_frontend() is None
