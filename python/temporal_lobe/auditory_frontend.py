"""Auditory frontend — the afferent bus. Nerve, not cortex.

One microphone stream, one DSP thread, many listeners. This module
is the *auditory nerve* in Genesis's anatomy: it owns the capture
device, runs the shared spectrum once per hop, feeds the
:class:`~temporal_lobe.cochlea.Cochlea`, applies the efferent
suppression stage, and fans the result out to subscribers. Like the
optic nerve documented in ``occipital_lobe``, the nerve itself is
non-cortical — it relays, it does not perceive.

════════════════════════════════════════════════════════════════════════
WHAT ONE SPECTRUM SERVES
════════════════════════════════════════════════════════════════════════

Each 8 ms hop computes a single 512-point rfft of the windowed frame.
That one spectrum feeds three consumers of the same physics:

- **Afferent** — ``|X|²`` → the cochlea's gammatone weights → the
  cochleogram (envelopes, drives, modulation indices, deviance).
- **Efferent** — the complex spectrum × a suppression gain mask →
  ISTFT → the clean waveform Vosk consumes. This is the computational
  analog of the olivocochlear efferent bundle: the brainstem turning
  the cochlea down in noise. The noise profile is learned per bin
  only on frames the cochlea judges non-speech, so speech never
  trains the suppressor to erase itself.
- **Telemetry** — frame counts, drops, DSP cost — reported honestly;
  a dead stream is an absent channel, never a healthy zero.

════════════════════════════════════════════════════════════════════════
THE BUS
════════════════════════════════════════════════════════════════════════

``subscribe()`` returns a bounded queue of :class:`EarFrame`. Every
subscriber sees every hop; a slow consumer loses its *oldest* frames,
never blocks the DSP thread — real-time audio may not wait on
cognition. ``GENESIS_AUDIO_FRONTEND=0`` disables the whole organ;
``GENESIS_AUDIO_DENOISE=0`` passes the raw hop through as the "clean"
waveform (the efferent stage bypassed, cochleogram unaffected).
"""

from __future__ import annotations

import os
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from temporal_lobe.cochlea import FRAME, FS, HOP, Cochlea, CochleaFrame

from genesis_client.threads import call_on_named_thread, named_thread

__all__ = [
    "AudioFrontEnd",
    "EarDsp",
    "EarFrame",
    "close_audio_frontend",
    "get_audio_frontend",
]

# ─── Efferent suppression (MOC analog) ─────────────────────────────
# Spectral-subtraction gain: G = clip(1 − β·√noise/|X|, floor, 1).
# β > 1 oversubtracts (musical-noise trade for cleanliness); the floor
# keeps bins from being fully zeroed, which would feed Vosk digital
# silence where a whisper should be.
_EFF_BETA = 1.6
_EFF_FLOOR = 0.06
_EFF_NOISE_UP = 0.002  # upward drift per hop → τ ≈ 4 s; speech can't train it
_EFF_GAIN_SMOOTH = 0.5  # per-hop gain EMA — kills musical noise


@dataclass(slots=True)
class EarFrame:
    """One 8 ms hop as the nerve delivers it.

    ``pcm`` is the efferent-suppressed waveform (what a "speech
    prosthesis" like Vosk consumes); ``raw`` is the same hop
    unsuppressed. ``cochlea`` is the afferent report — None only if
    the cochlea itself is absent, which it never is while the bus
    runs. ``muted`` marks hops captured while the system's own voice
    is speaking — consumers decide whether to honor it.
    """

    seq: int
    timestamp: float
    pcm: np.ndarray  # (HOP,) float32 — suppressed
    raw: np.ndarray  # (HOP,) float32 — unsuppressed
    cochlea: CochleaFrame
    muted: bool = False


class EarDsp:
    """The shared spectrum → cochleogram + suppressed waveform.

    Pure numpy — no device, no threads. ``process_block`` consumes one
    512-sample capture block and yields four :class:`EarFrame`-shaped
    hop tuples. Testable offline: feed it any signal.
    """

    def __init__(self, denoise: bool = True) -> None:
        self._cochlea = Cochlea()
        self._denoise = denoise
        self._win = np.hanning(FRAME).astype(np.float64)
        self._win2 = self._win * self._win
        # Input framing: last FRAME−HOP samples + each new HOP.
        self._tail = np.zeros(FRAME - HOP, dtype=np.float64)
        # ISTFT overlap-add state. acc[j] accumulates windowed
        # synthesis for output position (emit_base + j); every hop the
        # oldest HOP samples are complete (all four overlapping
        # frames have contributed) and are emitted.
        self._acc = np.zeros(FRAME, dtype=np.float64)
        self._accn = np.zeros(FRAME, dtype=np.float64)
        self._noise_pow: np.ndarray | None = None
        self._pow_smooth: np.ndarray | None = None
        self._gain = np.ones(FRAME // 2 + 1, dtype=np.float64)
        self._hop_index = 0

    @property
    def cochlea(self) -> Cochlea:
        return self._cochlea

    def process_block(self, block: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, CochleaFrame]]:
        """One 512-sample block → four hops of (pcm, raw, cochlea)."""
        block = np.asarray(block, dtype=np.float64).reshape(-1)
        out: list[tuple[np.ndarray, np.ndarray, CochleaFrame]] = []
        for h in range(block.size // HOP):
            chunk = block[h * HOP : (h + 1) * HOP]
            if chunk.size < HOP:
                break
            frame_in = np.concatenate([self._tail, chunk])
            self._tail = frame_in[HOP:].copy()
            raw_hop = chunk.astype(np.float32)
            X = np.fft.rfft(frame_in * self._win)
            power = np.abs(X) ** 2
            if self._pow_smooth is None:
                self._pow_smooth = power.copy()
            else:
                self._pow_smooth += 0.35 * (power - self._pow_smooth)
            cf = self._cochlea.process(power)
            pcm = self._synthesize(X, cf) if self._denoise else raw_hop
            out.append((pcm, raw_hop, cf))
            self._hop_index += 1
        return out

    def _synthesize(self, X: np.ndarray, cf: CochleaFrame) -> np.ndarray:
        """Efferent suppression → ISTFT → the HOP output samples."""
        mag = np.sqrt(self._pow_smooth + 1e-20)
        ps = self._pow_smooth
        if self._noise_pow is None:
            self._noise_pow = ps.copy()
        # Minimum-statistics noise estimation (Martin 2002 — the
        # standard in speech enhancement): each bin's floor tracks
        # the *minimum* of its smoothed power — instant downward,
        # glacial upward. Speech is intermittent, so its bins never
        # become the minimum and are never learned as noise; steady
        # machinery *is* the minimum and is absorbed within seconds.
        # No gating required — the estimator cannot be trained on the
        # signal it exists to protect.
        below = ps < self._noise_pow
        self._noise_pow[below] = ps[below]
        self._noise_pow[~below] += _EFF_NOISE_UP * (ps[~below] - self._noise_pow[~below])
        # The gain is computed on the *smoothed* spectrum, not the
        # instantaneous periodogram: a stationary noise bin's power
        # fluctuates wildly frame to frame, and per-frame gains let
        # exactly those fluctuations through as residue. Smoothed,
        # a steady noise bin sits at its learned floor and is
        # suppressed ~uniformly; a sound that persists past the
        # smoother's time constant lifts its own bins back to ~unity.
        g = 1.0 - _EFF_BETA * np.sqrt(self._noise_pow + 1e-20) / mag
        g = np.clip(g, _EFF_FLOOR, 1.0)
        self._gain += _EFF_GAIN_SMOOTH * (g - self._gain)
        y = np.fft.irfft(X * self._gain, n=FRAME) * self._win

        # Overlap-add: y covers the same absolute span as the analysis
        # window; acc[0:HOP] is now complete and is emitted.
        self._acc += y
        self._accn += self._win2
        emitted = self._acc[:HOP] / np.maximum(self._accn[:HOP], 1e-12)
        self._acc[:-HOP] = self._acc[HOP:]
        self._acc[-HOP:] = 0.0
        self._accn[:-HOP] = self._accn[HOP:]
        self._accn[-HOP:] = 0.0
        return emitted.astype(np.float32)


class AudioFrontEnd:
    """The live ear: capture stream + DSP thread + subscriber bus.

    ``GENESIS_AUDIO_FRONTEND=0`` makes :func:`get_audio_frontend`
    return None — the whole organ absent, which every consumer already
    treats as an absent channel, never a crash.
    """

    _BLOCK = FRAME  # capture block = one analysis frame's worth
    _RAW_QUEUE = 120  # ~3.8 s of blocks; oldest dropped on overflow

    def __init__(self, denoise: bool | None = None) -> None:
        if denoise is None:
            denoise = os.environ.get("GENESIS_AUDIO_DENOISE", "1") != "0"
        self._dsp = EarDsp(denoise=denoise)
        self._running = False
        self._stream: Any = None
        self._raw_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=self._RAW_QUEUE)
        self._subscribers: list[queue.Queue[EarFrame]] = []
        self._subs_lock = threading.Lock()
        self._history: deque[EarFrame] = deque(maxlen=500)  # ~4 s @125 fps
        self._mute_hooks: list[Callable[[], bool]] = []
        self._seq = 0
        self._frames_in = 0
        self._frames_out = 0
        self._dropped = 0
        self._dsp_ms = 0.0

    # ── lifecycle ──────────────────────────────────────────────────

    def start(self) -> bool:
        """Open the capture stream and start the DSP thread."""
        if self._running:
            return True
        try:
            import sounddevice as sd
        except (ImportError, OSError):
            return False

        def _open() -> Any:
            s = sd.InputStream(
                samplerate=FS,
                channels=1,
                blocksize=self._BLOCK,
                dtype="float32",
                callback=self._on_block,
            )
            s.start()
            return s

        try:
            # Open AND start on the io-named thread: the PortAudio
            # callback worker inherits the comm of whichever thread
            # runs first for the backend, and keeps it for life.
            self._stream = call_on_named_thread("auditory-io", _open, comm="g-aud-io")
        except Exception:  # noqa: BLE001 — any PortAudio/open failure means no ear
            return False

        self._running = True
        self._dsp_thread = named_thread("cochlea-dsp", self._dsp_loop, comm="g-cochlea")
        self._dsp_thread.start()
        return True

    def close(self) -> None:
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001 — teardown must not raise
                pass
            self._stream = None

    @property
    def running(self) -> bool:
        return self._running and self._dsp_thread.is_alive()

    @property
    def dsp(self) -> EarDsp:
        return self._dsp

    # ── capture callback (PortAudio thread — must not block) ──────

    def _on_block(self, indata: Any, frames: int, time_info: Any, status: Any) -> None:
        if frames <= 0:
            return
        _adc = getattr(time_info, "input_buffer_adc_time", None)
        _now = getattr(time_info, "current_time", None)
        if _adc is not None and _now is not None and _now - _adc > 0.25:
            import logging

            logging.getLogger(__name__).debug("mic capture latency %.0f ms", (_now - _adc) * 1000.0)
        block = np.asarray(indata[:, 0], dtype=np.float32).copy()
        self._frames_in += 1
        try:
            self._raw_q.put_nowait(block)
        except queue.Full:
            # DSP starved — drop the OLDEST block so subscribers get
            # the freshest scene, not a growing lag.
            try:
                self._raw_q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._raw_q.put_nowait(block)
            except queue.Full:
                pass
            self._dropped += 1

    # ── DSP thread ─────────────────────────────────────────────────

    def _dsp_loop(self) -> None:
        while self._running:
            try:
                block = self._raw_q.get(timeout=0.5)
            except queue.Empty:
                continue
            t0 = time.perf_counter()
            muted = any(hook() for hook in self._mute_hooks)
            for pcm, raw, cf in self._dsp.process_block(block):
                self._seq += 1
                frame = EarFrame(
                    seq=self._seq,
                    timestamp=time.time(),
                    pcm=pcm,
                    raw=raw,
                    cochlea=cf,
                    muted=muted,
                )
                self._history.append(frame)
                self._frames_out += 1
                self._fanout(frame)
            dt = (time.perf_counter() - t0) * 1000.0
            self._dsp_ms += 0.1 * (dt - self._dsp_ms)

    def _fanout(self, frame: EarFrame) -> None:
        with self._subs_lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(frame)
            except queue.Full:
                try:
                    q.get_nowait()  # drop oldest — freshest wins
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(frame)
                except queue.Full:
                    self._dropped += 1

    # ── subscriber API ─────────────────────────────────────────────

    def subscribe(self, maxsize: int = 160) -> queue.Queue[EarFrame]:
        """Register for every hop. Bounded; oldest dropped on overflow."""
        q: queue.Queue[EarFrame] = queue.Queue(maxsize=maxsize)
        with self._subs_lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[EarFrame]) -> None:
        with self._subs_lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def latest(self) -> EarFrame | None:
        return self._history[-1] if self._history else None

    def add_mute_hook(self, hook: Callable[[], bool]) -> None:
        """Register a 'she is speaking' probe; muted hops are flagged."""
        self._mute_hooks.append(hook)

    @property
    def telemetry(self) -> dict[str, float]:
        return {
            "frames_in": float(self._frames_in),
            "frames_out": float(self._frames_out),
            "dropped": float(self._dropped),
            "dsp_ms": self._dsp_ms,
        }


# ─── Singleton ──────────────────────────────────────────────────────
_frontend: AudioFrontEnd | None = None
_frontend_failed = False
_frontend_lock = threading.Lock()


def get_audio_frontend() -> AudioFrontEnd | None:
    """The shared ear, lazily opened. One failure ⇒ absent forever.

    ``GENESIS_AUDIO_FRONTEND=0`` disables the organ outright — every
    consumer treats None as an absent channel, never an error.
    """
    global _frontend, _frontend_failed
    if os.environ.get("GENESIS_AUDIO_FRONTEND", "1") == "0":
        return None
    if _frontend_failed:
        return None
    with _frontend_lock:
        if _frontend is not None:
            return _frontend if _frontend.running else None
        fe = AudioFrontEnd()
        if not fe.start():
            _frontend_failed = True
            return None
        _frontend = fe
        return _frontend


def close_audio_frontend() -> None:
    """Shut the organ down (tests, shutdown paths)."""
    global _frontend, _frontend_failed
    with _frontend_lock:
        if _frontend is not None:
            _frontend.close()
        _frontend = None
        _frontend_failed = False
