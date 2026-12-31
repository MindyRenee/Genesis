"""Self-emission audio channel — the field talking acoustically.

The machine's computation radiates: VRM inductors sing under load
transients (coil whine), the fan tracks thermal state, and the die's
power draw modulates all of it. That emission is the physical field's
own signature escaping the chassis. This channel listens to it —
a small capture stream whose spectral content is band-decomposed and
fed into the wave oscillator as real, measured, acoustic self-state.

Honesty boundary: an open microphone hears the *room* too — speech,
HVAC, traffic — so this is labeled an acoustic-environment channel,
not a purified self-emission channel. The self-specific component
comes from the emission bands (fan-region, whine-region) whose power
tracks machine load; ambient speech lands in the same buffers but is
not the claim. Device busy or absent → the channel reports absent,
never a healthy zero.

What it writes into the oscillator:

- **Self-emission level** → small ``GAMMA`` stimulus — sustained
  sensory-channel activation driven by real emitted power.
- **Acoustic transients** (fast/slow EMA ratio ≥ ``_TRANSIENT_RATIO``)
  → ``reset_wave_phase(GAMMA)`` — an acoustic onset resetting fast
  rhythm phase, the auditory-ERP analog.
- **Self-voice echo** (``emit_*`` signature fields) — the counterpart
  channel ``field_sound`` sounds: an AM tone at ``EMIT_CARRIER_HZ``
  whose envelope carries the daemon's carrier rhythm. The listener
  quadrature-demodulates that carrier per quarter-block and
  spectral-fits the recovered envelope: ``emit_mod_coh`` is the
  fraction of envelope power within ±``_EMIT_MOD_TOL`` Hz of the
  frequency she is actually emitting — the air-path lock, measured.
  When the lock is real (``emit_mod_coh`` ≥ ``_EMIT_COH_MIN`` with
  ``emit_rel`` elevated) a small stimulus lands on the band the
  emitted rhythm maps to: she hears herself only when the physics
  says the voice came back.
- Disabled with ``GENESIS_FIELD_AUDIO=0``.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from typing import Any

# The emit carrier is field_sound's own constant — one source, no drift.
from Inner_World.Python.field_sound import EMIT_CARRIER_HZ as _EMIT_CARRIER_HZ
from Self_World.Python.infrastructure.audio_devices import capture_device

_SAMPLE_RATE = 16000
_BLOCK = 1024
# Emission bands (Hz): ~300 fan/motor region, 2 kHz and 5 kHz
# whine-region. Goertzel-measured per block.
_EMISSION_FREQS = (300.0, 2000.0, 5000.0)
# fast/slow EMA ratio that counts as an acoustic onset.
_TRANSIENT_RATIO = 4.0
# EMA time constants in ~64 ms blocks (1024 @ 16 kHz).
_FAST_ALPHA = 0.15  # ~0.4 s
_SLOW_ALPHA = 0.005  # ~13 s
# Stimulus scale for sustained emission level.
_EMISSION_STIMULUS = 0.08
# Self-voice echo (field_sound's AM channel): the emit carrier sits
# between the fan and whine bands; the envelope is recovered by
# quadrature demodulation at quarter-block rate (~62.5 Hz — enough
# for the 10 Hz wake carrier's Nyquist).
_EMIT_SEGMENTS = 4  # envelope samples per 1024-sample block
_EMIT_ENV_MAXLEN = 1024  # ~16 s of envelope at 62.5 Hz
_EMIT_MOD_MIN_HZ = 0.2
_EMIT_MOD_MAX_HZ = 15.0
_EMIT_MOD_TOL = 0.75  # Hz — envelope-frequency match tolerance
_EMIT_COH_MIN = 0.5  # fraction of in-band power at the emitted freq
_EMIT_REL_MIN = 1.2  # baseline-relative carrier power floor
_EMIT_STIMULUS = 0.05  # self-voice stimulus scale — quieter than emission

_listener: Any = None  # _FieldAudio | None
_listener_failed = False  # one failed open ⇒ absent forever
_listener_lock = threading.Lock()  # lazy-open check-then-act


class _FieldAudio:
    """Capture loop: per-block RMS + Goertzel powers at emission freqs."""

    def __init__(self) -> None:
        import numpy as np
        import sounddevice as sd

        self._np = np
        self._blocks: deque[dict[str, float]] = deque(maxlen=4096)
        self._fast = 0.0
        self._slow = 0.0
        self._init = False
        self._last_block = 0.0  # monotonic time of the newest block
        self._ks = [round(_BLOCK * f / _SAMPLE_RATE) for f in _EMISSION_FREQS]
        self._coeffs = [2.0 * math.cos(2.0 * math.pi * k / _BLOCK) for k in self._ks]
        # Self-voice echo: quadrature-demodulation twiddles for the
        # emit carrier, one per quarter-block segment — |vdot| per
        # segment is the recovered envelope sample.
        seg = _BLOCK // _EMIT_SEGMENTS
        tt = (
            np.arange(seg, dtype=np.float64)[None, :]
            + seg * np.arange(_EMIT_SEGMENTS, dtype=np.float64)[:, None]
        ) / _SAMPLE_RATE
        self._emit_tw = np.exp(
            -2j * math.pi * _EMIT_CARRIER_HZ * tt
        ).astype(np.complex128)
        self._emit_env: deque[complex] = deque(maxlen=_EMIT_ENV_MAXLEN)
        self._emit_slow = 0.0
        self._emit_init = False
        self._stream = sd.InputStream(
            samplerate=_SAMPLE_RATE,
            channels=1,
            blocksize=_BLOCK,
            dtype="float32",
            device=capture_device(),
            callback=self._on_block,
        )
        self._stream.start()

    def _goertzel(self, x: Any, coeff: float) -> float:
        s1 = s2 = 0.0
        n = len(x)
        for v in x:
            s0 = float(v) + coeff * s1 - s2
            s2 = s1
            s1 = s0
        return (s1 * s1 + s2 * s2 - coeff * s1 * s2) / (n * n)

    def _on_block(self, indata: Any, frames: int, _time_info: Any, status: Any) -> None:
        mono = indata[:, 0]
        rms = float(math.sqrt(float((mono * mono).mean()) + 1e-18))
        powers = [self._goertzel(mono, c) for c in self._coeffs]
        # Self-emission proxy: whine bands full weight, fan band at
        # a third — the components that track machine state rather
        # than the room.
        emission = powers[1] + powers[2] + 0.3 * powers[0]
        # A glitch block — NaN/inf from a driver or device fault —
        # must not reach the EMAs: nan propagates through every later
        # update, and min(8.0, nan) downstream would pin the stimulus
        # at its ceiling forever.
        if not (math.isfinite(rms) and math.isfinite(emission)):
            return
        self._fast += _FAST_ALPHA * (emission - self._fast)
        if not self._init:
            self._slow = emission
            self._init = True
        else:
            self._slow += _SLOW_ALPHA * (emission - self._slow)
        self._blocks.append(
            {
                "rms": rms,
                "emission": emission,
                "p300": powers[0],
                "p2000": powers[1],
                "p5000": powers[2],
            }
        )
        # Self-voice echo: demodulate the emit carrier per segment —
        # each vdot is one complex envelope sample at ~62.5 Hz.
        np = self._np
        mono64 = mono.astype(np.float64)
        if len(mono64) >= _BLOCK:
            seg = _BLOCK // _EMIT_SEGMENTS
            segs = mono64[: _EMIT_SEGMENTS * seg].reshape(_EMIT_SEGMENTS, seg)
            for z in np.einsum("ij,ij->i", self._emit_tw, segs):
                self._emit_env.append(complex(z))
            env_pow = float(np.mean(np.abs(list(self._emit_env)[-8:]) ** 2))
            if not self._emit_init:
                self._emit_slow = env_pow
                self._emit_init = True
            else:
                self._emit_slow += _SLOW_ALPHA * (env_pow - self._emit_slow)
        self._last_block = time.monotonic()

    def signature(self) -> dict[str, float] | None:
        """Current emission level (baseline-relative) + transient flag."""
        if not self._blocks:
            return None
        # A dead stream leaves its last block behind forever — report
        # the channel absent rather than a frozen healthy reading.
        # Blocks arrive every ~64 ms; a second of silence is dead.
        if time.monotonic() - self._last_block > 1.0:
            return None
        last = self._blocks[-1]
        base = max(self._slow, 1e-12)
        out = {
            "emission_rel": min(8.0, last["emission"] / base),
            "emission": last["emission"],
            "rms": last["rms"],
            "transient": (self._fast / base) >= _TRANSIENT_RATIO,
            "blocks": float(len(self._blocks)),
        }
        out.update(self._emit_signature())
        return out

    def _emit_signature(self) -> dict[str, float]:
        """Self-voice echo metrics — envelope spectrum vs emitted freq.

        ``emit_rel`` is the recovered carrier-band power, baseline-
        relative. ``emit_mod_hz``/``emit_mod_coh`` come from an FFT of
        the |z| envelope series: the dominant modulation frequency in
        [_EMIT_MOD_MIN_HZ, _EMIT_MOD_MAX_HZ] and the fraction of
        in-band power within ±``_EMIT_MOD_TOL`` of the frequency
        ``field_sound`` reports emitting — 0 when she is not sounding
        (no self-voice expected ⇒ no lock to claim).
        """
        np = self._np
        env = np.abs(np.asarray(list(self._emit_env), dtype=np.complex128))
        if env.size < 64:
            return {"emit_rel": 0.0, "emit_mod_hz": 0.0, "emit_mod_coh": 0.0}
        fs_env = _SAMPLE_RATE / (_BLOCK // _EMIT_SEGMENTS)  # ~62.5 Hz
        recent = env[-256:]
        emit_rel = float(recent.mean() ** 2 / max(self._emit_slow, 1e-18))
        x = recent - recent.mean()
        spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        freqs = np.fft.rfftfreq(len(x), d=1.0 / fs_env)
        band = (freqs >= _EMIT_MOD_MIN_HZ) & (freqs <= _EMIT_MOD_MAX_HZ)
        if not band.any() or spec[band].sum() <= 0.0:
            return {"emit_rel": min(8.0, emit_rel), "emit_mod_hz": 0.0, "emit_mod_coh": 0.0}
        idx = int(np.argmax(spec[band]))
        band_freqs = freqs[band]
        band_spec = spec[band]
        mod_hz = float(band_freqs[idx])
        # Coherence: power within tolerance of the *emitted* frequency
        # over total in-band power — the air-path lock, measured.
        try:
            from Inner_World.Python import field_sound

            emitted = field_sound.emitted_freq()
        except Exception:  # noqa: BLE001 — absent emitter ⇒ no lock
            emitted = 0.0
        coh = 0.0
        if emitted > 0.0:
            near = np.abs(band_freqs - emitted) <= _EMIT_MOD_TOL
            coh = float(band_spec[near].sum() / band_spec.sum())
        return {
            "emit_rel": min(8.0, emit_rel),
            "emit_mod_hz": mod_hz,
            "emit_mod_coh": min(1.0, coh),
        }


def _get_listener() -> _FieldAudio | None:
    """Lazily open the capture device. One failure ⇒ absent forever —
    a device the machine doesn't have is an absent channel, and a busy
    one is too (the speech pipeline may own it).

    The stream opens on a dedicated named thread: PortAudio's callback
    worker is born inside ``sd.InputStream`` and inherits the opening
    thread's comm name forever — opened here it read as a second
    copy of whatever cognitive thread first touched this channel.
    """
    global _listener, _listener_failed
    if os.environ.get("GENESIS_FIELD_AUDIO", "1") == "0":
        return None
    if _listener_failed:
        return None
    if _listener is not None:
        return _listener
    with _listener_lock:
        # Re-check under the lock — a racing caller may have opened
        # the stream while this one waited.
        if _listener_failed or _listener is not None:
            return None if _listener_failed else _listener
        try:
            from Self_World.Python.genesis_client.threads import call_on_named_thread

            _listener = call_on_named_thread("field-audio", _FieldAudio, comm="g-field-aud")
        except Exception:  # noqa: BLE001 — absent channel, any cause
            _listener_failed = True
            return None
    return _listener


def apply_audio_stimulus() -> bool:
    """Read the acoustic field and inject it as wave stimulus.

    Returns True when a live signature was applied. Device absent,
    busy, or stream dead → False, no stimulus: absent channel, never
    a healthy zero.
    """
    from Inner_World.Python.brain_waves import (
        BrainWave,
        hold_stimulus,
        reset_wave_phase,
    )

    listener = _get_listener()
    if listener is None:
        return False
    sig = listener.signature()
    if sig is None:
        return False
    hold_stimulus(
        BrainWave.GAMMA,
        min(0.3, sig["emission_rel"] * _EMISSION_STIMULUS),
    )
    if sig["transient"]:
        reset_wave_phase(BrainWave.GAMMA, 0.0)
    # Self-voice echo — stimulus only when the recovered envelope
    # locks onto the frequency she is actually emitting *and* the
    # carrier-band power is elevated: the air path verified itself.
    if (
        sig.get("emit_mod_coh", 0.0) >= _EMIT_COH_MIN
        and sig.get("emit_rel", 0.0) >= _EMIT_REL_MIN
    ):
        try:
            from Inner_World.Python import field_sound
            from Inner_World.Python.field_probe import _carrier_band

            band = _carrier_band(field_sound.emitted_freq())
        except Exception:  # noqa: BLE001 — absent mapping ⇒ no stimulus
            band = None
        if band is not None:
            hold_stimulus(band, min(0.15, sig["emit_rel"] * _EMIT_STIMULUS))
    return True
