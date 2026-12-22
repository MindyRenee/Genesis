"""Acoustic channel — the cochleogram read as wave-oscillator input.

The ear is :mod:`temporal_lobe.cochlea` — gammatone place coding,
hair-cell compression, adaptation — delivered by
:mod:`temporal_lobe.auditory_frontend`. This module is the *readout*:
it drains the shared bus and translates the afferent report into the
oscillator's stimulus vocabulary.

What it writes into the oscillator:

- **Sustained emission** — the adapted envelope levels in the
  fan-region (~300 Hz) and whine-region (~2 kHz, ~5 kHz) channels,
  baseline-relative → small ``GAMMA`` stimulus. After cochlear
  adaptation a *steady* source contributes little — which is
  biological: a constant stimulus produces no sustained neural
  response. What remains is the phasic part of the machine's
  acoustic state.
- **Envelope entrainment** — the cochleogram's modulation indices
  (delta through low-gamma) map onto the same-named
  :class:`~thalamus.brain_waves.BrainWave` bands. Speech syllables
  (~4–8 Hz) literally entrain theta here, the way A1 entrains to the
  speech envelope — the oscillators and the acoustic scene share one
  frequency vocabulary.
- **Deviance** — the MMN analog: a surge of adapted drive latches a
  transient flag → ``reset_wave_phase(GAMMA)``. Regularity violations
  reset binding rhythm; steady noise cannot, because adaptation
  already absorbed it.

Honesty boundary, narrowed: this channel hears the *environment* —
room, machine, voice. The machine's own substrate state is
interoception and belongs to ``field_probe``; what survives here is
the acoustic residue of the machine as heard in the room, labeled
accordingly. Speech-contaminated frames attenuate the emission
stimulus rather than being trusted.

Disabled with ``GENESIS_FIELD_AUDIO=0``.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from typing import Any

from temporal_lobe.cochlea import channel_index_for

# Emission bands (Hz): ~300 fan/motor region, 2 kHz and 5 kHz
# whine-region — now read as the nearest gammatone channels, which is
# what the bands always meant biologically.
_EMISSION_FREQS = (300.0, 2000.0, 5000.0)
# EMA time constants in 8 ms hops (HOP=128 @ 16 kHz).
_FAST_ALPHA = 0.15  # ~43 ms
_SLOW_ALPHA = 0.005  # ~1.6 s
# Stimulus scale for sustained emission level.
_EMISSION_STIMULUS = 0.08
# Speech contamination attenuates — the room talking is not the field.
_SPEECH_ATTENUATION = 0.3
# Modulation entrainment: index ~1.0 is baseline; stimulus begins only
# clearly above it, saturating at idx≈3.
_MOD_GAIN = 0.08
_MOD_THRESHOLD = 1.0
# How long a cochlear deviance event stays visible to the ~5 Hz poll.
_DEVIANCE_LATCH_S = 0.35

_listener_lock = threading.Lock()
_listener: Any = None  # _FieldAudio | None
_listener_failed = False  # one failed open ⇒ absent forever


class _FieldAudio:
    """Drain the auditory frontend and keep the emission signature."""

    def __init__(self, frontend: Any) -> None:
        self._fe = frontend
        self._q = frontend.subscribe(maxsize=200)
        self._blocks: deque[dict[str, float]] = deque(maxlen=4096)
        self._fast = 0.0
        self._slow = 0.0
        self._init = False
        # Emission channels resolved once against the live filterbank.
        self._em_idx = [channel_index_for(f) for f in _EMISSION_FREQS]
        self._deviance_until = 0.0
        from genesis_client.threads import named_thread

        self._drain = named_thread(
            "field-audio", self._drain_loop, comm="g-field-aud"
        )
        self._drain.start()

    def _drain_loop(self) -> None:
        while True:
            try:
                frame = self._q.get(timeout=0.5)
            except Exception:
                if not self._fe.running:
                    return
                continue
            cf = frame.cochlea
            env = cf.envelopes
            emission = (
                float(env[self._em_idx[1]])
                + float(env[self._em_idx[2]])
                + 0.3 * float(env[self._em_idx[0]])
            )
            speech = cf.speech_hint
            rms = float(
                (frame.raw.astype("float64") ** 2).mean() ** 0.5
            )
            # During speech-like scenes the emission bands are
            # contaminated by voice — freeze the EMAs rather than
            # let the room teach the baseline.
            if speech < 0.5:
                self._fast += _FAST_ALPHA * (emission - self._fast)
                if not self._init:
                    self._slow = emission
                    self._init = True
                else:
                    self._slow += _SLOW_ALPHA * (emission - self._slow)
            if cf.deviance:
                self._deviance_until = time.time() + _DEVIANCE_LATCH_S
            self._blocks.append(
                {
                    "rms": rms,
                    "emission": emission,
                    "p300": float(env[self._em_idx[0]]),
                    "p2000": float(env[self._em_idx[1]]),
                    "p5000": float(env[self._em_idx[2]]),
                    "speech": speech,
                    "modulation": dict(cf.modulation),
                    "deviance": cf.deviance,
                }
            )

    def signature(self) -> dict[str, Any] | None:
        """Current emission level (baseline-relative) + event flags."""
        if not self._blocks:
            return None
        last = self._blocks[-1]
        base = max(self._slow, 1e-12)
        return {
            "emission_rel": min(8.0, last["emission"] / base),
            "emission": last["emission"],
            "rms": last["rms"],
            "transient": time.time() < self._deviance_until,
            "speech": last["speech"],
            "modulation": last["modulation"],
            "blocks": float(len(self._blocks)),
        }


def _get_listener() -> _FieldAudio | None:
    """Lazily attach to the shared auditory frontend.

    No frontend (device absent, disabled, or failed once) ⇒ absent
    channel: no stimulus, False downstream, never a healthy zero.
    """
    global _listener, _listener_failed
    if os.environ.get("GENESIS_FIELD_AUDIO", "1") == "0":
        return None
    if _listener_failed:
        return None
    with _listener_lock:
        if _listener is not None:
            return _listener
        try:
            from temporal_lobe.auditory_frontend import get_audio_frontend

            fe = get_audio_frontend()
            if fe is None:
                _listener_failed = True
                return None
            _listener = _FieldAudio(fe)
        except Exception:  # noqa: BLE001 — absent channel, any cause
            _listener_failed = True
            return None
        return _listener


# Cochleogram band names → oscillator bands. The acoustic envelope's
# modulation spectrum and the brain-wave spectrum share one
# vocabulary — that is the point of the mapping.
_MOD_BAND_MAP = {
    "delta": "DELTA",
    "theta": "THETA",
    "alpha": "ALPHA",
    "beta1": "BETA1",
    "beta2": "BETA2",
    "beta3": "BETA3",
    "gamma": "GAMMA",
}


def apply_audio_stimulus() -> bool:
    """Read the acoustic scene and inject it as wave stimulus.

    Returns True when a live signature was applied. Device absent,
    busy, or stream dead → False, no stimulus: absent channel, never
    a healthy zero.
    """
    from thalamus.brain_waves import (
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

    # Sustained emission → tonic GAMMA drive, attenuated while the
    # room is talking (voice is not the machine's signature).
    speech_atten = _SPEECH_ATTENUATION if sig.get("speech", 0.0) > 0.5 else 1.0
    hold_stimulus(
        BrainWave.GAMMA,
        min(0.3, sig["emission_rel"] * _EMISSION_STIMULUS) * speech_atten,
    )

    # Envelope entrainment: each modulation band above its baseline
    # holds a proportional stimulus on the same-named oscillator
    # band — the acoustic scene's rhythm writes directly into the
    # brain-wave spectrum.
    for name, idx in sig.get("modulation", {}).items():
        band_name = _MOD_BAND_MAP.get(name)
        if band_name is None or idx <= _MOD_THRESHOLD:
            continue
        band = getattr(BrainWave, band_name, None)
        if band is not None:
            hold_stimulus(band, min(0.2, (idx - _MOD_THRESHOLD) * _MOD_GAIN))

    # Deviance (MMN analog) → phase reset on binding rhythm.
    if sig.get("transient"):
        reset_wave_phase(BrainWave.GAMMA, 0.0)
    return True
