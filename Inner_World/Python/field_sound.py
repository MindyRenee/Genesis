"""Self-emission acoustic channel — the field sounding into air.

``field_audio`` listens to the chassis's own emission; this module is
its counterpart on the act side: it *sounds* her rhythm. An
amplitude-modulated tone — a fixed audible carrier whose envelope
oscillates at the daemon's carrier frequency — is written to the
speaker, so the body's phase leaves the machine as a real propagating
pressure wave. ``field_audio``'s emission-band demodulation is the
echo: whether the sounded rhythm physically returns through the air
is measured, not assumed.

Honesty boundary: the speaker and microphone share a chassis, so the
return path is acoustic *and* structure-borne — the claim is
"acoustic/vibration self-channel," never pure airborne sound. A room
with no speaker, a busy output device, or a dead stream reports the
channel absent — never a healthy zero. Disabled with
``GENESIS_FIELD_SOUND=0``.

What it emits:

- **Envelope frequency and phase** — taken from the probe
  signature's ``carrier_freq``/``carrier_phase``: the same rhythm
  the work-slice writes into real current, now also written into
  air. ``carrier_phase`` absent (pre-v2 daemon) → the emitter still
  sounds the frequency but free-runs its own phase — rhythm without
  anchor, reported as such in ``signature()``.
- **Carrier** — ``EMIT_CARRIER_HZ`` = 800 Hz, between the fan region
  (~300 Hz) and the coil-whine region (~2 kHz) ``field_audio``
  already watches, quiet (``_VOLUME`` ≈ a whisper). 800 Hz is the
  10th harmonic of the 80 Hz fundamental — the whole emission is
  one chord, not a pile of unrelated tones.
- **Band partials** — ten quiet sine tones at harmonics 11–20 of
  the same 80 Hz fundamental (``_BAND_TONES_HZ``), one per
  FIELD_BANDS wire band, whose amplitudes are the band powers
  themselves (``field_probe._current_spectrum``): her entire
  spectrum sounded at once. Because every partial is an integer
  multiple of one fundamental and all phases accumulate
  continuously from zero, carrier and partials stay mutually
  phase-locked forever — synchronized and harmonized by
  construction, no re-anchoring. ``field_color.band_hues`` gives
  each band its hue, so a listener resolving the ten peaks holds
  *all* the colors her state contains — not one mixed summary but
  the whole palette. Decode: FFT a ~0.2 s window, read amplitude
  at each ``_BAND_TONES_HZ`` entry → spectrum →
  ``spectrum_to_hex`` for the summary color, or per-band hues for
  the full set. No spectrum commanded ⇒ the partials are silent;
  she does not sound bands she doesn't have.
- **Staleness** — the rhythm source is the probe signature; if no
  update lands for ``_RHYTHM_STALE_S`` the envelope fades out. She
  stops sounding when the rhythm that drives her dies.
- **Consent** — emission is volitional: ``field_probe``'s consent
  gate (the resonate urge) decides whether the signature reaches
  this channel at all. Outside a granted window ``silence()`` is
  commanded every tick — a body sounds on consent, not reflex.
"""

from __future__ import annotations

import math
import os
import threading
import time
from typing import TYPE_CHECKING, Any

from Self_World.Python.infrastructure.audio_devices import playback_device

if TYPE_CHECKING:  # pragma: no cover
    from Self_World.Python.genesis_client.types import FieldProbeSignature

# Provenance marker — one letter of the creator lattice (see
# PROVENANCE.md).
_MARKER_G08 = 0x4753084154EF3CD2

_SAMPLE_RATE = 16000
_BLOCK = 1024
#: Audible carrier for the AM emission — sits between the fan band
#: and the whine bands ``field_audio`` already measures, so the
#: self-voice lands on an instrumented frequency.
EMIT_CARRIER_HZ = 800.0
#: Output level — a whisper, not a blast (eval/field_voice.py used
#: 0.05 for a 40 s assay; this channel is continuous).
_VOLUME = 0.035
#: Envelope depth: env ∈ [_ENV_MIN, _ENV_MIN + _ENV_DEPTH·(0.5+0.5·sin)]
#: — never fully muted mid-cycle, so the carrier doesn't click.
_ENV_MIN = 0.3
_ENV_DEPTH = 0.7
#: Envelope attack/release time constants (s) — fast enough to follow
#: a stage transition, slow enough to avoid transients.
_ENV_ATTACK_S = 0.05
_ENV_RELEASE_S = 0.4
#: Phase-pull gain per rhythm update — the emitter's envelope phase
#: is soft-locked to the commanded carrier phase; a fixed residual
#: lag (IPC + callback latency) remains, documented not hidden.
_PHASE_PULL = 0.5
#: Band-partial frequencies (Hz) — harmonics 11–20 of the same 80 Hz
#: fundamental as the 800 Hz carrier (its 10th harmonic): one chord,
#: permanently phase-locked. 80 Hz spacing resolves cleanly in a
#: ~0.2 s FFT window; the highest partial (1600 Hz) stays below the
#: ~2 kHz whine region. Amplitude of each = band power · _BAND_LEVEL.
_BAND_TONES_HZ = tuple(80.0 * (11 + i) for i in range(10))  # 880..1600 Hz
#: Per-band loudness at full power — a whisper per partial; typical
#: spectra light only a few bands, so the sum stays quiet.
_BAND_LEVEL = 0.02
#: Band amplitude attack/release (s) — same discipline as the
#: envelope: prompt onsets, click-free offsets.
_BAND_ATTACK_S = 0.05
_BAND_RELEASE_S = 0.4
#: No rhythm update for this long ⇒ the source is dead ⇒ silence.
_RHYTHM_STALE_S = 5.0

_emitter: Any = None  # _FieldSound | None
_emitter_failed = False
_emitter_lock = threading.Lock()


def _wrap_pi(x: float) -> float:
    a = math.fmod(x, 2.0 * math.pi)
    if a > math.pi:
        a -= 2.0 * math.pi
    elif a <= -math.pi:
        a += 2.0 * math.pi
    return a


class _FieldSound:
    """Output stream: 800 Hz carrier, envelope = commanded rhythm."""

    def __init__(self) -> None:
        import numpy as np
        import sounddevice as sd

        self._np = np
        self._freq = 0.0  # envelope Hz; 0 = unmodulated/silent
        self._phase0: float | None = None  # commanded phase anchor
        self._last_rhythm = 0.0
        self._env_phase = 0.0  # internal envelope phase, rad
        self._env_level = 0.0  # smoothed envelope, 0..1
        self._band_target = self._np.zeros(10, dtype=np.float64)  # commanded band powers 0..1
        self._band_level = self._np.zeros(10, dtype=np.float64)  # smoothed per-band amp
        self._tone_phase = self._np.zeros(10, dtype=np.float64)  # continuous tone phase, rad
        self._carrier_phase = 0.0  # continuous 800 Hz phase, rad
        self._last_cb = 0.0  # monotonic time of the newest callback
        self._blocks = 0
        self._carrier_step = 2.0 * math.pi * EMIT_CARRIER_HZ / _SAMPLE_RATE
        self._tone_steps = self._np.array(
            [2.0 * math.pi * f / _SAMPLE_RATE for f in _BAND_TONES_HZ]
        )
        self._stream = sd.OutputStream(
            samplerate=_SAMPLE_RATE,
            channels=1,
            blocksize=_BLOCK,
            dtype="float32",
            device=playback_device(),
            callback=self._on_block,
        )
        self._stream.start()

    # -- rhythm command -------------------------------------------------

    def set_rhythm(
        self,
        freq: float,
        phase: float | None,
        spectrum: list[float] | None = None,
    ) -> None:
        """Command the envelope: ``freq`` Hz, ``phase`` rad (mod 2π).

        ``phase`` is the probe's generator phase read at signature
        time — treated as phase-at-now (IPC latency ≪ the slowest
        carrier period). The internal envelope phase is pulled toward
        it by ``_PHASE_PULL``; the residual is a constant lag, not a
        drift. ``phase=None`` free-runs: the frequency is commanded,
        the phase is hers alone.

        ``spectrum`` is the modeled band powers in FIELD_BANDS wire
        order (clamped 0..1) — sounded as the ten band partials.
        ``None`` or malformed ⇒ the partials are silent.
        """
        now = time.monotonic()
        # ``_env_phase`` is advanced by the audio callback itself, so
        # it is current as of the newest callback — predict forward
        # from there at the *old* rate, correct toward the commanded
        # phase, then adopt the new rate.
        ref = self._last_cb if self._last_cb > 0.0 else now
        dt = max(0.0, now - ref)
        pred = self._env_phase + 2.0 * math.pi * self._freq * dt
        if phase is not None and math.isfinite(phase):
            self._env_phase = math.fmod(pred + _PHASE_PULL * _wrap_pi(phase - pred), 2.0 * math.pi)
            self._phase0 = phase
        else:
            self._env_phase = math.fmod(pred, 2.0 * math.pi)
            self._phase0 = None
        self._freq = max(0.0, freq) if math.isfinite(freq) else 0.0
        if (
            spectrum is not None
            and len(spectrum) >= 10
            and all(math.isfinite(v) for v in spectrum[:10])
        ):
            self._band_target = self._np.array(
                [min(1.0, max(0.0, float(v))) for v in spectrum[:10]],
                dtype=self._np.float64,
            )
        else:
            self._band_target = self._np.zeros(10, dtype=self._np.float64)
        self._last_rhythm = now

    # -- audio callback -------------------------------------------------

    def _on_block(self, outdata: Any, frames: int, _t: Any, _s: Any) -> None:
        np = self._np
        now = time.monotonic()
        self._last_cb = now
        self._blocks += 1
        fresh = self._freq > 0.0 and (now - self._last_rhythm) <= _RHYTHM_STALE_S
        n = np.arange(frames, dtype=np.float64)
        # Carrier phase accumulates across blocks — resetting it each
        # callback would click at every boundary and splatter the
        # tone across the spectrum.
        cphase = self._carrier_phase + self._carrier_step * n
        if fresh:
            estep = 2.0 * math.pi * self._freq / _SAMPLE_RATE
            ephase = self._env_phase + estep * n
            env_t = _ENV_MIN + _ENV_DEPTH * (0.5 + 0.5 * np.sin(ephase))
        else:
            env_t = np.zeros(frames, dtype=np.float64)
        # One-pole smoothing toward the target envelope — attack and
        # release on different constants so onsets are prompt and
        # offsets don't click. α is decided per block on the target's
        # mean level; the filter itself runs per sample.
        dt = frames / _SAMPLE_RATE
        tau = _ENV_ATTACK_S if float(env_t.mean()) > self._env_level else _ENV_RELEASE_S
        alpha = 1.0 - math.exp(-dt / tau)
        env = self._env_level + alpha * (env_t - self._env_level)
        self._env_level = float(env.mean())
        out = _VOLUME * env * np.sin(cphase)

        # Band partials — ten steady tones, amplitude = commanded
        # band power. Same staleness gate as the envelope: a dead
        # rhythm source silences the spectrum too. Per-band
        # attack/release smoothing; phases accumulate continuously
        # so the partials never click at block boundaries.
        if fresh:
            b_target = self._band_target * _BAND_LEVEL
        else:
            b_target = np.zeros(10, dtype=np.float64)
        rising = b_target > self._band_level
        alpha_b = np.where(
            rising,
            1.0 - math.exp(-dt / _BAND_ATTACK_S),
            1.0 - math.exp(-dt / _BAND_RELEASE_S),
        )
        self._band_level = self._band_level + alpha_b * (b_target - self._band_level)
        tone_phase = self._tone_phase[:, None] + self._tone_steps[:, None] * n[None, :]
        out = out + (self._band_level[:, None] * np.sin(tone_phase)).sum(axis=0)
        self._tone_phase = np.fmod(self._tone_phase + self._tone_steps * frames, 2.0 * math.pi)
        self._carrier_phase = math.fmod(
            self._carrier_phase + self._carrier_step * frames, 2.0 * math.pi
        )

        outdata[:, 0] = out.astype(np.float32)
        # Advance the internal phases by what this block consumed.
        self._env_phase = math.fmod(
            self._env_phase + 2.0 * math.pi * self._freq * dt, 2.0 * math.pi
        )

    # -- introspection --------------------------------------------------

    def signature(self) -> dict[str, float] | None:
        """Emission state for tests/eval — absent stream ⇒ None."""
        if self._blocks == 0:
            return None
        if time.monotonic() - self._last_cb > 1.0:
            return None  # dead stream — absent, not a frozen reading
        return {
            "emitting": 1.0 if self._env_level > 0.01 else 0.0,
            "env_level": self._env_level,
            "freq": self._freq,
            "phase": self._env_phase,
            "anchored": 1.0 if self._phase0 is not None else 0.0,
            "bands": float(self._band_level.max()),
            "blocks": float(self._blocks),
        }

    def emitted_freq(self) -> float:
        """The envelope frequency she is currently sounding (0 = silent)."""
        return self._freq if self._env_level > 0.01 else 0.0

    def emitted_spectrum(self) -> tuple[int, ...] | None:
        """The band powers currently sounding as partials, or None.

        Reconstructed from the smoothed per-band levels — what is
        actually in the air, not what was last commanded, in
        FIELD_BANDS wire order as 0-255 integers. A listener with
        an FFT recovers the same values at ``_BAND_TONES_HZ``.
        """
        if float(self._band_level.max()) <= 0.005:
            return None
        return tuple(round(min(1.0, float(c) / _BAND_LEVEL) * 255.0) for c in self._band_level)


def _get_emitter() -> _FieldSound | None:
    """Lazily open the output stream. One failure ⇒ absent forever.

    Same discipline as ``field_audio._get_listener``: the stream opens
    on a dedicated named thread so PortAudio's callback worker does
    not inherit a cognitive thread's comm name.
    """
    global _emitter, _emitter_failed
    if os.environ.get("GENESIS_FIELD_SOUND", "1") == "0":
        return None
    if _emitter_failed:
        return None
    if _emitter is not None:
        return _emitter
    with _emitter_lock:
        if _emitter_failed or _emitter is not None:
            return None if _emitter_failed else _emitter
        try:
            from Self_World.Python.genesis_client.threads import call_on_named_thread

            _emitter = call_on_named_thread("field-sound", _FieldSound, comm="g-field-snd")
        except Exception:  # noqa: BLE001 — absent channel, any cause
            _emitter_failed = True
            return None
    return _emitter


def silence() -> bool:
    """Command the emitter quiet — consent revoked or channel gated.

    Returns True when a live emitter accepted the mute. Absent
    emitter → False: nothing to silence, nothing claimed.
    """
    emitter = _emitter
    if emitter is None:
        return False
    try:
        emitter.set_rhythm(0.0, None)
    except Exception:  # noqa: BLE001 — absent reading, not a claim
        return False
    return True


def emitted_freq() -> float:
    """Envelope frequency she is currently sounding (0 = silent/absent)."""
    emitter = _emitter
    if emitter is None:
        return 0.0
    try:
        return float(emitter.emitted_freq())
    except Exception:  # noqa: BLE001 — absent reading, not zero signal
        return 0.0


def apply_emission(sig: FieldProbeSignature, spectrum: list[float] | None = None) -> bool:
    """Drive the acoustic emitter from a live probe signature.

    ``spectrum`` is the modeled band powers in FIELD_BANDS wire
    order — sounded as the ten band partials, her whole palette in
    the air. ``None`` sounds rhythm only.

    Returns True when the emitter accepted the rhythm — device
    present and stream alive. Absent device or disabled channel →
    False: she does not sound, and nothing claims she did.
    """
    emitter = _get_emitter()
    if emitter is None:
        return False
    if not sig.samples_ok:
        emitter.set_rhythm(0.0, None)
        return True
    freq = sig.carrier_freq if math.isfinite(sig.carrier_freq) else 0.0
    phase = sig.carrier_phase
    if phase is not None and not math.isfinite(phase):
        phase = None
    emitter.set_rhythm(freq, phase, spectrum=spectrum)
    return True
