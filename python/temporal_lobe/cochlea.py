"""Cochlea — the auditory periphery. The organ, not the cortex.

Anatomically the cochlea, the auditory nerve (CN VIII), and the
auditory brainstem nuclei are *non-cortical*: they decompose,
transduce, and adapt the acoustic scene before any cortical neuron
sees it. This module is that periphery — the same role
``occipital_lobe.perception.optics`` plays for the eye. What reaches
``auditory.py`` (A1) and ``speech.py`` (Wernicke's territory) is the
cochleogram this module produces, not the waveform.

════════════════════════════════════════════════════════════════════════
THE MATH
════════════════════════════════════════════════════════════════════════

**Place coding — the gammatone filterbank.** The basilar membrane is
a frequency analyser: each point resonates at its own characteristic
frequency, stiff and narrow at the base (high frequencies), floppy and
wide at the apex (low). The standard computational model is the
Patterson–Holdsworth gammatone filter — a 4th-order filter whose
impulse response is a gamma envelope times a tone::

    g(t) = a·t³·e^(−2πbt)·cos(2πf_c·t),   b = 1.019·ERB(f_c)

with the equivalent rectangular bandwidth::

    ERB(f) = 24.7·(4.37·f/1000 + 1)   Hz          (Glasberg–Moore)

We do not convolve 24 time-domain filters. Each channel's *magnitude
response* is computed once from its true impulse response and applied
as a weighting over the STFT power spectrum — the standard
frequency-domain implementation of the same filterbank. One rfft per
frame serves the whole ear.

**Transduction — inner hair cells and the auditory nerve.** Each
channel's filtered power is compressed by a power law (~⅓ — the
auditory nerve's rate–level function), then compared against a
per-channel *adaptation floor*: a slow EMA of the channel's own
history. The floor is the biological answer to noise. A steady fan, a
hum, room tone — anything constant — is absorbed into the floor within
seconds and produces zero drive. What survives is *change*: onsets,
modulations, speech. The ear does not denoise; it detects deviation
from an adapted baseline.

**Cortical currency — envelope modulation.** A1 does not hear
frequencies; it hears *temporal modulations of the envelope*. The
scene envelope's modulation spectrum is analyzed in the bands that
matter biologically: delta (~2 Hz, phrase/prosody), theta (~5.5 Hz,
syllabic), alpha (~10 Hz), beta1–3 (13.5/17.5/25 Hz), and low gamma
(~45 Hz — the ceiling of what a 125 fps envelope can resolve). These
indices are the acoustic side of the same oscillation bands
``thalamus.brain_waves`` models — the coupling ``field_audio`` reads.

**Deviance — the MMN analog.** The mismatch negativity (~100–250 ms)
is a prediction-error signal: cortex maintains a model of recent
regularity and fires when input violates it. Here, ``deviance`` is a
surge of adapted drive above its own slow baseline, with a refractory
period — the biological transient detector that replaced raw
loudness triggering.

════════════════════════════════════════════════════════════════════════
HONESTY BOUNDARIES
════════════════════════════════════════════════════════════════════════

- Single microphone: no interaural time/level differences, so the
  superior olivary complex's spatial computations are absent by
  hardware, not by choice.
- 125 fps envelope rate resolves modulation up to ~62 Hz; the upper
  gamma band (60–80 Hz) is only partially covered.
- The filterbank is linear (gammatone), not the level-dependent DRNL
  model — compression happens at the "hair cell", not in the filter.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "Cochlea",
    "CochleaFrame",
    "FS",
    "FRAME",
    "HOP",
    "N_CHANNELS",
    "channel_freqs",
    "channel_index_for",
]

# ─── Geometry ──────────────────────────────────────────────────────
FS = 16000
FRAME = 512  # 32 ms analysis window
HOP = 128  # 8 ms hop → 125 fps envelope rate (modulation Nyquist ≈ 62 Hz)

N_CHANNELS = 24
F_MIN = 80.0  # apex — below this the laptop mic has no information
F_MAX = 8000.0  # base — speech band top; above is hiss the A8 can't use

# Power-law compression exponent — the auditory nerve's rate–level
# function is ~⅓ over the mid range (Cooper & Yantis; standard in
# models of inner-hair-cell transduction).
_COMPRESSION = 1.0 / 3.0

# Adaptation floor: slow EMA of each channel's compressed envelope.
# Per 8 ms frame, alpha 0.004 → time constant ≈ 2 s: steady sources are
# absorbed in a few seconds, syllabic-rate modulation (≥4 Hz) never
# is. This asymmetry IS the noise rejection.
_FLOOR_ALPHA = 0.004
# A channel must exceed its floor by this factor to report drive.
_DRIVE_MARGIN = 1.15

# ─── Modulation analysis ───────────────────────────────────────────
# Representative frequencies (Hz) for the cortical bands, mapped to
# BrainWave names by consumers. Low gamma at 45 Hz is the highest
# honestly resolvable at 125 fps.
MOD_BANDS: dict[str, float] = {
    "delta": 2.0,
    "theta": 5.5,
    "alpha": 10.0,
    "beta1": 13.5,
    "beta2": 17.5,
    "beta3": 25.0,
    "gamma": 45.0,
}
_MOD_HISTORY = 192  # 1.536 s of envelope @ 125 fps
_MOD_EVERY = 8  # recompute the modulation spectrum every 64 ms
_MOD_BASELINE_ALPHA = 0.03  # per compute → τ ≈ 2 s

# ─── Deviance (MMN analog) ──────────────────────────────────────────
_DEVIANCE_FLOOR_ALPHA = 0.004  # expected drive level, τ ≈ 2 s
_DEVIANCE_RATIO = 4.0  # drive must exceed its baseline by this much
_DEVIANCE_REFRACTORY = 31  # frames — ~250 ms, the MMN latency scale


def _erb_rate(fc: float) -> float:
    """Equivalent rectangular bandwidth in Hz (Glasberg–Moore 1990)."""
    return 24.7 * (4.37 * fc / 1000.0 + 1.0)


def channel_freqs(n: int = N_CHANNELS, f_min: float = F_MIN, f_max: float = F_MAX) -> np.ndarray:
    """Log-spaced characteristic frequencies, apex → base."""
    return np.geomspace(f_min, f_max, n)


def channel_index_for(freq: float, freqs: np.ndarray | None = None) -> int:
    """Index of the channel tuned nearest *freq* (Hz)."""
    f = channel_freqs() if freqs is None else freqs
    return int(np.argmin(np.abs(f - freq)))


def _gammatone_ir(fc: float, n: int = 1024) -> np.ndarray:
    """Fourth-order gammatone impulse response (Patterson–Holdsworth).

    ``g(t) = t³·e^(−2πbt)·cos(2πf_c·t)`` with ``b = 1.019·ERB(f_c)``.
    Only the magnitude response is used downstream, so the carrier
    phase is immaterial.
    """
    t = np.arange(n, dtype=np.float64) / FS
    bw = 1.019 * _erb_rate(fc)
    env = (t**3) * np.exp(-2.0 * np.pi * bw * t)
    return env * np.cos(2.0 * np.pi * fc * t)


@dataclass(slots=True)
class CochleaFrame:
    """One hop of the cochleogram — what the periphery reports upward.

    ``envelopes`` are the compressed, un-adapted channel levels (the
    raw afferent picture). ``drives`` are the same levels minus each
    channel's adapted floor — the deviation signal cortex actually
    responds to. ``modulation`` maps cortical band names to their
    normalized envelope-modulation index. ``deviance`` is nonzero only
    on frames where a regularity violation was detected.
    """

    envelopes: np.ndarray  # (N_CHANNELS,) compressed levels
    drives: np.ndarray  # (N_CHANNELS,) levels above adapted floor
    modulation: dict[str, float] = field(default_factory=dict)
    deviance: float = 0.0  # ratio of drive surge to its baseline
    deviance_freq: float = 0.0  # centre frequency of the dominant channel
    speech_hint: float = 0.0  # 0..1 — syllabic-rate modulation + speech-band drive


class Cochlea:
    """The auditory periphery: filterbank → transduction → adaptation.

    Pure model — no device, no threads. Feed it one STFT power spectrum
    per hop (``process``) and it returns a :class:`CochleaFrame`.
    """

    def __init__(self, n_channels: int = N_CHANNELS) -> None:
        self.n_channels = n_channels
        self.freqs = channel_freqs(n_channels)
        # Analysis bins for FRAME=512 @ FS → 257 bins, df = 31.25 Hz.
        self.bin_freqs = np.fft.rfftfreq(FRAME, d=1.0 / FS)
        # Channel magnitude responses on the analysis grid, rows
        # normalized to unit sum → envelope = weighted mean power.
        weights = np.empty((n_channels, len(self.bin_freqs)), dtype=np.float64)
        for k, fc in enumerate(self.freqs):
            spec = np.abs(np.fft.rfft(_gammatone_ir(fc)))
            # The 1024-pt IR spectrum has twice the bin density of the
            # 512-pt analysis grid; take every second bin to align.
            resp = spec[::2][: len(self.bin_freqs)]
            resp = resp / (resp.sum() + 1e-20)
            weights[k] = resp * resp  # power weighting
            weights[k] /= weights[k].sum()
        self._weights = weights

        # Per-channel state.
        self._floor = np.zeros(n_channels, dtype=np.float64)  # adapted baseline
        self._floor_init = False
        self._envelopes = np.zeros(n_channels, dtype=np.float64)
        self._drives = np.zeros(n_channels, dtype=np.float64)

        # Scene envelope history for the modulation spectrum.
        self._env_hist: deque[float] = deque(maxlen=_MOD_HISTORY)
        self._mod_idx = {name: 0.0 for name in MOD_BANDS}
        self._mod_baseline = {name: 1e-9 for name in MOD_BANDS}
        self._since_mod = _MOD_EVERY  # compute on first frame

        # Deviance state.
        self._drive_floor = 0.0
        self._drive_floor_init = False
        self._since_deviance = _DEVIANCE_REFRACTORY
        self._last_deviance = 0.0
        self._last_deviance_freq = 0.0

    # ── filterbank + transduction ──────────────────────────────────

    def _channel_powers(self, power_spec: np.ndarray) -> np.ndarray:
        """Gammatone-channel RMS estimates from an STFT power spectrum."""
        return np.sqrt(self._weights @ power_spec + 1e-20)

    def process(self, power_spec: np.ndarray) -> CochleaFrame:
        """One analysis frame → one cochleogram hop.

        ``power_spec`` is the |rfft|² of the windowed 512-sample frame
        (257 bins). Returns the frame's neural report.
        """
        env = self._channel_powers(np.asarray(power_spec, dtype=np.float64))
        comp = np.power(env, _COMPRESSION)

        if not self._floor_init:
            self._floor[:] = comp
            self._floor_init = True
        else:
            self._floor += _FLOOR_ALPHA * (comp - self._floor)

        self._envelopes = comp
        self._drives = np.maximum(comp - self._floor * _DRIVE_MARGIN, 0.0)
        drive_total = float(self._drives.sum())

        # Scene envelope = total afferent level; its modulation
        # spectrum is what cortex tracks.
        self._env_hist.append(float(np.sqrt(np.maximum(power_spec.sum(), 0.0))))
        self._since_mod += 1
        if self._since_mod >= _MOD_EVERY:
            self._since_mod = 0
            self._update_modulation()

        # Deviance: a surge of adapted drive above its own baseline.
        self._since_deviance += 1
        deviance = 0.0
        deviance_freq = 0.0
        if not self._drive_floor_init:
            self._drive_floor = drive_total
            self._drive_floor_init = True
        else:
            ratio = drive_total / (self._drive_floor + 1e-12)
            if ratio >= _DEVIANCE_RATIO and self._since_deviance >= _DEVIANCE_REFRACTORY:
                deviance = ratio
                k = int(np.argmax(self._drives))
                deviance_freq = float(self.freqs[k])
                self._since_deviance = 0
            self._drive_floor += _DEVIANCE_FLOOR_ALPHA * (drive_total - self._drive_floor)
        self._last_deviance = deviance
        self._last_deviance_freq = deviance_freq

        return CochleaFrame(
            envelopes=self._envelopes.copy(),
            drives=self._drives.copy(),
            modulation=dict(self._mod_idx),
            deviance=deviance,
            deviance_freq=deviance_freq,
            speech_hint=self._speech_hint(),
        )

    # ── modulation spectrum ────────────────────────────────────────

    def _goertzel(self, x: np.ndarray, freq: float) -> float:
        """Power at *freq* in the envelope history (Goertzel).

        The history is sampled once per hop, so its rate is
        ``FS / HOP`` ≈ 125 Hz — not the audio rate. Modulation
        frequencies above ~62 Hz are unresolvable by construction.
        """
        n = len(x)
        if n < 8:
            return 0.0
        k = freq * n / (FS / HOP)
        w = 2.0 * math.pi * k / n
        c = 2.0 * math.cos(w)
        s0 = s1 = s2 = 0.0
        for v in x:
            s0 = v + c * s1 - s2
            s2 = s1
            s1 = s0
        power = s1 * s1 + s2 * s2 - c * s1 * s2
        return float(power) / (n * n)

    def _update_modulation(self) -> None:
        x = np.asarray(self._env_hist, dtype=np.float64)
        # Remove DC before the Goertzel bank: a constant envelope
        # (steady tone, steady noise) leaks strongly into the low
        # modulation bands through the non-integer-bin filter
        # response — without this, "nothing is happening" reads as
        # delta/theta modulation. Cortex tracks *change* in the
        # envelope, so the mean is not a modulation.
        x = x - x.mean()
        for name, freq in MOD_BANDS.items():
            p = self._goertzel(x, freq)
            self._mod_baseline[name] += _MOD_BASELINE_ALPHA * (p - self._mod_baseline[name])
            base = max(self._mod_baseline[name], 1e-12)
            # Index ~1.0 at baseline; speech-rate modulation pushes
            # several× above it. Clamped for stimulus scaling.
            self._mod_idx[name] = min(4.0, p / base)

    # ── speech likelihood ──────────────────────────────────────────

    def _speech_hint(self) -> float:
        """0..1 estimate that the current scene is speech-like.

        Two biological cues multiplied, not added — either alone is
        ambiguous. *Syllabic-rate modulation* (theta band — the cue
        speech intelligence rides on) says *something is modulated*;
        *spectral concentration* of the drive across channels (low
        spectral flatness — harmonic structure piles energy into a
        few formant regions) says *it's structured, not diffuse*.
        White noise fails concentration; a steady hum fails
        modulation; machinery transients fail both. Speech needs
        both, which is why the product — gated by modulation — is
        the honest answer.
        """
        mod = min(self._mod_idx.get("theta", 0.0) / 2.0, 1.0)
        # Concentration is read off the *envelopes* (the place code),
        # not the drives: adapted noise has ~zero drive everywhere,
        # which would make any concentration statistic degenerate.
        # Harmonic structure piles energy into a few formant
        # channels; diffuse noise spreads it evenly.
        e = self._envelopes + 1e-12
        flatness = float(np.exp(np.mean(np.log(e))) / np.mean(e))
        concentration = 1.0 - min(flatness, 1.0)
        return float(min(1.0, mod * (0.3 + 0.7 * concentration)))
