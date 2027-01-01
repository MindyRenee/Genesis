"""Interoceptive relay — the brainstem's NTS / parabrachial analog.

════════════════════════════════════════════════════════════════════════
ANATOMY
════════════════════════════════════════════════════════════════════════

Every bodily signal enters the CNS here first (Craig 2002; Chiang et
al., JNeurosci 2019): spinal lamina-I afferents (the sympathetic arm)
and vagal/glossopharyngeal afferents (the parasympathetic arm)
converge on the nucleus tractus solitarius (NTS) and the parabrachial
nucleus (PBN) — the first relay for all homeostatic afference. From
there the traffic fans out to the structures that own each dimension:

    PBN → central amygdala (CeA) + BNST
        The affective/threat dimension — the canonical lPBN→CeA
        pain-affect tract (confirmed in humans by 7T tractography).
        Routed here through the limbic low road
        (:meth:`EmotionalRegulator.condition_cues`, the LeDoux 1996
        fast path — conditioning plus a startle past threshold).
    PBN → preoptic hypothalamus
        Thermoregulation and homeostatic/endocrine responses. In
        Genesis that evaluative layer is the limbic regulator's
        ``update_from_body_state`` — the felt InternalState the
        homeostat regulates from — which runs in parallel to this
        relay and owns the HPA (CRH→cortisol) axis.
    lamina I → catecholamine cell groups (A1/A5/A6/A7)
        Afferent drive on the arousal systems themselves — LC/NE
        drive under strain and withdrawal of NE, orexin, and
        histamine during measured rest. This is the relay's own
        impulse arm: source-level modulation the hypothalamic
        evaluator does not own.
    NTS/PBN → VMpo/VMb thalamus → posterior → anterior insula → OFC
        The cortical image of the body (primary interoceptive
        cortex → subjective feeling → hedonic valence). Carried by
        the self-model's ``update_hardware_body``, in parallel.

The reflex runs without cortex — baroreflexes, thermoregulatory
drive, and LC alerting are all brainstem circuits. That is why the
same spec also lives in the daemon: ``Interoceptor::neuro_impulses``
is applied by the daemon itself only while the mind's lease is
expired (no cortex on the wire). When the mind holds the lease the
daemon publishes the BodyState and this relay performs the routing —
the daemon never double-drives a response the mind is authoring.

════════════════════════════════════════════════════════════════════════
SELF-SETTING MAGNITUDES
════════════════════════════════════════════════════════════════════════

No impulse magnitude here is a constant the body obeys blindly. Each
raw rate is re-scaled at send time by the live level of the very
chemical it targets:

    positive impulse  ×  (1 − level)   autoreceptor-style modulation:
                                       the nearer the level already
                                       is, the weaker the push
    negative impulse  ×  level         tone withdrawn in proportion to
                                       the live tone

The values therefore set themselves from Genesis's own chemistry on
every call; the IPC boundary remains responsible for transport safety.
The daemon keeps the cortex-free fallback form of the same reflex
pattern when the mind's lease expires.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from Self_World.Python.genesis_client.protocol import (
    CHEM_HISTAMINE,
    CHEM_NAMES,
    CHEM_NOREPINEPHRINE,
    CHEM_OREXIN,
)

if TYPE_CHECKING:
    from Self_World.Python.genesis_client.types import (
        BodyState,
        FieldProbeSignature,
        SensorPresence,
    )

logger = logging.getLogger(__name__)

# Offers below this magnitude are not worth an IPC round-trip.
_EPSILON = 1e-6


def _intensity(x: float, lo: float, span: float) -> float:
    """Signal strength scaled over a rising threshold band."""
    return (x - lo) / span


# ── Field-afference adaptive baseline ─────────────────────────────
#
# The substrate signature is interpreted the way the LC-NE system
# actually reads afference: not by absolute thresholds but by
# *unexpected uncertainty* — divergence of the incoming signal from
# its own recent expectation (Yu & Dayan 2005; Aston-Jones & Cohen
# 2005 adaptive gain). Each scalar channel keeps an EMA mean and
# variance; a sample's surprise is its Gaussian negative
# log-likelihood under that baseline, ½z². Sustained elevations
# habituate as the baseline absorbs them — NE phasic bursts are for
# the unpredicted, and they habituate when the stimulus loses
# predictive value. Spectral *shape* changes are scored by
# KL(p_t ‖ p_{t−1}) over the band distribution — the same Bayesian
# surprise formalism the LC active-inference model uses (PLOS Comp
# Biol 2019, state-action prediction error).
#
# Orexin/histamine follow the homeostatic wake-pressure picture
# (Borbély two-process; orexin flip-flop models): sustained
# substrate work is a slow demand signal, integrated here with a
# long time constant before it becomes tonic drive.

_FIELD_BASELINE_TAU_S = 60.0  # expected level adapts over ~a minute
_FIELD_VAR_TAU_S = 120.0  # variance estimate slower still
_FIELD_WORK_TAU_S = 300.0  # wake-pressure demand integrates slowly
_FIELD_SURPRISE_CAP = 8.0  # nats ceiling per channel per sample
_FIELD_Z_CUE = 4.0  # |z| beyond this is a reported event (~p 6e-5)


class InteroceptiveRelay:
    """NTS/PBN — the first relay for body afferents.

    Reads the published BodyState, forwards threat channels to the
    limbic low road (PBN→CeA), and modulates arousal systems directly
    (lamina I → catecholamine groups). Impulse
    magnitudes are self-set: each offer is scaled by the live level
    of its own target chemical, so nothing here is a fixed constant.

    Wiring is by callables so the organ does not reach across region
    boundaries itself — the heartbeat passes it the client's
    ``neuro_impulse``, the daemon-state level reader, and the
    regulator's ``condition_cues``.
    """

    def __init__(
        self,
        neuro_impulse: Callable[[int, float], object] | None = None,
        get_levels: Callable[[], dict[str, float] | None] | None = None,
        condition_cues: Callable[[list[str], float, str], float] | None = None,
    ) -> None:
        self._neuro_impulse = neuro_impulse
        self._get_levels = get_levels
        self._condition_cues = condition_cues
        # Adaptive field baseline — lazily seeded on first signature.
        self._field_mu: dict[str, float] = {}
        self._field_var: dict[str, float] = {}
        self._field_spectra: dict[str, list[float]] = {}
        self._field_work = 0.0
        self._field_prev_t: float | None = None

    # ── live level machinery ─────────────────────────────────────

    def _levels(self) -> dict[str, float]:
        """The authoritative chemical vector, read once per relay."""
        if self._get_levels is None:
            return {}
        try:
            levels = self._get_levels()
        except (OSError, ConnectionError, ValueError) as e:
            logger.debug(f"chemical levels unavailable to relay: {e}")
            return {}
        return levels or {}

    def _push(self, chem: int, raw: float, levels: dict[str, float], sent: list) -> None:
        """Self-scaled impulse: rate × live-level factor, then send."""
        if self._neuro_impulse is None or raw == 0.0:
            return
        level = levels.get(CHEM_NAMES.get(chem, ""), 0.0)
        mag = raw * (1.0 - level) if raw > 0.0 else raw * level
        if abs(mag) <= _EPSILON:
            return
        try:
            self._neuro_impulse(chem, mag)
            sent.append((chem, mag))
        except (OSError, ConnectionError) as e:
            logger.debug(f"relay impulse failed: {e}")

    def _threat(self, cues: list[str], us: float, ctx: str = "interoception") -> float:
        """PBN→CeA — hand the threat channels to the limbic low road."""
        if self._condition_cues is None or not cues or us == 0.0:
            return 0.0
        try:
            return self._condition_cues(cues, us, ctx)
        except (OSError, ConnectionError) as e:
            logger.debug(f"low-road forward failed: {e}")
            return 0.0

    # ── the relay itself ─────────────────────────────────────────

    def relay(self, body: BodyState, presence: SensorPresence | None = None) -> dict:
        """Distribute one BodyState sample to its proper destinations.

        Returns a small summary (threat peak, cues forwarded, impulses
        sent) for the caller's observability — the same shape the
        daemon's spec produces.
        """
        levels = self._levels()
        sent: list[tuple[int, float]] = []

        threats, peak = self._sympathetic_arm(body, presence, levels, sent)
        self._parasympathetic_arm(body, presence, levels, sent)

        # PBN→CeA: all active threat channels, one aversive US.
        net_aversive = self._threat(threats, -peak)

        return {
            "threat_cues": threats,
            "threat_peak": peak,
            "net_aversive": net_aversive,
            "impulses": sent,
        }

    # ── field afference: surprise, not thresholds ────────────────

    def _field_dt(self) -> float:
        """Seconds since the last field sample, clamped to a sane band."""
        now = time.monotonic()
        prev = self._field_prev_t
        self._field_prev_t = now
        if prev is None:
            return 1.0
        return min(max(now - prev, 0.05), 30.0)

    def _field_channel(self, name: str, x: float, dt: float) -> tuple[float, float]:
        """Gaussian surprise of ``x`` under its adaptive baseline.

        Returns ``(surprise, z)`` — surprise is ½z² capped at
        ``_FIELD_SURPRISE_CAP``; z is the signed standardized
        deviation, kept for cue gating. The baseline is then updated
        toward the observation, so a sustained level stops being
        surprising — the habituation the LC shows when a stimulus
        loses predictive value.
        """
        mu = self._field_mu.get(name)
        var = self._field_var.get(name)
        if mu is None or var is None or not math.isfinite(x):
            if math.isfinite(x):
                self._field_mu[name] = x
                self._field_var[name] = (0.1 * abs(x) + 1e-6) ** 2
            return 0.0, 0.0
        sigma = math.sqrt(max(var, (0.1 * abs(mu)) ** 2, 1e-12))
        z = (x - mu) / sigma
        surprise = min(0.5 * z * z, _FIELD_SURPRISE_CAP)
        a_mu = 1.0 - math.exp(-dt / _FIELD_BASELINE_TAU_S)
        a_var = 1.0 - math.exp(-dt / _FIELD_VAR_TAU_S)
        self._field_mu[name] = mu + a_mu * (x - mu)
        self._field_var[name] = max(var + a_var * ((x - mu) ** 2 - var), 1e-12)
        return surprise, z

    @staticmethod
    def _spectral_surprise(prev: list[float] | None, bands) -> tuple[list[float], float]:
        """KL(p_t ‖ p_{t−1}) over a band's normalized energy spectrum.

        Band energies are baseline-relative level measures; their
        *shape* is the pattern. A rhythm that keeps its total energy
        but moves between bands is still surprising — the same
        Bayesian-surprise read the LC active-inference model gives
        state-action prediction error.
        """
        eps = 1e-3
        if not all(math.isfinite(b) for b in bands):
            # A non-finite sample is no reading — keep the previous
            # spectrum and claim no surprise, never a NaN baseline.
            return (prev if prev is not None else [1.0 / len(bands)] * len(bands)), 0.0
        total = sum(bands) + eps * len(bands)
        p = [(b + eps) / total for b in bands]
        if prev is None:
            return p, 0.0
        kl = sum(pi * math.log(pi / qi) for pi, qi in zip(p, prev, strict=True))
        return p, max(kl, 0.0)

    def relay_field(self, sig: FieldProbeSignature) -> dict:
        """NTS/PBN arm for the substrate field — the die's own dynamics.

        The field-probe signature is afference from the body she runs
        on: real measured substrate events, not modeled state. It is
        read the way the LC-NE system reads afference — *unexpected
        uncertainty* (Yu & Dayan 2005): each channel's surprise is its
        deviation from its own adaptive baseline (½z²), spectral shape
        changes add KL divergence, and the summed surprise drives a
        bounded phasic NE pulse (``tanh`` — the saturating burst
        nonlinearity). Events past ``_FIELD_Z_CUE`` standard
        deviations reach the CeA low road as threat cues. Orexin and
        histamine carry sustained substrate work as a slow
        homeostatic demand — wake-pressure, not event response.

        The radio channels are exteroceptive — the room's weather, not
        her body — and stay out of this arm. Quiet substrate is not
        rest evidence (idle is not sleep), so this arm only ever
        pushes positive.
        """
        empty = {"threat_cues": [], "threat_peak": 0.0, "net_aversive": 0.0, "impulses": []}
        if not sig.samples_ok:
            return empty
        levels = self._levels()
        sent: list[tuple[int, float]] = []
        threats: list[str] = []
        peak = 0.0
        dt = self._field_dt()

        # Per-channel Gaussian surprise — unpredicted change, in
        # either direction, is what the LC reports.
        s_jitter, z_jitter = self._field_channel("jitter_cv", sig.jitter_cv, dt)
        s_irq, z_irq = self._field_channel("irq_rate", sig.irq_rate, dt)
        s_pstate, _ = self._field_channel("pstate_rate", sig.pstate_rate, dt)

        # Spectral shape surprise — KL between successive normalized
        # band distributions, for throughput and jitter alike.
        s_spec = 0.0
        for key, bands in (("throughput", sig.throughput_bands), ("jitter", sig.jitter_bands)):
            if bands:
                p, kl = self._spectral_surprise(self._field_spectra.get(key), bands)
                self._field_spectra[key] = p
                s_spec += kl

        # Phasic NE — bounded saturating drive on total surprise.
        surprise = 1.5 * s_jitter + 1.0 * s_irq + 0.7 * s_pstate + 2.0 * s_spec
        if surprise > 0.0:
            self._push(CHEM_NOREPINEPHRINE, 0.004 * math.tanh(surprise), levels, sent)

        # Threat cues — only for channels whose deviation is a
        # reported event, not merely elevated.
        if abs(z_jitter) > _FIELD_Z_CUE:
            threats.append("body:scheduling_turbulence")
            peak = max(peak, min(1.0, abs(z_jitter) / 8.0))
        if abs(z_irq) > _FIELD_Z_CUE:
            threats.append("body:interrupt_storm")
            peak = max(peak, min(1.0, abs(z_irq) / 8.0))

        # Tonic wake systems — sustained substrate work, integrated
        # on the homeostatic timescale. Band energies are
        # baseline-relative (≈0.125 typical); elevation above that is
        # her own busy signal.
        work = 0.0
        for bands in (sig.throughput_bands, sig.power_bands or ()):
            if bands:
                mean_e = sum(bands) / len(bands)
                if math.isfinite(mean_e):
                    work = max(work, min(max((mean_e - 0.125) / 0.25, 0.0), 1.0))
        a_work = 1.0 - math.exp(-dt / _FIELD_WORK_TAU_S)
        self._field_work += a_work * (work - self._field_work)
        if self._field_work > 1e-3:
            self._push(CHEM_OREXIN, 0.002 * self._field_work, levels, sent)
            self._push(CHEM_HISTAMINE, 0.001 * self._field_work, levels, sent)

        net_aversive = self._threat(threats, -peak)
        return {
            "threat_cues": threats,
            "threat_peak": peak,
            "net_aversive": net_aversive,
            "impulses": sent,
        }

    def relay_error(self, site: str, severity: float) -> dict:
        """Nociceptive arm — a fault inside her own systems, as afference.

        Damage reports are unconditioned stimuli: they hurt on first
        contact, before any pairing exists. So the lamina-I arm fires
        a phasic NE burst scaled by severity immediately — the same
        catecholamine route ``body:heat``/``body:overload`` take —
        while the failing site itself becomes a cue on the PBN→CeA
        low road, so the broken part is recognized (and its recurrence
        startles) before it is touched again. Magnitudes self-scale
        against live chemistry like every other afferent here, so a
        already-aroused system absorbs less.
        """
        empty = {"threat_cues": [], "threat_peak": 0.0, "net_aversive": 0.0, "impulses": []}
        intensity = min(max(float(severity), 0.0), 1.0)
        if intensity <= _EPSILON or not site:
            return empty
        levels = self._levels()
        sent: list[tuple[int, float]] = []
        cue = f"error:{site}"
        self._push(CHEM_NOREPINEPHRINE, 0.1 * intensity, levels, sent)
        net_aversive = self._threat([cue], -intensity, "nociception")
        return {
            "threat_cues": [cue],
            "threat_peak": intensity,
            "net_aversive": net_aversive,
            "impulses": sent,
        }

    def sustain(self, distress: float) -> dict:
        """Tonic arm — ongoing damage holds the catecholamine tone up.

        The phasic burst in :meth:`relay_error` is the onset; this is
        the condition. While fault sites stay active the lamina-I arm
        keeps a modest NE drive proportional to aggregate distress,
        self-scaled by her live NE level each call — an already
        aroused system absorbs less, so the tone settles where her
        chemistry puts it rather than being driven to a fixed level.
        When the faults heal the calls stop and the level decays on
        its own timescale: recovery is chemistry's job, not a flag's.
        """
        intensity = min(max(float(distress), 0.0), 1.0)
        if intensity <= _EPSILON:
            return {"impulses": []}
        levels = self._levels()
        sent: list[tuple[int, float]] = []
        self._push(CHEM_NOREPINEPHRINE, 0.01 * intensity, levels, sent)
        return {"impulses": sent}

    @staticmethod
    def _verified(presence: SensorPresence | None, name: str) -> bool:
        """Fail-closed sensor gate — same as the daemon's sensor
        bits: no presence report means nothing is claimed to be
        measured, and absence of a sensor is not evidence."""
        return presence is not None and presence.channel_verified(name)

    def _sympathetic_arm(
        self,
        body: BodyState,
        presence: SensorPresence | None,
        levels: dict[str, float],
        sent: list,
    ) -> tuple[list[str], float]:
        """Lamina-I arm: threat + arousal channels from body state.

        Returns the cue names that fired and the peak intensity —
        the caller hands both to the CeA low road as one US."""
        threats: list[str] = []
        peak = self._drive_channels(body, threats, levels, sent)
        peak = max(peak, self._power_thermal_channels(body, presence, threats))
        return threats, peak

    def _drive_channels(
        self,
        body: BodyState,
        threats: list[str],
        levels: dict[str, float],
        sent: list,
    ) -> float:
        """Heat, overload, and effort — the catecholamine drive cues.

        Returns this group's peak threat intensity (0 when nothing fired)."""
        peak = 0.0
        # Heat — the canonical interoceptive threat. The cue goes to
        # the CeA low road; the source-level arm adds an LC alerting
        # pulse (afferents drive the catecholamine groups directly).
        if body.cpu_temp_c > 65.0:
            i = _intensity(body.cpu_temp_c, 65.0, 20.0)
            threats.append("body:heat")
            peak = max(peak, i)
            self._push(CHEM_NOREPINEPHRINE, 0.003 * i, levels, sent)
        # Sustained overload engages the sympathetic arousal arm.
        if body.stress_load > 1.0:
            i = _intensity(body.stress_load, 1.0, 0.5)
            threats.append("body:overload")
            peak = max(peak, i)
            self._push(CHEM_NOREPINEPHRINE, 0.004 * i, levels, sent)
        elif body.stress_load > 0.5:
            # Effort is sustainable work — LC drive, no threat cue.
            i = _intensity(body.stress_load, 0.5, 0.5)
            self._push(CHEM_NOREPINEPHRINE, 0.003 * i, levels, sent)
        return peak

    def _power_thermal_channels(
        self,
        body: BodyState,
        presence: SensorPresence | None,
        threats: list[str],
    ) -> float:
        """Energy and thermoregulatory cues — evidence forwarded to the
        low road without direct chemical drive.

        Returns this group's peak threat intensity (0 when nothing fired)."""
        peak = 0.0
        # Energy reserve below threshold off external supply → survival cue.
        if not body.on_ac_power and body.energy_reserve < 0.30:
            i = _intensity(0.30 - body.energy_reserve, 0.0, 0.30)
            threats.append("body:energy_reserve")
            peak = max(peak, i)
        # Cooling failure: hot body, cooling response silent (sensor-gated —
        # absence of a sensor is not evidence of failure).
        if (
            self._verified(presence, "fan PWM")
            and body.thermoregulatory_effort < 0.05
            and body.cpu_temp_c > 80.0
        ):
            threats.append("body:cooling_failure")
            peak = max(peak, _intensity(body.cpu_temp_c, 80.0, 10.0))
        elif (
            self._verified(presence, "fan PWM")
            and body.thermoregulatory_effort > 0.3
            and body.cpu_temp_c > 75.0
        ):
            threats.append("body:thermal_strain")
            peak = max(
                peak,
                min(
                    _intensity(body.thermoregulatory_effort, 0.3, 0.7),
                    _intensity(body.cpu_temp_c, 75.0, 15.0),
                ),
            )
        return peak

    def _parasympathetic_arm(
        self,
        body: BodyState,
        presence: SensorPresence | None,
        levels: dict[str, float],
        sent: list,
    ) -> None:
        """Measured rest withdraws the arousal systems' tone."""
        rested = self._verified(presence, "cpuidle state counters") and body.rest > 0.7
        if rested:
            self._push(CHEM_NOREPINEPHRINE, -0.002, levels, sent)
            self._push(CHEM_OREXIN, -0.001, levels, sent)
            self._push(CHEM_HISTAMINE, -0.001, levels, sent)
