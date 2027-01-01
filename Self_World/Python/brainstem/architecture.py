"""Sleep architecture — the structural machinery of sleep.

Contains the standalone subsystems that implement sleep architecture:
the ultradian cycle tracker, synaptic homeostasis downscaler, and
hippocampal replay. These are pure subsystems with no dependency on
InnerLife — they operate on the concept network and sleep stage
enum directly, and are tested independently.

Recent findings (2024-2025):
- Sleep microstructure: pupil-linked substates organize memory replay
  (Nature, 2024) — contracted pupil substates replay recent memories,
  dilated pupil substates replay previous memories. Genesis currently
  models replay as a unified process; this microstructure could be
  added as a refinement for selective consolidation.
- NE-driven glymphatic clearance: infraslow LC NE oscillations drive
  vasomotion and CSF flow during NREM sleep (Cell, 2025). This is
  consistent with Genesis's neurochemical model (NE suppression during
  sleep enables clearance).
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field

from Inner_World.Python.brain_waves import SleepStage
from Self_World.Python.temporal_lobe.concepts import ConceptNetwork, RelationType


def _finite_or(value: float, default: float) -> float:
    """Return finite floats; malformed/non-finite inputs use ``default``."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


__all__ = [
    "REPLAY_COMPRESSION",
    "ChemistrySleepTracker",
    "HippocampalReplay",
    "ReplayItem",
    "SleepCycleTracker",
    "SynapticDownscaler",
]

# ─── 90-minute ultradian sleep cycle ──────────────────────────────
#
# Stage progression within each ~90-minute cycle:
#   N1 → N2 → N3 → N2 → REM
# The first cycle has more N3 (deep sleep); later cycles have more REM.
# (Carskadon & Dement, 2011; Diekelmann & Born, 2010)

# The ordered stages within a single ultradian cycle.
_CYCLE_STAGES: tuple[SleepStage, ...] = (
    SleepStage.N1,
    SleepStage.N2,
    SleepStage.N3,
    SleepStage.N2,
    SleepStage.REM,
)


@dataclass(slots=True)
class SleepCycleTracker:
    """Tracks the 90-minute ultradian NREM-REM sleep cycle progression.

    Human sleep is organised into 4-6 cycles per night, each lasting
    roughly 90 minutes. Within each cycle the sleep architecture
    follows a stereotyped descent and ascent:

        N1 → N2 → N3 → N2 → REM

    The first half of the night is dominated by slow-wave sleep (N3),
    while REM duration grows across successive cycles — the first
    cycle's REM may be only ~10 minutes, increasing to ~30 minutes in
    later cycles. Conversely, N3 is longest in the first cycle
    (~20-40 min) and shortens thereafter (Carskadon & Dement, 2011;
    Diekelmann & Born, 2010).

    The tracker advances in subjective time via :meth:`advance`. Stage
    durations vary by cycle number to reproduce the well-known
    redistribution of N3 and REM across the night.

    In nap mode (``nap=True``), the cycle is limited to light sleep
    (N1→N2) only — no N3 deep consolidation (no synaptic downscaling,
    no hippocampal replay) and no REM (no emotional processing). This
    models a short rest: light consolidation via N2 sleep spindles
    (hippocampal→neocortical transfer) without the heavy systems
    consolidation of N3 or the emotional processing of REM. It wakes
    after the N2 period ends rather than continuing into deep sleep.
    """

    cycle_number: int = 1  # 1-based; increments after each REM
    current_stage: SleepStage = SleepStage.N1
    _stage_slot: int = 0  # 0-based index into _CYCLE_STAGES
    time_in_stage: float = 0.0  # subjective seconds in the current stage
    time_in_cycle: float = 0.0  # subjective seconds in the current cycle
    cycles_completed: int = 0  # full N1→REM cycles finished
    nap: bool = False  # light sleep only (N1→N2, no N3/REM)

    # ── Stage duration model ──────────────────────────────────────

    @staticmethod
    def _stage_durations(cycle: int) -> dict[SleepStage, float]:
        """Return target durations (seconds) for each stage in a cycle.

        Durations vary with cycle number to model the well-documented
        shift from deep-sleep-dominant early cycles to REM-dominant
        later cycles:

        - **N1**: ~5 min, roughly constant across cycles.
        - **N2**: ~15 min in the first cycle, increasing slightly in
          later cycles (N2 grows as N3 shrinks).
        - **N3**: ~40 min in cycle 1, decreasing toward ~10 min by
          cycle 5+ (deep sleep front-loaded).
        - **REM**: ~10 min in cycle 1, increasing toward ~30 min by
          cycle 5+ (REM back-loaded).

        The second N2 (the ascent back toward REM) is shorter than the
        first N2, matching polysomnographic observations.
        """
        # N1 — brief transition, ~5 min, stable.
        n1 = 300.0
        # N2 (descent) — grows slightly in later cycles.
        n2_descent = 900.0 + min(cycle - 1, 4) * 60.0  # 15 → 19 min
        # N3 — front-loaded: longest early, shortest late.
        n3 = max(600.0, 2400.0 - (cycle - 1) * 450.0)  # 40 → 10 min
        # N2 (ascent) — shorter than the descent N2.
        # Computed in _stage_duration() for slot 3, not stored here
        # because the dict can only hold one N2 value.
        # REM — back-loaded: shortest early, longest late.
        rem = 600.0 + min(cycle - 1, 4) * 360.0  # 10 → 30 min
        return {
            SleepStage.N1: n1,
            SleepStage.N2: n2_descent,  # used for the first N2 slot
            SleepStage.N3: n3,
            # The second N2 slot uses n2_ascent; we disambiguate by
            # position in the cycle (handled in advance()).
            SleepStage.REM: rem,
        }

    def _stage_duration(self, stage: SleepStage, slot: int) -> float:
        """Duration for *stage* at cycle position *slot* (0-based index
        into ``_CYCLE_STAGES``).

        The two N2 slots (index 1 and 3) have different durations: the
        descent N2 is longer, the ascent N2 shorter.
        """
        durations = self._stage_durations(self.cycle_number)
        if stage is SleepStage.N2 and slot == 3:
            # Ascent N2 — shorter.
            n2_descent = durations[SleepStage.N2]
            return max(300.0, n2_descent * 0.4)
        return durations[stage]

    # ── Progression ───────────────────────────────────────────────

    @property
    def _nap_complete(self) -> bool:
        """Whether a nap cycle has finished (N1→N2 done, no N3/REM)."""
        return self.nap and self._stage_slot >= 2

    @property  # noqa: V106 — wired: sleep/wake_cycle.py nap-end check + tests
    def nap_complete(self) -> bool:
        """Public read of :attr:`_nap_complete` for the sleep watcher."""
        return self._nap_complete

    def advance(self, dt: float) -> SleepStage:  # noqa: V105 — wired: tests/python/test_sleep.py cycle progression
        """Advance the cycle by *dt* subjective seconds.

        Progresses through the current stage and transitions to the
        next stage (or starts a new cycle after REM) when the stage
        duration is reached. Returns the (possibly new) current stage.

        In nap mode, the cycle stops after N2 (slot 1) — it does not
        descend into N3 or REM. The caller detects the end of the nap
        via :attr:`_nap_complete` and can trigger a wake.

        Args:
            dt: Elapsed subjective time in seconds (must be ≥ 0).
        """
        if dt <= 0.0:
            return self.current_stage

        self.time_in_stage += dt
        self.time_in_cycle += dt

        # Consume elapsed time across as many stages as needed. A
        # single large dt may span multiple stage transitions; the
        # surplus time carries forward into the next stage rather
        # than being discarded.
        while True:
            slot = self._stage_slot
            duration = self._stage_duration(self.current_stage, slot)

            if self.time_in_stage < duration:
                break

            # In nap mode, stop after N2 — don't descend into N3.
            # The nap is light sleep only (N1→N2). The caller detects
            # the end via _nap_complete and triggers a wake.
            if self.nap and slot + 1 >= 2:
                # Clamp to the end of N2 — don't carry surplus into N3.
                # Keep the active stage/slot consistent; completion is
                # represented by the slot boundary, not by pretending the
                # current stage is N3.
                self.time_in_stage = duration
                self.time_in_cycle = sum(
                    self._stage_duration(s, i) for i, s in enumerate(_CYCLE_STAGES[:2])
                )
                self._stage_slot = 2  # boundary immediately after N2
                break

            # Transition to the next stage in the cycle.
            if slot + 1 < len(_CYCLE_STAGES):
                self._stage_slot = slot + 1
                self.current_stage = _CYCLE_STAGES[slot + 1]
                self.time_in_stage -= duration
            else:
                # REM finished — a full cycle is complete.
                self.cycles_completed += 1
                self.cycle_number += 1
                self._stage_slot = 0
                self.current_stage = SleepStage.N1
                self.time_in_stage -= duration
                # The surplus carries into the new cycle's time.
                self.time_in_cycle = self.time_in_stage
                # If the surplus is large enough to span into the new
                # cycle, keep consuming; otherwise we're done.
                if self.time_in_stage < self._stage_duration(self.current_stage, 0):
                    break

        return self.current_stage

    @property
    def cycle_progress(self) -> float:
        """Fraction of the current cycle elapsed, in [0, 1)."""
        total = sum(self._stage_duration(s, i) for i, s in enumerate(_CYCLE_STAGES))
        if total <= 0.0:
            return 0.0
        return min(0.9999, self.time_in_cycle / total)

    @property
    def stage_progress(self) -> float:
        """Fraction of the current stage elapsed, in [0, 1)."""
        if self._nap_complete:
            return 1.0
        duration = self._stage_duration(self.current_stage, self._stage_slot)
        if duration <= 0.0:
            return 0.0
        return min(0.9999, self.time_in_stage / duration)

    def reset(self) -> None:
        """Reset the tracker to the start of cycle 1 (N1)."""
        self.cycle_number = 1
        self.current_stage = SleepStage.N1
        self._stage_slot = 0
        self.time_in_stage = 0.0
        self.time_in_cycle = 0.0

    def describe(self) -> str:  # noqa: V105 — wired: tests/python/test_sleep.py cycle readout
        """Human-readable description of the cycle state."""
        return (
            f"[sleep-cycle] cycle {self.cycle_number}, "
            f"stage {self.current_stage.value.upper()} "
            f"({self.stage_progress:.0%} of stage, "
            f"{self.cycle_progress:.0%} of cycle, "
            f"{self.cycles_completed} completed)"
        )


# ─── Chemistry-observed sleep staging ─────────────────────────────
#
# The daemon's sleep-wake network (Self_World/Rust/state/sleep_network.rs)
# owns the sleep/wake boundary and the NREM/REM flip: its REM-on
# population produces the emergent ~90-minute ultradian rhythm, its
# LC–VLPO switch decides sleep vs wake, and its homeostat integrates
# adenosine into Process S. Python must not run a parallel clock for
# any of that — the two sides would disagree, and the clock would be
# the wrong model anyway.
#
# What the daemon does NOT expose is NREM *depth* — its stage() only
# distinguishes nrem from rem. Depth is *scored* here from measured
# neuromodulators, the way a hypnogram is scored from EEG: a readout,
# not a dynamical system. There is deliberately no Python-side
# integrator — the chemicals and sleep_pressure are themselves ODE
# states in the daemon, already temporally filtered by the body's own
# kinetics. Stage inertia comes from hysteresis bands and minimum
# dwells — the same mechanism epoch-based sleep scoring uses — not
# from a second filter that could drift from the body's.
#
#   - Process S (sleep_pressure, adenosine) is the depth drive. It is
#     high at sleep onset and discharges across the night, so N3
#     emerges front-loaded and late sleep lightens — no timer needed.
#   - GABA maintains NREM; ACh, norepinephrine, orexin, histamine and
#     cortisol are wake/REM-ward and lighten the stage.
#   - Melatonin supports sleep maintenance.

#: Hysteresis bands on the instantaneous depth score [0, 1].
#: Enter N3 above _N3_ENTER, leave below _N3_EXIT; enter N1 below
#: _N1_ENTER, leave above _N1_EXIT; N2 is the middle band.
_N3_ENTER: float = 0.55
_N3_EXIT: float = 0.42
_N1_ENTER: float = 0.26
_N1_EXIT: float = 0.38

#: Minimum dwell (s) per reported stage — a second layer of inertia
#: against boundary chatter the integrator alone might pass.
_MIN_STAGE_DWELL: dict[SleepStage, float] = {
    SleepStage.N1: 30.0,
    SleepStage.N2: 90.0,
    SleepStage.N3: 120.0,
    SleepStage.REM: 60.0,
}

#: Sleep onset is always N1 biologically — the descent begins at the
#: lightest stage. The grace holds N1 for the first minutes of an
#: episode unless depth is already extreme (exhausted onset).
_ONSET_N1_SECONDS: float = 240.0
_ONSET_N1_DEPTH_ESCAPE: float = 0.72

#: After a REM episode ends, sleep re-descends through light stages
#: before deepening again — a brief N1/N2 grace mirrors the hypnogram.
_POST_REM_GRACE_SECONDS: float = 120.0
_POST_REM_N3_ESCAPE: float = 0.78

#: A nap is ~20 minutes of light sleep (N1+N2) — matching the old
#: tracker's N1(300s)+N2(900s) cycle, but measured from observed
#: stages rather than a fixed clock.
_NAP_LIGHT_SECONDS: float = 1200.0

#: Typical stage/cycle dwells used only for the progress readouts
#: (wake-readiness messaging, describe()). They are descriptive, not
#: authoritative — the tracker never advances on them.
_TYPICAL_STAGE_DWELL: dict[SleepStage, float] = {
    SleepStage.N1: 300.0,
    SleepStage.N2: 900.0,
    SleepStage.N3: 1200.0,
    SleepStage.REM: 900.0,
}
_TYPICAL_CYCLE_SECONDS: float = 5400.0  # ~90-minute ultradian cycle


def _clamp01(value: float) -> float:
    """Clamp to [0, 1], mapping non-finite input to 0.5 (neutral)."""
    if not math.isfinite(value):
        return 0.5
    return max(0.0, min(1.0, value))


class ChemistrySleepTracker:
    """Sleep staging observed from the body's measured chemistry.

    Companion to :class:`SleepCycleTracker` — same public surface for
    consumers (``current_stage``, ``cycles_completed``, ``cycle_number``,
    ``nap_complete``, ``time_in_stage``, ``time_in_cycle``,
    ``stage_progress``, ``cycle_progress``, ``describe``, ``reset``) but
    driven by *observed* state instead of a fixed-duration clock:

    - ``phase`` comes from the daemon's sleep-wake network — "rem"
      means its REM-on population fired (the same biology Rust
      integrates), so REM timing is never re-invented here.
    - NREM depth (N1/N2/N3) is derived from measured neuromodulators
      via a leaky-integrated depth propensity with hysteresis —
      Process S discharge gives the across-night N3→N2→N1 lightening
      for free.
    - ``cycles_completed`` counts observed REM episodes (REM→NREM
      transitions), not clock slots.
    - ``nap_complete`` fires after ~20 minutes of observed light
      sleep, matching the old N1+N2 nap length.

    Call :meth:`observe` once per metronome tick while asleep.
    """

    def __init__(self, nap: bool = False) -> None:
        self.cycle_number: int = 1
        self.current_stage: SleepStage = SleepStage.N1
        self.time_in_stage: float = 0.0
        self.time_in_cycle: float = 0.0
        self.cycles_completed: int = 0
        self.nap: bool = nap

        # The instantaneous depth score from the last observation —
        # kept for persistence/introspection only; staging reads it
        # fresh each tick, never integrates it.
        self._depth: float = 0.35
        self._prev_phase: str = ""
        self._post_rem_grace: float = 0.0
        self._light_dwell: float = 0.0
        # Total observed time this sleep episode — drives the onset
        # N1 grace. Unlike time_in_cycle it never resets on REM
        # offsets, so the grace fires only at true sleep onset.
        self._episode_time: float = 0.0
        # Dwell of the stage most recently left, for the transition
        # callback's dt argument.
        self.last_stage_change_dwell: float = 0.0  # noqa: V101 — read by sleep/inner_life.py transition callback

    # ── Observation ────────────────────────────────────────────────

    def observe(  # noqa: V105 — wired: sleep/inner_life.py sleep-cycle tick
        self,
        *,
        phase: str,
        arousal: float,
        sleep_pressure: float,
        chemicals: dict[str, float] | None,
        dt: float,
        nrem_depth: float | None = None,
    ) -> SleepStage:
        """Advance the tracker by *dt* seconds of observed state.

        Args:
            phase: The daemon's phase name ("nrem", "rem", "sleeping",
                or anything else — treated as the lightest stage).
            arousal: The summary's arousal level [0, 1].
            sleep_pressure: The home's Process-S discharge gauge
                (``CoreState.sleep_pressure``, h/H_MAX) [0, 1].
            chemicals: Effective chemical levels (``CoreState.chemicals``)
                or None when the body can't be read — the depth target
                then falls back to arousal bands.
            dt: Elapsed seconds since the previous observation.
            nrem_depth: The daemon's own NREM-depth propensity
                (``CoreState.nrem_depth``, snapshot v2+) — a continuous
                readout of the sleep network's ODE state. When present
                it *is* the depth score; the chemical computation below
                is only the fallback for v1 daemons and tests.

        Returns the (possibly nap-capped) current stage.
        """
        dt = max(0.0, _finite_or(dt, 0.0))
        phase = (phase or "").lower()
        arousal = _clamp01(_finite_or(arousal, 0.5))

        # ── Cycle bookkeeping on phase transitions ──────────────
        # A completed cycle is a NREM episode followed by its REM
        # episode; the count lands when REM ends and NREM resumes —
        # the same point the old clock incremented.
        if self._prev_phase == "rem" and phase != "rem":
            self.cycles_completed += 1
            self.cycle_number = self.cycles_completed + 1
            self.time_in_cycle = 0.0
            self._post_rem_grace = _POST_REM_GRACE_SECONDS
        self._prev_phase = phase
        if self._post_rem_grace > 0.0:
            self._post_rem_grace = max(0.0, self._post_rem_grace - dt)

        # ── Raw stage target ─────────────────────────────────────
        raw = self._raw_target(phase, arousal, sleep_pressure, chemicals, nrem_depth)

        # ── Minimum dwell — block flicker across boundaries ──────
        if raw is not self.current_stage:
            dwell = _MIN_STAGE_DWELL.get(self.current_stage, 0.0)
            if self.time_in_stage < dwell:
                raw = self.current_stage

        # ── Nap cap: light sleep only ────────────────────────────
        stage = raw
        if self.nap and (stage is SleepStage.N3 or not stage.is_nrem):
            stage = SleepStage.N2

        # ── Bookkeeping ──────────────────────────────────────────
        if stage is not self.current_stage:
            self.last_stage_change_dwell = self.time_in_stage  # noqa: V101 — read by sleep/inner_life.py
            self.current_stage = stage
            self.time_in_stage = 0.0
        self.time_in_stage += dt
        self.time_in_cycle += dt
        self._episode_time += dt
        if self.nap and stage in (SleepStage.N1, SleepStage.N2):
            self._light_dwell += dt
        return stage

    # ── Stage derivation ───────────────────────────────────────────

    def _raw_target(
        self,
        phase: str,
        arousal: float,
        sleep_pressure: float,
        chemicals: dict[str, float] | None,
        nrem_depth: float | None = None,
    ) -> SleepStage:
        """The chemistry-derived stage before dwell/cap adjustments."""
        if phase == "rem" or (phase == "sleeping" and arousal > 0.50):
            return SleepStage.REM
        if phase in ("nrem", "sleeping"):
            # The daemon's own depth readout when the snapshot carries
            # it (v2+): a continuous function of the sleep network's
            # ODE state. Otherwise score the measured chemistry — the
            # same signals the ODE integrates, one projection up.
            if nrem_depth is not None and math.isfinite(nrem_depth):
                self._depth = _clamp01(nrem_depth)
            else:
                self._depth = self._depth_target(arousal, sleep_pressure, chemicals)
            stage = self._depth_to_stage()
            # Onset grace: sleep always descends through N1 first,
            # unless the body is already at extreme depth.
            if self._episode_time < _ONSET_N1_SECONDS and self._depth < _ONSET_N1_DEPTH_ESCAPE:
                return SleepStage.N1
            # Post-REM grace: re-descent through light stages before
            # N3 is reachable again.
            if self._post_rem_grace > 0.0:
                if self._depth >= _POST_REM_N3_ESCAPE:
                    return stage
                return SleepStage.N2 if self._depth >= _N1_EXIT else SleepStage.N1
            return stage
        # Awake-side or unrecognized phase while the tracker is alive
        # (wake desync): the lightest stage is the honest report.
        return SleepStage.N1

    def _depth_target(
        self,
        arousal: float,
        sleep_pressure: float,
        chemicals: dict[str, float] | None,
    ) -> float:
        """Map measured neuromodulators onto a slow-wave propensity.

        Directional weights follow the known sleep pharmacology:
        Process S (sleep_pressure, adenosine) and GABAergic tone drive
        depth; cholinergic, aminergic, orexinergic, histaminergic and
        glucocorticoid tone oppose it; melatonin supports sleep. The
        weights are first-order literature values, not fitted
        parameters — the *structure* (measured state → propensity →
        integrated stage) is the model; exact coefficients are
        deliberately conservative.
        """
        if chemicals is None:
            # No body read (offline/tests): arousal bands, same
            # boundaries _sleep_stage_from_summary uses.
            if arousal <= 0.20:
                return 0.85
            if arousal <= 0.35:
                return 0.50
            return 0.22

        def chem(name: str, default: float) -> float:
            """Chem.

            Args:
                name: The name to identify the target.
                default: The default.
            """
            return _clamp01(_finite_or(chemicals.get(name, default), default))

        pressure = _clamp01(_finite_or(sleep_pressure, 0.0))
        target = (
            0.30 * pressure
            + 0.18 * chem("adenosine", 0.20)
            + 0.20 * chem("gaba", 0.50)
            + 0.08 * chem("melatonin", 0.10)
            - 0.14 * chem("acetylcholine", 0.35)
            - 0.08 * chem("norepinephrine", 0.30)
            - 0.04 * chem("orexin", 0.30)
            - 0.04 * chem("histamine", 0.30)
            - 0.08 * chem("cortisol", 0.0)
            - 0.05 * arousal
        )
        return _clamp01(target)

    def _depth_to_stage(self) -> SleepStage:
        """Map the integrated depth propensity to a stage, with hysteresis."""
        d = self._depth
        current = self.current_stage
        if d >= _N3_ENTER or (current is SleepStage.N3 and d >= _N3_EXIT):
            return SleepStage.N3
        if d <= _N1_ENTER or (current is SleepStage.N1 and d <= _N1_EXIT):
            return SleepStage.N1
        return SleepStage.N2

    # ── Bookkeeping surface (consumer-compatible) ──────────────────

    @property  # noqa: V106 — wired: sleep/wake_cycle.py nap-end check
    def nap_complete(self) -> bool:
        """Whether the nap's light cycle has completed (~20 min N1+N2)."""
        return self.nap and self._light_dwell >= _NAP_LIGHT_SECONDS

    @property
    def stage_progress(self) -> float:
        """Fraction of a *typical* dwell elapsed in the current stage."""
        typical = _TYPICAL_STAGE_DWELL.get(self.current_stage, 900.0)
        if typical <= 0.0:
            return 0.0
        return min(0.9999, self.time_in_stage / typical)

    @property
    def cycle_progress(self) -> float:
        """Fraction of a *typical* cycle elapsed."""
        if _TYPICAL_CYCLE_SECONDS <= 0.0:
            return 0.0
        return min(0.9999, self.time_in_cycle / _TYPICAL_CYCLE_SECONDS)

    def reset(self) -> None:
        """Reset episode state, keeping the cumulative cycle count."""
        self.cycle_number = self.cycles_completed + 1
        self.current_stage = SleepStage.N1
        self.time_in_stage = 0.0
        self.time_in_cycle = 0.0
        self._depth = 0.35
        self._prev_phase = ""
        self._post_rem_grace = 0.0
        self._light_dwell = 0.0
        self._episode_time = 0.0
        self.last_stage_change_dwell = 0.0  # noqa: V101 — read by sleep/inner_life.py

    def describe(self) -> str:  # noqa: V105 — wired: sleep/inner_life.py status line
        """Human-readable description of the observed state."""
        return (
            f"[sleep-cycle] cycle {self.cycle_number}, "
            f"stage {self.current_stage.value.upper()} "
            f"({self.stage_progress:.0%} of typical stage, "
            f"{self.cycle_progress:.0%} of typical cycle, "
            f"{self.cycles_completed} completed)"
        )


# ─── Synaptic Homeostasis Hypothesis (SHY) ────────────────────────
#
# The Synaptic Homeostasis Hypothesis (Tononi & Cirelli, 2003, 2006,
# 2014) proposes that wakefulness potentiates synapses (a net increase
# in synaptic strength from learning and neural activity) and that the
# primary function of slow-wave sleep is to renormalise — downscale —
# synaptic strengths back toward a baseline. This prevents synaptic
# saturation, restores the capacity for learning, and reduces the
# metabolic cost of sustained strong connections.


#: Minimum efficacy of a live synapse under SHY renormalisation.
#: Downscaling asymptotes edges toward this floor instead of zero —
#: a weak association that survives the night can still be
#: re-potentiated tomorrow, which is the point of homeostasis.
_SHY_WEIGHT_FLOOR: float = 0.01


@dataclass(slots=True)
class SynapticDownscaler:
    """Synaptic Homeostasis Hypothesis (SHY) downscaling mechanism.

    Models the accumulation of synaptic load during wakefulness and its
    renormalisation during N3 slow-wave sleep (Tononi & Cirelli, 2003,
    2006, 2014):

    - **Wakefulness** potentiates synapses — every learning event,
      concept activation, and neurochemical impulse increases a
      ``synaptic_load`` accumulator. This is the "price" the brain
      pays for being awake and learning.
    - **N3 (slow-wave sleep)** downscales all synaptic strengths
      (concept-connection weights) by a small amount per tick,
      proportional to the accumulated load. The downscaling is
      *homeostatic*: stronger connections are reduced more (the
      reduction is proportional to the current weight), which prevents
      the strongest synapses from dominating and restores signal-to-
      noise for the next waking period.
    - After downscaling, the synaptic load decreases, completing the
      homeostatic loop: wake potentiates → sleep renormalises.

    The total downscaling applied and a bounded history of load values
    are tracked for introspection.

    Thread safety: ``accumulate_synaptic_load`` may be called from
    external threads (waking cognition) while ``downscale_during_n3``
    runs in the background sleep thread. A lock guards the shared
    ``synaptic_load`` field.
    """

    synaptic_load: float = 0.0  # accumulated during wakefulness [0, ∞)
    total_downscaling: float = 0.0  # cumulative weight removed during N3
    # The body's homeostatic sleep pressure (Process S — adenosine),
    # fed in from the daemon's CoreState each sleep tick by the mind.
    # The SHY discharge rate is driven by sleep pressure (Tononi &
    # Cirelli, 2014): even when the cognitive load accumulator is
    # quiet, a body that still needs sleep renormalises faster.
    body_pressure: float = 0.0
    # Bounded history of synaptic load snapshots for introspection.
    load_history: deque[float] = field(default_factory=lambda: deque(maxlen=200))

    def accumulate_synaptic_load(  # noqa: V105 — wired: sleep/inner_life.py + frontal_lobe/conversation.py load feed
        self, amount: float
    ) -> None:
        """Accumulate synaptic load during wakefulness.

        Wakefulness potentates synapses through learning, concept
        activation, and impulse activity. Each such event increases
        the synaptic load — the "sleep pressure" that N3 will later
        renormalise (Tononi & Cirelli, 2014).

        Args:
            amount: The load increment (≥ 0). Typical small per-event
                values are ~0.01-0.05.
        """
        if amount > 0.0:
            self.synaptic_load += amount

    def downscale_during_n3(  # noqa: V105 — wired: sleep/inner_life.py N3 tick + tests
        self, network: ConceptNetwork, dt: float
    ) -> float:
        """Downscale synaptic strengths during N3 slow-wave sleep.

        Implements the SHY renormalisation: every connection weight in
        the concept network is reduced by an amount proportional to
        (a) the accumulated synaptic load and (b) the current weight
        itself — so stronger synapses are downscaled more, preventing
        the strongest connections from saturating and dominating
        (Tononi & Cirelli, 2006, 2014).

        After downscaling, the synaptic load is reduced proportionally,
        modelling the homeostatic resolution of sleep pressure.

        Args:
            network: The concept network whose edge weights to
                renormalise.
            dt: Elapsed subjective time in seconds.

        Returns:
            The total weight reduction applied this call.
        """
        # The effective load is the greater of the cognitive
        # accumulator and the body's own sleep pressure (Process
        # S, scaled onto the load axis). Borbély's two-process
        # model makes S the master signal for SWS depth; SHY makes
        # the same pressure drive the downscaling rate. A body
        # that still needs sleep renormalises even when the
        # cognitive load tally is thin.
        effective_load = max(self.synaptic_load, 4.0 * self.body_pressure)
        if dt <= 0.0 or effective_load <= 0.0:
            return 0.0

        # Downscaling rate per second, gated by effective load.
        # A higher load → faster renormalisation, but bounded so a
        # single tick never strips the network.
        rate = min(0.05, 0.01 * effective_load)

        total_removed = 0.0
        for edge in network.edges:
            # A live synapse has a minimum efficacy: SHY scales
            # weights *toward* the baseline, it does not erase
            # them. Without the floor the proportional term is an
            # unbounded ratchet — every N3 multiplies every weak
            # edge toward zero, so a thin association that should
            # survive the night silently approaches deletion.
            # Edges at or under the floor have already yielded all
            # renormalisation can take; a weight of exactly zero
            # stays zero (nothing here resurrects a pruned edge).
            if edge.weight <= _SHY_WEIGHT_FLOOR:
                continue
            # Proportional downscaling: stronger synapses lose more.
            # This is the core of SHY — renormalisation that preserves
            # relative ordering while reducing absolute strengths.
            reduction = min(
                rate * dt * edge.weight,
                edge.weight - _SHY_WEIGHT_FLOOR,
            )
            edge.weight -= reduction
            total_removed += reduction

        # Resolve synaptic load: downscaling consumes sleep pressure.
        # The load decreases by the same rate, completing the
        # homeostatic loop (wake potentiates → sleep renormalises).
        self.synaptic_load = max(0.0, self.synaptic_load - rate * dt)
        self.total_downscaling += total_removed

        # Record a load snapshot for history.
        self.load_history.append(self.synaptic_load)
        return total_removed

    def get_synaptic_load(self) -> float:  # noqa: V105 — wired: sleep/inner_life.py load readout
        """Return the current accumulated synaptic load."""
        return self.synaptic_load

    def describe(self) -> str:  # noqa: V105 — wired: sleep/inner_life.py status line
        """Human-readable description of the downscaling state."""
        return (
            f"[shy] synaptic load {self.synaptic_load:.3f}, "
            f"total downscaling {self.total_downscaling:.3f}"
        )


# ─── Hippocampal replay during sleep ──────────────────────────────
#
# During N3 slow-wave sleep, hippocampal sharp wave-ripples drive the
# compressed replay of recent experiences (~20x faster than real-time).
# Replay strengthens the connections between co-active concepts and
# transfers information from hippocampal to neocortical representation
# (systems consolidation).
# (Wilson & McNaughton, 1994; Stickgold, 2005; Diekelmann & Born, 2010)
#
# Replay compression factor — a 10-second experience replays in ~0.5 s.
# Literature cites 10-20× compression (Wilson & McNaughton, 1994;
# Skaggs & McNaughton, 1996). Genesis uses 20×, which is within the
# accepted range. Some recent work suggests even faster compression
# in certain contexts, but 20× remains a reasonable default.
REPLAY_COMPRESSION = 20.0

# ─── Optional future enhancements ──────────────────────────────────
#
# Sleep microstructure (Nature, 2024):
# The recent discovery that NREM sleep has pupil-linked substates
# (contracted vs dilated) that differentially process recent vs previous
# memories could be incorporated as a refinement to the replay system.
# This would require tracking a "pupil state" variable during NREM and
# routing different replay queues based on state. Currently omitted for
# simplicity, but the architecture supports this extension.
#
# Sleep spindle model (Communications Biology, 2025):
# Recent work shows N2 sleep spindles form spiral waves that predict
# memory consolidation. Genesis currently treats N2 as a consolidation
# window without modeling individual spindle events. Spindle events
# could be added as discrete events during N2 that boost consolidation
# intensity for tagged memories, but this is not required for basic
# functionality.


@dataclass(slots=True)
class ReplayItem:
    """A queued experience sequence awaiting hippocampal replay.

    Each item captures an ordered sequence of concept IDs that were
    co-active during a recent waking experience, together with a
    salience weight that gates how strongly the replay strengthens
    the corresponding connections.
    """

    sequence: list[str]  # ordered concept IDs in the experience
    salience: float  # finite evidence weight for this experience
    replay_count: int = 0  # how many times this has been replayed
    queued_at: float = 0.0  # wall-clock time when queued


@dataclass(slots=True)
class HippocampalReplay:
    """Compressed sequence replay during N3 slow-wave sleep.

    During slow-wave sleep, hippocampal sharp wave-ripples (SWRs) drive
    the replay of recent experiences in compressed time — roughly 20x
    faster than the original experience (Wilson & McNaughton, 1994;
    Skaggs & McNaughton, 1996). Replay serves two consolidation
    functions (Stickgold, 2005; Diekelmann & Born, 2010):

    1. **Connection strengthening**: co-active concepts in the replayed
       sequence have their connections strengthened, reinforcing the
       associative structure of the experience.
    2. **Systems consolidation**: replay transfers the hippocampal
       (episodic) representation toward a neocortical (semantic)
       representation — modelled here by boosting concept confidence.

    The replay queue is populated during wakefulness via
    :meth:`queue_for_replay` and drained during N3 via
    :meth:`replay_during_n3`. Each SWR event triggers a replay burst.
    """

    # Queue of experience sequences awaiting replay (most recent last).
    _queue: deque[ReplayItem] = field(default_factory=lambda: deque(maxlen=50))
    # Total number of replay bursts performed.
    _replay_count: int = 0
    # Map of sequence-signature → replay count, for tracking which
    # experiences have been replayed and how many times. Bounded to
    # prevent unbounded growth over long runs — least-replayed entries
    # are evicted when the cap is reached.
    _replay_history: dict[str, int] = field(default_factory=dict)
    _REPLAY_HISTORY_MAX = 200

    def queue_for_replay(  # noqa: V105 — wired: sleep/inner_life.py + frontal_lobe/conversation.py replay queue
        self, experience_sequence: list[str], salience: float
    ) -> None:
        """Queue a recent experience for replay during N3 sleep.

        Called during wakefulness when a salient experience occurs
        (e.g. a learning event, a conversation, an insight). The
        sequence is an ordered list of concept IDs that were co-active
        during the experience. Higher salience experiences are replayed
        more times before being dropped from the queue.

        Args:
            experience_sequence: Ordered concept IDs in the experience.
            salience: Finite importance of the experience.
        """
        if not experience_sequence:
            return
        item = ReplayItem(
            sequence=list(experience_sequence),
            salience=_finite_or(salience, 0.0),
            queued_at=time.time(),
        )
        self._queue.append(item)

    def replay_during_n3(  # noqa: V105 — wired: sleep/inner_life.py N3 replay + tests
        self, network: ConceptNetwork, dt: float
    ) -> list[ReplayItem]:
        """Replay queued experience sequences during N3 sleep.

        Each call processes as many replay bursts as fit within *dt*
        subjective seconds, given the compressed replay timescale
        (``REPLAY_COMPRESSION``× faster than real-time). Each burst
        corresponds to one sharp wave-ripple event and replays a single
        queued sequence:

        - Strengthens the connections between consecutive (and nearby)
          co-active concepts in the sequence.
        - Boosts the confidence of the replayed concepts (systems
          consolidation — hippocampal→neocortical transfer).

        Sequences with higher salience survive more replays before
        being dropped; low-salience sequences are replayed once and
        discarded.

        Args:
            network: The concept network to strengthen during replay.
            dt: Elapsed subjective time in seconds.

        Returns:
            A list of the ``ReplayItem``s that were replayed this call.
        """

        if dt <= 0.0 or not self._queue:
            return []

        # Compressed replay budget: each second of N3 affords
        # REPLAY_COMPRESSION seconds of replayed experience. We model
        # each replay burst as taking ~0.5 s of compressed time, so the
        # number of bursts available is dt * REPLAY_COMPRESSION / 0.5.
        burst_duration_compressed = 0.5  # seconds of replayed experience
        max_bursts = max(0, int(dt * REPLAY_COMPRESSION / burst_duration_compressed))

        replayed: list[ReplayItem] = []
        for _ in range(max_bursts):
            if not self._queue:
                break
            item = self._queue[0]  # peek; don't pop yet
            self._replay_one(network, item, RelationType.RELATED_TO)
            item.replay_count += 1
            self._replay_count += 1
            replayed.append(item)

            # Signature for history tracking.
            sig = "→".join(item.sequence)
            self._replay_history[sig] = self._replay_history.get(sig, 0) + 1
            # Evict least-replayed entries if history grows too large.
            if len(self._replay_history) > self._REPLAY_HISTORY_MAX:
                sorted_items = sorted(self._replay_history.items(), key=lambda kv: kv[1])
                excess = len(self._replay_history) - self._REPLAY_HISTORY_MAX
                for key, _ in sorted_items[:excess]:
                    del self._replay_history[key]

            # High-salience items survive more replays; low-salience
            # items are dropped after one. The survival threshold scales
            # with salience: salience 1.0 → ~5 replays, salience 0.2 →
            # ~1 replay.
            survival = int(1 + item.salience * 4)
            if item.replay_count >= survival:
                self._queue.popleft()

        return replayed

    def _replay_one(
        self,
        network: ConceptNetwork,
        item: ReplayItem,
        relation_type: RelationType,
    ) -> None:
        """Replay a single experience sequence once.

        Strengthens connections between consecutive and near-by
        co-active concepts (Hebbian co-activation) and boosts concept
        confidence (systems consolidation).
        """
        seq = item.sequence
        n = len(seq)
        if n == 0:
            return

        # Strengthen connections between consecutive concepts (the
        # temporal order of the experience) and near-neighbours
        # (co-activation within a short window).
        for i in range(n):
            # Boost confidence of each replayed concept — systems
            # consolidation (hippocampal→neocortical transfer).
            concept = network.get_concept(seq[i])
            if concept is not None and concept.confidence < 1.0:
                concept.confidence = min(
                    1.0,
                    concept.confidence + 0.02 * item.salience,
                )

            # Strengthen edges to the next 1-2 concepts in the sequence.
            for j in range(i + 1, min(i + 3, n)):
                # Weight scales with salience and decays with temporal
                # distance in the sequence.
                distance = j - i
                weight = 0.15 * item.salience / distance
                network.add_edge(
                    seq[i],
                    seq[j],
                    relation_type,
                    weight,
                    origin="hippocampal-replay",
                )

    def get_replay_count(self) -> int:  # noqa: V105 — wired: sleep/inner_life.py replay tally
        """Return the total number of replay bursts performed."""
        return self._replay_count

    @property  # noqa: V106 — wired: sleep/inner_life.py replay-queue depth
    def queue_size(self) -> int:
        """Number of experience sequences awaiting replay."""
        return len(self._queue)

    @property  # noqa: V106 — wired: tests/python/test_sleep.py replay-signature readout
    def replay_history(self) -> dict[str, int]:
        """Map of sequence-signature → replay count."""
        return dict(self._replay_history)

    def describe(self) -> str:  # noqa: V105 — wired: sleep/inner_life.py status line
        """Human-readable description of the replay state."""
        text = f"[replay] {self._replay_count} bursts, {len(self._queue)} queued"
        if self._queue:
            oldest_age = time.time() - self._queue[0].queued_at
            if oldest_age > 0:
                text += f", oldest {oldest_age / 60:.0f}m"
        return text
