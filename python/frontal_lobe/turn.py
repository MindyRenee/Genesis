"""One cognitive turn as a dynamical system — not a pipeline.

A turn is one application of the transfer operator of her cognitive
dynamics to the current brain state and a new input:

    T = Φ_consolidate ∘ Φ_commit ∘ Φ_ignite ∘ Φ_gate ∘ Φ_sweep

Each Φ_phase is the restriction of the regional vector fields to that
phase's subspace of the turn state. The phases are not arbitrary
stages — they are the functional fields of one thalamocortical cycle
(Global Neuronal Workspace; Dehaene & Changeux 2011):

- **sweep** — the feedforward pass: local processors (temporal
  comprehension, occipital/parietal perception, predictive error,
  limbic labeling) compute their posteriors in parallel over the
  input. In the code their data dependencies are feedforward, so
  they evaluate in dependency order — the same sweep, serialized.
- **gate** — the automatic-commitment boundary. A sufficiently
  prepared response (early route) commits without full broadcast —
  the skilled/subliminal path that bypasses conscious access.
- **ignite** — workspace competition: broadcast candidates enter the
  global workspace, recur to a winner-take-all fixed point, and
  ignite. The recurrence lives inside ``GlobalWorkspace`` itself.
- **commit** — evidence integration to first passage: emotion/TOM,
  memory/reasoning/goal, then the drift-diffusion race accumulates
  evidence until a bound is crossed and a response is committed.
  The DDM lives in ``reasoning/drift_diffusion.py``.
- **consolidate** — the slow field: goal completion, reflection,
  narrative, Hebbian/STDP/TD plasticity, self-directed learning.
  These are the learning operators of the ~500 ms action-perception
  cycle's unconscious half — they run once per committed turn.

State space
-----------

Σ = ∏ᵢ Σᵢ is the product of regional posteriors carried through the
turn: comprehension, prediction, perception, prediction error,
emotion, user model, memory mode/context, reasoning results, goal,
deliberation accumulators, thought, response, assessment, semantic
facts, and the assembled ``CognitiveState``. ``TurnState`` is that
vector; every operator reads and writes named fields of it.

Timescale separation
--------------------

The turn is a singularly perturbed system: the fast field (one turn,
ε) carries input to commitment; the slow field (consolidation, δ,
with δ ≪ ε⁻¹ per unit time — plasticity accumulates across turns)
updates the same state after commitment. Because consolidation
operators have side effects (they learn, store, and potentiate),
they must apply exactly once per input — which is why the slow field
is a separate phase applied after the absorbing commitment, not an
iteration of the whole operator to convergence.

Termination
-----------

Commitment is absorbing: the run ends when the gate fires (automatic
commitment) or when the deliberate cycle produces the committed
response. ``Turn.committed`` records which boundary was crossed;
``turn_kind`` distinguishes ``automatic`` from ``deliberate`` — the
same distinction the DDM draws between fast guesses and accumulated
evidence.

Telemetry — the observables
---------------------------

The trajectory through Σ is measured, not hidden. ``trace`` records
one ``OperatorRecord`` per field evaluation: the operator's name,
its phase, its sojourn time τᵢ, and its key observables (workspace
summaries, DDM accumulators, timing breakdown). This is the same
measurement channel the rest of her mind uses — the ``timing`` dict
that stage-level DEBUG logs already emit, and the module-EEG sampler
(``brainstem.module_sampler``) that watches which subsystem is
firing. A dynamical system is defined by its state, its vector
field, and its observables; this module supplies all three.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class OperatorRecord:
    """One field evaluation — an observable of the turn's trajectory.

    Attributes:
        phase: the functional field that ran (sweep, gate, ignite,
            commit, consolidate).
        operator: the regional computation performed.
        sojourn_s: wall-clock time the operator occupied (τᵢ).
        observables: key readings the operator left on the state.
    """

    phase: str
    operator: str
    sojourn_s: float
    observables: dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnState:
    """Σ — the state vector of one cognitive turn.

    Named fields correspond to regional posteriors; ``None`` marks a
    field not yet computed by the sweep. ``committed`` and
    ``turn_kind`` are the absorbing-boundary readouts.
    """

    user_input: str
    raw_input: str = ""
    resolved_input: str = ""
    timing: dict[str, float] = field(default_factory=dict)
    t0: float = 0.0

    # sweep outputs — feedforward posteriors
    comprehension: Any = None
    learning_events: list = field(default_factory=list)
    prediction: Any = None
    recent_turns: list = field(default_factory=list)
    perception: Any = None
    prediction_error: Any = None

    # gate readout
    early_response: Any = None

    # commit outputs — the deliberate cycle's products
    emotion: Any = None
    brain_waves: Any = None
    user_model: Any = None
    damasio_feeling: Any = None
    memory_mode: Any = None
    memory_context: Any = None
    reasoning_results: Any = None
    goal: Any = None
    thought: Any = None
    ddm_result: Any = None
    workspace_item_summaries: Any = None
    response: str = ""
    self_monitor_repair_count: int = 0
    answer_assessment: Any = None
    semantic_facts: Any = None
    state: Any = None

    # absorbing boundary
    committed: bool = False
    turn_kind: str = ""


class Turn:
    """One application of the cognitive transfer operator.

    The engine (``FrontalLobe``) owns the regional computations; this
    class owns their order as fields of a single dynamical step and
    the measurement of that step. ``run()`` evaluates
    ``T = consolidate ∘ commit ∘ ignite ∘ gate ∘ sweep`` on the input,
    recording every field evaluation in ``trace``.
    """

    def __init__(self, engine: Any, user_input: str) -> None:
        self.engine = engine
        self.trace: list[OperatorRecord] = []
        self._state = TurnState(user_input=user_input)

    # -- observables -------------------------------------------------

    def observables(self) -> dict[str, Any]:
        """The measured trajectory: per-operator sojourn times and
        the turn's commitment readout — the observables h(x) of the
        dynamical system."""
        return {
            "turn_kind": self._state.turn_kind,
            "committed": self._state.committed,
            "total_s": self._state.timing.get("total", 0.0),
            "phases": {
                phase: sum(r.sojourn_s for r in self.trace if r.phase == phase)
                for phase in dict.fromkeys(r.phase for r in self.trace)
            },
            "operators": [r.operator for r in self.trace],
        }

    def _record(self, phase: str, operator: str, t0: float, **observations: Any) -> None:
        sojourn = time.perf_counter() - t0
        self.trace.append(
            OperatorRecord(
                phase=phase,
                operator=operator,
                sojourn_s=sojourn,
                observables={k: v for k, v in observations.items() if v is not None},
            )
        )
        return sojourn

    # -- the fields of the transfer operator --------------------------

    def _sweep(self, s: TurnState) -> None:
        """Feedforward sweep — local posteriors over the input."""
        engine = self.engine
        s.timing, s.t0 = engine._think_setup()
        s.raw_input = s.user_input
        s.resolved_input = engine._resolve_anaphora(s.raw_input)
        (
            s.comprehension,
            s.learning_events,
            s.prediction,
            s.recent_turns,
        ) = engine._think_comprehend_and_predict(s.resolved_input)
        s.timing["comprehend"] = time.perf_counter() - s.t0

        t = time.perf_counter()
        # Perception runs on the raw words — anaphora resolution
        # rewrites "you" and would mark every second-person question
        # as being about Genesis.
        s.perception, s.prediction_error = engine._think_perceive_and_error(
            s.raw_input, s.prediction
        )
        s.timing["perceive"] = time.perf_counter() - t
        logger.debug(
            "perceive done in %.3fs, topics=%s",
            s.timing["perceive"],
            s.perception.topics[:5],
        )

        t = time.perf_counter()
        engine._think_learn_emotion_label(s.raw_input)
        self._record(
            "sweep",
            "emotion_label",
            t,
            topics=list(s.perception.topics[:5]),
        )

    def _gate(self, s: TurnState) -> bool:
        """Automatic-commitment boundary — an early route is a
        complete answer and ends the turn without broadcast."""
        t = time.perf_counter()
        s.early_response = self.engine._think_early_routes(
            s.resolved_input, s.perception, s.raw_input
        )
        s.timing["early_routes"] = time.perf_counter() - t
        if s.early_response is not None:
            s.committed = True
            s.turn_kind = "automatic"
            s.timing["total"] = time.perf_counter() - s.t0
            logger.debug("think() timing (early route): %s", s.timing)
            return True
        return False

    def _ignite(self, s: TurnState) -> None:
        """Workspace ignition — broadcast candidates and cognitive
        surprise enter the global workspace and compete."""
        t = time.perf_counter()
        self.engine._think_early_broadcast(s.perception)
        self.engine._think_cognitive_surprise()
        s.timing["ignite"] = time.perf_counter() - t
        self._record("ignite", "workspace_broadcast", t)

    def _commit(self, s: TurnState) -> None:
        """The deliberate cycle — evidence integration to first
        passage: affect → association → DDM deliberation → emission
        → assessment → instant consolidation → state assembly."""
        engine = self.engine
        t_commit = time.perf_counter()
        (
            s.emotion,
            s.brain_waves,
            s.user_model,
            s.damasio_feeling,
            s.memory_mode,
            s.memory_context,
            s.reasoning_results,
            s.goal,
            s.thought,
            s.ddm_result,
            s.workspace_item_summaries,
            s.response,
            s.self_monitor_repair_count,
            s.answer_assessment,
            s.semantic_facts,
            s.state,
        ) = engine._think_run_pipeline(
            s.resolved_input,
            s.perception,
            s.prediction_error,
            s.recent_turns,
            s.learning_events,
            s.comprehension,
            s.timing,
            s.t0,
        )
        s.timing["total"] = time.perf_counter() - s.t0
        logger.debug("think() timing: %s", s.timing)
        self._record(
            "commit",
            "deliberate_cycle",
            t_commit,
            ddm=s.ddm_result,
            workspace_items=len(s.workspace_item_summaries or []),
        )

    def _consolidate(self, s: TurnState) -> None:
        """The slow field — post-commitment consolidation: goal
        completion, reflection, narrative, plasticity, self-directed
        learning. Runs once per committed turn."""
        t = time.perf_counter()
        s.response, s.state = self.engine._think_post_response(
            s.state,
            s.response,
            s.goal,
            s.perception,
            s.emotion,
            s.thought,
            s.prediction,
            s.prediction_error,
            insights=None,
            answer_assessment=s.answer_assessment,
            learning_events=s.learning_events,
            comprehension_result=s.comprehension,
        )
        s.committed = True
        s.turn_kind = "deliberate"
        self._record(
            "consolidate",
            "post_response",
            t,
            repairs=s.self_monitor_repair_count,
        )

    # -- the transfer operator ----------------------------------------

    def run(self) -> tuple[str, Any]:
        """Evaluate T on the input and return (response, CognitiveState).

        ``T = consolidate ∘ commit ∘ ignite ∘ gate ∘ sweep`` — with
        absorption at the gate when an automatic route commits.
        """
        s = self._state
        self._sweep(s)
        if self._gate(s):
            # Automatic commitment: the early route already produced
            # (response, state); consolidation does not run — the
            # original path returned immediately.
            s.response, s.state = s.early_response
            self._record("consolidate", "skipped_automatic", time.perf_counter())
            return s.response, s.state
        self._ignite(s)
        self._commit(s)
        self._consolidate(s)
        logger.debug("turn observables: %s", self.observables())
        return s.response, s.state
