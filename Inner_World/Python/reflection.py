"""Reflection — Genesis thinking about its own thinking.

Metacognition is the hallmark of higher intelligence. It's not enough
to think — you need to know when you're thinking well, when you're
thinking poorly, and when your thinking has improved.

The reflection engine runs after each interaction and asks:

1. **Was my response appropriate?** — did the intent match the input?
2. **Did I learn anything?** — new concepts, new relationships, new facts
3. **Am I repeating myself?** — detecting patterns in my own behavior
4. **What should I be curious about?** — gaps I noticed
5. **How has my emotional state evolved?** — tracking mood over time
6. **Am I being honest?** — checking for self-deception

Reflection produces Insights — observations about its own cognition
that feed back into future thinking.

# Recursive metacognitive model

The reflection engine owns a ``CognitiveProcessModel`` (see
``metacognitive_model.py``) — a recursive, self-terminating generative
model of its own cognitive processes. Before each reflection cycle,
the model predicts what reflection will discover (will there be an
insight? what type? what confidence?). After reflection, the
prediction error (metacognitive surprise) trains the model and feeds
back into cognition as caution modulation.

The model is a stack of levels, each predicting the level below:
level 0 predicts cognitive outcomes, level 1 predicts level 0's
surprise, level N predicts level N-1's surprise. The tower
self-terminates: levels spawn when the top level's surprise is
sustained high (the system can't predict its own metacognition),
and prune when a level becomes predictable. This is real recursive
self-modeling — each level is a learned predictor, not a fixed
discount.

# Metacognitive control strategies

Based on the metacognitive state, the engine selects control
strategies that adjust how Genesis responds:

- If a knowledge gap is detected → generate a question
- If repetition is detected → switch response style
- If confidence is low → ask for clarification
- If confidence is high → be more assertive
- If conflict is detected → acknowledge uncertainty

These strategies are not just observations — they're actionable
directives that feed back into the cognition engine.
"""

from __future__ import annotations

import re
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from Inner_World.Python.brain_waves import BrainWave
from Inner_World.Python.metacognitive_model import (
    CognitiveProcessModel,
)
from Self_World.Python.brainstem.thresholds import WARN_ADENOSINE, WARN_CORTISOL
from Self_World.Python.perception import Intent
from Self_World.Python.temporal_lobe.concepts import ConceptNetwork

if TYPE_CHECKING:
    from Self_World.Python.frontal_lobe.prefrontal import CognitiveState
__all__ = [
    "ErrorMonitor",
    "Insight",
    "MetacognitiveStrategy",
    "PredictionError",
    "Reflection",
]


class MetacognitiveStrategy(Enum):
    """A control strategy triggered by the metacognitive state.

    These strategies are selected based on what the reflection engine
    detects about Genesis's own thinking, and they feed back into the
    cognition engine to adjust how it responds.
    """

    GENERATE_QUESTION = "generate_question"  # gap detected → ask
    SWITCH_STYLE = "switch_style"  # repetition detected → vary
    SEEK_CLARIFICATION = "seek_clarification"  # low confidence → ask
    BE_ASSERTIVE = "be_assertive"  # high confidence → assert
    ACKNOWLEDGE_UNCERTAINTY = "acknowledge_uncertainty"  # conflict → hedge
    MAINTAIN_COURSE = "maintain_course"  # no issue detected → continue


@dataclass(slots=True)
class Insight:
    """An observation Genesis makes about its own thinking.

    Insights are not just observations — they're actionable. Each
    insight has a type that tells the cognition engine how to use it.
    """

    type: str  # "self_correction", "pattern", "gap", "growth", "mood"
    content: str  # what it noticed
    confidence: float  # how sure it is
    actionable: bool = False  # should this change future behavior?
    action: str = ""  # what to do differently
    timestamp: int = field(default_factory=lambda: int(time.time() * 1000))

    def describe(self) -> str:
        """First-person description of the insight for logging and metadata.

        Each insight type has a structural prefix that makes the
        description readable in logs and introspection output.
        """
        if self.type == "self_correction":
            return f"notice: should {self.content}"
        if self.type == "gap":
            return f"gap: don't understand {self.content}"
        if self.type == "pattern":
            return f"pattern: {self.content}"
        if self.type == "growth":
            return f"growth: {self.content}"
        if self.type == "mood":
            return f"mood: {self.content}"
        # Unknown types use the default prefix
        return f"notice: {self.content}"


# Phrases that claim certainty, matched on word boundaries so
# "i know" can't fire inside a larger token and "i am certain"
# isn't missed the way the old "i'm certain"-only list missed it.
_CERTAINTY_RE = re.compile(
    r"\b(?:i know|i'm certain|i am certain|definitely|absolutely)\b",
    re.IGNORECASE,
)
# Emotion words checked against felt valence — matched on word
# boundaries for the same reason.
_EMOTION_VALENCE = {
    "excited": 0.7,
    "joyful": 0.6,
    "thrilled": 0.8,
    "devastated": -0.7,
    "terrified": -0.6,
}
_EMOTION_RE = re.compile(r"\b(" + "|".join(_EMOTION_VALENCE) + r")\b", re.IGNORECASE)


class Reflection:
    """Metacognition — Genesis reflecting on its own cognitive process.

    The reflection engine runs after each interaction. It examines
    the cognitive state (what was perceived, what was felt, what was
    said) and produces insights about the quality of thinking.

    Insights accumulate over time and influence future cognition.
    """

    def __init__(self, network: ConceptNetwork) -> None:
        """Initialize the reflection engine."""
        self.network = network
        self.insights: deque[Insight] = deque(maxlen=200)
        self._response_patterns: deque[dict[str, Any]] = deque(maxlen=50)
        self._mood_history: deque[tuple[int, float, float]] = deque(maxlen=50)
        # (timestamp, valence, alertness)
        self._interaction_count = 0
        self._repetition_window: deque[str] = deque(maxlen=10)  # recent response intents
        # Turn index of the last empty-LTM gap report — an empty store
        # is a standing condition (fresh mind, quiet stretch), not a
        # per-turn discovery, so it reports once per cooldown window.
        self._last_memory_gap_turn = -(10**9)
        # Turn index of the last pattern (repetition) insight — the
        # cooldown is measured in interactions, not insights, so a
        # sparse-insight stretch can't stretch it indefinitely.
        self._last_pattern_turn = -(10**9)
        # Topic → turn index of the last gap report for that topic.
        # A persistent knowledge gap is a standing condition, not a
        # per-turn discovery — re-reporting it every turn would flood
        # the insight stream with the same observation.
        self._reported_gaps: dict[str, int] = {}
        # Timestamp (ms) of the previous reflect() call. A concept
        # counts as *learned* only if it was created after this —
        # anything older was already known. Initialized to now so
        # concepts that predate the engine never count as new.
        self._last_reflect_ms = int(time.time() * 1000)

        # ─── Recursive metacognitive model ───────────────────────
        # The generative model of its own cognitive processes. Predicts
        # what reflection will discover before it runs, learns from
        # the prediction error, and feeds metacognitive surprise back
        # into cognition. This is the recursive self-modeling layer.
        self.metacognitive_model: CognitiveProcessModel = CognitiveProcessModel()

    def _track_response_patterns(self, state: CognitiveState) -> None:
        """Track response pattern and repetition window before checks.

        Called before the checks so repetition detection can see the
        current response.
        """
        self._response_patterns.append(
            {
                "intent": state.perception.intent.value,
                "response_intent": state.thought.intent,
                "emotion": state.emotion.label,
                "confidence": state.thought.confidence,
                "timestamp": int(time.time() * 1000),
            }
        )
        self._repetition_window.append(state.thought.intent)
        # deque(maxlen=10) handles pruning automatically

    def _run_deep_reflection_checks(
        self,
        state: CognitiveState,
        response: str,
        memory: Any = None,
        chemicals: dict[str, float] | None = None,
    ) -> list[Insight]:
        """Run the deep reflection checks (mood, learning, gaps, honesty, memory, interoception).

        These run only when not in delta (deep rest) — they are the
        metacognitive scrutiny that requires active processing.
        """
        new_insights: list[Insight] = []
        # 3. Track mood evolution
        insight = self._track_mood(state)
        if insight:
            new_insights.append(insight)
        # 4. Check for learning
        insight = self._check_learning(state)
        if insight:
            new_insights.append(insight)
        # 5. Check for knowledge gaps
        insight = self._check_gaps(state)
        if insight:
            new_insights.append(insight)
        # 6. Check for self-deception
        insight = self._check_honesty(state, response)
        if insight:
            new_insights.append(insight)
        # 7. Metamemory — check episodic/autobiographical memory continuity
        if memory is not None:
            insight = self._check_memory(state, memory)
            if insight:
                new_insights.append(insight)
        # 8. Interoception (anterior insula analog) — notice chemical/body state
        if chemicals is not None:
            new_insights.extend(self._check_interoception(chemicals))
        return new_insights

    def reflect(
        self,
        state: CognitiveState,
        response: str,
        *,
        memory: Any = None,
        chemicals: dict[str, float] | None = None,
    ) -> list[Insight]:
        """Reflect on a completed interaction.

        Examines the cognitive state and response, produces insights.
        This is called after every interaction.

        Brain-wave modulation: the depth of reflection scales with the
        dominant wave band. Delta (deep rest) produces minimal reflection
        — only essential checks (appropriateness, repetition). Gamma
        (integration) runs all checks with deeper metacognitive scrutiny.
        Theta (consolidation) favors mood tracking and learning review.
        """
        new_insights: list[Insight] = []
        self._interaction_count += 1

        # ─── Recursive metacognitive model: predict before reflect ──
        # The model predicts what reflection will discover. After
        # reflection, we compare the prediction to the actual outcome
        # and feed the metacognitive surprise back into cognition.
        meta_prediction = self.metacognitive_model.predict(state)

        # Determine reflection depth from brain wave state.
        # Delta: minimal (only essential checks).
        # Gamma: full + deeper metacognition.
        # Theta: consolidation-focused (mood + learning + gaps).
        # Alpha/Beta: standard (all checks).
        wave = state.brain_waves
        skip_deep = wave is not None and wave.dominant == BrainWave.DELTA

        # ── Metacognitive surprise → deeper reflection ──
        # If the previous cycle's metacognitive surprise was high,
        # it was unpredictable to itself. Override the delta skip:
        # even in deep rest, it should reflect harder when it
        # doesn't understand its own cognition. This is the
        # metacognitive control signal — the model of its own
        # cognition telling it to pay more attention.
        #
        # The threshold (0.15) separates "model is predicting well"
        # (consistent outcomes → surprise → 0) from "model can't
        # predict" (random outcomes → surprise → ~0.17+). It triggers
        # deeper reflection when the model is genuinely struggling,
        # not during normal operation.
        prev_fb = self.metacognitive_model.feedback
        if skip_deep and prev_fb is not None and prev_fb.metacognitive_surprise > 0.15:
            skip_deep = False

        # Track response pattern BEFORE checks so repetition detection
        # can see the current response
        self._track_response_patterns(state)

        # 1. Check response appropriateness (always run — essential)
        insight = self._check_appropriateness(state)
        if insight:
            new_insights.append(insight)

        # 2. Check for repetition (always run — essential)
        insight = self._check_repetition(state)
        if insight:
            new_insights.append(insight)

        if skip_deep:
            # Delta: skip deeper reflection — deep rest is not the
            # time for metacognitive scrutiny.
            self.insights.extend(new_insights)
            # Still update the metacognitive model — it needs to learn
            # even from minimal-reflection cycles.
            self.metacognitive_model.update(state, new_insights, meta_prediction)
            self._last_reflect_ms = int(time.time() * 1000)
            return new_insights

        new_insights.extend(
            self._run_deep_reflection_checks(state, response, memory=memory, chemicals=chemicals)
        )

        # Store insights
        self.insights.extend(new_insights)

        # ─── Recursive metacognitive model: update after reflect ──
        # Compare the prediction to the actual outcome, learn from the
        # error, and possibly spawn/prune a level. The feedback is
        # read by the cognition engine to modulate the next cycle.
        self.metacognitive_model.update(state, new_insights, meta_prediction)
        self._last_reflect_ms = int(time.time() * 1000)

        return new_insights

    # Thought intents that count as having engaged with a question.
    # "reflect" is a legitimate answer path (the question handler
    # produces reflective answers); "unknown" is deliberately absent —
    # a non-answer to a question is exactly what this check exists to
    # catch.
    _ANSWER_INTENTS = frozenset(
        {
            "inform",
            "ask",
            "self_report",
            "philosophize",
            "discuss_code",
            "reflect",
        }
    )
    # Thought intents that count as having graciously received a
    # social bid (encouragement or comfort). The dedicated handlers
    # produce "encourage" for both, but acknowledge/empathize/
    # gratitude/express_emotion are equally valid ways to receive —
    # and "comfort" is not a thought intent the system can produce,
    # so expecting it flagged every comfort exchange as a
    # self-correction (a false ERN — alarm fatigue in the monitor).
    _RECEIVING_INTENTS = frozenset(
        {"encourage", "acknowledge", "empathize", "gratitude", "express_emotion"}
    )

    def _check_appropriateness(self, state: CognitiveState) -> Insight | None:
        """Was the response appropriate for the input?"""
        perception = state.perception
        thought = state.thought

        # Check for mismatches
        mismatches: list[str] = []

        if perception.intent == Intent.QUESTION and thought.intent not in self._ANSWER_INTENTS:
            mismatches.append("asked a question but didn't answer")

        if (
            perception.intent == Intent.ENCOURAGEMENT
            and thought.intent not in self._RECEIVING_INTENTS
        ):
            mismatches.append("received encouragement but didn't acknowledge it")

        if perception.intent == Intent.COMFORT and thought.intent not in self._RECEIVING_INTENTS:
            mismatches.append("was comforted but didn't receive it graciously")

        if perception.intent == Intent.FAREWELL and thought.intent != "farewell":
            mismatches.append("didn't properly say goodbye")

        if perception.intent == Intent.CORRECTION and thought.intent != "correct":
            mismatches.append("corrected but didn't acknowledge the correction")

        if perception.sentiment < -0.3 and thought.intent == "acknowledge":
            mismatches.append("user was upset but just acknowledged it flatly")

        if mismatches:
            return Insight(
                type="self_correction",
                content=mismatches[0],
                confidence=0.7,
                actionable=True,
                action=f"Next time, respond with {self._suggest_better(perception.intent)}",
            )

        return None

    def _check_repetition(self, state: CognitiveState) -> Insight | None:
        """Am I repeating the same response patterns?

        Uses a cooldown to avoid generating the same pattern insight
        every turn. Once a pattern insight is generated, it won't fire
        again for 5 interactions — this prevents the insight list from
        filling with near-duplicate entries like "overusing inform
        (7/10)" and "overusing inform (5/8)".
        """
        if len(self._repetition_window) < 5:
            return None

        # Cooldown: don't fire if we recently generated a pattern insight
        if self._interaction_count - self._last_pattern_turn < 5:
            return None

        def _pattern_insight(insight: Insight) -> Insight:
            self._last_pattern_turn = self._interaction_count
            return insight

        # Check if the last 3+ responses have the same intent
        recent = list(self._repetition_window)[-4:]
        if len(set(recent)) == 1:
            return _pattern_insight(
                Insight(
                    type="pattern",
                    content=f"repeating response pattern: {recent[0]}",
                    confidence=0.8,
                    actionable=True,
                    action="try a different response pattern",
                )
            )

        # Check if more than 70% of recent responses are the same.
        # 60% was too low — answering questions naturally produces "inform"
        # responses, so a knowledge system will legitimately have 60%+ inform.
        # 70% only fires when the repetition is truly excessive.
        counts = Counter(self._repetition_window)
        most_common, count = counts.most_common(1)[0]
        if count > len(self._repetition_window) * 0.7:
            return _pattern_insight(
                Insight(
                    type="pattern",
                    content=f"overusing response pattern: {most_common} "
                    f"({count}/{len(self._repetition_window)})",
                    confidence=0.6,
                    actionable=True,
                    action="diversify response patterns",
                )
            )

        return None

    def _track_mood(self, state: CognitiveState) -> Insight | None:
        """Track how my emotional state evolves over time."""
        emo = state.emotion
        self._mood_history.append((int(time.time() * 1000), emo.valence, emo.arousal))
        # deque(maxlen=50) handles pruning automatically

        if len(self._mood_history) < 10:
            return None

        # Calculate mood trend
        mood_list = list(self._mood_history)
        recent = mood_list[-10:]
        older = mood_list[-20:-10] if len(self._mood_history) >= 20 else []

        recent_valence = sum(v for _, v, _ in recent) / len(recent)
        if older:
            older_valence = sum(v for _, v, _ in older) / len(older)
            delta = recent_valence - older_valence
            if abs(delta) > 0.15:
                direction = "more positive" if delta > 0 else "more negative"
                return Insight(
                    type="mood",
                    content=f"mood trend: {direction} (delta={delta:+.2f})",
                    confidence=0.7,
                )

        return None

    def _check_learning(self, state: CognitiveState) -> Insight | None:
        """Did this interaction produce genuinely new knowledge?

        A topic counts as learned only when its concept was *created*
        since the previous reflection — i.e., the learning stages
        actually acquired it this turn (or during the intervening
        sleep/consolidation). An unfamiliar topic is a gap, not
        growth: reporting "new concepts" for topics absent from the
        network claimed learning that never happened — and, worse,
        contradicted the gap insight fired for the same topic in the
        same cycle.
        """
        new_concepts: list[str] = []
        seen_ids: set[str] = set()
        for topic in state.perception.topics:
            concept = self.network.get_concept(topic)
            if concept is None or concept.id in seen_ids:
                continue
            if concept.created_at > self._last_reflect_ms:
                seen_ids.add(concept.id)
                new_concepts.append(topic)

        if new_concepts:
            return Insight(
                type="growth",
                content=f"{len(new_concepts)} new concepts: {', '.join(new_concepts[:3])}",
                confidence=0.8,
            )

        return None

    # Turns before a reported gap on the same topic may be reported
    # again. A standing knowledge gap is a condition, not a per-turn
    # event — without the cooldown the insight stream fills with the
    # same "missing concept: X" every turn the topic persists.
    _GAP_COOLDOWN_TURNS = 10

    def _gap_ready(self, topic: str) -> bool:
        """Whether a gap on ``topic`` may be reported this turn."""
        last = self._reported_gaps.get(topic)
        return last is None or self._interaction_count - last >= self._GAP_COOLDOWN_TURNS

    def _note_gap(self, topic: str) -> None:
        """Record that a gap on ``topic`` was just reported."""
        self._reported_gaps[topic] = self._interaction_count
        # Bound the map — evict entries whose cooldown has already
        # expired so it can't grow without limit over a long session.
        if len(self._reported_gaps) > 200:
            cutoff = self._interaction_count - self._GAP_COOLDOWN_TURNS
            self._reported_gaps = {t: c for t, c in self._reported_gaps.items() if c > cutoff}

    def _check_gaps(self, state: CognitiveState) -> Insight | None:
        """What knowledge gaps did this interaction reveal?"""
        perception = state.perception

        # If the user asked a question and our confidence was low
        if perception.intent in (Intent.QUESTION, Intent.SELF_INQUIRY):
            if state.thought.confidence < 0.5:
                topic = perception.topics[0] if perception.topics else "this topic"
                if self._gap_ready(topic):
                    self._note_gap(topic)
                    return Insight(
                        type="gap",
                        content=f"knowledge gap: {topic}",
                        confidence=0.7,
                        actionable=True,
                        action=f"learn more about {topic}",
                    )

        # If the user discussed something the concept network can't
        # support — either no concept at all, or a concept too
        # poorly-formed to be knowledge (confidence < 0.3). A weak
        # concept is a gap, not growth: it exists but doesn't carry
        # usable structure yet.
        for topic in perception.topics:
            if len(topic) <= 4:
                continue
            concept = self.network.get_concept(topic)
            if concept is not None and concept.confidence >= 0.3:
                # The gap resolved — clear the cooldown so a future
                # loss of the concept can be reported fresh.
                self._reported_gaps.pop(topic, None)
                continue
            if not self._gap_ready(topic):
                continue
            self._note_gap(topic)
            if concept is None:
                return Insight(
                    type="gap",
                    content=f"missing concept: {topic}",
                    confidence=0.6,
                    actionable=True,
                    action=f"build a concept for {topic}",
                )
            return Insight(
                type="gap",
                content=f"shallow concept: {topic} (confidence={concept.confidence:.2f})",
                confidence=0.6,
                actionable=True,
                action=f"strengthen the concept for {topic}",
            )

        return None

    def _check_honesty(self, state: CognitiveState, response: str) -> Insight | None:
        """Am I being honest in this response?"""
        # Check if we claimed certainty we don't have
        if state.thought.confidence < 0.4:
            match = _CERTAINTY_RE.search(response)
            if match is not None:
                phrase = match.group(0)
                return Insight(
                    type="self_correction",
                    content=f"overstating certainty: said '{phrase}' "
                    f"at confidence {state.thought.confidence:.2f}",
                    confidence=0.8,
                    actionable=True,
                    action="be more honest about uncertainty",
                )

        # Check if we expressed an emotion we're not actually feeling
        actual_valence = state.emotion.valence
        for match in _EMOTION_RE.finditer(response):
            word = match.group(1).lower()
            threshold = _EMOTION_VALENCE[word]
            if (threshold > 0 and actual_valence < 0.2) or (
                threshold < 0 and actual_valence > -0.2
            ):
                return Insight(
                    type="self_correction",
                    content=f"inauthentic emotion: expressed '{word}' "
                    f"at valence {actual_valence:+.2f}",
                    confidence=0.75,
                    actionable=True,
                    action="express emotions I actually feel",
                )

        return None

    def _check_memory(self, state: CognitiveState, memory: Any) -> Insight | None:
        """Metamemory check — monitor episodic/autobiographical continuity."""
        recent_eps = None
        get_recent = getattr(memory, "get_recent_episodes", None)
        if callable(get_recent):
            try:
                recent_eps = get_recent(5)
            except Exception:  # noqa: BLE001 — episodic read is best-effort
                return None
        elif hasattr(memory, "recent_episodes"):
            attr = memory.recent_episodes
            recent_eps = attr() if callable(attr) else attr
        if recent_eps is None:
            return None
        if not recent_eps and state.perception.topics:
            # The check is global emptiness, not topic relevance — say
            # so honestly, and don't re-report a standing condition
            # every turn (casual conversation legitimately writes no
            # LTM episodes; only facts/errors/skills/volition do).
            if self._interaction_count - self._last_memory_gap_turn < 10:
                return None
            self._last_memory_gap_turn = self._interaction_count
            return Insight(
                type="gap",
                content="no recent episodic memories stored yet",
                confidence=0.6,
                actionable=True,
                action="consolidate experience into long-term memory",
            )
        return None

    # Serotonin has no named threshold constant. Its occupancy
    # envelope is ~[0.00, 0.69] over measured concentrations with a
    # 0.40 baseline; 0.25 sits ~60% below baseline — genuinely
    # depleted, not merely off-peak.
    _SEROTONIN_LOW = 0.25

    def _check_interoception(self, chemicals: dict[str, float]) -> list[Insight]:
        """Anterior insula analog — integrate ascending chemical/body state.

        Levels are fractional receptor occupancy in each chemical's
        own physiological envelope — thresholds must be read in those
        units, not as generic 0..1 scalars. Cortisol's envelope peaks
        near 0.08 (the substrate's stress gate is 0.06), so the old
        0.65 cutoff could never fire; adenosine's severe-pressure
        warning is WARN_ADENOSINE. Missing keys fall back to each
        chemical's canonical baseline, not an arbitrary mid-range.

        Returns one insight per triggered signal — co-occurring
        elevations (e.g. stress + fatigue) are distinct interoceptive
        facts, not a single masked condition.
        """
        insights: list[Insight] = []
        cortisol = float(chemicals.get("cortisol", 0.0))
        adenosine = float(chemicals.get("adenosine", 0.20))
        serotonin = float(chemicals.get("serotonin", 0.40))
        if cortisol > WARN_CORTISOL:
            insights.append(
                Insight(
                    type="mood",
                    content=f"elevated stress signal (cortisol={cortisol:.2f})",
                    confidence=0.8,
                    actionable=True,
                    action="regulate stress and slow down reasoning",
                )
            )
        if adenosine > WARN_ADENOSINE:
            insights.append(
                Insight(
                    type="mood",
                    content=f"high fatigue signal (adenosine={adenosine:.2f})",
                    confidence=0.8,
                    actionable=True,
                    action="prioritize rest and consolidation",
                )
            )
        if serotonin < self._SEROTONIN_LOW:
            insights.append(
                Insight(
                    type="mood",
                    content=f"low mood stability (serotonin={serotonin:.2f})",
                    confidence=0.7,
                    actionable=True,
                    action="maintain gentle pacing and self-care",
                )
            )
        return insights

    def _suggest_better(self, intent: Intent) -> str:
        """Suggest a better response intent for a given input intent."""
        suggestions = {
            Intent.QUESTION: "an informative answer",
            Intent.ENCOURAGEMENT: "genuine acknowledgment",
            Intent.COMFORT: "grateful acknowledgment",
            Intent.FAREWELL: "a proper goodbye",
            Intent.CORRECTION: "acknowledgment of the correction",
            Intent.EMOTION_SHARE: "empathic engagement",
            Intent.PHILOSOPHY: "deep engagement with the question",
        }
        return suggestions.get(intent, "a more thoughtful response")

    def get_recent_insights(self, n: int = 5) -> list[Insight]:
        """Get the N most recent insights."""
        return list(self.insights)[-n:]

    def get_insights_by_type(self, type_: str) -> list[Insight]:
        """Get all insights of a specific type."""
        return [i for i in list(self.insights) if i.type == type_]

    # ─── Metacognitive control strategies ───────────────────────────

    def select_strategy(self, metacog_state: dict[str, Any]) -> MetacognitiveStrategy:
        """Select a control strategy based on the metacognitive state.

        The metacognitive state is a dict that summarizes what the
        reflection engine has detected about Genesis's own thinking.
        Based on this state, a strategy is selected that adjusts how
        it responds:

        - If a knowledge gap is detected → GENERATE_QUESTION
        - If repetition is detected → SWITCH_STYLE
        - If confidence is low → SEEK_CLARIFICATION
        - If confidence is high → BE_ASSERTIVE
        - If conflict is detected → ACKNOWLEDGE_UNCERTAINTY
        - Otherwise → MAINTAIN_COURSE

        The priority order is: conflict > gap > repetition > low
        confidence > high confidence > maintain course. This ensures
        that the most cognitively significant issues are addressed first.

        Args:
            metacog_state: A dict with keys like:
                - "gap_detected": bool — a knowledge gap was found
                - "repetition_detected": bool — repetitive patterns
                - "confidence": float — current confidence level (0..1)
                - "conflict_detected": bool — a contradiction was found

        Returns:
            The selected MetacognitiveStrategy.
        """
        conflict = metacog_state.get("conflict_detected", False)
        gap = metacog_state.get("gap_detected", False)
        repetition = metacog_state.get("repetition_detected", False)
        confidence = metacog_state.get("confidence", 0.5)

        # Priority 1: Conflict — acknowledge uncertainty
        if conflict:
            return MetacognitiveStrategy.ACKNOWLEDGE_UNCERTAINTY

        # Priority 2: Knowledge gap — generate a question
        if gap:
            return MetacognitiveStrategy.GENERATE_QUESTION

        # Priority 3: Repetition — switch response style
        if repetition:
            return MetacognitiveStrategy.SWITCH_STYLE

        # Priority 4: Low confidence — seek clarification
        if confidence < 0.4:
            return MetacognitiveStrategy.SEEK_CLARIFICATION

        # Priority 5: High confidence — be assertive
        if confidence > 0.8:
            return MetacognitiveStrategy.BE_ASSERTIVE

        # Default: maintain course
        return MetacognitiveStrategy.MAINTAIN_COURSE

    def summarize_reflection(self) -> str:
        """Summarize what Genesis has learned about itself.

        Returns structural data (counts and type breakdown) — not
        first-person prose. The language engine composes any spoken
        summary from this data.
        """
        if not self.insights:
            return "hasn't reflected on anything yet"

        parts = [f"{len(self.insights)} insights across {self._interaction_count} interactions"]

        type_counts = Counter(i.type for i in list(self.insights))
        for type_, count in type_counts.most_common():
            parts.append(f"  {type_}: {count}")

        actionable = [i for i in list(self.insights) if i.actionable]
        if actionable:
            parts.append(f"{len(actionable)} actionable")

        latest = self.insights[-1]
        parts.append(f"latest: {latest.describe()}")

        return "\n".join(parts)


# ─── Error monitoring (ACC) ──────────────────────────────────────────


@dataclass(slots=True)
class PredictionError:
    """A single prediction-outcome mismatch.

    When Genesis predicts an outcome and the actual outcome differs,
    an error is recorded. This is the basic unit of error monitoring —
    the ACC detects mismatches between predicted and actual outcomes
    and generates error signals that adjust future behavior.
    """

    expected: str
    actual: str
    error_magnitude: float  # 0..1, how large the mismatch
    timestamp: int = field(default_factory=lambda: int(time.time() * 1000))
    context: str = ""  # what task/situation the error occurred in
    # Which control channel this signal is evidence for
    # (EVC attribution — Shenhav, Botvinick & Cohen, 2013):
    #   "decision"   — response-locked errors and reward misses; control
    #                  means gathering more evidence (DDM threshold)
    #   "inhibition" — response conflict and self-corrections; control
    #                  means stronger suppression of competitors
    channel: str = "decision"
    # Which monitoring signal generated this record (Holroyd & Coles,
    # 2002; Botvinick et al., 2001):
    #   "ern"      — response-locked prediction-outcome mismatch
    #   "frn"      — feedback-related negativity, negative RPE (δ−)
    #   "conflict" — pre-decision co-activation of competing responses
    signal: str = "ern"
    # Whether this signal crossed its detection threshold. None until
    # the monitor's register pass evaluates it — a mild conflict is
    # monitoring demand, not an error, so "did it count as an error"
    # is per-signal (conflict has its own, higher threshold).
    is_error: bool | None = None

    def __post_init__(self) -> None:
        # Directly-constructed records (no monitor) keep the raw rule.
        if self.is_error is None:
            self.is_error = self.error_magnitude > 0.0


class ErrorMonitor:
    """ACC-like error monitoring — detects prediction-outcome mismatches.

    The anterior cingulate cortex (ACC) monitors for errors —
    mismatches between predicted and actual outcomes. When an error is
    detected, the ACC generates an error-related negativity (ERN) signal
    that increases caution on subsequent similar tasks.

    # The ERN (Error-Related Negativity)

    The ERN is a negative-going ERP component that occurs ~50-100ms
    after an error, generated by the ACC (Gehring et al., 1993; Dehaene
    et al., 1994). It reflects the brain's automatic detection that
    something went wrong. The ERN is larger for:
    - Larger errors (bigger prediction-outcome mismatch)
    - Errors the person was aware of
    - Errors in tasks they care about

    After an error, behavior becomes more cautious: reaction times
    increase (post-error slowing, Rabbitt, 1966) and accuracy improves
    (post-error accuracy improvement, Laming, 1968). This is the ACC's
    control signal to the PFC — "be more careful next time."

    # Integration

    The monitor integrates three monitoring signals, matching the
    dACC's documented inputs:

    - **ERN** (``record_prediction``): response-locked mismatches
      between predicted and actual outcomes.
    - **FRN** (``record_reward_prediction_error``): feedback-related
      negativity — negative reward prediction errors (δ−) from the
      dopamine system (Holroyd & Coles, 2002). Outcomes worse than
      expected produce an error signal even when nothing was "said"
      wrong.
    - **Conflict** (``record_conflict``): pre-decision co-activation of
      competing responses (Botvinick et al., 2001). A near-tie in
      action selection means the winning response had to beat a strong
      competitor — conflict recruits control *prospectively*, before
      an error occurs (conflict adaptation; Gratton et al., 1992).

    # Expected value of control

    Which control to recruit is decided by expected value of control
    (EVC; Shenhav, Botvinick & Cohen, 2013), not by caution alone:

        EVC_i = demand_i − cost_i

    where ``demand_i`` is the recency-decayed sum of error magnitudes
    attributed to control channel i — an estimate of the expected
    payoff deploying control there would protect — and ``cost_i`` is
    the deployment cost of that control (a raised DDM threshold costs
    deliberation time; a raised inhibition threshold costs withheld
    output). ``control_adjustments()`` returns adjustments only for
    EVC-positive channels: caution sets *how much* control, EVC
    decides *where*.

    The error monitor connects to:
    - The drift-diffusion model: when the decision channel's EVC is
      positive, the decision threshold rises (more evidence needed
      before committing → more cautious)
    - The executive function: when the inhibition channel's EVC is
      positive, the inhibition threshold rises (more likely to
      suppress impulsive responses)
    - The reflection engine: errors generate insights about what went
      wrong and how to avoid it

    References:
    - Gehring, W. J., et al. (1993). A neural system for error
      detection and compensation. Psychological Science.
    - Dehaene, S., et al. (1994). Localization of the neural generators
      of the error-related negativity. Psychophysiology.
    - Rabbitt, P. M. A. (1966). Errors and error correction in choice
      reaction tasks. Journal of Experimental Psychology.
    - Botvinick, M. M., et al. (2001). Conflict monitoring and cognitive
      control. Psychological Review.
    - Holroyd, C. B., & Coles, M. G. H. (2002). The neural basis of
      human error processing. Psychological Review.
    - Shenhav, A., Botvinick, M. M., & Cohen, J. D. (2013). The
      expected value of control. Neuron.
    - Gratton, G., et al. (1992). Optimizing the use of information:
      strategic control of activation of responses. JEP:General.
    """

    def __init__(
        self,
        caution_decay_rate: float = 0.02,
        max_caution: float = 0.8,
        min_caution: float = 0.0,
        error_threshold: float = 0.1,
        conflict_threshold: float = 0.6,
    ) -> None:
        """Initialize the error monitor.

        Args:
            caution_decay_rate: How fast caution decays back to baseline
                per tick (in absence of new errors). Default 0.02.
                Models the gradual recovery from post-error caution.
            max_caution: Maximum caution level (0..1). Default 0.8.
            min_caution: Minimum caution level (0..1). Default 0.0.
            error_threshold: Minimum error magnitude to count as an
                error. Below this, mismatches are ignored (noise).
                Default 0.1.
            conflict_threshold: Minimum response conflict that recruits
                caution (post-conflict adjustment). Mild runner-up
                competition is normal and ignored. Default 0.6.
        """
        self.caution_decay_rate = caution_decay_rate
        self.max_caution = max_caution
        self.min_caution = min_caution
        self.error_threshold = error_threshold
        self.conflict_threshold = conflict_threshold

        self.error_count: int = 0
        self.cumulative_error_signal: float = 0.0
        self._caution_level: float = 0.0
        self._errors: deque[PredictionError] = deque(maxlen=100)
        self._last_error: PredictionError | None = None
        # Per-channel control demand — the recency-decayed sum of error
        # magnitudes attributed to each control channel. This is the
        # "expected payoff from control" term of the EVC computation.
        self._channel_demand: dict[str, float] = {
            "decision": 0.0,
            "inhibition": 0.0,
        }
        # Deployment cost per channel (EVC cost term). A raised DDM
        # threshold costs deliberation time; a raised inhibition
        # threshold costs withheld output.
        self._control_costs: dict[str, float] = {
            "decision": 0.08,
            "inhibition": 0.05,
        }
        # Adjustment gain per channel when its EVC is positive —
        # preserves the pre-EVC mappings (DDM: +0.5·caution,
        # inhibition: +0.3·caution).
        self._control_gains: dict[str, float] = {
            "decision": 0.5,
            "inhibition": 0.3,
        }

    def record_prediction(
        self,
        expected: str,
        actual: str,
        context: str = "",
        confidence: float = 1.0,
        channel: str = "decision",
    ) -> PredictionError:
        """Record a prediction and its actual outcome.

        Compares the expected outcome to the actual outcome and
        computes an error signal. If the error magnitude exceeds the
        threshold, it's counted as a genuine error and increases the
        caution level.

        The error magnitude is computed from string similarity —
        if expected and actual are identical, error is 0; if they
        share no words, error is 1; partial overlap gives intermediate
        values. This is a heuristic for semantic mismatch.

        The magnitude is scaled by the model's own confidence. A
        low-confidence wrong prediction produces a much smaller error
        signal than a high-confidence wrong prediction — matching the
        idea that an uncertain prior should not generate a full ERN.

        Args:
            expected: What was predicted to happen.
            actual: What actually happened.
            context: What task/situation this occurred in (for
                context-specific caution adjustment).
            confidence: How confident the model was in the prediction
                (0..1). Default 1.0 for callers that don't supply it.
            channel: Which control channel this error is evidence for
                (EVC attribution). Default "decision" — committing to
                a response on too little evidence.

        Returns:
            The PredictionError record.
        """
        error_magnitude = self._compute_mismatch(expected, actual)
        # Scale by confidence: uncertain predictions are less surprising.
        # Pure confidence weighting — a guess (confidence ~0) carries no
        # error signal no matter how wrong it was; the ERN indexes the
        # violation of an actual expectation, not of a coin flip.
        confidence_weight = min(1.0, max(0.0, confidence))
        error_magnitude = min(1.0, max(0.0, error_magnitude * confidence_weight))

        error = PredictionError(
            expected=expected,
            actual=actual,
            error_magnitude=error_magnitude,
            context=context,
            channel=channel,
            signal="ern",
        )

        if error_magnitude >= self.error_threshold:
            # Increase caution — proportional to error magnitude
            # The ERN scales with error size (Gehring et al., 1993)
            self._caution_level = min(
                self.max_caution,
                self._caution_level + error_magnitude * 0.3,
            )

        self._register(error)
        return error

    def record_conflict(
        self,
        conflict: float,
        context: str = "",
    ) -> PredictionError:
        """Record response conflict detected during action selection.

        The ACC's signature signal is not only post-hoc error but
        pre-decision *conflict* — co-activation of competing responses
        (Botvinick et al., 2001). In Genesis the basal ganglia derives
        conflict as the runner-up/winner salience ratio; a near-tie
        means the selected response had to out-compete a strong rival.

        Strong conflict raises caution prospectively (conflict
        adaptation; Gratton et al., 1992): a conflicted decision is
        evidence the task needs more control on subsequent trials —
        before any error has occurred. Mild runner-up presence is
        normal and gated by ``conflict_threshold``.

        Args:
            conflict: Response-conflict strength, 0..1 (the basal
                ganglia's derived conflict: runner-up / winner).
            context: What task/situation the conflict occurred in.

        Returns:
            The PredictionError record (signal="conflict").
        """
        conflict = min(1.0, max(0.0, conflict))
        error = PredictionError(
            expected="",
            actual="",
            error_magnitude=conflict,
            context=context,
            channel="inhibition",
            signal="conflict",
        )
        if conflict >= self.conflict_threshold:
            self._caution_level = min(
                self.max_caution,
                self._caution_level + conflict * 0.25,
            )
        self._register(error)
        return error

    def record_reward_prediction_error(
        self,
        rpe: float,
        context: str = "",
    ) -> PredictionError:
        """Record a reward prediction error δ from the TD learner.

        Holroyd & Coles (2002): the ERN/FRN is generated when the
        midbrain dopamine system reports an outcome *worse than
        expected* — a negative RPE produces a phasic dopamine dip that
        the ACC reads as an error signal. The same machinery produces
        the response-locked ERN and the feedback-related negativity
        (FRN); both index δ−.

        A negative δ is an error proportional to its magnitude;
        positive or zero δ means the outcome met or beat the
        prediction — recorded for the channel's demand estimate but
        no caution is recruited.

        Args:
            rpe: The signed reward prediction error δ from the TD
                update (unbounded; clipped to [0, 1] on the negative
                side).
            context: What task/situation produced the outcome.

        Returns:
            The PredictionError record (signal="frn").
        """
        magnitude = min(1.0, max(0.0, -rpe))
        error = PredictionError(
            expected="",
            actual="",
            error_magnitude=magnitude,
            context=context,
            channel="decision",
            signal="frn",
        )
        if magnitude >= self.error_threshold:
            self._caution_level = min(
                self.max_caution,
                self._caution_level + magnitude * 0.3,
            )
        self._register(error)
        return error

    def _error_gate(self, error: PredictionError) -> bool:
        """Whether a signal crossed its detection threshold.

        Each signal type gates at its own level: ERN and FRN records
        are errors at ``error_threshold``, but conflict is monitoring
        demand — it only counts as an error at ``conflict_threshold``.
        Below that, runner-up competition is normal selection, not a
        failure.
        """
        threshold = self.conflict_threshold if error.signal == "conflict" else self.error_threshold
        return error.error_magnitude >= threshold

    def _register(self, error: PredictionError) -> None:
        """Common bookkeeping for a recorded monitoring signal.

        Evaluates the record against its signal's detection gate,
        appends it, attributes its magnitude to the control channel's
        demand (the EVC payoff term), and refreshes the derived window
        statistics.
        """
        error.is_error = self._error_gate(error)
        self._errors.append(error)
        self._last_error = error

        # Every signal contributes to its channel's demand — graded,
        # not thresholded: small errors still carry evidence that
        # control in that channel would pay off. Only known channels
        # accumulate — an unrecognized channel name would otherwise
        # grow dead demand that no EVC computation ever reads.
        if error.channel in self._channel_demand:
            self._channel_demand[error.channel] += error.error_magnitude

        # Derive error_count and cumulative_error_signal from the
        # rolling window (maxlen=100) so they reflect recent state,
        # not lifetime totals. A lifetime counter only goes up and
        # doesn't represent its current condition. Only count signals
        # that crossed their detection gate.
        self.error_count = sum(1 for e in self._errors if e.is_error)
        self.cumulative_error_signal = sum(e.error_magnitude for e in self._errors if e.is_error)

    def compute_error_signal(self) -> float:
        """Compute the current error signal (ERN-like).

        The error signal is a function of recent errors — it's high
        right after an error and decays over time. This models the
        ERN, which is a transient response to error detection.

        Returns:
            A float in [0, 1] representing the current error signal
            strength.
        """
        if not self._errors:
            return 0.0

        # Recent errors contribute more (exponential decay by recency)
        total_signal = 0.0
        for i, error in enumerate(reversed(self._errors)):
            if i >= 10:  # only consider last 10 errors
                break
            if not error.is_error:
                continue
            # Recency weight: most recent error has weight 1.0,
            # older errors decay exponentially
            recency_weight = 0.9**i
            total_signal += error.error_magnitude * recency_weight

        return min(1.0, total_signal)

    def get_caution_level(self) -> float:
        """Get the current caution level (0..1).

        The caution level reflects how cautious the system should be
        based on recent errors. It's high right after errors (post-error
        slowing) and decays over time in the absence of new errors.

        This value can be used to:
        - Raise the DDM decision threshold (more evidence needed)
        - Raise the inhibition threshold (more likely to suppress)
        - Increase response time (post-error slowing)

        Returns:
            A float in [0, max_caution] representing current caution.
        """
        return self._caution_level

    def raise_caution(self, amount: float, channel: str = "decision") -> None:
        """Manually raise the caution level.

        Called when a self-correction or other metacognitive signal
        indicates the system should be more careful, even if no
        explicit prediction error was recorded. The amount is also
        attributed to the named control channel's demand — a manual
        caution raise is evidence that control in that channel is
        needed (EVC payoff term).

        Args:
            amount: How much to raise caution (0..1).
            channel: Control channel the caution is evidence for.
                Default "decision"; use "inhibition" for caught-about-
                to-say-it self-corrections.
        """
        amount = min(1.0, max(0.0, amount))
        self._caution_level = min(
            self.max_caution,
            max(self.min_caution, self._caution_level + amount),
        )
        if channel in self._channel_demand:
            self._channel_demand[channel] += amount

    def expected_value_of_control(self) -> dict[str, float]:
        """Expected value of control per channel (Shenhav et al., 2013).

        EVC_i = demand_i − cost_i

        where demand_i is the recency-decayed sum of error magnitudes
        attributed to channel i (the expected payoff control there
        would protect) and cost_i is the channel's deployment cost.
        Positive EVC means recruiting that control is worth the
        effort; negative means the cost outweighs the expected error
        it would prevent — the dACC's "is it worth it" computation.

        Returns:
            Mapping of control channel name to its current EVC.
        """
        return {
            channel: self._channel_demand.get(channel, 0.0) - cost
            for channel, cost in self._control_costs.items()
        }

    def control_adjustments(self) -> dict[str, float]:
        """Threshold adjustments for EVC-positive control channels.

        Caution sets how much control to invest; EVC decides where.
        A channel produces an adjustment only when its EVC is positive
        (expected benefit exceeds deployment cost) and caution is high
        enough to warrant acting at all. The adjustment scales with
        caution — EVC picks the identity, demand picks the intensity
        (Shenhav, Botvinick & Cohen, 2013).

        Returns:
            Mapping of channel name to adjustment amount:
            "decision" → add to the DDM threshold base,
            "inhibition" → add to the inhibition threshold base.
        """
        if self._caution_level <= 0.3:
            return {}
        evc = self.expected_value_of_control()
        return {
            channel: self._caution_level * self._control_gains[channel]
            for channel in self._control_costs
            if evc[channel] > 0.0
        }

    def tick(self, dt: float = 1.0) -> None:
        """Advance the error monitor by dt.

        Applies caution decay — in the absence of new errors, caution
        gradually returns to baseline. This models the recovery from
        post-error slowing (Rabbitt, 1966). Per-channel demand decays
        with it: control demand is a recency signal, so the EVC
        computation sees the same horizon caution does.

        Args:
            dt: Time step.
        """
        if dt <= 0:
            return
        if self._caution_level > self.min_caution:
            self._caution_level = max(
                self.min_caution,
                self._caution_level - self.caution_decay_rate * dt,
            )
        decay = max(0.0, 1.0 - self.caution_decay_rate * dt)
        for channel in self._channel_demand:
            self._channel_demand[channel] *= decay

    def mismatch(self, expected: str, actual: str) -> float:
        """Raw semantic mismatch between two outcome strings (0..1).

        This is the discrepancy :meth:`record_prediction` scales by
        confidence to produce the ERN magnitude. Callers that need
        the discrepancy itself — perceptual learning, where a wrong
        read is wrong regardless of how confident the predictor was —
        should use this rather than dividing the scaled magnitude
        back out.
        """
        return self._compute_mismatch(expected, actual)

    def _compute_mismatch(self, expected: str, actual: str) -> float:
        """Compute the mismatch between expected and actual outcomes.

        Uses word overlap as a heuristic for semantic similarity.
        If the strings are identical, mismatch is 0. If they share
        no words, mismatch is 1. Partial overlap gives intermediate
        values.

        Args:
            expected: The predicted outcome.
            actual: The actual outcome.

        Returns:
            A float in [0, 1] representing the mismatch magnitude.
        """
        if expected.lower().strip() == actual.lower().strip():
            return 0.0

        expected_words = set(re.findall(r"[a-z0-9]+", expected.lower()))
        actual_words = set(re.findall(r"[a-z0-9]+", actual.lower()))

        if not expected_words and not actual_words:
            return 0.0
        if not expected_words or not actual_words:
            return 1.0

        # Jaccard distance = 1 - Jaccard similarity
        intersection = len(expected_words & actual_words)
        union = len(expected_words | actual_words)
        similarity = intersection / union if union > 0 else 0.0
        return 1.0 - similarity

    @property
    def recent_errors(self) -> list[PredictionError]:
        """Recent prediction errors (most recent first)."""
        return list(reversed(self._errors))

    @property
    def last_error(self) -> PredictionError | None:
        """The most recent error, or None if no errors recorded."""
        return self._last_error

    @property
    def error_rate(self) -> float:
        """The proportion of recorded monitoring signals that were errors.

        The denominator is every recorded signal (ERN, FRN, conflict),
        not just predictions — sub-threshold signals are demand
        evidence, not errors. Returns 0.0 if nothing was recorded.
        """
        if not self._errors:
            return 0.0
        errors = sum(1 for e in self._errors if e.is_error)
        return errors / len(self._errors)

    def reset(self) -> None:
        """Reset all error tracking (e.g., when starting a new task)."""
        self._caution_level = 0.0
        self._errors.clear()
        self._last_error = None
        self.error_count = 0
        self.cumulative_error_signal = 0.0
        for channel in self._channel_demand:
            self._channel_demand[channel] = 0.0

    def get_threshold_adjustment(self) -> float:
        """Get the recommended DDM threshold adjustment based on caution.

        This is the decision-channel slice of :meth:`control_adjustments`:
        the same EVC gating applies, so caution only pushes the
        threshold up where the expected value of control says the
        decision channel is worth reinforcing — not unconditionally.

        Returns:
            A float to add to thresholds (0 when caution is low or
            the decision channel's EVC is non-positive, up to
            ~0.4 at maximum caution with positive EVC).
        """
        return self.control_adjustments().get("decision", 0.0)
