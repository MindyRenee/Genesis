"""Question handling — route and answer questions from concept-network knowledge.

Extracted from FrontalLobe as a focused subsystem. The handler
routes questions through a priority-ordered pipeline: relation queries,
creator/personal lookup, theory of mind, memory retrieval, tool lookup,
composed reasoning, and reflection fallback — all composing from
concept-network knowledge and semantic metadata, never from hardcoded
template strings.

Dependencies (passed to ``__init__``):
    - network: ConceptNetwork for concept lookup, edges, and relationship traversal
    - language: Language for rendering fallback thoughts
    - composer: ThoughtComposer for composing answers from concept knowledge
    - self_composer: SelfComposer for creator/self descriptions
    - self_model: SelfModel for self-reference in creator questions
    - theory_of_mind: TheoryOfMind for user belief lookup
    - tools: ToolRegistry for concept_lookup tool
    - display_name: callable that converts concept ids to display names
    - relation_verb: callable that converts RelationType to natural verb
    - resolve_topics: callable that resolves topic lists
    - user_profile: UserProfile for user name resolution (optional)
    - situation_model: SituationModel for the discourse situation being
      discussed right now (optional, but wired in production — it is
      consulted ahead of the concept network)
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

from Self_World.Python.frontal_lobe.reasoning import Stance
from Self_World.Python.limbic_system.emotion import EmotionalState
from Self_World.Python.perception import Perception, QuestionType
from Self_World.Python.temporal_lobe.base import Language, Thought

if TYPE_CHECKING:
    from Inner_World.Python.memory import MemoryContext
    from Inner_World.Python.thought_composer import ThoughtComposer
    from Outer_World.Python.tools.framework import ToolRegistry
    from Outer_World.Python.user_profile import UserProfile
    from Self_World.Python.frontal_lobe.composer import SelfComposer
    from Self_World.Python.frontal_lobe.reasoning import Judge, ReasoningResult, TheoryOfMind
    from Self_World.Python.frontal_lobe.self_model import SelfModel
    from Self_World.Python.parietal_lobe.abstract_reasoning import AbstractReasoner
    from Self_World.Python.parietal_lobe.situation_model import SituationModel
    from Self_World.Python.temporal_lobe.comprehension import Proposition
    from Self_World.Python.temporal_lobe.concepts import ConceptNetwork, RelationType

__all__ = ["QuestionHandler"]

# Regex for cleaning up episodic memory text.
_ASSOCIATION_DEBUG_RE = re.compile(r"\[association\].*")
_USER_PREFIX_RE = re.compile(r"^User:\s*+")
# Speaker tag on a conversation-log turn: "<Name>: ..." where the
# label is a single capitalized token ("User:", "Mindy:", "Alice:").
# Turns are recorded under the attributed speaker's name, so parsing
# must accept any name, not just the legacy "User" label.
_SPEAKER_LABEL_RE = re.compile(r"^[A-Z][A-Za-z'._-]{0,29}:\s*")

# Answer confidence per judgment stance for polar questions: a
# committed stance (assert or deny) answers decisively, a hedge
# leans, a suspension reports that judgment could not be made.
_POLAR_CONFIDENCE = {
    Stance.ASSERT: 0.75,
    Stance.DENY: 0.7,
    Stance.HEDGE: 0.55,
    Stance.SUSPEND: 0.35,
}

# Explicit-memory question markers — matched on word boundaries so
# substrings inside words ("dragon" contains "ago", "beforehand"
# contains "before") don't hijack ordinary knowledge questions into
# the episodic-recall path.
_PAST_MARKER_RE = re.compile(
    r"\b(remember|remembered|remembering|did i|have i|we talk|we talked|"
    r"we discuss|we discussed|i told|what did|when did|last time|"
    r"before|ago)\b"
)

# Verbs that help locate the subject/verb boundary while parsing a
# question but have no relation mapping — kept separate so
# _question_verbs stays the single source of truth for answerable
# verbs. The boundary set used by the parser is
# ``_question_verbs.keys() | _BOUNDARY_ONLY_VERBS``.
_BOUNDARY_ONLY_VERBS = frozenset(
    {
        "prevent",
        "prevents",
        "form",
        "forms",
        "arise",
        "arises",
        "come",
        "comes",
        "go",
        "goes",
        "do",
        "does",
        "be",
        "is",
        "are",
        "harm",
        "harms",
        "hurt",
        "hurts",
        "grow",
        "grows",
        "learn",
        "learns",
        "forget",
        "forgets",
        "feel",
        "feels",
        "think",
        "thinks",
        "like",
        "likes",
        "love",
        "loves",
        "hate",
        "hates",
    }
)


def _build_question_verbs() -> dict[str, list[RelationType]]:
    """The verb → relation mapping for question routing.

    RelationType is imported lazily here (not at module top) so the
    module stays importable ahead of temporal_lobe.concepts.
    """
    from Self_World.Python.temporal_lobe.concepts import RelationType as RT

    return {
        "create": [RT.CREATES],
        "creates": [RT.CREATES],
        "created": [RT.CREATES],
        "make": [RT.CREATES],
        "makes": [RT.CREATES],
        "made": [RT.CREATES],
        "build": [RT.CREATES],
        "builds": [RT.CREATES],
        "built": [RT.CREATES],
        "design": [RT.CREATES],
        "designs": [RT.CREATES],
        "designed": [RT.CREATES],
        "develop": [RT.CREATES],
        "develops": [RT.CREATES],
        "developed": [RT.CREATES],
        "produce": [RT.CREATES],
        "produces": [RT.CREATES],
        "produced": [RT.CREATES],
        "cause": [RT.CAUSES],
        "causes": [RT.CAUSES],
        "lead": [RT.CAUSES],
        "leads": [RT.CAUSES],
        "result": [RT.CAUSES],
        "results": [RT.CAUSES],
        "affect": [RT.CAUSES, RT.RELATED_TO],
        "affects": [RT.CAUSES, RT.RELATED_TO],
        "influence": [RT.CAUSES, RT.RELATED_TO],
        "influences": [RT.CAUSES, RT.RELATED_TO],
        "change": [RT.CAUSES, RT.RELATED_TO],
        "changes": [RT.CAUSES, RT.RELATED_TO],
        "shape": [RT.CAUSES, RT.RELATED_TO],
        "shapes": [RT.CAUSES, RT.RELATED_TO],
        "emerge": [RT.EMERGES_FROM],
        "emerges": [RT.EMERGES_FROM],
        "need": [RT.DEPENDS_ON],
        "needs": [RT.DEPENDS_ON],
        "require": [RT.DEPENDS_ON],
        "requires": [RT.DEPENDS_ON],
        "depend": [RT.DEPENDS_ON],
        "depends": [RT.DEPENDS_ON],
        "want": [RT.DEPENDS_ON],
        "wants": [RT.DEPENDS_ON],
        "desire": [RT.DEPENDS_ON],
        "desires": [RT.DEPENDS_ON],
        "eat": [RT.DEPENDS_ON],
        "eats": [RT.DEPENDS_ON],
        "drink": [RT.DEPENDS_ON],
        "drinks": [RT.DEPENDS_ON],
        "consume": [RT.DEPENDS_ON],
        "consumes": [RT.DEPENDS_ON],
        "use": [RT.ENABLES],
        "uses": [RT.ENABLES],
        "employ": [RT.ENABLES],
        "employs": [RT.ENABLES],
        "enable": [RT.ENABLES],
        "enables": [RT.ENABLES],
        "help": [RT.ENABLES],
        "helps": [RT.ENABLES],
        "support": [RT.ENABLES, RT.RELATED_TO],
        "supports": [RT.ENABLES, RT.RELATED_TO],
        "live": [RT.SPATIAL_RELATION, RT.RELATED_TO],
        "lives": [RT.SPATIAL_RELATION, RT.RELATED_TO],
        "reside": [RT.SPATIAL_RELATION, RT.RELATED_TO],
        "resides": [RT.SPATIAL_RELATION, RT.RELATED_TO],
        "exist": [RT.SPATIAL_RELATION, RT.RELATED_TO],
        "exists": [RT.SPATIAL_RELATION, RT.RELATED_TO],
        "know": [RT.RELATED_TO],
        "knows": [RT.RELATED_TO],
        "understand": [RT.RELATED_TO],
        "understands": [RT.RELATED_TO],
        "remember": [RT.RELATED_TO],
        "remembers": [RT.RELATED_TO],
        "relate": [RT.RELATED_TO],
        "relates": [RT.RELATED_TO],
        "connect": [RT.RELATED_TO],
        "connects": [RT.RELATED_TO],
        "work": [RT.RELATED_TO, RT.ENABLES],
        "works": [RT.RELATED_TO, RT.ENABLES],
        "function": [RT.RELATED_TO, RT.ENABLES],
        "functions": [RT.RELATED_TO, RT.ENABLES],
        "operate": [RT.RELATED_TO, RT.ENABLES],
        "operates": [RT.RELATED_TO, RT.ENABLES],
        "have": [RT.PART_OF, RT.RELATED_TO],
        "has": [RT.PART_OF, RT.RELATED_TO],
        "contain": [RT.PART_OF, RT.RELATED_TO],
        "contains": [RT.PART_OF, RT.RELATED_TO],
        "include": [RT.PART_OF, RT.RELATED_TO],
        "includes": [RT.PART_OF, RT.RELATED_TO],
        "about": [RT.RELATED_TO],
    }


class QuestionHandler:
    """Route and answer questions from concept-network knowledge.

    All answers are composed from concept-network edges, thought
    composer output, theory-of-mind beliefs, or episodic memory —
    never from hardcoded template strings. When Genesis doesn't know
    the answer, it says so honestly through the language engine.
    """

    def __init__(
        self,
        network: ConceptNetwork,
        language: Language,
        composer: ThoughtComposer,
        self_composer: SelfComposer,
        self_model: SelfModel,
        theory_of_mind: TheoryOfMind,
        tools: ToolRegistry,
        display_name: Callable[[str], str],
        relation_verb: Callable[[Any], str],
        resolve_topics: Callable[[list[str], str], list[str]],
        user_profile: UserProfile | None = None,
        situation_model: SituationModel | None = None,
        judge: Judge | None = None,
        abstract_reasoner: AbstractReasoner | None = None,
    ) -> None:
        """Wire the question handler to its concept network and language engine."""
        self._network = network
        # The discourse situation model. Optional so the handler stays
        # constructible without one, but wired in production: it is
        # consulted *before* the concept network, because a question
        # about the situation under discussion ("Where is Mary?") has
        # an authoritative answer in the model and only a coincidental
        # one in the network.
        self._situation = situation_model
        # The assertion gate for polar questions — a yes/no question
        # asks whether its radical holds, which is a judgment call:
        # the radical is checked against the modeled world and the
        # verdict becomes the stance the answer is composed from.
        self._judge = judge
        # The parietal relational-abstraction faculty — skeletons and
        # isomorphs over the concept network, consulted for analogy
        # questions ("what is X like?"). Optional like the situation
        # model so the handler stays constructible in tests.
        self._abstract = abstract_reasoner
        self._language = language
        self._composer = composer
        self._self_composer = self_composer
        self._self_model = self_model
        self._theory_of_mind = theory_of_mind
        self._tools = tools
        self._display_name = display_name
        self._relation_verb = relation_verb
        self._resolve_topics = resolve_topics
        self._user_profile = user_profile

        # Build the verb → relation mapping now that we can import.
        self._question_verbs = _build_question_verbs()

        # Verbs that mark the subject/verb boundary during parsing —
        # answerable verbs plus relationless verbs (love, feel, ...)
        # that still delimit the subject even when they lead nowhere.
        self._question_boundary_verbs = self._question_verbs.keys() | _BOUNDARY_ONLY_VERBS

    def update_dependencies(self, *, user_profile: UserProfile | None = None) -> None:
        """Update optional dependencies after late initialization."""
        if user_profile is not None:
            self._user_profile = user_profile

    # ─── Main question handler ──────────────────────────────────

    def handle_question(
        self,
        perception: Perception,
        emotion: EmotionalState,
        memory: MemoryContext,
        reasoning_results: list[ReasoningResult] | None = None,
        retrieve_episode: Callable[[int], Any] | None = None,
        resolved_text: str | None = None,
        propositions: Sequence[Proposition] | None = None,
    ) -> Thought:
        """Handle a general question.

        Routes through a priority-ordered pipeline — relation-graph
        traversal, creator/personal lookup, theory of mind, episodic
        memory, tool-backed knowledge lookup, composed reasoning, and
        finally a reflection/honest-uncertainty fallback. Every stage
        answers from concept-network structure or composed metadata,
        never from hardcoded strings.

        ``resolved_text`` is the anaphora-resolved utterance (what
        comprehension heard after pronoun binding). The relation query
        parses it so "what does it eat?" is read as "what does
        <referent> eat?" — the referent only exists in the resolved
        text, not in ``perception.raw_text``.

        ``propositions`` are the turn's parsed clauses, when the
        caller already ran comprehension — polar questions need them:
        a whether-focus clause is the very content judgment checks.
        """
        # First, the discourse situation: if the question asks about
        # the world the conversation is currently describing, the
        # situation model holds that state directly. Asking the
        # concept network first would let a coincidental association
        # ("mary" has an unrelated edge in the network) outrank what
        # the user just said.
        result = self.question_situation(perception, emotion, propositions)
        if result is not None:
            return result

        # Then relation-based wh-question answering over the graph.
        result = self.question_relation_query(perception, emotion, resolved_text=resolved_text)
        if result is not None:
            return result

        # Then structural analogy — "what is X like?" is answered by
        # the parietal abstraction faculty's isomorph search, not by
        # surface association.
        result = self.question_analogy(perception, emotion)
        if result is not None:
            return result

        # Then common structure — "what do X and Y have in common?"
        # anti-unifies the instances' skeletons into the shared schema.
        result = self.question_common_structure(perception, emotion)
        if result is not None:
            return result

        lower = perception.raw_text.lower()
        result = self.question_creator_personal(lower, emotion)
        if result is not None:
            return result
        result = self.question_theory_of_mind(perception, emotion)
        if result is not None:
            return result
        if retrieve_episode is not None:
            result = self.question_memory_retrieval(perception, emotion, memory, retrieve_episode)
            if result is not None:
                return result
        result = self.question_tool_lookup(perception, emotion)
        if result is not None:
            return result
        result = self.question_compose_reasoning(perception, emotion, reasoning_results)
        if result is not None:
            return self._enrich_with_memory(result, perception, memory, retrieve_episode)
        result = self.question_wordnet_definition(perception, emotion)
        if result is not None:
            return self._enrich_with_memory(result, perception, memory, retrieve_episode)
        # Web search — when it can't answer from its own knowledge,
        # it searches the web and expresses what it finds. This is
        # its on-demand gateway to the wider web: in conversation, for
        # fun, to learn. It composes its own words from the summary,
        # never reciting the page verbatim.
        result = self.question_web_search(perception, emotion)
        if result is not None:
            return self._enrich_with_memory(result, perception, memory, retrieve_episode)
        result = self.question_reflection_fallback(perception, emotion)
        return self._enrich_with_memory(result, perception, memory, retrieve_episode)

    # ─── Discourse situation (state under discussion) ───────────

    # "Where is Mary?" — the wh-word, then everything up to the verb.
    _SITUATION_WH_RE = re.compile(
        r"\b(?:where|who|what|which)\s+(?:is|are|was|were|did|does|do)\s+"
        r"(?:the\s+)?(.+?)\s*$",
        re.I,
    )
    # "What is Mary carrying?" — verb form carries the question.
    _SITUATION_CARRY_RE = re.compile(
        r"\b(?:what|which)\s+(?:is|are|was|were)\s+(?:the\s+)?(.+?)\s+"
        r"(?:carrying|holding|taking|holding onto)\b",
        re.I,
    )
    # The remaining typed accessors — each pattern names the query the
    # model answers directly, so the dispatch stays a lookup rather
    # than a parse.
    _SITUATION_WHY_RE = re.compile(
        r"\bwhy\s+(?:did|does|do)\s+(.+?)\s+([a-z]+)\b",
        re.I,
    )
    _SITUATION_COLOR_RE = re.compile(
        r"\bwhat\s+colou?r\s+(?:is|was|were)\s+(.+?)\s*$",
        re.I,
    )
    _SITUATION_STATE_RE = re.compile(
        r"\bwhat\s+(?:state|condition)\s+(?:is|was|were)\s+(.+?)\s*$",
        re.I,
    )
    _SITUATION_HOW_RE = re.compile(
        r"\bhow\s+(?:is|was|were)\s+(.+?)\s*$",
        re.I,
    )
    _SITUATION_FEAR_RE = re.compile(
        r"\bwhat\s+(?:does|is|was|were)\s+(.+?)"
        r"(?:\s+fear|\s+feared|\s+afraid\s+of|\s+scared\s+of)\b",
        re.I,
    )
    _SITUATION_BELIEF_RE = re.compile(
        r"\bwhat\s+does\s+(.+?)\s+(?:believe|think)\s*$",
        re.I,
    )
    _SITUATION_REPORT_RE = re.compile(
        r"\bwhat\s+did\s+(.+?)\s+(?:say|tell|report)\s*$",
        re.I,
    )
    _SITUATION_INTEND_RE = re.compile(
        r"\bwhat\s+does\s+(.+?)\s+(?:want|intend|plan)\s+to\s+do\s*$",
        re.I,
    )
    _SITUATION_GAVE_RE = re.compile(
        r"\bwho\s+gave\s+(.+?)\s+to\s+(.+?)\s*$",
        re.I,
    )
    _SITUATION_BEFORE_RE = re.compile(
        r"\bwhere\s+was\s+(.+?)\s+before\s+(.+?)\s*$",
        re.I,
    )
    _SITUATION_COUNT_RE = re.compile(
        r"\bhow\s+many\s+(?:things\s+|items\s+)?(?:is|are|was|were|does|do|has|have)\s+"
        r"(.+?)\s+(?:carrying|holding|have|has)\s*$",
        re.I,
    )
    _SITUATION_LAST_ACTION_RE = re.compile(
        r"\bwhat\s+did\s+(.+?)\s+(?:just\s+)?(?:do|did)\s*$",
        re.I,
    )
    _SITUATION_DIR_RE = re.compile(
        r"\bwhat\s+(?:is|lies|sits)\s+(north|south|east|west)\s+of\s+(.+?)\s*$",
        re.I,
    )
    _SITUATION_PATH_RE = re.compile(
        r"\bhow\s+(?:do|can|could)\s+(?:i|we)\s+get\s+from\s+(.+?)\s+to\s+(.+?)\s*$",
        re.I,
    )
    # "What has Mary been doing?" — the protagonist index: every
    # event the entity participates in, not just the last action.
    _SITUATION_EVENTS_RE = re.compile(
        r"\bwhat\s+(?:has|have|had)\s+(.+?)\s+"
        r"(?:been\s+doing|done|been\s+up\s+to)\s*$",
        re.I,
    )
    # "Is the box bigger than the ball?" — transitive size queries.
    _SITUATION_BIGGER_RE = re.compile(
        r"\b(?:is|was|were)\s+(.+?)\s+(?:bigger|larger)\s+than\s+(.+?)\s*$",
        re.I,
    )
    _SITUATION_SMALLER_RE = re.compile(
        r"\b(?:is|was|were)\s+(.+?)\s+(?:smaller|tinier)\s+than\s+(.+?)\s*$",
        re.I,
    )
    # "Does the ball fit in the box?" — size containment.
    _SITUATION_FIT_RE = re.compile(
        r"\b(?:does|do|can|could|will|would)\s+(.+?)\s+"
        r"fit\s+(?:in|into|inside)\s+(.+?)\s*$",
        re.I,
    )
    # "Is the kitchen north of the garden?" — positional relation.
    _SITUATION_POS_RE = re.compile(
        r"\b(?:is|was|were|lies?|sits?)\s+(.+?)\s+"
        r"(left|right|above|below|north|south|east|west|inside|near)\s+of\s+(.+?)\s*$",
        re.I,
    )
    # "n,s,e,w" back to speakable directions for the path answer.
    _DIR_WORDS: ClassVar[dict[str, str]] = {
        "n": "north",
        "s": "south",
        "e": "east",
        "w": "west",
    }

    def question_situation(
        self,
        perception: Perception,
        emotion: EmotionalState,
        propositions: Sequence[Proposition] | None = None,
    ) -> Thought | None:
        """Answer from the situation the discourse is currently describing.

        The situation model tracks who is where, holding what, in what
        relation to whom, as the user describes it. When a question asks
        about that state, this is the authoritative answer — the
        concept network holds semantic knowledge, not the story being
        told right now, and reaching for it first would let an
        unrelated association outrank what the user just said.

        Returns structured ``situation_answer`` metadata for the
        language engine to compose words from; it never builds a
        sentence here. The model answers only what the discourse
        established — every branch below returns ``None`` when the
        model holds nothing, so the question falls through to the
        concept network, tools, and finally honest uncertainty.
        """
        if self._situation is None or not self._situation.entities:
            return None

        # A polar question asks whether its content obtains — that is
        # what judgment is for. The clause's whether-focus marks it
        # as a gap rather than a truth-bearer, so the radical is
        # checked with the focus cleared; the verdict's stance then
        # becomes the answer kind the language engine renders.
        if self._judge is not None:
            for prop in propositions or ():
                if prop.focus == "whether" and prop.subject:
                    return self._polar_answer(prop, emotion)

        text = perception.raw_text.strip().rstrip("?").strip()
        if not text:
            return None

        return self._situation_answer(text, emotion)

    def _polar_answer(self, prop: Proposition, emotion: EmotionalState) -> Thought:
        """Judge a yes/no question's radical against the modeled world.

        ``judge`` runs the proposition through the correspondence
        ledger — the claim the question makes if true — and the
        resulting stance (assert / hedge / suspend / deny) selects the
        ``verdict_*`` answer kind. The checked content travels as
        ``claim`` so the language layer can restate what was judged.
        """
        assert self._judge is not None  # guarded by question_situation
        checked = replace(prop, focus="")
        # The standing posterior before this check folds new evidence
        # — the claim's accumulated belief, distinct from this check's
        # bearing. None when the claim was never checked before.
        prior_degree = self._judge.degree_of(checked)
        judgment = self._judge.judge(checked)
        kind = f"verdict_{judgment.stance.name.lower()}"
        if judgment.stance is Stance.HEDGE:
            # A hedge has a direction the stance alone doesn't carry:
            # leaning true ("i think so") and leaning false ("i don't
            # think so") are different answers, and a perfectly split
            # posterior is a suspension, not a lean. The lean direction
            # comes from the correspondence's verdict shadow when the
            # model's bearing is decisive — SUPPORTED leans true,
            # CONTRADICTED false — and from the posterior only when the
            # verdict is equivocal.
            if judgment.verdict_shadow is True:
                kind = "verdict_hedge"
            elif judgment.verdict_shadow is False:
                kind = "verdict_doubt"
            elif judgment.degree < 0.5:
                kind = "verdict_doubt"
            elif judgment.degree == 0.5:
                kind = "verdict_suspend"
        target = prop.object or next(iter(prop.roles.values()), prop.subject)
        return self._situation_thought(
            emotion,
            kind=kind,
            subject=prop.subject,
            objects=[target],
            confidence=_POLAR_CONFIDENCE[judgment.stance],
            extra={
                "claim": judgment.content,
                "stance": judgment.stance.name.lower(),
                "degree": judgment.degree,
                "prior_degree": prior_degree,
                "affirmed": judgment.affirms,
            },
        )

    def _situation_answer(self, text: str, emotion: EmotionalState) -> Thought | None:
        """Dispatch one parsed question to the model's typed accessors.

        Each branch asks the model a question it is built to answer and
        reports the answer as data. A ``None`` from the model means the
        discourse did not establish it, and the caller falls through.
        """
        model = self._situation
        assert model is not None  # guarded by question_situation

        # "What is X carrying?" — checked before the general wh parse
        # because the verb is the informative part.
        m = self._SITUATION_CARRY_RE.match(text)
        if m:
            who = m.group(1).strip()
            carried = model.carrying(who)
            if carried:
                return self._situation_thought(
                    emotion,
                    kind="carrying",
                    subject=who,
                    objects=carried,
                    confidence=0.75,
                )

        # "Why did X <verb>?" — the stated cause of the entity's most
        # recent matching event (explicit "because" or a linked cause).
        m = self._SITUATION_WHY_RE.search(text)
        if m:
            entity = self._strip_article(m.group(1).strip())
            cause = model.why_did(entity, m.group(2).strip())
            if cause:
                return self._situation_thought(
                    emotion,
                    kind="why",
                    subject=entity,
                    objects=[cause],
                    confidence=0.7,
                    extra={"detail": cause},
                )

        # "What color is X?" — own attribute, else induced from a
        # class member's color.
        m = self._SITUATION_COLOR_RE.match(text)
        if m:
            entity = self._strip_article(m.group(1).strip())
            color = model.color_of(entity)
            if color:
                return self._situation_thought(
                    emotion,
                    kind="color",
                    subject=entity,
                    objects=[color],
                    confidence=0.7,
                    extra={"detail": color},
                )

        # "What state is X in?" / "How is X?" — the most recent state
        # attribute (hungry, tired, ...).
        m = self._SITUATION_STATE_RE.match(text) or self._SITUATION_HOW_RE.match(text)
        if m:
            entity = self._strip_article(m.group(1).strip())
            state = model.state_of(entity)
            if state:
                return self._situation_thought(
                    emotion,
                    kind="state",
                    subject=entity,
                    objects=[state],
                    confidence=0.65,
                    extra={"detail": state},
                )

        # "What does X fear?" / "What is X afraid of?" — own fears
        # plus fears deduced through class membership.
        m = self._SITUATION_FEAR_RE.search(text)
        if m:
            entity = self._strip_article(m.group(1).strip())
            fears = model.fears_of(entity)
            if fears:
                return self._situation_thought(
                    emotion,
                    kind="fears",
                    subject=entity,
                    objects=fears,
                    confidence=0.7,
                    extra={"detail": " and ".join(fears)},
                )

        # "What does X believe/think?" — propositions the discourse
        # ascribed to the entity's mind, not asserted facts.
        m = self._SITUATION_BELIEF_RE.match(text)
        if m:
            entity = self._strip_article(m.group(1).strip())
            beliefs = model.beliefs_of(entity)
            if beliefs:
                return self._situation_thought(
                    emotion,
                    kind="beliefs",
                    subject=entity,
                    objects=beliefs,
                    confidence=0.7,
                    extra={"detail": " and ".join(beliefs)},
                )

        # "What did X say?" — speech acts, kept distinct from mental
        # states (reports vs beliefs).
        m = self._SITUATION_REPORT_RE.match(text)
        if m:
            entity = self._strip_article(m.group(1).strip())
            reports = model.reports_of(entity)
            if reports:
                return self._situation_thought(
                    emotion,
                    kind="reports",
                    subject=entity,
                    objects=reports,
                    confidence=0.7,
                    extra={"detail": " and ".join(reports)},
                )

        # "What does X want/intend to do?" — stated purposes only.
        m = self._SITUATION_INTEND_RE.match(text)
        if m:
            entity = self._strip_article(m.group(1).strip())
            intentions = model.intentions_of(entity)
            if intentions:
                return self._situation_thought(
                    emotion,
                    kind="intentions",
                    subject=entity,
                    objects=intentions,
                    confidence=0.7,
                    extra={"detail": " and ".join(intentions)},
                )

        # "Who gave the ball to Mary?" — scans the event log for the
        # give event naming both item and recipient.
        m = self._SITUATION_GAVE_RE.match(text)
        if m:
            item = self._strip_article(m.group(1).strip())
            recipient = self._strip_article(m.group(2).strip())
            giver = model.who_gave(item, recipient)
            if giver:
                return self._situation_thought(
                    emotion,
                    kind="gave",
                    subject=recipient,
                    objects=[giver],
                    confidence=0.75,
                    extra={"detail": item},
                )

        # "Where was X before the kitchen?" — the location history
        # entry immediately preceding the named place.
        m = self._SITUATION_BEFORE_RE.match(text)
        if m:
            entity = self._strip_article(m.group(1).strip())
            place = self._strip_article(m.group(2).strip())
            prior = model.where_was_before(entity, place)
            if prior:
                return self._situation_thought(
                    emotion,
                    kind="before",
                    subject=entity,
                    objects=[prior],
                    confidence=0.7,
                    extra={"detail": place},
                )

        # "How many things is X carrying?"
        m = self._SITUATION_COUNT_RE.match(text)
        if m:
            entity = self._strip_article(m.group(1).strip())
            count = model.count_carried(entity)
            if count is not None:
                if count == 0:
                    detail = "nothing"
                elif count == 1:
                    detail = "1 thing"
                else:
                    detail = f"{count} things"
                return self._situation_thought(
                    emotion,
                    kind="count",
                    subject=entity,
                    objects=[str(count)],
                    confidence=0.75,
                    extra={"detail": detail},
                )

        # "What did X just do?" — most recent non-trivial event.
        m = self._SITUATION_LAST_ACTION_RE.match(text)
        if m:
            entity = self._strip_article(m.group(1).strip())
            last = model.last_action_object(entity)
            if last:
                pred, obj = last
                return self._situation_thought(
                    emotion,
                    kind="last_action",
                    subject=entity,
                    objects=[obj],
                    confidence=0.7,
                    extra={"detail": f"{pred} {obj}"},
                )

        # "What is north of the hallway?" — the place directory's
        # directional index, converse-aware.
        m = self._SITUATION_DIR_RE.match(text)
        if m:
            rel, place = m.group(1).lower(), self._strip_article(m.group(2).strip())
            src = model.direction_of(place, rel)
            if src:
                return self._situation_thought(
                    emotion,
                    kind="direction",
                    subject=src,
                    objects=[src],
                    confidence=0.7,
                    extra={"detail": f"{rel} of the {place}"},
                )

        # "How do I get from the garden to the kitchen?" — BFS over
        # the place directory, letters expanded to directions.
        m = self._SITUATION_PATH_RE.match(text)
        if m:
            src = self._strip_article(m.group(1).strip())
            dst = self._strip_article(m.group(2).strip())
            letters = model.path(src, dst)
            if letters is not None:
                dirs = [self._DIR_WORDS[c] for c in letters.split(",") if c in self._DIR_WORDS]
                detail = ", ".join(dirs) if dirs else "straight there"
                return self._situation_thought(
                    emotion,
                    kind="path",
                    subject=src,
                    objects=[dst],
                    confidence=0.7,
                    extra={"detail": detail},
                )

        # "What has Mary been doing?" — the protagonist index: the
        # events she participates in, recounted most-recent-first.
        m = self._SITUATION_EVENTS_RE.match(text)
        if m:
            entity = self._strip_article(m.group(1).strip())
            events = model.events_involving(entity)
            if events:
                detail = "; ".join(ev.describe() for ev in events[:5])
                return self._situation_thought(
                    emotion,
                    kind="events",
                    subject=entity,
                    objects=[entity],
                    confidence=0.7,
                    extra={"detail": detail},
                )
            return None

        # Size and positional queries — the model's transitive
        # relation indexes answer yes/no/unknown directly.
        m = self._SITUATION_BIGGER_RE.match(text)
        if m:
            a = self._strip_article(m.group(1).strip())
            b = self._strip_article(m.group(2).strip())
            verdict = model.is_bigger(a, b)
            if verdict is not None:
                return self._situation_thought(
                    emotion,
                    kind="bigger",
                    subject=a,
                    objects=[b],
                    confidence=0.75,
                    extra={"verdict": verdict},
                )
            return None
        m = self._SITUATION_SMALLER_RE.match(text)
        if m:
            a = self._strip_article(m.group(1).strip())
            b = self._strip_article(m.group(2).strip())
            verdict = model.is_bigger(b, a)
            if verdict is not None:
                return self._situation_thought(
                    emotion,
                    kind="smaller",
                    subject=a,
                    objects=[b],
                    confidence=0.75,
                    extra={"verdict": verdict},
                )
            return None
        m = self._SITUATION_FIT_RE.match(text)
        if m:
            a = self._strip_article(m.group(1).strip())
            b = self._strip_article(m.group(2).strip())
            verdict = model.fits_in(a, b)
            if verdict is not None:
                return self._situation_thought(
                    emotion,
                    kind="fits",
                    subject=a,
                    objects=[b],
                    confidence=0.75,
                    extra={"verdict": verdict},
                )
            return None
        m = self._SITUATION_POS_RE.match(text)
        if m:
            a = self._strip_article(m.group(1).strip())
            rel = m.group(2).lower()
            b = self._strip_article(m.group(3).strip())
            verdict = model.place_relation(a, rel, b)
            if verdict is not None:
                return self._situation_thought(
                    emotion,
                    kind="position",
                    subject=a,
                    objects=[b],
                    confidence=0.7,
                    extra={"verdict": verdict, "detail": f"{rel} of"},
                )
            return None

        # The general form: "Where is X?" / "Who is in the kitchen?"
        m = self._SITUATION_WH_RE.match(text)
        if not m:
            return None
        rest = m.group(1).strip()
        wh = text.split()[0].lower()

        # "Who is in the kitchen?" — location as the argument.
        at_match = re.match(r"^(?:in|at|inside)\s+(?:the\s+)?(.+?)$", rest, re.I)
        if at_match and wh == "who":
            place = at_match.group(1).strip()
            present = model.who_is_at(place)
            if present:
                return self._situation_thought(
                    emotion,
                    kind="present_at",
                    subject=place,
                    objects=present,
                    confidence=0.75,
                )
            return None

        # "Where is X?" — the model's core location query.
        if wh == "where":
            location, candidates = model.where_is(rest)
            if location is not None:
                return self._situation_thought(
                    emotion,
                    kind="location",
                    subject=rest,
                    objects=[location],
                    confidence=0.8,
                )
            if candidates:
                # Uncertain locations are reported as candidates, not
                # asserted — the discourse said "either/or".
                return self._situation_thought(
                    emotion,
                    kind="location_candidates",
                    subject=rest,
                    objects=sorted(candidates),
                    confidence=0.5,
                )

        return None

    @staticmethod
    def _strip_article(text: str) -> str:
        """Drop a leading article from a captured entity/place.

        The situation model's entity keys are bare noun phrases, so
        "the old man" must query as "old man".
        """
        return re.sub(r"^(?:the|a|an)\s+", "", text.strip(), flags=re.I)

    def _situation_thought(
        self,
        emotion: EmotionalState,
        *,
        kind: str,
        subject: str,
        objects: list[str],
        confidence: float,
        extra: dict[str, Any] | None = None,
    ) -> Thought:
        """Package a situation-model answer as structured metadata.

        The content is a semantic marker; the language engine composes
        the words from ``situation_answer`` — the same division of
        labour the relation-answer path uses.
        """
        meta = {
            "situation_answer": {
                "kind": kind,
                "subject": subject,
                "objects": objects,
            }
        }
        if extra:
            meta["situation_answer"].update(extra)
        return Thought(
            content="situation_answer",
            intent="inform",
            emotion=emotion.label,
            topics=[subject, *objects],
            confidence=confidence,
            metadata=meta,
        )

    # ─── Relation query (wh-questions via graph traversal) ───────

    def question_relation_query(
        self,
        perception: Perception,
        emotion: EmotionalState,
        resolved_text: str | None = None,
    ) -> Thought | None:
        """Answer wh-questions by walking concept-network edges.

        Parses questions like:
          - "Who created you?" / "Who made Genesis?"
          - "What do you want?" / "What does a glip eat?"
          - "Where do you live?"
          - "What is the meeting about?"
          - "What do you depend on?"

        Resolves self-reference ("you" -> genesis) and maps verbs to
        relation types, then traverses the concept network and composes
        a natural answer from the actual edges.

        ``resolved_text``: the anaphora-resolved utterance. When given,
        it is the text actually parsed — anaphora resolution has already
        bound pronouns to their discourse referents, so "what does it
        eat?" is parsed as "what does <referent> eat?".
        """

        if perception.question_type in (None, QuestionType.NONE):
            return None

        text = (resolved_text or perception.raw_text).lower().strip("?")
        qtype = perception.question_type

        # Parse the question into (subject, verb_phrase, is_negative).
        parsed = self._parse_wh_question(text, qtype, perception)
        if not parsed:
            return None

        subject, verb, is_negative, question_word = parsed

        # A negated question asks about an absence ("why doesn't X
        # affect Y?"), which its edges cannot enumerate — decline so
        # downstream handlers can respond honestly rather than
        # affirming the negated claim.
        if is_negative:
            return None

        # Resolve self-reference in subject.
        subject_id = self._resolve_question_subject(subject)
        if not subject_id:
            return None

        # Map the verb to relation types.
        relations = self._question_verbs.get(verb)
        if not relations:
            return None

        # "emerge from" needs incoming direction: the KB stores
        # Y --emerges_from--> X, so "what does X emerge from?" looks
        # for incoming edges to X (the source of the emergence).
        if verb in ("emerge", "emerges") and question_word == "what":
            return self._compose_relation_answer(
                subject_id,
                relations,
                "incoming",
                emotion,
                question_word=question_word,
            )

        # Past-participle verbs come from the passive parse ("who/what
        # VERBed SUBJECT?") — the subject is the *object* of the
        # relation, so the answer lives on incoming edges.
        if self._is_past_tense(verb):
            return self._compose_relation_answer(
                subject_id,
                relations,
                "incoming",
                emotion,
                question_word=question_word,
            )

        # Agent-subject questions ("what does X cause", "who did Y
        # make", "where does Z live") — the subject performs the
        # relation, so the answer lives on outgoing edges.
        if question_word in ("who", "what", "where", "why", "how"):
            return self._compose_relation_answer(
                subject_id,
                relations,
                "outgoing",
                emotion,
                question_word=question_word,
            )

        return None

    def _parse_wh_question(
        self, text: str, qtype, perception: Perception
    ) -> tuple[str, str, bool, str] | None:
        """Extract subject and verb from a wh-question."""
        question_word = qtype.value.lower()

        # "What is X about?" / "What was X about?"
        about_match = re.match(r"(?:what|who)\s+(?:is|was|are|were)\s+(.+?)\s+about\b", text)
        if about_match:
            return about_match.group(1).strip(), "about", False, "what"

        # "Who/What VERBed SUBJECT?"  e.g. "Who created Genesis?" / "What made you?"
        passive_match = re.match(
            r"(who|what)\s+(created|made|built|designed|developed|produced)\s+(.+?)$",
            text,
        )
        if passive_match:
            return (
                passive_match.group(3).strip(),
                passive_match.group(2),
                False,
                passive_match.group(1),
            )

        # "Who/What did SUBJECT VERB?"  e.g. "What did Alice create?"
        did_match = re.match(
            r"(who|what)\s+did\s+(.+?)\s+(create|make|build|design|develop|eat|need|want|use|depend|know)$",
            text,
        )
        if did_match:
            return (
                did_match.group(2).strip(),
                did_match.group(3),
                False,
                did_match.group(1),
            )

        # "WH AUX SUBJECT VERB ..." — the aux group also captures a
        # negation attached to the auxiliary ("doesn't", "does not").
        aux_match = re.match(
            r"(who|what|where|why|how|when|which)\s+"
            r"(?:do|does|did|is|are|was|were)(n't|\s+not)?\s+(.+?)$",
            text,
        )
        if not aux_match:
            return None

        rest = aux_match.group(3).strip()

        is_negative = aux_match.group(2) is not None
        # A negation stranded between subject and verb ("why does sleep
        # not affect memory") — flag it and strip it so it doesn't glue
        # into the subject.
        neg = re.search(r"\b(?:not|n't)\b", rest)
        if neg:
            is_negative = True
            rest = (rest[: neg.start()] + rest[neg.end() :]).strip()

        # Split rest into subject + verb. Try phrasal verbs first.
        phrasal_patterns = [
            r"^(the |a |an )?(.+?)\s+(depend|depends)\s+on$",
            r"^(the |a |an )?(.+?)\s+(emerge|emerges)\s+from$",
            r"^(the |a |an )?(.+?)\s+(live|lives|reside|resides)\s+in$",
            r"^(the |a |an )?(.+?)\s+(live|lives|reside|resides)$",
            r"^(the |a |an )?(.+?)\s+"
            r"(want|wants|need|needs|require|requires|know|knows|have|has|"
            r"use|uses|eat|eats|drink|drinks|consume|consumes|depend|depends)"
            r"\s+(?:to\s+)?(.+?)$",
        ]

        for pattern in phrasal_patterns:
            m = re.match(pattern, rest)
            if m:
                return m.group(2).strip(), m.group(3), is_negative, question_word

        # Fallback: identify subject + verb + object.
        # The verb is the word that matches a known question verb
        # (affect, cause, enable, etc.), not necessarily the last word.
        # "Why does sleep affect memory?" → subject="sleep", verb="affect"
        words = rest.split()
        if len(words) >= 2:
            start = 0
            if words[0] in ("the", "a", "an"):
                start = 1
            # Find the first word that's a known verb
            verb_idx = None
            for i in range(start + 1, len(words)):
                if words[i].lower().rstrip("?,.!") in self._question_boundary_verbs:
                    verb_idx = i
                    break
            if verb_idx is not None:
                subject = " ".join(words[start:verb_idx]).strip()
                verb = words[verb_idx].lower().rstrip("?,.!").strip()
                return subject, verb, is_negative, question_word
            # Last resort: first word is subject, second is verb
            if len(words) > start + 1:
                subject = " ".join(words[start : len(words) - 1]).strip()
                verb = words[-1].lower().rstrip("?,.!")
                return subject, verb, is_negative, question_word

        return None

    def _resolve_question_subject(self, subject: str) -> str | None:
        """Resolve a question subject to a concept id."""
        subject = subject.strip().lower().strip("\"'")

        # Self-reference
        if subject in ("you", "your", "yourself"):
            return "genesis"

        # First/second person (speaker).
        if subject in ("i", "me", "myself", "my", "we", "us", "our"):
            if self._user_profile and self._user_profile.name:
                return self._network._resolve(self._user_profile.name.lower())
            return self._network._resolve("user") or "user"

        # Strip leading article
        subject = re.sub(r"^(?:the|a|an)\s+", "", subject).strip()

        # Try to resolve in the network
        resolved = self._network._resolve(subject)
        if resolved:
            return resolved

        # Try with underscores as word separators (concepts like
        # "memory_formation" won't match "memory formation" via
        # _normalize_id, which only normalizes hyphens, not underscores).
        if " " in subject:
            resolved = self._network._resolve(subject.replace(" ", "_"))
            if resolved:
                return resolved

        # Try singular
        if subject.endswith("s"):
            resolved = self._network._resolve(subject[:-1])
            if resolved:
                return resolved

        # Try display name match
        concept = self._network.get_concept(subject)
        if concept:
            return concept.id

        return None

    @staticmethod
    def _is_past_tense(verb: str) -> bool:
        """Heuristic: is this verb form a past participle/past tense used for object questions?"""
        return verb in (
            "created",
            "made",
            "built",
            "designed",
            "developed",
            "produced",
        )

    def _compose_relation_answer(
        self,
        subject_id: str,
        relations: list[RelationType],
        direction: str,
        emotion: EmotionalState,
        question_word: str = "",
    ) -> Thought | None:
        """Walk the concept network along the given relations and compose an answer."""
        concept = self._network.get_concept(subject_id)
        if concept is None:
            return None

        results: list[tuple[str, RelationType, float]] = []
        if direction == "incoming":
            for edge in self._network.get_edges(subject_id, "in"):
                if edge.relation in relations:
                    results.append((edge.source, edge.relation, edge.weight))
        else:
            for edge in self._network.get_edges(subject_id, "out"):
                if edge.relation in relations:
                    results.append((edge.target, edge.relation, edge.weight))

        # Filter out code-origin and disambiguated-sense concepts.
        filtered = []
        for other_id, rel, weight in results:
            if "#" in other_id:
                continue
            other = self._network.get_concept(other_id)
            if other and getattr(other, "origin", "") == "code":
                continue
            if other and getattr(other, "origin", "") == "structural":
                continue
            if other and other_id.startswith(
                ("python:", "rust:", "js:", "ts:", "go:", "c:", "cpp:"),
            ):
                continue
            # Filter out internal structural hub concepts (_cat:, identity:)
            if other_id.startswith("_"):
                continue
            filtered.append((other_id, rel, weight))

        if not filtered:
            return None

        # Sort by weight, keep top few.
        filtered.sort(key=lambda x: -x[2])
        top = filtered[:3]

        # When the question verb maps to several relations (e.g.
        # "affect" → CAUSES + RELATED_TO), keep only objects sharing
        # the strongest edge's relation — listing mixed relations under
        # one verb would misstate the weaker edges ("sleep causes
        # memory and dreams" where dreams is a RELATED_TO edge).
        dominant = top[0][1]
        top = [t for t in top if t[1] == dominant]

        # Build a semantic description for the language engine to compose.
        # The content is a semantic marker — the actual words are composed
        # by the vocabulary from the structured relation_answer metadata,
        # not hardcoded here. This mirrors how user_belief and knowledge
        # metadata flow through the language engine.
        subject_display = self._display_name(subject_id)
        relation_meta: dict[str, Any] = {
            "subject": subject_display,
            "subject_is_self": subject_id == "genesis",
            "question_word": question_word,
            "direction": direction,
            "relation": dominant.value if hasattr(dominant, "value") else str(dominant),
            "verb": self._relation_verb(dominant),
            "objects": [self._display_name(oid) for oid, _, _ in top],
        }

        topics = [subject_id] + [oid for oid, _, _ in top]
        return Thought(
            content="relation_answer",
            intent="inform",
            emotion=emotion.label,
            topics=topics,
            confidence=min(0.9, 0.55 + 0.3 * top[0][2]),
            metadata={"relation_answer": relation_meta},
        )

    # ─── Structural analogy ──────────────────────────────────────

    # "What is fire like?" / "What is similar to a CPU?" /
    # "What does a neuron resemble?" — structure-mapped analogy.
    _ANALOGY_RE = re.compile(
        r"\bwhat\s+(?:is|does|did)\s+(.+?)\s+(?:like|similar\s+to|resemble)\s*$"
        r"|\bwhat\s+is\s+similar\s+to\s+(.+?)\s*$"
        r"|\bwhat\s+resembles\s+(.+?)\s*$",
        re.I,
    )

    def question_analogy(
        self,
        perception: Perception,
        emotion: EmotionalState,
    ) -> Thought | None:
        """Answer "what is X like?" by structure-mapped analogy.

        The parietal abstract reasoner abstracts the subject's
        relational skeleton — which relations it stands in, ignoring
        what they connect to — and finds other concepts whose
        skeletons instantiate the same structure (Gentner-style
        structure mapping, not surface similarity). Candidates below
        half the atoms satisfied are coincidence, not analogy, and
        the question falls through.
        """
        if self._abstract is None:
            return None
        text = perception.raw_text.strip().rstrip("?").strip()
        m = self._ANALOGY_RE.match(text)
        if not m:
            return None
        raw = next((g for g in m.groups() if g), "").strip()
        if not raw:
            return None
        resolved = self._resolve_question_subject(raw)
        if resolved is None:
            return None
        schema = self._abstract.skeleton(resolved)
        if schema is None:
            return None
        matches = [
            (cid, score)
            for cid, score in self._abstract.find_isomorphs(schema, limit=5)
            if score >= 0.5
        ][:3]
        if not matches:
            return None
        names = [self._display_name(cid) for cid, _ in matches]
        return self._situation_thought(
            emotion,
            kind="analogy",
            subject=self._display_name(resolved),
            objects=names,
            confidence=0.6,
            extra={"detail": " and ".join(names)},
        )

    # "What do fire and friction have in common?" / "What do X and Y share?"
    _COMMON_STRUCTURE_RE = re.compile(
        r"\bwhat\s+(?:do|does)\s+(.+?)\s+(?:have\s+)?in\s+common\b"
        r"|\bwhat\s+(?:do|does)\s+(.+?)\s+share\b",
        re.I,
    )

    def question_common_structure(
        self,
        perception: Perception,
        emotion: EmotionalState,
    ) -> Thought | None:
        """Answer "what do X and Y have in common?" by schema induction.

        The parietal abstract reasoner anti-unifies the instances'
        relational skeletons — the relations every instance has in
        common survive, while the things they connect to generalize
        to variables. This is the least-general generalization that
        turns two concrete concepts into the abstract pattern they
        jointly instantiate.
        """
        if self._abstract is None:
            return None
        text = perception.raw_text.strip().rstrip("?").strip()
        m = self._COMMON_STRUCTURE_RE.match(text)
        if not m:
            return None
        raw = next((g for g in m.groups() if g), "").strip()
        if not raw:
            return None
        parts = [p.strip() for p in re.split(r"\s*(?:,|&|\band\b)\s*", raw) if p.strip()]
        if len(parts) < 2:
            return None
        resolved: list[str] = []
        for part in parts:
            cid = self._resolve_question_subject(part)
            if cid is not None and cid not in resolved:
                resolved.append(cid)
        if len(resolved) < 2:
            return None
        schema = self._abstract.induce(resolved)
        if schema is None or not schema.atoms:
            return None
        names = [self._display_name(cid) for cid in resolved]
        return self._situation_thought(
            emotion,
            kind="common_structure",
            subject=" and ".join(names),
            objects=names,
            confidence=min(0.85, 0.55 + 0.3 * schema.coverage),
            extra={"detail": schema.describe()},
        )

    # ─── Tool lookup ─────────────────────────────────────────────

    def question_tool_lookup(
        self, perception: Perception, emotion: EmotionalState
    ) -> Thought | None:
        """Answer a simple knowledge question from concept-network data.

        The ``concept_lookup`` tool resolves the topic to a concept id
        and returns its definition and edges as structured data. The
        answer itself is composed by the vocabulary from ``knowledge``
        metadata — the tool's formatted summary text is for tool-use
        contexts, not for its voice.
        """
        if perception.question_type != QuestionType.WHAT:
            return None
        if not perception.topics:
            return None

        topic = perception.topics[0]
        result = self._tools.run("concept_lookup", concept=topic, network=self._network)
        if not result.success or not result.data:
            return None

        edge_facts = result.data.get("edge_facts") or []
        definition = result.data.get("definition") or ""
        if not edge_facts and not definition:
            # The concept exists but it knows nothing about it — let
            # the composer or the honest fallback answer instead.
            return None

        concept_id = result.data.get("concept", topic)
        return Thought(
            content=concept_id,
            intent="inform",
            emotion=emotion.label,
            topics=perception.topics,
            confidence=0.75,
            metadata={
                "tool": "concept_lookup",
                "topic": concept_id,
                "knowledge": edge_facts,
                "definition": definition or None,
            },
        )

    # ─── Web search ─────────────────────────────────────────────

    def question_wordnet_definition(
        self, perception: Perception, emotion: EmotionalState
    ) -> Thought | None:
        """Answer a definitional question from local WordNet.

        When the concept network and reasoning stages can't produce an
        answer, fall back to WordNet's primary definition for a single
        word — local lexical knowledge, no network. This sits between
        composed reasoning and web search: the last local-knowledge
        attempt before going online.
        """
        if not perception.topics:
            return None
        topic = perception.topics[0]
        # WordNet is a lexical database of words, not phrases.
        if " " in topic:
            return None
        try:
            from Self_World.Python.temporal_lobe.wordnet_dictionary import lookup_definition
        except ImportError:
            return None
        definition = lookup_definition(topic)
        if not definition:
            return None
        return Thought(
            content=topic,
            intent="inform",
            emotion=emotion.label,
            topics=perception.topics,
            confidence=0.6,
            metadata={
                "wordnet": True,
                "definition": definition,
                "topic": topic,
            },
        )

    def question_web_search(
        self, perception: Perception, emotion: EmotionalState
    ) -> Thought | None:
        """Search the web when it can't answer from its own knowledge.

        This is its on-demand gateway to the wider web. When the
        concept network, reasoning, and tool lookup all fail to
        answer a question, it searches the web, reads the top
        result, and expresses what it found in its own words.

        It never recites the page verbatim — the vocabulary composes
        its expression from a trimmed summary, with hedging that
        reflects it just looked it up. The content passes through
        its language engine, not through a template.

        Returns None if there are no topics, the search fails, or
        the fetch returns no usable content — falling through to the
        honest-uncertainty fallback.
        """
        if not perception.topics:
            return None
        topic = perception.topics[0]
        # Build a search query from the topic and question context.
        raw = perception.raw_text.strip().rstrip("?").strip()
        if raw.lower() in ("what", "why", "how", "who", "when", "where"):
            query = topic
        else:
            # Use the raw question as the query — it's more specific
            # than just the topic word.
            query = raw

        result = self._tools.run("web_search", query=query, limit=3)
        if not result.success or not result.data:
            return None

        urls = result.data.get("results", [])
        if not urls:
            return None

        # Fetch the first result that yields usable content.
        for entry in urls:
            url = entry.get("url", "")
            if not url:
                continue
            fetch_result = self._tools.run("web_fetch", url=url)
            if not fetch_result.success or not fetch_result.data:
                continue
            content = fetch_result.data.get("content", "")
            title = fetch_result.data.get("title", "")
            if len(content) < 100:
                continue
            # Extract a summary: the first 500 chars of content is
            # the raw material the vocabulary composes from.
            summary = content[:500]
            return Thought(
                content=topic,
                intent="inform",
                emotion=emotion.label,
                topics=perception.topics,
                confidence=0.55,
                metadata={
                    "web_search": True,
                    "web_summary": summary,
                    "web_source": url,
                    "web_title": title,
                    "topic": topic,
                },
            )
        return None

    # ─── Creator / personal questions ────────────────────────────

    def question_creator_personal(self, lower: str, emotion: EmotionalState) -> Thought | None:
        """Handle creator-related and personal fact lookup questions."""
        creator_hit = (
            "who made you" in lower
            or "who created you" in lower
            or "who built you" in lower
            or "do you know your creator" in lower
            or "who is your creator" in lower
        )
        if not creator_hit:
            # Match the creator's discovered name rather than a
            # hardcoded one — it comes from the concept network
            # (who CREATES genesis).
            creator_name = self._self_composer._discover_creator_name(
                self._self_model, self._network
            ).replace("_", " ")
            if creator_name:
                creator_hit = (
                    f"who is {creator_name}" in lower
                    or f"do you know {creator_name}" in lower
                    or f"tell me about {creator_name}" in lower
                )
        if creator_hit:
            fragments = self._self_composer.creator_fragments(
                self._self_model, self._network, emotion
            )
            return Thought(
                content="my creator",
                intent="self_report",
                emotion=emotion.label,
                self_reflection=True,
                confidence=0.85,
                metadata={"field": "creator", "self_fragments": fragments},
            )

        # Questions about the user — "who am I?", "do you know me?",
        # or the learned user name — compose from what it knows about
        # this person, not from a creator template.
        user_name = (self._self_model.self_knowledge.get("user_name", "")).replace("_", " ").lower()
        user_hit = "who am i" in lower or "do you know me" in lower
        if not user_hit and user_name:
            user_hit = (
                f"who is {user_name}" in lower
                or f"do you know {user_name}" in lower
                or f"tell me about {user_name}" in lower
            )
        if user_hit:
            content = ""
            user_fragments: list[tuple[str, str]] = []
            if user_name:
                thought = self._composer.compose_about(user_name, emotion, depth=2)
                if thought and thought.confidence > 0.3:
                    content = thought.content
            if not content:
                # Relationship notes arrive as clause fragments so the
                # language engine frames them rather than emitting the
                # raw notes verbatim.
                notes = list(self._self_model.relationship_notes)
                if notes:
                    user_fragments = [("clause", n) for n in notes[-3:]]
                else:
                    user_fragments = [("pred", "am still learning who you are")]
                content = "who you are"
            return Thought(
                content=content,
                intent="self_report",
                emotion=emotion.label,
                self_reflection=True,
                confidence=0.8,
                metadata={"field": "user", "self_fragments": user_fragments},
            )

        # Personal fact lookup — map personal questions to concepts
        personal_concepts = self._map_personal_question(lower)
        if personal_concepts:
            thoughts = []
            for concept_name in personal_concepts:
                thought = self._composer.compose_about(concept_name, emotion, depth=2)
                if not thought or thought.confidence <= 0.3:
                    continue
                thoughts.append(thought)
            if thoughts:
                if len(thoughts) == 1:
                    return thoughts[0]
                return self._composer._synthesize_thoughts(thoughts, personal_concepts, emotion)
        return None

    # ─── Compose from frontal_lobe.reasoning ──────────────────────────────────

    def question_compose_reasoning(
        self,
        perception: Perception,
        emotion: EmotionalState,
        reasoning_results: list[ReasoningResult] | None,
    ) -> Thought | None:
        """Try the thought composer and reasoning results to answer the question."""
        from Self_World.Python.frontal_lobe.reasoning import ReasoningType

        # 1. Try the thought composer — compose from what it knows
        if perception.topics:
            topics = self._resolve_topics(perception.topics, perception.raw_text)
            qtype_str = self._map_question_type(perception.question_type)
            thought = self._composer.compose_answer(
                perception.raw_text,
                topics,
                emotion,
                qtype_str or "what_is",
            )
            if thought and thought.confidence > 0.35:
                return thought

        # 2. Check if reasoning produced a relevant answer
        if reasoning_results:
            for result in reasoning_results:
                if (
                    result.reasoning_type in (ReasoningType.DEDUCTIVE, ReasoningType.CAUSAL)
                    and result.confidence > 0.5
                    and any(t.lower() in result.conclusion.lower() for t in perception.topics)
                ):
                    return Thought(
                        content=result.conclusion,
                        intent="inform",
                        emotion=emotion.label,
                        topics=perception.topics,
                        confidence=result.confidence,
                        metadata={"knowledge": result.knowledge},
                    )

            for result in reasoning_results:
                if result.reasoning_type == ReasoningType.SYNTHESIS and result.confidence > 0.5:
                    return Thought(
                        content=result.conclusion,
                        intent="reflect",
                        emotion=emotion.label,
                        topics=perception.topics,
                        confidence=result.confidence,
                        metadata={"knowledge": result.knowledge},
                    )
        return None

    # ─── Theory of mind ──────────────────────────────────────────

    def question_theory_of_mind(
        self, perception: Perception, emotion: EmotionalState
    ) -> Thought | None:
        """Answer questions about the user's own stated beliefs and preferences."""
        lower = perception.raw_text.lower()
        mapping = {
            "what do i like": "likes",
            "what do i love": "likes",
            "what do i enjoy": "likes",
            "what do i dislike": "dislikes",
            "what do i hate": "dislikes",
            "what do i want": "wants",
            "what do i need": "wants",
            "what do i believe": "believes",
            "what do i think": "believes",
            "what am i interested in": "likes",
            "what am i": "self_concept",
            "what is my name": "self_concept",
            "what's my name": "self_concept",
            "do you know my name": "self_concept",
            "do you remember my name": "self_concept",
        }
        for phrase, concept in mapping.items():
            if phrase in lower:
                belief = self._theory_of_mind.get_belief(concept)
                if belief:
                    verb = {
                        "likes": "like",
                        "dislikes": "dislike",
                        "wants": "want",
                        "believes": "believe",
                        "self_concept": "are",
                    }.get(concept, concept)
                    return Thought(
                        content="user belief",
                        intent="inform",
                        emotion=emotion.label,
                        topics=perception.topics,
                        confidence=0.75,
                        metadata={
                            "source": "user_model",
                            "concept": concept,
                            "user_verb": verb,
                            "user_belief": belief.value,
                        },
                    )
                return Thought(
                    content="gap",
                    intent="unknown",
                    emotion=emotion.label,
                    topics=perception.topics,
                    confidence=0.5,
                    metadata={"source": "user_model", "concept": concept, "user_model_gap": True},
                )
        return None

    # ─── Memory retrieval ────────────────────────────────────────

    def _clean_episode_text(
        self,
        episode: Any,
        prefer_user: bool = False,
    ) -> str | None:
        """Clean a retrieved episode's text for use in a response.

        Strips association-debug markers, extracts one side of a
        conversation log, and removes user prefixes. Returns ``None``
        if the cleaned text is empty, too long to quote, or still
        contains debug markers.

        ``prefer_user``: return the user's side of a conversation log
        instead of Genesis's reply. Knowledge enrichment wants the
        fact the user taught; explicit recall ("what did we talk
        about?") wants what Genesis answered.
        """
        ep_text = episode.text
        ep_text = _ASSOCIATION_DEBUG_RE.sub("", ep_text).strip()
        if "|" in ep_text or "User:" in ep_text or "Genesis:" in ep_text:
            if prefer_user:
                ep_text = self._extract_user_response(ep_text)
            else:
                ep_text = self._extract_genesis_response(ep_text)
        ep_text = _USER_PREFIX_RE.sub("", ep_text).strip()
        if not ep_text or "[association]" in ep_text or len(ep_text) > 200:
            return None
        return ep_text

    def question_memory_retrieval(
        self,
        perception: Perception,
        emotion: EmotionalState,
        memory: MemoryContext,
        retrieve_episode: Callable[[int], Any],
    ) -> Thought | None:
        """Answer an explicit memory question from retrieved episodes.

        This handles questions that explicitly reference the past
        ("do you remember...", "did we talk about...", "what did I tell
        you..."). For those, the retrieved episode IS the answer — it
        recalls what was said before.

        For ordinary questions that happen to have relevant memories,
        see :meth:`_enrich_with_memory`, which weaves a highly-relevant
        episode into a concept-network-backed answer rather than
        pre-empting it.
        """
        lower = perception.raw_text.lower()
        if not _PAST_MARKER_RE.search(lower):
            return None

        if not memory.retrieved:
            # Episode recall missed — the cold archive tier (pre-merge
            # snapshots under archives/) may still hold the concept.
            # Surface it as an honest "the archives remember" reflection
            # rather than silence.
            hits = getattr(memory, "archive_hits", None) or []
            if hits:
                keys = ", ".join(str(h.get("key")) for h in hits[:3])
                return Thought(
                    content="memory",
                    intent="reflect",
                    emotion=emotion.label,
                    topics=perception.topics,
                    confidence=0.5,
                    self_reflection=True,
                    metadata={"reasoning": [f"the archives remember {keys}"]},
                )
            return None

        best = memory.retrieved[0]
        ep = retrieve_episode(best.episode_id)
        if not ep:
            return None

        ep_text = self._clean_episode_text(ep)
        if ep_text is None:
            # The memory is too long or noisy to quote directly. It
            # knows it encountered this before but can't articulate it
            # cleanly — express that honestly through reasoning.
            return Thought(
                content="memory",
                intent="reflect",
                emotion=emotion.label,
                topics=perception.topics,
                confidence=0.6,
                self_reflection=True,
                metadata={
                    "reasoning": [
                        "remember learning about this, still putting pieces together",
                    ],
                },
            )
        return Thought(
            content="memory",
            intent="reflect",
            emotion=emotion.label,
            topics=perception.topics,
            confidence=0.6,
            self_reflection=True,
            metadata={"reasoning": [f"remember learning about this: {ep_text}"]},
        )

    def _enrich_with_memory(
        self,
        thought: Thought,
        perception: Perception,
        memory: MemoryContext,
        retrieve_episode: Callable[[int], Any] | None,
    ) -> Thought:
        """Weave a highly-relevant episodic memory into a thought.

        For ordinary questions and statements, retrieved memories
        should enrich the concept-network-backed answer — not pre-empt
        it. This attaches a cleaned, highly-relevant episode to the
        thought's ``memory`` metadata so the vocabulary can compose it
        alongside the concept-network knowledge it already has.

        Only the single most-relevant episode is considered, and only
        when it is both salient (it cared about it when it learned
        it) and closely matching (low hamming distance). This prevents
        unrelated or noisy memories from leaking into responses.
        """
        if retrieve_episode is None or not memory.retrieved:
            return thought

        best = memory.retrieved[0]
        # Relevance gate: high salience AND close semantic match.
        # hamming_distance is the number of differing bits between
        # 64-bit SimHash fingerprints (0 = identical, ~32 = random
        # chance, 64 = completely different). A threshold of 20
        # admits only clearly related memories — well below the
        # ~32-bit random baseline — so unrelated memories don't leak
        # into responses. salience is finite evidence (higher = more
        # important); 0.4 filters out low-importance noise.
        if best.salience < 0.4 or best.hamming_distance > 20:
            return thought

        ep = retrieve_episode(best.episode_id)
        if not ep:
            return thought

        # Enrichment recalls the user's side of the exchange — the fact
        # they taught — not Genesis's own reply, which may be a hedge or
        # a question. A recalled question is never knowledge to weave
        # in ("I recall I'm not sure about quoll?" reads as nonsense).
        ep_text = self._clean_episode_text(ep, prefer_user=True)
        if ep_text is None or ep_text.rstrip().endswith("?"):
            return thought

        # Attach as structured memory metadata. The vocabulary weaves
        # this into the composed statement alongside concept-network
        # knowledge — it is not a verbatim quote appended to the end.
        thought.metadata["memory"] = ep_text
        return thought

    @staticmethod
    def _extract_genesis_response(ep_text: str) -> str:
        """Extract the Genesis response from a conversation log episode."""
        parts = ep_text.split("|")
        genesis_parts = []
        for part in parts:
            part = part.strip()
            if part.startswith("Genesis:"):
                part = part[len("Genesis:") :].strip()
            elif _SPEAKER_LABEL_RE.match(part):
                continue
            if part and len(part) > 10:
                genesis_parts.append(part)
        if genesis_parts:
            return max(genesis_parts, key=len)
        return ""

    @staticmethod
    def _extract_user_response(ep_text: str) -> str:
        """Extract the user's text from a conversation log episode.

        Mirror of :meth:`_extract_genesis_response` for the user side —
        enrichment recalls what the *user* said (the fact they taught),
        not what Genesis replied.
        """
        parts = ep_text.split("|")
        user_parts = []
        for part in parts:
            part = part.strip()
            if part.startswith("Genesis:"):
                continue
            part = _SPEAKER_LABEL_RE.sub("", part, count=1).strip()
            if part and len(part) > 10:
                user_parts.append(part)
        if user_parts:
            return max(user_parts, key=len)
        return ""

    # ─── Reflection fallback ─────────────────────────────────────

    def question_reflection_fallback(
        self, perception: Perception, emotion: EmotionalState
    ) -> Thought:
        """Try reflection, then fall back to honest uncertainty."""
        if perception.topics:
            for topic in perception.topics:
                thought = self._composer.compose_reflection(topic, emotion)
                if thought:
                    return thought

        qtype = perception.question_type
        qtype_label = getattr(qtype, "value", "unknown")
        fallback_thought = Thought(
            content="no answer",
            intent="unknown",
            emotion=emotion.label,
            confidence=0.3,
            topics=perception.topics,
            metadata={"question_type": qtype_label, "honest_fallback": True},
        )
        content = self._language.render(fallback_thought, emotion)

        return Thought(
            content=content,
            intent="inform",
            emotion=emotion.label,
            topics=perception.topics,
            confidence=0.4,
        )

    # ─── Helpers ─────────────────────────────────────────────────

    @staticmethod
    def _map_question_type(qtype: Any) -> str | None:
        """Map a QuestionType to a reasoning question type string."""
        mapping = {
            QuestionType.WHAT: "what_is",
            QuestionType.WHY: "what_causes",
            QuestionType.HOW: "what_enables",
            QuestionType.WHO: "who",
        }
        return mapping.get(qtype)

    def _map_personal_question(self, lower_text: str) -> list[str]:
        """Map a personal question to concept names in the network."""
        concepts: list[str] = []

        if (
            ("my name" in lower_text and ("what" in lower_text or "remember" in lower_text))
            or ("who am i" in lower_text and "name" in lower_text)
            or ("do you remember me" in lower_text and "name" in lower_text)
        ):
            if self._network.get_concept("name"):
                concepts.append("name")

        if "where" in lower_text and ("live" in lower_text or "home" in lower_text):
            if self._network.get_concept("home"):
                concepts.append("home")

        if (
            (
                "what" in lower_text
                and ("i like" in lower_text or "i enjoy" in lower_text or "i love" in lower_text)
            )
            or ("my interests" in lower_text)
            or ("what do i like" in lower_text)
        ):
            if self._network.get_concept("interests"):
                concepts.append("interests")

        if "who is my" in lower_text:
            for relation in (
                "son",
                "daughter",
                "father",
                "mother",
                "brother",
                "sister",
                "husband",
                "wife",
                "partner",
                "friend",
                "dog",
                "cat",
            ):
                concept_name = f"my {relation}"
                if concept_name in lower_text and self._network.get_concept(concept_name):
                    concepts.append(concept_name)

        if ("who" in lower_text and "live with" in lower_text) or (
            "family" in lower_text and ("who" in lower_text or "what" in lower_text)
        ):
            if self._network.get_concept("family"):
                concepts.append("family")

        return concepts
