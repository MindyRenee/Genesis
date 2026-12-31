"""Reasoning bundle — reasoning, decision-making, and theory of mind.

This package bundles Genesis's reasoning subsystems into a coherent
curated surface: the headline engines and knowledge types are
re-exported here for convenience, while helpers and generic names
(``Model``, ``World``, ``status``…) stay reachable only via their
submodules — several consumers path-import deliberately, and
``math_reasoning``/``method_library`` are never re-exported at all.
``__all__`` is the contract for star imports.

Core engines:
    reasoner.py — Reasoner, ReasoningType, ReasoningResult,
        ReasoningStrategy, ReasoningGraph, ReasoningRecord, plus
        ProbabilisticReasoning/BetaDistribution, TemporalReasoning,
        CounterfactualReasoning, and MetaReasoning
    problem_solving.py — ProblemSolver, Problem, Solution,
        SolutionStep, GoalType (means-ends analysis)
    planning.py — Planner, Plan, PlanStep, PlanStatus, PlanStepStatus
    decision.py — DecisionMaker, CandidateAction, ActionType,
        DecisionOutcome, ResourceState
    drift_diffusion.py — DriftDiffusionModel, DecisionResult,
        EvidenceAccumulator (sequential-sampling decisions)
    competence.py — TaskCompetence, TaskSchema, TaskSignature,
        LearnedSkill, TaskContext, EffectPrediction, and friends
        (domain-general task recognition and skill reuse)

Knowledge and evaluation:
    deductive.py — the validity-checking layer: sentential,
        categorical, relational, and bounded first-order deduction
        (parse_fol, first_order, relational_deduce)
    logic.py — formula AST, deduction, satisfiability, syllogisms
    modal.py — possible worlds, counterparts, supervenience,
        recombination, Humean mosaic
    causation.py — StructuralModel, causes, depends
    blending.py — conceptual blending (Space, align, blend)
    induction.py — ExampleInductor, TransformRule, PairStore,
        AbstractLevel, RuleStatus
    hypotheses.py — HypothesisLedger, Hypothesis, HYPOTHESIS_CAP
    critical_thinking.py — CriticalThinker, CriticalAssessment,
        AssessmentRecommendation, EvidenceItem
    belief_revision.py — BeliefRevision, RevisionRecord
    judgment.py — Judge, Judgment, Stance
    foundations.py — Foundations, Audit, audit
    convention.py — ConventionReport, is_convention, ConventionAgent
    analogy.py — Analogizer, AnalogyPair, AnalogyInsight
        (cross-domain structure mapping)
    theory_of_mind.py — TheoryOfMind, UserModel, UserBelief,
        KnowledgeLevel, AttributedModel

Path-imported, not re-exported:
    math_reasoning.py — try_math and the symbolic/computational
        math engine. Imported lazily by prefrontal so the package
        stays cheap to load.
    method_library.py — MethodLibrary/Method, DreamCoder-style
        sleep-mined strategies. Currently dormant (no live caller).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .analogy import Analogizer, AnalogyInsight, AnalogyPair
    from .belief_revision import BeliefRevision, RevisionRecord
    from .blending import Blend, align, blend
    from .blending import Space as MentalSpace
    from .causation import StructuralModel, causes, depends
    from .competence import (
        EffectPrediction,
        GoalCondition,
        LearnedSkill,
        ProcedureStep,
        SkillMatch,
        TaskCompetence,
        TaskContext,
        TaskSchema,
        TaskSignature,
        TransitionCheck,
    )
    from .convention import Agent as ConventionAgent
    from .convention import ConventionReport, is_convention
    from .critical_thinking import (
        AssessmentRecommendation,
        CriticalAssessment,
        CriticalThinker,
        EvidenceItem,
    )
    from .decision import ActionType, CandidateAction, DecisionMaker, DecisionOutcome, ResourceState
    from .deductive import (
        DEFAULT_RELATION_RULES,
        Fact,
        FAll,
        FAnd,
        FAtom,
        FExists,
        FFormula,
        FIff,
        FImpl,
        FNot,
        FOr,
        RelationalClosure,
        RelationRule,
        first_order,
        first_order_verify,
        parse_fol,
        relational_closure,
        relational_deduce,
    )
    from .drift_diffusion import DecisionResult, DriftDiffusionModel, EvidenceAccumulator
    from .foundations import Audit, Foundations, audit
    from .hypotheses import HYPOTHESIS_CAP, Hypothesis, HypothesisLedger
    from .induction import AbstractLevel, ExampleInductor, PairStore, RuleStatus, TransformRule
    from .judgment import Judge, Judgment, Stance
    from .logic import (
        MAX_ATOMS,
        Atom,
        Categorical,
        Deduction,
        Formula,
        Quantifier,
        all_of,
        and_,
        any_of,
        atom,
        consistent,
        contract,
        entails,
        expand,
        explain,
        iff,
        implies,
        models,
        not_,
        or_,
        parse,
        ramsey,
        revise,
        satisfiable,
        syllogism,
        verify,
    )
    from .modal import Individual as ModalIndividual
    from .modal import World as PossibleWorld
    from .modal import (
        conceivable,
        contingent,
        could,
        counterpart_transitive,
        counterparts,
        humean,
        mosaic,
        necessarily,
        pluriverse,
        possibly,
        recombine,
        recombining,
        supervenes,
    )
    from .modal import status as modal_status
    from .planning import Plan, Planner, PlanStatus, PlanStep, PlanStepStatus
    from .problem_solving import (
        GoalType,
        Problem,
        ProblemSolver,
        ProblemStatus,
        Solution,
        SolutionStep,
    )
    from .reasoner import (
        BetaDistribution,
        CounterfactualReasoning,
        MetaReasoning,
        ProbabilisticReasoning,
        Reasoner,
        ReasoningGraph,
        ReasoningRecord,
        ReasoningResult,
        ReasoningStrategy,
        ReasoningType,
        TemporalReasoning,
        TemporalRelation,
        TimeInterval,
    )
    from .theory_of_mind import AttributedModel, KnowledgeLevel, TheoryOfMind, UserBelief, UserModel

# Members load lazily: the worlds sit inside import cycles, so an eager
# import here would deadlock the graph the first time any submodule is
# touched. ``__getattr__`` resolves each exported name to the submodule
# that defines it on first access; the TYPE_CHECKING block above keeps
# the same names visible to static checkers.

# exported name -> (module, attribute defined there)
_EXPORTS: dict[str, tuple[str, str]] = {
    "Analogizer": ("Self_World.Python.frontal_lobe.reasoning.analogy", "Analogizer"),
    "AnalogyInsight": ("Self_World.Python.frontal_lobe.reasoning.analogy", "AnalogyInsight"),
    "AnalogyPair": ("Self_World.Python.frontal_lobe.reasoning.analogy", "AnalogyPair"),
    "BeliefRevision": (
        "Self_World.Python.frontal_lobe.reasoning.belief_revision",
        "BeliefRevision",
    ),
    "RevisionRecord": (
        "Self_World.Python.frontal_lobe.reasoning.belief_revision",
        "RevisionRecord",
    ),
    "Blend": ("Self_World.Python.frontal_lobe.reasoning.blending", "Blend"),
    "align": ("Self_World.Python.frontal_lobe.reasoning.blending", "align"),
    "blend": ("Self_World.Python.frontal_lobe.reasoning.blending", "blend"),
    "MentalSpace": ("Self_World.Python.frontal_lobe.reasoning.blending", "Space"),
    "StructuralModel": ("Self_World.Python.frontal_lobe.reasoning.causation", "StructuralModel"),
    "causes": ("Self_World.Python.frontal_lobe.reasoning.causation", "causes"),
    "depends": ("Self_World.Python.frontal_lobe.reasoning.causation", "depends"),
    "EffectPrediction": ("Self_World.Python.frontal_lobe.reasoning.competence", "EffectPrediction"),
    "GoalCondition": ("Self_World.Python.frontal_lobe.reasoning.competence", "GoalCondition"),
    "LearnedSkill": ("Self_World.Python.frontal_lobe.reasoning.competence", "LearnedSkill"),
    "ProcedureStep": ("Self_World.Python.frontal_lobe.reasoning.competence", "ProcedureStep"),
    "SkillMatch": ("Self_World.Python.frontal_lobe.reasoning.competence", "SkillMatch"),
    "TaskCompetence": ("Self_World.Python.frontal_lobe.reasoning.competence", "TaskCompetence"),
    "TaskContext": ("Self_World.Python.frontal_lobe.reasoning.competence", "TaskContext"),
    "TaskSchema": ("Self_World.Python.frontal_lobe.reasoning.competence", "TaskSchema"),
    "TaskSignature": ("Self_World.Python.frontal_lobe.reasoning.competence", "TaskSignature"),
    "TransitionCheck": ("Self_World.Python.frontal_lobe.reasoning.competence", "TransitionCheck"),
    "ConventionAgent": ("Self_World.Python.frontal_lobe.reasoning.convention", "Agent"),
    "ConventionReport": ("Self_World.Python.frontal_lobe.reasoning.convention", "ConventionReport"),
    "is_convention": ("Self_World.Python.frontal_lobe.reasoning.convention", "is_convention"),
    "AssessmentRecommendation": (
        "Self_World.Python.frontal_lobe.reasoning.critical_thinking",
        "AssessmentRecommendation",
    ),
    "CriticalAssessment": (
        "Self_World.Python.frontal_lobe.reasoning.critical_thinking",
        "CriticalAssessment",
    ),
    "CriticalThinker": (
        "Self_World.Python.frontal_lobe.reasoning.critical_thinking",
        "CriticalThinker",
    ),
    "EvidenceItem": ("Self_World.Python.frontal_lobe.reasoning.critical_thinking", "EvidenceItem"),
    "ActionType": ("Self_World.Python.frontal_lobe.reasoning.decision", "ActionType"),
    "CandidateAction": ("Self_World.Python.frontal_lobe.reasoning.decision", "CandidateAction"),
    "DecisionMaker": ("Self_World.Python.frontal_lobe.reasoning.decision", "DecisionMaker"),
    "DecisionOutcome": ("Self_World.Python.frontal_lobe.reasoning.decision", "DecisionOutcome"),
    "ResourceState": ("Self_World.Python.frontal_lobe.reasoning.decision", "ResourceState"),
    "DEFAULT_RELATION_RULES": (
        "Self_World.Python.frontal_lobe.reasoning.deductive",
        "DEFAULT_RELATION_RULES",
    ),
    "Fact": ("Self_World.Python.frontal_lobe.reasoning.deductive", "Fact"),
    "FAll": ("Self_World.Python.frontal_lobe.reasoning.deductive", "FAll"),
    "FAnd": ("Self_World.Python.frontal_lobe.reasoning.deductive", "FAnd"),
    "FAtom": ("Self_World.Python.frontal_lobe.reasoning.deductive", "FAtom"),
    "FExists": ("Self_World.Python.frontal_lobe.reasoning.deductive", "FExists"),
    "FFormula": ("Self_World.Python.frontal_lobe.reasoning.deductive", "FFormula"),
    "FIff": ("Self_World.Python.frontal_lobe.reasoning.deductive", "FIff"),
    "FImpl": ("Self_World.Python.frontal_lobe.reasoning.deductive", "FImpl"),
    "FNot": ("Self_World.Python.frontal_lobe.reasoning.deductive", "FNot"),
    "FOr": ("Self_World.Python.frontal_lobe.reasoning.deductive", "FOr"),
    "RelationalClosure": (
        "Self_World.Python.frontal_lobe.reasoning.deductive",
        "RelationalClosure",
    ),
    "RelationRule": ("Self_World.Python.frontal_lobe.reasoning.deductive", "RelationRule"),
    "first_order": ("Self_World.Python.frontal_lobe.reasoning.deductive", "first_order"),
    "first_order_verify": (
        "Self_World.Python.frontal_lobe.reasoning.deductive",
        "first_order_verify",
    ),
    "parse_fol": ("Self_World.Python.frontal_lobe.reasoning.deductive", "parse_fol"),
    "relational_closure": (
        "Self_World.Python.frontal_lobe.reasoning.deductive",
        "relational_closure",
    ),
    "relational_deduce": (
        "Self_World.Python.frontal_lobe.reasoning.deductive",
        "relational_deduce",
    ),
    "DecisionResult": (
        "Self_World.Python.frontal_lobe.reasoning.drift_diffusion",
        "DecisionResult",
    ),
    "DriftDiffusionModel": (
        "Self_World.Python.frontal_lobe.reasoning.drift_diffusion",
        "DriftDiffusionModel",
    ),
    "EvidenceAccumulator": (
        "Self_World.Python.frontal_lobe.reasoning.drift_diffusion",
        "EvidenceAccumulator",
    ),
    "Audit": ("Self_World.Python.frontal_lobe.reasoning.foundations", "Audit"),
    "Foundations": ("Self_World.Python.frontal_lobe.reasoning.foundations", "Foundations"),
    "audit": ("Self_World.Python.frontal_lobe.reasoning.foundations", "audit"),
    "HYPOTHESIS_CAP": ("Self_World.Python.frontal_lobe.reasoning.hypotheses", "HYPOTHESIS_CAP"),
    "Hypothesis": ("Self_World.Python.frontal_lobe.reasoning.hypotheses", "Hypothesis"),
    "HypothesisLedger": ("Self_World.Python.frontal_lobe.reasoning.hypotheses", "HypothesisLedger"),
    "AbstractLevel": ("Self_World.Python.frontal_lobe.reasoning.induction", "AbstractLevel"),
    "ExampleInductor": ("Self_World.Python.frontal_lobe.reasoning.induction", "ExampleInductor"),
    "PairStore": ("Self_World.Python.frontal_lobe.reasoning.induction", "PairStore"),
    "RuleStatus": ("Self_World.Python.frontal_lobe.reasoning.induction", "RuleStatus"),
    "TransformRule": ("Self_World.Python.frontal_lobe.reasoning.induction", "TransformRule"),
    "Judge": ("Self_World.Python.frontal_lobe.reasoning.judgment", "Judge"),
    "Judgment": ("Self_World.Python.frontal_lobe.reasoning.judgment", "Judgment"),
    "Stance": ("Self_World.Python.frontal_lobe.reasoning.judgment", "Stance"),
    "MAX_ATOMS": ("Self_World.Python.frontal_lobe.reasoning.logic", "MAX_ATOMS"),
    "Atom": ("Self_World.Python.frontal_lobe.reasoning.logic", "Atom"),
    "Categorical": ("Self_World.Python.frontal_lobe.reasoning.logic", "Categorical"),
    "Deduction": ("Self_World.Python.frontal_lobe.reasoning.logic", "Deduction"),
    "Formula": ("Self_World.Python.frontal_lobe.reasoning.logic", "Formula"),
    "Quantifier": ("Self_World.Python.frontal_lobe.reasoning.logic", "Quantifier"),
    "all_of": ("Self_World.Python.frontal_lobe.reasoning.logic", "all_of"),
    "and_": ("Self_World.Python.frontal_lobe.reasoning.logic", "and_"),
    "any_of": ("Self_World.Python.frontal_lobe.reasoning.logic", "any_of"),
    "atom": ("Self_World.Python.frontal_lobe.reasoning.logic", "atom"),
    "consistent": ("Self_World.Python.frontal_lobe.reasoning.logic", "consistent"),
    "contract": ("Self_World.Python.frontal_lobe.reasoning.logic", "contract"),
    "entails": ("Self_World.Python.frontal_lobe.reasoning.logic", "entails"),
    "expand": ("Self_World.Python.frontal_lobe.reasoning.logic", "expand"),
    "explain": ("Self_World.Python.frontal_lobe.reasoning.logic", "explain"),
    "iff": ("Self_World.Python.frontal_lobe.reasoning.logic", "iff"),
    "implies": ("Self_World.Python.frontal_lobe.reasoning.logic", "implies"),
    "models": ("Self_World.Python.frontal_lobe.reasoning.logic", "models"),
    "not_": ("Self_World.Python.frontal_lobe.reasoning.logic", "not_"),
    "or_": ("Self_World.Python.frontal_lobe.reasoning.logic", "or_"),
    "parse": ("Self_World.Python.frontal_lobe.reasoning.logic", "parse"),
    "ramsey": ("Self_World.Python.frontal_lobe.reasoning.logic", "ramsey"),
    "revise": ("Self_World.Python.frontal_lobe.reasoning.logic", "revise"),
    "satisfiable": ("Self_World.Python.frontal_lobe.reasoning.logic", "satisfiable"),
    "syllogism": ("Self_World.Python.frontal_lobe.reasoning.logic", "syllogism"),
    "verify": ("Self_World.Python.frontal_lobe.reasoning.logic", "verify"),
    "ModalIndividual": ("Self_World.Python.frontal_lobe.reasoning.modal", "Individual"),
    "PossibleWorld": ("Self_World.Python.frontal_lobe.reasoning.modal", "World"),
    "conceivable": ("Self_World.Python.frontal_lobe.reasoning.modal", "conceivable"),
    "contingent": ("Self_World.Python.frontal_lobe.reasoning.modal", "contingent"),
    "could": ("Self_World.Python.frontal_lobe.reasoning.modal", "could"),
    "counterpart_transitive": (
        "Self_World.Python.frontal_lobe.reasoning.modal",
        "counterpart_transitive",
    ),
    "counterparts": ("Self_World.Python.frontal_lobe.reasoning.modal", "counterparts"),
    "humean": ("Self_World.Python.frontal_lobe.reasoning.modal", "humean"),
    "mosaic": ("Self_World.Python.frontal_lobe.reasoning.modal", "mosaic"),
    "necessarily": ("Self_World.Python.frontal_lobe.reasoning.modal", "necessarily"),
    "pluriverse": ("Self_World.Python.frontal_lobe.reasoning.modal", "pluriverse"),
    "possibly": ("Self_World.Python.frontal_lobe.reasoning.modal", "possibly"),
    "recombine": ("Self_World.Python.frontal_lobe.reasoning.modal", "recombine"),
    "recombining": ("Self_World.Python.frontal_lobe.reasoning.modal", "recombining"),
    "supervenes": ("Self_World.Python.frontal_lobe.reasoning.modal", "supervenes"),
    "modal_status": ("Self_World.Python.frontal_lobe.reasoning.modal", "status"),
    "Plan": ("Self_World.Python.frontal_lobe.reasoning.planning", "Plan"),
    "Planner": ("Self_World.Python.frontal_lobe.reasoning.planning", "Planner"),
    "PlanStatus": ("Self_World.Python.frontal_lobe.reasoning.planning", "PlanStatus"),
    "PlanStep": ("Self_World.Python.frontal_lobe.reasoning.planning", "PlanStep"),
    "PlanStepStatus": ("Self_World.Python.frontal_lobe.reasoning.planning", "PlanStepStatus"),
    "GoalType": ("Self_World.Python.frontal_lobe.reasoning.problem_solving", "GoalType"),
    "Problem": ("Self_World.Python.frontal_lobe.reasoning.problem_solving", "Problem"),
    "ProblemSolver": ("Self_World.Python.frontal_lobe.reasoning.problem_solving", "ProblemSolver"),
    "ProblemStatus": ("Self_World.Python.frontal_lobe.reasoning.problem_solving", "ProblemStatus"),
    "Solution": ("Self_World.Python.frontal_lobe.reasoning.problem_solving", "Solution"),
    "SolutionStep": ("Self_World.Python.frontal_lobe.reasoning.problem_solving", "SolutionStep"),
    "BetaDistribution": ("Self_World.Python.frontal_lobe.reasoning.reasoner", "BetaDistribution"),
    "CounterfactualReasoning": (
        "Self_World.Python.frontal_lobe.reasoning.reasoner",
        "CounterfactualReasoning",
    ),
    "MetaReasoning": ("Self_World.Python.frontal_lobe.reasoning.reasoner", "MetaReasoning"),
    "ProbabilisticReasoning": (
        "Self_World.Python.frontal_lobe.reasoning.reasoner",
        "ProbabilisticReasoning",
    ),
    "Reasoner": ("Self_World.Python.frontal_lobe.reasoning.reasoner", "Reasoner"),
    "ReasoningGraph": ("Self_World.Python.frontal_lobe.reasoning.reasoner", "ReasoningGraph"),
    "ReasoningRecord": ("Self_World.Python.frontal_lobe.reasoning.reasoner", "ReasoningRecord"),
    "ReasoningResult": ("Self_World.Python.frontal_lobe.reasoning.reasoner", "ReasoningResult"),
    "ReasoningStrategy": ("Self_World.Python.frontal_lobe.reasoning.reasoner", "ReasoningStrategy"),
    "ReasoningType": ("Self_World.Python.frontal_lobe.reasoning.reasoner", "ReasoningType"),
    "TemporalReasoning": ("Self_World.Python.frontal_lobe.reasoning.reasoner", "TemporalReasoning"),
    "TemporalRelation": ("Self_World.Python.frontal_lobe.reasoning.reasoner", "TemporalRelation"),
    "TimeInterval": ("Self_World.Python.frontal_lobe.reasoning.reasoner", "TimeInterval"),
    "AttributedModel": (
        "Self_World.Python.frontal_lobe.reasoning.theory_of_mind",
        "AttributedModel",
    ),
    "KnowledgeLevel": ("Self_World.Python.frontal_lobe.reasoning.theory_of_mind", "KnowledgeLevel"),
    "TheoryOfMind": ("Self_World.Python.frontal_lobe.reasoning.theory_of_mind", "TheoryOfMind"),
    "UserBelief": ("Self_World.Python.frontal_lobe.reasoning.theory_of_mind", "UserBelief"),
    "UserModel": ("Self_World.Python.frontal_lobe.reasoning.theory_of_mind", "UserModel"),
}


def __getattr__(name: str) -> Any:  # noqa: V103 — PEP 562 lazy-import hook
    """Resolve an exported name or ``pkg.module`` on first access."""
    if name in _EXPORTS:
        module_name, attr = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attr)
        globals()[name] = value
        return value
    try:
        module = importlib.import_module(f"{__name__}.{name}")
    except ModuleNotFoundError as error:
        if error.name != f"{__name__}.{name}":
            raise
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
    globals()[name] = module
    return module


def __dir__() -> list[str]:
    """Expose the lazy members to ``dir()`` without importing them."""
    return sorted(set(globals()) | set(__all__) | set(_EXPORTS))


__all__ = [
    "DEFAULT_RELATION_RULES",
    "HYPOTHESIS_CAP",
    "MAX_ATOMS",
    "AbstractLevel",
    "ActionType",
    "Analogizer",
    "AnalogyInsight",
    "AnalogyPair",
    "AssessmentRecommendation",
    "Atom",
    "AttributedModel",
    "Audit",
    "BeliefRevision",
    "BetaDistribution",
    "Blend",
    "CandidateAction",
    "Categorical",
    "ConventionAgent",
    "ConventionReport",
    "CounterfactualReasoning",
    "CriticalAssessment",
    "CriticalThinker",
    "DecisionMaker",
    "DecisionOutcome",
    "DecisionResult",
    "Deduction",
    "DriftDiffusionModel",
    "EffectPrediction",
    "EvidenceAccumulator",
    "EvidenceItem",
    "ExampleInductor",
    "FAll",
    "FAnd",
    "FAtom",
    "FExists",
    "FFormula",
    "FIff",
    "FImpl",
    "FNot",
    "FOr",
    "Fact",
    "Formula",
    "Foundations",
    "GoalCondition",
    "GoalType",
    "Hypothesis",
    "HypothesisLedger",
    "Judge",
    "Judgment",
    "KnowledgeLevel",
    "LearnedSkill",
    "MentalSpace",
    "MetaReasoning",
    "ModalIndividual",
    "PairStore",
    "Plan",
    "PlanStatus",
    "PlanStep",
    "PlanStepStatus",
    "Planner",
    "PossibleWorld",
    "ProbabilisticReasoning",
    "Problem",
    "ProblemSolver",
    "ProblemStatus",
    "ProcedureStep",
    "Quantifier",
    "Reasoner",
    "ReasoningGraph",
    "ReasoningRecord",
    "ReasoningResult",
    "ReasoningStrategy",
    "ReasoningType",
    "RelationRule",
    "RelationalClosure",
    "ResourceState",
    "RevisionRecord",
    "RuleStatus",
    "SkillMatch",
    "Solution",
    "SolutionStep",
    "Stance",
    "StructuralModel",
    "TaskCompetence",
    "TaskContext",
    "TaskSchema",
    "TaskSignature",
    "TemporalReasoning",
    "TemporalRelation",
    "TheoryOfMind",
    "TimeInterval",
    "TransformRule",
    "TransitionCheck",
    "UserBelief",
    "UserModel",
    "align",
    "all_of",
    "and_",
    "any_of",
    "atom",
    "audit",
    "blend",
    "causes",
    "conceivable",
    "consistent",
    "contingent",
    "contract",
    "could",
    "counterpart_transitive",
    "counterparts",
    "depends",
    "entails",
    "expand",
    "explain",
    "first_order",
    "first_order_verify",
    "humean",
    "iff",
    "implies",
    "is_convention",
    "modal_status",
    "models",
    "mosaic",
    "necessarily",
    "not_",
    "or_",
    "parse",
    "parse_fol",
    "pluriverse",
    "possibly",
    "ramsey",
    "recombine",
    "recombining",
    "relational_closure",
    "relational_deduce",
    "revise",
    "satisfiable",
    "supervenes",
    "syllogism",
    "verify",
]
