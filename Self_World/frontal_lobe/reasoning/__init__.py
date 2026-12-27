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

from .analogy import (
    Analogizer,
    AnalogyInsight,
    AnalogyPair,
)
from .belief_revision import (
    BeliefRevision,
    RevisionRecord,
)
from .blending import (
    Blend,
    align,
    blend,
)
from .blending import (
    Space as MentalSpace,
)
from .causation import (
    StructuralModel,
    causes,
    depends,
)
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
from .convention import (
    Agent as ConventionAgent,
)
from .convention import (
    ConventionReport,
    is_convention,
)
from .critical_thinking import (
    AssessmentRecommendation,
    CriticalAssessment,
    CriticalThinker,
    EvidenceItem,
)
from .decision import (
    ActionType,
    CandidateAction,
    DecisionMaker,
    DecisionOutcome,
    ResourceState,
)
from .deductive import (
    DEFAULT_RELATION_RULES,
    FAll,
    FAnd,
    FAtom,
    FExists,
    FIff,
    FFormula,
    FImpl,
    FNot,
    FOr,
    Fact,
    RelationRule,
    RelationalClosure,
    first_order,
    first_order_verify,
    parse_fol,
    relational_closure,
    relational_deduce,
)
from .drift_diffusion import (
    DecisionResult,
    DriftDiffusionModel,
    EvidenceAccumulator,
)
from .foundations import (
    Audit,
    Foundations,
    audit,
)
from .hypotheses import (
    HYPOTHESIS_CAP,
    Hypothesis,
    HypothesisLedger,
)
from .induction import (
    AbstractLevel,
    ExampleInductor,
    PairStore,
    RuleStatus,
    TransformRule,
)
from .judgment import (
    Judge,
    Judgment,
    Stance,
)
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
from .modal import (
    Individual as ModalIndividual,
)
from .modal import (
    World as PossibleWorld,
)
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
from .modal import (
    status as modal_status,
)
from .planning import (
    Plan,
    Planner,
    PlanStatus,
    PlanStep,
    PlanStepStatus,
)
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
from .theory_of_mind import (
    AttributedModel,
    KnowledgeLevel,
    TheoryOfMind,
    UserBelief,
    UserModel,
)

__all__ = [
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
    "DEFAULT_RELATION_RULES",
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
