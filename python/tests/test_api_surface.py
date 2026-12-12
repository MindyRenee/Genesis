"""Named API surface — pins for public query/metadata with no internal
consumer. These exist to be read by introspection, tooling, and the
organism's own descriptive surface; the pin keeps them honest."""

from __future__ import annotations

import numpy as np
import pytest
from temporal_lobe.presence import PresenceKind
from worlds.world import OuterWorld

# ─── Chemical spec metadata ─────────────────────────────────────────

_SPEC_CLASSES = [
    "brainstem.norepinephrine.Norepinephrine",
    "brainstem.epinephrine.Epinephrine",
    "brainstem.serotonin.Serotonin",
    "basal_ganglia.dopamine.Dopamine",
    "basal_ganglia.gaba.GABA",
    "basal_forebrain.acetylcholine.Acetylcholine",
    "basal_forebrain.adenosine.Adenosine",
    "cerebellum.endocannabinoid.Endocannabinoid",
    "frontal_lobe.glutamate.Glutamate",
    "hypothalamus.cortisol.Cortisol",
    "hypothalamus.crh.CRH",
    "hypothalamus.histamine.Histamine",
    "hypothalamus.melatonin.Melatonin",
    "hypothalamus.orexin.Orexin",
    "hypothalamus.oxytocin.Oxytocin",
    "hypothalamus.vasopressin.Vasopressin",
    "limbic_system.endorphin.Endorphin",
    "temporal_lobe.bdnf.BDNF",
]


def _load(path: str):
    module_name, class_name = path.rsplit(".", 1)
    module = __import__(module_name, fromlist=[class_name])
    return getattr(module, class_name)


@pytest.mark.parametrize("spec_path", _SPEC_CLASSES)
def test_chemical_spec_metadata_is_readable(spec_path):
    """Every chemical spec carries its descriptive metadata — the
    receptors it signals through and its circadian rule — as named
    fields a spec reader can consume."""
    spec = _load(spec_path)()
    assert isinstance(spec.receptors, tuple) and spec.receptors
    assert all(isinstance(r, str) and r for r in spec.receptors)
    assert isinstance(spec.circadian_modifier, str) and spec.circadian_modifier


# ─── IPC capability surface ──────────────────────────────────────────


def test_delete_episode_is_the_terminal_tier():
    """The IPC client exposes real forgetting; the mind measures, never executes.

    ``delete_episode`` mirrors the daemon's DELETE_EPISODE command —
    the terminal tier of the retention ladder (archived is still
    there, deleted is not). The retention model renders verdicts in
    the sleep census but never carries them out ("memories are never
    deleted" — forgetting is loss of retrievability, not destruction
    of the trace), so the method has no internal consumer by design.
    The pin keeps the capability honest: wired to the daemon, absent
    from the mind's own hand.
    """
    from genesis_client.client import GenesisClient
    from genesis_client.protocol import DELETE_EPISODE

    assert DELETE_EPISODE == 61
    assert callable(GenesisClient.delete_episode)


def test_action_feedback_convenience_loop():
    """The feedback learner's one-call execution loop is public capability.

    The regulator drives begin/observe itself — its body attempts are
    observed in batched reads, not per call — so ``run_action`` (begin
    → execute → observe → bounded revision in one call) has no internal
    consumer today. It is the shape any future executor adopts; the pin
    keeps the loop's signature honest against the learner it wraps.
    """
    import inspect

    from basal_ganglia.action_feedback import ActionFeedback

    sig = inspect.signature(ActionFeedback.run_action)
    assert list(sig.parameters) == [
        "self",
        "action",
        "execute",
        "observe",
        "expected",
        "alternatives",
        "max_attempts",
    ]


# ─── Induction organs ────────────────────────────────────────────────


def test_prefrontal_induction_organs_are_constructed():
    """The mind's rule-induction organs exist and hold their documented state.

    ``spatial_reasoner`` (grid-transform induction over ARC tasks) and
    ``dlpfc`` (Bayesian DNF rule induction over labeled examples) are
    constructed by the prefrontal as its persistent induction organs.
    The ARC-1 path claims them: ``mind.py`` registers all three organs
    (plus ``example_inductor``) through
    ``parietal_lobe.arc_solver.claim_arc1_organs``, and the ``arc``
    tool's ``solve``/``rules``/``check`` actions run through the
    claimed instances — learned rules and exemplar pairs accumulate
    across every task she attempts. The pin keeps the organs
    honest: present, empty, and carrying the documented API surface
    (``learned_rules`` / ``best_rule``) for the caller that claims
    them.
    """
    from frontal_lobe.dlpfc import DorsolateralPFC
    from parietal_lobe.spatial import SpatialReasoner

    reasoner = SpatialReasoner()
    assert reasoner.learned_rules == ()
    dlpfc = DorsolateralPFC()
    assert dlpfc.best_rule() is None
    assert not dlpfc.has_examples


def test_example_inductor_frame_api():
    """The demonstration-induction organ's frame/probe API is wired-ready.

    ``ExampleInductor`` (the frontal reasoning family's exemplar
    inducer) carries the hooks its visual-hierarchy owner installs:
    ``set_glyph_probe`` (the visual-identity lookup, also stamped onto
    a standing substitution rule) and ``begin_frame`` (the
    demonstration epoch that makes evidence freshness measurable).
    ``last_replaced`` records which antecedent a fresh observation
    replaced. Its consumer is the same unclaimed ARC-1 path; the pin
    keeps the hooks honest until that caller arrives.
    """
    from frontal_lobe.reasoning.induction import AbstractLevel, ExampleInductor

    inductor = ExampleInductor()
    assert inductor.glyph_probe is None
    assert inductor.last_replaced is None
    inductor.set_glyph_probe(None)  # installing None is a legal no-op
    inductor.begin_frame()
    assert inductor._gen >= 1
    # The DIMENSION level is the reserved conditional-map tier.
    assert AbstractLevel.DIMENSION.value == 2


# ─── Reasoning capability surface ────────────────────────────────────


def test_competence_checkpoint_round_trip(tmp_path):
    """The competence ledger's crash-recovery checkpoint is public capability.

    The main state save serializes the ledger on shutdown/sleep; the
    checkpoint is the *episode-boundary* safety net — a crash mid-run
    would otherwise take every operator and skill the episode just
    earned. Its consumer is the ARC-1 episode loop (built but
    unclaimed); the pin keeps the pair honest: save writes, restore
    adopts only a strictly-newer file.
    """
    from frontal_lobe.reasoning.competence import TaskCompetence

    ledger = TaskCompetence()
    ledger.transition_count = 3
    path = tmp_path / "competence.checkpoint.json"
    assert ledger.save_checkpoint(path) is True
    assert path.exists()
    # An equal file is refused — adopting it would erase live learning.
    assert ledger.restore_checkpoint(path) == "none"
    fresh = TaskCompetence()
    assert fresh.restore_checkpoint(path) == "loaded"
    assert fresh.transition_count == ledger.transition_count


def test_method_library_recognition_model_api():
    """The method library's wake-side recognition model is public capability.

    ``suggest`` (best live method for a problem) and ``observe_use``
    (replay outcome → reliability) are the recognition model's two
    faces — the sleep side (``consolidate``) mines solutions, the
    wake side proposes replays and learns from their verdicts. Its
    consumer is the solver's replay path, not yet wired; the pin
    keeps the API honest.
    """
    import inspect

    from frontal_lobe.reasoning.method_library import MethodLibrary

    assert callable(MethodLibrary.suggest)
    assert callable(MethodLibrary.observe_use)
    params = list(inspect.signature(MethodLibrary.observe_use).parameters)
    assert params == ["self", "method_id", "verified"]


def test_blending_public_api():
    """Conceptual blending is exported capability awaiting its consumer.

    ``Space`` (a mental space), ``align`` (cross-space identity
    mapping), and ``blend`` (selective projection + emergence) are
    the creativity operation's primitives — Fauconnier & Turner's
    conceptual blending, the same family as analogy's structure
    mapping but composing rather than comparing. No consumer today;
    the pin keeps the primitives honest.
    """
    from frontal_lobe.reasoning import MentalSpace as Space
    from frontal_lobe.reasoning import align, blend

    a = Space(name="a", elements={"sun": frozenset({"hot", "bright"})})
    b = Space(name="b", elements={"mirror": frozenset({"bright", "reflective"})})
    # The space's own relation query — what a relation reaches from an
    # element — is the lookup the blend's alignment uses.
    assert "mirror" in b.elements_relating("reflects", "mirror") or (
        b.elements_relating("reflects", "mirror") == frozenset()
    )
    mapping = align(a, b)
    assert isinstance(mapping, dict)
    blended = blend(a, b)
    assert blended.elements is not None


def test_global_workspace_responder_api():
    """The workspace's speech-answering arm is wired-ready capability.

    ``register_responder`` (a region that can answer heard speech) and
    ``respond_to`` (ask regions for a reply to an ignited item) are
    the workspace's dialogue path. Nothing broadcasts ``kind="heard"``
    today — the conversation pipeline answers speech directly — so
    the arm is dormant end-to-end. The pin keeps the contract honest:
    responders answer only heard items, and the first non-empty reply
    wins.
    """
    from frontal_lobe.global_workspace import GlobalWorkspace, WorkspaceItem

    gw = GlobalWorkspace()
    replies: list[str] = []

    def responder(item: WorkspaceItem) -> str | None:
        replies.append(item.content)
        return f"echo:{item.content}"

    gw.register_responder(responder)
    item = WorkspaceItem(content="hello", source="test", activation=1.0, metadata={"kind": "heard"})
    assert gw.respond_to(item) == "echo:hello"
    # Non-heard broadcasts are not prompts.
    silent = WorkspaceItem(
        content="thought", source="test", activation=1.0, metadata={"kind": "thought"}
    )
    assert gw.respond_to(silent) is None


# ─── World presence queries ─────────────────────────────────────────


def test_presence_queries():
    """presence/presences/present_presences expose the social world."""
    world = OuterWorld()
    assert world.presence("user") is None
    assert world.presences() == []
    assert world.present_presences() == []

    world.mark_presence("user", PresenceKind.USER)
    p = world.presence("user")
    assert p is not None and p.kind == PresenceKind.USER
    assert [q.presence_id for q in world.presences()] == ["user"]
    assert [q.presence_id for q in world.present_presences()] == ["user"]


# ─── Conversation sleep state ───────────────────────────────────────


def test_is_user_sleeping_reads_both_flags():
    """is_user_sleeping is True only when asleep AND user-initiated."""
    from types import SimpleNamespace

    from worlds.conversation import ConversationMixin

    read = ConversationMixin.is_user_sleeping.fget
    stub = SimpleNamespace(_is_sleeping=True, _user_initiated_sleep=True)
    assert read(stub) is True
    stub._user_initiated_sleep = False
    assert read(stub) is False
    stub._is_sleeping = False
    stub._user_initiated_sleep = True
    assert read(stub) is False


# ─── Embedding similarity ───────────────────────────────────────────


def test_cosine_similarity():
    """cosine_similarity is the embedding store's geometry primitive."""
    from temporal_lobe.concepts.embeddings import EmbeddingStore

    a = np.array([1.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    assert EmbeddingStore.cosine_similarity(None, a, b) == pytest.approx(1.0)
    assert EmbeddingStore.cosine_similarity(None, a, c) == pytest.approx(0.0)
    assert EmbeddingStore.cosine_similarity(None, a, np.zeros(3)) == 0.0


# ─── Parietal math facade ────────────────────────────────────────────


def test_parietal_math_facade_exposes_domain_faculties():
    """ParietalMath is the public facade over every domain faculty.

    The cognitive router dispatches through these methods; the two
    without a natural-language route (numeric quadrature, permutation
    composition) remain part of the same public surface.
    """
    from parietal_lobe.math import ParietalMath

    faculty = ParietalMath()
    # Simpson quadrature of x^2 on [0, 1] is 1/3.
    quad = faculty.numeric_integral("x**2", 0.0, 1.0)
    assert quad.ok
    composed = faculty.permutation_compose("(1 2 3)", "(1 2)")
    assert composed.ok


# ─── Situation model event-index queries ─────────────────────────────


def test_situation_model_event_index_queries():
    """The event-indexed query API answers from the discourse log."""
    from parietal_lobe.situation_model import SituationModel

    model = SituationModel()
    # Empty model: every index query degrades to empty/None, never raises.
    assert model.events_involving("nobody") == []
    assert model.recent_relations() == []
    assert model.open_requests() == []
    assert model.current_episode == 0
    assert model.episode_count == 0
    assert model.consume_episode_shift() is False
    assert model.describe() == "Situation model: nothing in mind."


# ─── Self-improvement proposal taxonomy ──────────────────────────────


def test_proposal_category_taxonomy_round_trips():
    """Every ProposalCategory member serializes and restores.

    The category is persisted in proposal state (``to_dict`` writes
    ``category.value``, ``from_dict`` rebuilds via ``ProposalCategory``),
    so the full documented taxonomy — bugfix, optimization, safety,
    refactor, feature, research — is a public contract even though the
    generators currently emit only bugfix/refactor.
    """
    from self.improvement import ProposalCategory

    assert {c.value for c in ProposalCategory} == {
        "bugfix",
        "optimization",
        "safety",
        "refactor",
        "feature",
        "research",
    }
    # Name every member — the taxonomy is the contract, member by member.
    assert ProposalCategory.BUGFIX.value == "bugfix"
    assert ProposalCategory.OPTIMIZATION.value == "optimization"
    assert ProposalCategory.SAFETY.value == "safety"
    assert ProposalCategory.REFACTOR.value == "refactor"
    assert ProposalCategory.FEATURE.value == "feature"
    assert ProposalCategory.RESEARCH.value == "research"
    for category in ProposalCategory:
        assert ProposalCategory(category.value) is category


# ─── Brain-wave oscillator readouts ──────────────────────────────────


def test_wave_signal_of_reads_phasor_projection():
    """``wave_signal_of`` is the signal counterpart of ``wave_phase_of``.

    Both are measured views of the same quadrature state: phase is
    ``arg z``, signal is ``Re(z)`` — the band's live waveform value.
    """
    from thalamus.brain_waves import BrainWave, reset_oscillator, wave_phase_of, wave_signal_of

    reset_oscillator()
    signal = wave_signal_of(BrainWave.GAMMA)
    phase = wave_phase_of(BrainWave.GAMMA)
    assert isinstance(signal, float)
    assert 0.0 <= phase < 6.3


# ─── Occipital capability surface ────────────────────────────────────


def test_v1_stats_and_reset_interactions():
    """``V1Model.stats()`` exposes the diagnostic census (frames,
    patches, dictionary geometry, detector usage) and
    ``reset_interactions`` restores the co-circular prior."""
    from occipital_lobe.v1 import V1Model

    model = V1Model(seed=1, orientations=4, scales=2, phases=2)
    frame = np.random.default_rng(0).integers(0, 255, (24, 24, 3), dtype=np.uint8)
    model.process(frame, learn=True)
    stats = model.stats()
    assert stats["frames_seen"] == 1
    assert stats["feature_dims"] == (8, 8)
    assert stats["dictionary_features"] == 4 * 2 * 2
    assert "top_detectors" in stats
    model.reset_interactions()
    assert model.patches_seen == 0


def test_visual_pathway_process_frame_and_stats():
    """``VisualPathway.process_frame`` runs the nerve→LGN→V1(M/P)
    chain and ``stats()`` exposes per-stage throughput."""
    from occipital_lobe.v1 import V1Model
    from occipital_lobe.visual_pathway import VisualPathway

    pathway = VisualPathway(v1=V1Model(seed=1, orientations=4, scales=2, phases=2))
    frame = np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    out = pathway.process_frame(frame)
    assert out.frame_counter == 1
    assert out.dorsal_field is not None
    assert out.ventral_field is not None

    class _StubNerve:
        def latest(self, copy: bool = True):
            return frame

    out2 = pathway.process_from_nerve(_StubNerve())
    assert out2.frame_counter == 2
    assert out2.lgn is not None

    stats = pathway.stats()
    assert stats["frames_processed"] == 2
    assert stats["lgn"]["frames_relayed"] == 2


def test_visual_cortex_pretrain_smoke(monkeypatch):
    """``VisualCortex.pretrain`` runs unsupervised passes over frames."""
    from occipital_lobe.v1 import V1Model
    from occipital_lobe.visual_cortex import VisualCortex

    cortex = VisualCortex(V1Model(seed=1, orientations=4, scales=2, phases=2))
    monkeypatch.setattr(cortex, "_save_all", lambda: None)
    frame = np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    cortex.pretrain([frame], n_iters=1)


def test_ambient_listener_recent_utterances():
    """``recent_utterances`` is the listener's debugging read of its
    transcription log."""
    from occipital_lobe.perception.ambient import AmbientListener

    listener = AmbientListener(callback=lambda t: None)
    assert listener.recent_utterances() == []


# ─── Parietal math primitives ────────────────────────────────────────


def test_math_library_primitives():
    """The numeric primitives under the text-level facade stay live:
    permutation orbits, small-group tables, multiset arrangements,
    contour winding, inference rules, and real-analysis solvers."""
    from parietal_lobe.math.abstract_algebra import orbit_of
    from parietal_lobe.math.axioms import cyclic_table, klein_table
    from parietal_lobe.math.combinatorics import multinomial
    from parietal_lobe.math.complex_analysis import winding_number
    from parietal_lobe.math.proof import modus_ponens, modus_tollens
    from parietal_lobe.math.real_analysis import bisection, riemann_sum, verify_limit
    from parietal_lobe.math.topology import closure, interior

    # orbit_of — the point's journey under a permutation.
    assert orbit_of([1, 2, 0], 0) == [0, 1, 2]
    assert orbit_of([1], 5) is None

    # Group tables — Z_4 addition and Klein's four-group.
    assert cyclic_table(4)[1][2] == 3
    assert klein_table()[1][1] == 0

    # multinomial — arrangements of a multiset.
    assert multinomial([2, 1]) == 3

    # winding_number — a unit circle wraps the origin once.
    path = [complex(np.cos(t), np.sin(t)) for t in np.linspace(0, 2 * np.pi, 64)]
    assert winding_number(path) == 1

    # Inference rules over Prop tuples.
    imp = ("imp", "P", "Q")
    assert modus_ponens(imp, "P") == "Q"
    assert modus_tollens(imp, ("not", "Q")) == ("not", "P")
    assert modus_ponens(imp, "R") is None

    # verify_limit — the epsilon-delta game answered by halving.
    ok = verify_limit(lambda x: x * x, 2.0, 4.0, 0.01)
    assert ok.ok and ok.data["delta"] > 0

    # bisection — a root inside a sign change.
    assert abs(bisection(lambda x: x - 1.5, 0.0, 3.0) - 1.5) < 1e-9

    # riemann_sum — area under x² on [0,1] ≈ 1/3.
    assert abs(riemann_sum(lambda x: x * x, 0.0, 1.0, n=1000) - 1 / 3) < 0.01

    # Finite topology — closure/interior over an open-set family.
    opens = [frozenset(), frozenset({0, 1}), frozenset(range(3))]
    assert closure(3, opens, frozenset({2})) == frozenset({2})
    assert interior(3, opens, frozenset({0, 1})) == frozenset({0, 1})


def test_abstract_reasoner_schema_surface():
    """``AbstractReasoner`` produces relational schemas: ``is_abstract``
    marks open-variable atoms, ``relational_complexity`` bounds the
    Halford level, and ``find_isomorphs`` matches structure only."""
    from parietal_lobe.abstract_reasoning import AbstractReasoner, SchemaAtom
    from temporal_lobe.concepts import ConceptNetwork, RelationType

    network = ConceptNetwork()
    for name in ("fire", "smoke", "engine", "exhaust"):
        network.add_concept(name)
    network.add_edge("fire", "smoke", RelationType.CAUSES)
    network.add_edge("smoke", "engine", RelationType.RELATED_TO)
    network.add_edge("engine", "exhaust", RelationType.LEADS_TO)

    reasoner = AbstractReasoner(network)
    schema = reasoner.skeleton("fire")
    assert schema is not None and schema.atoms
    # Every schema atom is abstract — the anchor or an open variable.
    assert all(a.is_abstract for a in schema.atoms)
    concrete = SchemaAtom("fire", RelationType.CAUSES, "smoke")
    assert not concrete.is_abstract

    level, saturated = reasoner.relational_complexity("fire")
    assert level.value >= 1 and isinstance(saturated, bool)

    isomorphs = reasoner.find_isomorphs(schema)
    assert isinstance(isomorphs, list)


def test_binary_language_role_taxonomy_and_capacity():
    """``Role`` is the compositional-frame taxonomy (serialized
    contract) and ``BitCell.information_capacity_bits`` reports the
    raw capacity of a six-bit cell."""
    from parietal_lobe.binary_language import BitCell, Role

    # Name every frame role the taxonomy declares.
    assert Role.OBSERVATION.value == 1
    assert Role.ENTITY.value == 2
    assert Role.PROPERTY.value == 3
    assert Role.RELATION.value == 5
    assert Role.NEGATION.value == 9

    cell = BitCell.from_dots([1, 3])
    assert cell.bits == "000101"
    assert cell.raised_dots == (1, 3)
    assert cell.information_capacity_bits == 6


def test_spatial_reasoner_record_task_outcome():
    """``record_task_outcome`` feeds externally verified solve
    outcomes into task competence — the feedback channel for callers
    whose ground truth lives outside the solver's own training check."""
    from frontal_lobe.reasoning.competence import TaskContext, TaskSchema, TaskSignature
    from parietal_lobe.spatial.solver import SpatialReasoner, SpatialSolution

    # No active task and no context on the solution — a no-op, not an error.
    SpatialReasoner().record_task_outcome(
        SpatialSolution(solved=False, hypothesis=None), success=False, score=0.0
    )

    sig = TaskSignature(domain="test", state=frozenset(), actions=frozenset(), goals=frozenset())
    schema = TaskSchema(schema_id="test-schema", signature=sig)
    ctx = TaskContext(signature=sig, schema=schema, similarity=1.0, novel=True)
    reasoner = SpatialReasoner()
    reasoner.record_task_outcome(
        SpatialSolution(solved=True, hypothesis=None, task_context=ctx),
        success=True,
        score=1.0,
        examples=[],
    )
    assert schema.episodes >= 1


def test_spatial_imagery_depictive_workspace():
    """``SpatialImagery`` is the depictive workspace: skills apply to an
    internal grid copy, ``recognize_change`` explains observed
    input→output pairs, and ``register_skill`` grows the repertoire."""
    from parietal_lobe.grid import Grid
    from parietal_lobe.spatial_imagery import SpatialImagery

    imagery = SpatialImagery()
    grid = Grid.from_lists([[0, 1], [2, 0]])
    assert imagery.summary() == "6 spatial skills"

    # Forward model — one skill, inapplicability is data (None).
    identity = imagery.imagine(grid, "identity")
    assert identity == grid
    assert imagery.imagine(grid, "no_such_skill") is None

    # Affordances — skills whose preconditions hold on this grid.
    assert "identity" in imagery.applicable_skills(grid)

    # Recognition — an observed change names the skill that explains it.
    moved = imagery.imagine(grid, "gravity_down")
    if moved is not None and moved != grid:
        assert "gravity_down" in imagery.recognize_change(grid, moved)
    assert imagery.recognize_change(grid, grid) == []


def test_correspondence_degree_and_truth_verdict():
    """``TruthVerdict`` aliases the math layer's ``Verdict`` and
    ``CorrespondenceLedger.degree_of`` reports a claim's recorded
    correspondence degree — None before any check bears on it."""
    from parietal_lobe.correspondence import CorrespondenceLedger, TruthVerdict, Verdict
    from parietal_lobe.situation_model import SituationModel
    from temporal_lobe.comprehension import Comprehension

    assert TruthVerdict is Verdict
    engine = Comprehension()
    said = engine.comprehend("Mary is in the kitchen")
    model = SituationModel()
    model.update(said)
    prop = said.propositions[0]
    ledger = CorrespondenceLedger(model)
    assert ledger.degree_of(prop) is None
    ledger.check(prop)
    degree = ledger.degree_of(prop)
    assert degree is not None and 0.0 <= degree <= 1.0


def test_grid_scene_transform_surface():
    """``Grid.translate_cells``/``paste`` and ``Scene.object_at`` /
    ``PerceivedObject.translated`` are the grid geometry primitives
    the spatial layer composes."""
    from parietal_lobe.grid import Grid
    from parietal_lobe.scene import perceive

    grid = Grid.from_lists([[0, 1, 0], [1, 1, 0], [0, 0, 2]])
    moved = grid.translate_cells(frozenset({(0, 1)}), 1, 0)
    assert moved.at(0, 1) == 0 and moved.at(1, 1) == 1
    pasted = grid.paste(Grid.from_lists([[7]]), top=2, left=2)
    assert pasted.at(2, 2) == 7

    scene = perceive(grid)
    obj = scene.object_at(0, 1)
    assert obj is not None
    shifted = obj.translated(1, 0)
    assert (1, 1) in shifted and (0, 1) not in shifted


def test_scene_structure_report_fields():
    """The structural-perception reports carry their fit evidence:
    ``LatticeFit.rms_snap``, ``GroupStructure.form_posterior``, and
    ``Violation.element`` are populated, not decorative."""
    from parietal_lobe.grid import Grid
    from parietal_lobe.scene import perceive
    from parietal_lobe.structure import StructuralForm, Violation, discover_structure

    # A 3x3 tile board settles as a lattice — the fit's snap error
    # and the form posterior are the evidence for that reading.
    tile, gap = 2, 2
    h = w = 3 * tile + 2 * gap
    rows = [[0] * w for _ in range(h)]
    for r in range(3):
        for c in range(3):
            for dr in range(tile):
                for dc in range(tile):
                    rows[r * (tile + gap) + dr][c * (tile + gap) + dc] = 5
    s = discover_structure(perceive(Grid.from_lists(rows)))
    assert s.groups
    dominant = max(s.groups, key=lambda g: len(g.members))
    assert dominant.form is StructuralForm.LATTICE
    assert dominant.form_posterior
    assert dominant.lattice is not None and dominant.lattice.rms_snap >= 0.0

    # A violation names the element whose state broke the constraint.
    v = Violation(
        element=0, position=(0, 0), observed=1, predicted=0,
        surprise=1.5, confidence=0.8,
    )
    assert v.element == 0 and v.surprise == 1.5


def test_neurochemistry_spec_registry_lookups():
    """``spec_for``/``all_specs`` are the chemical-spec registry's
    id-keyed and enumeration accessors behind ``spec_sheet``."""
    from neurochemistry import all_specs, spec_for, spec_sheet

    from genesis_client.protocol import CHEM_DOPAMINE

    entry = spec_for(CHEM_DOPAMINE)
    assert entry is not None and entry.spec.name == "dopamine"
    assert spec_for(9999) is None
    assert len(all_specs()) == len(spec_sheet()) > 0


def test_predictive_coding_context_builder():
    """``build_context_from_history`` is the layer's public convenience
    constructor — it turns the accumulated intent/topic history into a
    ``PredictionContext`` ready for ``predict``."""
    from cerebellum.predictive import PredictiveCodingLayer

    layer = PredictiveCodingLayer()
    ctx = layer.build_context_from_history(
        emotional_state="calm", time_of_day=14, active_concepts=["weather"]
    )
    assert ctx.emotional_state == "calm"
    assert ctx.time_of_day == 14
    assert ctx.active_concepts == ["weather"]


def test_sensorimotor_layer_calibration_api():
    """``SensorimotorLayer`` is the cerebellar comparator — the
    arcade's move path is its caller: every played move's predicted
    latent is compared against the reafferent one actually observed,
    strong misses arrive as NE impulses, and sustained error flags
    the action's forward-model entry stale. The organ is constructed
    on every ``Cerebellum`` and this calibration API is the contract
    that feed plugs into."""
    from cerebellum.cerebellum import Cerebellum
    from cerebellum.motor import SensorimotorLayer

    brain = Cerebellum(on_neuro_impulse=None)
    assert isinstance(brain.sensorimotor, SensorimotorLayer)

    layer = SensorimotorLayer()
    # A predicted step that never happened is maximal reafferent error.
    assert layer.compare("step", (1.0, 0.0), (0.0, 0.0)) == 1.0
    assert layer.compare("step", (1.0, 0.0), (1.0, 0.0)) == 0.0
    # Sustained error flags the action's forward-model entry stale.
    for _ in range(4):
        layer.compare("stale_act", (1.0, 0.0), (0.0, 0.0))
    assert layer.miscalibrated("stale_act")
    assert not layer.miscalibrated("step")
    assert layer.error_of("stale_act") > layer.error_of("step")
    layer.reset()
    assert layer.error_of("stale_act") == 0.0


def test_higher_stratum_state_codec():
    """``HigherStratum.to_state``/``load_state`` are the stratum's
    JSON-side codec — the manifold's npz image stores the same fields
    as arrays; this pair is the dict form for state export."""
    import numpy as np
    from latent_spaces.higher import HigherStratum

    stratum = HigherStratum()
    stratum.lift(0, np.zeros(8))
    state = stratum.to_state()
    clone = HigherStratum()
    clone.load_state(state)
    assert clone.to_state()["sources"] == state["sources"]


def test_concept_network_teaching_api():
    """``teach_concept``/``learn_from_statement`` are the concept
    network's direct-instruction surface — the entry points a teacher
    (user, curriculum, self-study) writes through."""
    from temporal_lobe.concepts import ConceptNetwork, RelationType

    net = ConceptNetwork()
    concept = net.teach_concept("photosynthesis", confidence=0.9)
    assert concept.confidence == 0.9
    assert net.get_concept("photosynthesis") is concept

    edge = net.learn_from_statement("plants", "depends on", "sunlight")
    assert edge is not None and edge.relation == RelationType.DEPENDS_ON
    is_a = net.learn_from_statement("oak", "is a", "tree")
    assert is_a is not None and is_a.relation == RelationType.IS_A


def test_has_concept_anywhere():
    """``has_concept_anywhere`` is the non-recalling existence check —
    working memory OR the long-term archive — for callers that need
    to know a concept is known without pulling it back into the
    working set (``get_concept`` recalls; this does not)."""
    from temporal_lobe.concepts import ConceptNetwork

    net = ConceptNetwork()
    assert not net.has_concept_anywhere("never_seen")
    net.teach_concept("dormant_thing")
    assert net.has_concept_anywhere("dormant_thing")


def test_procedural_memory_skill_queries():
    """``get_habit_strength``/``get_skill_by_name`` are the
    procedural store's by-name query API — the read side of the
    stimulus-strategy associations ``get_habit_bias`` consults."""
    from memory.procedural import ProceduralMemory

    mem = ProceduralMemory()
    assert mem.get_habit_strength("nonexistent") == 0.0
    mem.learn_skill("q_skill", trigger="question")
    mem.practice_skill("q_skill", success=True)
    skill = mem.get_skill_by_name("q_skill")
    assert skill is not None
    assert mem.get_habit_strength("q_skill") == skill.strength


def test_spatial_imagery_skill_registration():
    """``register_skill`` is the imagery repertoire's growth path —
    learned transforms join ``_learned`` so ``imagine``/
    ``recognize_change``/``known_skills`` see them like innate skills."""
    from parietal_lobe.grid import Grid
    from parietal_lobe.spatial_imagery import SpatialImagery

    imagery = SpatialImagery()
    grid = Grid.from_lists([[1, 2], [3, 4]])
    # A learned "double" transform — invented here, registered through
    # the public growth path.
    imagery.register_skill(
        "times_two",
        lambda g: Grid.from_lists([[2 * v for v in row] for row in g.to_lists()]),
    )
    assert "times_two" in imagery.known_skills
    imagined = imagery.imagine(grid, "times_two")
    assert imagined is not None
    assert "times_two" in imagery.recognize_change(grid, imagined)


def test_syntactic_structure_contract():
    """``SyntacticStructure`` is the dependency-parse payload ``Thought``
    carries for language engines — clause type, complexity, and the
    (governor, relation, dependent) triples are the documented surface
    a parse producer fills; no producer exists yet, so the contract is
    pinned here."""
    from temporal_lobe.base import SyntacticStructure, Thought

    syn = SyntacticStructure(
        subject="cat",
        verb="sat",
        object="mat",
        clause_type="declarative",
        complexity=1,
        dependencies=[("cat", "subject", "sat"), ("sat", "object", "mat")],
    )
    assert syn.clause_type == "declarative"
    assert syn.complexity == 1
    assert syn.dependencies == [("cat", "subject", "sat"), ("sat", "object", "mat")]
    thought = Thought(content="cat sat", intent="inform", syntax=syn)
    assert thought.syntax is syn


def test_connect_all_orphans():
    """``connect_all_orphans`` is the network's uncapped connectivity
    guarantee — the documented "after all learning is done" pass that
    attaches every weakly-connected concept to super hubs. Under the
    canonical edge log it is a deliberate no-op (reachability is served
    by the similarity provider), so the contract pinned here is the
    pre-edge-log graph semantics."""
    from temporal_lobe.concepts import ConceptNetwork, RelationType

    net = ConceptNetwork()
    # Under the edge log the pass is a no-op by design.
    assert net.connect_all_orphans() == 0
    assert RelationType.RELATED_TO is not None


def test_decay_activation_field():
    """``decay_activation`` is the activation field's standalone
    exponential-decay sweep — hub concepts decay slower, motor
    concepts faster — distinct from the tick loop's modulated decay."""
    from temporal_lobe.concepts import ConceptNetwork

    net = ConceptNetwork()
    net.teach_concept("warm_thing")
    concept = net.get_concept("warm_thing")
    assert concept is not None
    concept.activation = 1.0
    net.decay_activation(rate=0.5)
    assert concept.activation == 0.5


def test_embedding_vsa_composition_api(tmp_path):
    """The vector-symbolic composition family — vesica join, role
    binding, recursive composition — is the embedding store's
    structured-composition surface alongside ``compose_concepts``."""
    import numpy as np
    from temporal_lobe.concepts import ConceptNetwork
    from temporal_lobe.concepts.embeddings import EmbeddingStore

    net = ConceptNetwork()
    net.teach_concept("red_thing")
    net.teach_concept("fast_thing")
    store = EmbeddingStore(net, data_dir=str(tmp_path))

    vesica = store.find_concepts_related_to_both("red_thing", "fast_thing", k=3)
    assert isinstance(vesica, list)

    role_bound = store.compose_with_role("red_thing", "modifier")
    assert role_bound is not None and isinstance(role_bound, np.ndarray)

    recursive = store.compose_recursive(
        [store.get_concept_vector("red_thing"), store.get_concept_vector("fast_thing")],
        relation="compound",
    )
    assert recursive is not None and isinstance(recursive, np.ndarray)


def test_external_event_direction_partition():
    """``ExternalEvent.outbound`` is the mirror of ``inbound`` — the
    event stream's direction partition (world→it vs it→world) that
    ``OUTBOUND_KINDS`` defines."""
    from temporal_lobe.events import EventKind, ExternalEvent

    said = ExternalEvent(kind=EventKind.UTTERANCE, source="self", content="hi")
    heard = ExternalEvent(kind=EventKind.USER_SPEECH, source="user", content="hello")
    assert said.outbound and not said.inbound
    assert heard.inbound and not heard.outbound


def test_grounded_proposition_confidence():
    """``GroundedProposition.grounding_confidence`` is the conservative
    read of a grounding's quality — the minimum argument confidence —
    alongside ``fully_grounded`` (binding completeness)."""
    from temporal_lobe.comprehension import Proposition
    from temporal_lobe.concepts import ConceptNetwork
    from temporal_lobe.semantic_grounding import SemanticGrounder

    net = ConceptNetwork()
    net.teach_concept("dog")
    grounder = SemanticGrounder(net)
    prop = Proposition(subject="the dog", predicate="barks", object="")
    grounded = grounder.ground(prop)
    # The object is unbound (confidence 0.0), so the conservative
    # proposition confidence is the minimum — 0.0.
    assert grounded.grounding_confidence == 0.0
    bound = grounder.ground(Proposition(subject="the dog", predicate="barks", object="the dog"))
    assert bound.grounding_confidence == bound.subject.confidence


def test_get_idiom_meaning():
    """``get_idiom_meaning`` is the idiom processor's meaning lookup —
    the read side of ``detect_idiom``'s (idiom, meaning) pairs."""
    from temporal_lobe.figurative import FigurativeLanguageProcessor

    proc = FigurativeLanguageProcessor()
    assert proc.get_idiom_meaning("not_a_real_idiom_xyz") is None
    if proc.idiom_count:
        idiom = next(iter(proc._IDIOMS))
        assert proc.get_idiom_meaning(idiom) == proc._IDIOMS[idiom]


def test_spacetime_workspace_snapshot():
    """``SpacetimeWorkspace.snapshot`` is the causal workspace's read
    API — the three domain views (self/inner/outer) classified against
    one shared apex."""
    from temporal_lobe.light_cones import WorldDomain
    from temporal_lobe.spacetime_workspace import SpacetimeWorkspace

    ws = SpacetimeWorkspace()
    apex = ws.record_self((0.0, 0.0, 0.0), time_s=10.0)
    ws.record(WorldDomain.INNER, (1.0, 0.0, 0.0), time_s=10.5)
    ws.record(WorldDomain.OUTER, (0.0, 2.0, 0.0), time_s=9.5)

    snap = ws.snapshot()
    assert snap.apex is apex
    assert len(snap.self_view) == 1
    assert len(snap.inner_view) == 1
    assert len(snap.outer_view) == 1
    summary = ws.state_summary()
    assert summary["event_count"] == 3


def test_event_category_member():
    """``ConceptCategory.EVENT`` is the event/actions category the
    classifier produces for event-denoting concepts — reachable via
    ``detect_category``'s weighted keyword evidence (dynamics treats
    it at the default spread multiplier by design)."""
    from temporal_lobe.concepts.classify import detect_category
    from temporal_lobe.concepts.types import ConceptCategory

    assert ConceptCategory("event") is ConceptCategory.EVENT
    assert (
        detect_category("graduation", "the graduation ceremony")
        is ConceptCategory.EVENT
    )


def test_synaptic_store_connection_query():
    """``SynapticStore.has_connection`` is the single-pair read of the
    expressed plastic connections — the point query beside
    ``connections()``'s full snapshot."""
    from temporal_lobe.synapses import SynapticStore

    store = SynapticStore()
    assert not store.has_connection("a", "b")
    store.set_weight("a", "b", 0.5)
    assert store.has_connection("a", "b")
    assert not store.has_connection("b", "a")  # directed


def test_stdp_renormalize_compat():
    """``STDP.renormalize`` is the documented compatibility no-op —
    synaptic efficacy is already bounded to [0, 1] by SynapticStore,
    so the call is safe and changes nothing."""
    from temporal_lobe.concepts import ConceptNetwork
    from temporal_lobe.stdp import STDP
    from temporal_lobe.synapses import SynapticStore

    stdp = STDP(SynapticStore(), ConceptNetwork())
    stdp.renormalize()  # must not raise or alter weights
    assert stdp.synapses.connections() == {}


def test_github_fetch_file_direct_read():
    """``GitHubSource.fetch_file`` is the registry's single-file
    deep-read API — the step past ``search_repos``'s READMEs, for
    curiosity-driven study of a specific implementation file. It is
    deliberately not auto-called (rate limits); callers opt in."""
    from tools.source_registry import GitHubSource

    gh = GitHubSource()
    assert gh.fetch_file.__doc__  # public API contract documented


def test_query_wikipedia_direct_lookup():
    """``SourceRegistry.query_wikipedia`` is the narrow single-result
    Wikipedia API — the direct read beside ``query()``'s multi-source
    priority merge."""
    from tools.source_registry import SourceRegistry

    reg = SourceRegistry(force_offline=True)
    assert reg.query_wikipedia("test") is None  # offline → None


def test_workspace_snapshot_views():
    """``WorkspaceSnapshot`` carries three views of the same moment —
    ``self_view`` (her own state), ``world_view`` (the scene), and
    ``other_view`` (the interlocutor) — the contract the unified
    workspace was designed to give question answering."""
    from temporal_lobe.light_cones import (
        ConeRelation,
        IntervalKind,
        SpacetimeEvent,
        WorldDomain,
    )
    from temporal_lobe.spacetime_workspace import WorkspaceSnapshot

    apex = SpacetimeEvent(
        event_id="self:1",
        time_s=0.0,
        position=(0.0, 0.0, 0.0),
        domain=WorldDomain.SELF,
    )
    rel = ConeRelation(
        event_id="x",
        domain=WorldDomain.OUTER,
        interval_minkowski=0.0,
        kind=IntervalKind.SPACELIKE,
        in_past_cone=False,
        in_future_cone=True,
        spatial_distance=0.0,
        time_delta_s=1.0,
    )
    rel2 = ConeRelation(
        event_id="y",
        domain=WorldDomain.INNER,
        interval_minkowski=0.0,
        kind=IntervalKind.TIMELIKE,
        in_past_cone=True,
        in_future_cone=False,
        spatial_distance=0.0,
        time_delta_s=-1.0,
    )
    snap = WorkspaceSnapshot(
        apex=apex,
        self_view=(rel,),
        inner_view=(),
        outer_view=(rel2,),
    )
    assert snap.self_view == (rel,)
    assert snap.inner_view == ()
    assert snap.outer_view == (rel2,)


def test_latent_prediction_source_distance():
    """``LatentPrediction.source_distance`` is the provenance half of
    the prediction contract: the distance to the nearest observed
    context that generated the variance estimate — the reason the
    epistemic variance is what it is."""
    from worlds.games.latent import LatentPrediction

    pred = LatentPrediction(
        vector=(0.0,),
        epistemic_variance=(1.0,),
        source_distance=0.25,
    )
    assert pred.source_distance == 0.25
    assert pred.epistemic_variance == (1.0,)
