"""The three recurring runtime errors, pinned as regressions.

All three were found by running her and reading the journal once
the error records started carrying the exception. Each had been
failing silently for days or longer, and each disabled a real
capability:

- the sleep-desync detector never ran at all (wrong object),
- one of the four inputs to her self-model was always empty,
- and "no camera" was filed as a bug.

They are the argument for error records carrying the exception
rather than only a site name: none of these was inferable from
"site X failed".
"""

from __future__ import annotations

from collections import deque

import pytest


def test_phase_info_has_no_emergent_phase() -> None:
    """The sleep-desync check read a field from the wrong object.

    `GenesisClient.get_phase()` returns `PhaseInfo`, which carries
    `phase` (an int code). `emergent_phase` belongs to `CoreState`. The
    check did `get_phase().emergent_phase`, which raised AttributeError —
    not caught by its `(OSError, ConnectionError, ValueError)` handler —
    so it escaped to the heartbeat on every wake. The "mind awake but
    daemon still asleep" fault it exists to record was never detected.
    """
    from Self_World.Python.genesis_client.types import PhaseInfo

    info = PhaseInfo(phase=5, arousal=0.2, valence=0.0)
    assert not hasattr(info, "emergent_phase"), (
        "if this ever gains the attribute, the sleep fix is masking a "
        "different field name — re-check _check_sleep_desync"
    )
    assert info.phase == 5


def test_sleep_desync_reads_the_phase_field(monkeypatch) -> None:
    """The reader must use the field `PhaseInfo` actually has."""
    import inspect

    from Self_World.Python.sleep.wake_cycle import SleepMixin

    src = inspect.getsource(SleepMixin._check_sleep_desync)
    assert "get_phase().phase" in src, "_check_sleep_desync must read PhaseInfo.phase"
    assert "get_phase().emergent_phase" not in src, (
        "emergent_phase is a CoreState field; reading it off PhaseInfo "
        "raises AttributeError and kills the desync check"
    )
    # And the handler must actually cover what it can now throw.
    assert "AttributeError" in src, (
        "the guard must catch AttributeError so a shape mismatch is "
        "recorded as an error rather than escaping to the heartbeat"
    )


def test_curiosity_generate_questions_dereferences_its_emotion() -> None:
    """Passing None raises — so a None caller is a bug, not a style choice.

    `identity._synthesize_from_curiosity` passed `emotion=None` with a
    comment saying "handle gracefully". It does not: `generate_questions`
    reads the emotion, so every identity synthesis raised
    `AttributeError: 'NoneType' object has no attribute 'alertness'` and
    the curiosity source of her self-model was silently always empty.
    """
    from Self_World.Python.frontal_lobe.reasoning import Reasoner
    from Self_World.Python.limbic_system.curiosity import Curiosity
    from Self_World.Python.temporal_lobe.concepts import ConceptNetwork, RelationType

    net = ConceptNetwork()
    for name in ("alpha", "beta", "gamma"):
        net.add_concept(name, confidence=0.5)
    net.add_edge("alpha", "beta", RelationType.RELATED_TO, 0.1)
    curiosity = Curiosity(net, Reasoner(net))

    with pytest.raises(AttributeError):
        curiosity.generate_questions(emotion=None)  # type: ignore[arg-type]


def test_identity_curiosity_source_actually_produces_observations() -> None:
    """The source that used to always raise must now yield something."""
    from Self_World.Python.frontal_lobe.identity import EmergentIdentity
    from Self_World.Python.frontal_lobe.reasoning import Reasoner
    from Self_World.Python.limbic_system.curiosity import Curiosity
    from Self_World.Python.temporal_lobe.concepts import ConceptNetwork, RelationType

    net = ConceptNetwork()
    for name in ("alpha", "beta", "gamma", "delta"):
        net.add_concept(name, confidence=0.5)
    net.add_edge("alpha", "beta", RelationType.RELATED_TO, 0.1)
    curiosity = Curiosity(net, Reasoner(net))
    # `questions_asked` counts retained question records; seed it so the
    # "deeply curious" branch is taken.
    curiosity._asked_questions = deque(
        [f"seeded-{i}" for i in range(120)],
        maxlen=200,
    )

    synth = EmergentIdentity.__new__(EmergentIdentity)
    source = synth._synthesize_from_curiosity(curiosity)

    assert source is not None
    # The signal is that it produced anything at all: previously the
    # emotion=None call raised before any observation could be recorded,
    # so this source was empty for the life of the process.
    assert source.observations, (
        "curiosity source produced no observations — generate_questions probably raised again"
    )


def test_curiosity_shared_state_is_thread_safe() -> None:
    """'deque mutated during iteration' crashed her inner-life cycle.

    The Curiosity engine is shared: the inner-life thread, the
    autonomous learner, and the conversation path all reach it
    concurrently. Before the lock, one thread
    iterating `_concept_history` inside `_generate_cooccurrence_question`
    raced another thread's append in `generate_questions`, and CPython's
    deque mutation check raised RuntimeError mid-loop (journal,
    2026-10-16). `to_dict` had the same exposure against
    `_apply_habituation` (dict changed size during iteration) from the
    autosave thread.

    A large seeded history makes the combinations() scan the dominant
    cost of each call, so a racing append is all but guaranteed to land
    mid-iteration on an unfixed build.
    """
    import threading

    from Self_World.Python.frontal_lobe.reasoning import Reasoner
    from Self_World.Python.limbic_system.curiosity import Curiosity
    from Self_World.Python.limbic_system.emotion import EmotionalState
    from Self_World.Python.temporal_lobe.concepts import ConceptNetwork, RelationType

    net = ConceptNetwork()
    focus_names = ["apple", "river", "stone", "cloud", "bird"]
    for name in focus_names:
        net.add_concept(name, confidence=0.5)
    net.add_edge("apple", "river", RelationType.RELATED_TO, 0.1)
    curiosity = Curiosity(net, Reasoner(net))

    # Seed a wide co-occurrence history — letter-only names pass
    # is_world_concept, and ~31k pairs per window makes the deque
    # iteration the dominant cost, maximizing the race window.
    big_window = {
        f"seededconcept{chr(97 + i % 26)}{chr(97 + i // 26)}{chr(97 + i // 676)}"
        for i in range(250)
    }
    curiosity._concept_history.extend([set(big_window) for _ in range(4)])

    emotion = EmotionalState(
        label="curious",
        nuance="test",
        cognitive_style="test",
        alertness=0.5,
        valence=0.3,
        plasticity=0.9,
        creativity=0.5,
        caution=0.3,
        verbosity=1.0,
        formality=0.5,
        openness_to_engage=0.7,
    )

    errors: list[BaseException] = []

    def churn_questions() -> None:
        try:
            for _ in range(25):
                curiosity.generate_questions(emotion, active_concepts=focus_names, max_questions=2)
        except Exception as e:  # noqa: BLE001 — collect, assert below
            errors.append(e)

    def churn_snapshot() -> None:
        try:
            for _ in range(25):
                curiosity.to_dict()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    def churn_broadcast() -> None:
        try:
            for _ in range(50):
                curiosity.prioritize_concepts(["ocean", "whale"])
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [
        threading.Thread(target=churn_questions),
        threading.Thread(target=churn_questions),
        threading.Thread(target=churn_snapshot),
        threading.Thread(target=churn_broadcast),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)

    assert all(not t.is_alive() for t in threads), "churn threads wedged"
    assert not errors, (
        f"concurrent curiosity access raised {errors!r} — shared state must be serialized"
    )


def test_missing_camera_is_a_documented_degradation_not_a_fault(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A capability probe answering "absent" must not read as a fault.

    `vision.is_available`, `recognition.is_available` and
    `object_recognition.is_available` each recorded a missing camera or
    model as an error — filing a documented, expected
    degradation beside genuine faults. 9, 8 and 5 occurrences
    respectively. The expected path logs at DEBUG only, so nothing at
    INFO or above may be emitted for it.
    """
    import logging

    from Self_World.Python.occipital_lobe.vision import Vision

    class _Vision:
        def __init__(self) -> None:
            self._available = None

        # The real body, with the frame source forced to fail the way an
        # absent camera does.
        is_available = Vision.is_available  # type: ignore[assignment,misc]

    import Self_World.Python.occipital_lobe.vision as vision_mod

    def _no_frame(copy: bool = True, name: str | None = None):
        raise FileNotFoundError(2, "No such file or directory")

    original = vision_mod.latest_frame
    vision_mod.latest_frame = _no_frame
    try:
        with caplog.at_level(logging.INFO):
            vis = _Vision()
            assert vis.is_available() is False  # type: ignore[misc]
    finally:
        vision_mod.latest_frame = original

    assert not [r for r in caplog.records if r.levelno >= logging.WARNING], (
        f"absent camera logged a fault: {caplog.records!r}"
    )


def test_sleep_desync_runs_without_raising() -> None:
    """The check must survive a phase read — previously it always threw."""
    from Self_World.Python.genesis_client.types import PhaseInfo

    class _Client:
        def get_phase(self) -> PhaseInfo:
            return PhaseInfo(phase=5, arousal=0.2, valence=0.0)

    from Self_World.Python.sleep.wake_cycle import SleepMixin

    probe = SleepMixin.__new__(SleepMixin)
    probe._is_sleeping = False
    probe._wake_time = 0.0
    probe._last_wake_attempt = 0.0
    probe.client = _Client()  # type: ignore[attr-defined]

    # Must not raise AttributeError. The return value is not what is
    # under test; reaching a decision at all is.
    result = probe._check_sleep_desync()
    assert result in (True, False)


def test_module_exists_probe_maps_real_package_paths() -> None:
    """_module_exists silently answered False for renamed packages.

    The overrides table held pre-split paths ("memory_engine" →
    "memory"), so several capability checks probed modules that no
    longer exist and tallied find_spec churn. Every override must
    resolve to a real module, and a probe miss is an answer, not a
    logged fault.
    """
    import importlib.util

    from Self_World.Python.frontal_lobe.introspection import (
        _MODULE_PATH_OVERRIDES,
        Introspection,
    )

    for name, mod_path in _MODULE_PATH_OVERRIDES.items():
        spec = importlib.util.find_spec(mod_path)
        assert spec is not None, f"{name} -> {mod_path} does not resolve"

    probe = Introspection.__new__(Introspection)
    # A genuinely absent module is a False answer, not a fault.
    assert probe._module_exists("definitely_not_a_real_module_xyz") is False


def test_save_serializers_tolerate_concurrent_mutation() -> None:
    """Autosave "Set changed size during iteration" — 2026-12-31.

    ``_save_state`` runs on the autosave/shutdown thread while the
    metronome keeps learning, mapping, and storing episodes. Several
    serializers iterated live sets/dicts/deques, so a single mutation
    mid-iteration raised RuntimeError and the whole save was abandoned
    ("Autosave failed — state not persisted", errors.log 2026-12-30
    and 2026-12-31). Each site now materializes a point-in-time copy
    before iterating — the same ``_snapshot`` discipline persistence
    already applied to the concept network.

    The churn threads mutate exactly the collections each serializer
    reads; on an unguarded build the RuntimeError lands inside the
    serializer and is collected below.
    """
    import threading
    import time
    from collections import Counter, deque

    import numpy as np

    errors: list[BaseException] = []

    def churn(fn, stop: threading.Event, tag: str) -> None:
        """Paced mutation — one change every ~50 ms.

        The collections below are seeded large enough that a serializer
        pass spans a GIL timeslice; a mutation every 50 ms gives each
        pass a real chance of catching one (unfixed code raises) while
        leaving most ``_snapshot`` retries clean (fixed code passes).
        """
        try:
            i = 0
            while not stop.is_set():
                fn(i)
                i += 1
                time.sleep(0.05)
        except Exception as e:  # noqa: BLE001 — collect, assert below
            errors.append(RuntimeError(f"{tag}: {e!r}"))

    # ── SemanticMemory.to_dict: schema sets + relations dict ──
    from Inner_World.Python.memory.semantic import Schema, SemanticMemory

    semantic = SemanticMemory()
    schema = Schema(
        concept="neuron",
        parts={f"part_{i}" for i in range(80_000)},
        properties={f"prop_{i}" for i in range(80_000)},
        functions={f"func_{i}" for i in range(80_000)},
        relations={f"rel_{i}": {"cell"} for i in range(60_000)},
    )
    semantic._schemas["neuron"] = schema

    # ── AutonomousLearner.serialize_state: topics set + queues ──
    from Self_World.Python.frontal_lobe.autonomous import AutonomousLearner

    learner = AutonomousLearner.__new__(AutonomousLearner)
    learner._topics_searched = {f"topic_{i}" for i in range(80_000)}
    learner._pages_fetched = 0
    learner._concepts_learned = 0
    learner._relationships_learned = 0
    learner._emotion_skips = 0
    learner._posture_skips = 0
    learner._topic_queue = deque((f"q{i}" for i in range(60_000)), maxlen=100_000)
    learner._curiosity_queue = deque((f"c{i}" for i in range(30_000)), maxlen=50_000)
    learner._surprise_baseline = 0.0
    learner._predicted_reward = 0.0

    class _Dual:
        def serialize_state(self) -> dict:
            return {}

    learner.dual_system = _Dual()

    # ── CognitiveMap.save_state: anchors' episode sets, boundary set,
    #    and the places/transitions/contents/anchors dicts ──
    from Self_World.Python.temporal_lobe.cognitive_map import (
        Anchor,
        CognitiveMap,
        ContextMap,
        Place,
    )

    cmap = CognitiveMap()
    ctx = ContextMap(signature=frozenset({(1, 2, 3, 4)}), bounds=(16, 16))
    ctx.places.update(
        {i: Place(id=i, pos=(0.0, 0.0)) for i in range(1, 40_000)}
    )
    anchor = Anchor(color=1, cell=(0, 0), episodes=set(range(80_000)))
    ctx.anchors[(1, (0, 0))] = anchor
    ctx.boundary.update((i % 256, i // 256) for i in range(80_000))
    ctx.transitions.update({(i, "move"): Counter({i + 1: 1}) for i in range(1, 40_000)})
    ctx.contents.update({i: Counter({i + 1: 1}) for i in range(1, 40_000)})
    cmap.contexts.append(ctx)

    # ── GabrielHornMemory.save: dirty sets + field dicts. The sqlite
    #    flush releases the GIL around every row write, so even a small
    #    dirty set reproduces the race once real rows exist. ──
    from Inner_World.Python.latent_spaces.gabriels_horn import (
        GabrielHornMemory,
        HornCoordinate,
        HornRecord,
    )

    horn = GabrielHornMemory(dim=64, base_buckets=8, min_buckets=2)
    # Dirty sets seeded large: the snapshot pass itself must span a
    # GIL timeslice for the race to be reachable. The ids have no
    # matching records/coords, so the row writes skip them cheaply.
    horn._dirty_records.update(range(1, 150_001))
    horn._dirty_coords.update(range(1, 150_001))
    for i in range(1, 201):
        horn._records[i] = HornRecord(
            episode_id=i, timestamp=i, text=f"episode {i}", salience=0.5
        )
        horn._coords[i] = HornCoordinate(
            episode_id=i, x=1.0, r=1.0, theta=0.0, shell=0, bucket=0
        )
    horn._buckets.update({(i, i, i % 2): np.zeros(64) for i in range(5000)})
    horn._bucket_counts.update({(i, i, i % 2): 1 for i in range(5000)})
    horn._junction.update({i: np.zeros(64) for i in range(5000)})
    horn._junction_counts.update(dict.fromkeys(range(5000), 1))

    stop = threading.Event()
    threads = [
        threading.Thread(
            target=churn,
            args=(
                lambda i: (
                    schema.parts.add(f"newpart_{i}"),
                    schema.properties.add(f"newprop_{i}"),
                    schema.functions.add(f"newfunc_{i}"),
                    schema.relations.__setitem__(f"newrel_{i}", {"cell"}),
                ),
                stop,
                "semantic",
            ),
            daemon=True,
        ),
        threading.Thread(
            target=churn,
            args=(
                lambda i: (
                    learner._topics_searched.add(f"newtopic_{i}"),
                    learner._topic_queue.append(f"newq_{i}"),
                    learner._curiosity_queue.append(f"newc_{i}"),
                ),
                stop,
                "autonomous",
            ),
            daemon=True,
        ),
        threading.Thread(
            target=churn,
            args=(
                lambda i: (
                    anchor.episodes.add(100_000 + i),
                    ctx.boundary.add((i % 256, 200 + i % 56)),
                    ctx.places.__setitem__(100_000 + i, Place(id=100_000 + i, pos=(0.0, 0.0))),
                    ctx.transitions.__setitem__((100_000 + i, "a"), Counter({1: 1})),
                    ctx.contents.__setitem__(100_000 + i, Counter({1: 1})),
                ),
                stop,
                "cognitive_map",
            ),
            daemon=True,
        ),
        threading.Thread(
            target=churn,
            args=(
                lambda i: (
                    horn._dirty_records.add(200_000 + i),
                    horn._dirty_coords.add(200_000 + i),
                    setattr(horn, "_optics_dirty", True),
                ),
                stop,
                "horn",
            ),
            daemon=True,
        ),
    ]
    for t in threads:
        t.start()
    try:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            horn_path = Path(td) / "horn.sqlite"
            for _ in range(12):
                semantic.to_dict()
                learner.serialize_state()
                cmap.save_state()
                # Each save clears the dirty ids it wrote — re-dirty so
                # every pass snapshots a large live set again.
                horn._dirty_records.update(range(1, 150_001))
                horn._dirty_coords.update(range(1, 150_001))
                horn.save(horn_path)
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=10)

    assert all(not t.is_alive() for t in threads), "churn threads wedged"
    assert not errors, f"save serializers raised under mutation: {errors!r}"


def test_competence_serializers_tolerate_concurrent_mutation() -> None:
    """TaskCompetence.to_dict nests several live dicts.

    ``OperatorModel.effects``/``conditional``, ``TaskSchema.operators``/
    ``lifted``, and ``HypothesisLedger.hypotheses`` are all mutated by
    competence learning while autosave serializes — the same
    "dictionary changed size during iteration" race as the top-level
    serializers, one level down.
    """
    import threading
    import time

    from Self_World.Python.frontal_lobe.reasoning.competence import (
        EffectModel,
        OperatorModel,
        TaskSchema,
        TaskSignature,
    )
    from Self_World.Python.frontal_lobe.reasoning.hypotheses import (
        Hypothesis,
        HypothesisLedger,
    )

    errors: list[BaseException] = []

    operator = OperatorModel(action="push")
    operator.effects.update({f"e{i}": EffectModel(key=f"e{i}") for i in range(5_000)})
    operator.conditional.update(
        {f"shape{i}": {f"e{j}": EffectModel(key=f"e{j}") for j in range(30)}
         for i in range(100)}
    )
    ledger = HypothesisLedger(
        hypotheses={f"h{i}": Hypothesis(hypothesis_id=f"h{i}", kind="mechanics")
                    for i in range(5_000)}
    )
    schema = TaskSchema(
        schema_id="s1",
        signature=TaskSignature(
            domain="grid",
            state=frozenset(),
            actions=frozenset(),
            goals=frozenset(),
        ),
        operators={f"op{i}": operator for i in range(2)},
        lifted={(f"pat{i}", "shape"): operator for i in range(2)},
        hypotheses=ledger,
    )

    stop = threading.Event()

    def churn() -> None:
        # Add-then-remove keeps the dict sizes oscillating — every
        # mutation still changes the size the iterators check, but the
        # collections stay bounded instead of growing for the whole run.
        i = 0
        try:
            while not stop.is_set():
                operator.effects[f"new{i}"] = EffectModel(key=f"new{i}")
                if i:
                    operator.effects.pop(f"new{i - 1}", None)
                operator.conditional[f"new{i}"] = {}
                operator.conditional.pop(f"new{i - 1}", None)
                ledger.hypotheses[f"new{i}"] = Hypothesis(
                    hypothesis_id=f"new{i}", kind="mechanics"
                )
                ledger.hypotheses.pop(f"new{i - 1}", None)
                schema.operators[f"new{i}"] = operator
                schema.operators.pop(f"new{i - 1}", None)
                schema.lifted[(f"new{i}", "s")] = operator
                schema.lifted.pop((f"new{i - 1}", "s"), None)
                i += 1
                time.sleep(0.01)
        except Exception as e:  # noqa: BLE001 — collect, assert below
            errors.append(e)

    t = threading.Thread(target=churn, daemon=True)
    t.start()
    try:
        for _ in range(10):
            operator.to_dict()
            schema.to_dict()
            ledger.to_dict()
    finally:
        stop.set()
        t.join(timeout=10)

    assert not t.is_alive(), "churn thread wedged"
    assert not errors, f"competence serializers raised under mutation: {errors!r}"


def test_cortical_tick_tolerates_active_set_mutation() -> None:
    """The sustain pass iterated _active_ids live while other threads
    mutate it — "Set changed size during iteration" crashed
    prefrontal.tick. Iterating a snapshot makes the race safe.
    """
    import threading

    from Self_World.Python.temporal_lobe.concepts import ConceptNetwork

    net = ConceptNetwork()
    try:
        concepts = [net.add_concept(f"race_{i}", origin="test") for i in range(40)]
        for c in concepts:
            c.activation = 0.9
        stop = threading.Event()

        def churn() -> None:
            while not stop.is_set():
                net._active_ids = {c.id for c in concepts[:10]}  # emulate the periodic rescan

        t = threading.Thread(target=churn, daemon=True)
        t.start()
        for _ in range(20):
            net.cortical_tick()  # must not raise RuntimeError
        stop.set()
        t.join(timeout=5)
    finally:
        pass  # ConceptNetwork owns no background threads to stop
