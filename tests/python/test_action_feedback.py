"""Tests for the ActionFeedback public read/introspection API.

The engine's write path (begin/observe/run_action) is exercised through
the desktop and regulator call sites; these tests pin the read surface —
per-model summaries, learned numeric expectations, aggregate statistics,
pending/history counts, attempt success, and persistence round-trip.
"""

from Self_World.Python.basal_ganglia.action_feedback import (
    ActionFeedback,
    ActionSpec,
    OutcomeState,
)


def _spec(name: str = "click", signature: str = "btn") -> ActionSpec:
    return ActionSpec(
        domain="desktop",
        name=name,
        target=signature,
        signature=signature,
        parameters={},
    )


def _observed(ok: bool = True, delta: float = 0.4) -> OutcomeState:
    return OutcomeState(
        fields={"ok": ok, "status": "completed" if ok else "failed", "screen_delta": delta},
        observed=True,
    )


def test_model_for_empty_before_any_attempt() -> None:
    engine = ActionFeedback()
    assert engine.model_for(_spec()) == {}
    assert engine.expected_numeric(_spec(), "screen_delta") is None


def test_model_for_reports_learned_summary() -> None:
    engine = ActionFeedback()
    spec = _spec()
    for delta in (0.4, 0.5):
        attempt = engine.begin(
            spec,
            expected=OutcomeState(fields={"ok": True, "screen_delta": 0.3}, observed=False),
        )
        engine.observe(attempt, _observed(delta=delta))
    summary = engine.model_for(spec)
    assert summary["attempts"] == 2
    assert summary["successes"] == 2
    assert summary["success_rate"] == 1.0
    assert summary["expected_success"] > 0.0


def test_expected_numeric_returns_learned_mean() -> None:
    engine = ActionFeedback()
    spec = _spec()
    for delta in (0.2, 0.6):
        attempt = engine.begin(spec)
        engine.observe(attempt, _observed(delta=delta))
    # Mean of observed screen_delta values.
    assert engine.expected_numeric(spec, "screen_delta") == 0.4
    assert engine.expected_numeric(spec, "never_seen") is None


def test_statistics_and_counts_track_history() -> None:
    engine = ActionFeedback()
    spec = _spec()
    attempt = engine.begin(spec)
    assert engine.pending_count == 1
    assert engine.model_count == 1
    assert engine.statistics()["pending"] == 1

    engine.observe(attempt, _observed())
    assert engine.pending_count == 0
    stats = engine.statistics()
    assert stats["attempts"] == 1
    assert stats["successes"] == 1
    assert stats["success_rate"] == 1.0
    assert stats["history"] == 1
    assert len(engine.history) == 1


def test_attempt_succeeded_property() -> None:
    engine = ActionFeedback()
    spec = _spec()
    ok_attempt = engine.begin(spec)
    engine.observe(ok_attempt, _observed(ok=True))
    assert ok_attempt.succeeded is True

    bad_attempt = engine.begin(_spec(name="fail"))
    engine.observe(bad_attempt, _observed(ok=False))
    assert bad_attempt.succeeded is False


def test_to_dict_restore_round_trip() -> None:
    engine = ActionFeedback()
    spec = _spec()
    attempt = engine.begin(spec, expected=OutcomeState(fields={"ok": True}, observed=False))
    engine.observe(attempt, _observed(delta=0.7))

    restored = ActionFeedback()
    restored.restore_from_dict(engine.to_dict())

    assert restored.model_count == engine.model_count
    assert restored.statistics()["attempts"] == engine.statistics()["attempts"]
    assert restored.model_for(spec)["attempts"] == 1
    assert restored.expected_numeric(spec, "screen_delta") == 0.7
    # Pending attempts do not survive a restart — there is no reliable
    # post-action observation window after reboot.
    assert restored.pending_count == 0
