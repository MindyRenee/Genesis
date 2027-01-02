"""Rest gate — the pause, and what still works under it.

``is_resting`` — the single rest-state predicate (asleep, meditating,
or in the hypnagogic theta descent) holds every discretionary act:
urge admission, voluntary speech, channel replies, executive feed.
What continues is physiology and the rest work itself (dreams,
consolidation), plus answering from inside N1 without being roused.
"""

from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock

from Inner_World.Python.brain_waves import SleepStage
from Self_World.Python.thalamus.events import HypnagogicState

# ======================================================================
# is_resting — the rest-state predicate
# ======================================================================


def _rest_mind(sleeping=False, meditating=False, hypnagogic=None, stage=None):
    """A bare Mind carrying just the state the gate reads."""
    from Self_World.Python.mind import Mind

    mind = Mind.__new__(Mind)
    mind._is_sleeping = sleeping
    mind._is_meditating = meditating
    mind.inner_life = SimpleNamespace(
        sleep_cycle=SimpleNamespace(current_stage=stage) if stage else None,
        current_hypnagogic=hypnagogic,
    )
    return mind


def test_is_resting_awake_is_false():
    mind = _rest_mind()
    assert mind.is_resting is False


def test_is_resting_sleeping_is_true_all_stages():
    for stage in (SleepStage.N1, SleepStage.N2, SleepStage.N3, SleepStage.REM, None):
        mind = _rest_mind(sleeping=True, stage=stage)
        assert mind.is_resting is True, f"sleeping in {stage} must rest"


def test_is_resting_meditating_is_true():
    assert _rest_mind(meditating=True).is_resting is True


def test_is_resting_hypnagogia_is_true():
    """The theta descent is a rest state — 'in theta' means in the drift."""
    mind = _rest_mind(hypnagogic=HypnagogicState(progress=0.4))
    assert mind.is_resting is True


def test_is_resting_meditation_is_not_hypnagogic():
    """Meditation suppresses the hypnagogic read but still rests."""
    mind = _rest_mind(meditating=True, hypnagogic=HypnagogicState(progress=0.4))
    assert mind.is_hypnagogic is False
    assert mind.is_resting is True


# ======================================================================
# The urge gate — nothing admitted while she rests
# ======================================================================


def _volition_mind(sleeping=False, meditating=False, hypnagogic=None, stage=None):
    """A bare Mind — the composite the gate path reads."""
    from Self_World.Python.mind import Mind

    mind = Mind.__new__(Mind)
    mind._is_sleeping = sleeping
    mind._is_meditating = meditating
    mind.inner_life = SimpleNamespace(
        sleep_cycle=SimpleNamespace(current_stage=stage) if stage else None,
        current_hypnagogic=hypnagogic,
    )
    mind._get_current_posture = lambda: "normal"
    mind.brain_waves = lambda: SimpleNamespace(dominant=None)
    return mind


def test_ready_urges_hold_all_but_draw_while_sleeping():
    """Sleep holds every urge except draw — drawing is not blocked."""
    mind = _volition_mind(sleeping=True, stage=SleepStage.N2)
    assert mind._filter_ready_urges(["learn", "draw", "speech"]) == ["draw"]


def test_ready_urges_hold_all_but_draw_while_meditating():
    """Meditation holds every urge except draw."""
    mind = _volition_mind(meditating=True)
    assert mind._filter_ready_urges(["learn", "draw", "speech"]) == ["draw"]


def test_ready_urges_empty_while_hypnagogic():
    """In theta the urges build but almost nothing discharges — held
    for waking. Two stay open: the look urge in the awake-side drowsy
    window (_drowsy_eyes_open), where responsiveness persists through
    sleep onset, and draw, which the rest gate never blocks."""
    mind = _volition_mind(hypnagogic=HypnagogicState(progress=0.6))
    assert mind._filter_ready_urges(["learn", "look", "draw", "speech", "rest_eyes"]) == [
        "look",
        "draw",
    ]


def test_ready_urges_flow_when_awake():
    mind = _volition_mind()
    assert mind._filter_ready_urges(["learn", "speech"]) == ["learn", "speech"]


# ======================================================================
# The metronome rest gate — draw passes, the rest holds
# ======================================================================


def _metronome_mind(
    *,
    sleeping=False,
    meditating=False,
    hypnagogic=None,
    stage=None,
    daemon_asleep=False,
    suppress=False,
    teaching=False,
):
    """A bare Mind carrying the state the metronome volition gate reads."""
    mind = _volition_mind(
        sleeping=sleeping,
        meditating=meditating,
        hypnagogic=hypnagogic,
        stage=stage,
    )
    mind._daemon_phase_asleep = daemon_asleep
    mind._suppress_volition = suppress
    mind._is_teaching = teaching
    mind._running = True
    mind._wake_time = 0.0
    mind._volition_context = lambda: {}
    for name in (
        "_advance_deferred_state",
        "_advance_post_conversation_state",
        "_advance_sleep_housekeeping",
        "_advance_volitional_state",
    ):
        setattr(mind, name, lambda: None)
    mind.volition = SimpleNamespace(tick=Mock(return_value=[]), consume=Mock())
    mind._act_on_volition = Mock(side_effect=lambda ready: ready)
    return mind


def test_metronome_rest_gate_lets_draw_fire_while_sleeping():
    """The metronome no longer drops draw at the rest gate during sleep."""
    mind = _metronome_mind(sleeping=True, stage=SleepStage.N2)
    mind.volition.tick.return_value = ["draw", "learn", "speech"]

    mind._cycle_volition()

    mind.volition.tick.assert_called_once_with({})
    mind._act_on_volition.assert_called_once_with(["draw"])
    mind.volition.consume.assert_called_once_with("draw")


def test_metronome_rest_gate_lets_draw_fire_while_meditating():
    mind = _metronome_mind(meditating=True)
    mind.volition.tick.return_value = ["draw", "learn"]

    mind._cycle_volition()

    mind._act_on_volition.assert_called_once_with(["draw"])
    mind.volition.consume.assert_called_once_with("draw")


def test_metronome_rest_gate_lets_draw_fire_when_body_is_asleep():
    """A desynced body sleep still lets draw through the rest gate."""
    mind = _metronome_mind(daemon_asleep=True)
    mind.volition.tick.return_value = ["draw", "speech"]

    mind._cycle_volition()

    mind._act_on_volition.assert_called_once_with(["draw"])


def test_metronome_rest_gate_lets_draw_fire_through_sleep_suppression():
    """Sleep keeps the hypnagogic suppression latch, but draw still passes."""
    mind = _metronome_mind(sleeping=True, suppress=True)
    mind.volition.tick.return_value = ["draw", "speech"]

    mind._cycle_volition()

    mind._act_on_volition.assert_called_once_with(["draw"])
    mind.volition.consume.assert_called_once_with("draw")


def test_metronome_rest_gate_holds_non_draw_urges():
    mind = _metronome_mind(sleeping=True, stage=SleepStage.N2)
    mind.volition.tick.return_value = ["learn", "speech", "look"]

    mind._cycle_volition()

    mind._act_on_volition.assert_not_called()
    mind.volition.consume.assert_not_called()


def test_metronome_still_holds_draw_while_awake_suppressed():
    """Waking suppression is not rest: draw stays held with everything else."""
    mind = _metronome_mind(suppress=True)
    mind.volition.tick.return_value = ["draw"]

    mind._cycle_volition()

    mind.volition.tick.assert_not_called()
    mind._act_on_volition.assert_not_called()


def test_metronome_still_holds_draw_while_teaching():
    mind = _metronome_mind(sleeping=True, teaching=True)
    mind.volition.tick.return_value = ["draw"]

    mind._cycle_volition()

    mind.volition.tick.assert_not_called()


def test_draw_act_passes_rest_suppression_while_sleeping():
    """The act path agrees with the metronome: draw passes rest suppression."""
    mind = _metronome_mind(sleeping=True, suppress=True)
    mind.volition = SimpleNamespace(
        get=lambda name: SimpleNamespace(value=1.0),
        consume=Mock(),
    )
    acted = []
    del mind._act_on_volition
    mind._perform_draw = lambda: acted.append("draw")

    assert mind._act_on_volition(["draw", "speech"]) == ["draw"]
    assert acted == ["draw"]


def test_suppressed_draw_stays_blocked_when_awake():
    mind = _metronome_mind(suppress=True)
    mind.volition = SimpleNamespace(get=lambda name: SimpleNamespace(value=1.0))
    acted = []
    del mind._act_on_volition
    mind._perform_draw = lambda: acted.append("draw")

    assert mind._act_on_volition(["draw"]) == []
    assert acted == []


def test_channel_hearing_paused_while_resting():
    """_hear_channel returns without emitting or replying while she rests —
    a channel message must not rouse a meditating mind."""
    mind = _volition_mind(meditating=True)
    emitted = []
    mind._emit_live_thought = lambda kind, text, **kw: emitted.append((kind, text))
    responded = []
    mind.respond = lambda text: responded.append(text) or "answer"
    mind._channel_addressed = lambda text, msg: True
    mind._running = True
    mind._public_share = lambda text: None
    mind._hear_channel("someone", "hey genesis", {})
    assert emitted == [] and responded == []


def test_channel_hearing_flows_when_awake():
    mind = _volition_mind()
    heard = []
    mind._emit_live_thought = lambda kind, text, **kw: heard.append(kind)
    mind._channel_addressed = lambda text, msg: False  # not addressed — no reply
    mind._hear_channel("someone", "weather is nice", {})
    assert heard == ["heard"]


# ======================================================================
# Resume precedence — rest beats delayed resume timers
# ======================================================================


def _full_mind(data_dir: str):
    """A real Mind with no daemon client — state flags set directly."""
    from Self_World.Python.mind import Mind

    return Mind(os.path.join(data_dir, "genesis.sock"))


def test_resume_background_holds_during_hypnagogia():
    """Mid-descent: learners and volition stay held; inner life runs —
    it owns the descent itself."""
    with tempfile.TemporaryDirectory() as data_dir:
        mind = _full_mind(data_dir)
        mind.inner_life._hypnagogic = HypnagogicState(progress=0.5)
        assert mind.is_hypnagogic and mind.is_resting

        mind.brain.frontal.self_learner.pause()
        mind.inner_life.pause()
        mind._resume_background()

        assert mind.brain.frontal.self_learner._paused, "learner stays held through the descent"
        assert not mind.inner_life._paused, "inner life resumes — it owns the descent"
        assert mind._suppress_volition, "volition stays held through the descent"


def test_resume_background_releases_after_descent_aborts():
    """Descent over, still awake: the normal resume path restores all."""
    with tempfile.TemporaryDirectory() as data_dir:
        mind = _full_mind(data_dir)
        mind._last_interaction_time = 0.0  # conversation focus elapsed
        mind.brain.frontal.self_learner.pause()
        mind.brain.frontal.self_learner.pause()
        mind._suppress_volition = True

        mind._resume_background()

        assert not mind.brain.frontal.self_learner._paused
        assert not mind.brain.frontal.self_learner._paused
        assert not mind._suppress_volition


def test_n1_sleep_is_not_roused():
    """Asleep on N1: wake_if_asleep leaves her under — she answers
    from inside the state (respond proceeds) rather than waking."""
    with tempfile.TemporaryDirectory() as data_dir:
        mind = _full_mind(data_dir)
        mind._is_sleeping = True
        mind.inner_life._sleep_cycle = SimpleNamespace(current_stage=SleepStage.N1)
        assert mind.is_hypnagogic
        assert mind.wake_if_asleep() is False
        assert mind._is_sleeping, "still flagged asleep — not roused"


def test_established_sleep_wakes_on_interaction():
    """N2+ is established sleep — a user at the prompt rouses her."""
    with tempfile.TemporaryDirectory() as data_dir:
        mind = _full_mind(data_dir)
        mind._is_sleeping = True
        mind.inner_life._sleep_cycle = SimpleNamespace(current_stage=SleepStage.N2)
        assert not mind.is_hypnagogic
        # wake() itself needs the body; stub it to prove the path is taken.
        woken = []

        def _wake(user_initiated=False):
            woken.append(user_initiated)
            mind._is_sleeping = False

        mind.wake = _wake
        assert mind.wake_if_asleep() is True
        assert woken == [True]
