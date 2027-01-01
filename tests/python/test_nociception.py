"""Nociception — the error alarm her body feels.

Covers the single error funnel, end to end on real components:

- ``infrastructure.nociception.signal`` — per-site habituation, the
  tonic fault state (every report refreshes it, alarm or not),
  body registration, never raises.
- ``journal.record_error`` — caught exceptions reach the body, not
  just the journal.
- ``InteroceptiveRelay.relay_error`` — the unconditioned NE burst
  and the site conditioning, through the relay's real callables.
- ``Mind._body_error`` — amygdala conditioning, ACC ERN/FRN and
  caution, the thalamic volley. The daemon socket in these tests
  does not exist, so every daemon-facing arm runs its real failure
  path — the in-process anatomy (amygdala, ACC, thalamus) still
  answers.
"""

from __future__ import annotations

from Self_World.Python.infrastructure import nociception
from Self_World.Python.journal import CognitiveJournal, record_error, set_active
from Self_World.Python.mind import Mind


def setup_function():
    nociception.set_body(None)
    nociception._last_signal.clear()
    nociception._faults.clear()


def teardown_function():
    nociception.set_body(None)
    nociception._last_signal.clear()
    nociception._faults.clear()


def test_signal_without_body_is_dropped():
    assert nociception.signal("test.site", "boom") is False


def test_signal_delivers_to_body():
    seen = []
    nociception.set_body(lambda site, summary, severity: seen.append((site, summary, severity)))
    assert nociception.signal("test.site", "boom", severity=0.5) is True
    assert seen == [("test.site", "boom", 0.5)]


def test_signal_habituates_per_site():
    seen = []
    nociception.set_body(lambda site, summary, severity: seen.append(site))
    assert nociception.signal("a", "x") is True
    assert nociception.signal("a", "x") is False  # inside the window
    assert nociception.signal("b", "x") is True  # different site still lands
    assert len(seen) == 2


def test_habituated_signal_still_refreshes_fault_state():
    """The alarm gates, the injury doesn't: a fault that keeps
    firing stays active even while its re-alarm is suppressed."""
    nociception.set_body(lambda site, summary, severity: None)
    assert nociception.signal("flapping", "x") is True
    assert nociception.signal("flapping", "x") is False  # alarm gated
    assert nociception.distress() > 0.0
    assert "flapping" in nociception.active_sites()


def test_fault_state_expires():
    """A site heals: with no new reports the fault leaves the state
    and distress reads zero again."""
    nociception.set_body(lambda site, summary, severity: None)
    nociception.signal("mended", "x")
    assert nociception.distress() > 0.0
    nociception._FAULT_TTL_S = -1.0  # every recorded fault is already stale
    try:
        assert nociception.distress() == 0.0
        assert nociception.active_sites() == {}
    finally:
        nociception._FAULT_TTL_S = 90.0


def test_distress_compounds_across_sites():
    nociception.set_body(lambda site, summary, severity: None)
    nociception.signal("a", "x", severity=0.5)
    nociception.signal("b", "x", severity=0.5)
    # worst site 0.5 + 0.2 per additional site
    assert nociception.distress() == 0.7


def test_signal_never_raises_on_body_failure():
    def broken(site, summary, severity):
        raise RuntimeError("body is down")

    nociception.set_body(broken)
    assert nociception.signal("test.site", "boom") is False


def test_signal_clamps_severity():
    seen = []
    nociception.set_body(lambda site, summary, severity: seen.append(severity))
    nociception.signal("test.site", "boom", severity=99.0)
    assert seen == [1.0]
    assert nociception.active_sites()["test.site"] == 1.0


def test_record_error_reaches_the_body(tmp_path):
    seen = []
    nociception.set_body(lambda site, summary, severity: seen.append(site))
    journal = CognitiveJournal(tmp_path)
    set_active(journal)
    try:
        record_error("volition.safeguard", ValueError("kaput"))
    finally:
        set_active(None)
        journal.close()
    assert "volition.safeguard" in seen


def test_relay_error_fires_unconditioned_ne(tmp_path):
    """First contact hurts: ``relay_error`` pushes a severity-scaled
    NE burst on the lamina-I arm before any conditioning exists, and
    conditions the site on the real amygdala low road."""
    from Self_World.Python.brainstem.interoceptive_relay import InteroceptiveRelay
    from Self_World.Python.genesis_client.protocol import CHEM_NOREPINEPHRINE

    mind = Mind(str(tmp_path / "genesis.sock"))
    sent = []
    try:
        relay = InteroceptiveRelay(
            neuro_impulse=lambda chem, mag: sent.append((chem, mag)),
            get_levels=lambda: {},
            condition_cues=mind.regulator.condition_cues,
        )
        out = relay.relay_error("test.site", 1.0)

        # 0.1 * severity, unattenuated at level 0.
        assert sent == [(CHEM_NOREPINEPHRINE, 0.1)]
        assert out["threat_cues"] == ["error:test.site"]
        assert out["impulses"] == [(CHEM_NOREPINEPHRINE, 0.1)]

        # The site is now a conditioned cue on her real amygdala.
        amygdala = mind.brain.limbic.amygdala
        assert amygdala.net_aversive("error:test.site", "nociception") > 0.0
    finally:
        mind.journal.close()
        set_active(None)


def test_relay_sustain_tonic_ne_self_scales(tmp_path):
    """The condition, not the onset: ``sustain`` keeps a modest NE
    drive proportional to distress, attenuated by her live NE level
    — an already-aroused system absorbs less."""
    from Self_World.Python.brainstem.interoceptive_relay import InteroceptiveRelay
    from Self_World.Python.genesis_client.protocol import CHEM_NOREPINEPHRINE

    sent = []
    relay = InteroceptiveRelay(
        neuro_impulse=lambda chem, mag: sent.append((chem, mag)),
        get_levels=lambda: {"norepinephrine": 0.0},
    )
    relay.sustain(1.0)
    assert sent == [(CHEM_NOREPINEPHRINE, 0.01)]

    # Same distress, half the headroom left → half the push.
    sent.clear()
    relay._get_levels = lambda: {"norepinephrine": 0.5}
    relay.sustain(1.0)
    assert sent == [(CHEM_NOREPINEPHRINE, 0.005)]

    # Healed — nothing to sustain.
    sent.clear()
    relay.sustain(0.0)
    assert sent == []


def test_body_error_runs_the_real_anatomy(tmp_path):
    """``_body_error`` end to end through ``signal``: amygdala
    conditioning, ACC ERN/FRN and caution, a thalamic volley a real
    projection hears, and the fault state persisting — all on live
    components, dead daemon included."""
    from Self_World.Python.genesis_client.protocol import MODULE_METACOGNITION
    from Self_World.Python.thalamus.relay import KIND_NOCICEPTION

    mind = Mind(str(tmp_path / "genesis.sock"))
    heard = []
    mind.brain.thalamus.register(
        MODULE_METACOGNITION,
        lambda kind, payload: heard.append((kind, payload)),
    )
    nociception.set_body(mind._body_error)
    try:
        assert nociception.signal("test.site", "something broke", severity=1.0) is True

        # PBN→CeA — the real amygdala holds the site as aversive.
        amygdala = mind.brain.limbic.amygdala
        assert amygdala.net_aversive("error:test.site", "nociception") > 0.0

        # ACC — the real error monitor holds the event; caution rose
        # (post-error slowing) and theta was driven.
        monitor = mind.brain.frontal.error_monitor
        assert any(e.context == "nociception" for e in monitor.recent_errors)
        assert monitor.get_caution_level() > 0.0

        # Thalamus — the volley crossed the TRN gate and a real
        # projection heard it.
        assert heard and heard[0][0] == KIND_NOCICEPTION
        assert heard[0][1]["site"] == "test.site"

        # State, not event — the fault is active until it heals,
        # independent of any single alarm.
        assert nociception.distress() == 1.0
        assert nociception.active_sites() == {"test.site": 1.0}
    finally:
        mind.journal.close()
        set_active(None)


def test_body_error_survives_failed_conditioning(tmp_path):
    """A limbic failure must not stop the rest of the alarm — each
    arm is isolated, and the fault state still records."""
    from Self_World.Python.brainstem.interoceptive_relay import InteroceptiveRelay

    mind = Mind(str(tmp_path / "genesis.sock"))
    try:

        def limbic_down(cues, us, ctx):
            raise RuntimeError("limbic down")

        mind._interoceptive_relay = InteroceptiveRelay(
            neuro_impulse=lambda chem, mag: None,
            get_levels=lambda: {},
            condition_cues=limbic_down,
        )
        nociception.set_body(mind._body_error)

        nociception.signal("test.site", "boom")  # no raise
        assert nociception.distress() > 0.0
        # The ACC arm still recorded — failure is per-route.
        monitor = mind.brain.frontal.error_monitor
        assert any(e.context == "nociception" for e in monitor.recent_errors)
    finally:
        mind.journal.close()
        set_active(None)


def test_thalamus_projection_failure_does_not_break_post():
    """A broken subscriber must not fault the poster — the relay
    isolates handler exceptions by design."""
    from Self_World.Python.genesis_client.protocol import MODULE_METACOGNITION
    from Self_World.Python.thalamus.relay import KIND_NOCICEPTION, Thalamus

    relay = Thalamus()

    def broken(kind, payload):
        raise RuntimeError("projection down")

    relay.register(MODULE_METACOGNITION, broken)
    heard = []
    relay.register(MODULE_METACOGNITION, lambda kind, payload: heard.append(kind))

    task_id = relay.post(MODULE_METACOGNITION, KIND_NOCICEPTION, {"site": "x"}, drive=1.0)
    assert task_id
    assert heard == [KIND_NOCICEPTION]


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
