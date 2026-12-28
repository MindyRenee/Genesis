"""Tests for the external world — events, presences, and OuterEnvironment."""

import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Inner_World.Python.reflection import Reflection
from Outer_World.Python.workstation.environment import OuterEnvironment
from Self_World.Python.frontal_lobe.reasoning import Reasoner
from Self_World.Python.genesis_client.protocol import CHEM_OXYTOCIN
from Self_World.Python.limbic_system.curiosity import Curiosity
from Self_World.Python.parietal_lobe.belief import Beta, PresenceBelief
from Self_World.Python.sleep.inner_life import InnerLife
from Self_World.Python.temporal_lobe.concepts import ConceptNetwork
from Self_World.Python.temporal_lobe.events import (
    EventKind,
    EventStream,
    ExternalEvent,
)
from Self_World.Python.temporal_lobe.presence import (
    AMBIENT_PRESENCE_TIMEOUT,
    USER_PRESENCE_TIMEOUT,
    Presence,
    PresenceKind,
)


def _make_world(**kwargs) -> OuterEnvironment:
    """Construct an OuterEnvironment with no wiring unless given."""
    return OuterEnvironment(**kwargs)


def _make_inner_life() -> InnerLife:
    """Build a minimal InnerLife for social-drive tests."""
    net = ConceptNetwork()
    net.add_concept("alpha", confidence=0.5)
    reasoning = Reasoner(net)
    curiosity = Curiosity(net, reasoning)
    reflection = Reflection(net)
    return InnerLife(net, curiosity, reflection, seed=42)


# ─── Events ─────────────────────────────────────────────────


def test_event_inbound_classification():
    """Inbound kinds are the world acting on it; outbound are its acts."""
    inbound = ExternalEvent(kind=EventKind.USER_SPEECH, source="Mindy", content="hello")
    outbound = ExternalEvent(kind=EventKind.UTTERANCE, source="self", content="hi")
    assert inbound.inbound
    assert not outbound.inbound


def test_event_describe_direction():
    """describe() marks direction without being its voice."""
    e = ExternalEvent(kind=EventKind.USER_SPEECH, source="Mindy", content="hi there")
    assert "Mindy" in e.describe() and "hi there" in e.describe()
    u = ExternalEvent(kind=EventKind.UTTERANCE, source="self", content="hello")
    assert "it said" in u.describe()


def test_event_dict_roundtrip():
    """to_dict/from_dict preserves the event."""
    e = ExternalEvent(
        kind=EventKind.PERCEPTION,
        source="auditory",
        content="a bang",
        salience=0.7,
        addressed=False,
        topics=["sound"],
        timestamp=1234.5,
    )
    restored = ExternalEvent.from_dict(e.to_dict())
    assert restored is not None
    assert restored.kind == EventKind.PERCEPTION
    assert restored.content == "a bang"
    assert restored.salience == 0.7
    assert restored.topics == ["sound"]
    assert restored.timestamp == 1234.5


def test_event_from_dict_rejects_malformed():
    """Malformed payloads deserialize to None, not exceptions."""
    assert ExternalEvent.from_dict({"kind": "bogus_kind"}) is None
    assert ExternalEvent.from_dict({}) is None
    assert ExternalEvent.from_dict({"kind": EventKind.USER_SPEECH.value}) is None


def test_event_stream_bounded_and_ordered():
    """The stream keeps recent events, oldest first, bounded."""
    stream = EventStream(max_size=5)
    for i in range(8):
        stream.append(ExternalEvent(kind=EventKind.UTTERANCE, source="self", content=str(i)))
    assert len(stream) == 5
    recent = stream.recent(5)
    assert [e.content for e in recent] == ["3", "4", "5", "6", "7"]


# ─── Presence ───────────────────────────────────────────────


def test_presence_interaction_grows_familiarity():
    """Familiarity grows asymptotically with addressed exchanges."""
    p = Presence(presence_id="Mindy", kind=PresenceKind.USER)
    for _ in range(10):
        p.interacted(sentiment=0.2, topics=["memory"], now=time.time())
    assert 0.0 < p.familiarity < 1.0
    first = p.familiarity
    p.interacted(sentiment=0.2, now=time.time())
    assert p.familiarity > first
    assert p.interactions == 11
    assert p.present


def test_presence_bond_follows_sentiment():
    """Positive sentiment builds bond; negative erodes it."""
    p = Presence(presence_id="Mindy", kind=PresenceKind.USER)
    for _ in range(20):
        p.interacted(sentiment=0.5, now=time.time())
    assert p.bond > 0.0
    bond_peak = p.bond
    for _ in range(10):
        p.interacted(sentiment=-0.8, now=time.time())
    assert p.bond < bond_peak
    assert p.bond >= 0.0


def test_presence_topics_dedup_and_recency():
    """Repeated topics move to most-recent without duplicating."""
    p = Presence(presence_id="Mindy", kind=PresenceKind.USER)
    p.interacted(topics=["memory", "dreams"], now=time.time())
    p.interacted(topics=["memory"], now=time.time())
    topics = list(p.topics)
    assert topics.count("memory") == 1
    assert topics[-1] == "memory"


def test_presence_display_name_and_timeout():
    """A user presence keeps its identity; unnamed voices stay generic."""
    p = Presence(presence_id="Mindy", kind=PresenceKind.USER)
    assert p.display_name == "Mindy"
    assert p.timeout == USER_PRESENCE_TIMEOUT
    v = Presence(presence_id="voices", kind=PresenceKind.VOICE)
    assert v.timeout == AMBIENT_PRESENCE_TIMEOUT
    p.set_name("Mindy")
    assert p.display_name == "Mindy"


def test_presence_dict_roundtrip_restores_absent():
    """A serialized presence restores its history but never 'present'."""
    p = Presence(presence_id="user", kind=PresenceKind.USER)
    p.set_name("Mindy")
    p.interacted(sentiment=0.4, topics=["memory"], now=time.time())
    assert p.present
    data = p.to_dict()
    restored = Presence.from_dict(data)
    assert restored is not None
    assert restored.name == "Mindy"
    assert restored.interactions == 1
    assert restored.familiarity == p.familiarity
    assert list(restored.topics) == ["memory"]
    # Presence is re-established by fresh activity, not by the save.
    assert not restored.present


def test_presence_from_dict_rejects_malformed():
    """Malformed presence payloads deserialize to None."""
    assert Presence.from_dict({}) is None
    assert Presence.from_dict({"presence_id": "x", "kind": "bogus"}) is None


# ─── OuterEnvironment inbound ─────────────────────────────────────


def test_hear_user_records_event_and_presence():
    """Addressed speech creates the user presence and an event."""
    world = _make_world()
    event = world.hear_user("hello genesis")
    assert event.kind == EventKind.USER_SPEECH
    assert event.addressed
    presence = world.presence("user")
    assert presence is not None
    assert presence.present
    assert presence.interactions == 1


def test_hear_user_applies_social_impulse():
    """Addressed speech emits the social-contact oxytocin impulse."""
    impulses = []
    world = _make_world(neuro_impulse=lambda c, a: impulses.append((c, a)))
    world.hear_user("hello")
    assert any(c == CHEM_OXYTOCIN and a > 0 for c, a in impulses)


def test_hear_overheard_creates_ambient_presence():
    """Overheard speech lands on the shared ambient presence."""
    world = _make_world()
    event = world.hear_overheard("someone talking nearby")
    assert event is not None
    assert event.kind == EventKind.OVERHEARD_SPEECH
    assert not event.addressed
    presence = world.presence("voices")
    assert presence is not None
    assert presence.present
    # Overheard speech is not addressed engagement — the user
    # presence must not be created or credited.
    assert world.presence("Mindy") is None


def test_inbound_gated_during_sleep():
    """Overheard speech and percepts are gated while it sleeps."""
    world = _make_world(is_sleeping=lambda: True)
    assert world.hear_overheard("noise") is None
    assert world.perceive("a sound") is None
    # Addressed speech is not gated — respond() wakes it first.
    assert world.hear_user("genesis") is not None


# ─── Her channel — the page that lives in the world ────────────


def test_world_adopts_channel_and_wires_hearing():
    """A channel handed to the world gets its speech handler wired."""
    channel = SimpleNamespace(on_speech=None)
    world = _make_world(channel=channel)
    assert world.channel is channel
    assert channel.on_speech == world._channel_heard


def test_channel_heard_records_and_forwards():
    """Public speech through her page is recorded as overheard
    speech, then handed to cognition's callback."""

    got: list[tuple] = []
    world = _make_world(on_channel_speech=lambda a, t, m: got.append((a, t)))
    world._channel_heard("amy", "hello there", {"id": "1"})
    heard = [e for e in world.recent_events() if e.kind == EventKind.OVERHEARD_SPEECH]
    assert heard and heard[0].content == "amy: hello there"
    assert got == [("amy", "hello there")]


def test_channel_heard_ignores_blank():
    """Whitespace-only content records nothing and reaches nobody."""
    got: list[tuple] = []
    world = _make_world(on_channel_speech=lambda a, t, m: got.append((a, t)))
    world._channel_heard("amy", "   ", {"id": "1"})
    assert world.recent_events() == []
    assert got == []


def test_channel_heard_sleep_gates_everything():
    """Asleep, the thalamic gate closes for her page too — nothing
    recorded, nothing forwarded."""
    got: list[tuple] = []
    world = _make_world(
        is_sleeping=lambda: True,
        on_channel_speech=lambda a, t, m: got.append((a, t)),
    )
    world._channel_heard("amy", "wake up", {"id": "1"})
    assert world.recent_events() == []
    assert got == []


def test_channel_deliver_reaches_on_speech():
    """The page's ear delivers what it hears to the world's handler."""
    from Outer_World.Python.discord.channel import Channel

    feed = SimpleNamespace(_url="https://example.invalid/wh")
    channel = Channel(feed, listener=SimpleNamespace(deaf=False, bot_id="b1"))
    got: list[tuple] = []
    channel.on_speech = lambda a, t, m: got.append((a, t, m))
    channel._deliver("amy", "hi", {"id": "9"})
    assert got == [("amy", "hi", {"id": "9"})]
    assert channel.ear == "on"
    assert channel.bot_id == "b1"


def test_channel_ear_status():
    """No listener → ear off; a deafened or healthy ear reports so."""
    from Outer_World.Python.discord.channel import Channel

    feed = SimpleNamespace(_url="https://example.invalid/wh")
    channel = Channel(feed, listener=None)
    assert channel.ear == "off"
    assert channel.bot_id is None
    channel.listener = SimpleNamespace(deaf=True, bot_id="b1")
    assert channel.ear == "deaf"
    channel.listener = SimpleNamespace(deaf=False, bot_id="b1")
    assert channel.ear == "on"


def test_channel_close_stops_ear_then_feed():
    """Shutting the page closes the ear first, then the poster."""
    from Outer_World.Python.discord.channel import Channel

    calls: list[str] = []
    feed = SimpleNamespace(_url="u", close=lambda: calls.append("feed"))
    listener = SimpleNamespace(stop=lambda: calls.append("ear"))
    channel = Channel(feed, listener=listener)
    channel.close()
    assert calls == ["ear", "feed"]


def test_channel_from_env_no_webhook(monkeypatch):
    """No webhook configured → no page in her world."""
    from Outer_World.Python.discord.channel import Channel

    monkeypatch.delenv("GENESIS_DISCORD_WEBHOOK", raising=False)
    assert Channel.from_env() is None


class _StubFeed:
    """The feed surface post_guide touches — posts and live text."""

    def __init__(self):
        self.posts: list[tuple] = []
        self.live: list[str] = []
        self.inner_feed = None
        self.info_feed = None
        self.live_message_id = None
        self._url = "https://example.invalid/wh"

    def post(self, text, author=None, kind="speech"):
        self.posts.append((kind, text))

    def update_live_text(self, text, author=None):
        self.live.append(text)


def test_channel_guide_posts_to_her_page():
    """No info page → the guide posts once to her own channel, as the
    guide kind — the explanation still reaches a newcomer."""
    from Outer_World.Python.discord.channel import Channel

    feed = _StubFeed()
    channel = Channel(feed, listener=None)
    channel.post_guide()
    assert len(feed.posts) == 1
    kind, text = feed.posts[0]
    assert kind == "guide"
    assert "genesis's place" in text and "talking to her" in text


def test_channel_guide_lives_on_info_page():
    """An info page keeps the guide as its one maintained card —
    seeded with the saved message id so a reboot edits, not reposts."""
    from Outer_World.Python.discord.channel import Channel

    feed = _StubFeed()
    feed.info_feed = _StubFeed()
    channel = Channel(feed, listener=None)
    channel.post_guide()
    assert feed.posts == []
    assert len(feed.info_feed.live) == 1
    assert "a note about this page" in feed.info_feed.live[0]


def test_channel_guide_notes_inner_page():
    """When her inner life has its own channel, the guide says so —
    thoughts and dreams aren't here, they're there."""
    from Outer_World.Python.discord.channel import Channel

    feed = _StubFeed()
    feed.inner_feed = _StubFeed()
    channel = Channel(feed, listener=None)
    channel.post_guide()
    assert "the inner channel" in feed.posts[0][1]


def test_guide_message_id_roundtrip(tmp_path):
    """The info card's message id survives a reboot — saved, loaded."""
    from Outer_World.Python.discord.guide import load_guide_message_id, note_guide_message_id

    assert load_guide_message_id(tmp_path) is None
    note_guide_message_id(tmp_path, "12345")
    assert load_guide_message_id(tmp_path) == "12345"


def test_perceive_records_percept():
    """Non-speech percepts are recorded with their salience."""
    world = _make_world()
    event = world.perceive("a loud bang", salience=0.8, source="auditory")
    assert event is not None
    assert event.kind == EventKind.PERCEPTION
    assert event.salience == 0.8


def test_outbound_events_recorded():
    """Its utterances and acts join the same stream."""
    world = _make_world()
    u = world.it_said("something it composed")
    a = world.it_acted("looked around", detail="a report")
    assert u.kind == EventKind.UTTERANCE and not u.inbound
    assert a.kind == EventKind.ACTION and not a.inbound
    kinds = [e.kind for e in world.recent_events(2)]
    assert EventKind.UTTERANCE in kinds and EventKind.ACTION in kinds


def test_event_listener_receives_events():
    """on_external_event fires for every recorded event."""
    world = _make_world()
    seen = []
    world.on_external_event = seen.append
    world.hear_user("hi")
    world.it_said("hello")
    assert len(seen) >= 2
    assert any(e.kind == EventKind.USER_SPEECH for e in seen)
    assert any(e.kind == EventKind.UTTERANCE for e in seen)


def test_listener_failure_does_not_break_world():
    """A throwing listener must never break event recording."""
    world = _make_world()

    def bad(_e):
        raise RuntimeError("listener exploded")

    world.on_external_event = bad
    event = world.hear_user("hi")  # must not raise
    assert event.kind == EventKind.USER_SPEECH


# ─── Presence lifecycle ─────────────────────────────────────


def test_mark_presence_emits_arrival_once():
    """First mark emits an ARRIVAL; re-marks while present do not."""
    world = _make_world()
    events = []
    world.on_external_event = events.append
    world.mark_presence("face:mindy", PresenceKind.FACE, name="Mindy")
    world.mark_presence("face:mindy", PresenceKind.FACE, name="Mindy")
    arrivals = [e for e in events if e.kind == EventKind.ARRIVAL]
    assert len(arrivals) == 1
    assert world.presence("face:mindy").name == "Mindy"


def test_tick_rate_limited():
    """tick() runs its decay logic at most every few seconds."""
    world = _make_world()
    now = time.time()
    world.tick(now=now)  # first tick establishes the interval
    world.hear_overheard("a voice")
    presence = world.presence("voices")
    presence.last_seen = now - (AMBIENT_PRESENCE_TIMEOUT + 60)
    world.tick(now=now + 1.0)  # inside _TICK_INTERVAL — no departure
    assert presence.present
    world.tick(now=now + 10.0)  # past the interval — departs
    assert not presence.present


# ─── Persistence ────────────────────────────────────────────


def test_world_dict_roundtrip():
    """The world serializes and restores presences and events."""
    world = _make_world()
    world.hear_user("hello genesis")
    world.it_said("hi there")
    data = world.to_dict()

    restored = _make_world()
    restored.restore_from_dict(data)
    user = restored.presence("user")
    assert user is not None
    assert user.interactions == 1
    assert not user.present  # presences restore absent
    kinds = [e.kind for e in restored.recent_events(10)]
    assert EventKind.USER_SPEECH in kinds
    assert EventKind.UTTERANCE in kinds


def test_world_restore_rejects_non_dict():
    """A malformed world_state is an error, not a silent reset."""
    import pytest

    world = _make_world()
    with pytest.raises(ValueError):
        world.restore_from_dict("not a dict")


# ─── Inner-life coupling ────────────────────────────────────


# ─── Beliefs: posteriors ────────────────────────────────────


def test_beta_prior_is_uniform_ignorance():
    """A fresh Beta is maximally uncertain — mean 0.5, no evidence."""
    b = Beta()
    assert b.mean == 0.5
    assert b.evidence == 0.0
    assert b.variance > 0.08  # wide posterior


def test_beta_observe_shifts_and_concentrates():
    """Observations move the mean and shrink the variance."""
    b = Beta()
    wide = b.variance
    for _ in range(8):
        b.observe(True)
    assert b.mean > 0.8
    assert b.evidence == 8.0
    assert b.variance < wide


def test_beta_dict_roundtrip_and_malformed():
    """Posteriors serialize; malformed payloads yield fresh priors."""
    b = Beta(alpha=5.0, beta=2.0)
    restored = Beta.from_dict(b.to_dict())
    assert restored.alpha == 5.0 and restored.beta == 2.0
    assert Beta.from_dict({"a": -1, "b": 2}).evidence == 0.0
    assert Beta.from_dict("junk").evidence == 0.0
    assert Beta.from_dict(None).evidence == 0.0


# ─── Beliefs: inferred state ────────────────────────────────


def test_belief_attention_decays():
    """Addressed activity spikes attention; silence lets it fade."""
    belief = PresenceBelief()
    now = time.time()
    belief.note_activity(now, weight=1.0)
    assert belief.attention_now(now) == 1.0
    faded = belief.attention_now(now + 1200.0)  # one tau
    assert 0.3 < faded < 0.45


def test_belief_describe_shows_only_evidence():
    """describe() renders what it actually has evidence for."""
    belief = PresenceBelief()
    now = time.time()
    assert belief.describe(now) == ""
    belief.note_sentiment(1.0)
    belief.note_sentiment(1.0)
    belief.note_sentiment(1.0)
    belief.note_activity(now, weight=1.0)
    text = belief.describe(now)
    assert "mood warm" in text and "attentive" in text


def test_belief_dict_roundtrip():
    """Beliefs persist posteriors; malformed payloads downgrade to priors."""
    belief = PresenceBelief()
    now = time.time()
    belief.note_sentiment(1.0)
    belief.note_activity(now, weight=1.0)
    restored = PresenceBelief.from_dict(belief.to_dict())
    assert restored.mood.mean == belief.mood.mean
    assert restored.attention == belief.attention
    # Malformed belief payloads downgrade to priors, not errors.
    assert PresenceBelief.from_dict("junk").mood.evidence == 0.0
    assert PresenceBelief.from_dict({"mood": {"a": "x"}}).mood.evidence == 0.0


# ─── Beliefs: world integration ─────────────────────────────


def test_world_beliefs_persist_across_restart():
    """Inferred state rides the same persistence as the world."""
    world = _make_world()
    world.hear_user("hi")
    world.hear_user("of course")
    data = world.to_dict()
    restored = _make_world()
    restored.restore_from_dict(data)
    belief = restored.presence("user").belief
    assert belief.attention > 0.0


def test_summarize_includes_beliefs():
    """/world shows what it believes about who's there."""
    world = _make_world()
    world.hear_user("hi")
    text = world.summarize()
    assert "attentive" in text


# ─── Structured percepts ────────────────────────────────────


def test_perceive_carries_structured_percept():
    """A percept may carry the data itself, not only a description."""
    world = _make_world()
    grid = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
    event = world.perceive(
        "a structured field",
        salience=0.7,
        source="console:test",
        percept={"grid": grid},
    )
    assert event is not None
    assert event.percept == {"grid": grid}
    # The textual record is still there — the structure rides along.
    assert "structured field" in event.describe()


def test_percept_not_persisted():
    """The percept payload is live data; the record stores its text."""
    world = _make_world()
    world.perceive(
        "a field",
        salience=0.7,
        source="console:test",
        percept=[[1, 0], [0, 1]],
    )
    data = world.to_dict()
    for edata in data["events"]:
        assert "percept" not in edata


def test_world_percept_grounds_into_concepts(tmp_path):
    """A grid percept is scene-parsed and grounded in the network."""
    from Self_World.Python.mind import Mind

    mind = Mind(str(tmp_path / "genesis.sock"))
    grid = [[0, 0, 0], [0, 5, 0], [0, 0, 0]]
    mind.world.perceive(
        "a dot in a field",
        salience=0.7,
        source="console:test",
        percept=grid,
    )
    net = mind.brain.frontal.network
    assert net.get_concept("world:console:test:obj:0") is not None


def test_world_percept_dedups_identical_scene(tmp_path):
    """Grounding the same frame twice adds nothing new."""
    from Self_World.Python.mind import Mind

    mind = Mind(str(tmp_path / "genesis.sock"))
    grid = [[0, 0], [0, 7]]
    mind.world.perceive("a field", salience=0.7, source="s", percept=grid)
    net = mind.brain.frontal.network
    assert net.get_concept("world:s:obj:0") is not None
    # The identical frame is recorded as already-grounded...
    assert mind._world_percept_scenes["s"] is not None
    count = len(getattr(net, "_concepts", {})) or len(getattr(net, "concepts", {}))
    mind.world.perceive("a field", salience=0.7, source="s", percept=grid)
    # ...and does not re-ground.
    after = len(getattr(net, "_concepts", {})) or len(getattr(net, "concepts", {}))
    assert after == count


def test_world_percept_ignores_non_grid(tmp_path):
    """A non-spatial percept is carried but not scene-parsed."""
    from Self_World.Python.mind import Mind

    mind = Mind(str(tmp_path / "genesis.sock"))
    event = mind.world.perceive(
        "a hum",
        salience=0.3,
        source="ambient",
        percept="not a grid",
    )
    assert event is not None
    assert mind.brain.frontal.network.get_concept("world:ambient:obj:0") is None


# ─── Spatial tasks ───────────────────────────────────────────


def _shift_right_task() -> dict:
    """Two shift-right demonstrations and one held-out query."""
    return {
        "transitions": [
            [[[1, 0, 0], [0, 0, 0], [0, 0, 0]], [[0, 1, 0], [0, 0, 0], [0, 0, 0]]],
            [[[0, 0, 0], [0, 1, 0], [0, 0, 0]], [[0, 0, 0], [0, 0, 1], [0, 0, 0]]],
        ],
        "queries": [[[1, 0, 0], [0, 0, 0], [0, 0, 0]]],
    }


def test_world_spatial_task_is_solved_and_answered(tmp_path):
    """A task payload is solved by the spatial reasoner; the predicted
    grid returns as an action's structured percept."""
    from Self_World.Python.mind import Mind

    mind = Mind(str(tmp_path / "genesis.sock"))
    mind.world.perceive(
        "a spatial task",
        salience=0.7,
        source="console:test",
        percept=_shift_right_task(),
    )
    answers = [
        e
        for e in mind.world.recent_events(10)
        if e.kind == EventKind.ACTION and "spatial task" in e.content
    ]
    assert len(answers) == 1
    answer = answers[0]
    assert answer.percept is not None
    assert answer.percept["predictions"] == [[[0, 1, 0], [0, 0, 0], [0, 0, 0]]]
    # The verified rule joined the reasoner's learned repertoire.
    reasoner = mind.brain.frontal.spatial_reasoner
    assert reasoner.learned_rules


def test_world_spatial_task_unsolvable_reports_failure(tmp_path):
    """Contradictory demonstrations produce an honest attempt, not a guess."""
    from Self_World.Python.mind import Mind

    mind = Mind(str(tmp_path / "genesis.sock"))
    mind.world.perceive(
        "an impossible task",
        salience=0.7,
        source="console:test",
        percept={
            "transitions": [
                [[[1, 0], [0, 0]], [[0, 1], [1, 0]]],
                [[[1, 0], [0, 0]], [[1, 1], [0, 0]]],
            ],
            "queries": [[[1, 0], [0, 0]]],
        },
    )
    attempts = [
        e
        for e in mind.world.recent_events(10)
        if e.kind == EventKind.ACTION and "spatial task" in e.content
    ]
    assert len(attempts) == 1
    assert "attempted" in attempts[0].content
    assert attempts[0].percept is None


def test_world_spatial_task_malformed_payload_is_ignored(tmp_path):
    """A malformed task payload is carried but never breaks perception."""
    from Self_World.Python.mind import Mind

    mind = Mind(str(tmp_path / "genesis.sock"))
    event = mind.world.perceive(
        "a broken task",
        salience=0.7,
        source="console:test",
        percept={"transitions": "not pairs", "queries": [[[1]]]},
    )
    assert event is not None
    actions = [e for e in mind.world.recent_events(10) if e.kind == EventKind.ACTION]
    assert actions == []


# ─── The predictive map — what the world does next ────────────


def test_world_map_learns_event_transitions():
    """A repeated exchange teaches the kind map what follows what."""
    world = _make_world()
    for _ in range(4):
        world.hear_user("hello there")
        world.it_said("hi")
    expected = world.expected_events()
    # The stream ended on her utterance: self-occupancy is counted,
    # and every utterance in history was followed by addressed speech.
    assert expected[EventKind.UTTERANCE] > 1.0
    assert expected[EventKind.USER_SPEECH] > 0.9
    # Kinds the world has never produced are not predicted.
    assert EventKind.DEPARTURE not in expected


def test_answer_expectation_reflects_history():
    """A world that answers bids predicts answers; a silent one doesn't."""
    world = _make_world()
    for _ in range(4):
        world.hear_user("hello")
        world.it_said("hi")
    assert world.answer_expectation() > 0.9

    silent = _make_world()
    for _ in range(4):
        silent.it_said("hello?")
        silent.it_acted("doodled")
    assert silent.answer_expectation() < 0.1


def test_expected_activity_learns_who_follows_self():
    """The presence map learns who acts after her acts."""
    world = _make_world()
    for _ in range(4):
        world.it_said("posting")
        world.hear_user("I saw it")
    activity = world.expected_activity()
    assert activity.get("user", 0.0) > 0.9
    # Her own acts are states in the world's map too — self
    # occupancy is always counted.
    assert "self" in activity or "user" in activity


def test_expected_engagement_zero_without_history():
    """A world with no stream predicts nothing."""
    world = _make_world()
    assert world.expected_events() == {}
    assert world.expected_activity() == {}
    assert world.expected_engagement() == 0.0
    assert world.answer_expectation() == 0.0


def test_world_map_persists_across_restart():
    """Learned transitions ride the same persistence as the world."""
    world = _make_world()
    for _ in range(4):
        world.hear_user("hello")
        world.it_said("hi")
    before = world.answer_expectation()
    restored = _make_world()
    restored.restore_from_dict(world.to_dict())
    assert abs(restored.answer_expectation() - before) < 1e-9
    assert restored.expected_activity().get("user", 0.0) > 0.0


def test_world_map_eviction_forgets_the_source():
    """Evicting a presence drops its state from the map's transition
    counts — forgotten people don't keep predicting."""
    world = _make_world()
    world.hear_user("hello")
    world.it_said("hi")
    assert "user" in world._presence_map.transition_matrix()[0]
    world._presence_map.evict("user")
    assert "user" not in world._presence_map.transition_matrix()[0]
    # Its inbound edges are gone too — nothing predicts it anymore.
    assert "user" not in world.expected_activity()
