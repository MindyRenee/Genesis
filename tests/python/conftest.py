"""Pytest configuration for Genesis tests.

Adds the repository root to ``sys.path`` so the world packages
(``Self_World.Python.*``, ``Inner_World.Python.*``,
``Outer_World.Python.*``) and the support packages (``eval``) are
importable without each test file manipulating ``sys.path`` itself.
This keeps test imports at the top of the file (no E402 violations)
while preserving the same import behavior.
"""

import os
import sys
from unittest.mock import Mock as _Mock

import pytest

# unittest.mock consumes ``.side_effect`` inside its call machinery —
# invisible to the dead-code scan, which would otherwise report every
# ``mock.side_effect = ...`` assignment in the suite as a dead
# attribute. This read marks the protocol attribute live (the scan
# tracks attribute names globally across the tree).
_mock_probe = _Mock()
assert _mock_probe.side_effect is None

# Insert the repo root so the whole tree is importable. The worlds
# are dotted packages under it — ``World/Python/<module>``.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Some tests also need the scripts/ directory on the path (e.g.
# test_recovery_scripts loads the recovery tools). The scripts/
# directory lives at the project root, not under python/.
_SCRIPTS_DIR = os.path.join(_PROJECT_ROOT, "scripts")
if os.path.isdir(_SCRIPTS_DIR) and _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)


def pytest_configure(config):  # noqa: V103 — pytest_configure — pytest calls hooks by name
    """Register custom marks."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )


@pytest.fixture(autouse=True)  # noqa: V103 — autouse fixture — pytest instantiates by name
def connected_sensors(monkeypatch):
    """Run the suite with every sensor connected.

    Genesis runs with CPU load and silicon temperature disconnected by
    default (``emotional_regulator``): those thresholds were calibrated
    against other hardware and misread this machine. But most of the
    body layer's logic — how the process and hardware stress layers
    compose, how a stale reading decays, that neither merge clobbers
    the other — is only observable when readings actually arrive.
    Without this, those tests silently asserted against fields the
    disconnected path pins to zero, which is how six of them came to
    fail on a change that never touched the code they cover.

    Pinning the connected path here keeps them guarding what they were
    written to guard. Tests for the disconnected behaviour set
    ``GENESIS_DISCONNECTED_SENSORS`` themselves, so both paths stay
    covered.
    """
    monkeypatch.setenv("GENESIS_DISCONNECTED_SENSORS", "none")


@pytest.fixture(autouse=True)  # noqa: V103 — autouse fixture — pytest instantiates by name
def reset_core_affect():
    """Run every test with the organism's standing affect at rest.

    ``sentiment._CORE_AFFECT`` is module-global body state: the
    prefrontal turn driver writes it from the body's neurochemical
    summary each turn, and it is the appraisal fold's initial
    condition. A test that exercises that path leaves the residue in
    the module global, so a later neutral probe ("the table is
    brown") appraises the *previous* test's body instead of a resting
    one — order-dependent sentiment reads.

    The learned lexicon gets the same treatment in
    ``learned_sentiment``; the standing state needs it autouse
    because the tests that pollute it never touch that fixture.
    Resetting on both sides keeps a test's own baseline honest and
    stops the leak propagating.
    """
    from Self_World.Python.limbic_system.sentiment import set_core_affect

    set_core_affect(0.0, 0.0)
    try:
        yield
    finally:
        set_core_affect(0.0, 0.0)


# Genesis has no seed sentiment lexicon: sentiment is learned through
# interaction (``sentiment.learn_sentiment``), not shipped as a table.
# Tests of the sentiment *logic* — negation, intensifiers, dimishers,
# contrastive conjunction, accumulation — still need words of known
# valence, so they teach the words first through the same public API a
# real interaction would use. Neutral-probe words ("brown", "blue",
# "table") are deliberately absent so "unknown stays unknown" remains
# testable.
_POSITIVE_TESTS = {
    "good": 2.0,
    "great": 3.0,
    "wonderful": 3.0,
    "excellent": 3.0,
    "amazing": 3.0,
    "awesome": 3.0,
    "love": 3.0,
    "like": 1.5,
    "happy": 2.7,
    "glad": 2.3,
    "kind": 1.8,
    "better": 2.0,
    "best": 3.0,
    "content": 1.6,
    "thankful": 2.3,
    "cheerful": 2.2,
    "satisfied": 2.1,
    "confident": 2.0,
    "optimistic": 2.2,
    "serene": 2.2,
    "joy": 2.8,
    "joyful": 2.8,
    "helpful": 2.0,
    "nice": 1.8,
    "fine": 1.0,
    "calm": 1.3,
    "hope": 1.8,
    "proud": 2.5,
    "excited": 2.8,
    "relieved": 2.0,
    "grateful": 2.5,
}

_NEGATIVE_TESTS = {
    "bad": -2.0,
    "terrible": -3.0,
    "awful": -2.8,
    "horrible": -3.0,
    "hate": -3.2,
    "wrong": -2.0,
    "broken": -2.3,
    "stupid": -2.5,
    "stress": -1.6,
    "stressed": -2.2,
    "stressful": -2.2,
    "anxious": -2.3,
    "worry": -1.8,
    "upset": -2.1,
    "lonely": -2.2,
    "afraid": -2.0,
    "nervous": -2.0,
    "miserable": -3.0,
    "hopeless": -2.8,
    "overwhelmed": -2.3,
    "exhausted": -2.3,
    "frustrated": -2.5,
    "sad": -2.3,
    "unhappy": -2.3,
    "angry": -2.5,
    "slow": -1.3,
    "confusing": -1.8,
    "confused": -1.8,
    "pain": -2.0,
    "hurt": -2.0,
    "ugly": -2.0,
    "disappointing": -2.5,
    "tired": -1.5,
    "boring": -2.0,
    "worse": -2.0,
    "worst": -3.0,
    "problem": -1.8,
    "distress": -2.5,
}


@pytest.fixture  # noqa: V103 — fixture — pytest instantiates by parameter name / usefixtures
def learned_sentiment():
    """Teach a test vocabulary of sentiment words, then clean up.

    Yields the ``learn_sentiment`` callable so a test can teach
    additional words of its own. The learned lexicon is module-global,
    so it is cleared on teardown to keep tests independent.
    """
    from Self_World.Python.limbic_system.sentiment import (
        LEARNED_LEXICON,
        learn_sentiment,
    )

    for word, score in {**_POSITIVE_TESTS, **_NEGATIVE_TESTS}.items():
        learn_sentiment(word, score)
    try:
        yield learn_sentiment
    finally:
        LEARNED_LEXICON.clear()


# Likewise the verb inventory is learned (``morphology.register_learned_verb``)
# rather than seeded. Comprehension uses verb knowledge to decide whether
# an inflected word is a predicate, so tests that assert on parsed
# predicates must first teach the verbs they exercise.
_TEST_VERBS = (
    # Auxiliaries only. Copulas ("be", "is", ...) are deliberately NOT
    # taught here: the parser already carries them in _COPULAR_VERBS, and
    # registering "be" as a learned verb makes "reach 12 ..." parse as
    # subject="reach 12" instead of an imperative, which breaks the
    # quantity-intake tests.
    "do",
    "does",
    "did",
    "done",
    "have",
    "has",
    "had",
    "will",
    "would",
    "shall",
    "should",
    "can",
    "could",
    "may",
    "might",
    # relation verbs
    "cause",
    "enable",
    "lead",
    "create",
    "produce",
    "harm",
    "prevent",
    "stop",
    "contradict",
    "depend",
    "require",
    "emerge",
    "relate",
    "connect",
    "resemble",
    "contain",
    "include",
    "accept",
    "fit",
    "support",
    "affect",
    "form",
    "define",
    "belong",
    # common action verbs
    "say",
    "tell",
    "know",
    "see",
    "look",
    "think",
    "feel",
    "go",
    "come",
    "make",
    "take",
    "give",
    "find",
    "want",
    "use",
    "try",
    "help",
    "turn",
    "move",
    "hold",
    "bring",
    "keep",
    "let",
    "get",
    "become",
    "leave",
    "return",
    "start",
    "work",
    "play",
    "live",
    "believe",
    "learn",
    "remember",
    "understand",
    "choose",
    "open",
    "close",
    "read",
    "write",
    "speak",
    "talk",
    "hear",
    "listen",
    "ask",
    "answer",
    "call",
    "walk",
    "run",
    "eat",
    "drink",
    "sleep",
    "wake",
    "dream",
    "put",
    "bite",
    "reach",
    "sort",
    "count",
    "like",
    "love",
    "hate",
    "change",
    "grow",
    "build",
    "make",
)


@pytest.fixture  # noqa: V103 — fixture — pytest instantiates by parameter name / usefixtures
def learned_verbs():
    """Teach a test vocabulary of verb base forms, then clean up."""
    from Self_World.Python.temporal_lobe.morphology import (
        _LEARNED_VERBS,
        register_learned_verb,
    )

    for base in _TEST_VERBS:
        register_learned_verb(base)
    try:
        yield register_learned_verb
    finally:
        _LEARNED_VERBS.clear()
