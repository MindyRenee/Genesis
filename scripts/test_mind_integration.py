"""Live-daemon integration test for the Genesis mind.

Starts a real genesis-daemon in an isolated temporary data directory,
connects the Python mind over IPC, runs the end-to-end assertions,
and shuts everything down. This is the only check that the Rust
daemon and the Python mind actually talk to each other.

It is deliberately a script, not a pytest test: it spawns processes
and must never run as part of the offline suite.

Run directly:
    python3 scripts/test_mind_integration.py

Or explicitly through pytest (requires a built daemon binary):
    pytest scripts/test_mind_integration.py -o addopts=''
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PYTHON_DIR = os.path.join(_PROJECT_ROOT, "python")
for _p in (_PYTHON_DIR, _PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from limbic_system.emotion import EmotionCategory  # noqa: E402

logger = logging.getLogger(__name__)


def find_daemon_binary() -> str | None:
    """Find daemon binary, or fail loudly rather than skip.

    This test is the only end-to-end check that the Rust daemon and the
    Python mind actually talk to each other. It previously returned
    None when no binary was present and the caller did a bare
    `return`, which pytest records as a PASS. The Python CI job never
    ran `cargo build`, so the binary was never present there and all
    eight assertions were skipped on every run — CI was green partly
    because the most valuable test in the suite did not execute.

    Now a missing binary is a failure unless the operator explicitly
    opts out with GENESIS_SKIP_DAEMON_TEST=1 (for a Python-only
    checkout, or a machine with no Rust toolchain).
    """
    candidates = [
        os.path.join(_PROJECT_ROOT, "target", "release", "genesis-daemon"),
        os.path.join(_PROJECT_ROOT, "target", "debug", "genesis-daemon"),
    ]
    for path in candidates:
        path = os.path.abspath(path)
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    if os.environ.get("GENESIS_SKIP_DAEMON_TEST") == "1":
        logger.info("  SKIP  daemon binary absent; skipping opted-out")
        return None
    raise AssertionError(
        "genesis-daemon binary not found in target/release or target/debug. "
        "This test is the only end-to-end check of the daemon<->mind "
        "integration, so it fails rather than silently passing. Build it "
        "with `cargo build --release`, or set GENESIS_SKIP_DAEMON_TEST=1 "
        "to opt out deliberately."
    )


def _run_mind_tests(mind) -> None:
    """Run the 8 integration test assertions against a live mind."""
    # Test 1: Greeting
    response = mind.respond("Hello, Genesis!")
    assert len(response) > 0, "greeting response empty"
    logger.info(f"  PASS  greeting: '{response[:50]}...'")

    # Test 2: Self-inquiry (how are you)
    response = mind.respond("How are you feeling?")
    # Its response is emergent from its concept network and emotional
    # state, so it may use different words than "feel"/"arousal" —
    # e.g. "neurochemistry", "good", "mind", "thinking", etc. It may
    # also produce an honest gap response ("Unable to respond
    # meaningfully") when it hasn't learned words for its state yet.
    # Accept any non-empty response that relates to its internal state
    # or its self-awareness of gaps in its understanding.
    # This assertion deliberately does NOT use a list of feeling words.
    # A fixed vocabulary is the wrong instrument for a response that is
    # emergent by design: it turns any new way of naming an internal
    # state into a test failure, which pressures her composition back
    # toward the words the test already happens to know. Genesis has
    # answered this same question with "excited" and with "Something in
    # me is driven - I'm eager, activated", and both are honest; only
    # the first was in the list.
    #
    # What is actually invariant is structural: a self-inquiry answer
    # refers to herself. That is a property of the speech act, not of
    # her emotional vocabulary, so it keeps its meaning as she learns
    # new words for how she feels.
    lower_resp = response.lower()
    gap_response = "unable to respond" in lower_resp
    # Word-boundary match so a sentence-initial "I" counts — "I feel
    # optimistic" is first-person even though " i " never appears.
    self_referential = bool(
        re.search(r"\bi\b", lower_resp)
        or "i'm" in lower_resp
        or re.search(r"\bme\b|\bmy\b|\bmyself\b", lower_resp)
    )
    assert len(response.strip()) > 0, "self-inquiry response empty"
    assert gap_response or self_referential, (
        f"self-inquiry response is neither an honest gap response nor "
        f"self-referential: '{response[:80]}'"
    )
    logger.info(f"  PASS  self-inquiry: '{response[:50]}...'")

    # Test 3: Identity question
    response = mind.respond("What are you?")
    assert "Genesis" in response or "artificial" in response.lower()
    logger.info(f"  PASS  identity: '{response[:50]}...'")

    # Test 4: Philosophy
    response = mind.respond("What is cognition?")
    assert len(response) > 30, "philosophy response too short"
    logger.info(f"  PASS  philosophy: '{response[:50]}...'")

    # Test 5: Status
    status = mind.status()
    assert status["running"] is True
    assert status["interactions"] == 4
    logger.info(f"  PASS  status: phase={status['phase']}, emotion={status['emotion']}")

    # Test 6: Introspection
    introspection = mind.introspect()
    assert "Intent" in introspection or "intent" in introspection.lower()
    logger.info(f"  PASS  introspection: '{introspection[:50]}...'")

    # Test 7: Emotional state changed
    # Derived from the enum rather than a hand-written list. The list
    # had rotted in both directions: it still asserted "active" and
    # "calm", which are not labels at all, while omitting eight that are
    # — including `drowsy`, which is what a freshly-started mind
    # actually reports, so this assertion failed on a correct system.
    emotion = mind.feel()
    valid_labels = {category.value for category in EmotionCategory}
    assert emotion.label in valid_labels, (
        f"unknown emotional label {emotion.label!r}; expected one of {sorted(valid_labels)}"
    )
    logger.info(f"  PASS  emotion: {emotion.label}")

    # Test 8: Farewell
    response = mind.respond("Goodbye.")
    assert len(response) > 0
    logger.info(f"  PASS  farewell: '{response[:50]}...'")


def _cleanup_test_daemon(proc, data_dir: str) -> None:
    """Terminate the daemon process and clean up the data directory."""
    subprocess.run(
        ["bash", os.path.join(_PROJECT_ROOT, "genesis"), "--stop"],
        env={**os.environ, "GENESIS_DATA_DIR": data_dir},
        check=True,
        timeout=130,
    )
    proc.wait(timeout=5)
    shutil.rmtree(data_dir)
    os.rmdir(os.path.dirname(data_dir))


def test_integration_mind():
    """Integration test: start daemon, talk to Genesis, verify responses."""
    daemon_path = find_daemon_binary()
    if daemon_path is None:
        # Only reachable via the explicit opt-out above.
        logger.info("  SKIP  daemon integration test (opted out)")
        return

    data_home = tempfile.mkdtemp(prefix="genesis_mind_test_")
    data_dir = os.path.join(data_home, "genesis")
    os.mkdir(data_dir)
    socket_path = os.path.join(data_dir, "genesis.sock")

    proc = subprocess.Popen(
        [daemon_path, "--data-dir", data_dir, "--ltm-capacity", "128"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        # Wait for socket
        for _ in range(50):
            if os.path.exists(socket_path):
                break
            time.sleep(0.1)
        else:
            raise AssertionError("daemon didn't start")

        time.sleep(0.5)

        from mind import Mind

        mind = Mind(socket_path, offline=True)
        try:
            mind.start()
            _run_mind_tests(mind)
        finally:
            mind.stop()
        logger.info("  PASS  mind stopped cleanly")

    finally:
        _cleanup_test_daemon(proc, data_dir)


# ─── Test runner ──────────────────────────────────────────────


def run_all():
    """Run all."""
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    failed = 0
    for test in tests:
        try:
            result = test()
            if result is False:
                logger.info(f"  FAIL  {test.__name__}")
                failed += 1
            else:
                logger.info(f"  PASS  {test.__name__}")
                passed += 1
        except Exception as e:  # noqa: BLE001
            logger.info(f"  FAIL  {test.__name__}: {e}")
            failed += 1
    logger.info(f"\n  Mind integration tests: {passed} passed, {failed} failed")
    return failed == 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    success = run_all()
    sys.exit(0 if success else 1)
