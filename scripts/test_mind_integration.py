"""Live integration test: start the Genesis daemon and talk to her.

This spawns a real daemon binary and a live Mind — it touches the
machine it runs on, so it lives in ``scripts/`` outside the pytest
``testpaths`` and only runs when invoked explicitly:

    python3 scripts/test_mind_integration.py
"""

import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time

# Add the python/ directory to the path so genesis_client and
# genesis_cognitive are importable.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "python"))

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
    self_referential = any(
        w in lower_resp for w in (" i ", "i'm", "i am", " me", " my", "myself")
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
    emotion = mind.feel()
    assert emotion.label in (
        "positive",
        "neutral",
        "excited",
        "content",
        "active",
        "in flow",
        "calm",
    )
    logger.info(f"  PASS  emotion: {emotion.label}")

    # Test 8: Farewell
    response = mind.respond("Goodbye.")
    assert len(response) > 0
    logger.info(f"  PASS  farewell: '{response[:50]}...'" + ")")


def _cleanup_test_daemon(proc, data_dir: str) -> None:
    """Terminate the daemon process and clean up the data directory."""
    subprocess.run(
        ["bash", os.path.join(_PROJECT_ROOT, "run.sh"), "--stop"],
        env={**os.environ, "XDG_DATA_HOME": os.path.dirname(data_dir)},
        check=True,
        timeout=130,
    )
    proc.wait(timeout=5)
    shutil.rmtree(data_dir)
    os.rmdir(os.path.dirname(data_dir))


def test_integration_mind() -> None:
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

        from genesis_cognitive import Mind

        mind = Mind(socket_path, offline=True)
        try:
            mind.start()
            _run_mind_tests(mind)
        finally:
            mind.stop()
        logger.info("  PASS  mind stopped cleanly")

    finally:
        _cleanup_test_daemon(proc, data_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        test_integration_mind()
    except Exception as e:  # noqa: BLE001
        logger.info(f"  FAIL  test_integration_mind: {e}")
        sys.exit(1)
