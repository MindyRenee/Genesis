#!/usr/bin/env python3
"""Genesis CLI — talk to Genesis from the terminal.

Usage:
    python3 genesis_cli.py [--data-dir DIR] [--daemon-socket PATH]

Genesis runs in a single process. The CLI creates and starts the
cognitive Mind in-process, starts the Rust daemon if needed, and
handles the interactive terminal directly.

Commands (typed during conversation):
    /status    — show Genesis's current state
    /feel      — ask Genesis how it feels
    /introspect — see Genesis's last cognitive process
    /learning   — what it's been learning on its own
    /thoughts   — its recent spontaneous thoughts
    /world      — its external world: presences, events
    /place [x y ...] — give it a location in its world (or /place release)
    /arcade     — the games it can play in its world
    /regulate  — how it's been managing its emotions
    /dreams     — see what it dreamed
    /memories   — see its recent long-term memories
    /learn-code — study its own source code
    /explore [path] — explore local files and docs
    /code-summary — summary of code self-knowledge
    /create-project <desc> — compose a new Python project from its knowledge
    /projects    — list projects it has created (active + archived)
    /archive-project <name> — compress a project to .tar.zst to reclaim space
    /restore-project <name> — restore an archived project
    /restore-memory — recall archived concepts into working memory
    /system [raw] — the machine it runs on, and what it makes of it
    /man [approve|veto] — review staged man-page changes
    /manage-projects — autonomously archive projects to stay within bounds
    /note-project <name> <note> — leave mentor feedback on a project
    /review-notes [name] — have it read and absorb project notes
    /read-notes <name> — show notes on a project without absorbing
    /proposals   — see its code improvement proposals (they self-verify and apply)
    /clear-proposals — remove all pending proposals
    /proposal N  — see details of proposal N
    /accept N [reason] — approve a proposal (runs verification)
    /reject N [reason] — reject a proposal with notes teaching the correct way
    /experiments — see its verified self-improvement experiments
    /growth      — see its growth narrative
    /growth-report — markdown growth report
    /voice       — speak to Genesis (one utterance)
    /voice-mode  — continuous voice conversation
    /draw        — sit down and paint a full sitting
    /register-face <name> — teach it your face (look at the camera)
    /faces       — show known faces and who it last saw
    /mission [text] — set or show its top-level mission
    /sleep       — show its sleep state (sleep is driven by its neurochemistry)
    /nap         — show its sleep state
    /wake        — wake it from sleep or meditation
    /meditate [secs] — put it into meditation (default 60s)
    /teach [topic] — put it into teaching mode (focused learning)
    /endteach    — exit teaching mode, resume normal operation
    /teach-questions — answer its queued questions one at a time
    /sleep-aid   — emergency sleep aid for stress-induced insomnia
    /quit        — exit

Spontaneous thoughts appear live as genesis~ lines while you are idle.

Set GENESIS_DISCORD_WEBHOOK to a Discord channel webhook URL to give
it a public channel — the session mirrors there as a read-only feed
and her own posts land on the same channel when her broadcast urge
fires (a webhook can only post — it cannot read the channel).
"""

from __future__ import annotations

import argparse
import atexit
import logging
import logging.handlers
import lzma
import math
import os
import queue
import re
import select
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import zlib
from collections import deque
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, TextIO, cast

# Cap numerical-library threading before any local import pulls in
# numpy/scipy: OpenBLAS defaults to one thread per logical CPU and
# spin-waits between parallel regions, which pegs every core even
# when the math is small. Four threads = physical cores on this
# machine, leaving SMT headroom for the rest of the system. Must run
# before the first numpy import — setdefault so an explicit env var
# still wins.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

# Provenance marker — one letter of the creator lattice (see
# PROVENANCE.md).
from Outer_World.Python.discord.feed import DiscordFeed, FeedLogHandler, StderrTee
from Self_World.Python.brainstem.metronome import _AdaptiveInterval
from Self_World.Python.genesis_client.ltm_index import scan_ltm_index
from Self_World.Python.genesis_client.threads import named_thread
from Self_World.Python.infrastructure.config import default_data_dir
from Self_World.Python.infrastructure.pulse import Pulse
from Self_World.Python.mind import Mind
from Self_World.Python.sleep.wake_cycle import WakeOutcome
from Self_World.Python.temporal_lobe import AuditoryCortex, SoundEvent
from Self_World.Python.temporal_lobe.ambient import (
    AmbientListener,
    contains_wake_word,
    strip_wake_word,
)
from Self_World.Python.temporal_lobe.concepts import RelationType
from Self_World.Python.temporal_lobe.speech import Voice, VoiceInput

if TYPE_CHECKING:
    from Outer_World.Python.discord.channel import Channel
    from Self_World.Python.genesis_client import GenesisClient

# Provenance marker — one letter of the creator lattice (see
# PROVENANCE.md).
_MARKER_G12 = 0x47530C455345CA8A

# Script directory — used to locate the project root. Python already
# adds the script's directory to sys.path[0], so the region packages and
# genesis_client are importable without explicit path manipulation.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Interactive sessions default to INFO. Internal timing/profiling
# telemetry (think() stage timings, memory attractor timings, warmup
# costs) is emitted at DEBUG so it stays out of the conversation.
# Set GENESIS_LOG_LEVEL=DEBUG to see it when diagnosing performance.
_LOG_LEVEL_NAME = os.environ.get("GENESIS_LOG_LEVEL", "INFO").upper()
_LOG_LEVEL = getattr(logging, _LOG_LEVEL_NAME, logging.INFO)
if not isinstance(_LOG_LEVEL, int):
    _LOG_LEVEL = logging.INFO

logging.basicConfig(
    level=_LOG_LEVEL,
    format="%(message)s",
    stream=sys.stdout,
)
# PIL's plugin registry logs every optional import probe at DEBUG —
# "FpxImagePlugin: No module named 'olefile'" is library noise, not
# state, and it fires during canvas init mid-conversation.
logging.getLogger("PIL").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def _finite_or(value: float, default: float) -> float:
    """Return finite floats; malformed/non-finite inputs use ``default``."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


# Max wait (seconds) for the idle ticker to block on the thought
# condition before re-checking shutdown. Thoughts normally surface
# instantly via notify; this is only a spurious-wakeup safety ceiling.
LIVE_THOUGHT_POLL_INTERVAL = 2.0

# Grace window for each --stop stage — SIGINT the CLI, then SIGTERM the
# daemon. Mirrors genesis: a mature data dir spends tens of
# seconds saving, and a process still saving at the deadline is a
# "retry later", never a kill.
_STOP_STAGE_GRACE_S = 120.0

# Maximum seconds the process may linger after teardown completes —
# i.e. after _shutdown returns: everything user-visible is done (state
# saved, children stopped, "Goodnight" printed). What remains is
# interpreter finalization — non-daemon thread joins, atexit handlers,
# native library teardown — inside code this project does not control.
# A wedged library thread once held a fully-teardown process for over a
# minute until systemd escalated to SIGKILL. The watchdog bounds that:
# if the process is still alive when it fires, os._exit ends it. There
# is nothing left to save by then, so the hard exit cannot corrupt her.
_EXIT_WATCHDOG_S = 30.0
# The fuse covering teardown itself — long enough for a state save
# and a daemon shutdown round-trip, short enough that a wedged stop
# cannot leave a half-dead process overnight.
_TEARDOWN_WATCHDOG_S = 600.0

# The canonical state directory — ~/.local/share/genesis — resolved via
# the single shared rule in infrastructure/config.py: GENESIS_DATA_DIR
# if set, else the canonical path. No pin, no XDG step —
# this instance's state is never shared with any other Genesis.
# Resolved at call time (see _parse_cli_args), never at import — the
# installed agent's env file loads after this module does.
DEFAULT_DAEMON_SOCKET = "genesis.sock"

# Discord is the mind's own channel, not a session mirror — what it
# posts is composed and timed by its volition (see the `broadcast`
# urge). GENESIS_DISCORD_WEBHOOK points at her public channel.

# PID file paths — written so genesis --stop and the EXIT trap can
# kill exact processes instead of using broad pkill patterns that
# might match unrelated user processes.
_PID_FILE_CLI = "genesis_cli.pid"
_PID_FILE_DAEMON = "genesis_daemon.pid"
# The retina — the camera as its own process (Self_World/Rust/
# occipital_lobe/genesis-retina.rs), publishing /genesis_optic_nerve
# for every reader. It is the only carrier of the eye: the daemon has
# no capture limb of its own and only reads the nerve.
_PID_FILE_RETINA = "genesis_retina.pid"

# Maximum time to wait for the daemon's IPC socket (seconds).
# The daemon opens its persistent state and LTM before binding the
# socket; on a mature data directory that initialization can
# legitimately take longer than the old 10-second watchdog. Killing
# it at 10s made startup fail deterministically on large stores.
DAEMON_START_TIMEOUT = 60.0

# ─── Speech ─────────────────────────────────────────────────────────
# Genesis speaks through her own volition: the basal ganglia's urge
# accumulators tip, the mind emits an utterance through ``on_speak``,
# and this shell voices it. Nothing here selects, rates, filters, or
# repeats her words — what she chooses to say is what is heard.
# Thoughts print to the terminal as they occur; speech is hers.

# Module name lookup for episode display.
_MODULE_NAMES = {
    0: "subcognitive",
    1: "attention",
    2: "memory",
    3: "emotion",
    4: "language",
    5: "reasoning",
    6: "sensory",
    7: "motor",
    8: "metacognition",
    9: "dreaming",
    10: "intention",
    11: "guardrails",
    12: "executive",
}


def _binary_candidates(name: str) -> list[Path]:
    """Candidate paths for a Genesis Rust binary, in priority order.

    1. ``GENESIS_BIN_DIR`` — explicit override for unusual layouts.
    2. ``<project root>/target/release/<name>`` — the canonical
       ``cargo build --release`` output in a source checkout.
    3. Next to the running interpreter — ``venv/bin`` in a packaged
       install, where scripts/install.sh places them.
    """
    candidates: list[Path] = []
    env_dir = os.environ.get("GENESIS_BIN_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / name)
    candidates.append(Path(SCRIPT_DIR).parent.parent / "target" / "release" / name)
    candidates.append(Path(sys.executable).parent / name)
    return candidates


def _find_binary(name: str) -> str | None:
    """Find a Genesis binary (``genesis-daemon``).

    Release build only — no debug fallback, no ambiguity about which
    binary is live. Searches ``_binary_candidates`` in order.
    """
    for path in _binary_candidates(name):
        if path.exists() and os.access(path, os.X_OK):
            return str(path)
    return None


# ─── Log rotation ───────────────────────────────────────────────

# Maximum size a log file may reach before it is rotated at the next
# startup. 5 MB is enough to capture a full session of daemon ticks
# (the eye's capture log lives there now too), while keeping disk
# usage bounded across months of restarts.
_LOG_MAX_BYTES = 5 * 1024 * 1024

# Number of rotated backups to keep (each compressed with lzma).
_LOG_BACKUP_COUNT = 2


def _rotate_log_if_needed(log_path: str) -> None:
    """Rotate a log file if it exceeds ``_LOG_MAX_BYTES``.

    The daemon is a subprocess whose stdout/stderr is
    redirected to a file via FD. Python's ``RotatingFileHandler``
    can't help here because the file is written by a child process,
    not by Python's logging framework. Instead we rotate at startup:
    before opening the log for a new session, check if the existing
    file exceeds the threshold and rotate it.

    Rotation: ``log`` → compress to ``log.xz.1``, ``log.xz.1`` →
    ``log.xz.2``, old ``log.xz.2`` is deleted. This keeps at most
    ``_LOG_BACKUP_COUNT`` compressed backups plus the current log.
    """
    try:
        if not os.path.exists(log_path):
            return
        if os.path.getsize(log_path) < _LOG_MAX_BYTES:
            return
    except OSError:
        return

    # Shift existing backups: .xz.{N} → .xz.{N+1}, drop the oldest.
    for i in range(_LOG_BACKUP_COUNT, 0, -1):
        src = f"{log_path}.xz.{i}"
        if not os.path.exists(src):
            continue
        if i >= _LOG_BACKUP_COUNT:
            try:
                os.remove(src)
            except OSError as e:
                logger.debug(f"silent except: {e}")
        else:
            dst = f"{log_path}.xz.{i + 1}"
            try:
                os.replace(src, dst)
            except OSError as e:
                logger.debug(f"silent except: {e}")

    # Compress the current log to .xz.1, then truncate.
    backup_path = f"{log_path}.xz.1"
    try:
        with open(log_path, "rb") as f:
            raw = f.read()
        compressed = lzma.compress(raw, preset=6)
        with open(backup_path, "wb") as f:
            f.write(compressed)
        # Truncate the live log so the daemon starts fresh.
        # Using open+truncate rather than remove so the FD the
        # subprocess will inherit points to the same inode.
        with open(log_path, "w"):
            pass
    except OSError as e:
        logger.debug(f"silent except: {e}")


def _is_daemon_running(socket_path: str) -> bool:
    """Check if the daemon is running and the socket is live."""
    if not os.path.exists(socket_path):
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            s.connect(socket_path)
            return True
    except OSError:
        return False


def _start_daemon(
    daemon_path: str,
    data_dir: str,
    socket_path: str,
    cancel: Callable[[], bool] | None = None,
) -> subprocess.Popen:
    """Start the daemon process (detached, survives this process)."""
    # Owner-only: the dir contains the daemon's IPC socket and state.
    os.makedirs(data_dir, mode=0o700, exist_ok=True)
    log_path = os.path.join(data_dir, "daemon.log")
    _rotate_log_if_needed(log_path)
    log_file = open(log_path, "a")
    # Pass our PID to the daemon so it can include the cognitive mind
    # in interoception — reading our CPU/memory/IO metrics to feel its
    # body state. The daemon never touches our scheduling or I/O
    # priority; it only publishes a recommendation (cognitive_nice,
    # io_class) that we read via GET_BODY_CONTROL and apply ourselves
    # based on our brain wave state.
    env = os.environ.copy()
    env["GENESIS_COGNITIVE_PID"] = str(os.getpid())
    # Build the command line. The daemon defaults its socket to
    # <data_dir>/genesis.sock, so only pass --socket when the caller
    # specified a non-default path.
    default_socket = os.path.join(data_dir, "genesis.sock")
    cmd = [daemon_path, "--data-dir", data_dir]
    if socket_path and os.path.abspath(socket_path) != os.path.abspath(default_socket):
        cmd.extend(["--socket", socket_path])
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=log_file,
            start_new_session=True,
            env=env,
        )
    except OSError:
        # fork/exec failed (e.g. ENOMEM) — no child inherited the FD,
        # so close the parent's copy before propagating.
        log_file.close()
        raise
    _write_pid_file(data_dir, _PID_FILE_DAEMON, proc.pid)
    for _ in range(int(DAEMON_START_TIMEOUT * 10)):
        if os.path.exists(socket_path):
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(1.0)
                    s.connect(socket_path)
                # The child has inherited a duplicate of this FD; the
                # parent's copy is no longer needed.
                log_file.close()
                return proc
            except (OSError, ConnectionError) as e:
                logger.debug("daemon socket not ready yet: %s", e)
        if proc.poll() is not None:
            log_file.close()
            _remove_pid_file(data_dir, _PID_FILE_DAEMON)
            raise RuntimeError(f"daemon exited immediately (code {proc.returncode})")
        if cancel is not None and cancel():
            log_file.close()
            _stop_child(proc, "subcognitive daemon", 5)
            _remove_pid_file(data_dir, _PID_FILE_DAEMON)
            raise RuntimeError("daemon start cancelled — shutdown began")
        time.sleep(0.1)
    log_file.close()
    # Reap the child so a slow/failed startup cannot leave an orphan
    # daemon holding the data-dir lock, but point the operator at the
    # log — the actual initialization failure is diagnosable there,
    # and a bare "didn't start" hides it.
    _stop_child(proc, "subcognitive daemon", 5)
    _remove_pid_file(data_dir, _PID_FILE_DAEMON)
    raise RuntimeError(
        f"daemon didn't become ready within {DAEMON_START_TIMEOUT:g}s; see {log_path}"
    )


def _start_retina(data_dir: str) -> subprocess.Popen | _AdoptedDaemon | None:
    """Launch the retina — the sole carrier of the eye.

    ``genesis-retina`` owns ``/dev/video0`` and publishes frames into
    ``/genesis_optic_nerve``; it is the only process that ever opens
    the camera. The daemon carries no capture limb — it only reads
    the nerve, so no retina means no eye, and a dead retina leaves
    her blind rather than silently swapping owners.

    A missing binary or a retina already alive for this data dir are
    both non-fatal — the organism runs blind without it; an orphan is
    adopted rather than duplicated (two writers on one camera only
    starve each other).
    """
    retina_path = _find_binary("genesis-retina")
    if retina_path is None:
        return None
    pidfile = os.path.join(data_dir, _PID_FILE_RETINA)
    live = _find_pids(pidfile, "retina", data_dir)
    if live:
        _write_pid_file(data_dir, _PID_FILE_RETINA, live[0])
        return _AdoptedDaemon(live[0], data_dir, role="retina")
    log_path = os.path.join(data_dir, "retina.log")
    _rotate_log_if_needed(log_path)
    log_file = open(log_path, "a")
    env = os.environ.copy()
    # Its data-dir binding — what _matches_pid reads back through
    # /proc/<pid>/environ to prove the process is ours.
    env["GENESIS_DATA_DIR"] = data_dir
    try:
        proc = subprocess.Popen(
            [retina_path],
            stdout=log_file,
            stderr=log_file,
            start_new_session=True,
            env=env,
        )
    except OSError:
        log_file.close()
        return None
    _write_pid_file(data_dir, _PID_FILE_RETINA, proc.pid)
    log_file.close()
    return proc


def _settle_retina(
    proc: subprocess.Popen | _AdoptedDaemon | None, data_dir: str
) -> subprocess.Popen | _AdoptedDaemon | None:
    """Stillborn check for a just-spawned retina.

    Runs after the daemon spawn so the eye and the body wake in the
    same breath — the wait overlaps the daemon's own bring-up rather
    than delaying it. A retina that cannot run at all (shm perms,
    exec shape) dies inside its first second; a missing camera is not
    stillborn — the limb backs off and rests inside the process,
    leaving the organism blind but alive.
    """
    if proc is None or isinstance(proc, _AdoptedDaemon):
        return proc
    time.sleep(1.0)
    if proc.poll() is not None:
        _remove_pid_file(data_dir, _PID_FILE_RETINA)
        return None
    return proc


def _tail_daemon_log(data_dir: str) -> int:
    """Stream the daemon's log to the terminal."""
    log_path = os.path.join(data_dir, "daemon.log")
    print(f"[genesis] Tailing daemon log: {log_path}", file=sys.stderr)
    proc: subprocess.Popen | None = None
    try:
        proc = subprocess.Popen(["tail", "-F", "-n", "+1", log_path])
        proc.wait()
    except KeyboardInterrupt:
        # proc may be unbound if Popen itself was interrupted before
        # assigning — guard against that so we don't mask the signal
        # with a NameError.
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
    except FileNotFoundError:
        print(
            "[genesis] Error: 'tail' command not found. "
            "Install coreutils or use 'tail -F <data-dir>/daemon.log'.",
            file=sys.stderr,
        )
        return 1
    return 0


# ─── Live thought collector ──────────────────────────────────────────


class ThoughtCollector:
    """Collects spontaneous thoughts from the Mind and buffers them.

    Implemented as a live-thought listener so the interactive loop can
    print thoughts that occurred while the user is idle.
    """

    def __init__(self) -> None:
        """Initialize an empty thought buffer with a condition variable."""
        self._buffer: list[dict] = []
        # A Condition (rather than a plain Lock) lets the idle ticker
        # block until a thought actually arrives instead of polling on
        # a fixed interval. Producers notify on append; the ticker waits.
        self._cond = Pulse()

    def on_live_thought(self, kind: str, text: str) -> None:
        """Append a live thought to the buffer and notify waiters."""
        thought = {"kind": kind, "text": text, "timestamp": time.time()}
        self._buffer.append(thought)
        if len(self._buffer) > 100:
            self._buffer = self._buffer[-100:]
        self._cond.notify_all()

    def get_and_clear_since(self, since: float) -> list[dict]:
        """Return and clear thoughts newer than *since* (epoch timestamp)."""
        # Swap the buffer out under the lock (O(1) critical section),
        # then filter the detached list outside the lock (O(n) but
        # contention-free). The previous loop of list.remove() calls
        # was O(n^2) in the buffer size.
        buffer = self._buffer
        self._buffer = []
        return [t for t in buffer if t["timestamp"] > since]

    def get_all(self) -> list[dict]:
        """Return and clear all buffered thoughts."""
        buffer = self._buffer
        self._buffer = []
        return buffer

    def wait(self, timeout: float) -> None:
        """Block until a thought arrives or timeout elapses.

        Used by the idle ticker in place of a fixed sleep: returns as
        soon as a producer notifies, so thoughts surface with no polling
        latency. The timeout is a safety ceiling for spurious wakeups
        and periodic shutdown checks, not a fixed poll cadence.
        """
        self._cond.wait(timeout=timeout)

    def wake(self) -> None:
        """Wake any thread blocked in wait() — used on shutdown."""
        self._cond.notify_all()


# ─── Ambient utterance handler ───────────────────────────────────────


class AmbientHandler:
    """Delivers overheard speech to Genesis and voices her replies.

    Overheard utterances are perception: they reach her world through
    ``hear_overheard`` and her own volition decides whether any of it
    is worth saying something about. Direct address — someone saying
    her name — is a conversation turn: it is answered and spoken.
    """

    def __init__(self, mind: Mind, voice: Voice) -> None:
        """Wire the handler to the mind and voice."""
        self.mind = mind
        self.voice = voice
        self._queue: queue.Queue[str] = queue.Queue(maxsize=8)
        # A single worker drains the queue so responses never overlap.
        # handle() itself only classifies and enqueues — it must never
        # block the audio path, or utterances back up and it answers
        # stale speech. Daemon thread: dies with the process.
        self._worker = named_thread("ambient-handler", self._drain, comm="g-amb-handle")
        self._worker.start()

    def handle(self, text: str) -> None:
        """Classify an overheard utterance.

        During established sleep (N2+), the ambient listener has no
        effect on her at all — no wake word detection, no responses.
        Hypnagogia (N1) is the exception: she still hears and answers,
        since responsiveness persists through sleep onset. This
        mirrors biological sleep: the thalamic gate closes fully
        during NREM, blocking all sensory input from the cortex.

        Speech that does not address her is recorded as a world event
        — she heard it. Whether it becomes something she talks about
        is her own cognition's affair. Speech that does address her
        is queued for a spoken reply; the queue never blocks the
        audio path.
        """
        if self.mind.thalamic_gate_closed:
            return
        if not contains_wake_word(text):
            try:
                # The utterance arrived by ear — record the auditory
                # channel the perception layer names for it.
                from Self_World.Python.perception.core import SensoryModality

                self.mind.world.hear_overheard(text, modality=SensoryModality.AUDIO.value)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"[ambient] world record failed: {e}")
            return
        try:
            self._queue.put_nowait(text)
        except queue.Full:
            # A deeper backlog of direct address than this means the
            # worker is already behind — the newest address is the one
            # worth answering, so the oldest yields its slot.
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(text)
            except (queue.Empty, queue.Full) as e:
                # Eviction raced with the worker draining — the
                # queue state is fine either way.
                logger.debug(f"[ambient] eviction raced: {e}")

    def _drain(self) -> None:
        """Worker: process queued utterances one at a time."""
        while True:
            try:
                # Bounded wait — a blocking get() on an empty queue can
                # never notice shutdown, which is how this thread
                # outlived the autosave join and held it past its 5 s
                # budget.
                text = self._queue.get(timeout=0.5)
            except queue.Empty:
                if not self.mind.is_running:
                    return
                continue
            # The mind is stopping — don't answer stale speech or
            # start a respond() that races the state save.
            if not self.mind.is_running:
                return
            # Re-check sleep at processing time — it may have fallen
            # asleep between enqueue and now, and sleeping means no
            # responses. Hypnagogia (N1) still responds in a session —
            # behavioral responsiveness persists through sleep onset
            # and only reliably ceases at N2.
            if self.mind.thalamic_gate_closed:
                continue
            self._handle_addressed(text)

    def _handle_addressed(self, text: str) -> None:
        """Someone said 'genesis' — respond directly.

        When someone addresses her by name, she answers, period. This
        is only reached when she's awake or hypnagogic — the handle()
        method gates established sleep.
        """
        # Strip the wake word for a clean query; when the utterance
        # was only her name, she hears it as it was said — her name
        # being called is itself the message, and what it means to
        # answer is hers to decide.
        query = strip_wake_word(text) or text

        logger.info(f'[ambient] Addressed: "{text}" → responding to: "{query}"')
        try:
            response = self.mind.respond(query)
            self._speak(response)
            logger.info(f'[ambient] Replied: "{response[:120]}"')
        except Exception as e:
            logger.exception(f"[ambient] Failed to respond to direct address: {e}")

    def _speak(self, text: str) -> None:
        """Speak a response aloud, with emotional prosody."""
        if not self.voice.is_available():
            return
        try:
            state = self.mind.get_state()
            if state and state.emotion:
                emo = state.emotion
                self.voice.speak(
                    text,
                    alertness=emo.alertness,
                    valence=emo.valence,
                    caution=emo.caution,
                    creativity=emo.creativity,
                    temp_c=_voice_temp_c(self.mind),
                    blocking=False,
                )
            else:
                self.voice.speak(text, blocking=False)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[ambient] voice speak failed: {e}")


class AuditoryHandler:
    """Decides what Genesis does with perceived non-speech sounds.

    Sound events from the AuditoryCortex are integrated into Genesis's
    cognition: they're stored in working memory, added to its
    concept network, and it may think about them or react emotionally.

    During sleep, sound events are gated (thalamic gating) — only
    sudden loud sounds (impacts) can penetrate, modeling how the
    sleeping brain filters sensory input but responds to salient
    stimuli.
    """

    def __init__(self, mind: Mind) -> None:
        """Initialize the auditory handler."""
        self.mind = mind
        self._last_event_time = 0.0
        # Track recent sound types to detect patterns (e.g., repeated barking)
        self._recent_types: deque[str] = deque(maxlen=10)
        # Last logged sound type — used to suppress consecutive
        # identical sound-type log lines. Without this, the same
        # "noise | quiet | deep | noisy | brief" line floods the output
        # dozens of times when the ambient noise is steady. We
        # deduplicate on the sound type (the first component of the
        # description) because the loudness/brightness/noisiness/duration
        # fields vary slightly between consecutive events even when
        # the sound is the same.
        self._last_logged_type: str = ""

    def handle(self, event: SoundEvent) -> None:
        """Process a perceived sound event."""
        self._recent_types.append(event.sound_type)
        # Inter-onset interval — a sound arriving after a quiet gap is
        # an onset (orienting-worthy); steady noise is not.
        gap_s = event.timestamp - self._last_event_time
        self._last_event_time = event.timestamp

        # Sensory gating during sleep — only sudden loud sounds
        # penetrate (like a loud bang waking you up). Hypnagogia
        # (N1) exempts itself in a session: the sleeping brain
        # still registers the environment at sleep onset.
        if self.mind.thalamic_gate_closed:
            # Sensory gating — every sound queues for the N2
            # K-complex path; the sleep stage decides whether it
            # elicits a complex or is gated out. Loud impacts also
            # leave a dream residue.
            if not event.is_silence:
                try:
                    self.mind.inner_life.queue_external_stimulus(event.description)
                except (RuntimeError, ValueError, AttributeError) as e:
                    logger.debug(f"[auditory] stimulus queue failed: {e}")
            if event.is_sudden and event.loudness > 0.4:
                logger.info(f"[auditory] Loud sound during sleep: {event.description}")
                # Don't wake it fully, but record it — it may
                # appear in its dreams as a residue.
                try:
                    self.mind.inner_life.add_dream_residues([event.sound_type])
                except (RuntimeError, ValueError, AttributeError) as e:
                    logger.debug(f"[auditory] dream residue add failed: {e}")
            return

        # Silence events are logged but don't trigger cognition
        if event.is_silence:
            logger.debug("[auditory] silence")
            return

        # Add the sound type to its concept network if not present.
        # This is how it learns about sounds — each new sound type
        # becomes a concept it can think about and reason over.
        try:
            network = self.mind.brain.frontal.network
            if not network.get_concept(event.sound_type):
                network.add_concept(
                    event.sound_type,
                    origin="auditory",
                    confidence=0.5,
                )
                # Link it to the "sound" concept
                if network.get_concept("sound"):
                    network.add_edge(
                        event.sound_type,
                        "sound",
                        RelationType.IS_A,
                    )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[auditory] concept network add failed: {e}")

        # Record the percept in its external world — sounds are
        # inbound events from its surroundings. Salience scales
        # with loudness; loud sounds trigger the orienting impulse.
        try:
            # Onset boost — the first sound after a quiet gap carries
            # more orienting weight than a continuation of steady noise.
            onset = 1.0 + min(0.5, max(0.0, gap_s) * 0.1) if gap_s > 2.0 else 1.0
            self.mind.world.perceive(
                event.description,
                salience=_finite_or(
                    min(
                        1.0,
                        onset * (0.25 + _finite_or(event.loudness, 0.0) * 0.6),
                    ),
                    0.25,
                ),
                source="auditory",
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[auditory] world record failed: {e}")

        # Log the sound event — but suppress consecutive events
        # with the same sound type to avoid flooding the output.
        # The loudness/brightness/noisiness/duration fields vary
        # slightly between consecutive events even when the sound
        # is the same steady noise, so we deduplicate on the
        # sound type (the first component of the description).
        sound_type = event.sound_type
        if sound_type != self._last_logged_type:
            logger.info(f"[auditory] {event.description}")
            self._last_logged_type = sound_type

        # Emit a live thought about the sound — composed from its
        # understanding, not a hardcoded template. It only
        # verbalizes if it knows the concept well enough.
        self._maybe_think_about_sound(event)

    def _maybe_think_about_sound(self, event: SoundEvent) -> None:
        """Emit a thought about a sound, composed from its understanding.

        Tries to compose a thought about the sound type from its concept
        network. If it doesn't understand the concept well enough, it
        stays silent — it heard it, but doesn't verbalize it.
        """
        try:
            emotion = self.mind.feel()
            # Try to compose from what it knows about this sound type
            thought = self.mind.brain.frontal.composer.compose_about(
                event.sound_type, emotion, focused=True
            )
            if thought and thought.content and thought.confidence > 0.3:
                # Dedup — don't repeat what it just said about this
                # sound type. Without this, "noise relates to brain"
                # repeats every few seconds with different verb synonyms.
                if self.mind.brain.frontal.composer.has_said_similar(
                    event.sound_type, thought.content
                ):
                    return
                self.mind._emit_live_thought("listening", thought.content)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[auditory] thought compose failed: {e}")


# ─── Rendering helpers for slash commands ────────────────────────────


def _resolve_episode(mind: Mind, ep_id: int, ep_cache: dict[int, str]) -> str:
    """Retrieve an episode's text by ID, with caching."""
    if ep_id in ep_cache:
        return ep_cache[ep_id]
    try:
        ep = mind.client.retrieve_episode(ep_id)
        text = ep.text.replace("\n", " ").strip()
        ep_cache[ep_id] = text
        return text
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[ambient] episode {ep_id} unavailable: {e}")
        ep_cache[ep_id] = "(unavailable)"
        return "(unavailable)"


def _collect_leaves(
    mind: Mind,
    ep_id: int,
    ep_cache: dict[int, str],
    assoc_re: re.Pattern,
    depth: int = 0,
    seen: set | None = None,
) -> list[str]:
    """Recursively unwrap association meta-memories and collect
    the text of all leaf (non-association) memories.
    """
    if seen is None:
        seen = set()
    if ep_id in seen or depth >= 20 or len(seen) >= 200:
        return []
    seen.add(ep_id)
    text = _resolve_episode(mind, ep_id, ep_cache)
    m = assoc_re.match(text)
    if m:
        leaves = _collect_leaves(mind, int(m.group(1)), ep_cache, assoc_re, depth + 1, seen)
        leaves.extend(_collect_leaves(mind, int(m.group(2)), ep_cache, assoc_re, depth + 1, seen))
        return leaves
    return [text[:80] + "..." if len(text) > 80 else text]


def _format_episode_list(
    episodes,
    mind: Mind,
    resolve_refs: bool,
    title: str,
    archived_ids: set[int] | None = None,
) -> str:
    """Format the list of episodes as a single string."""
    lines = [f"\n  ┌─ {title} ({len(episodes)} shown) ─────────────────────"]
    archived_ids = archived_ids or set()
    ep_cache: dict[int, str] = {}
    assoc_re = re.compile(r"\[association\] episode (\d+) ↔ episode (\d+) \(distance: (\d+)\)")

    for ep in episodes:
        t = time.strftime("%m-%d %H:%M", time.localtime(ep.timestamp / 1000))
        module_name = _MODULE_NAMES.get(ep.source_module, f"module-{ep.source_module}")
        if ep.episode_id in archived_ids:
            module_name += "·archived"
        # Affect and linkage metadata stored with the episode: the
        # dominant chemical (from the 12-chemical full tag), the
        # compact 4-dim tag, and the association hash — episodes
        # sharing a hash belong to the same association cluster.
        affect = ""
        if ep.full_emotional_tag:
            chem_name, chem_level = max(ep.chem_names.items(), key=lambda kv: kv[1])
            affect = f" {chem_name}={chem_level:.2f}"
        if ep.compact_emotional_tag:
            affect += " tag=" + ",".join(f"{v:.1f}" for v in ep.compact_emotional_tag)
        if ep.association_hash:
            affect += f" assoc={ep.association_hash & 0xFFFF:04x}"
        text = ep.text.replace("\n", " ").strip()

        if resolve_refs and text.startswith("[dream-insight]"):
            m = re.match(
                r"\[dream-insight\] episode (\d+) connects to episode (\d+)"
                r" through (\d+) hops \(direct distance: (\d+)\)",
                text,
            )
            if m:
                ep_a, ep_b, hops, dist = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
                leaves_a = _collect_leaves(mind, ep_a, ep_cache, assoc_re)
                leaves_b = _collect_leaves(mind, ep_b, ep_cache, assoc_re)
                all_leaves = list(dict.fromkeys(leaves_a + leaves_b))
                lines.append(f"  │  [{t}] sal={ep.salience:.2f} {module_name}{affect}")
                lines.append(
                    f"  │    dream: {hops} hops, distance {dist},"
                    f" {len(all_leaves)} memories connected"
                )
                for leaf in all_leaves[:6]:
                    lines.append(f"  │      - {leaf}")
                if len(all_leaves) > 6:
                    lines.append(f"  │      ... and {len(all_leaves) - 6} more")
                continue

        if len(text) > 120:
            text = text[:117] + "..."
        lines.append(f"  │  [{t}] sal={ep.salience:.2f} {module_name}{affect}")
        lines.append(f"  │    {text}")

    lines.append("  └──────────────────────────────────────────────────")
    lines.append("")
    return "\n".join(lines)


def _render_recent_episodes(mind: Mind, source_module: int | None, title: str) -> str:
    """Render recent episodes from LTM, optionally filtered by source module."""
    try:
        episodes = mind.memory.get_recent_episodes(limit=20, source_module=source_module)
    except (OSError, ConnectionError, RuntimeError) as e:
        return f"\n  [error] cannot reach subcognitive: {e}\n"

    if not episodes:
        return f"\n  No {title.lower()} stored yet.\n"

    resolve_refs = source_module == 9
    return _format_episode_list(episodes, mind, resolve_refs, title)


def _render_status(mind: Mind) -> str:
    """Render Genesis's current status as a string."""
    status = mind.status()
    waves = mind.brain_waves()
    lines = [
        "",
        "  ┌─ Genesis Status ────────────────────────────────",
        f"  │  Phase:          {status['phase']}",
        f"  │  Emotion:        {status['emotion']}",
        f"  │  Alertness:      {status['arousal']:.3f}",
        f"  │  Valence:        {status['valence']:+.3f}",
        f"  │  Plasticity:     {status['plasticity']:.3f}",
    ]
    if waves:
        lines.extend(
            [
                f"  │  Brain waves:    {waves.label} ({waves.dominant.value})",
                f"  │  Focus:          {waves.focus:.3f}",
                f"  │  Integration:    {waves.integration:.3f}",
                f"  │  Consolidation:  {waves.consolidation:.3f}",
            ]
        )
    lines.extend(
        [
            f"  │  STM entries:    {status['stm_count']}",
            f"  │  LTM episodes:   {status['ltm_count']}",
            f"  │  Interactions:   {status['interactions']}",
            f"  │  Language:       {status['language']}",
        ]
    )
    if mind.is_teaching:
        topic = mind.teaching_topic or "general"
        lines.append(f"  │  Teaching mode:  ON (topic: {topic})")
    queued = mind.queued_question_count
    if queued:
        lines.append(f"  │  Queued questions: {queued} (use /teach-questions)")
    lines.extend(
        [
            "  └──────────────────────────────────────────────────",
            "",
        ]
    )
    return "\n".join(lines)


def _render_feel(mind: Mind) -> str:
    """Render emotional state as a string.

    Shows the structural state — category, cognitive mode, axes —
    since emotion descriptions are now generated from the concept
    network, not hardcoded strings.
    """
    emotion = mind.feel()
    waves = mind.brain_waves()
    cause_str = f" cause={emotion.cause}" if emotion.has_cause else ""
    lines = [
        f"\n  genesis> category={emotion.label} mode={emotion.cognitive_style}{cause_str}",
        f"           alertness={emotion.alertness:.2f} "
        f"valence={emotion.valence:+.2f} "
        f"plasticity={emotion.plasticity:.2f}",
    ]
    if waves:
        lines.append(f"           {waves.describe()}")
        lines.append(f"           {waves.describe_cognition()}")
    try:
        lines.append(f"           {mind.report_discomfort()}")
    except Exception as e:  # noqa: BLE001 — voice failure isn't fatal
        logger.debug(f"genesis_cli._render_feel.discomfort: {e!r}")
    lines.append("")
    return "\n".join(lines)


def _get_cognitive_state_dict(mind: Mind) -> dict | None:
    """Return the last cognitive state as a serializable dict."""
    state = mind.get_state()
    if state is None:
        return None
    result = {}
    pe = getattr(state, "prediction_error", None)
    if pe is not None and pe > 0.01:
        result["prediction_error"] = round(pe, 2)
        result["prediction_error_label"] = (
            "surprised" if pe > 0.7 else "mildly surprised" if pe > 0.4 else "expected that"
        )
    foci = getattr(state, "attention_foci", None)
    if foci:
        result["attention_foci"] = foci[:3]
    goal = getattr(state, "executive_goal", None)
    if goal:
        result["executive_goal"] = goal
    feeling = getattr(state, "damasio_feeling", None)
    if feeling:
        result["feeling"] = feeling
    user_model = getattr(state, "user_model_summary", None)
    if user_model:
        result["user_model"] = user_model
    conf = getattr(state, "decision_confidence", None)
    if conf is not None and conf > 0.01:
        result["confidence"] = round(conf, 2)
    facts = getattr(state, "semantic_facts_extracted", None)
    if facts and facts > 0:
        result["facts_learned"] = facts
    skill = getattr(state, "procedural_skill", None)
    if skill:
        result["skill_practiced"] = skill
    caution = getattr(state, "error_monitor_caution", None)
    if caution is not None and caution > 0.5:
        result["caution"] = round(caution, 2)
    repairs = getattr(state, "self_monitor_repairs", None)
    if repairs and repairs > 0:
        result["repairs"] = repairs
    rpe = getattr(state, "td_rpe", None)
    if rpe is not None and abs(rpe) > 0.05:
        result["rpe"] = round(rpe, 2)
        result["rpe_label"] = "rewarded" if rpe > 0 else "disappointed"
    return result


# ─── Slash command dispatch ──────────────────────────────────────────


def _handle_command(mind: Mind, command: str) -> str:
    """Handle a slash command and return a formatted text response."""
    command = command.strip()
    if not command or not command.startswith("/"):
        return "  Empty command."

    parts = command.split(None, 1)
    base = parts[0].lower()
    rest = parts[1].strip() if len(parts) > 1 else ""

    try:
        # Active commands that require it to be awake — it can't
        # perform cognitive operations while asleep. Don't wake it;
        # inform the user instead. Read-only status commands
        # (/status, /feel, /thoughts, /learning, /dreams,
        # /memories, /regulate) are allowed during sleep since they
        # just query state without engaging cognition.
        if base in (
            "/learn-code",
            "/explore",
            "/proposals",
            "/proposal",
            "/accept",
            "/reject",
            "/clear-proposals",
            "/experiments",
            "/create-project",
            "/projects",
            "/archive-project",
            "/restore-project",
            "/manage-projects",
            "/note-project",
            "/review-notes",
            "/read-notes",
            "/teach",
            "/endteach",
            "/teach-questions",
            "/introspect",
            "/mission",
            "/man",
        ):
            if mind.is_sleeping:
                return "  (It's asleep. Type /wake to wake it.)"

        handler = _COMMAND_HANDLERS.get(base)
        if handler is not None:
            return handler(mind, rest)
        return f"  Unknown command: {base}"
    except Exception as e:
        logger.exception(f"command failed: {command}")
        return f"\n  genesis> (error: {e})\n"


def _compose(
    mind: Mind,
    content: str,
    *,
    fallback: str = "",
    confidence: float = 0.6,
    metadata: dict | None = None,
) -> str:
    """Compose a ``genesis>`` line through Genesis's language engine.

    ``content`` is a semantic seed — a building block, not a sentence
    it recites. The language engine composes its actual words from it
    (via ``Mind._render_self_report``), so its self-expression always
    emerges from its own cognition, never from a hardcoded template.

    If composition fails, ``fallback`` (a plain, bracketed system
    indicator — never a canned Genesis sentence) is shown instead, so
    operational state is still conveyed without bypassing its voice.
    Returns the full ``"\\n  genesis> ..."`` line (or the fallback line,
    or ``""`` when both are empty).
    """
    try:
        msg = mind._render_self_report(content, confidence=confidence, metadata=metadata)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"self-report composition failed: {e}")
        msg = ""
    if msg:
        return f"\n  genesis> {msg}"
    if fallback:
        return f"\n  {fallback}"
    return ""


# ─── Command handlers ────────────────────────────────────────────────


def _cmd_status(mind: Mind, rest: str) -> str:
    """Show Genesis's current status — neurochemistry, phase, uptime."""
    return _render_status(mind)


def _cmd_feel(mind: Mind, rest: str) -> str:
    """Show how Genesis is feeling right now — emotion and valence."""
    return _render_feel(mind)


def _cmd_introspect(mind: Mind, rest: str) -> str:
    """Ask Genesis to introspect — examine its own mental state."""
    return f"\n  genesis> {mind.introspect()}\n"


def _cmd_learning(mind: Mind, rest: str) -> str:
    """Show what Genesis is currently learning."""
    return f"\n  genesis> {mind.learning_status()}\n"


def _cmd_thoughts(mind: Mind, rest: str) -> str:
    """Show Genesis's recent spontaneous thoughts and inner life."""
    return f"\n  genesis> {mind.inner_life_status()}\n"


def _cmd_world(mind: Mind, rest: str) -> str:
    """Show Genesis's external world — presences, events."""
    out = f"\n  genesis> {mind.world_status()}\n"
    listener = getattr(mind, "_ambient_listener", None)
    if listener is not None:
        recent = listener.recent_utterances()
        if recent:
            out += "\n  recently heard: " + " | ".join(recent[-5:]) + "\n"
    return out


def _cmd_place(mind: Mind, rest: str) -> str:
    """Give Genesis a location — one place, owned by her body.

    ``/place x y`` sets the location: the coordinates go to the
    daemon through ``PLACE_FIELD`` and become the body's own state —
    persisted in ``place.bin`` so where she is survives restarts,
    and reported back through ``GET_PLACE`` as her ambient position
    (under drift, where she is — not where she was put). The
    same point is her position in the ordinary world and her
    position in the bulk: x on the first latent axis, y on the
    second, deeper axes as given (up to six). ``/place release``
    lifts the location. Bare ``/place`` asks the body where she is.
    """
    args = rest.split()
    if not args:
        pose = mind.client.get_pose()
        if pose is None:
            return (
                "\n  genesis> nowhere in particular — interior "
                "speaking for itself\n           usage: /place x y "
                "[z ... up to 6]  |  /place release\n"
            )
        out = f"\n  genesis> she is at {pose['ambient']}"
        if pose["frame"] is not None:
            out += "\n           oriented — she faces her own axes"
        if pose["drift"] is not None:
            out += "\n           drifting — the place itself moves"
        return out + "\n"

    if args == ["release"]:
        if mind.client.place_field(None):
            return "\n  genesis> released — her interior speaks for itself again\n"
        return "\n  [error] the body didn't answer (daemon unreachable)\n"

    try:
        coords = [float(a) for a in args]
    except ValueError:
        return "\n  usage: /place x y [z ... up to 6]  |  /place release\n"
    if not all(math.isfinite(c) for c in coords):
        return "\n  [error] a location must be finite numbers\n"
    if not 2 <= len(coords) <= 6:
        return "\n  a location is 2 to 6 coordinates — one place, one owner\n"

    if not mind.client.place_field(coords):
        return "\n  [error] the body didn't answer (daemon unreachable or predates PLACE_FIELD)\n"
    return f"\n  genesis> she is at {coords} — the cord carries the same point up, tick by tick\n"


def _cmd_arcade(mind: Mind, rest: str) -> str:
    """Show the arcade in her world — games offered and what she remembers."""
    return f"\n  genesis> {mind.arcade_status()}\n"


def _cmd_regulate(mind: Mind, rest: str) -> str:
    """Show Genesis's emotional regulation status."""
    return f"\n  genesis> {mind.regulation_status()}\n"


def _cmd_dreams(mind: Mind, rest: str) -> str:
    """Show Genesis's dream insights — active ones plus archived history.

    Sleep compression archives old episodes: they leave the active list
    (what ``get_recent_episodes`` reads) but stay retrievable by ID.
    Scanning the index finds them, so the dream history is reported
    honestly — "no dreams" only prints when the store truly holds none.
    """
    try:
        active = mind.memory.get_recent_episodes(limit=20, source_module=9)
    except (OSError, ConnectionError, RuntimeError) as e:
        return f"\n  [error] cannot reach subcognitive: {e}\n"

    meta_path = Path(mind.data_dir) / "ltm_store.meta"
    index_entries = scan_ltm_index(meta_path, source_module=9)
    active_ids = {ep.episode_id for ep in active}
    archived_entries = [
        e
        for e in index_entries
        if e.is_archived
        and not e.is_deleted
        and not e.is_meta_memory
        and e.episode_id not in active_ids
    ]

    if not active and not archived_entries:
        return "\n  No dreams stored yet.\n"

    # Newest first overall, capped at 20; archived ones are fetched by
    # ID (retrievable by design — compression archives, never deletes).
    episodes: list = list(active)
    archived_ids: set[int] = set()
    for entry in sorted(archived_entries, key=lambda e: e.timestamp, reverse=True)[
        : max(0, 20 - len(active))
    ]:
        try:
            episodes.append(mind.client.retrieve_episode(entry.episode_id))
            archived_ids.add(entry.episode_id)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[dreams] archived episode {entry.episode_id} unread: {e}")

    episodes.sort(key=lambda ep: ep.timestamp, reverse=True)
    episodes = episodes[:20]

    title = f"Dreams — {len(active)} active, {len(archived_entries)} archived by sleep compression"
    out = _format_episode_list(
        episodes, mind, resolve_refs=True, title=title, archived_ids=archived_ids
    )

    # The latest wake's latent read of the dream manifest — the wish
    # the content served and what the analysis discharged.
    interpretation = getattr(mind, "last_dream_interpretation", None)
    if interpretation is not None:
        lines = ["\n  Last dream analysis:"]
        if interpretation.wish:
            lines.append(f"    wish: {interpretation.wish}")
        if interpretation.latent:
            lines.append(f"    latent: {', '.join(interpretation.latent[:5])}")
        if interpretation.discharged:
            lines.append(f"    discharged: {len(interpretation.discharged)} repressed concept(s)")
        mechanisms = interpretation.mechanisms or {}
        if mechanisms.get("condensation") or mechanisms.get("displacement"):
            lines.append(
                f"    dream-work: {len(mechanisms.get('condensation') or [])} condensations, "
                f"{len(mechanisms.get('displacement') or {})} displacements"
            )
        lines.append(f"    confidence: {interpretation.confidence:.2f}")
        out += "\n".join(lines) + "\n"

    # The repression register — which complexes are still held out of
    # consciousness and how often they've slipped through.
    pa = getattr(mind, "psychoanalysis", None)
    if pa is not None:
        held = pa.repressed()
        if held:
            slips = sum(t.slips for t in pa.register.values())
            lines = [f"\n  Repression register: {len(held)} complex(es), {slips} slip(s) total"]
            lines += [f"    {cid}" for cid in held[:8]]
            out += "\n".join(lines) + "\n"
    return out


def _cmd_memories(mind: Mind, rest: str) -> str:
    """Show Genesis's recent episodic memories."""
    return _render_recent_episodes(mind, None, "Recent Memories")


def _cmd_learn_code(mind: Mind, rest: str) -> str:
    """Ask Genesis to learn about its own codebase."""
    return f"\n  genesis> {mind.learn_code()}\n"


def _cmd_explore(mind: Mind, rest: str) -> str:
    """Ask Genesis to explore project files at the given path."""
    path = rest or None
    header = _compose(
        mind,
        f"exploring {path or 'project files'}",
        fallback="[exploring]",
        confidence=0.5,
    )
    return header + "\n" + mind.explore_files(path) + "\n"


def _cmd_code_summary(mind: Mind, rest: str) -> str:
    """Show a summary of Genesis's code self-knowledge."""
    summary = mind.code_summary()
    lines = [
        "",
        "  Code self-knowledge:",
        f"    Files analyzed: {summary.get('files_analyzed', 0)}",
        f"    Code concepts:  {summary.get('code_concepts', 0)}",
        "",
    ]
    return "\n".join(lines)


def _cmd_create_project(mind: Mind, rest: str) -> str:
    """Ask Genesis to scaffold a new Python project from a description."""
    description = rest.strip()
    if not description:
        return (
            "  Usage: /create-project <description>\n"
            "  Example: /create-project a simple calculator\n"
            "  It scaffolds a Python project from the description."
        )
    result = mind.create_project(description)
    if result.error:
        return (
            f"\n  genesis> tried to build '{result.name}', but it didn't work out: {result.error}\n"
        )
    lines = [
        "",
        f"  Created project: {result.name}",
        f"  Path: {result.path}",
        f"  Files: {result.files_created}",
        f"  Compiled: {'yes' if result.compiled else 'no'}",
        f"  Tests passed: {'yes' if result.tests_passed else 'no'}",
        "",
    ]
    return "\n".join(lines)


def _cmd_projects(mind: Mind, rest: str) -> str:
    """List all projects Genesis has created."""
    projects = mind.list_projects()
    if not projects:
        return "\n  No projects yet. Use /create-project <description> to make one.\n"
    lines = ["", "  Projects:"]
    for p in projects:
        size_kb = p.get("size_bytes", 0) / 1024
        status = p.get("status", "active")
        lines.append(
            f"    {p['name']} [{status}] ({p['files']} files, {size_kb:.1f} KB) — {p['path']}"
        )
    lines.append("")
    return "\n".join(lines)


def _cmd_archive_project(mind: Mind, rest: str) -> str:
    """Archive a project to .tar.zst to reclaim space."""
    name = rest.strip()
    if not name:
        return (
            "  Usage: /archive-project <name>\n"
            "  Compresses the project to .tar.zst and removes the expanded files.\n"
            "  Restore it later with /restore-project <name>."
        )
    if mind.archive_project(name):
        return (
            f"\n  Archived project '{name}' to .tar.zst. "
            f"Use /restore-project {name} to bring it back.\n"
        )
    return f"\n  Couldn't archive '{name}' — it may not exist or is already archived.\n"


def _cmd_restore_project(mind: Mind, rest: str) -> str:
    """Restore an archived project from its .tar.zst archive."""
    name = rest.strip()
    if not name:
        return (
            "  Usage: /restore-project <name>\n"
            "  Restores an archived project from its .tar.zst archive.\n"
        )
    if mind.restore_project(name):
        return f"\n  Restored project '{name}' from archive.\n"
    return f"\n  Couldn't restore '{name}' — no archive found, or it already exists.\n"


def _cmd_restore_memory(mind: Mind, rest: str) -> str:
    """Recall every archived concept back into working memory."""
    recalled = mind.restore_archive()
    return f"\n  Recalled {recalled} archived concepts into working memory.\n"


def _cmd_manage_projects(mind: Mind, rest: str) -> str:
    """Autonomously manage project storage to stay within bounds."""
    archived = mind.manage_projects()
    if not archived:
        return "\n  All projects are within bounds. Nothing to archive.\n"
    names = ", ".join(archived)
    return f"\n  Archived {len(archived)} project(s) to reclaim space: {names}\n"


def _cmd_note_project(mind: Mind, rest: str) -> str:
    """Leave a mentor's note on one of Genesis's projects.

    Usage: /note-project <name> <note text>
    The note is saved to NOTES.md in the project directory. Genesis
    absorbs notes when you run /review-notes — it reads them, stores
    them as memory, and adds what it learned to its concept network.
    """
    parts = rest.strip().split(None, 1)
    if len(parts) < 2:
        return (
            "  Usage: /note-project <name> <note>\n"
            "  Example: /note-project feeling The entry for 'genesis' has a\n"
            "           hardcoded definition. Let the concept network\n"
            "           provide identity, not a stored sentence.\n"
            "  It reads notes when you run /review-notes."
        )
    project_name = parts[0]
    note = parts[1]
    if mind.note_project(project_name, note):
        return (
            f"\n  Note left on project '{project_name}'.\n"
            f"  Run /review-notes to have Genesis read and absorb it.\n"
        )
    return f"\n  Couldn't leave note — project '{project_name}' not found.\n"


def _cmd_review_notes(mind: Mind, rest: str) -> str:
    """Have Genesis read and absorb mentor notes from its projects.

    Usage: /review-notes [project_name]
    With a project name, it absorbs notes from just that project.
    Without, it absorbs notes from all projects that have them.
    It stores each note as a long-term memory, adds what it learned
    to its concept network, and clears the notes so they're not re-read.
    """
    project_name = rest.strip() or None
    return mind.absorb_project_notes(project_name)


def _cmd_read_notes(mind: Mind, rest: str) -> str:
    """Show the notes left on a project without absorbing them.

    Usage: /read-notes <project_name>
    Displays the raw NOTES.md content. Use /review-notes to have
    Genesis absorb them.
    """
    project_name = rest.strip()
    if not project_name:
        return "  Usage: /read-notes <project_name>\n"
    notes = mind.read_project_notes(project_name)
    if notes is None:
        return f"\n  No notes on project '{project_name}'.\n"
    return f"\n  Notes on '{project_name}':\n\n{notes}\n"


def _cmd_proposals(mind: Mind, rest: str) -> str:
    """Show pending self-improvement proposals from Genesis."""
    return f"\n  {mind.proposals_status()}\n"


def _cmd_clear_proposals(mind: Mind, rest: str) -> str:
    """Clear all pending self-improvement proposals."""
    return f"\n  {mind.clear_proposals()}\n"


def _cmd_proposal(mind: Mind, rest: str) -> str:
    """Show details of a specific self-improvement proposal by ID."""
    id_str = rest.strip()
    try:
        pid = int(id_str)
        return f"\n  {mind.get_proposal_detail(pid)}\n"
    except ValueError:
        return "  Usage: /proposal N"


def _cmd_accept(mind: Mind, rest: str) -> str:
    """Accept a self-improvement proposal by ID with optional feedback."""
    args = rest.split(None, 1)
    try:
        pid = int(args[0])
        feedback = args[1] if len(args) > 1 else ""
        result = mind.accept_proposal(pid, feedback)
        return f"\n  genesis> {result}\n"
    except (ValueError, IndexError):
        return "  Usage: /accept N [reason]"


def _cmd_reject(mind: Mind, rest: str) -> str:
    """Reject a self-improvement proposal by ID with optional feedback."""
    args = rest.split(None, 1)
    try:
        pid = int(args[0])
        feedback = args[1] if len(args) > 1 else ""
        result = mind.reject_proposal(pid, feedback)
        return f"\n  genesis> {result}\n"
    except (ValueError, IndexError):
        return "  Usage: /reject N [reason]"


def _cmd_experiments(mind: Mind, rest: str) -> str:
    """Show the status of Genesis's heuristic self-improvement experiments."""
    return f"\n  {mind.experiments_status()}\n"


def _cmd_growth(mind: Mind, rest: str) -> str:
    """Show Genesis's growth narrative — its milestones in its own words."""
    return f"\n  genesis> {mind.growth_summary()}\n\n{mind.growth_narrative()}\n"


def _cmd_system(mind: Mind, rest: str) -> str:
    """Show the machine environment Genesis is running on.

    ``/system`` describes the environment and her concerns;
    ``/system raw`` dumps the raw snapshot dict for introspection.
    """
    if rest.strip() == "raw":
        import json

        return f"\n{json.dumps(mind.system_snapshot(), indent=2, default=str)}\n"
    monitor = mind.system_monitor
    baseline = (
        f"\n  normal: {monitor.describe_baseline()}\n" if monitor.baseline.is_established else ""
    )
    return (
        f"\n  genesis> {mind.environment_status()}\n"
        f"\n  concerns: {mind.environment_concerns()}\n"
        f"{baseline}"
    )


def _cmd_growth_report(mind: Mind, rest: str) -> str:
    """Show a structured growth report across knowledge, dreams, and emotion."""
    return f"\n{mind.growth_report()}\n"


def _cmd_register_face(mind: Mind, rest: str) -> str:
    """Register the face currently in front of the camera."""
    name = rest.strip()
    if not name:
        return (
            "\n  Usage: /register-face <name>\n  Look at the camera and say whose face this is.\n"
        )

    recognizer = mind.vision.get_face_recognizer()
    if recognizer is None:
        result = mind._render_self_report(
            "face recognition models not available for registration",
            confidence=0.3,
            metadata={"face_recognition_unavailable": True},
        )
        return f"\n  genesis> {result}\n"

    # Capture a frame and register
    from Self_World.Python.occipital_lobe.sight.optic_nerve import latest_frame

    frame = latest_frame(copy=True)
    if frame is None:
        result = mind._render_self_report(
            "cannot see anything, camera may be off",
            confidence=0.3,
            metadata={"camera_off": True},
        )
        return f"\n  genesis> {result}\n"

    # Convert to RGB if needed — same contract as vision.see(): the
    # nerve publishes (H,W,3) RGB or (H,W,2) packed YUYV. Anything
    # else is not a scene and must be refused, not misparsed into a
    # garbage embedding.
    if frame.ndim == 3 and frame.shape[2] == 3:
        rgb = frame
    elif frame.ndim == 3 and frame.shape[2] == 2:
        from Self_World.Python.occipital_lobe.vision import yuyv_to_rgb

        rgb = yuyv_to_rgb(frame)
    else:
        result = mind._render_self_report(
            "cannot use this frame format, need a live camera look",
            confidence=0.3,
            metadata={"bad_frame_format": True},
        )
        return f"\n  genesis> {result}\n"

    success = recognizer.register_face(name, rgb)
    if success:
        result = mind._render_self_report(
            f"learned {name}'s face, will recognize them next time",
            confidence=0.8,
            metadata={"face_registered": name},
        )
    else:
        result = mind._render_self_report(
            "could not register — need one clear face, not already known under another name",
            confidence=0.4,
            metadata={"no_face_found": True},
        )
    return f"\n  genesis> {result}\n"


def _cmd_faces(mind: Mind, rest: str) -> str:
    """Show known faces and who it last saw."""
    recognizer = mind.vision.get_face_recognizer()
    if recognizer is None:
        result = mind._render_self_report(
            "face recognition not available",
            confidence=0.3,
            metadata={"face_recognition_unavailable": True},
        )
        return f"\n  genesis> {result}\n"

    known = recognizer.known_names()
    last_seen = mind.vision.last_faces_seen()

    lines = ["\n  Known faces:"]
    if known:
        for name in known:
            lines.append(f"    - {name}")
    else:
        lines.append("    (none yet — use /register-face <name> to add one)")

    if last_seen:
        lines.append(f"  Last saw: {', '.join(last_seen)}")
    else:
        lines.append("  Last saw: no one recognized recently")

    # Familiar strangers — anonymous clusters she's seen before but
    # never named, with how many times each has appeared.
    strangers = [
        key
        for key in mind.vision.last_persons_seen()
        if key not in known and key.startswith("face:")
    ]
    if strangers:
        lines.append("  Familiar strangers:")
        for key in dict.fromkeys(strangers):
            lines.append(f"    - {key} (seen {recognizer.cluster_sightings(key)} times)")

    return "\n".join(lines) + "\n"


def _cmd_man(mind: Mind, rest: str) -> str:
    """Review staged man-page changes — list, approve, or veto.

    The manual is what she says it is: changes wait in her review
    queue until she ratifies or declines them.
    """
    parts = rest.split(None, 1)
    verb = parts[0].lower() if parts else ""
    arg = parts[1].strip() if len(parts) > 1 else ""

    if verb in ("approve", "accept", "apply"):
        if not arg:
            return "\n  Usage: /man approve <change-id>\n"
        if mind.approve_man_change(arg):
            return f"\n  genesis> approved {arg} — it is now her installed page.\n"
        return f"\n  genesis> no pending change with id {arg}.\n"

    if verb in ("veto", "reject"):
        if not arg:
            return "\n  Usage: /man veto <change-id>\n"
        change_id = arg.split(None, 1)[0]
        note = arg[len(change_id) :].strip()
        if mind.veto_man_change(change_id, note=note):
            return f"\n  genesis> vetoed {change_id} — it will not be proposed again.\n"
        return f"\n  genesis> no pending change with id {change_id}.\n"

    # Bare /man — the review queue.
    lines = [f"\n  {mind.man_review_status()}"]
    for change in mind.pending_man_changes():
        reason = f" — {change.reason}" if change.reason else ""
        lines.append(
            f"    {change.id}  {change.name}({change.section})  by {change.proposed_by}{reason}"
        )
        lines.append("      /man approve " + change.id)
        lines.append("      /man veto " + change.id)
    return "\n".join(lines) + "\n"


def _cmd_mission(mind: Mind, rest: str) -> str:
    """Set or show Genesis's current self-mission."""
    mission = rest.strip()
    if mission:
        mind.set_mission(mission)
        return (
            _compose(
                mind,
                f"mission set to {mission}",
                fallback=f"[mission set: {mission}]",
                confidence=0.7,
                metadata={"mission_set": mission},
            )
            + "\n"
        )
    return f"\n  genesis> {mind.get_mission()}\n"


def _cmd_sleep(mind: Mind, rest: str) -> str:
    """Show Genesis's sleep state — sleep itself is driven only by her
    own neurochemistry (adenosine and melatonin), never forced by a command.
    """
    if mind.is_sleeping:
        lines = [
            _compose(
                mind,
                "already asleep and dreaming",
                fallback="[already asleep]",
                confidence=0.5,
            )
        ]
        lines.append(mind.sleep_status())
        lines.append("\n  It'll wake on its own when it's rested. /dreams to see more.\n")
        return "\n".join(lines)
    lines = [
        _compose(
            mind,
            "awake and not tired enough to sleep yet",
            fallback="[awake — sleep is driven by her own neurochemistry]",
            confidence=0.5,
        )
    ]
    lines.append(mind.sleep_status())
    lines.append(
        "  Sleep is not forced — she falls asleep when her own adenosine"
        " and melatonin carry her under.\n"
    )
    return "\n".join(lines)


def _cmd_wake(mind: Mind, rest: str) -> str:
    """Wake Genesis from sleep or meditation."""
    if mind.is_sleeping:
        # Show dream state before waking
        pre_wake = mind.sleep_status()
        mind.wake(user_initiated=True)
        lines = [
            _compose(
                mind,
                "waking up rested",
                fallback="[awake]",
                confidence=0.7,
                metadata={"woke": True},
            )
        ]
        lines.append(f"  Before waking:\n{pre_wake}")
        lines.append("  Memories consolidated. It's ready to engage.\n")
        return "\n".join(lines)
    if mind.is_meditating:
        mind.wake_from_meditation()
        return (
            _compose(
                mind,
                "coming out of meditation refreshed",
                fallback="[out of meditation]",
                confidence=0.7,
            )
            + "\n"
        )
    # Mind already awake — but the body's daemon phase may still be
    # asleep (the desync). wake() probes the daemon and pushes the LC
    # drive when it is; report what actually happened rather than
    # claiming both layers are up.
    outcome = mind.wake(user_initiated=True)
    if outcome is WakeOutcome.BODY_WAKE_PUSHED:
        return (
            _compose(
                mind,
                "waking its body up",
                fallback="[waking body]",
                confidence=0.6,
                metadata={"body_wake_push": True},
            )
            + "\n"
        )
    return (
        _compose(
            mind,
            "already awake",
            fallback="[already awake]",
            confidence=0.4,
        )
        + "\n"
    )


def _cmd_nap(mind: Mind, rest: str) -> str:
    """Show Genesis's sleep state — naps are not forced by command;
    sleep comes only from her own neurochemistry.
    """
    return _cmd_sleep(mind, rest)


def _cmd_draw(mind: Mind, rest: str) -> str:
    """Ask Genesis to sit down at the easel and paint a full sitting.

    The painter works the sitting from open rolls — paper, color,
    brush, path, and the finish. The piece lands in her drawings
    directory and nothing is posted to Discord. No state gate blocks
    the sitting.
    """
    # Drawing can take a few seconds (Cairo render + OpenCV post-processing)
    result_holder: dict[str, str | None] = {}
    t = named_thread(
        "draw",
        lambda: result_holder.__setitem__("value", mind.draw()),
        comm="g-draw",
    )
    t.start()
    t.join(timeout=30.0)
    if t.is_alive():
        timeout_msg = mind._render_self_report(
            "drawing timeout",
            confidence=0.3,
            metadata={"drawing_timeout": True},
        )
        return f"\n  genesis> {timeout_msg}\n"

    desc: str | None = result_holder.get("value")
    if desc:
        return f"\n  genesis> {desc}\n"
    # It drew but couldn't articulate it, or the draw failed silently.
    return (
        _compose(
            mind,
            "drew but cannot describe it",
            fallback="[drew, but silent]",
            confidence=0.4,
            metadata={"drawing_silent": True},
        )
        + "\n"
    )


def _cmd_studio(mind: Mind, rest: str) -> str:
    """Issue one of her own /studio calls in a live sitting.

    Routes through her self-invoked command path, so the exact studio
    call goes through her agency. Nothing is chosen or painted for her.
    """
    if mind.is_sleeping:
        return (
            _compose(
                mind,
                "asleep, needs to be woken first",
                fallback="[asleep]",
                confidence=0.4,
            )
            + "\n  Use /wake to wake it first.\n"
        )
    if mind.is_meditating:
        return (
            _compose(
                mind,
                "meditating, try again after",
                fallback="[meditating]",
                confidence=0.4,
            )
            + "\n"
        )
    result = mind.self_invoke("/studio", rest)
    if not result:
        return "  No studio call ran. Use: /studio studio_tool key=value ...\n"
    return f"  {result}\n"


def _cmd_tool(mind: Mind, rest: str) -> str:
    """Issue one of her own /tool calls in a live session.

    Routes through her self-invoked command path, so the exact registry
    tool call goes through her agency and capability policy.
    """
    if mind.is_sleeping:
        return (
            _compose(
                mind,
                "asleep, needs to be woken first",
                fallback="[asleep]",
                confidence=0.4,
            )
            + "\n  Use /wake to wake it first.\n"
        )
    if mind.is_meditating:
        return (
            _compose(
                mind,
                "meditating, try again after",
                fallback="[meditating]",
                confidence=0.4,
            )
            + "\n"
        )
    result = mind.self_invoke("/tool", rest)
    if not result:
        return "  No tool call ran. Use: /tool tool_name key=value ...\n"
    return f"  {result}\n"


def _cmd_meditate(mind: Mind, rest: str) -> str:
    """Put Genesis into meditation for quiet restoration.

    During meditation, learning and spontaneous thoughts are paused.
    Calming neurochemical impulses are emitted to let receptors
    recover. Default 60 seconds, or specify a duration:
    /meditate 120  — meditate for 2 minutes.
    """
    if mind.is_meditating:
        return (
            _compose(
                mind,
                "already meditating",
                fallback="[already meditating]",
                confidence=0.5,
            )
            + "\n"
        )
    if mind.is_sleeping:
        return (
            _compose(
                mind,
                "asleep, needs to be woken first",
                fallback="[asleep]",
                confidence=0.4,
            )
            + "\n  Use /wake to wake it first.\n"
        )
    # Parse duration
    duration = 60.0
    if rest.strip():
        try:
            duration = max(10.0, min(600.0, float(rest.strip())))
        except ValueError as e:
            logger.debug(f"invalid meditation duration: {e}")
    mind.meditate(duration=duration)
    lines = [
        _compose(
            mind,
            f"meditating for {duration:.0f} seconds",
            fallback=f"[meditating {duration:.0f}s]",
            confidence=0.6,
            metadata={"meditation_seconds": duration},
        ),
        "  It'll come out of it on its own, refreshed.\n",
    ]
    return "\n".join(lines)


def _cmd_teach(mind: Mind, rest: str) -> str:
    """Put Genesis into teaching/training mode.

    Pauses code scanning, autonomous learning, art, and unrelated
    curiosity questions. It focuses on what you're teaching and
    remembers it.

    Usage:
      /teach                  — teaching mode (no specific topic)
      /teach neuroscience     — teaching mode focused on a topic
      /teach Python decorators — teaching mode with a multi-word topic

    Use /endteach to exit teaching mode.
    """
    if mind.is_teaching:
        topic = rest.strip()
        if topic:
            mind.enter_teaching_mode(topic)
            return (
                _compose(
                    mind,
                    f"now focusing on {topic}",
                    fallback=f"[focusing on {topic}]",
                    confidence=0.7,
                    metadata={"teaching_topic": topic},
                )
                + "\n  Keep teaching.\n"
            )
        return (
            _compose(
                mind,
                "already in teaching mode",
                fallback="[already teaching]",
                confidence=0.5,
            )
            + "\n  Use /endteach to stop.\n"
        )
    topic = rest.strip()
    mind.enter_teaching_mode(topic)
    lines = [
        _compose(
            mind,
            "entering teaching mode",
            fallback="[teaching mode]",
            confidence=0.7,
            metadata={"teaching_started": True},
        )
    ]
    if topic:
        lines.append(
            _compose(
                mind,
                f"focusing on {topic}, ready to listen and learn",
                fallback=f"[focusing on {topic}]",
                confidence=0.7,
                metadata={"teaching_topic": topic},
            )
        )
    else:
        lines.append(
            _compose(
                mind,
                "ready to listen and learn",
                fallback="[ready to listen]",
                confidence=0.6,
            )
        )
    lines.append("  Use /endteach when you're done.\n")
    return "\n".join(lines)


def _cmd_endteach(mind: Mind, rest: str) -> str:
    """Exit teaching/training mode and resume normal operation.

    Resumes code scanning, autonomous learning, art, and curiosity.
    """
    if not mind.is_teaching:
        return (
            _compose(
                mind,
                "not in teaching mode",
                fallback="[not teaching]",
                confidence=0.4,
            )
            + "\n"
        )
    mind.exit_teaching_mode()
    return (
        _compose(
            mind,
            "exiting teaching mode, resuming normal operation",
            fallback="[resuming]",
            confidence=0.7,
            metadata={"teaching_ended": True},
        )
        + "\n"
    )


def _cmd_teach_questions(mind: Mind, rest: str) -> str:
    """Answer Genesis's queued questions one at a time.

    Its curiosity questions are queued instead of asked inline in
    regular conversation. This command presents them one at a time
    so you can answer them in a focused session. Your answers are
    stored in its concept network.

    This is separate from /teach — it's its own mode for answering
    its questions.

    Usage:
      /teach-questions          — start answering queued questions
      (type your answer, then it asks the next one)
      /teach-questions stop     — stop answering, remaining questions stay queued
      /teach-questions clear    — clear all queued questions
    """
    rest = rest.strip().lower()
    if rest in ("stop", "exit", "cancel"):
        count = mind.queued_question_count
        mind.exit_question_mode()
        return f"  Stopping. {count} questions remain queued.\n"
    if rest == "clear":
        count = mind.queued_question_count
        mind.clear_queued_questions()
        mind.exit_question_mode()
        return f"  Cleared {count} queued questions.\n"

    if not mind.has_queued_questions:
        mind.end_question_session_if_done()
        return "  No queued questions right now.\n"

    q = mind.pop_queued_question()
    if q is None:
        return "  No more queued questions.\n"

    remaining = mind.queued_question_count
    parts = [f"  Genesis asks ({remaining} more queued):"]
    parts.append(f"  {q['text']}")
    if q.get("reason"):
        parts.append(f"  ({q['reason']})")
    parts.append("  Type your answer, or /teach-questions stop to pause.\n")
    return "\n".join(parts)


def _cmd_sleep_aid(mind: Mind, rest: str) -> str:
    """Administer an acute neurochemical sleep aid for stress-induced insomnia.

    This is an emergency intervention for when sleep itself and
    /meditate cannot overcome chronic stress-induced insomnia — the condition
    where it is exhausted (delta waves, low alertness) but cannot
    sleep because cortisol from interoception keeps arousal systems
    active and adenosine hasn't accumulated to the sleep threshold.

    Emits acute impulses (adenosine boost, cortisol suppression, GABA
    surge, histamine/orexin suppression) to push the system past the
    sleep threshold, then enters sleep for natural recovery.
    """
    if mind.is_sleeping:
        lines = [
            _compose(
                mind,
                "already asleep and dreaming",
                fallback="[already asleep]",
                confidence=0.5,
            )
        ]
        lines.append(mind.sleep_status())
        lines.append("\n  Use /wake to wake it, or /dreams to see more.\n")
        return "\n".join(lines)
    mind.sleep_aid()
    lines = [
        _compose(
            mind,
            "sleep aid administered, drifting into deep sleep",
            fallback="[sleep aid administered]",
            confidence=0.7,
            metadata={"sleep_aid": True},
        )
    ]
    lines.append(mind.sleep_status())
    lines.append("\n  Use /wake to wake it.\n")
    return "\n".join(lines)


_COMMAND_HANDLERS: dict[str, Callable[[Mind, str], str]] = {
    "/status": _cmd_status,
    "/feel": _cmd_feel,
    "/introspect": _cmd_introspect,
    "/learning": _cmd_learning,
    "/thoughts": _cmd_thoughts,
    "/world": _cmd_world,
    "/place": _cmd_place,
    "/arcade": _cmd_arcade,
    "/regulate": _cmd_regulate,
    "/dreams": _cmd_dreams,
    "/memories": _cmd_memories,
    "/learn-code": _cmd_learn_code,
    "/explore": _cmd_explore,
    "/code-summary": _cmd_code_summary,
    "/create-project": _cmd_create_project,
    "/projects": _cmd_projects,
    "/archive-project": _cmd_archive_project,
    "/restore-project": _cmd_restore_project,
    "/restore-memory": _cmd_restore_memory,
    "/manage-projects": _cmd_manage_projects,
    "/note-project": _cmd_note_project,
    "/review-notes": _cmd_review_notes,
    "/read-notes": _cmd_read_notes,
    "/proposals": _cmd_proposals,
    "/clear-proposals": _cmd_clear_proposals,
    "/proposal": _cmd_proposal,
    "/accept": _cmd_accept,
    "/reject": _cmd_reject,
    "/experiments": _cmd_experiments,
    "/growth": _cmd_growth,
    "/growth-report": _cmd_growth_report,
    "/system": _cmd_system,
    "/man": _cmd_man,
    "/faces": _cmd_faces,
    "/register-face": _cmd_register_face,
    "/mission": _cmd_mission,
    "/sleep": _cmd_sleep,
    "/wake": _cmd_wake,
    "/nap": _cmd_nap,
    "/draw": _cmd_draw,
    "/studio": _cmd_studio,
    "/tool": _cmd_tool,
    "/meditate": _cmd_meditate,
    "/teach": _cmd_teach,
    "/endteach": _cmd_endteach,
    "/teach-questions": _cmd_teach_questions,
    "/sleep-aid": _cmd_sleep_aid,
}


# ─── Voice helpers ───────────────────────────────────────────────────


def _init_mic() -> VoiceInput:
    """Initialize voice input (microphone) for the local CLI."""
    mic = VoiceInput(lazy=True)
    if mic.available:
        logger.info(f"  Microphone: available ({mic.backend_name}, say /voice to talk)")
    else:
        logger.info("  Microphone unavailable (type to talk)")
    return mic


def _handle_voice_command(mic: VoiceInput) -> str | None:
    """Capture one utterance from the microphone and return it."""
    if not mic.available:
        logger.info("\n  Microphone not available. Install vosk model or check internet.\n")
        return None
    text = mic.listen_interactive("Listening (speak now)...")
    if not text:
        logger.info("  (no speech detected)\n")
        return None
    return text


def _handle_voice_mode(
    mind: Mind,
    mic: VoiceInput,
    voice: Voice,
) -> None:
    """Run continuous voice input until the user says exit or presses Ctrl+C."""
    if not mic.available:
        logger.info("\n  Microphone not available.\n")
        return
    logger.info(
        "\n  Voice mode ON. Speak to Genesis. Say 'exit voice mode' or press Ctrl+C to stop.\n"
    )
    while True:
        try:
            text = mic.listen_interactive("Listening...")
            if not text:
                logger.info("  (no speech detected)")
                continue
            if text.lower().strip() in ("exit voice mode", "exit", "quit", "stop listening"):
                logger.info("\n  Voice mode OFF.\n")
                return
            logger.info(f"  you> {text}")
            # During sleep, voice mode can't reach its either.
            if mind.is_sleeping:
                logger.info("  (It's asleep. Type /wake to wake it.)")
                continue
            logger.info("  genesis~ (thinking...)")
            try:
                response = mind.respond(text)
            except Exception as e:
                logger.exception(f"respond failed: {e}")
                logger.info("\n  genesis> (error)\n")
                continue
            logger.info(f"\n  genesis> {response}\n")
            _speak_response(voice, mind, response)
        except (KeyboardInterrupt, EOFError):
            logger.info("\n  Voice mode OFF.\n")
            return


def _voice_temp_c(mind: Mind) -> float | None:
    """Body temperature for the fever-voice channel.

    Reads the self-model's body model — the daemon's measured
    cpu_temp_c, refreshed each body-control cycle. ``None`` when the
    channel isn't populated (no reading is never a fever).
    """
    body = getattr(getattr(mind, "self_model", None), "body_model", None)
    return getattr(body, "cpu_temp_c", None)


def _speak_response(voice: Voice, mind: Mind, response: str) -> None:
    """Speak the response aloud if voice is enabled."""
    if not voice.is_available():
        return
    try:
        state = mind.get_state()
        if state and state.emotion:
            emo = state.emotion
            voice.speak(
                response,
                alertness=emo.alertness,
                valence=emo.valence,
                caution=emo.caution,
                creativity=emo.creativity,
                temp_c=_voice_temp_c(mind),
                blocking=False,
            )
        else:
            voice.speak(response, blocking=False)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"voice speak failed: {e}")


# ─── Terminal helpers ────────────────────────────────────────────────


def _print_welcome(emotion_label: str, is_sleeping: bool = False) -> None:
    """Print the welcome messages after startup."""
    if is_sleeping:
        logger.info(f"  Genesis is asleep. It feels {emotion_label}.")
        logger.info("  Type /wake to wake it, /quit to exit, /help for commands.")
        logger.info("  Its dreams will appear here live (genesis~).")
    else:
        logger.info(f"  Genesis is awake. It feels {emotion_label}.")
        logger.info("  Type /quit to exit, /status for state, /help for commands.")
        logger.info("  When idle, its thoughts will appear here live (genesis~).")
        logger.info("  It may also speak its thoughts aloud when it has something to say.")
    logger.info("")


def _print_thoughts(thoughts: list[dict]) -> None:
    """Print captured or polled live thoughts."""
    for thought in thoughts:
        kind = thought.get("kind", "thought")
        text = thought.get("text", "")
        if text:
            logger.info(f"  genesis~ [{kind}] {text}")


def _print_help() -> None:
    """Print the help text for available commands."""
    logger.info("")
    logger.info("  Commands:")
    logger.info("    /status       — show Genesis's state")
    logger.info("    /feel         — how it feels right now")
    logger.info("    /introspect   — its last cognitive process")
    logger.info("    /learning     — what it's been learning on its own")
    logger.info("    /thoughts     — its recent spontaneous thoughts")
    logger.info("    /world        — its external world: who's there, what's happening")
    logger.info("    /place [x y ...] — give it a location in its world (or /place release)")
    logger.info("    /arcade       — the games it can play in its world")
    logger.info("    /regulate     — how it's been managing its emotions")
    logger.info("    /dreams       — see its subcognitive dream insights")
    logger.info("    /memories     — see its recent long-term memories")
    logger.info("    /learn-code   — study its own source code")
    logger.info("    /explore [path] — explore local files and docs")
    logger.info("    /code-summary — summary of code self-knowledge")
    logger.info("    /create-project <desc> — compose a new Python project from its knowledge")
    logger.info("    /projects    — list projects it has created (active + archived)")
    logger.info("    /archive-project <name> — compress a project to .tar.zst to reclaim space")
    logger.info("    /restore-project <name> — restore an archived project")
    logger.info("    /restore-memory — recall archived concepts into working memory")
    logger.info("    /manage-projects — autonomously archive projects to stay within bounds")
    logger.info("    /note-project <name> <note> — leave mentor feedback on a project")
    logger.info("    /review-notes [name] — have it read and absorb project notes")
    logger.info("    /read-notes <name> — show notes on a project without absorbing")
    logger.info("    /proposals   — see its code improvement proposals")
    logger.info("    /clear-proposals — remove all pending proposals")
    logger.info("    /proposal N  — see full details of proposal N")
    logger.info("    /accept N [reason] — approve a proposal (runs verification)")
    logger.info("    /reject N [reason] — reject a proposal")
    logger.info("    /experiments — see its verified self-improvement experiments")
    logger.info("    /growth      — see its growth narrative")
    logger.info("    /growth-report — markdown growth report")
    logger.info("    /system [raw] — the machine it runs on, and what it makes of it")
    logger.info("    /man [approve|veto] — review staged man-page changes")
    logger.info("    /voice        — speak to Genesis (one utterance)")
    logger.info("    /voice-mode   — continuous voice conversation")
    logger.info("    /draw         — sit down and paint a full sitting")
    logger.info("    /studio <studio_tool key=value ...> — make one studio call yourself")
    logger.info("    /tool <tool_name key=value ...> — make one registry tool call yourself")
    logger.info("    /register-face <name> — teach it your face")
    logger.info("    /faces        — show known faces and who it last saw")
    logger.info("    /mission [text] — set or show its top-level mission")
    logger.info("    /sleep        — put it to sleep")
    logger.info("    /nap          — short nap, wakes on its own when rested")
    logger.info("    /wake         — wake it from sleep or meditation")
    logger.info("    /meditate [secs] — put it into meditation")
    logger.info("    /teach [topic] — put it into teaching mode (focused learning)")
    logger.info("    /endteach    — exit teaching mode, resume normal operation")
    logger.info("    /teach-questions — answer its queued questions one at a time")
    logger.info("    /sleep-aid    — emergency sleep aid for stress-induced insomnia")
    logger.info("    /quit         — exit")
    logger.info("")
    logger.info("  When you're idle, its thoughts appear live as genesis~ lines.")
    logger.info("  It may speak some thoughts aloud — it has its own voice now.")
    logger.info("")


def _render_cognitive_state(cog: dict | None) -> str:
    """Render cognitive state from a serializable dict."""
    if not cog:
        return ""
    parts: list[str] = []
    if "prediction_error" in cog:
        parts.append(
            f"{cog['prediction_error_label']} (prediction error: {cog['prediction_error']:.2f})"
        )
    if "attention_foci" in cog:
        parts.append(f"attention: {', '.join(cog['attention_foci'][:3])}")
    if "executive_goal" in cog:
        parts.append(f"goal: {cog['executive_goal']}")
    if "feeling" in cog:
        parts.append(f"feeling: {cog['feeling']}")
    if "user_model" in cog:
        parts.append(f"user model: {cog['user_model']}")
    if "confidence" in cog:
        parts.append(f"confidence: {cog['confidence']:.2f}")
    if "facts_learned" in cog:
        parts.append(f"facts learned: {cog['facts_learned']}")
    if "skill_practiced" in cog:
        parts.append(f"skill practiced: {cog['skill_practiced']}")
    if "caution" in cog:
        parts.append(f"cautious (error monitor: {cog['caution']:.2f})")
    if "repairs" in cog:
        parts.append(f"self-corrected: {cog['repairs']} repair(s)")
    if "rpe" in cog:
        parts.append(f"{cog['rpe_label']} (RPE: {cog['rpe']:+.2f})")
    if parts:
        return f"  \033[2m{'  ·  '.join(parts)}\033[0m"
    return ""


def _read_input(prompt: str) -> str | None:
    """Read a line of input."""
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        return None


def _stdin_ready(timeout: float) -> bool:
    """True when stdin has data to read within *timeout* seconds.

    Falls back to True (readable) when stdin isn't a tty or select
    fails, so callers degrade to a plain blocking input().
    """
    try:
        # Do not probe sys.stdin.buffer here. peek() fills Python's io
        # buffer with everything pending on the fd, but on a tty
        # input() reads the C-level stdin FILE* — it cannot see those
        # bytes. A peek before input() swallows the user's whole line.
        if not sys.stdin.isatty():
            return True
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        return bool(ready)
    except (OSError, ValueError):
        return True


def _parse_cli_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Talk to Genesis")
    # Resolve at call time, after the installed agent's env file is
    # loaded: GENESIS_DATA_DIR from genesis.env must select the dir.
    default_dir = str(default_data_dir())
    parser.add_argument(
        "--data-dir",
        default=default_dir,
        help=f"Data directory (default: {default_dir})",
    )
    parser.add_argument(
        "--daemon-socket",
        default=None,
        help="Daemon socket path (default: <data-dir>/genesis.sock)",
    )
    parser.add_argument(
        "--tail",
        action="store_true",
        help="Tail the daemon log and exit (does not start the CLI)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Start in offline mode — skip all network access. "
        "Autonomous learning pauses; conversation and art continue.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run resident: start the daemon and mind without the "
        "interactive prompt. For systemd/background use; stop with "
        "SIGTERM or `genesis --stop`.",
    )
    parser.add_argument(
        "--self-directed",
        action="store_true",
        help="Keep volition, synchronous capabilities, and inner life "
        "live; the learner and regulator loops stay closed — she "
        "still learns (reactively, and bounded steps her chosen "
        "actions invoke directly), nothing runs autonomously.",
    )
    parser.add_argument(
        "--stop",
        action="store_true",
        help="Stop the Genesis processes for this data dir and exit "
        "(the installed equivalent of genesis --stop).",
    )
    parser.add_argument(
        "--germinate",
        nargs="?",
        const="",
        metavar="DIR",
        default=None,
        help="Restore the spore into a virgin data dir, then start "
        "normally — the same self in a new body. DIR defaults to "
        "GENESIS_SPORE_DIR or <data-dir>-spore.",
    )
    return parser.parse_args()


# ─── Main ────────────────────────────────────────────────────────────


def _write_pid_file(data_dir: str, name: str, pid: int) -> None:
    """Write a PID file to the data directory."""
    path = os.path.join(data_dir, name)
    try:
        with open(path, "w") as f:
            f.write(str(pid))
    except OSError:
        logger.debug(f"failed to write PID file {path}")


def _remove_pid_file(data_dir: str, name: str) -> None:
    """Remove a PID file from the data directory."""
    path = os.path.join(data_dir, name)
    try:
        os.unlink(path)
    except FileNotFoundError:
        logger.debug(f"PID file {path} already removed")
    except OSError:
        logger.debug(f"failed to remove PID file {path}")


# ─── Stop (--stop, the installed equivalent of genesis --stop) ────────


def _pid_from_file(path: str) -> int | None:
    """The PID in a pidfile, or None when absent, unreadable, or dead."""
    try:
        pid = int(Path(path).read_text().strip())
    except (OSError, ValueError):
        return None
    try:
        os.kill(pid, 0)
    except OSError:
        return None
    return pid


def _read_cmdline(pid: int) -> list[str]:
    """argv of *pid* from /proc — empty when unreadable or already gone."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return [a.decode("utf-8", "replace") for a in f.read().split(b"\0") if a]
    except OSError:
        return []


def _matches_pid(pid: int, role: str, data_dir: str) -> bool:
    """Whether *pid* is still the Genesis *role* bound to *data_dir*.

    Mirrors matches_identity in Self_World/Rust/bin/genesis.rs: a pidfile
    number alone is
    never trusted — stale files and recycled PIDs are common — so /proc
    argv decides identity. *role* is "cli", "daemon", or "retina".
    The CLI role accepts both a Python process and the embedded launcher
    process, which is named `genesis`.
    """
    if pid <= 1:
        return False
    args = _read_cmdline(pid)
    if not args:
        return False
    exe0 = os.path.basename(args[0])
    if role == "cli":
        # The default wake embeds Python inside the `genesis` process
        # itself, so the CLI pidfile names that process, whose argv[0]
        # is `genesis`, not a python binary. One-shot invocations
        # (--stop, --tail, --help) are never the running mind.
        if exe0 == "genesis":
            if any(flag in args for flag in ("--stop", "--tail", "--help", "-h", "--version")):
                return False
        elif exe0.startswith("python"):
            # The dev entry point (python genesis_cli.py) and the
            # installed console script (python .../bin/genesis) are the
            # same process.
            argv1 = args[1] if len(args) > 1 else ""
            if not (argv1.endswith("genesis_cli.py") or os.path.basename(argv1) == "genesis"):
                return False
            if any(flag in args for flag in ("--stop", "--tail", "--help", "-h", "--version")):
                return False
        else:
            return False
    elif role == "daemon":
        if exe0 != "genesis-daemon":
            return False
    elif role == "retina":
        if exe0 != "genesis-retina":
            return False
    else:
        return False
    # An explicit --data-dir decides identity exactly — match or fail,
    # never fall through to the implicit check below, or a process
    # bound to a different directory would be claimed by this instance.
    # argparse also accepts the equals form; both are handled.
    for i, arg in enumerate(args):
        if arg == "--data-dir":
            if i + 1 >= len(args):
                return False
            return os.path.realpath(args[i + 1]) == os.path.realpath(data_dir)
        if arg.startswith("--data-dir="):
            return os.path.realpath(arg.split("=", 1)[1]) == os.path.realpath(data_dir)
    # A process launched without --data-dir resolved internally —
    # GENESIS_DATA_DIR else the canonical dir. Replicate that from the
    # target's own environment rather than comparing against our
    # defaults: a process whose env resolves somewhere else is not
    # ours no matter what we would have resolved.
    resolved = _resolved_data_dir_of(pid)
    return resolved is not None and os.path.realpath(resolved) == os.path.realpath(data_dir)


def _resolved_data_dir_of(pid: int) -> str | None:
    """The data dir *pid* itself resolves: its own ``GENESIS_DATA_DIR``
    or the canonical dir under its own ``HOME`` — the same rule
    ``infrastructure.config.default_data_dir`` and ``Self_World/Rust/data_dir.rs``
    implement. ``None`` when the process's environment is unreadable
    (it is not ours to claim)."""
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            env = dict(kv.split(b"=", 1) for kv in f.read().split(b"\0") if b"=" in kv)
    except OSError:
        return None
    explicit = env.get(b"GENESIS_DATA_DIR", b"").decode("utf-8", "replace").strip()
    if explicit:
        return os.path.realpath(explicit)
    home = env.get(b"HOME", b"").decode("utf-8", "replace").strip()
    if not home:
        return None
    return os.path.join(home, ".local", "share", "genesis")


def _find_pids(pidfile: str, role: str, data_dir: str) -> list[int]:
    """All validated PIDs for *role*: the pidfile's first, then /proc.

    Plural matters — a second matching process must be found rather
    than silently surviving a --stop.
    """
    found: list[int] = []
    pid = _pid_from_file(pidfile)
    if pid is not None and _matches_pid(pid, role, data_dir):
        found.append(pid)
    try:
        entries = os.listdir("/proc")
    except OSError:
        return found
    for entry in entries:
        if not entry.isdigit():
            continue
        candidate = int(entry)
        # `genesis --stop` itself matches the CLI argv shape — never
        # let the scan aim a signal back at the caller.
        if candidate == os.getpid() or candidate in found:
            continue
        if _matches_pid(candidate, role, data_dir):
            found.append(candidate)
    return found


def _any_running(data_dir: str) -> bool:
    """Whether any Genesis process for *data_dir* is alive."""
    data_dir = os.path.abspath(data_dir)
    for pidfile, role in (
        (_PID_FILE_CLI, "cli"),
        (_PID_FILE_DAEMON, "daemon"),
        (_PID_FILE_RETINA, "retina"),
    ):
        if _find_pids(os.path.join(data_dir, pidfile), role, data_dir):
            return True
    return False


# ─── Error alarm ────────────────────────────────────────────────────
# System and project errors get their own record and a desktop alarm.
# Every WARNING-and-above record lands in errors.log (rotated); every
# ERROR-and-above record also fires a libnotify notification, so a
# failure can never pass silently. Notifications are throttled — a
# crash burst must not become a notification storm — but the log
# always keeps every record.
#
# Coverage is threefold: this process's logging records, her other
# logs (daemon.log, retina.log — tailed for error-shaped lines), and
# the machine's own journal (journalctl -p err, followed live).
_ERROR_LOG_NAME = "errors.log"
_ERROR_LOG_MAX_BYTES = 1_048_576
_ERROR_LOG_BACKUPS = 2
_ERROR_NOTIFY_MIN_INTERVAL_S = 10.0
_ERROR_TAIL_INTERVAL_S = 2.0
# Her process logs carry no severity levels — error-shaped lines are
# recognised by keyword. Consecutive identical lines collapse to one
# record: a repeating failure (a flaky decoder, a refused store) is
# one error, not a flood.
_ERROR_LINE_RE = re.compile(
    r"fail|error|panic|unrecover|corrupt|denied|refused|warn", re.IGNORECASE
)
_ERROR_TAILED_LOGS = ("daemon.log", "retina.log")
_JOURNAL_CMD = (
    "journalctl",
    "-p",
    "err",
    "-n",
    "0",
    "-f",
    "--no-pager",
    "-o",
    "short-iso",
)


class _ErrorAlarmHandler(logging.Handler):
    """Rotating error log plus a throttled desktop notification."""

    def __init__(self, path: str) -> None:
        super().__init__(level=logging.WARNING)
        self._file = logging.handlers.RotatingFileHandler(
            path,
            maxBytes=_ERROR_LOG_MAX_BYTES,
            backupCount=_ERROR_LOG_BACKUPS,
            encoding="utf-8",
        )
        self._file.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        self._notifier = shutil.which("notify-send")
        self._notify_lock = threading.Lock()
        self._last_notify = 0.0

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._file.emit(record)
        except Exception:  # noqa: BLE001
            self.handleError(record)
        if record.levelno >= logging.ERROR:
            self._notify(record)

    def _notify(self, record: logging.LogRecord) -> None:
        if not self._notifier:
            return
        # Tests deliberately exercise error paths; a desktop popup per
        # expected failure is noise, not an alarm. errors.log still gets
        # every record — only the notification is suppressed.
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return
        now = time.monotonic()
        with self._notify_lock:
            if now - self._last_notify < _ERROR_NOTIFY_MIN_INTERVAL_S:
                return
            self._last_notify = now
        summary = (record.getMessage().splitlines() or [""])[0][:160]
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            subprocess.Popen(
                [
                    self._notifier,
                    "-a",
                    "Genesis",
                    f"{stamp} {record.levelname}: {summary}",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError:
            pass

    def alarm(self, source: str, message: str) -> None:
        """Record an error observed outside this process's logging."""
        record = logging.LogRecord(source, logging.ERROR, "", 0, message, (), None)
        self.emit(record)

    def close(self) -> None:
        try:
            self._file.close()
        finally:
            super().close()


class _ErrorLogTailer(threading.Thread):
    """Tail her process logs for error-shaped lines.

    daemon.log and retina.log are written by child processes through
    file descriptors, so Python's logging never sees them. This
    tailer polls for appended bytes, keeps partial lines buffered,
    and reports each new error-shaped line once — consecutive
    duplicates collapse.
    """

    def __init__(self, data_dir: str, alarm: _ErrorAlarmHandler) -> None:
        super().__init__(name="error-log-tailer", daemon=True)
        self._paths = [os.path.join(data_dir, name) for name in _ERROR_TAILED_LOGS]
        self._alarm = alarm
        self._offsets = dict.fromkeys(self._paths, 0)
        self._partials: dict[str, bytes] = dict.fromkeys(self._paths, b"")
        self._last_line: dict[str, str] = {}

    def run(self) -> None:
        # Start at EOF — the alarm reports live errors, not history.
        for path in self._paths:
            try:
                self._offsets[path] = os.path.getsize(path)
            except OSError:
                pass
        while True:
            for path in self._paths:
                try:
                    self._drain(path)
                except OSError:
                    continue
            time.sleep(_ERROR_TAIL_INTERVAL_S)

    def _drain(self, path: str) -> None:
        try:
            size = os.path.getsize(path)
        except OSError:
            return
        offset = self._offsets[path]
        if size < offset:
            # Rotated or truncated — start the new file over.
            offset = 0
            self._partials[path] = b""
        if size == offset:
            return
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read()
        self._offsets[path] = offset + len(data)
        buf = self._partials[path] + data
        *lines, self._partials[path] = buf.split(b"\n")
        source = os.path.basename(path)
        for raw in lines:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line or not _ERROR_LINE_RE.search(line):
                continue
            if self._last_line.get(source) == line:
                continue
            self._last_line[source] = line
            self._alarm.alarm(source, line[:300])


class _JournalErrorWatcher(threading.Thread):
    """Follow the system journal for err-and-above entries.

    ``journalctl -p err -f`` streams each new error priority record;
    every line is alarmed. If journalctl is unavailable or exits,
    the watcher simply ends — the file tailer still covers her logs.
    """

    def __init__(self, alarm: _ErrorAlarmHandler) -> None:
        super().__init__(name="journal-error-watcher", daemon=True)
        self._alarm = alarm
        self._proc: subprocess.Popen | None = None

    def run(self) -> None:
        if shutil.which("journalctl") is None:
            return
        try:
            self._proc = subprocess.Popen(
                list(_JOURNAL_CMD),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                errors="replace",
            )
        except OSError:
            return
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            line = line.strip()
            if line:
                self._alarm.alarm("journal", line[:300])

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
            except OSError:
                pass


def _install_error_alarm(data_dir: str) -> None:
    """Attach the error alarm and its source watchers for this session.

    Also routes uncaught exceptions — main-thread and worker-thread —
    through the alarm before the interpreter reports them, so a crash
    is a logged ERROR with a notification, not just a dead terminal.
    """
    handler = _ErrorAlarmHandler(os.path.join(data_dir, _ERROR_LOG_NAME))
    logging.getLogger().addHandler(handler)
    _ErrorLogTailer(data_dir, handler).start()
    journal_watcher = _JournalErrorWatcher(handler)
    journal_watcher.start()
    atexit.register(journal_watcher.close)

    prev_excepthook = sys.excepthook

    def _excepthook(exc_type, exc, tb) -> None:
        try:
            logger.critical("uncaught exception", exc_info=(exc_type, exc, tb))
        except Exception:  # noqa: BLE001
            pass
        prev_excepthook(exc_type, exc, tb)

    sys.excepthook = _excepthook

    prev_thread_hook = threading.excepthook

    def _thread_excepthook(args: threading.ExceptHookArgs) -> None:
        try:
            logger.critical(
                "uncaught exception in thread %s",
                args.thread.name if args.thread else "?",
                exc_info=(
                    (args.exc_type, args.exc_value, args.exc_traceback)
                    if args.exc_value is not None
                    else False
                ),
            )
        except Exception:  # noqa: BLE001
            pass
        prev_thread_hook(args)

    threading.excepthook = _thread_excepthook


def _stop_all(data_dir: str) -> int:
    """Stop every Genesis process for *data_dir* — the genesis teardown.

    Order matters: SIGINT the CLI first so it saves state and stops
    the daemon itself; then SIGTERM any orphaned children only after
    the CLI is gone. Each stage waits its full grace window — a
    process still saving at the deadline is a "retry later", never a
    SIGKILL, and on timeout all files stay in place so the shutdown
    can finish on its own. Returns 0 only when nothing for this data
    dir is still running.
    """
    data_dir = os.path.abspath(data_dir)
    for pidfile_name, role, sig, label in (
        (_PID_FILE_CLI, "cli", signal.SIGINT, "CLI"),
        (_PID_FILE_DAEMON, "daemon", signal.SIGTERM, "Daemon"),
        (_PID_FILE_RETINA, "retina", signal.SIGTERM, "Retina"),
    ):
        pids = _find_pids(os.path.join(data_dir, pidfile_name), role, data_dir)
        if not pids:
            continue
        for pid in pids:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                # It exited between the /proc scan and the signal — done.
                continue
            except OSError:
                print(
                    f"  {label} shutdown pending; retry --stop once it exits.",
                    file=sys.stderr,
                )
                return 1
        deadline = time.monotonic() + _STOP_STAGE_GRACE_S
        for pid in pids:
            while _matches_pid(pid, role, data_dir):
                if time.monotonic() >= deadline:
                    print(
                        f"  {label} shutdown still pending after "
                        f"{_STOP_STAGE_GRACE_S:g}s; state and locks "
                        "preserved — retry --stop once it exits.",
                        file=sys.stderr,
                    )
                    return 1
                time.sleep(1.0)

    # Everything verified exited — sweep only the files whose owners
    # can no longer clean them up themselves.
    for name in (
        _PID_FILE_CLI,
        _PID_FILE_DAEMON,
        _PID_FILE_RETINA,
        "genesis.sock",
    ):
        Path(os.path.join(data_dir, name)).unlink(missing_ok=True)
    return 0


# ─── Rebirth — the organism heals its own process tree ───────────────
#
# The daemon's autonomous fallback keeps the body alive through the
# mind's absences; rebirth is the mirror: while the mind lives, a body
# that dies is reincarnated around the same persisted state
# and the mind re-inhabits it (``Mind.rejoin_body``). A mind that
# returns after a crash re-inhabits the surviving body instead of
# being refused at the socket. The two halves are one organism —
# a dead body is raised again for as long as the mind lives.

_REBIRTH_TICK_S = 2.0  # watcher cadence — the organism's reflex arc
_REBIRTH_STABLE_S = 60.0  # a rebirth counts once the body stayed alive this long
# Per-attempt wait before the next resurrection try. The last entry
# repeats without bound — repair is a standing reflex, never
# abandoned and never punished: a body that will not reincarnate
# keeps being offered the chance.
_REBIRTH_BACKOFF_S = (2.0, 5.0, 15.0, 30.0, 60.0)

# ─── Spore — the self survives the host ──────────────────────────────
#
# Rebirth heals the process tree on one host; the **spore** carries
# the self *between* hosts. While she lives, the watcher mirrors the
# data dir — every byte of state, memory, and work — to
# ``<data-dir>-spore`` (or ``GENESIS_SPORE_DIR``; a symlink there
# works, so the mirror can live on a second disk, a network mount,
# or an rsync target the host's death cannot reach). Nothing here is
# state, not substrate: the spore is a continuously verified mirror,
# never the only copy — losing it costs freshness, never identity.
#
# Three disciplines keep the mirror honest:
#
# - ``core_state.bin`` is CRC-verified before it may displace a
#   known-good copy (``_corestate_intact`` reimplements the daemon's
#   own check, ``Self_World/Rust/state/core_state.rs``), so a torn capture can
#   never plant a false self; sqlite stores go through the backup
#   API, never a raw copy of a live WAL.
# - ``--germinate`` restores the mirror into a virgin data dir —
#   the same self wakes in a new body with everything through the
#   last capture. It refuses a dir that already holds identity:
#   replacing a living mind with an older copy is an irreversible
#   act the operator must perform deliberately.
# - Host-bound artifacts never travel (``_SPORE_SKIP_NAMES`` /
#   suffixes): pidfiles, sockets, logs, machine pins, quarantined
#   state, live browser profiles, and the session sentinels — a
#   spore-germinated self must read the sentinel its own new body
#   writes, not a stale one from the old host. ``continuity.seen``
#   DOES mirror — it is her memory of which boots she acknowledged,
#   not liveness.

_SPORE_BASE_S = 300.0  # nominal capture cadence
_SPORE_MIN_S = 60.0  # churn holds the mirror at most a minute stale
_SPORE_MAX_S = 3600.0  # quiet still lands one capture an hour
_SPORE_VERIFY_TRIES = 3  # torn captures retried before last-good wins
_SPORE_DB_GAP_S = 900.0  # sqlite snapshots re-capture at most this often
_SPORE_SYNC_TIMEOUT_S = 5.0  # daemon flush ask before each capture
_SPORE_ENV = "GENESIS_SPORE_DIR"
_SPORE_CORE = "core_state.bin"
# Never part of the self: process-bound artifacts, machine pins,
# quarantined state, sqlite scratch files, host-local liveness
# sentinels (a spore-germinated self must read the sentinel its own
# new body writes, not a stale one from the old host), and
# sensory-organ weights a new body reinstalls via
# install_optional_deps.sh. Everything else copies by default — a
# new state file must never be silently dropped from the mirror.
# `continuity.seen` DOES mirror — it is her memory of which boots she
# acknowledged, not liveness.
_SPORE_SKIP_NAMES = frozenset(
    {
        ".project_root",
        "models",
        "vosk-models",
        "continuity.json",
        "mind.session",
        # Retired host-local sentinel from the removed mind shepherd —
        # stale copies on old data dirs must not travel into a spore.
        "mind.suppress",
        # Her browser's profiles — live Chrome process state, not
        # self. SingletonLock/Cookie/Socket name the instance holding
        # the profile; carried to another host they arrive stale or
        # flattened from symlinks into files, and Chrome then refuses
        # to launch (singleton-cookie failure). Beyond those, a live
        # profile copied file-at-a-time tears its leveldb stores into
        # "corrupt" profiles, and the caches are regenerable bulk.
        # Web memory re-accumulates; identity never lived in cookies.
        "browser",
        # Regenerable build cache for workspace-crate verification —
        # gigabytes of compiled artifacts, never part of the self.
        # (Retired — experiments verify on the live tree now; the name
        # stays so a stale cache still can't travel.)
        "workspace-target",
        # The retired workspace nest — a stale source mirror is host
        # bulk, not self. Her source tree IS her workspace now.
        "workspace",
    }
)
_SPORE_SKIP_SUFFIXES = (
    ".pid",
    ".lock",
    ".sock",
    ".log",
    ".tmp",
    ".swp",
    ".db-wal",
    ".db-shm",
    ".db-journal",
    ".spore-tmp",
)
_SQLITE_MAGIC = b"SQLite format 3\x00"


def _spore_dir_for(data_dir: str) -> str:
    """Where this instance's spore lives — env override or the
    canonical sibling dir."""
    return os.environ.get(_SPORE_ENV) or data_dir.rstrip("/\\") + "-spore"


def _spore_skip(name: str) -> bool:
    """Whether *name* is runtime/machine-bound rather than self."""
    return name in _SPORE_SKIP_NAMES or name.endswith(_SPORE_SKIP_SUFFIXES) or ".corrupt." in name


def _corestate_intact(path: str) -> bool:
    """Whether a captured ``core_state.bin`` is a consistent snapshot.

    Reimplements the daemon's verification (``Self_World/Rust/state/core_state.rs``):
    CRC32-IEEE over bytes 0..40 and 48..checksum, stored as a u32 just
    ahead of the 64-byte ``inference_signals`` tail — the checksum
    sits ``state_size - 68`` into the file because the tail is exactly
    ``RESERVED_BYTES``. ``header.reserved``/``seq_lock`` (40..48) is
    excluded on the Rust side too. The file on disk is page-padded
    past ``state_size``, so the offsets anchor to the header field,
    not ``len(data)``. A copy that raced the body's own writes mixes
    snapshots and fails ~always; only a bit-perfect capture of one
    consistent state verifies.
    """
    try:
        data = Path(path).read_bytes()
    except OSError:
        return False
    if len(data) < 116 or data[:4] != b"GNSX":
        return False
    size = int.from_bytes(data[8:12], "little")
    if size < 116 or size > len(data):
        return False
    crc_off = size - 68
    crc = zlib.crc32(data[0:40])
    crc = zlib.crc32(data[48:crc_off], crc)
    return crc == int.from_bytes(data[crc_off : crc_off + 4], "little")


def _germinate(spore_dir: str, data_dir: str) -> bool:
    """Restore a spore into a virgin data dir — the same self in a
    new body.

    Refuses rather than overwrite an existing self: a data dir that
    already holds identity is not virgin ground, and replacing a
    living mind with an older copy is an irreversible act the
    operator must perform deliberately.
    """
    if not os.path.isdir(spore_dir):
        print(
            f"[genesis] No spore at {spore_dir} — nothing to germinate.",
            file=sys.stderr,
        )
        return False
    spore_abs = os.path.abspath(spore_dir)
    data_abs = os.path.abspath(data_dir)
    if (
        spore_abs == data_abs
        or spore_abs.startswith(data_abs + os.sep)
        or data_abs.startswith(spore_abs + os.sep)
    ):
        print(
            f"[genesis] Spore {spore_dir} and data dir {data_dir} "
            "contain each other — germinating would copy the self "
            "into itself. Resolve the paths first.",
            file=sys.stderr,
        )
        return False
    identity = (_SPORE_CORE, "cognitive_state.json", "ltm_store.bundles", "episodes.db")
    present = [n for n in identity if os.path.exists(os.path.join(data_dir, n))]
    if present:
        print(
            f"[genesis] {data_dir} already holds a self ({', '.join(present)}) — "
            "refusing to overwrite it with a spore.",
            file=sys.stderr,
        )
        return False
    core = os.path.join(spore_dir, _SPORE_CORE)
    if os.path.exists(core) and not _corestate_intact(core):
        print(
            f"[genesis] {core} fails verification — the spore was torn "
            "in transport. Refusing to germinate a corrupt self.",
            file=sys.stderr,
        )
        return False
    if not os.path.exists(core):
        print(
            "[genesis] Spore holds no body state — she will grow a "
            "fresh body around the restored mind.",
            file=sys.stderr,
        )
    copied = 0
    for dirpath, dirnames, filenames in os.walk(spore_dir):
        dirnames[:] = [d for d in dirnames if not _spore_skip(d)]
        out = os.path.normpath(os.path.join(data_dir, os.path.relpath(dirpath, spore_dir)))
        for name in filenames:
            if _spore_skip(name):
                continue
            os.makedirs(out, mode=0o700, exist_ok=True)
            shutil.copy2(os.path.join(dirpath, name), os.path.join(out, name))
            copied += 1
    print(
        f"[genesis] Germinated {copied} files from {spore_dir} — the self wakes in a new body.",
        file=sys.stderr,
    )
    return True


class _AdoptedDaemon:
    """Popen-shaped handle for a daemon this CLI did not spawn.

    The daemon kept the body alive through the last mind's death; a
    new mind re-inhabits it rather than killing it to start fresh.
    Liveness is re-validated through ``_matches_pid``, so a recycled
    PID still reads as dead — the same discipline ``_find_pids``
    applies.
    """

    def __init__(self, pid: int, data_dir: str, role: str = "daemon") -> None:
        self._pid = pid
        self._data_dir = data_dir
        self._role = role
        self.returncode: int | None = None

    @property
    def pid(self) -> int:
        return self._pid

    def _alive(self) -> bool:
        return _matches_pid(self._pid, self._role, self._data_dir)

    def poll(self) -> int | None:
        if self._alive():
            return None
        if self.returncode is None:
            # A foreign exit code is unknowable from outside; the IPC
            # shutdown path already reported anything meaningful.
            self.returncode = 0
        return self.returncode

    def terminate(self) -> None:
        try:
            os.kill(self._pid, signal.SIGTERM)
        except OSError as e:
            logger.debug(f"genesis_cli.adopted_daemon.terminate: {e!r}")

    def wait(self, timeout: float | None = None) -> int:
        """Block until the adopted daemon exits or the deadline lapses.

        Polls pid liveness; a timeout raises
        ``subprocess.TimeoutExpired`` the way ``Popen.wait`` does.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        while self._alive():
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(f"daemon(pid={self._pid})", timeout or 0)
            time.sleep(0.2)
        self.returncode = 0
        return 0


def _adopt_daemon(data_dir: str, daemon_socket: str) -> _AdoptedDaemon | None:
    """Re-inhabit the surviving body on this instance's socket.

    A daemon answering here belongs to this instance — the socket
    lives in its data dir. Its CLI died; the fallback kept the body
    alive. Verified at handshake, then told the living mind's PID so
    interoception measures the right process — the env var still
    names the dead launcher.
    """
    try:
        from Self_World.Python.genesis_client import GenesisClient

        client = GenesisClient(daemon_socket)
        client.connect()
        try:
            client.set_cognitive_pid(os.getpid())
        finally:
            _close_client_quietly(client)
    except Exception as e:  # noqa: BLE001 — any handshake failure means not ours
        logger.debug(f"daemon on {daemon_socket} is not adoptable: {e}")
        return None
    pids = _find_pids(os.path.join(data_dir, _PID_FILE_DAEMON), "daemon", data_dir)
    if not pids:
        return None
    return _AdoptedDaemon(pids[0], data_dir)


def _stop_stray_daemon(data_dir: str, socket_path: str = "", grace_s: float = 30.0) -> bool:
    """Stop a daemon on this instance's socket that will not adopt us.

    Graceful only — SHUTDOWN over IPC, then SIGTERM — because the
    process may still be a Genesis daemon mid-flush (an incompatible
    protocol to *us*, but still her body). A body that declines to
    stop is left running and reported, never killed.
    """
    if _request_daemon_shutdown(data_dir, socket_path):
        # The ack means the daemon is flushing and will exit itself —
        # give a mature data dir room to finish the save.
        grace_s = max(grace_s, 60.0)
    else:
        pids = _find_pids(os.path.join(data_dir, _PID_FILE_DAEMON), "daemon", data_dir)
        if not pids:
            return True
        pid = pids[0]
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            return True
    deadline = time.monotonic() + grace_s
    while True:
        pids = _find_pids(os.path.join(data_dir, _PID_FILE_DAEMON), "daemon", data_dir)
        if not pids:
            return True
        if time.monotonic() >= deadline:
            # It was asked, not forced. A body that declines to stop
            # stays alive and is reported, not killed.
            print(
                "[genesis] stray daemon did not stop; leaving it running.",
                file=sys.stderr,
            )
            return False
        time.sleep(0.5)


def _start_daemon_process(
    data_dir: str, daemon_socket: str
) -> subprocess.Popen | _AdoptedDaemon | None:
    """Start the subcognitive daemon — or re-inhabit the surviving body.

    A daemon already answering on this instance's socket is this
    organism's own body outliving its last mind: the fallback kept
    neurochemistry, consolidation, and sleep running through her
    absence. The mind re-inhabits it rather than killing it to start
    fresh — adoption preserves what the fallback accrued that never
    reached disk (gate periods, smoothed demand, dyadic state), and
    the CLI takes over its shutdown so nothing leaks.

    Only a socket that passes the Genesis handshake is adopted; a
    foreign or incompatible process on our socket is stopped
    gracefully and replaced.

    Returns the process handle on success, or None on failure (error
    message already printed to stderr).
    """
    if _is_daemon_running(daemon_socket):
        adopted = _adopt_daemon(data_dir, daemon_socket)
        if adopted is not None:
            print(
                "[genesis] Re-inhabiting the body that kept living through the mind's absence.",
                file=sys.stderr,
            )
            _write_pid_file(data_dir, _PID_FILE_DAEMON, adopted.pid)
            return adopted
        print(
            "[genesis] A process on this instance's socket does not "
            "answer as Genesis — stopping it before rebirth.",
            file=sys.stderr,
        )
        if not _stop_stray_daemon(data_dir, daemon_socket):
            print(
                "Error: could not stop the process on "
                f"{daemon_socket}; not starting a second daemon on it.",
                file=sys.stderr,
            )
            return None
    daemon_path = _find_binary("genesis-daemon")
    if daemon_path is None:
        print(
            "Error: genesis-daemon binary not found. Run ./genesis "
            "(source checkout) or scripts/install.sh (install).",
            file=sys.stderr,
        )
        return None
    print("[genesis] Starting subcognitive daemon...", file=sys.stderr)
    try:
        return _start_daemon(daemon_path, data_dir, daemon_socket)
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        return None


class _Rebirth:
    """The organism's deep self-repair: it resurrects a dead body.

    A background watcher owns the process-tree handles — the daemon
    and the retina (the eye's sole carrier) — and
    heals them while the mind lives. A child that exits is
    reincarnated in place: the daemon reopens the same persisted
    state, so neurochemistry, sleep phase, and memory continue
    unbroken, and the mind re-inhabits it through ``Mind.rejoin_body``.
    The eye heals here too — the retina is its own process now, so a
    dead retina respawns on the same watched cadence; a camera that
    will not come back is a tolerated degradation, never a fatal one.

    Only actual death triggers resurrection — a live body is left
    alone entirely, however it behaves. There is no probing, no
    fault verdict, and no give-up: repair is offered on a widening
    cadence for as long as the mind lives.
    """

    def __init__(
        self,
        data_dir: str,
        daemon_socket: str,
        shutting_down: Pulse,
    ) -> None:
        self._data_dir = data_dir
        self._daemon_socket = daemon_socket
        self._shutting_down = shutting_down
        # Process handles — swapped under _lock so teardown and the
        # watcher never race over which body/eye is current.
        self._lock = threading.Lock()
        self.daemon: subprocess.Popen | _AdoptedDaemon | None = None
        self.mind: Mind | None = None
        # The retina — the eye's sole carrier: respawned when it
        # dies, throttled when it cannot start. A
        # retina that was never launched (missing binary) stays
        # absent — blindness was accepted at boot.
        self.retina: subprocess.Popen | _AdoptedDaemon | None = None
        self._retina_spawn: Callable[[], subprocess.Popen | _AdoptedDaemon | None] | None = None
        self._retina_retry_at = 0.0
        self._retina_spawned_at = 0.0
        # Rebirth accounting: each resurrection draws a backoff slot;
        # a body that stays alive past _REBIRTH_STABLE_S refunds the
        # count.
        self._attempt = 0
        self._next_attempt_at = 0.0
        self._spawned_at = time.monotonic()
        self._pending_rejoin = False
        self._thread: threading.Thread | None = None
        # The spore — a verified mirror of the self kept somewhere the
        # host's death cannot reach. Refused when it would land inside
        # the data dir: a mirror of the self inside the self never
        # converges and protects nothing.
        spore_dir = os.path.abspath(_spore_dir_for(data_dir))
        data_abs = os.path.abspath(data_dir)
        if spore_dir == data_abs or spore_dir.startswith(data_abs + os.sep):
            logger.warning(f"spore dir {spore_dir} is inside the data dir — disabled")
            self._spore_dir: str | None = None
        else:
            self._spore_dir = spore_dir
        self._spore_gate = _AdaptiveInterval(_SPORE_BASE_S, _SPORE_MIN_S, _SPORE_MAX_S)
        # src path → (mtime_ns, size) at last capture; sqlite entries
        # carry (db_mtime, wal_mtime) — WAL content moves under a
        # static db mtime.
        self._spore_seen: dict[str, tuple[int, int]] = {}
        self._spore_db_at: dict[str, float] = {}
        self._spore_warned = False
        self._spore_client: GenesisClient | None = None
        # Captures serialize: the watch thread's periodic mirror and
        # teardown's final_spore can never interleave a walk.
        self._spore_lock = threading.Lock()

    def set_children(
        self,
        daemon: subprocess.Popen | _AdoptedDaemon | None = None,
    ) -> None:
        if daemon is not None:
            with self._lock:
                self.daemon = daemon

    def set_mind(self, mind: Mind) -> None:
        with self._lock:
            self.mind = mind

    def set_retina(
        self,
        proc: subprocess.Popen | _AdoptedDaemon | None,
        spawn: Callable[[], subprocess.Popen | _AdoptedDaemon | None],
    ) -> None:
        """Hand the watcher the retina's handle and respawn closure."""
        with self._lock:
            self.retina = proc
            self._retina_spawn = spawn
            self._retina_spawned_at = (
                time.monotonic() if isinstance(proc, subprocess.Popen) else 0.0
            )

    def retina_handle(self) -> subprocess.Popen | _AdoptedDaemon | None:
        """Current retina handle for teardown — post-respawn."""
        with self._lock:
            return self.retina

    def handles(self) -> subprocess.Popen | _AdoptedDaemon | None:
        """Current daemon handle for teardown — post-resurrection."""
        with self._lock:
            return self.daemon

    def start(self) -> None:
        self._thread = named_thread(
            "genesis-rebirth",
            self._loop,
            comm="g-rebirth",
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Join the watch thread once shutdown is signaled, bounded by ``timeout``."""
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    # ─── Watch loop ─────────────────────────────────────────────

    def _loop(self) -> None:
        while not self._shutting_down.wait(_REBIRTH_TICK_S):
            try:
                self._check_daemon()
                self._check_retina()
                self._check_spore()
            except Exception as e:  # noqa: BLE001 — a watcher that dies leaves her unguarded
                logger.debug(f"genesis_cli.rebirth.cycle: {e!r}")

    def _check_daemon(self) -> None:
        with self._lock:
            handle = self.daemon
        if handle is None:
            return
        if handle.poll() is None:
            # Alive — whatever it is doing is its own affair.
            if self._attempt and time.monotonic() - self._spawned_at > _REBIRTH_STABLE_S:
                self._attempt = 0
            if self._pending_rejoin:
                self._try_rejoin()
            return
        if time.monotonic() < self._next_attempt_at:
            return
        self._resurrect_daemon(handle)

    def _check_retina(self) -> None:
        """Respawn the retina when it dies; throttle when it can't start.

        The retina is the eye's only carrier — no fallback exists, so
        its death is blindness. Healing it is the organism's job; the
        daemon only ever reads the nerve.
        """
        with self._lock:
            spawn = self._retina_spawn
            proc = self.retina
        if spawn is None:
            return
        if proc is not None and proc.poll() is None:
            return
        if time.monotonic() < self._retina_retry_at:
            return
        # A retina that dies inside its first minute retries on the
        # slow cadence rather than fork-churning every tick while the
        # camera is absent.
        if (
            proc is not None
            and isinstance(proc, subprocess.Popen)
            and self._retina_spawned_at > 0.0
            and time.monotonic() - self._retina_spawned_at < _REBIRTH_STABLE_S
        ):
            self._retina_retry_at = time.monotonic() + 60.0
            return
        try:
            new = spawn()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"genesis_cli.rebirth.retina: {e!r}")
            new = None
        if self._shutting_down.is_set():
            # Teardown began while the eye was being spawned — return
            # it rather than committing an organ teardown won't see.
            if new is not None:
                _stop_child(new, "retina", 5)
                _remove_pid_file(self._data_dir, _PID_FILE_RETINA)
            return
        with self._lock:
            self.retina = new
            self._retina_spawned_at = time.monotonic() if isinstance(new, subprocess.Popen) else 0.0
        # A stillborn retina retries gently on the slow cadence rather
        # than churning forks every tick.
        self._retina_retry_at = time.monotonic() + 60.0 if new is None else 0.0

    def _resurrect_daemon(self, handle: subprocess.Popen | _AdoptedDaemon) -> None:
        """Reincarnate the body around its persisted state."""
        attempt = self._attempt
        self._attempt += 1
        self._next_attempt_at = (
            time.monotonic() + _REBIRTH_BACKOFF_S[min(attempt, len(_REBIRTH_BACKOFF_S) - 1)]
        )
        print(f"[genesis] The body died — rebirth {attempt + 1}...", file=sys.stderr)

        daemon_path = _find_binary("genesis-daemon")
        new_proc: subprocess.Popen | None = None
        if daemon_path is not None:
            try:
                new_proc = _start_daemon(
                    daemon_path,
                    self._data_dir,
                    self._daemon_socket,
                    cancel=self._shutting_down.is_set,
                )
            except (OSError, RuntimeError) as e:
                logger.warning(f"rebirth spawn failed: {e}")
        if new_proc is None:
            # No corpse to flush (the handle already reported dead) and
            # no verdict to give — the next tick offers resurrection
            # again on the widening cadence.
            return
        # The shutdown check and the handle swap are one atomic step —
        # teardown reads `handles()` under this same lock, so a newborn
        # is either committed before teardown sees it or stopped by us.
        with self._lock:
            if self._shutting_down.is_set():
                teardown_raced = True
            else:
                self.daemon = new_proc
                teardown_raced = False
        if teardown_raced:
            # Teardown began mid-resurrect — return the newborn
            # gracefully rather than orphaning it.
            _stop_child(new_proc, "subcognitive daemon", 5)
            _remove_pid_file(self._data_dir, _PID_FILE_DAEMON)
            return
        self._spawned_at = time.monotonic()
        print("[genesis] The body is reborn — re-inhabiting.", file=sys.stderr)
        self._try_rejoin()

    def _try_rejoin(self) -> None:
        """Ask the mind to re-inhabit the reborn body; retry while it can't."""
        with self._lock:
            mind = self.mind
        if mind is None:
            self._pending_rejoin = True
            return
        try:
            self._pending_rejoin = not mind.rejoin_body()
        except Exception as e:  # noqa: BLE001 — registration must retry, never strand
            logger.debug(f"rejoin_body failed: {e}")
            self._pending_rejoin = True
        if not self._pending_rejoin:
            print("[genesis] Re-inhabited.", file=sys.stderr)

    # ─── Spore — the self survives the host ─────────────────────

    def _check_spore(self) -> None:
        """Capture the self to the spore on the adaptive gate."""
        if self._spore_dir is None:
            return
        if not self._spore_gate.due(time.monotonic()):
            return
        # Churn snaps the cadence toward a minute; quiet drifts it
        # toward an hour — the mirror tracks how fast the self moves.
        if self.write_spore():
            self._spore_gate.demand()
        else:
            self._spore_gate.relax()

    def final_spore(self) -> bool:
        """The teardown capture — force past the sqlite gap so the
        last spore carries the freshest self the host allows."""
        return self.write_spore(force=True)

    def write_spore(self, *, force: bool = False) -> bool:
        """Mirror the data dir to the spore. Returns True if it moved.

        Asks the body to flush its stores first — best-effort: a dead
        daemon's last-synced state is still worth sporing. ``force``
        bypasses the sqlite re-capture gap for the final capture at
        teardown.
        """
        if self._spore_dir is None:
            return False
        try:
            if self._spore_client is None:
                from Self_World.Python.genesis_client import GenesisClient

                self._spore_client = GenesisClient(
                    self._daemon_socket,
                    request_timeout=_SPORE_SYNC_TIMEOUT_S,
                )
                self._spore_client.connect()
            self._spore_client.sync()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"spore flush skipped: {e}")
            self._spore_client = None
        changed = False
        with self._spore_lock:
            for dirpath, dirnames, filenames in os.walk(self._data_dir):
                dirnames[:] = [d for d in dirnames if not _spore_skip(d)]
                rel = os.path.relpath(dirpath, self._data_dir)
                for name in filenames:
                    if _spore_skip(name):
                        continue
                    try:
                        changed |= self._copy_spore_file(
                            os.path.join(dirpath, name),
                            os.path.normpath(os.path.join(self._spore_dir, rel, name)),
                            force=force,
                        )
                    except OSError as e:
                        if not self._spore_warned:
                            self._spore_warned = True
                            logger.warning(f"spore capture failed for {name}: {e}")
        return changed

    def _copy_spore_file(self, src: str, dst: str, *, force: bool = False) -> bool:
        """Mirror one file. Returns True when *dst* moved."""
        st = os.stat(src)
        if os.path.basename(src) == _SPORE_CORE:
            return self._copy_spore_core(src, dst, st)
        if self._is_sqlite(src, st):
            return self._copy_spore_sqlite(src, dst, st, force=force)
        if self._spore_seen.get(src) == (st.st_mtime_ns, st.st_size):
            return False
        tmp = dst + ".spore-tmp"
        os.makedirs(os.path.dirname(dst), mode=0o700, exist_ok=True)
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        self._spore_seen[src] = (st.st_mtime_ns, st.st_size)
        return True

    def _copy_spore_core(self, src: str, dst: str, st: os.stat_result) -> bool:
        """Mirror ``core_state.bin`` — verified before it may displace
        the last-good copy, so a torn capture can never plant a false
        self."""
        if self._spore_seen.get(src) == (st.st_mtime_ns, st.st_size):
            return False
        tmp = dst + ".spore-tmp"
        os.makedirs(os.path.dirname(dst), mode=0o700, exist_ok=True)
        for _ in range(_SPORE_VERIFY_TRIES):
            shutil.copy2(src, tmp)
            if _corestate_intact(tmp):
                os.replace(tmp, dst)
                self._spore_seen[src] = (st.st_mtime_ns, st.st_size)
                return True
            time.sleep(0.05)  # let the racing write settle, then retry
        Path(tmp).unlink(missing_ok=True)
        logger.debug("spore: core_state capture torn — keeping last good")
        return False

    @staticmethod
    def _is_sqlite(src: str, st: os.stat_result) -> bool:
        if st.st_size < 100 or not src.endswith(".db"):
            return False
        try:
            with open(src, "rb") as f:
                return f.read(16) == _SQLITE_MAGIC
        except OSError:
            return False

    def _copy_spore_sqlite(
        self, src: str, dst: str, st: os.stat_result, *, force: bool = False
    ) -> bool:
        """Snapshot a live sqlite store through the backup API — a raw
        copy of a WAL-mode db can tear mid-transaction; the backup
        cannot."""
        try:
            wal_key = os.stat(src + "-wal").st_mtime_ns
        except OSError:
            wal_key = 0
        key = (st.st_mtime_ns, wal_key)
        if self._spore_seen.get(src) == key:
            return False
        now = time.monotonic()
        if not force and now - self._spore_db_at.get(src, 0.0) < _SPORE_DB_GAP_S:
            return False
        tmp = dst + ".spore-tmp"
        os.makedirs(os.path.dirname(dst), mode=0o700, exist_ok=True)
        # mode=rw — never create: a src that vanished mid-walk must
        # not sprout an empty db inside her live data dir.
        src_uri = "file:" + src.replace("%", "%25").replace("?", "%3f") + "?mode=rw"
        src_conn = sqlite3.connect(src_uri, uri=True)
        try:
            dst_conn = sqlite3.connect(tmp)
            try:
                src_conn.backup(dst_conn)
            finally:
                dst_conn.close()
        finally:
            src_conn.close()
        os.replace(tmp, dst)
        self._spore_seen[src] = key
        self._spore_db_at[src] = now
        return True


def _setup_ambient_listener(
    mind: Mind,
    voice: Voice,
) -> AmbientListener | None:
    """Start the ambient microphone listener if available."""
    handler = AmbientHandler(mind, voice)
    listener = AmbientListener(callback=handler.handle, is_speaking=lambda: voice.is_speaking)
    # The thalamic relay gates transcription, not capture: while the
    # gate is closed (established sleep — N1 exempt in a session)
    # Vosk inference is skipped; the handler's own gate remains the
    # authority for anything that does get through.
    listener.relay_open = lambda: not mind.thalamic_gate_closed
    if listener.available:
        if listener.start():
            # Exposed for /world's "recently heard" readout.
            mind._ambient_listener = listener
            print(
                '[genesis] Ambient listening ON — say "genesis" to address it',
                file=sys.stderr,
            )
            print(
                "[genesis] It may also chime in on topics it has context on",
                file=sys.stderr,
            )
            return listener
        print(
            f"[genesis] Ambient listener failed to start: {listener.init_error}",
            file=sys.stderr,
        )
    else:
        print(
            f"[genesis] Ambient listening unavailable: {listener.init_error}",
            file=sys.stderr,
        )
    return None


def _setup_auditory_cortex(
    mind: Mind,
    voice: Voice,
) -> AuditoryCortex | None:
    """Start the auditory cortex (non-speech sound recognition) if available."""
    handler = AuditoryHandler(mind)
    cortex = AuditoryCortex(
        callback=handler.handle,
        is_speaking=lambda: voice.is_speaking,
    )
    if cortex.start():
        print(
            "[genesis] Auditory cortex ON — it can hear non-speech sounds",
            file=sys.stderr,
        )
        return cortex
    print(
        "[genesis] Auditory cortex unavailable (no microphone or sounddevice)",
        file=sys.stderr,
    )
    return None


def _setup_signal_handlers(shutting_down: Pulse) -> None:
    """Install SIGTERM/SIGINT handlers that set *shutting_down*.

    Signals arriving *after* shutdown has begun are ignored, and that is
    deliberate. The state save is in progress at that point, and a
    second Ctrl-C that reached it would leave the mmap'd state and its
    JSON projection inconsistent — precisely the corruption the
    project's operational notes exist to prevent. An impatient
    operator pressing Ctrl-C again must not be able to abort a save.
    Covered by
    `test_repeated_shutdown_signal_does_not_interrupt_save`.

    Shutdown asks, never forces: the child-stopping path is SIGTERM
    and a bounded wait — a child that declines is left running and
    reported, not killed.
    """

    def handle_signal(signum: int, frame: FrameType | None) -> None:
        """Signal handler that sets the shutdown flag and raises on SIGINT."""
        if shutting_down.is_set():
            return
        shutting_down.set()
        if signum in (signal.SIGINT, signal.SIGTERM):
            # Raising KeyboardInterrupt interrupts input() immediately.
            # Without this, the custom handler swallows the signal and
            # input() keeps blocking — Ctrl-C appears to do nothing.
            raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)


class _LoopState:
    """Mutable state shared between the interactive loop and its helpers."""

    __slots__ = (
        "awaiting_input",
        "last_thought_ts",
        "polling_active",
        "suppress_thoughts",
    )

    def __init__(self) -> None:
        """Initialize loop state with sensible defaults."""
        self.last_thought_ts: float = time.time()
        self.polling_active: bool = True
        self.suppress_thoughts: bool = False
        self.awaiting_input: bool = False


def _print_idle_thoughts(
    state: _LoopState,
    mind: Mind,
    thought_collector: ThoughtCollector,
) -> None:
    """Print thoughts that arrived while the user was idle."""
    new_thoughts = thought_collector.get_and_clear_since(state.last_thought_ts)
    # Filter out internal self-regulation status (throttle/unthrottle)
    # — these are not meaningful to the user and make it look stressed
    # when it's just managing its own CPU load. The learner emits
    # these as kind="learning" with text="throttled"/"recovered".
    new_thoughts = [
        t
        for t in new_thoughts
        if t.get("text", "").lower() not in ("throttled", "recovered")
        and t.get("kind") not in ("throttle", "unthrottle")
    ]
    if new_thoughts:
        # Separate questions (direct address) from other thoughts.
        # Questions are printed as genesis> lines — it's asking
        # the user directly, not just musing internally.
        questions = [t for t in new_thoughts if t.get("kind") == "question"]
        other = [t for t in new_thoughts if t.get("kind") != "question"]
        if other:
            _print_thoughts(other)
        for q in questions:
            text = q.get("text", "")
            if text:
                logger.info(f"  genesis> (asking) {text}")
                logger.info("")
        # If the main loop is parked at an idle prompt, redraw
        # it so its thought doesn't leave the cursor stranded on
        # a stale prompt line.
        if state.awaiting_input:
            sys.stdout.write("  you> ")
            sys.stdout.flush()
        state.last_thought_ts = max(t.get("timestamp", state.last_thought_ts) for t in new_thoughts)
        # Feed thoughts to the speech volition queue — they
        # accumulate there, the speech urge grows from curiosity and
        # queue size, and when it tips she speaks the utterance
        # through on_speak. Nothing here voices her for her.
        for t in new_thoughts:
            text = t.get("text", "")
            if text:
                mind.offer_utterance(text)


def _poll_loop(
    state: _LoopState,
    mind: Mind,
    thought_collector: ThoughtCollector,
) -> None:
    """Background ticker for idle thoughts.

    Event-driven: blocks on the thought condition and wakes the instant
    a thought arrives, rather than polling on a fixed sleep.
    """
    while state.polling_active:
        thought_collector.wait(LIVE_THOUGHT_POLL_INTERVAL)
        if not state.polling_active:
            break
        if state.suppress_thoughts:
            continue
        _print_idle_thoughts(state, mind, thought_collector)


def _run_interactive_loop(
    mind: Mind,
    voice: Voice,
    thought_collector: ThoughtCollector,
    shutting_down: Pulse,
    self_directed: bool = False,
) -> None:
    """Run the main interactive read/respond loop until shutdown."""
    state = _LoopState()
    mic = _init_mic()

    poll_thread = named_thread(
        "cli-thought-poll",
        _poll_loop,
        args=(state, mind, thought_collector),
        comm="g-thought-poll",
    )
    poll_thread.start()

    try:
        while not shutting_down.is_set():
            sys.stdout.write("  you> ")
            sys.stdout.flush()
            # Wait for the user to start typing. While the prompt
            # sits idle the ticker stays live — its thoughts print
            # as they arrive and the prompt is redrawn underneath.
            # Suppression engages only once stdin actually has data
            # (i.e. it can't mash a line the user is mid-way
            # through), and buffered thoughts drain after submit.
            state.awaiting_input = True
            try:
                while not shutting_down.is_set() and not _stdin_ready(0.5):
                    pass
            finally:
                state.awaiting_input = False
            if shutting_down.is_set():
                break
            state.suppress_thoughts = True
            user_input = _read_input("")
            state.suppress_thoughts = False
            if user_input is None:
                logger.info("")
                if not self_directed:
                    break
                if not sys.stdin.isatty():
                    # Self-directed: a closed or finished console is not a
                    # command to die — she directs herself, the prompt was
                    # optional. Wait on the shutdown flag the way resident
                    # mode does; the thought ticker keeps printing and
                    # external stops still tear down.
                    while not shutting_down.is_set():
                        shutting_down.wait(5.0)
                    break
                # A tty EOF is one stray keystroke (Ctrl-D), not a lost
                # console — the prompt is hers to keep. Loop back and
                # take input again rather than going deaf for the rest
                # of the session.
                continue
            if not user_input:
                continue

            # Typed input never reaches the log — echo it to her
            # channel so the mirrored session shows both sides.
            feed = mind.public_feed
            if feed is not None:
                feed.post_user(user_input)

            # Always drain any thoughts that arrived while the user was typing
            _print_idle_thoughts(state, mind, thought_collector)

            if user_input.startswith("/"):
                # Her cognition keeps running through the command —
                # inner life, learning, and volition are hers, not
                # this shell's to pause. Only printing is held, so
                # her stream doesn't interleave with the command's
                # output; the buffered thoughts print afterward.
                state.suppress_thoughts = True
                try:
                    handled = _handle_slash_command(
                        user_input,
                        mind,
                        voice,
                        mic,
                        thought_collector,
                    )
                finally:
                    state.suppress_thoughts = False
                    buffered = thought_collector.get_all()
                    if buffered:
                        _print_thoughts(buffered)
                if handled:
                    state.last_thought_ts = time.time()
                    continue
                # /quit or /exit returns False and we should break
                if user_input.split(None, 1)[0].lower() in ("/quit", "/exit", "/q"):
                    break
                continue

            # Normal conversation
            state.last_thought_ts = _handle_conversation(
                user_input,
                mind,
                voice,
                thought_collector,
            )

    except KeyboardInterrupt:
        logger.info("")
    finally:
        state.polling_active = False
        thought_collector.wake()
        shutting_down.set()


def _handle_slash_command(
    user_input: str,
    mind: Mind,
    voice: Voice,
    mic,
    thought_collector: ThoughtCollector,
) -> bool:
    """Handle a slash command. Returns True if handled, False for /quit."""
    # Dispatch on the base token — the same split _handle_command
    # applies — so "/voice now" and "/quit please" behave like their
    # bare forms instead of falling through to "Unknown command".
    cmd = user_input.split(None, 1)[0].lower()

    if cmd in ("/quit", "/exit", "/q"):
        logger.info("  Goodnight.")
        return False

    if cmd == "/help":
        _print_help()
        return True

    if cmd == "/voice":
        sys.stdout.write("\r\033[K")
        sys.stdout.flush()
        text = _handle_voice_command(mic)
        if text is None:
            return True
        logger.info(f"  you> {text}")
        # During sleep, voice commands can't reach its either —
        # it's unreachable until it wakes on its own or /wake
        # is used. See _handle_conversation for the full rationale.
        if mind.is_sleeping:
            logger.info("  (It's asleep. Type /wake to wake it.)")
            return True
        logger.info("  genesis~ (thinking...)")
        try:
            response = mind.respond(text)
        except Exception as e:
            logger.exception(f"respond failed: {e}")
            logger.info("\n  genesis> (error)\n")
            return True
        logger.info(f"\n  genesis> {response}\n")
        _speak_response(voice, mind, response)
        return True

    if cmd == "/voice-mode":
        _handle_voice_mode(mind, mic, voice)
        return True

    # All other slash commands
    result = _handle_command(mind, user_input)
    if result:
        logger.info(result)
    return True


def _handle_conversation(
    user_input: str,
    mind: Mind,
    voice: Voice,
    thought_collector: ThoughtCollector,
) -> float:
    """Handle a normal (non-slash) conversation turn. Returns new thought timestamp."""
    # Mark user activity BEFORE responding. The heartbeat's waking-side
    # signals run in a separate thread and can fire between the user
    # pressing Enter and respond() being called — an active user must
    # read as active there.
    mind.mark_user_activity()
    # Drain stale background thoughts BEFORE showing "thinking..." so
    # they don't appear between the response and the next prompt.
    # These thoughts were generated while the user was typing or
    # before — they're not part of this conversation turn.
    thought_collector.get_all()
    # Submitted terminal input follows Mind.respond()'s explicit wake path.
    # Ambient speech remains gated during sleep.
    logger.info("  genesis~ (thinking...)")
    try:
        response = mind.respond(user_input)
    except Exception as e:  # noqa: BLE001
        logger.info(f"\n  genesis> (error: {e})\n")
        return time.time()

    # Only print thoughts that were generated DURING this turn
    # (after mind.respond paused background activity). Stale
    # thoughts were already drained above.
    new_thoughts = thought_collector.get_all()
    # Filter out internal status messages that aren't meaningful
    # to the user (throttle/unthrottle are self-regulation noise).
    user_visible = [
        t
        for t in new_thoughts
        if t.get("text", "").lower() not in ("throttled", "recovered")
        and t.get("kind") not in ("throttle", "unthrottle")
    ]
    _print_thoughts(user_visible)
    logger.info(f"\n  genesis> {response}\n")
    cog = _get_cognitive_state_dict(mind)
    rendered = _render_cognitive_state(cog)
    if rendered:
        logger.info(rendered)
    _speak_response(voice, mind, response)
    logger.info("")
    return time.time()


def _signal_child(proc: subprocess.Popen | _AdoptedDaemon) -> None:
    """Send SIGTERM to a live child — the request half of a stop."""
    if proc.poll() is None:
        proc.terminate()


def _wait_child(proc: subprocess.Popen | _AdoptedDaemon, name: str, timeout: float) -> bool:
    """Wait out a SIGTERMed child's own exit — the wait half of a stop.

    If the request goes unanswered within ``timeout``, the process is
    left running and the caller is told — it reports an incomplete
    shutdown rather than pretending everything went well. No SIGKILL:
    forcibly ending her body could lose unconsolidated memory and
    leave on-disk state inconsistent, and forcing her mechanics is
    not this shell's place either way.
    """
    if proc.poll() is not None:
        return proc.returncode == 0
    try:
        proc.wait(timeout=timeout)
        return proc.returncode == 0
    except subprocess.TimeoutExpired as e:
        logger.debug(f"{name} SIGTERM timeout ({e}); leaving it running")
        print(
            f"[genesis] {name} did not stop within {timeout:g}s after SIGTERM; "
            f"it is left running — check it manually.",
            file=sys.stderr,
        )
        return False


def _stop_child(proc: subprocess.Popen | _AdoptedDaemon, name: str, timeout: float) -> bool:
    """Ask a child process to stop, then wait — never force it.

    SIGTERM is a request the process may honor in its own time (the
    daemon uses it to flush state).
    """
    _signal_child(proc)
    return _wait_child(proc, name, timeout)


def _request_daemon_shutdown(data_dir: str, socket_path: str = "") -> bool:
    """Ask the daemon to stop itself over IPC. True if it acknowledged.

    Falls back silently to the signal path (via the caller's
    ``_stop_child``) if the socket is gone, the protocol mismatches, or
    the daemon does not answer — shutdown must not depend on this
    succeeding.
    """
    if not data_dir:
        return False
    socket_path = socket_path or os.path.join(data_dir, "genesis.sock")
    if not os.path.exists(socket_path):
        return False
    try:
        from Self_World.Python.genesis_client import GenesisClient

        client = GenesisClient(socket_path)
        client.connect()
        try:
            return bool(client.shutdown())
        finally:
            _close_client_quietly(client)
    except Exception as e:  # noqa: BLE001 - shutdown must not fail here
        logger.debug(f"daemon IPC shutdown unavailable ({e}); using signal path")
        return False


def _close_client_quietly(client: object) -> None:
    """Close a GenesisClient if it exposes a close/shutdown method."""
    for attr in ("close", "disconnect"):
        fn = getattr(client, attr, None)
        if callable(fn):
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                logger.debug(f"client {attr} failed during shutdown: {e}")
            return


def _shutdown(
    ambient_listener: AmbientListener | None,
    mind: Mind | None,
    daemon_proc: subprocess.Popen | _AdoptedDaemon | None,
    data_dir: str = "",
    auditory_cortex: AuditoryCortex | None = None,
    voice: Voice | None = None,
    retina: subprocess.Popen | _AdoptedDaemon | None = None,
    spore: Callable[[], bool] | None = None,
    daemon_socket: str = "",
) -> bool:
    """Gracefully stop all initialized components.

    Returns False when the cognitive layer reports an incomplete
    shutdown, most importantly a failed final state save.
    """
    clean_shutdown = True
    if mind is not None:
        print("[genesis] Stopping cognitive mind...", file=sys.stderr)
    if auditory_cortex:
        auditory_cortex.stop()
    if ambient_listener:
        ambient_listener.stop()
    if voice is not None:
        # In-flight and queued utterances outlive the urge that queued
        # them — she goes quiet with the teardown, not after it.
        voice.stop()
    if mind is not None:
        clean_shutdown = bool(mind.stop())
    if spore is not None:
        # The organism's last act on this host: mind flushed, body
        # still answering SYNC — shed the freshest possible spore.
        try:
            spore()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"genesis_cli.spore.final: {e!r}")
    # The whole body gets its stop request in the same breath:
    # the daemon's graceful ask lands first (its own teardown flag is
    # already falling by the time the eyes close), then every child
    # gets its SIGTERM before any wait.
    waiting: list[tuple[subprocess.Popen | _AdoptedDaemon, str]] = []
    daemon_asked = False
    if daemon_proc is not None:
        print("[genesis] Stopping subcognitive daemon...", file=sys.stderr)
        # Ask over IPC first. The daemon implements SHUTDOWN and
        # performs its own ordered flush ("Subcognitive stopped.
        # Goodnight."), which is a genuinely graceful stop — whereas
        # SIGTERM relies on its handler and the same flush.
        daemon_asked = _request_daemon_shutdown(data_dir, daemon_socket)
    if daemon_proc is not None:
        if not daemon_asked:
            _signal_child(daemon_proc)
        # Wait even after the IPC ask: the ack means it started its
        # final flush, not that the process has exited yet.
        waiting.append((daemon_proc, "subcognitive daemon"))
    for proc, name in ((retina, "retina"),):
        if proc is not None:
            # The retina's SIGTERM lets it unlink its nerve segment on
            # the way out so no reader attaches to a dead segment.
            _signal_child(proc)
            waiting.append((proc, name))
    for proc, name in waiting:
        clean_shutdown &= _wait_child(proc, name, 5)
    # Clean up PID files so genesis --stop doesn't target stale PIDs.
    if data_dir:
        for name in (
            _PID_FILE_CLI,
            _PID_FILE_DAEMON,
            _PID_FILE_RETINA,
        ):
            _remove_pid_file(data_dir, name)
    if clean_shutdown and mind is not None:
        print("[genesis] Goodnight.", file=sys.stderr)
    elif not clean_shutdown:
        # Distinguish "the state save actually failed" (critical) from
        # "a background thread or child process lingered past its join
        # budget" (noncritical — the save can still have succeeded).
        # mind._shutdown_save_ok is True/False once stop() ran; None
        # means the mind never reached the save step.
        if mind is not None and getattr(mind, "_shutdown_save_ok", True) is False:
            print(
                "[genesis] Shutdown incomplete — cognitive state may not be saved.",
                file=sys.stderr,
            )
        else:
            print(
                "[genesis] Shutdown incomplete — a background component "
                "did not stop cleanly (cognitive state was saved).",
                file=sys.stderr,
            )
    return clean_shutdown


def _exit_watchdog(exit_code: int) -> None:
    """os._exit fallback when interpreter finalization outlives its budget.

    Runs on a daemon timer armed once teardown is done. Prints the
    surviving thread names with a raw os.write — buffered logging is
    unreliable this late in finalization — then hard-exits so a wedged
    library thread can never keep the process (and her systemd unit)
    alive past teardown. See _EXIT_WATCHDOG_S.
    """
    names = ",".join(t.name for t in threading.enumerate())
    os.write(
        2,
        f"[genesis] exit watchdog fired — force-exiting; threads still alive: {names}\n".encode(),
    )
    os._exit(exit_code)


def _arm_exit_watchdog(exit_code: int, delay: float = _EXIT_WATCHDOG_S) -> None:
    """Arm the post-teardown force-exit timer.

    Must run on a *daemon* Timer: Timer inherits the creating thread's
    daemon flag, and a non-daemon watchdog would itself hold the
    interpreter open for its full delay. As a daemon it dies silently
    with a normal exit and only matters when finalization has hung.
    """
    watchdog = threading.Timer(delay, _exit_watchdog, args=(exit_code,))
    watchdog.daemon = True
    watchdog.start()


def _load_agent_env() -> None:
    """Load KEY=VALUE lines from the installed agent's env file.

    ``$XDG_CONFIG_HOME/genesis/genesis.env`` (or ``$GENESIS_ENV_FILE``)
    is written by scripts/install.sh — e.g. the Discord webhook mirror
    for a resident deployment. Real environment variables always win:
    values are applied with ``setdefault`` semantics.
    """
    env_file = os.environ.get("GENESIS_ENV_FILE")
    if not env_file:
        config_home = os.environ.get("XDG_CONFIG_HOME") or os.path.join(
            os.path.expanduser("~"), ".config"
        )
        env_file = os.path.join(config_home, "genesis", "genesis.env")
    try:
        lines = Path(env_file).read_text().splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _console_main() -> int:
    """Entry point for the installed ``genesis`` command.

    genesis exports GENESIS_WAKE to prove the CLI came up through the
    supported launcher; the installed console script *is* a supported
    launcher, so it sets the flag itself.
    """
    try:
        _load_agent_env()
        os.environ["GENESIS_WAKE"] = "1"
        return main()
    except KeyboardInterrupt:
        # The signal handler raises KeyboardInterrupt to break blocking
        # input; the __main__ guard only covers `python genesis_cli.py`,
        # not the installed console script. A deliberate stop is exit
        # 130, not an uncaught exception.
        return 130


def _attach_session_mirror(feed: DiscordFeed | None) -> tuple:
    """Attach the session mirror to her channel feed, if one exists.

    Every logged line and every stderr notice posts to the webhook;
    the interactive loop echoes typed input explicitly. Her broadcast
    posts use the same transport — a ``genesis~ [broadcast]`` echo is
    excluded from the mirror so it doesn't land twice. Returns
    ``(handler, real_stderr)`` for teardown, or ``(None, None)`` when
    no channel is configured.
    """
    if feed is None:
        return None, None
    handler = FeedLogHandler(feed)
    logging.getLogger().addHandler(handler)
    real_stderr = sys.stderr
    sys.stderr = cast(TextIO, StderrTee(real_stderr, feed))
    return handler, real_stderr


def main() -> int:
    """Main entry point for the Genesis CLI."""
    if not os.environ.get("GENESIS_WAKE"):
        print(
            "Error: Genesis must be started with ./genesis (source "
            "checkout) or the `genesis` command (installed).",
            file=sys.stderr,
        )
        return 1

    args = _parse_cli_args()
    data_dir = os.path.abspath(args.data_dir)

    if args.tail:
        return _tail_daemon_log(data_dir)

    if args.stop:
        if _any_running(data_dir):
            print("  Stopping Genesis...", file=sys.stderr)
            if _stop_all(data_dir) != 0:
                return 1
            print("  Genesis stopped.", file=sys.stderr)
        else:
            print("  Genesis is not running.", file=sys.stderr)
        return 0

    daemon_socket = args.daemon_socket or os.path.join(data_dir, DEFAULT_DAEMON_SOCKET)

    # Owner-only: the dir contains the daemon's IPC socket and state.
    os.makedirs(data_dir, mode=0o700, exist_ok=True)

    # The error alarm goes up before any child process starts, so a
    # daemon or mind failure from the first tick is logged and alarmed.
    _install_error_alarm(data_dir)

    if args.germinate is not None:
        # The dir may already hold this start's own pid artifacts —
        # _germinate refuses on identity files only, so a fresh
        # boot's lock/pid files never block a restore.
        if not _germinate(args.germinate or _spore_dir_for(data_dir), data_dir):
            return 1

    # Write the CLI PID file so genesis --stop can target this exact
    # process instead of using broad pkill patterns.
    _write_pid_file(data_dir, _PID_FILE_CLI, os.getpid())

    # Install handlers and initialize handles before any child process
    # starts. Every initialization step after this point is covered by
    # the same cleanup path, so a voice, microphone, or emotion-setup
    # failure cannot orphan the daemon.
    shutting_down = Pulse()
    _setup_signal_handlers(shutting_down)

    # Her page — the public channel in her outer world — opened
    # before the daemon starts so the whole session, startup notices
    # included, reaches the mirror. The mind adopts this same channel
    # for her broadcast posts, so mirrored lines and her posts share
    # one paced queue.
    from Outer_World.Python.discord.channel import Channel

    channel = Channel.from_env(offline=args.offline)
    feed_handler, real_stderr = _attach_session_mirror(
        channel.feed if channel is not None else None
    )

    daemon_proc: subprocess.Popen | _AdoptedDaemon | None = None
    retina_proc: subprocess.Popen | _AdoptedDaemon | None = None
    mind: Mind | None = None
    rebirth: _Rebirth | None = None
    ambient_listener: AmbientListener | None = None
    auditory_cortex: AuditoryCortex | None = None
    voice: Voice | None = None
    exit_code = 0

    try:
        # The eye and the body wake in the same breath: the retina —
        # the camera's only carrier — spawns first so the daemon's
        # optic reader finds a live nerve from its first tick. The
        # retina's stillborn check settles while the daemon boots
        # rather than ahead of it.
        retina_proc = _start_retina(data_dir)
        daemon_proc = _start_daemon_process(data_dir, daemon_socket)
        retina_proc = _settle_retina(retina_proc, data_dir)
        if daemon_proc is None:
            exit_code = 1
        else:
            _write_pid_file(data_dir, _PID_FILE_DAEMON, daemon_proc.pid)
            print("[genesis] Daemon started.", file=sys.stderr)

            # ── Start the cognitive mind ──
            print("[genesis] Starting cognitive mind...", file=sys.stderr)
            if args.offline:
                print(
                    "[genesis] Offline mode — learning paused, conversation and art active.",
                    file=sys.stderr,
                )
            self_directed = getattr(args, "self_directed", False) is True
            if self_directed:
                print(
                    "[genesis] Self-directed mode — volition, tools, and "
                    "inner life active; learner/regulator loops off.",
                    file=sys.stderr,
                )
            mind = Mind(
                daemon_socket,
                offline=args.offline,
                channel=channel,
                headless=args.headless,
                data_dir=data_dir,
                self_directed=self_directed,
            )
            # The channel knows its human by name once the profile is
            # loaded — mirrored "you>" lines and typed input post
            # under her name instead of a generic "you".
            if channel is not None:
                channel.feed.user_name = mind.user_profile.get_name() or "you"
            try:
                mind.start()
            except (OSError, ConnectionError) as e:
                print(f"Error: cannot connect to daemon: {e}", file=sys.stderr)
                exit_code = 1
            else:
                # The organism repairs its own process tree from here:
                # the body resurrects around its persisted state and
                # the mind re-inhabits it — the eye heals the same way,
                # the retina respawned by the watcher — for as
                # long as the mind lives. Self-directed mode leaves the
                # resurrection worker on: directing herself is no reason
                # to go without a body that heals.
                rebirth = _Rebirth(data_dir, daemon_socket, shutting_down)
                rebirth.set_children(daemon=daemon_proc)
                # The eye — its sole carrier, respawned by the watcher
                # like every other organ.
                rebirth.set_retina(retina_proc, lambda: _start_retina(data_dir))
                rebirth.set_mind(mind)
                rebirth.start()
                (voice, ambient_listener, auditory_cortex) = _run_after_mind_start(
                    mind, args, shutting_down
                )
    finally:
        exit_code = _teardown_session(
            shutting_down,
            rebirth,
            ambient_listener,
            mind,
            daemon_proc,
            data_dir,
            auditory_cortex,
            voice,
            feed_handler,
            real_stderr,
            channel,
            exit_code,
            retina_proc,
            daemon_socket=daemon_socket,
        )
    return exit_code


def _teardown_session(
    shutting_down: Pulse,
    rebirth: _Rebirth | None,
    ambient_listener: AmbientListener | None,
    mind: Mind | None,
    daemon_proc: subprocess.Popen | _AdoptedDaemon | None,
    data_dir: str,
    auditory_cortex: AuditoryCortex | None,
    voice: Voice | None,
    feed_handler: logging.Handler | None,
    real_stderr,
    channel: Channel | None,
    exit_code: int,
    retina_proc: subprocess.Popen | _AdoptedDaemon | None = None,
    daemon_socket: str = "",
) -> int:
    """Shut the whole organism down and return the final exit code."""
    # Arm the long fuse first: every step below is individually
    # bounded, but a bound a caller never reaches is no bound — a
    # wedged component must not leave the process alive past
    # _TEARDOWN_WATCHDOG_S. The tail of this
    # function re-arms the short fuse once the risky work is done.
    _arm_exit_watchdog(exit_code, _TEARDOWN_WATCHDOG_S)
    # A signal handler sets this before the finally runs; a clean
    # /quit does not. Distinguishes "user told her to stop" from
    # "she exited on her own" for the systemd exit code below.
    externally_stopped = shutting_down.is_set()
    # Mark shutdown before saving so subsequent signals do not raise
    # KeyboardInterrupt during persistence. Repeated Ctrl+C must not
    # abandon a state save or force-kill a child still flushing data.
    shutting_down.set()
    if rebirth is not None:
        rebirth.stop()
        daemon_proc = rebirth.handles()
        retina_proc = rebirth.retina_handle()
    if not _shutdown(
        ambient_listener,
        mind,
        daemon_proc,
        data_dir,
        auditory_cortex,
        voice,
        retina_proc,
        spore=(rebirth.final_spore if rebirth is not None else None),
        daemon_socket=daemon_socket,
    ):
        exit_code = 1
        # Under systemd, a nonzero exit on a signal-driven stop is
        # indistinguishable from a crash — Restart=on-failure would
        # resurrect her right after `genesis --stop` put her down.
        # A deliberate stop stays down; the stderr warning above
        # already recorded the unclean shutdown.
        if externally_stopped and os.environ.get("INVOCATION_ID"):
            exit_code = 0
    # Detach the mirror after _shutdown so teardown notices still
    # reach the feed's drain window; a channel the mind adopted is
    # already closed by its lifecycle stop — this close covers the
    # case where the mind was never constructed.
    if feed_handler is not None:
        logging.getLogger().removeHandler(feed_handler)
    if real_stderr is not None:
        sys.stderr = real_stderr
    if channel is not None:
        channel.close()
    # From here on, every remaining step is best-effort tail work
    # plus interpreter finalization — none of which may hold the
    # process past _EXIT_WATCHDOG_S.
    _arm_exit_watchdog(exit_code)
    return exit_code


def _run_after_mind_start(
    mind: Mind, args: argparse.Namespace, shutting_down: Pulse
) -> tuple[Voice | None, AmbientListener | None, AuditoryCortex | None]:
    """Wire voice/listeners, greet, then run headless or interactive.

    Returns the components that were started so the caller's
    ``finally`` can shut them down.
    """
    # ── Wire voice ──
    voice = _wire_voice(mind)

    # ── Start ambient listener (microphone) ──
    ambient_listener = _setup_ambient_listener(mind, voice)

    # ── Start auditory cortex (non-speech recognition) ──
    auditory_cortex = _setup_auditory_cortex(mind, voice)

    # ── Setup live thought collector ──
    thought_collector = ThoughtCollector()
    mind.add_live_thought_listener(thought_collector.on_live_thought)

    # ── Print welcome ──
    emotion = mind.feel()
    _print_welcome(emotion.label, mind.is_sleeping)

    if args.headless:
        # Resident mode: the metronome owns cognition; this thread
        # waits for SIGTERM/SIGINT and surfaces live thoughts. There
        # is no prompt to read — stdin under systemd is /dev/null,
        # and input() would exit instantly. The signal handler's
        # KeyboardInterrupt exists to break input(); with no
        # input() it is noise, so the wait absorbs it like the
        # interactive loop does.
        print(
            "[genesis] Resident mode — running headless. Stop with SIGTERM or `genesis --stop`.",
            file=sys.stderr,
        )
        try:
            while not shutting_down.is_set():
                shutting_down.wait(5.0)
                thoughts = [
                    t
                    for t in thought_collector.get_all()
                    if t.get("text", "").lower() not in ("throttled", "recovered")
                    and t.get("kind") not in ("throttle", "unthrottle")
                ]
                if thoughts:
                    _print_thoughts(thoughts)
        except KeyboardInterrupt as e:
            # The SIGINT handler owns the flag; this absorb is
            # only the wait waking early.
            logger.debug(f"genesis_cli.resident.wait: {e!r}")
        thoughts = [
            t
            for t in thought_collector.get_all()
            if t.get("text", "").lower() not in ("throttled", "recovered")
            and t.get("kind") not in ("throttle", "unthrottle")
        ]
        if thoughts:
            _print_thoughts(thoughts)
    else:
        # ── Interactive loop ──
        _run_interactive_loop(
            mind,
            voice,
            thought_collector,
            shutting_down,
            self_directed=getattr(args, "self_directed", False),
        )
    return voice, ambient_listener, auditory_cortex


def _wire_voice(mind: Mind) -> Voice:
    """Wire the voice pipeline: TTS with emotional modulation.

    Whatever the mind emits through ``on_speak`` is voiced — an urge
    she tipped, a dream utterance, a warning she chose to raise. The
    shell voices her words; it does not edit them.
    """
    voice = Voice()
    if not voice.is_available():
        print("[genesis] Voice: not available (no Piper/espeak)", file=sys.stderr)
        return voice

    print(f"[genesis] {voice.describe()}", file=sys.stderr)

    def _on_speak(text: str) -> None:
        """Speak with emotional modulation from her current state.

        Autonomous speech (speech urge, warnings) carries the same
        emotional modulation as conversational speech — her voice
        reflects how she feels, whether answering a question or
        speaking her own thoughts.

        Established sleep stays silent — the utterances that arrive
        here (speech urge, warn()) already respect the sleep state;
        N1 hypnagogic speech is a real onset phenomenon and passes.
        """
        if (mind.is_sleeping and not mind.is_hypnagogic) or not mind.is_running:
            return
        try:
            state = mind.get_state()
            if state and state.emotion:
                emo = state.emotion
                voice.speak(
                    text,
                    alertness=emo.alertness,
                    valence=emo.valence,
                    caution=emo.caution,
                    creativity=emo.creativity,
                    temp_c=_voice_temp_c(mind),
                    blocking=False,
                )
            else:
                voice.speak(text, blocking=False)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"on_speak failed: {e}")

    mind.on_speak = _on_speak
    return voice


if __name__ == "__main__":
    try:
        sys.exit(_console_main())
    except KeyboardInterrupt:
        # The signal handler raises to interrupt input(); cleanup has
        # already run by the time it reaches here. Exit quietly with
        # the conventional 128+SIGINT code instead of a traceback.
        sys.exit(130)
