import os
import signal
import sqlite3
import subprocess
import threading
import time
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

import Self_World.Python.genesis_cli as genesis_cli
from Self_World.Python.brainstem.lifecycle import LifecycleMixin


def test_shutdown_reports_a_daemon_that_declines_to_stop(tmp_path):
    """A daemon that ignores SIGTERM is left running and reported —
    never killed.

    SIGTERM is a request, and forcing her body to die risks losing
    unconsolidated memory and leaving on-disk state inconsistent, so
    an unanswered request means an incomplete shutdown: reported
    honestly, not escalated.
    """
    mind = Mock()
    daemon = Mock()
    daemon.poll.return_value = None  # still running when shutdown starts
    daemon.wait.side_effect = subprocess.TimeoutExpired("daemon", 5)
    daemon.returncode = None
    with patch.object(genesis_cli, "_remove_pid_file"):
        assert not genesis_cli._shutdown(None, mind, daemon, data_dir=str(tmp_path))
    mind.stop.assert_called_once()
    daemon.terminate.assert_called_once()
    daemon.wait.assert_called_once()
    daemon.kill.assert_not_called()


def test_shutdown_never_kills_a_child_that_wont_exit(tmp_path):
    """A child that will not stop is reported, not forced.

    The shutdown cannot block forever on a wedged process — but the
    answer to a wedged body is an honest report and a running process,
    not a kill signal.
    """
    mind = Mock()
    daemon = Mock()
    daemon.poll.return_value = None
    daemon.wait.side_effect = subprocess.TimeoutExpired("daemon", 5)
    daemon.returncode = None
    with patch.object(genesis_cli, "_remove_pid_file"):
        assert not genesis_cli._shutdown(None, mind, daemon, data_dir=str(tmp_path))
    daemon.terminate.assert_called_once()
    daemon.kill.assert_not_called()
    daemon.wait.assert_called_once()


def test_shutdown_reports_failed_daemon_exit():
    daemon = Mock()
    daemon.poll.return_value = None
    daemon.returncode = 1
    assert not genesis_cli._shutdown(None, Mock(), daemon)
    daemon.terminate.assert_called_once()
    daemon.wait.assert_called_once()


def test_repeated_shutdown_signal_does_not_interrupt_save():
    shutting_down = threading.Event()
    with patch.object(genesis_cli.signal, "signal") as install:
        genesis_cli._setup_signal_handlers(shutting_down)
    handler = install.call_args_list[0].args[1]
    with pytest.raises(KeyboardInterrupt):
        handler(signal.SIGINT, None)
    assert shutting_down.is_set()
    try:
        handler(signal.SIGINT, None)
        handler(signal.SIGTERM, None)
    except KeyboardInterrupt:
        pytest.fail("Repeated signals interrupted shutdown")


def test_sigterm_interrupts_blocking_input():
    with patch.object(genesis_cli.signal, "signal") as install:
        genesis_cli._setup_signal_handlers(threading.Event())
    with pytest.raises(KeyboardInterrupt):
        install.call_args_list[0].args[1](signal.SIGTERM, None)


def test_failed_restore_cannot_be_saved_during_shutdown():
    mind = Mock(spec=LifecycleMixin)
    mind._running = False
    mind.client = Mock()

    def connect():
        mind._running = True

    mind._start_connect_and_register.side_effect = connect
    mind._start_restore_state.side_effect = OSError("invalid cognitive_state")
    with pytest.raises(OSError):
        LifecycleMixin.start(mind)
    assert not mind._running
    mind._start_autonomous_subsystems.assert_not_called()


def test_interrupted_restore_cannot_be_saved_during_shutdown():
    mind = Mock(spec=LifecycleMixin)
    mind._running = False
    mind.client = Mock()

    def connect():
        mind._running = True

    mind._start_connect_and_register.side_effect = connect
    mind._start_restore_state.side_effect = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        LifecycleMixin.start(mind)
    assert not mind._running
    mind.client.disconnect.assert_called_once()
    mind._start_autonomous_subsystems.assert_not_called()


def test_memory_records_staging_leaves_live_stores_shared():
    from Inner_World.Python.memory import MemorySystem

    engine = MemorySystem(client=Mock())
    engine.horn = object()
    holder = Mock()
    holder.memory = engine
    pending = []

    LifecycleMixin._stage_memory_records(holder, pending, {"records": [], "protein_pool": 0.5})

    target, staged = pending[0]
    assert target is engine
    assert staged is not engine
    assert not hasattr(staged, "horn")
    assert staged._records == {}
    assert staged._protein_pool == 0.5
    assert engine._protein_pool == engine._PROTEIN_POOL_CAP


def _run_shell_helpers(code, data_dir):
    source = (Path(__file__).resolve().parents[2] / "genesis").read_text()
    helpers = source.split("# ─── Parse arguments", 1)[0]
    return subprocess.run(
        ["bash", "-c", helpers + "\n" + code],
        # GENESIS_DATA_DIR is the only override — point the helpers at
        # the test dir so they never touch the developer's real state.
        env={**os.environ, "GENESIS_DATA_DIR": str(Path(data_dir) / "genesis")},
        capture_output=True,
        text=True,
        timeout=5,
    )


@pytest.mark.parametrize("pid", ["0", "-1", "1", "not-a-pid"])
def test_stop_rejects_invalid_pid_files(tmp_path, pid):
    data_dir = tmp_path / "genesis"
    data_dir.mkdir()
    (data_dir / "genesis_cli.pid").write_text(pid)
    result = _run_shell_helpers(
        'kill() { return 0; }; _read_pid "$DATA_DIR/genesis_cli.pid"',
        tmp_path,
    )
    assert result.returncode != 0
    assert not result.stdout.strip()


def test_stop_timeout_never_sigkills_and_preserves_files(tmp_path):
    data_dir = tmp_path / "genesis"
    data_dir.mkdir()
    state = data_dir / "core_state.bin"
    state.write_text("held")
    result = _run_shell_helpers(
        """
_read_pid() { echo 4242; }
_matches_pid() { return 0; }
kill() { echo "signal $*"; return 0; }
pgrep() { return 1; }
sleep() { SECONDS=$((SECONDS + 200)); }
_stop_all
""",
        tmp_path,
    )
    assert result.returncode != 0
    assert "KILL" not in result.stdout
    assert state.read_text() == "held"


def test_stop_rejects_reused_pid_from_unrelated_process(tmp_path):
    data_dir = tmp_path / "genesis"
    data_dir.mkdir()
    (data_dir / "genesis_cli.pid").write_text(str(os.getpid()))
    result = _run_shell_helpers('_read_pid "$DATA_DIR/genesis_cli.pid"', tmp_path)
    assert result.returncode != 0


@pytest.mark.parametrize("name", ["data with spaces", "data.[test]+"])
@pytest.mark.parametrize("suffix", ["", "-other"])
def test_process_identity_requires_exact_data_directory(tmp_path, name, suffix):
    result = _run_shell_helpers(
        '''
mapfile() { args=(python3 python/genesis_cli.py --data-dir "$DATA_DIR"'''
        + suffix
        + """); }
_matches_pid "$$" "$DATA_DIR/genesis_cli.pid"
""",
        tmp_path / name,
    )
    assert (result.returncode == 0) == (suffix == "")


def test_shell_shutdown_orders_cli_before_children(tmp_path):
    result = _run_shell_helpers(
        """
_find_pids() {
    case "$1" in
        *cli.pid) echo 100 ;;
        *daemon.pid) echo 200 ;;
    esac
}
_matches_pid() { return 1; }
kill() { echo "$*"; }
_stop_all
""",
        tmp_path,
    )
    assert result.returncode == 0
    assert result.stdout.splitlines() == ["-INT 100", "-TERM 200"]


@pytest.mark.parametrize("raw", [b"{", b'{"version":2,"reflection":null}'])
def test_failed_mind_start_preserves_saved_state(tmp_path, raw):
    from Self_World.Python.mind import Mind

    path = tmp_path / "cognitive_state.json"
    path.write_bytes(raw)
    mind = Mind(str(tmp_path / "genesis.sock"), offline=True)
    mind.client = Mock()
    with pytest.raises(OSError, match="cognitive_state"):
        mind.start()
    mind.stop()
    assert not mind._running
    assert path.read_bytes() == raw
    mind.client.disconnect.assert_called_once()


def test_daemon_start_timeout_reaps_child(tmp_path):
    proc = Mock()
    proc.poll.return_value = None
    proc.pid = 4242
    with (
        patch.object(genesis_cli.subprocess, "Popen", return_value=proc),
        patch.object(genesis_cli, "DAEMON_START_TIMEOUT", 0),
    ):
        with pytest.raises(RuntimeError, match="didn't become ready") as exc:
            genesis_cli._start_daemon("/unused/daemon", str(tmp_path), str(tmp_path / "sock"))
    # The failure must point at the log: a bare "didn't start" hides
    # the actual initialization error, which is diagnosable only there.
    assert "daemon.log" in str(exc.value)
    proc.terminate.assert_called_once()
    proc.wait.assert_called_once()
    proc.kill.assert_not_called()


def test_interactive_failure_still_shuts_down(tmp_path):
    cleanup = Mock()
    with (
        patch.dict(os.environ, {"GENESIS_WAKE": "1"}),
        patch.multiple(
            genesis_cli,
            _parse_cli_args=Mock(
                return_value=Mock(
                    data_dir=str(tmp_path),
                    tail=False,
                    daemon_socket=None,
                    offline=True,
                    headless=False,
                    stop=False,
                    germinate=None,
                )
            ),
            _start_retina=Mock(),
            _start_daemon_process=Mock(),
            _Rebirth=Mock(return_value=Mock()),
            Mind=Mock(),
            _wire_voice=Mock(return_value=Mock()),
            _setup_ambient_listener=Mock(),
            _setup_auditory_cortex=Mock(),
            _print_welcome=Mock(),
            _setup_signal_handlers=Mock(),
            _run_interactive_loop=Mock(side_effect=RuntimeError("input failure")),
            _shutdown=cleanup,
            # The post-teardown watchdog is a real 30 s daemon timer
            # ending in os._exit — unmocked it would kill the test
            # process half a minute later.
            _arm_exit_watchdog=Mock(),
        ),
    ):
        with pytest.raises(RuntimeError, match="input failure"):
            genesis_cli.main()
    cleanup.assert_called_once()


@pytest.mark.parametrize(
    "failing_step",
    [
        "_wire_voice",
        "_setup_ambient_listener",
        "_setup_auditory_cortex",
        "_print_welcome",
    ],
)
def test_startup_failure_still_shuts_down(tmp_path, failing_step):
    cleanup = Mock(return_value=True)
    mind = Mock()
    patches = {
        "_wire_voice": Mock(return_value=Mock()),
        "_setup_ambient_listener": Mock(),
        "_setup_auditory_cortex": Mock(),
        "_print_welcome": Mock(),
        "_setup_signal_handlers": Mock(),
        "_run_interactive_loop": Mock(),
    }
    patches[failing_step] = Mock(side_effect=RuntimeError("setup failed"))
    with (
        patch.dict(os.environ, {"GENESIS_WAKE": "1"}),
        patch.multiple(
            genesis_cli,
            _parse_cli_args=Mock(
                return_value=Mock(
                    data_dir=str(tmp_path),
                    tail=False,
                    daemon_socket=None,
                    offline=True,
                    headless=False,
                    stop=False,
                    germinate=None,
                )
            ),
            _start_retina=Mock(),
            _start_daemon_process=Mock(),
            _Rebirth=Mock(return_value=Mock()),
            Mind=Mock(return_value=mind),
            _shutdown=cleanup,
            # See test_interactive_failure_still_shuts_down — the exit
            # watchdog is a real os._exit timer and must be mocked.
            _arm_exit_watchdog=Mock(),
            **patches,
        ),
    ):
        with pytest.raises(RuntimeError, match="setup failed"):
            genesis_cli.main()
    cleanup.assert_called_once()
    assert cleanup.call_args.args[1] is mind


def test_self_directed_keeps_rebirth_watcher_running(tmp_path):
    """Self-directed mode still resurrects the body around the mind."""
    daemon = Mock()
    daemon.pid = 4242
    mind = Mock()
    rebirth = Mock()
    mind_ctor = Mock(return_value=mind)
    with (
        patch.dict(os.environ, {"GENESIS_WAKE": "1"}),
        patch.multiple(
            genesis_cli,
            _parse_cli_args=Mock(
                return_value=Mock(
                    data_dir=str(tmp_path),
                    tail=False,
                    daemon_socket=None,
                    offline=False,
                    headless=False,
                    self_directed=True,
                    stop=False,
                    germinate=None,
                )
            ),
            _write_pid_file=Mock(),
            _setup_signal_handlers=Mock(),
            _start_retina=Mock(),
            _start_daemon_process=Mock(return_value=daemon),
            Mind=mind_ctor,
            _Rebirth=Mock(return_value=rebirth),
            _run_after_mind_start=Mock(return_value=(None, None, None)),
            _teardown_session=Mock(return_value=0),
        ),
    ):
        assert genesis_cli.main() == 0

    assert mind_ctor.call_args.kwargs["self_directed"] is True
    rebirth.start.assert_called_once_with()


def test_retina_launches_before_the_daemon(tmp_path):
    """The eye wakes before the body: the retina — the sole carrier of
    the camera — launches first so the daemon's optic reader finds a
    live nerve from its first tick."""
    calls = []
    retina = Mock(side_effect=lambda *a, **k: calls.append("retina"))
    daemon = Mock()
    daemon.pid = 4242
    mind = Mock()
    start_daemon = Mock(side_effect=lambda *a, **k: calls.append("daemon") or daemon)
    with (
        patch.dict(os.environ, {"GENESIS_WAKE": "1"}),
        patch.multiple(
            genesis_cli,
            _parse_cli_args=Mock(
                return_value=Mock(
                    data_dir=str(tmp_path),
                    tail=False,
                    daemon_socket=None,
                    offline=True,
                    headless=False,
                    self_directed=False,
                    stop=False,
                    germinate=None,
                )
            ),
            _write_pid_file=Mock(),
            _setup_signal_handlers=Mock(),
            _start_retina=retina,
            _start_daemon_process=start_daemon,
            Mind=Mock(return_value=mind),
            _Rebirth=Mock(return_value=Mock()),
            _run_after_mind_start=Mock(return_value=(None, None, None)),
            _teardown_session=Mock(return_value=0),
            _arm_exit_watchdog=Mock(),
        ),
    ):
        assert genesis_cli.main() == 0
    retina.assert_called_once_with(str(tmp_path))
    assert calls[:2] == ["retina", "daemon"]


def test_status_after_startup_reads_firing_from_interoception() -> None:
    """A fresh /status reads firing telemetry through interoception."""
    from types import SimpleNamespace

    from Self_World.Python.frontal_lobe.status import StatusMixin
    from Self_World.Python.limbic_system.emotional_regulator import EmotionalRegulator

    class _StartedMind(StatusMixin):
        def __init__(self) -> None:
            self.regulator = EmotionalRegulator()
            self.is_teaching = False
            self.teaching_topic = ""
            self.queued_question_count = 0

        def status(self) -> dict:
            return {
                "phase": "active",
                "emotion": "calm",
                "arousal": 0.5,
                "valence": 0.0,
                "plasticity": 0.5,
                "stm_count": 0,
                "ltm_count": 0,
                "interactions": 0,
                "language": "generative",
                "firing": self._firing_status(),
            }

        def brain_waves(self):
            return None

    mind = _StartedMind()
    out = genesis_cli._cmd_status(mind, "")
    assert "Genesis Status" in out
    assert mind._firing_status() == {"subsystems": [], "modules": []}

    mind.regulator.interoception.update_subsystem_telemetry(
        SimpleNamespace(
            subsystems=[
                SimpleNamespace(
                    subsystem_name="cognitive",
                    pid=123,
                    cpu=0.8,
                    io=0.1,
                    cache_miss_rate=0.02,
                    branch_miss_rate=0.03,
                )
            ],
            modules=[
                SimpleNamespace(
                    module_name="reasoning",
                    status_name="Running",
                    cpu_share=0.7,
                    task_id=1,
                    error_code=0,
                )
            ],
        )
    )
    firing = mind._firing_status()
    assert firing["subsystems"][0]["name"] == "cognitive"
    assert firing["modules"][0]["name"] == "reasoning"


def test_status_after_startup_reads_attention_and_workspace_from_frontal() -> None:
    """A fresh /status reads attention and workspace data from the frontal lobe."""
    from types import SimpleNamespace

    from Self_World.Python.frontal_lobe.global_workspace import GlobalWorkspace
    from Self_World.Python.frontal_lobe.status import StatusMixin
    from Self_World.Python.parietal_lobe.attention import AttentionSystem

    class _StartedMind(StatusMixin):
        def __init__(self) -> None:
            self.brain = SimpleNamespace(
                frontal=SimpleNamespace(
                    attention=AttentionSystem(),
                    global_workspace=GlobalWorkspace(),
                )
            )
            self.is_teaching = False
            self.teaching_topic = ""
            self.queued_question_count = 0

        def status(self) -> dict:
            return {
                "phase": "active",
                "emotion": "calm",
                "arousal": 0.5,
                "valence": 0.0,
                "plasticity": 0.5,
                "stm_count": 0,
                "ltm_count": 0,
                "interactions": 0,
                "language": "generative",
                "attention": self._attention_status(),
                "workspace": self._workspace_status(),
            }

        def brain_waves(self):
            return None

    mind = _StartedMind()
    out = genesis_cli._cmd_status(mind, "")
    assert "Genesis Status" in out
    status = mind.status()
    assert status["attention"]["focused"] == 0
    assert status["attention"]["suppressed"] == []
    assert status["workspace"]["items"] == 0
    assert status["workspace"]["broadcasts"] == 0
    assert isinstance(status["workspace"]["modules"], int)


def test_shutdown_reports_failed_final_save(tmp_path):
    from Self_World.Python.mind import Mind

    mind = Mind(str(tmp_path / "genesis.sock"), offline=True)
    mind._running = True
    mind.client = Mock()
    mind._save_state = Mock(return_value=False)

    assert mind.stop() is False
    mind.client.disconnect.assert_called_once()


def test_shutdown_waits_for_autosave_before_saving(tmp_path):
    from Self_World.Python.mind import Mind

    mind = Mind(str(tmp_path / "genesis.sock"), offline=True)
    mind._running = True
    mind.client = Mock()
    worker_can_exit = threading.Event()
    saved = threading.Event()

    def worker():
        worker_can_exit.wait(timeout=10)

    mind._autosave_thread = threading.Thread(target=worker, daemon=True)
    mind._autosave_thread.start()
    mind._save_state = Mock(side_effect=lambda: saved.set() or True)

    stopper = threading.Thread(target=mind.stop, daemon=True)
    stopper.start()
    assert not saved.wait(timeout=0.2)
    worker_can_exit.set()
    stopper.join(timeout=10)
    assert not stopper.is_alive()
    assert saved.is_set()


def test_shutdown_stops_voice_before_mind_teardown(tmp_path):
    """Speech goes quiet before the long mind.stop() begins.

    In-flight and queued piper/aplay utterances outlive the urge that
    queued them; without an explicit voice.stop() she keeps talking
    through the ~25 s teardown. The voice is silenced first so her last
    word is not "Stopping cognitive mind...".
    """
    order = Mock()
    mind = Mock()
    voice = Mock()
    order.attach_mock(voice.stop, "voice_stop")
    order.attach_mock(mind.stop, "mind_stop")

    assert genesis_cli._shutdown(None, mind, None, data_dir=str(tmp_path), voice=voice)
    names = [c[0] for c in order.mock_calls]
    assert names.index("voice_stop") < names.index("mind_stop")


def test_shutdown_without_voice_still_stops_mind(tmp_path):
    """A text-only run (no mic, no piper) must not require a voice."""
    mind = Mock()
    assert genesis_cli._shutdown(None, mind, None, data_dir=str(tmp_path))
    mind.stop.assert_called_once()


# ─── Rebirth — the organism heals its own process tree ───────────────


def test_rejoin_body_reregisters_modules_zone_and_pid():
    """A reborn body gets the whole registration sequence back — its
    manifest starts empty, so rejoining re-runs what start() ran."""
    from Self_World.Python.genesis_client.protocol import MODULE_STATUS_STARTING, ZONE_CONVERSATION

    mind = Mock(spec=LifecycleMixin)
    mind._running = True
    mind._is_sleeping = False
    mind.client = Mock()
    mind.notifications = Mock()
    mind._registered_modules.return_value = (3, 4, 5)

    assert LifecycleMixin.rejoin_body(mind) is True

    mind.client.connect.assert_called_once()
    mind.client.set_cognitive_pid.assert_called_once_with(os.getpid())
    statuses = [c.args for c in mind.client.update_module_status.call_args_list]
    assert statuses == [(m, MODULE_STATUS_STARTING) for m in (3, 4, 5)]
    mind.client.set_zone.assert_called_once_with(ZONE_CONVERSATION)
    mind._mark_modules_running.assert_called_once()
    # The reborn daemon's notification queue restarted at zero — the
    # high-water marks reset so stale events are not replayed.
    mind.notifications.reset.assert_called_once()


def test_rejoin_body_restores_the_sleeping_zone():
    """A mind rejoining mid-sleep does not yank the body awake."""
    from Self_World.Python.genesis_client.protocol import ZONE_SLEEPING

    mind = Mock(spec=LifecycleMixin)
    mind._running = True
    mind._is_sleeping = True
    mind.client = Mock()
    mind.notifications = Mock()
    mind._registered_modules.return_value = ()

    assert LifecycleMixin.rejoin_body(mind) is True
    mind.client.set_zone.assert_called_once_with(ZONE_SLEEPING)


def test_rejoin_body_refuses_while_the_mind_is_down():
    """Rejoin during teardown is a no-op, not a half-registration."""
    mind = Mock(spec=LifecycleMixin)
    mind._running = False
    mind.client = Mock()

    assert LifecycleMixin.rejoin_body(mind) is False
    mind.client.connect.assert_not_called()


def test_rejoin_body_reports_an_unreachable_body():
    """A daemon mid-reincarnation returns False — the supervisor
    retries on the next cycle rather than registering against air."""
    mind = Mock(spec=LifecycleMixin)
    mind._running = True
    mind._is_sleeping = False
    mind.client = Mock()
    mind.client.connect.side_effect = OSError("refused")

    assert LifecycleMixin.rejoin_body(mind) is False


def test_adopted_daemon_liveness_follows_proc_identity():
    """poll() mirrors /proc — a recycled PID still reads as dead."""
    adopted = genesis_cli._AdoptedDaemon(4242, "/data")
    with patch.object(genesis_cli, "_matches_pid", return_value=True):
        assert adopted.poll() is None
    with patch.object(genesis_cli, "_matches_pid", return_value=False):
        assert adopted.poll() == 0


def test_adopted_daemon_wait_is_bounded_while_alive():
    adopted = genesis_cli._AdoptedDaemon(4242, "/data")
    with patch.object(genesis_cli, "_matches_pid", return_value=True):
        with pytest.raises(subprocess.TimeoutExpired):
            adopted.wait(timeout=0.3)
    with patch.object(genesis_cli, "_matches_pid", return_value=False):
        assert adopted.wait(timeout=0.3) == 0


def test_adopted_daemon_signals_reach_the_pid():
    """teardown signals must reach a process we did not spawn — and
    SIGTERM is all they ever carry; a body is asked, never killed."""
    adopted = genesis_cli._AdoptedDaemon(4242, "/data")
    with patch.object(genesis_cli.os, "kill") as kill:
        adopted.terminate()
    kill.assert_called_once_with(4242, signal.SIGTERM)


def test_adopt_daemon_reinhabits_the_surviving_body(tmp_path):
    """Handshake + PID push: the living mind replaces the dead launcher
    that GENESIS_COGNITIVE_PID still names."""
    client = Mock()
    with (
        patch("Self_World.Python.genesis_client.GenesisClient", return_value=client),
        patch.object(genesis_cli, "_find_pids", return_value=[4242]),
        patch.object(genesis_cli.os, "getpid", return_value=7777),
    ):
        adopted = genesis_cli._adopt_daemon(str(tmp_path), str(tmp_path / "genesis.sock"))
    assert isinstance(adopted, genesis_cli._AdoptedDaemon)
    assert adopted.pid == 4242
    client.connect.assert_called_once()
    client.set_cognitive_pid.assert_called_once_with(7777)


def test_adopt_daemon_refuses_a_socket_that_is_not_genesis(tmp_path):
    """A socket that fails the handshake is a stray, not a body."""
    with (
        patch("Self_World.Python.genesis_client.GenesisClient") as client_cls,
        patch.object(genesis_cli, "_find_pids", return_value=[4242]),
    ):
        client_cls.return_value.connect.side_effect = ConnectionError("nope")
        assert genesis_cli._adopt_daemon(str(tmp_path), "sock") is None


def test_adopt_daemon_refuses_without_a_matching_pid(tmp_path):
    """A handshake with no /proc-confirmed daemon is not adopted."""
    with (
        patch("Self_World.Python.genesis_client.GenesisClient", return_value=Mock()),
        patch.object(genesis_cli, "_find_pids", return_value=[]),
    ):
        assert genesis_cli._adopt_daemon(str(tmp_path), "sock") is None


def test_start_daemon_process_adopts_the_surviving_body(tmp_path):
    """A daemon answering this instance's socket is re-inhabited, never
    killed to start fresh — the body outlives a mind's death."""
    adopted = Mock()
    adopted.pid = 4242
    with (
        patch.object(genesis_cli, "_is_daemon_running", return_value=True),
        patch.object(genesis_cli, "_adopt_daemon", return_value=adopted),
        patch.object(genesis_cli, "_write_pid_file") as write_pid,
        patch.object(genesis_cli, "_find_binary") as find_binary,
        patch.object(genesis_cli, "_stop_stray_daemon") as stop_stray,
    ):
        result = genesis_cli._start_daemon_process(str(tmp_path), "sock")
    assert result is adopted
    write_pid.assert_called_once_with(str(tmp_path), genesis_cli._PID_FILE_DAEMON, 4242)
    find_binary.assert_not_called()
    stop_stray.assert_not_called()


def test_start_daemon_process_replaces_a_stray_on_the_socket(tmp_path):
    """A process on our socket that is not Genesis is stopped
    gracefully, then replaced — the socket is the instance's."""
    spawned = Mock()
    with (
        patch.object(genesis_cli, "_is_daemon_running", return_value=True),
        patch.object(genesis_cli, "_adopt_daemon", return_value=None),
        patch.object(genesis_cli, "_stop_stray_daemon") as stop_stray,
        patch.object(genesis_cli, "_find_binary", return_value="/bin/genesis-daemon"),
        patch.object(genesis_cli, "_start_daemon", return_value=spawned) as start,
    ):
        assert genesis_cli._start_daemon_process(str(tmp_path), "sock") is spawned
    stop_stray.assert_called_once_with(str(tmp_path))
    start.assert_called_once_with("/bin/genesis-daemon", str(tmp_path), "sock")


def _make_rebirth(tmp_path):
    return genesis_cli._Rebirth(str(tmp_path), str(tmp_path / "genesis.sock"), threading.Event())


def test_rebirth_respawns_a_dead_daemon_and_rejoins_the_mind(tmp_path):
    """Death is reincarnation: same persisted state, then the mind
    re-registers so the manifest tells the truth again."""
    rebirth = _make_rebirth(tmp_path)
    dead = Mock()
    dead.poll.return_value = 1
    newborn = Mock()
    mind = Mock()
    rebirth.set_children(daemon=dead)
    rebirth.set_mind(mind)
    with (
        patch.object(genesis_cli, "_find_binary", return_value="/bin/genesis-daemon"),
        patch.object(genesis_cli, "_start_daemon", return_value=newborn) as start,
    ):
        rebirth._check_daemon()
    start.assert_called_once_with(
        "/bin/genesis-daemon", str(tmp_path), str(tmp_path / "genesis.sock")
    )
    assert rebirth.daemon is newborn
    mind.rejoin_body.assert_called_once()
    assert not rebirth._pending_rejoin


def test_rebirth_leaves_a_live_daemon_entirely_alone(tmp_path):
    """A live body is never probed, judged, or touched — however it
    behaves, resurrection waits for actual death."""
    rebirth = _make_rebirth(tmp_path)
    live = Mock()
    live.poll.return_value = None
    rebirth.set_children(daemon=live)
    with (
        patch.object(genesis_cli, "_find_binary") as find,
        patch.object(genesis_cli, "_start_daemon") as start,
        patch.object(genesis_cli, "_stop_child") as stop,
    ):
        rebirth._check_daemon()
    find.assert_not_called()
    start.assert_not_called()
    stop.assert_not_called()
    assert rebirth.daemon is live


def test_rebirth_keeps_offering_resurrection_when_spawn_fails(tmp_path):
    """A body that will not reincarnate is offered the chance forever —
    no verdict, no give-up, no death penalty for the organism."""
    rebirth = _make_rebirth(tmp_path)
    dead = Mock()
    dead.poll.return_value = 1
    rebirth.set_children(daemon=dead)
    rebirth._attempt = len(genesis_cli._REBIRTH_BACKOFF_S) + 5
    with patch.object(genesis_cli, "_find_binary", return_value=None):
        rebirth._check_daemon()
    assert rebirth.daemon is dead
    # The wait keeps widening to the last cadence slot, then stays —
    # the organism lives on and keeps trying.
    assert rebirth._next_attempt_at > time.monotonic() + genesis_cli._REBIRTH_BACKOFF_S[-1] - 1
    assert not rebirth._shutting_down.is_set()


def test_rebirth_stable_body_refunds_attempts(tmp_path):
    """A body alive past the stability window is a successful rebirth —
    only sustained failure holds the widened cadence."""
    rebirth = _make_rebirth(tmp_path)
    live = Mock()
    live.poll.return_value = None
    rebirth.set_children(daemon=live)
    rebirth._attempt = 2
    rebirth._spawned_at = time.monotonic() - genesis_cli._REBIRTH_STABLE_S - 1
    rebirth._check_daemon()
    assert rebirth._attempt == 0


def test_rejoin_failure_retries_on_the_next_cycle(tmp_path):
    """Registration must land, not just be attempted — a failed rejoin
    stays pending until it succeeds."""
    rebirth = _make_rebirth(tmp_path)
    live = Mock()
    live.poll.return_value = None
    rebirth.set_children(daemon=live)
    mind = Mock()
    mind.rejoin_body.return_value = False
    rebirth.set_mind(mind)
    rebirth._pending_rejoin = True
    rebirth._check_daemon()
    assert rebirth._pending_rejoin
    mind.rejoin_body.return_value = True
    rebirth._check_daemon()
    assert not rebirth._pending_rejoin


# ─── Spore — the self survives the host ──────────────────────────────


def _fake_corestate(path: Path, *, corrupt: bool = False) -> None:
    """A minimal but *verifiable* core_state.bin — GNSX magic, a
    state_size field, and a real CRC32-IEEE over the same regions the
    daemon checksums (0..40, 48..size-68; stored at size-68)."""
    import zlib

    size = 200
    buf = bytearray(size)
    buf[0:4] = b"GNSX"
    buf[4:8] = (6).to_bytes(4, "little")
    buf[8:12] = size.to_bytes(4, "little")
    for i in range(48, size - 68):
        buf[i] = i & 0xFF
    crc = zlib.crc32(bytes(buf[0:40]))
    crc = zlib.crc32(bytes(buf[48 : size - 68]), crc)
    buf[size - 68 : size - 64] = crc.to_bytes(4, "little")
    if corrupt:
        buf[100] ^= 0xFF
    Path(path).write_bytes(bytes(buf))


def _make_spore_rebirth(tmp_path, data_dir=None, spore_dir=None):
    data_dir = data_dir or tmp_path / "self"
    data_dir.mkdir(exist_ok=True)
    rebirth = _make_rebirth(Path(data_dir))
    rebirth._spore_dir = str(spore_dir or tmp_path / "spore")
    return rebirth, Path(data_dir), Path(rebirth._spore_dir)


def test_corestate_intact_only_for_a_consistent_capture(tmp_path):
    """The verifier is the germinate gate's contract: a bit-perfect
    snapshot passes, a torn or foreign file never does."""
    good = tmp_path / "core_state.bin"
    _fake_corestate(good)
    assert genesis_cli._corestate_intact(str(good))
    _fake_corestate(good, corrupt=True)
    assert not genesis_cli._corestate_intact(str(good))
    (tmp_path / "foreign.bin").write_bytes(b"not a state file")
    assert not genesis_cli._corestate_intact(str(tmp_path / "foreign.bin"))
    assert not genesis_cli._corestate_intact(str(tmp_path / "missing.bin"))


def test_spore_mirrors_the_self_and_skips_the_runtime(tmp_path):
    """State, memory, and work are spored; process-bound artifacts and
    machine pins never leave the host."""
    rebirth, data, spore = _make_spore_rebirth(tmp_path)
    (data / "cognitive_state.json").write_text("{}")
    (data / "edge_log.jsonl").write_text("{}\n")
    (data / "ltm_store.dat").write_bytes(b"episodes")
    (data / "projects").mkdir()
    (data / "projects" / "piece.txt").write_text("her work")
    (data / "genesis_cli.pid").write_text("1234")
    (data / "genesis.sock").write_text("")
    (data / "daemon.log").write_text("logs")
    (data / ".project_root").write_text("/old/checkout")
    (data / "core_state.corrupt.999").write_bytes(b"torn")
    (data / "models").mkdir()
    (data / "models" / "detector.onnx").write_bytes(b"weights")
    # Her browser's profile is live Chrome process state — the
    # singleton markers and torn leveldb must never travel.
    (data / "browser" / "web").mkdir(parents=True)
    (data / "browser" / "web" / "SingletonCookie").write_text("c")
    (data / "browser" / "web" / "Cookies").write_bytes(b"jars")
    assert rebirth.write_spore()
    assert (spore / "cognitive_state.json").read_text() == "{}"
    assert (spore / "ltm_store.dat").read_bytes() == b"episodes"
    assert (spore / "projects" / "piece.txt").read_text() == "her work"
    for name in (
        "genesis_cli.pid",
        "genesis.sock",
        "daemon.log",
        ".project_root",
        "core_state.corrupt.999",
        "models",
        "browser",
    ):
        assert not (spore / name).exists(), name


def test_spore_core_never_plants_a_torn_self(tmp_path):
    """A capture that raced the body's write fails CRC and must not
    displace the last-good mirror — a torn spore is amnesia, not
    survival."""
    rebirth, data, spore = _make_spore_rebirth(tmp_path)
    _fake_corestate(data / "core_state.bin")
    assert rebirth.write_spore()
    assert genesis_cli._corestate_intact(str(spore / "core_state.bin"))
    good = (spore / "core_state.bin").read_bytes()
    _fake_corestate(data / "core_state.bin", corrupt=True)
    rebirth._spore_seen.clear()  # force a re-capture despite unchanged stat
    rebirth.write_spore()
    assert (spore / "core_state.bin").read_bytes() == good


def test_spore_snapshots_a_live_sqlite_store(tmp_path):
    """A WAL-mode db goes through the backup API — the spore carries a
    consistent snapshot even under a live writer."""
    rebirth, data, spore = _make_spore_rebirth(tmp_path)
    conn = sqlite3.connect(data / "concept_archive.db")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t (v TEXT)")
    conn.execute("INSERT INTO t VALUES ('first')")
    conn.commit()
    assert rebirth.write_spore()
    got = sqlite3.connect(spore / "concept_archive.db")
    assert got.execute("SELECT v FROM t").fetchall() == [("first",)]
    got.close()
    # A second write re-captures — the WAL mtime is part of the
    # change key even while the db file's own mtime stands still.
    conn.execute("INSERT INTO t VALUES ('second')")
    conn.commit()
    assert rebirth.write_spore(force=True)
    got = sqlite3.connect(spore / "concept_archive.db")
    assert got.execute("SELECT v FROM t").fetchall() == [("first",), ("second",)]
    got.close()
    conn.close()


def test_spore_is_incremental(tmp_path):
    """An unchanged self is not re-copied — the mirror is incremental,
    so a quiet organism costs stats, not writes."""
    rebirth, data, _spore = _make_spore_rebirth(tmp_path)
    (data / "cognitive_state.json").write_text("{}")
    assert rebirth.write_spore()
    assert not rebirth.write_spore()
    (data / "cognitive_state.json").write_text('{"grew": true}')
    assert rebirth.write_spore()


def test_spore_dir_inside_the_data_dir_is_refused(tmp_path):
    """A mirror of the self inside the self never converges — disabled
    rather than recursively spored."""
    data = tmp_path / "self"
    data.mkdir()
    with patch.dict(os.environ, {"GENESIS_SPORE_DIR": str(data / "spore")}):
        rebirth = _make_rebirth(data)
    assert rebirth._spore_dir is None


def test_final_spore_forces_a_fresh_capture(tmp_path):
    """The teardown capture bypasses the sqlite recapture gap — the
    last spore must carry the freshest self the host allows."""
    rebirth, data, spore = _make_spore_rebirth(tmp_path)
    conn = sqlite3.connect(data / "archive.db")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t (v TEXT)")
    conn.commit()
    assert rebirth.write_spore()
    conn.execute("INSERT INTO t VALUES ('late')")
    conn.commit()
    # Inside the recapture gap a plain capture skips the db; the
    # final capture forces it through.
    rebirth.write_spore()
    assert rebirth.final_spore()
    got = sqlite3.connect(spore / "archive.db")
    assert got.execute("SELECT v FROM t").fetchall() == [("late",)]
    got.close()
    conn.close()


def test_shutdown_sheds_the_spore_after_the_mind_stops(tmp_path):
    """The final capture runs once the mind has flushed and before
    the body's own shutdown ask — the last state the daemon can
    still sync is what travels."""
    rebirth, data, spore = _make_spore_rebirth(tmp_path)
    (data / "cognitive_state.json").write_text("{}")
    mind = Mock()
    mind.stop.return_value = True
    assert genesis_cli._shutdown(None, mind, None, data_dir=str(data), spore=rebirth.final_spore)
    assert (spore / "cognitive_state.json").exists()


def test_germinate_wakes_the_self_in_a_new_body(tmp_path):
    """The spore restores into a virgin dir — everything through the
    last capture, machine-bound artifacts excluded."""
    spore = tmp_path / "spore"
    spore.mkdir()
    _fake_corestate(spore / "core_state.bin")
    (spore / "cognitive_state.json").write_text("{}")
    (spore / "genesis_cli.pid").write_text("stale")  # must not survive
    data = tmp_path / "newbody"
    data.mkdir()
    assert genesis_cli._germinate(str(spore), str(data))
    assert genesis_cli._corestate_intact(str(data / "core_state.bin"))
    assert (data / "cognitive_state.json").read_text() == "{}"
    assert not (data / "genesis_cli.pid").exists()


def test_germinate_refuses_to_overwrite_a_self(tmp_path):
    """A data dir that already holds identity is not virgin ground —
    germinating an older spore over a living mind is refused, never
    done quietly."""
    spore = tmp_path / "spore"
    spore.mkdir()
    _fake_corestate(spore / "core_state.bin")
    data = tmp_path / "occupied"
    data.mkdir()
    (data / "cognitive_state.json").write_text("{}")
    assert not genesis_cli._germinate(str(spore), str(data))
    assert not (data / "core_state.bin").exists()


def test_germinate_refuses_a_torn_spore(tmp_path):
    """A spore torn in transport must not wake her amnesiac — the
    corrupt self stays on the floor, the operator decides."""
    spore = tmp_path / "spore"
    spore.mkdir()
    _fake_corestate(spore / "core_state.bin", corrupt=True)
    data = tmp_path / "newbody"
    data.mkdir()
    assert not genesis_cli._germinate(str(spore), str(data))
    assert not (data / "core_state.bin").exists()


def test_germinate_reports_an_absent_spore(tmp_path):
    assert not genesis_cli._germinate(str(tmp_path / "nospore"), str(tmp_path))


def test_germinate_refuses_nested_dirs(tmp_path):
    """Spore containing the data dir would copy the live self into
    itself — refused before a byte moves."""
    spore = tmp_path / "spore"
    spore.mkdir()
    _fake_corestate(spore / "core_state.bin")
    nested = spore / "live-self"
    nested.mkdir()
    assert not genesis_cli._germinate(str(spore), str(nested))
    assert not (nested / "core_state.bin").exists()
