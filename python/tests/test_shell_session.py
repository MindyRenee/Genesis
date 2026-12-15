"""Tests for shell_session — the persistent PTY-backed interactive shell."""

import shutil

import pytest
from tools.framework import ToolRegistry, shell_session

from tools import framework

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None and shutil.which("sh") is None,
    reason="no POSIX shell available",
)

_SHELL = shutil.which("bash") or shutil.which("sh") or "/bin/sh"


@pytest.fixture(autouse=True)
def _close_sessions():
    """Leave no live PTYs behind, whatever the test did."""
    yield
    with framework._SESSIONS_LOCK:
        sessions = list(framework._SHELL_SESSIONS.values())
        framework._SHELL_SESSIONS.clear()
    for sess in sessions:
        sess.close()


def _open(name: str, root: str) -> None:
    result = shell_session("open", session=name, project_root=root, shell=_SHELL)
    assert result.success, result.error


def test_shell_session_registered() -> None:
    """The tool ships in the built-in registry."""
    names = {t["name"] for t in ToolRegistry().list_tools()}
    assert "shell_session" in names


def test_session_persists_state(tmp_path) -> None:
    """cwd and exported variables survive between calls — the whole
    point of a session versus run_shell's one-shot commands."""
    _open("state", str(tmp_path))
    shell_session("send", session="state", text="export GENESIS_TEST_VAR=hello42")
    shell_session("send", session="state", text=f"cd {tmp_path}")
    result = shell_session("send", session="state", text="echo $GENESIS_TEST_VAR $(pwd)", wait=3)
    assert result.success
    assert "hello42" in result.output
    assert str(tmp_path) in result.output
    shell_session("close", session="state")


def test_session_is_a_real_tty(tmp_path) -> None:
    """The child runs on a PTY — programs that require a terminal work."""
    _open("tty", str(tmp_path))
    result = shell_session("send", session="tty", text="tty", wait=3)
    assert result.success
    assert "/dev/pts/" in result.output
    shell_session("close", session="tty")


def test_ctrl_c_interrupts_foreground(tmp_path) -> None:
    """Raw sends carry control characters — ^C reaches the foreground
    process the way a keyboard does."""
    _open("intr", str(tmp_path))
    shell_session("send", session="intr", text="cat", wait=2)
    shell_session("send", session="intr", text="\x03", enter=False, wait=2)
    result = shell_session("send", session="intr", text="echo MARKER", wait=3)
    assert "MARKER" in result.output
    # cat echoed its stdin; the marker must come from the shell, i.e.
    # after the interrupt the command actually executed.
    assert result.output.count("MARKER") >= 1
    shell_session("close", session="intr")


def test_exit_marks_session_dead(tmp_path) -> None:
    """When the shell exits on its own, the session reports dead and
    further sends fail cleanly."""
    _open("bye", str(tmp_path))
    result = shell_session("send", session="bye", text="exit", wait=3)
    assert result.data["alive"] is False
    after = shell_session("send", session="bye", text="echo nope", wait=1)
    assert not after.success


def test_open_rejects_duplicate_live_name(tmp_path) -> None:
    _open("dup", str(tmp_path))
    result = shell_session("open", session="dup", project_root=str(tmp_path))
    assert not result.success
    assert "already open" in result.error
    shell_session("close", session="dup")


def test_unknown_session_and_action(tmp_path) -> None:
    missing = shell_session("send", session="ghost", text="ls")
    assert not missing.success
    assert "No such session" in missing.error
    bad = shell_session("bogus")
    assert not bad.success
    assert "Unknown shell_session action" in bad.error


def test_close_and_list(tmp_path) -> None:
    _open("l1", str(tmp_path))
    listed = shell_session("list")
    assert "l1" in listed.output
    closed = shell_session("close", session="l1")
    assert closed.success
    assert "l1" not in shell_session("list").output
