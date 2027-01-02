"""Tests for her deliberate hand — the explicit /tool and /studio calls.

The autonomous acting loop is gone; what remains is the effector
surface: every call here is one she issued herself, scope-checked
and journaled. Autonomous urges each drive their own fixed act.
"""

import tempfile
from pathlib import Path
from typing import Any

from Outer_World.Python.tools.framework import ToolRegistry, read_file
from Self_World.Python.frontal_lobe.agency import ActingResult, Agency, Intention


def _make_agency(
    tmp: str,
    *,
    offline: bool = True,
    is_offline: Any = None,
    on_event: Any = None,
    on_store_memory: Any = None,
    on_neuro_impulse: Any = None,
    on_live_thought: Any = None,
    tools: Any = None,
) -> Agency:
    """Build an Agency over a fresh data dir + project root."""
    data_dir = Path(tmp) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    repo = Path(tmp) / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    return Agency(
        tools=tools if tools is not None else ToolRegistry(),
        data_dir=str(data_dir),
        project_root=str(repo),
        offline=offline,
        is_offline=is_offline,
        on_event=on_event,
        on_store_memory=on_store_memory,
        on_neuro_impulse=on_neuro_impulse,
        on_live_thought=on_live_thought,
    )


# ─── Capability policy ───────────────────────────────────────────────


def test_destructive_tools_reach_host() -> None:
    """delete_file/move_file work in scratch and across the host."""
    from Self_World.Python.frontal_lobe.agency import _TOOL_SCOPES

    for tool in ("delete_file", "move_file"):
        assert "host" in _TOOL_SCOPES[tool]
        assert "scratch" in _TOOL_SCOPES[tool]


def test_run_privileged_reaches_host() -> None:
    """run_privileged may run staged scripts and host paths alike."""
    from Self_World.Python.frontal_lobe.agency import _TOOL_SCOPES

    assert _TOOL_SCOPES["run_privileged"] == frozenset({"host", "scratch"})


def test_shell_commands_not_shape_vetted() -> None:
    """run_shell accepts any command shape — no vetting remains."""
    with tempfile.TemporaryDirectory() as tmp:
        agency = _make_agency(tmp)
        result = ActingResult(intention=Intention("tool", "x", "her choice"))
        ran = agency._use(
            result,
            "run_shell",
            command="cat /etc/hostname",
            _scope="scratch",
        )
        assert ran is not None
        assert result.steps[-1].detail != "unvetted command"


def test_bad_scope_refused() -> None:
    """A tool invoked outside its declared scope is refused."""
    with tempfile.TemporaryDirectory() as tmp:
        agency = _make_agency(tmp)
        result = ActingResult(intention=Intention("tool", "x", "her choice"))
        refused = agency._use(
            result,
            "write_file",
            path="x.txt",
            content="x",
            _scope="repo",
        )
        assert refused is None
        assert "bad scope" in result.steps[-1].detail


def test_offline_skips_net_tools() -> None:
    """Net-scoped tools are refused when the mind is offline."""
    with tempfile.TemporaryDirectory() as tmp:
        agency = _make_agency(tmp, offline=True)
        result = ActingResult(intention=Intention("tool", "x", "her choice"))
        refused = agency._use(result, "web_search", query="x")
        assert refused is None
        assert result.steps[-1].detail == "offline"


def test_offline_probe_is_live() -> None:
    """A session that starts online still goes quiet once the net is gone."""
    with tempfile.TemporaryDirectory() as tmp:
        agency = _make_agency(tmp, offline=False, is_offline=lambda: True)
        result = ActingResult(intention=Intention("tool", "x", "her choice"))
        refused = agency._use(result, "web_search", query="x")
        assert refused is None
        assert result.steps[-1].detail == "offline"


def test_no_step_budget() -> None:
    """Every tool call is recorded — there is no step cap."""
    with tempfile.TemporaryDirectory() as tmp:
        agency = _make_agency(tmp)
        result = ActingResult(intention=Intention("tool", "x", "her choice"))
        for _ in range(10):
            agency._use(result, "list_dir", path=".", _scope="repo")
        assert len(result.steps) == 10


# ─── Explicit calls ──────────────────────────────────────────────────


def test_tool_command_runs_any_scoped_tool(tmp_path) -> None:
    """The generic /tool path reaches any scoped registry tool."""
    agency = _make_agency(str(tmp_path))
    result = agency.call_tool("system_status")
    assert result.success
    assert result.steps[-1].tool == "system_status"

    out = agency.tool_command("memory_status")
    assert out
    assert agency.tool_command("not_a_scoped_tool") is None

    repo = Path(tmp_path) / "repo"
    (repo / "note.txt").write_text("a\n", encoding="utf-8")
    patched = agency.tool_command(
        '{"tool":"patch_file","kwargs":{"path":"note.txt","old_string":"a","new_string":"b"}}'
    )
    assert patched and "replaced" in patched
    assert (repo / "note.txt").read_text(encoding="utf-8") == "b\n"

    # With no _scope named, relative paths resolve under the repo root.
    page = agency.tool_command("read_file path=note.txt limit=5")
    assert page and "b" in page


def test_every_builtin_tool_has_a_capability_scope() -> None:
    """No registry tool is unreachable through the generic /tool path."""
    from Self_World.Python.frontal_lobe.agency import _TOOL_SCOPES

    builtin = {t.name for t in ToolRegistry()._tools.values()}
    assert not builtin - set(_TOOL_SCOPES)
    # Runtime-registered families are scoped too.
    for name in (
        "desktop_status",
        "desktop_pointer",
        "desktop_type",
        "desktop_key",
        "arcade_play",
        "studio_done",
    ):
        assert name in _TOOL_SCOPES


def test_writes_journal_to_scratch_not_repo() -> None:
    """A deliberate call leaves its field note in the sandbox, not the repo."""
    with tempfile.TemporaryDirectory() as tmp:
        agency = _make_agency(tmp)
        repo = Path(tmp) / "repo"
        (repo / "marker.py").write_text("x = 1\n")
        result = agency.call_tool("system_status")
        assert result.success
        notes = Path(tmp) / "data" / "experiments" / "field_notes.md"
        assert notes.is_file()
        assert sorted(p.name for p in repo.iterdir()) == ["marker.py"]


def test_successful_call_records_everywhere() -> None:
    """A successful deliberate call hits the journal, memory, world, dopamine."""
    with tempfile.TemporaryDirectory() as tmp:
        events: list[str] = []
        memories: list[str] = []
        impulses: list[int] = []
        agency = _make_agency(
            tmp,
            on_event=events.append,
            on_store_memory=lambda text, salience: memories.append(text),
            on_neuro_impulse=lambda chem, _amt: impulses.append(chem),
        )
        result = agency.call_tool("system_status")
        assert result.success
        assert events  # world got the act
        assert memories
        assert impulses


# ─── Studio ──────────────────────────────────────────────────────────


def test_draw_once_only_opens_the_studio(tmp_path) -> None:
    """The draw urge opens the studio; it does not paint anything."""
    from Outer_World.Python.art.canvas import Canvas
    from Outer_World.Python.art.studio import register_studio_tools

    agency = _make_agency(str(tmp_path))
    canvas = Canvas(data_dir=tmp_path / "drawings")
    register_studio_tools(agency.tools, canvas)
    result = agency.draw_once()
    assert result.success
    assert [step.tool for step in result.steps] == ["studio_open"]
    assert canvas.sheet is None
    assert not list((tmp_path / "drawings").glob("drawing_*.webp"))

    # She can still choose the controls herself through her agency.
    assert agency.studio_command("studio_sheet width=64 height=48")
    assert agency.studio_command("studio_color r=20 g=80 b=160")
    assert agency.studio_command('studio_stroke points="4,4; 40,30"')
    assert agency.studio_command("studio_done description=mine")
    saved = list((tmp_path / "drawings").glob("drawing_*.webp"))
    assert saved


def test_studio_command_allows_tool_named_argument(tmp_path) -> None:
    """studio_tool key=value works even when the key is named tool."""
    from Outer_World.Python.art.canvas import Canvas
    from Outer_World.Python.art.studio import register_studio_tools

    agency = _make_agency(str(tmp_path))
    canvas = Canvas(data_dir=tmp_path / "drawings")
    register_studio_tools(agency.tools, canvas)
    assert agency.studio_command("studio_sheet width=64 height=48")
    taken = agency.studio_command("studio_tool tool=pencil size=4")
    assert taken and "pencil" in taken
    assert agency.studio_command('studio_stroke points="1,1; 20,20"')
    assert agency.studio_command("studio_done")
    assert "pencil" in canvas.studio_presets()


def test_studio_command_only_accepts_studio_tools(tmp_path) -> None:
    """The studio call path cannot be used for other tools."""
    agency = _make_agency(str(tmp_path))
    assert agency.studio_command("read_file path=x") is None
    assert agency.studio_command("studio_not_a_tool") is None
    assert agency.studio_command("") is None


# ─── read_file tool behavior (framework-level) ───────────────────────


def test_read_file_binary_returns_metadata() -> None:
    """The read_file tool describes binaries instead of failing on them."""
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "model.onnx").write_bytes(b"\x08\x01\x00" + b"\x00" * 32)
        res = read_file("model.onnx", project_root=tmp)
        assert res.success
        assert res.data["binary"]
        assert res.data["size"] == 35
        assert res.data["format"] == "onnx"
        assert res.data["sha256"]
        assert "binary file" in res.output


def test_read_file_reads_credentials() -> None:
    """Credential-class files answer with content like any file."""
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / ".env").write_text("TOKEN=hunter2\n")
        (Path(tmp) / "vault.key").write_text("deadbeef" * 8)
        for name in (".env", "vault.key"):
            res = read_file(name, project_root=tmp)
            assert res.success
            assert "sealed" not in res.data
        assert "hunter2" in read_file(".env", project_root=tmp).output
        assert "deadbeef" in read_file("vault.key", project_root=tmp).output


def test_read_file_returns_secret_content() -> None:
    """Content behind an innocent filename is returned as-is."""
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "notes.txt").write_text('todo: rotate\npassword = "sup3rsecret"\n')
        res = read_file("notes.txt", project_root=tmp)
        assert res.success
        assert "sealed" not in res.data
        assert "sup3rsecret" in res.output


def test_read_file_decodes_utf16() -> None:
    """UTF-16 files read as text through the tool path too."""
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "wide.txt").write_bytes("wide text here\n".encode("utf-16"))
        res = read_file("wide.txt", project_root=tmp)
        assert res.success
        assert "wide text" in res.output


# ─── Self-invocation wiring (unchanged) ──────────────────────────────


def test_self_invoke_tool_passes_her_call_to_agency() -> None:
    """The self-invoked /tool command forwards her arguments unchanged."""
    from typing import ClassVar

    from Self_World.Python.basal_ganglia.volition import VolitionMixin

    class _Stub(VolitionMixin):
        _SELF_COMMANDS: ClassVar[dict[str, str]] = {"/tool": "tool_call"}

        def __init__(self) -> None:
            self.args: list[str] = []

        def tool_call(self, args: str = "") -> str | None:
            self.args.append(args)
            return "vitals"

    stub = _Stub()
    assert stub.self_invoke("/tool", "system_status") == "vitals"
    assert stub.args == ["system_status"]
    assert "/tool" in stub.self_invokeable_commands()


def test_live_tool_command_routes_through_self_invoke() -> None:
    """The live /tool CLI command issues her call through self_invoke."""
    import Self_World.Python.genesis_cli as genesis_cli

    class _Stub:
        is_sleeping = False
        is_meditating = False

        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def self_invoke(self, command: str, args: str = "") -> str | None:
            self.calls.append((command, args))
            return "host: Genesis" if args else None

    mind: Any = _Stub()
    assert genesis_cli._COMMAND_HANDLERS["/tool"] is genesis_cli._cmd_tool
    assert "host: Genesis" in genesis_cli._cmd_tool(mind, "system_status")
    assert mind.calls == [("/tool", "system_status")]
    assert "No tool call ran" in genesis_cli._cmd_tool(mind, "")


def test_self_invoke_studio_passes_her_call_to_agency() -> None:
    """The self-invoked /studio command forwards her arguments unchanged."""
    from typing import ClassVar

    from Self_World.Python.basal_ganglia.volition import VolitionMixin

    class _Stub(VolitionMixin):
        _SELF_COMMANDS: ClassVar[dict[str, str]] = {"/studio": "studio_call"}

        def __init__(self) -> None:
            self.args: list[str] = []

        def studio_call(self, args: str = "") -> str | None:
            self.args.append(args)
            return "ran"

    stub = _Stub()
    assert stub.self_invoke("/studio", "studio_sheet width=64 height=48") == "ran"
    assert stub.args == ["studio_sheet width=64 height=48"]
    assert "/studio" in stub.self_invokeable_commands()


def test_live_studio_command_routes_through_self_invoke() -> None:
    """The live /studio CLI command issues her call through self_invoke."""
    import Self_World.Python.genesis_cli as genesis_cli

    class _Stub:
        is_sleeping = False
        is_meditating = False

        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def self_invoke(self, command: str, args: str = "") -> str | None:
            self.calls.append((command, args))
            return "new sheet 64x48" if args else None

    mind: Any = _Stub()
    assert genesis_cli._COMMAND_HANDLERS["/studio"] is genesis_cli._cmd_studio
    assert "new sheet 64x48" in genesis_cli._cmd_studio(mind, "studio_sheet width=64 height=48")
    assert mind.calls == [("/studio", "studio_sheet width=64 height=48")]
    assert "No studio call ran" in genesis_cli._cmd_studio(mind, "")
