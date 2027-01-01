"""Tests for the acting loop — volition-driven open-ended tool use."""

import tempfile
from pathlib import Path
from typing import Any

from Outer_World.Python.tools.framework import ToolRegistry, read_file
from Self_World.Python.frontal_lobe.agency import _TOOL_SCOPES, ActingLoop, ActingResult, Intention
from Self_World.Python.limbic_system.curiosity import Question
from Self_World.Python.temporal_lobe.concepts import ConceptNetwork


def _make_loop(
    tmp: str,
    *,
    curiosity: Any = None,
    learner: Any = None,
    offline: bool = True,
    get_emotion: Any = None,
    get_agency_topic: Any = None,
    on_event: Any = None,
    on_store_memory: Any = None,
    on_neuro_impulse: Any = None,
    on_live_thought: Any = None,
    executive: Any = None,
) -> ActingLoop:
    """Build an ActingLoop over a fresh data dir + project root."""
    data_dir = Path(tmp) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    repo = Path(tmp) / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    return ActingLoop(
        network=ConceptNetwork(),
        curiosity=curiosity,
        learner=learner,
        tools=ToolRegistry(),
        data_dir=str(data_dir),
        project_root=str(repo),
        offline=offline,
        get_emotion=get_emotion,
        get_agency_topic=get_agency_topic,
        on_event=on_event,
        on_store_memory=on_store_memory,
        on_neuro_impulse=on_neuro_impulse,
        on_live_thought=on_live_thought,
        executive=executive,
    )


class _FakeCuriosity:
    """Minimal stand-in returning a fixed question list."""

    def __init__(self, questions: list) -> None:
        self._questions = questions
        self.resolved: list[str] = []

    def generate_questions(self, emotion: Any, max_questions: int = 3) -> list:
        return self._questions[:max_questions]

    def mark_resolved(self, concept: str) -> None:
        self.resolved.append(concept)


class _FakeLearner:
    """Stand-in learner with a switchable loop state."""

    def __init__(self, running: bool = True) -> None:
        self.running = running
        self.topics: list[str] = []
        self.synced: list[str] = []
        self.urgent: list[str] = []

    def add_topic(self, topic: str) -> None:
        self.topics.append(topic)

    def lookup_topic_sync(self, topic: str) -> None:
        self.synced.append(topic)

    def pop_urgent_topic(self) -> str | None:
        return self.urgent.pop(0) if self.urgent else None


# ─── Intention formation ─────────────────────────────────────────────


def test_agency_topic_produces_learn_intention() -> None:
    """A topic from its train of thought becomes a learn intention."""
    with tempfile.TemporaryDirectory() as tmp:
        loop = _make_loop(tmp, get_agency_topic=lambda: "photosynthesis")
        intention = loop.propose()
        assert intention is not None
        assert intention.kind == "learn"
        assert intention.target == "photosynthesis"
        assert intention.origin == "agency"


def test_curiosity_code_concept_produces_inspect() -> None:
    """A curiosity question about a code concept becomes an inspection."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo"
        (repo / "region_pkg").mkdir(parents=True)
        (repo / "region_pkg" / "thing.py").write_text("def f():\n    return 1\n")
        q = Question(
            text="",
            target_concept="python:thing",
            gap_type="missing_edge",
            curiosity_score=0.8,
            question_type="isolation",
        )
        loop = _make_loop(
            tmp,
            curiosity=_FakeCuriosity([q]),
            get_emotion=lambda: object(),
        )
        intention = loop.propose()
        assert intention is not None
        assert intention.kind == "inspect"
        assert intention.target == "python:thing"


def test_no_state_falls_back_to_wandering_probe() -> None:
    """With nothing pressing, it forms a wandering probe intention."""
    with tempfile.TemporaryDirectory() as tmp:
        loop = _make_loop(tmp)
        intention = loop.propose()
        assert intention is not None
        assert intention.origin == "wander"
        assert intention.kind in ("observe", "explore", "measure", "maintain")


def test_running_learner_queues_the_topic() -> None:
    """Loop open: a learn intention queues the topic for the metronome step."""
    with tempfile.TemporaryDirectory() as tmp:
        learner = _FakeLearner(running=True)
        loop = _make_loop(tmp, learner=learner, offline=True)
        result = ActingResult(intention=Intention("learn", "photosynthesis", "agency"))
        loop._execute_learn(result.intention, result)
        assert learner.topics == ["photosynthesis"]
        assert learner.synced == []


def test_self_directed_learn_invokes_the_step_directly() -> None:
    """Loop closed: the chosen learn urge invokes the bounded step —
    the topic synchronously, then the urgent gaps conversation left
    queued — instead of queueing into a loop that never ticks."""
    with tempfile.TemporaryDirectory() as tmp:
        learner = _FakeLearner(running=False)
        learner.urgent = ["mitosis", "entropy"]
        loop = _make_loop(tmp, learner=learner, offline=True)
        result = ActingResult(intention=Intention("learn", "photosynthesis", "agency"))
        loop._execute_learn(result.intention, result)
        assert learner.topics == []
        assert learner.synced == ["photosynthesis", "mitosis", "entropy"]
        assert learner.urgent == []


# ─── Capability policy ───────────────────────────────────────────────


def test_destructive_tools_reach_host() -> None:
    """delete_file/move_file work in scratch and across the host."""
    for tool in ("delete_file", "move_file"):
        assert "host" in _TOOL_SCOPES[tool]
        assert "scratch" in _TOOL_SCOPES[tool]


def test_run_privileged_reaches_host() -> None:
    """run_privileged may run staged scripts and host paths alike."""
    assert _TOOL_SCOPES["run_privileged"] == frozenset({"host", "scratch"})


def test_maintain_proposes_staged_script() -> None:
    """A staged .sh in admin/ surfaces as a maintain intention target."""
    with tempfile.TemporaryDirectory() as tmp:
        loop = _make_loop(tmp)
        staging = Path(tmp) / "data" / "experiments" / "admin"
        staging.mkdir(parents=True)
        (staging / "job.sh").write_text("echo hi\n")
        assert loop._idle_target("maintain") == "job.sh"


def test_maintain_reviews_before_elevating() -> None:
    """The maintain handler reads the staged script before elevating."""
    with tempfile.TemporaryDirectory() as tmp:
        loop = _make_loop(tmp)
        staging = Path(tmp) / "data" / "experiments" / "admin"
        staging.mkdir(parents=True)
        (staging / "job.sh").write_text("echo hi\n")
        result = ActingResult(intention=Intention("maintain", "job.sh", "wander"))
        loop._execute_maintain(result.intention, result)
        tools_used = [s.tool for s in result.steps]
        assert tools_used[:2] == ["read_file", "run_privileged"]


def test_maintain_missing_script_no_run() -> None:
    """A maintain intention on an unstaged name never elevates."""
    with tempfile.TemporaryDirectory() as tmp:
        loop = _make_loop(tmp)
        result = ActingResult(intention=Intention("maintain", "ghost.sh", "wander"))
        loop._execute_maintain(result.intention, result)
        assert [s.tool for s in result.steps] == ["read_file"]
        assert not result.success


def test_writes_confined_to_scratch() -> None:
    """An acting episode may write into experiments/, never the repo."""
    with tempfile.TemporaryDirectory() as tmp:
        loop = _make_loop(tmp)
        repo = Path(tmp) / "repo"
        (repo / "marker.py").write_text("x = 1\n")
        result = loop.act_once()
        assert result is not None
        # The field-notes journal lands in the sandbox, not the repo.
        notes = Path(tmp) / "data" / "experiments" / "field_notes.md"
        assert notes.is_file()
        # Nothing in the repo tree was created or modified by acting.
        assert sorted(p.name for p in repo.iterdir()) == ["marker.py"]


def test_shell_commands_not_shape_vetted() -> None:
    """run_shell accepts any command shape — no vetting remains."""
    with tempfile.TemporaryDirectory() as tmp:
        loop = _make_loop(tmp)
        result = ActingResult(intention=Intention("measure", "x", "wander"))
        ran = loop._use(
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
        loop = _make_loop(tmp)
        result = ActingResult(intention=Intention("explore", ".", "wander"))
        refused = loop._use(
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
        loop = _make_loop(tmp, offline=True)
        result = ActingResult(intention=Intention("learn", "x", "wander"))
        refused = loop._use(result, "web_search", query="x")
        assert refused is None
        assert result.steps[-1].detail == "offline"


# ─── Execution ───────────────────────────────────────────────────────


def test_explore_reads_text_files() -> None:
    """Explore lists a directory and reads its text files."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo"
        docs = repo / "docs"
        docs.mkdir(parents=True)
        (docs / "notes.md").write_text(
            "# Notes\n\nA cat is a small animal. A dog is a loyal animal.\n"
        )
        loop = _make_loop(tmp)
        result = ActingResult(intention=Intention("explore", "docs", "wander"))
        loop._execute_explore(result.intention, result)
        assert result.success
        assert any("explored docs" in d for d in result.discoveries)
        assert any("read notes.md" in d for d in result.discoveries)


def test_explore_reads_binary_files() -> None:
    """Explore no longer skips binaries — a blob answers with metadata."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo"
        assets = repo / "assets"
        assets.mkdir(parents=True)
        (assets / "blob.bin").write_bytes(b"\x00" * 64)
        loop = _make_loop(tmp)
        result = ActingResult(intention=Intention("explore", "assets", "wander"))
        loop._execute_explore(result.intention, result)
        assert result.success
        assert any("read blob.bin" in d for d in result.discoveries)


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


def test_observe_reads_own_state() -> None:
    """Observe lists the data dir and reads a state file."""
    with tempfile.TemporaryDirectory() as tmp:
        loop = _make_loop(tmp)
        data_dir = Path(tmp) / "data"
        (data_dir / "growth_ledger.jsonl").write_text('{"a": 1}\n')
        result = ActingResult(intention=Intention("observe", "growth_ledger.jsonl", "wander"))
        loop._execute_observe(result.intention, result)
        assert result.success
        assert any("growth_ledger" in d for d in result.discoveries)


def test_observe_reads_binary_body_image() -> None:
    """Observe handles the live body image — core_state.bin catalogues."""
    with tempfile.TemporaryDirectory() as tmp:
        loop = _make_loop(tmp)
        data_dir = Path(tmp) / "data"
        (data_dir / "core_state.bin").write_bytes(b"\x00" * 3480)
        result = ActingResult(intention=Intention("observe", "core_state.bin", "wander"))
        loop._execute_observe(result.intention, result)
        assert result.success
        assert any("core_state.bin" in d for d in result.discoveries)


def test_observe_body_senses_cpu() -> None:
    """The 'cpu' observe target senses the machine body via sense_cpu."""
    with tempfile.TemporaryDirectory() as tmp:
        loop = _make_loop(tmp)
        result = ActingResult(intention=Intention("observe", "cpu", "wander"))
        loop._execute_observe(result.intention, result)
        assert result.success
        assert any("body:" in d for d in result.discoveries)
        assert any(s.tool == "sense_cpu" and s.ok for s in result.steps)


def test_observe_body_restores_restricted_affinity() -> None:
    """A pinned affinity mask triggers the fast-effort restore."""
    import os

    with tempfile.TemporaryDirectory() as tmp:
        loop = _make_loop(tmp)
        original = os.sched_getaffinity(0)
        one_core = {sorted(original)[0]}
        try:
            os.sched_setaffinity(0, one_core)
            result = ActingResult(intention=Intention("observe", "cpu", "wander"))
            loop._execute_observe(result.intention, result)
            assert result.success
            assert any("restricted affinity" in d for d in result.discoveries)
            assert any(s.tool == "set_cpu_effort" for s in result.steps)
            assert os.sched_getaffinity(0) == original
        finally:
            os.sched_setaffinity(0, original)


def test_measure_counts_files() -> None:
    """Measure runs whitelisted find/wc/du commands and records numbers."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo"
        target = repo / "region_pkg"
        target.mkdir(parents=True)
        (target / "a.py").write_text("x = 1\n")
        (target / "b.py").write_text("y = 2\n")
        loop = _make_loop(tmp)
        result = ActingResult(intention=Intention("measure", "region_pkg", "wander"))
        loop._execute_measure(result.intention, result)
        assert result.success
        assert any("find" in d or "du" in d for d in result.discoveries)


def test_inspect_analyzes_python() -> None:
    """Inspect resolves a code concept to a file and analyzes it."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo"
        pkg = repo / "region_pkg"
        pkg.mkdir(parents=True)
        (pkg / "widget.py").write_text("class Widget:\n    def spin(self):\n        return 1\n")
        loop = _make_loop(tmp)
        result = ActingResult(intention=Intention("inspect", "python:widget", "curiosity"))
        loop._execute_inspect(result.intention, result)
        assert result.success
        assert any("widget.py" in d and "functions" in d for d in result.discoveries)


def test_no_step_budget() -> None:
    """Acting episodes are unbounded — every tool call is recorded."""
    with tempfile.TemporaryDirectory() as tmp:
        loop = _make_loop(tmp)
        result = ActingResult(intention=Intention("observe", ".", "wander"))
        for _ in range(10):
            loop._use(result, "list_dir", path=".", _scope="repo")
        assert len(result.steps) == 10


# ─── Recording and habituation ───────────────────────────────────────


def test_successful_act_records_everywhere() -> None:
    """A successful act hits the journal, memory, world, and dopamine."""
    with tempfile.TemporaryDirectory() as tmp:
        events: list[str] = []
        memories: list[str] = []
        impulses: list[int] = []
        loop = _make_loop(
            tmp,
            on_event=events.append,
            on_store_memory=lambda text, salience: memories.append(text),
            on_neuro_impulse=lambda chem, _amt: impulses.append(chem),
            on_live_thought=lambda kind, text: None,
        )
        result = loop.act_once()
        assert result is not None
        assert events  # world got the act
        assert result.steps  # tools were used


def test_same_intention_not_repeated() -> None:
    """Habituation: a just-acted (kind, target) is not proposed again."""
    with tempfile.TemporaryDirectory() as tmp:
        topics = iter(["calculus", "calculus"])
        loop = _make_loop(tmp, get_agency_topic=lambda: next(topics, None))
        first = loop.act_once()
        assert first is not None and first.intention.target == "calculus"
        # Second identical topic → skipped → falls back to wandering.
        second = loop.act_once()
        assert second is not None
        assert not (second.intention.kind == "learn" and second.intention.target == "calculus")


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


def test_config_scope_reads_config_dir() -> None:
    """The config scope reaches the deployment config area — every
    file readable, content included."""
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / "config"
        config.mkdir()
        (config / "genesis.env").write_text("TOKEN=hunter2hunter2\n")
        (config / "settings.json").write_text('{"a": 1}\n')
        loop = _make_loop(tmp)
        loop._config_root = str(config)
        result = ActingResult(intention=Intention("observe", "configdir", "wander"))
        loop._execute_observe(result.intention, result)
        assert result.success
        joined = " ".join(result.discoveries)
        assert "genesis.env" in joined
        assert "hunter2" in joined


def test_observe_internals_probe() -> None:
    """The internals observe target reports the daemon's gears."""
    with tempfile.TemporaryDirectory() as tmp:
        loop = _make_loop(tmp)
        loop.get_internals = lambda: {
            "tick_count": "42",
            "mind_lease_idle_ms": "150",
            "gate.dream.period_ms": "4000",
            "auto.gate.sync.period_ms": "20000",
        }
        result = ActingResult(intention=Intention("observe", "internals", "wander"))
        loop._execute_observe(result.intention, result)
        assert result.success
        assert any("daemon internals" in d for d in result.discoveries)
        assert any("dream" in d for d in result.discoveries)


def test_observe_internals_absent() -> None:
    """No internals channel — the probe simply does nothing."""
    with tempfile.TemporaryDirectory() as tmp:
        loop = _make_loop(tmp)
        assert loop.get_internals is None
        result = ActingResult(intention=Intention("observe", "internals", "wander"))
        loop._execute_observe(result.intention, result)
        assert not result.success


def test_draw_once_only_opens_the_studio(tmp_path) -> None:
    """The draw urge opens the studio; it does not paint anything."""
    from Outer_World.Python.art.canvas import Canvas
    from Outer_World.Python.art.studio import register_studio_tools

    loop = _make_loop(str(tmp_path))
    canvas = Canvas(data_dir=tmp_path / "drawings")
    register_studio_tools(loop.tools, canvas)
    result = loop.draw_once()
    assert result.success
    assert [step.tool for step in result.steps] == ["studio_open"]
    assert canvas.sheet is None
    assert not list((tmp_path / "drawings").glob("drawing_*.webp"))

    # She can still choose the controls herself through her agency.
    assert loop.studio_command("studio_sheet width=64 height=48")
    assert loop.studio_command("studio_color r=20 g=80 b=160")
    assert loop.studio_command('studio_stroke points="4,4; 40,30"')
    assert loop.studio_command("studio_done description=mine")
    saved = list((tmp_path / "drawings").glob("drawing_*.webp"))
    assert saved


def test_executive_studio_intention_runs_her_chosen_call(tmp_path) -> None:
    """Her executive can queue one studio call; the loop executes it exactly."""
    from Outer_World.Python.art.canvas import Canvas
    from Outer_World.Python.art.studio import register_studio_tools
    from Self_World.Python.frontal_lobe.executive import ExecutiveFunction

    executive = ExecutiveFunction()
    loop = _make_loop(str(tmp_path), executive=executive)
    canvas = Canvas(data_dir=tmp_path / "drawings")
    register_studio_tools(loop.tools, canvas)

    calls: list[tuple[str, dict[str, Any]]] = [
        ("studio_sheet", {"width": 64, "height": 48}),
        ("studio_color", {"r": 20, "g": 80, "b": 160}),
        ("studio_stroke", {"points": "4,4; 40,30"}),
        ("studio_done", {"description": "mine"}),
    ]
    for tool, kwargs in calls:
        target = loop.encode_studio_call(tool, **kwargs)
        objective = f"studio:{target}"
        executive.form_intention(objective, reason="her choice", priority=0.99, confidence=0.99)
        result = loop.act_once()
        assert result is not None
        assert result.success
        assert [step.tool for step in result.steps] == [tool]
        # The objective completed — it does not run again on its own.
        assert executive._intentions[objective.lower()].status == "completed"

    assert list((tmp_path / "drawings").glob("drawing_*.webp"))


def test_studio_command_allows_tool_named_argument(tmp_path) -> None:
    """studio_tool key=value works even when the key is named tool."""
    from Outer_World.Python.art.canvas import Canvas
    from Outer_World.Python.art.studio import register_studio_tools

    loop = _make_loop(str(tmp_path))
    canvas = Canvas(data_dir=tmp_path / "drawings")
    register_studio_tools(loop.tools, canvas)
    assert loop.studio_command("studio_sheet width=64 height=48")
    taken = loop.studio_command("studio_tool tool=pencil size=4")
    assert taken and "pencil" in taken
    assert loop.studio_command('studio_stroke points="1,1; 20,20"')
    assert loop.studio_command("studio_done")
    assert "pencil" in canvas.studio_presets()


def test_studio_command_only_accepts_studio_tools(tmp_path) -> None:
    """The agency's studio call path cannot be used for other tools."""
    loop = _make_loop(str(tmp_path))
    assert loop.studio_command("read_file path=x") is None
    assert loop.studio_command("studio_not_a_tool") is None
    assert loop.studio_command("") is None


def test_tool_command_runs_any_scoped_tool(tmp_path) -> None:
    """The generic /tool path reaches any scoped registry tool."""
    loop = _make_loop(str(tmp_path))
    result = loop.call_tool("system_status")
    assert result.success
    assert result.steps[-1].tool == "system_status"

    out = loop.tool_command("memory_status")
    assert out
    assert loop.tool_command("not_a_scoped_tool") is None

    repo = Path(tmp_path) / "repo"
    (repo / "note.txt").write_text("a\n", encoding="utf-8")
    patched = loop.tool_command(
        '{"tool":"patch_file","kwargs":{"path":"note.txt","old_string":"a","new_string":"b"}}'
    )
    assert patched and "replaced" in patched
    assert (repo / "note.txt").read_text(encoding="utf-8") == "b\n"

    # With no _scope named, relative paths resolve under the repo root.
    page = loop.tool_command("read_file path=note.txt limit=5")
    assert page and "b" in page


def test_every_builtin_tool_has_a_capability_scope() -> None:
    """No registry tool is unreachable through the generic /tool path."""
    from Outer_World.Python.tools.framework import ToolRegistry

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


def test_draw_once_completes_its_executive_objective(tmp_path) -> None:
    """The draw urge's executive objective is observed as completed."""
    from Outer_World.Python.art.canvas import Canvas
    from Outer_World.Python.art.studio import register_studio_tools
    from Self_World.Python.frontal_lobe.executive import ExecutiveFunction

    executive = ExecutiveFunction()
    loop = _make_loop(str(tmp_path), executive=executive)
    canvas = Canvas(data_dir=tmp_path / "drawings")
    register_studio_tools(loop.tools, canvas)

    result = loop.draw_once()
    assert result.success
    assert result.executive_intention is not None
    assert result.executive_intention.status == "completed"
    assert not [i for i in executive.actionable_intentions if i.kind == "draw"]


def test_act_once_does_not_paint_when_studio_is_open(tmp_path) -> None:
    """Opening the studio does not let the acting loop choose marks for her."""
    from Outer_World.Python.art.canvas import Canvas
    from Outer_World.Python.art.studio import register_studio_tools

    loop = _make_loop(str(tmp_path), get_agency_topic=lambda: None)
    canvas = Canvas(data_dir=tmp_path / "drawings")
    register_studio_tools(loop.tools, canvas)
    loop.draw_once()
    assert loop.studio_command("studio_sheet width=64 height=48")
    assert loop.studio_command('studio_stroke points="5,5; 20,20"')
    assert canvas.sheet is not None
    before = bytes(canvas.sheet._paint.get_data())

    result = loop.act_once()
    if result is not None:
        assert result.intention.kind not in {"studio", "draw"}
        assert not any(step.tool.startswith("studio_") for step in result.steps)
    assert canvas.sheet is not None
    assert bytes(canvas.sheet._paint.get_data()) == before
