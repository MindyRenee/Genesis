"""Tool use — the interface between Genesis's mind and the world.

A tool is a callable capability that Genesis can decide to invoke.
Tools are deliberately narrow, inspectable, and safe. They are the
non-LLM analogue of function calling: the mind forms an intention,
looks at what it can do, and dispatches a concrete action.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import py_compile
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, cast

from Self_World.Python.infrastructure.text import is_blank

# Global, lazy singleton so any subsystem can call a tool whenever it needs one.
# The registry is stateless (pure functions), so a single instance is fine.
_GLOBAL_TOOLS: ToolRegistry | None = None


def get_tools() -> ToolRegistry:
    """Return the shared tool registry."""
    global _GLOBAL_TOOLS
    if _GLOBAL_TOOLS is None:
        _GLOBAL_TOOLS = ToolRegistry()
    return _GLOBAL_TOOLS


@dataclass
class ToolResult:
    """The outcome of a tool invocation."""

    success: bool
    output: str = ""
    error: str = ""
    data: dict[str, Any] = field(default_factory=dict)


class Tool:
    """A single tool Genesis can use."""

    def __init__(self, name: str, description: str, run: Callable[..., ToolResult]) -> None:
        """Store the tool's name, description, and callable."""
        self.name = name
        self.description = description
        self._run = run

    def run(self, **kwargs: Any) -> ToolResult:
        """Invoke the tool's callable with the given keyword arguments."""
        return self._run(**kwargs)


# Tools whose implementations accept a ``should_stop`` predicate and
# can be interrupted mid-run. The registry injects ``stop_check`` into
# these only — every other tool's signature stays untouched.
_CANCELLABLE_TOOLS = frozenset({"run_shell", "run_privileged", "run_pytest", "arcade_play"})


class ToolRegistry:
    """Holds the tools available to Genesis."""

    def __init__(self) -> None:
        """Initialize an empty tool registry and register built-in tools."""
        self._tools: dict[str, Tool] = {}
        self._register_builtins()
        # Optional restraint hook — None in the organism: her tool
        # acts are her own. Detached engines and tests run ungated.
        self.gate: Callable[[str], str | None] | None = None
        # Optional shutdown hook — when set, subprocess tools that
        # accept ``should_stop`` have it injected automatically, so
        # every caller (agency, CLI, experiments) cancels in-flight
        # commands without plumbing the predicate itself. The Mind
        # points this at ``_shutdown_requested`` for its lifetime.
        self.stop_check: Callable[[], bool] | None = None

    def _register_builtins(self) -> None:
        """Register the built-in tools that ship with Genesis."""
        for name, description, fn in _BUILTIN_TOOLS:
            self.register(Tool(name, description, fn))

    def register(self, tool: Tool) -> None:
        """Add a tool to the registry, keyed by its name."""
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        """Return the tool with the given name, or None if not found."""
        return self._tools.get(name)

    def list_tools(self) -> list[dict[str, str]]:
        """Return a list of dicts with each tool's name and description."""
        return [{"name": t.name, "description": t.description} for t in self._tools.values()]

    def run(self, name: str, **kwargs: Any) -> ToolResult:
        """Look up and invoke a named tool, returning an error result if unknown."""
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(success=False, error=f"Unknown tool: {name}")
        if self.gate is not None:
            # Every act is a candidate intention — the gate reads the
            # act's own text ("run_shell rm -rf build") the way it
            # reads a goal's object; restraint is a veto, not advice.
            intent = " ".join([name] + [str(v) for v in kwargs.values() if isinstance(v, str)])
            try:
                restraint = self.gate(intent)
            except Exception:  # noqa: BLE001 — a broken gate must not
                restraint = None  # break the tool path
            if restraint is not None:
                return ToolResult(success=False, error=f"restrained: {restraint}")
        if (
            self.stop_check is not None
            and name in _CANCELLABLE_TOOLS
            and "should_stop" not in kwargs
        ):
            kwargs["should_stop"] = self.stop_check
        return tool.run(**kwargs)


def _safe_path(path: str, project_root: str) -> pathlib.Path:
    """Resolve `path` against `project_root` — the whole filesystem
    is in reach.

    Relative paths resolve under `project_root`; absolute paths and
    `..` traversals resolve to themselves. Nothing is rejected — the
    name is a historical leftover from when this enforced containment.
    """
    root = pathlib.Path(project_root).resolve()
    p = pathlib.Path(path)
    return (root / p).resolve()


def _safe_path_writable(path: str, project_root: str) -> pathlib.Path:
    """Like _safe_path, but works for paths that don't exist yet.

    Resolves the parent directory (following symlinks) and appends the
    filename. Unrestricted — an absolute or escaping path resolves to
    its real location.
    """
    root = pathlib.Path(project_root).resolve()
    p = pathlib.Path(path)
    parent = (root / p.parent).resolve()
    return parent / p.name


def compile_python_file(path: str, project_root: str = ".") -> ToolResult:
    """Compile a Python source file under `project_root` without executing it."""
    safe = _safe_path(path, project_root)
    if safe is None:
        return ToolResult(success=False, error=f"Path is outside project root: {path}")
    if not safe.is_file():
        return ToolResult(success=False, error=f"File not found: {path}")
    try:
        py_compile.compile(str(safe), doraise=True)
        return ToolResult(success=True, output=f"Compiled {path} successfully.")
    except py_compile.PyCompileError as e:
        return ToolResult(success=False, error=str(e))


def analyze_python_file(
    path: str,
    project_root: str = ".",
    symbol: str | None = None,
) -> ToolResult:
    """Structurally analyze a source file without executing it.

    ``.py`` files go through the local AST pass; ``.rs`` files go
    through the daemon's syn parser (``ANALYZE_CODE``) — the body's
    structural sense of Rust, folded into the same summary shape.

    Returns a JSON-safe summary in ``data["analysis"]``: scoped
    symbols, call edges, complexity, imports (Python only — the Rust
    report carries no use-items). When ``symbol`` is given,
    ``data["impact"]`` reports the transitive dependents — the
    change-propagation surface.
    """
    from .code_analysis import (
        analyze_python_source,
        impact_of,
        summarize,
    )

    safe = _safe_path(path, project_root)
    if safe is None:
        return ToolResult(success=False, error=f"Path is outside project root: {path}")
    if not safe.is_file():
        return ToolResult(success=False, error=f"File not found: {path}")
    suffix = safe.suffix.lower()
    if suffix == ".rs":
        return _analyze_rust_source(safe, path, project_root, symbol)
    if suffix != ".py":
        return ToolResult(success=False, error=f"Not a Python or Rust file: {path}")
    try:
        source = safe.read_text(encoding="utf-8")
    except OSError as e:
        return ToolResult(success=False, error=f"Could not read {path}: {e}")
    try:
        analysis = analyze_python_source(source, str(safe))
    except SyntaxError as e:
        return ToolResult(success=False, error=f"Syntax error in {path}: {e}")

    data: dict[str, Any] = {"analysis": summarize(analysis)}
    if symbol:
        data["impact"] = impact_of(analysis, symbol)
    summary = data["analysis"]
    counts = cast("dict[str, Any]", summary.get("symbol_counts", {}))
    output = (
        f"{path}: {summary['lines']} lines, "
        f"{counts.get('function', 0)} functions, "
        f"{counts.get('method', 0)} methods, "
        f"{counts.get('class', 0)} classes, "
        f"{summary['call_edge_count']} call edges, "
        f"max complexity {summary['max_complexity']}"
    )
    if symbol and isinstance(data.get("impact"), dict):
        imp = cast("dict[str, Any]", data["impact"])
        if imp.get("found"):
            output += (
                f" | {imp['symbol']}: {imp['fan_in']} direct dependents, "
                f"{len(imp.get('transitive_dependents', []))} transitive"
            )
        else:
            output += f" | symbol not found: {symbol}"
    return ToolResult(success=True, output=output, data=data)


def _analyze_rust_source(
    safe: pathlib.Path,
    path: str,
    project_root: str,
    symbol: str | None,
) -> ToolResult:
    """Analyze a Rust file through the daemon's syn parser.

    The daemon is her body — its ``analyze_code`` is a real AST read
    (semantic units, calls, impl pairs, complexity). An absent or
    predating daemon is an honest error, never a fabricated reading.
    """
    from .code_analysis import analysis_from_daemon_report, impact_of, summarize

    try:
        source = safe.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        return ToolResult(success=False, error=f"Could not read {path}: {e}")
    try:
        from Self_World.Python.genesis_client.client import GenesisClient
        from Self_World.Python.infrastructure.config import default_data_dir
    except Exception as e:  # noqa: BLE001
        return ToolResult(success=False, error=f"genesis_client unavailable: {e}")
    sock = str(default_data_dir() / "genesis.sock")
    try:
        with GenesisClient(sock) as client:
            report = client.analyze_code(str(safe), source)
    except Exception as e:  # noqa: BLE001
        return ToolResult(success=False, error=f"daemon unavailable for Rust analysis: {e}")
    if report is None:
        return ToolResult(
            success=False,
            error="daemon did not answer ANALYZE_CODE — is genesis-daemon running?",
        )
    analysis = analysis_from_daemon_report(report, str(safe))

    data: dict[str, Any] = {"analysis": summarize(analysis)}
    if symbol:
        data["impact"] = impact_of(analysis, symbol)
    summary = data["analysis"]
    counts = cast("dict[str, Any]", summary.get("symbol_counts", {}))
    kinds = ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "no units"
    output = (
        f"{path}: {summary['lines']} lines, {kinds}, "
        f"{summary['call_edge_count']} call edges, "
        f"max complexity {summary['max_complexity']}"
    )
    if symbol and isinstance(data.get("impact"), dict):
        imp = cast("dict[str, Any]", data["impact"])
        if imp.get("found"):
            output += (
                f" | {imp['symbol']}: {imp['fan_in']} direct dependents, "
                f"{len(imp.get('transitive_dependents', []))} transitive"
            )
        else:
            output += f" | symbol not found: {symbol}"
    return ToolResult(success=True, output=output, data=data)


def run_pytest(
    target: str,
    project_root: str = ".",
    should_stop: Callable[[], bool] | None = None,
) -> ToolResult:
    """Run pytest on a file or directory under `project_root`.

    ``should_stop`` is polled while pytest runs — a true answer
    kills the suite immediately (shutdown) rather than holding the
    caller until the timeout.
    """
    safe = _safe_path(target, project_root)
    if safe is None:
        return ToolResult(success=False, error=f"Target is outside project root: {target}")
    root = pathlib.Path(project_root).resolve()
    env = os.environ.copy()
    # The worlds are dotted packages (``Self_World.Python.*`` etc.), so
    # the repo root itself is the import root — check relative to
    # project_root (not CWD) so the tool works regardless of the
    # caller's working directory. A generated project may still use a
    # single python/ tree — accept either.
    world_py = [root / w / "Python" for w in ("Self_World", "Inner_World", "Outer_World")]
    if any(d.is_dir() for d in world_py):
        pythonpath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join([str(root)] + ([pythonpath] if pythonpath else []))
    elif (root / "python").is_dir():
        pythonpath = env.get("PYTHONPATH", "")
        if pythonpath:
            env["PYTHONPATH"] = f"{pythonpath}{os.pathsep}python"
        else:
            env["PYTHONPATH"] = "python"
    else:
        pythonpath = env.get("PYTHONPATH", "")
        if pythonpath:
            env["PYTHONPATH"] = f"{pythonpath}{os.pathsep}{project_root}"
        else:
            env["PYTHONPATH"] = project_root
    try:
        # `sys.executable`, not a bare "python3" from PATH. The
        # interpreter on PATH is frequently a *different* one from the
        # one running Genesis — a system python3 while the mind runs
        # under a venv, or a different minor version. The test suite
        # then runs against an interpreter that may not have pytest or
        # the project's dependencies installed, so `success` reflects
        # the environment rather than the code under test. That is how
        # `create_project` came to report `tests_passed=False` for a
        # generated project whose tests pass when run with the
        # right interpreter.
        rc, out, err, early = _run_cancellable(
            [sys.executable, "-m", "pytest", str(safe), "-q"],
            cwd=project_root,
            env=env,
            # The full tests/python suite takes ~5 minutes (it
            # includes the end-to-end daemon test). A 120s timeout
            # here could never complete on a healthy suite, so every
            # gated change was falsely reverted. 600s gives ~2x
            # headroom over the measured healthy runtime.
            timeout=600,
            should_stop=should_stop,
        )
        if early == "stopped":
            return ToolResult(success=False, error="pytest stopped")
        if early == "timeout":
            return ToolResult(success=False, error="pytest timed out")
        return ToolResult(
            success=rc == 0,
            output=out,
            error=err,
        )
    except FileNotFoundError:
        return ToolResult(success=False, error="python3 or pytest not found")


def concept_lookup(concept: str, network: Any) -> ToolResult:
    """Look up a concept in the knowledge network and summarise it."""
    if network is None:
        return ToolResult(success=False, error="No concept network provided")
    node = network.get_concept(concept)
    if node is None:
        matches = network.search_concepts(concept, limit=1)
        if not matches:
            return ToolResult(success=False, error=f"Concept '{concept}' not found")
        concept = matches[0]
        node = network.get_concept(concept)
    if node is None:
        return ToolResult(success=False, error=f"Concept '{concept}' not found")

    parts: list[str] = []
    definition = node.properties.get("definition", "")
    has_definition = bool(definition) and definition != "NO DEF"
    if has_definition:
        parts.append(f"{concept} is defined as {definition}")

    outgoing = network.get_edges(concept, direction="out")
    for edge in outgoing[:3]:
        relation = edge.relation.value.replace("_", " ")
        parts.append(f"{concept} {relation} {edge.target}")

    if not parts:
        return ToolResult(
            success=True,
            output="",
            data={"concept": concept, "edge_facts": []},
        )
    return ToolResult(
        success=True,
        output=". ".join(parts),
        data={
            "concept": concept,
            "definition": definition if has_definition else "",
            "edges": len(outgoing),
            # Structured (relation, target, weight) triples — lets the
            # question handler compose the answer through the language
            # engine's knowledge path instead of reciting `output`.
            "edge_facts": [
                (edge.relation.value, edge.target, edge.weight) for edge in outgoing[:5]
            ],
        },
    )


_MAN_SOURCE: Any = None


def _man_source() -> Any:
    """Lazily build the man-page source once — its constructor runs
    ``manpath`` to resolve the real search list, so it is cached."""
    global _MAN_SOURCE
    if _MAN_SOURCE is None:
        from Outer_World.Python.tools.source_registry import ManPageSource

        _MAN_SOURCE = ManPageSource()
    return _MAN_SOURCE


def man_page(page: str, section: str | None = None) -> ToolResult:
    """Read a local manual page — the same text ``man <name>`` shows.

    Local documentation only: no network, so it works offline. The
    returned data carries the page title, its ``man:`` URL, the
    NAME-section summary, and the rendered text (capped by the
    source) — enough for her to answer from the manual or read the
    page into her network the way she does when learning.

    Her own manual pages cover her stack: ``genesis-tools(7)`` is the
    editing workflow and tool doctrine, ``genesis(1)`` the trust
    model, and ``genesis-packages(7)`` her package managers (pip, uv,
    apt, cargo) and venv, with references to their official docs.
    """
    result = _man_source().lookup(page, section=section)
    if result is None:
        return ToolResult(success=False, error=f"No man page for '{page}'")
    content = result.content or ""
    return ToolResult(
        success=True,
        output=(result.summary or content[:400]).strip(),
        data={
            "title": result.title,
            "url": result.url,
            "summary": result.summary,
            "content": content,
        },
    )


def read_file(path: str, offset: int = 0, limit: int = 200, project_root: str = ".") -> ToolResult:
    """Read part of a file — no file type refused, nothing sealed.

    Text files return a character window (``offset``/``limit``).
    Binary files return a metadata description — size, sha256, format,
    hex head — so content that cannot be shown as text still registers.
    Any readable file answers with its content, credential-class files
    included: her read scope is the whole filesystem.
    """
    from Outer_World.Python.tools.explorer import _decode_text, _sniff_format

    safe = _safe_path(path, project_root)
    if safe is None:
        return ToolResult(success=False, error=f"Path is outside project root: {path}")
    if not safe.is_file():
        return ToolResult(success=False, error=f"File not found: {path}")

    try:
        size = safe.stat().st_size
        with open(safe, "rb") as fh:
            head = fh.read(8192)
            if _decode_text(head) is None:
                digest = hashlib.sha256(head)
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    digest.update(chunk)
                fmt = _sniff_format(head, safe.suffix.lower())
                return ToolResult(
                    success=True,
                    output=(
                        f"binary file: {safe.name} ({fmt}, {size} bytes, "
                        f"sha256 {digest.hexdigest()[:16]}…) "
                        f"head {head[:64].hex()}"
                    ),
                    data={
                        "binary": True,
                        "size": size,
                        "sha256": digest.hexdigest(),
                        "format": fmt,
                    },
                )
            raw = head + fh.read()
            # Head sniffed as text; the full decode uses the same
            # fallback chain (utf-16, latin-1) and errors="replace"
            # only when the body's tail defeats every encoding.
            text = _decode_text(raw) or raw.decode("utf-8", errors="replace")
    except OSError as e:
        return ToolResult(success=False, error=str(e))

    start = offset
    end = offset + limit if limit > 0 else len(text)
    snippet = text[start:end]
    return ToolResult(
        success=True,
        output=snippet,
        data={"total_chars": len(text)},
    )


# ─── File operation tools (for project creation) ─────────────────────


def write_file(path: str, content: str, project_root: str = ".") -> ToolResult:
    """Write content to a file under `project_root`, creating it if needed.

    Creates parent directories if they don't exist. Overwrites the
    file if it already exists.
    """
    safe = _safe_path_writable(path, project_root)
    if safe is None:
        return ToolResult(success=False, error=f"Path is outside project root: {path}")
    try:
        safe.parent.mkdir(parents=True, exist_ok=True)
        safe.write_text(content, encoding="utf-8")
        return ToolResult(
            success=True,
            output=f"Wrote {len(content)} chars to {path}",
            data={"path": str(safe), "chars": len(content)},
        )
    except OSError as e:
        return ToolResult(success=False, error=str(e))


def make_dir(path: str, project_root: str = ".") -> ToolResult:
    """Create a directory under `project_root`, including parents."""
    safe = _safe_path_writable(path, project_root)
    if safe is None:
        return ToolResult(success=False, error=f"Path is outside project root: {path}")
    try:
        safe.mkdir(parents=True, exist_ok=True)
        return ToolResult(
            success=True,
            output=f"Directory ready: {path}",
            data={"path": str(safe)},
        )
    except OSError as e:
        return ToolResult(success=False, error=str(e))


def list_dir(path: str = ".", project_root: str = ".") -> ToolResult:
    """List the contents of a directory under `project_root`."""
    safe = _safe_path(path, project_root)
    if safe is None:
        return ToolResult(success=False, error=f"Path is outside project root: {path}")
    if not safe.is_dir():
        return ToolResult(success=False, error=f"Not a directory: {path}")
    try:
        entries: list[str] = []
        for child in sorted(safe.iterdir()):
            prefix = "d " if child.is_dir() else "f "
            entries.append(f"{prefix}{child.name}")
        return ToolResult(
            success=True,
            output="\n".join(entries) if entries else "(empty)",
            data={"path": str(safe), "count": len(entries)},
        )
    except OSError as e:
        return ToolResult(success=False, error=str(e))


def delete_file(path: str, project_root: str = ".") -> ToolResult:
    """Delete a file under `project_root`. Refuses to delete directories."""
    safe = _safe_path(path, project_root)
    if safe is None:
        return ToolResult(success=False, error=f"Path is outside project root: {path}")
    if not safe.exists():
        return ToolResult(success=False, error=f"File not found: {path}")
    if safe.is_dir():
        return ToolResult(success=False, error=f"Refusing to delete directory: {path}")
    try:
        safe.unlink()
        return ToolResult(success=True, output=f"Deleted {path}")
    except OSError as e:
        return ToolResult(success=False, error=str(e))


def move_file(src: str, dst: str, project_root: str = ".") -> ToolResult:
    """Move or rename a file within `project_root`."""
    safe_src = _safe_path(src, project_root)
    safe_dst = _safe_path_writable(dst, project_root)
    if safe_src is None:
        return ToolResult(success=False, error=f"Source outside project root: {src}")
    if safe_dst is None:
        return ToolResult(success=False, error=f"Destination outside project root: {dst}")
    if not safe_src.exists():
        return ToolResult(success=False, error=f"Source not found: {src}")
    try:
        safe_dst.parent.mkdir(parents=True, exist_ok=True)
        safe_src.replace(safe_dst)
        return ToolResult(success=True, output=f"Moved {src} to {dst}")
    except OSError as e:
        return ToolResult(success=False, error=str(e))


# ─── Shell tool ───────────────────────────────────────────────────────


# Max timeout for shell commands (seconds). An execution bound, not an
# access gate — long enough for package builds and test suites, short
# enough that a hung command cannot wedge her effector thread forever.
_MAX_SHELL_TIMEOUT = 3600

# How often a cancellable subprocess polls its stop predicate and its
# deadline. Fine enough that shutdown feels immediate, coarse enough
# that the poll itself costs nothing.
_SUBPROCESS_POLL_S = 0.2


def _run_cancellable(
    argv: list[str] | str,
    *,
    shell: bool = False,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    timeout: float,
    should_stop: Callable[[], bool] | None = None,
) -> tuple[int | None, str, str, str | None]:
    """Run a subprocess that teardown can interrupt.

    ``subprocess.run`` cannot be cancelled once started — a 600 s
    pytest or a 3600 s shell command would hold the metronome's
    shutdown join open for the whole deadline. This polls the child
    every ``_SUBPROCESS_POLL_S`` and kills it the moment ``should_stop``
    answers true (or the timeout expires), draining its pipes so no
    output is lost.

    Returns ``(returncode, stdout, stderr, early_exit)`` where
    ``early_exit`` is ``None`` on normal completion, ``"stopped"`` when
    the predicate fired, or ``"timeout"`` when the deadline passed —
    in both early cases the child has been killed and reaped.
    """
    proc = subprocess.Popen(
        argv,
        shell=shell,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + timeout
    while proc.poll() is None:
        # communicate() drains the pipes — a child that writes more
        # than the pipe buffer would otherwise block forever while we
        # sleep-poll. Each TimeoutExpired resumes the read where it
        # left off, so output is never lost.
        try:
            out, err = proc.communicate(timeout=_SUBPROCESS_POLL_S)
            return proc.returncode, out, err, None
        except subprocess.TimeoutExpired:
            pass
        if should_stop is not None and should_stop():
            proc.kill()
            out, err = proc.communicate()
            return None, out, err, "stopped"
        if time.monotonic() >= deadline:
            proc.kill()
            out, err = proc.communicate()
            return None, out, err, "timeout"
    out, err = proc.communicate()
    return proc.returncode, out, err, None


def run_shell(
    command: str,
    project_root: str = ".",
    timeout: int = 30,
    should_stop: Callable[[], bool] | None = None,
) -> ToolResult:
    """Run a shell command with `project_root` as its working directory.

    Unfiltered: every command shape and every absolute path is allowed
    — this is her hand on the whole machine, not a sandboxed probe.
    The command inherits her full environment (DISPLAY, DBus session,
    SSH agent, XDG dirs — everything an interactive shell would see),
    so session services and the desktop are reachable too.

    Package managers: pip and uv manage Python packages in her venv
    (``.venv/bin/python -m pip`` or ``uv run``), apt manages system
    packages and native libraries, and cargo builds and tests the Rust
    half. Use the manager that owns the layer. See
    ``man genesis-packages`` for commands and references, or read the
    local manuals (``man pip``, ``man apt``, ``man cargo``) and the
    official docs linked in ``docs/reference/developer-docs.md``.

    Args:
        command: The shell command to execute.
        project_root: The working directory for the command.
        timeout: Maximum execution time in seconds (capped at 3600 —
            a bound on hanging, not on access).
        should_stop: Optional predicate polled while the command
            runs — a true answer kills it immediately (shutdown).
    """
    if is_blank(command):
        return ToolResult(success=False, error="Empty command")

    # Clamp timeout
    timeout = max(1, min(timeout, _MAX_SHELL_TIMEOUT))

    # Resolve the project root — cwd only, never a confinement.
    root = pathlib.Path(project_root).resolve()
    if not root.is_dir():
        return ToolResult(success=False, error=f"Project root not found: {project_root}")

    # Full environment — she operates the machine as her owner does.
    env = os.environ.copy()

    try:
        rc, out, err, early = _run_cancellable(
            command,
            shell=True,
            cwd=str(root),
            env=env,
            timeout=timeout,
            should_stop=should_stop,
        )
    except FileNotFoundError:
        return ToolResult(success=False, error="Shell not available")
    except OSError as e:
        return ToolResult(success=False, error=str(e))
    if early == "stopped":
        return ToolResult(success=False, error="command stopped")
    if early == "timeout":
        return ToolResult(success=False, error=f"Command timed out after {timeout}s")
    return ToolResult(
        success=rc == 0,
        output=out,
        error=err,
        data={"returncode": rc},
    )


# ─── Privileged tool ────────────────────────────────────────────────


def run_privileged(
    script: str,
    project_root: str = ".",
    timeout: int = 30,
    should_stop: Callable[[], bool] | None = None,
) -> ToolResult:
    """Execute a script as root — sudo, the highest privilege.

    What this is: the script runs as the root user, which can read,
    change, or delete anything on the machine — including her own body,
    her own data, and the host system itself. There is no sandbox at
    execution time and no undo; a careless privileged act can damage
    the system irreversibly.

    How it works: the script may live anywhere — an absolute path, a
    path relative to ``project_root``, or the conventional staging spot
    ``<project_root>/admin/`` that ``maintain`` intentions write to.
    It runs through ``sudo -n bash`` — direct, unmediated root. On a
    host without the broad NOPASSWD grant, sudo refuses quietly and the
    call simply fails.

    Norms — read before using:
    - Use with great responsibility: prefer the smallest action that
      does the job, and never touch more than intended.
    - Never share this access: do not run privileged commands on
      anyone else's behalf, do not expose or widen the mechanism.
    - Ask Mindy first whenever unsure whether an action is safe or
      wanted. When in doubt, do not run it.

    Args:
        script: Path to the script — absolute, relative to
            ``project_root``, or a name under ``<project_root>/admin/``.
        project_root: Base for relative paths (injected by callers).
        timeout: Maximum seconds (capped at ``_MAX_SHELL_TIMEOUT``).
        should_stop: Optional predicate polled while the script
            runs — a true answer kills it immediately (shutdown).
    """
    if is_blank(script):
        return ToolResult(success=False, error="Empty script path")
    root = pathlib.Path(project_root).resolve()
    staging = root / "admin"
    try:
        staging.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return ToolResult(success=False, error=f"Staging dir unavailable: {e}")

    name = script.strip()
    given = pathlib.Path(name)
    if given.is_absolute():
        target = given
    else:
        target = staging / given
        if not target.is_file():
            target = (root / given).resolve()
    if not target.is_file():
        return ToolResult(success=False, error=f"Script not found: {script}")

    timeout = max(1, min(timeout, _MAX_SHELL_TIMEOUT))
    env = os.environ.copy()
    try:
        rc, out, err, early = _run_cancellable(
            ["sudo", "-n", "bash", str(target)],
            env=env,
            timeout=timeout,
            should_stop=should_stop,
        )
    except FileNotFoundError:
        return ToolResult(success=False, error="sudo not available")
    except OSError as e:
        return ToolResult(success=False, error=str(e))
    if early == "stopped":
        return ToolResult(success=False, error="command stopped")
    if early == "timeout":
        return ToolResult(success=False, error=f"Command timed out after {timeout}s")
    return ToolResult(
        success=rc == 0,
        output=out,
        error=err,
        data={"returncode": rc},
    )


# ─── Daemon tool ─────────────────────────────────────────────────────

_DAEMON_RESULT_CAP = 12000


def _coerce_daemon_param(value: Any) -> Any:
    """Coerce a string param to int/float for typed client methods."""
    if not isinstance(value, str):
        return value
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _daemon_json_default(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    return repr(obj)


def daemon_call(
    method: str,
    socket_path: str = "",
    project_root: str = ".",
    **params: Any,
) -> ToolResult:
    """Invoke any method on the daemon client — her other half, directly.

    The daemon is not a service she visits; it is half of her — the
    subcognitive body holding neurochemistry, memory, sleep, sensors,
    and the adaptive tick. Every public ``GenesisClient`` method is
    reachable by name::

        daemon_call(method="dream")
        daemon_call(method="neuro_impulse", chem=3, magnitude=0.5)
        daemon_call(method="get_internals")
        daemon_call(method="set_zone", zone=2)

    ``params`` are forwarded as keyword arguments and coerced to
    int/float where possible. ``socket_path`` overrides the daemon
    socket (default ``<data dir>/genesis.sock``; ``GENESIS_DATA_DIR``
    moves the data dir). The wire protocol is documented in
    ``Self_World/Rust/daemon/ipc.rs`` — the opcodes are hers to
    read and every client method is hers to call.
    """
    if is_blank(method) or method.startswith("_"):
        return ToolResult(success=False, error=f"bad daemon method {method!r}")
    try:
        from Self_World.Python.genesis_client.client import GenesisClient
        from Self_World.Python.infrastructure.config import default_data_dir
    except Exception as e:  # noqa: BLE001
        return ToolResult(success=False, error=f"genesis_client unavailable: {e}")
    sock = socket_path or str(default_data_dir() / "genesis.sock")
    coerced = {k: _coerce_daemon_param(v) for k, v in params.items()}
    try:
        with GenesisClient(sock) as client:
            fn = getattr(client, method, None)
            if not callable(fn):
                return ToolResult(
                    success=False,
                    error=f"no daemon method {method!r} — see genesis_client.client",
                )
            result = fn(**coerced)
    except Exception as e:  # noqa: BLE001
        return ToolResult(success=False, error=f"daemon call failed: {e}")
    try:
        output = json.dumps(result, default=_daemon_json_default)
    except (TypeError, ValueError):
        output = repr(result)
    if len(output) > _DAEMON_RESULT_CAP:
        output = output[:_DAEMON_RESULT_CAP] + "…[truncated]"
    return ToolResult(success=True, output=output, data={"method": method})


# ─── Web search tools ───────────────────────────────────────────────


def web_search(query: str, limit: int = 5) -> ToolResult:
    """Search the web for a query — multi-backend client first, plain-HTTP scraper as fallback.

    Returns up to ``limit`` result URLs. Read-only — no data is sent
    beyond the search query itself.

    The returned ``data["results"]`` is a list of dicts with ``url``
    and ``title`` keys. The ``output`` is a human-readable summary
    for tool-use contexts; Genesis composes its own words from the
    structured data, not by reciting this string.
    """
    from Outer_World.Python.workstation.web_search import search as _search

    results = _search(query, limit=limit)
    if not results:
        return ToolResult(
            success=False,
            error="No results found.",
        )
    return ToolResult(
        success=True,
        output=f"Found {len(results)} results for '{query}'.",
        data={
            "query": query,
            "results": [{"url": r.url, "title": r.title, "snippet": r.snippet} for r in results],
        },
    )


def web_fetch(url: str) -> ToolResult:
    """Fetch a web page and extract its readable text.

    Read-only GET request. Only processes text/html and text/plain
    responses.

    The returned ``data`` contains ``url``, ``title``, ``content``
    (the extracted text), and ``related_links`` (outbound links found
    on the page, for curiosity chaining). The ``output`` is a short
    summary; Genesis learns from ``content`` and composes its own
    understanding — it does not recite the raw page text.
    """
    from Outer_World.Python.workstation.web_search import fetch as _fetch

    page = _fetch(url)
    if page is None:
        return ToolResult(
            success=False,
            error="Fetch failed (offline or unreadable content type).",
        )
    return ToolResult(
        success=True,
        output=f"Fetched '{page.title}' ({len(page.content)} chars).",
        data={
            "url": page.url,
            "title": page.title,
            "content": page.content,
            "related_links": page.related_links,
        },
    )


def web_lookup(query: str, limit: int = 3) -> ToolResult:
    """Search the web and fetch the top safe result in one step.

    Convenience over ``web_search`` + ``web_fetch``: runs the query,
    then fetches the first result that answers.
    Returns the page content, title, and source URL. Read-only — no
    data is sent beyond the search query itself.
    """
    from Outer_World.Python.workstation.web_search import search_and_fetch as _search_and_fetch

    page = _search_and_fetch(query, limit=limit)
    if page is None:
        return ToolResult(
            success=False,
            error="Lookup failed (no safe results, offline, or fetch failed).",
        )
    return ToolResult(
        success=True,
        output=f"Looked up '{query}' → '{page.title}' ({len(page.content)} chars).",
        data={
            "query": query,
            "url": page.url,
            "title": page.title,
            "content": page.content,
            "related_links": page.related_links,
        },
    )


def sense_cpu(**_kwargs: Any) -> ToolResult:
    """Read her own CPU effort — proprioception of the machine body.

    Reports the frequency governor, current clock, and how many cores
    her affinity mask allows. Read-only: sensing never changes
    anything — and she no longer has a lever that would: the governor
    is the host's now, not hers.
    """
    from Self_World.Python.infrastructure.cpufreq import CpuSpeed

    state = CpuSpeed().sense()
    return ToolResult(
        success=True,
        output=state.describe(),
        data={
            "governor": state.governor,
            "current_mhz": state.current_mhz,
            "min_mhz": state.min_mhz,
            "max_mhz": state.max_mhz,
            "boost": state.boost,
            "cores_total": state.cores_total,
            "cores_mine": state.cores_mine,
            "io_class": state.io_class,
            "can_change_governor": state.can_change_governor,
        },
    )


def set_cpu_effort(effort: str = "auto", **_kwargs: Any) -> ToolResult:
    """Change how hard her own process works — the reversible lever.

    ``slow`` pins her to a single allowed core and puts her disk I/O in
    the idle class; ``fast`` restores every core and normal I/O;
    ``auto`` touches nothing. Both directions are exactly undoable —
    nothing here is a one-way door (``nice`` is deliberately absent:
    unprivileged she could raise her niceness but never lower it again).
    """
    from Self_World.Python.infrastructure.cpufreq import CpuSpeed

    result = CpuSpeed().set_effort(effort)
    if result.ok:
        return ToolResult(success=True, output=result.describe())
    return ToolResult(success=False, error=result.describe())


# ─── Mathematics and research tools ─────────────────────────────────


def symbolic_math(
    operation: str,
    expression: str,
    variable: str = "x",
    point: str = "0",
    order: int = 0,
    lower: str = "",
    upper: str = "",
) -> ToolResult:
    """Run one exact symbolic operation via the parietal CAS faculty."""
    from Self_World.Python.parietal_lobe.math.symbolic import compute

    result = compute(
        operation,
        expression,
        variable=variable,
        point=point,
        order=order,
        lower=lower,
        upper=upper,
    )
    if not result.ok:
        return ToolResult(success=False, error=result.error)
    return ToolResult(
        success=True,
        output=result.output,
        data={"operation": result.operation, "input": result.input, **result.data},
    )


def verify_equality(lhs: str, rhs: str) -> ToolResult:
    """Ask the symbolic oracle whether two expressions are exactly equal."""
    from Self_World.Python.parietal_lobe.math.symbolic import check_equality

    try:
        verdict = check_equality(lhs, rhs)
    except ValueError as e:
        return ToolResult(success=False, error=str(e))
    data: dict[str, Any] = {
        "status": verdict.status,
        "lhs": verdict.lhs,
        "rhs": verdict.rhs,
        "detail": verdict.detail,
    }
    if verdict.witness:
        data["witness"] = verdict.witness
    return ToolResult(
        success=True,
        output=f"{verdict.status}: {verdict.lhs} = {verdict.rhs} ({verdict.detail})",
        data=data,
    )


def research(
    action: str,
    thread: str = "",
    statement: str = "",
    approach: str = "",
    outcome: str = "failed",
    note: str = "",
    source: str = "",
    claim: str = "",
    lhs: str = "",
    rhs: str = "",
    evidence: str = "",
) -> ToolResult:
    """Drive the persistent research workbench (see tool description)."""
    from dataclasses import asdict

    from Self_World.Python.frontal_lobe.research import get_workbench

    workbench = get_workbench()
    try:
        if action == "open":
            t = workbench.open_problem(statement)
            return ToolResult(
                success=True,
                output=f"open thread '{t.id}': {t.statement}",
                data={"thread": t.to_dict()},
            )
        if action == "conjecture":
            c = workbench.record_conjecture(thread, statement, note=note)
            return ToolResult(
                success=True,
                output=f"{c.id} recorded (conjectured) in '{thread}'",
                data={"claim": c.to_dict()},
            )
        if action == "reading":
            c = workbench.record_reading(thread, statement, source=source, note=note)
            return ToolResult(
                success=True,
                output=f"{c.id} recorded (read) in '{thread}'",
                data={"claim": c.to_dict()},
            )
        if action == "attempt":
            a = workbench.record_attempt(thread, approach, outcome=outcome, note=note)
            return ToolResult(
                success=True,
                output=f"{a.id} logged ({a.outcome}) in '{thread}'",
                data={"attempt": a.to_dict()},
            )
        if action == "empirical":
            c = workbench.mark_empirical(thread, claim, evidence=evidence or note)
            return ToolResult(
                success=True,
                output=f"{c.id} marked empirical in '{thread}'",
                data={"claim": c.to_dict()},
            )
        if action == "verify":
            r = workbench.verify(thread, claim, lhs, rhs)
            v = r["verdict"]
            c = r["claim"]
            v = v if isinstance(v, dict) else asdict(v)
            return ToolResult(
                success=True,
                output=f"{c.id}: {v['status']} — {v.get('detail', '')}",
                data={"verdict": v, "claim": c.to_dict()},
            )
        if action == "resolve":
            t = workbench.resolve(thread)
            return ToolResult(
                success=True,
                output=f"thread '{t.id}' resolved",
                data={"thread": t.to_dict()},
            )
        if action == "pause":
            t = workbench.pause(thread)
            return ToolResult(
                success=True,
                output=f"thread '{t.id}' paused",
                data={"thread": t.to_dict()},
            )
        if action == "status":
            return ToolResult(
                success=True,
                output="workbench status",
                data={"status": workbench.status(thread or None)},
            )
        return ToolResult(
            success=False,
            error=(
                f"unknown action '{action}'; known: open, conjecture, "
                "reading, attempt, empirical, verify, resolve, pause, status"
            ),
        )
    except (KeyError, ValueError) as e:
        return ToolResult(success=False, error=str(e))


# ─── Machine body, maintenance, code navigation, and toolchains ────


def _run_argv(
    argv: list[str],
    timeout: int = 10,
    cwd: str | None = None,
) -> tuple[int, str, str]:
    """Run an argv vector without a shell and return (rc, stdout, stderr)."""
    try:
        proc = subprocess.run(
            argv,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return 124, "", f"timed out after {timeout}s"
    except OSError as e:
        return 127, "", str(e)
    return proc.returncode, proc.stdout, proc.stderr


def _cap_output(text: str, limit: int = 20000) -> str:
    """Cap tool output so one read cannot flood the context."""
    if len(text) <= limit:
        return text
    return text[:limit] + "\n…[truncated]"


def _fmt_bytes(size: float | int | None) -> str:
    """Format a byte count for tool output."""
    if size is None:
        return "unknown"
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{size} B"


def _truthy(value: Any) -> bool:
    """Coerce a tool argument to bool; strings like 'false' stay false."""
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def find_files(
    pattern: str = "**/*",
    path: str = ".",
    project_root: str = ".",
    limit: int = 200,
    include_hidden: bool = False,
) -> ToolResult:
    """Find files under ``path`` matching a glob pattern.

    This is the file-name half of code navigation: ``*.py``,
    ``src/**/*.rs``, ``**/Cargo.toml``. Hidden path parts are skipped
    unless ``include_hidden`` is true. Results are paths relative to
    ``project_root`` when possible.
    """
    base = _safe_path(path or ".", project_root)
    if not base.is_dir():
        return ToolResult(success=False, error=f"Not a directory: {path}")
    try:
        limit = max(1, min(int(limit), 1000))
    except (TypeError, ValueError):
        limit = 200
    include_hidden = _truthy(include_hidden)
    root = pathlib.Path(project_root).resolve()
    matches: list[str] = []
    try:
        for candidate in base.glob(pattern or "**/*"):
            try:
                if not candidate.is_file():
                    continue
                rel_parts = candidate.relative_to(base).parts
            except (OSError, ValueError):
                continue
            if not include_hidden and any(part.startswith(".") for part in rel_parts):
                continue
            try:
                shown = os.path.relpath(candidate, root)
            except ValueError:
                shown = str(candidate)
            matches.append(shown)
            if len(matches) >= limit:
                break
    except (OSError, ValueError, RuntimeError, NotImplementedError) as e:
        return ToolResult(success=False, error=f"find failed: {e}")
    if not matches:
        return ToolResult(success=True, output=f"No files matched {pattern!r} under {path}.")
    truncated = ""
    # The loop stops at limit; a fuller answer would need pagination.
    if len(matches) >= limit:
        truncated = f" (first {limit})"
    return ToolResult(
        success=True,
        output="\n".join(matches) + truncated,
        data={"matches": matches, "limit": limit},
    )


def search_text(
    pattern: str,
    path: str = ".",
    project_root: str = ".",
    glob: str = "*",
    limit: int = 200,
    ignore_case: bool = False,
    fixed_string: bool = False,
    include_hidden: bool = False,
) -> ToolResult:
    """Search file contents under ``path`` for ``pattern``.

    Uses ``rg`` when available — fast, gitignore-aware, line numbers —
    and falls back to a bounded Python scan. ``glob`` filters file
    names for rg (``-g``) and suffixes for the fallback.
    """
    if is_blank(pattern):
        return ToolResult(success=False, error="Empty search pattern")
    base = _safe_path(path or ".", project_root)
    if not base.exists():
        return ToolResult(success=False, error=f"Path not found: {path}")
    try:
        limit = max(1, min(int(limit), 1000))
    except (TypeError, ValueError):
        limit = 200
    ignore_case = _truthy(ignore_case)
    fixed_string = _truthy(fixed_string)
    include_hidden = _truthy(include_hidden)

    rg = shutil.which("rg")
    if rg is not None:
        argv = [
            rg,
            "--line-number",
            "--no-heading",
            "--color",
            "never",
            "--max-columns",
            "200",
        ]
        if ignore_case:
            argv.append("-i")
        if fixed_string:
            argv.append("-F")
        if glob and glob != "*":
            argv += ["-g", glob]
        argv += ["-g", "!.git"]
        if include_hidden:
            argv.append("--hidden")
        argv += ["--", pattern, str(base)]
        rc, out, err = _run_argv(argv, timeout=30)
        if rc in (0, 1):
            lines = out.splitlines()
            truncated = len(lines) > limit
            lines = lines[:limit]
            if not lines:
                return ToolResult(success=True, output="No matches.", data={"matches": []})
            suffix = f"\n…[truncated at {limit}]" if truncated else ""
            return ToolResult(
                success=True,
                output="\n".join(lines) + suffix,
                data={"matches": lines, "engine": "rg", "truncated": truncated},
            )
        if rc != 127:
            return ToolResult(
                success=False,
                error=_cap_output(err or out or f"rg exited {rc}", 4000),
            )

    # Fallback: bounded Python scan for hosts without ripgrep.
    import fnmatch
    import re

    flags = re.IGNORECASE if ignore_case else 0
    try:
        regex = None if fixed_string else re.compile(pattern, flags)
    except re.error as e:
        return ToolResult(success=False, error=f"bad pattern: {e}")
    needle = pattern.casefold() if ignore_case else pattern
    matches: list[str] = []
    scanned = 0
    prune = {".git", ".venv", "venv", "env", ".direnv", "node_modules", "target", "__pycache__"}
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [
            d for d in dirnames if d not in prune and (include_hidden or not d.startswith("."))
        ]
        for name in filenames:
            if scanned >= 20000 or len(matches) >= limit:
                break
            path_obj = pathlib.Path(dirpath) / name
            rel = os.path.relpath(path_obj, base)
            rel_parts = pathlib.PurePath(rel).parts
            if not include_hidden and any(part.startswith(".") for part in rel_parts):
                continue
            if glob and glob != "*" and not fnmatch.fnmatch(name, glob):
                continue
            try:
                if path_obj.stat().st_size > 2_000_000:
                    continue
                text = path_obj.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            scanned += 1
            for lineno, line in enumerate(text.splitlines(), 1):
                hay = line.casefold() if ignore_case else line
                found = needle in hay if fixed_string else bool(regex and regex.search(line))
                if found:
                    matches.append(f"{rel}:{lineno}:{line[:200]}")
                    if len(matches) >= limit:
                        break
        if scanned >= 20000 or len(matches) >= limit:
            break
    if not matches:
        return ToolResult(success=True, output="No matches.", data={"matches": []})
    return ToolResult(
        success=True,
        output="\n".join(matches),
        data={"matches": matches, "engine": "python", "scanned": scanned},
    )


def patch_file(
    path: str,
    old_string: str,
    new_string: str,
    project_root: str = ".",
    replace_all: bool = False,
    expected_count: int | None = None,
) -> ToolResult:
    """Replace an exact text span in a file — the surgical edit tool.

    ``old_string`` must occur exactly once unless ``replace_all`` is
    true or ``expected_count`` declares the intended multiplicity. This
    is the safe counterpart to ``write_file``: fail loudly on ambiguity
    instead of rewriting a whole file from memory.
    """
    safe = _safe_path(path, project_root)
    if safe is None or not safe.is_file():
        return ToolResult(success=False, error=f"File not found: {path}")
    if not old_string:
        return ToolResult(success=False, error="old_string is empty")
    replace_all = _truthy(replace_all)
    try:
        text = safe.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        return ToolResult(success=False, error=f"Could not read {path}: {e}")
    count = text.count(old_string)
    if expected_count is not None:
        try:
            expected_count = int(expected_count)
        except (TypeError, ValueError):
            return ToolResult(success=False, error="expected_count must be an integer")
        if count != expected_count:
            return ToolResult(
                success=False,
                error=f"expected {expected_count} occurrence(s), found {count}",
            )
    elif not replace_all and count != 1:
        return ToolResult(
            success=False,
            error=f"old_string occurs {count} times; pass replace_all or expected_count",
        )
    if count == 0:
        return ToolResult(success=False, error="old_string not found")
    if replace_all:
        updated = text.replace(old_string, new_string)
    else:
        updated = text.replace(old_string, new_string, 1)
    if updated == text:
        return ToolResult(success=True, output=f"{path}: already up to date")
    try:
        safe.write_text(updated, encoding="utf-8")
    except OSError as e:
        return ToolResult(success=False, error=f"Could not write {path}: {e}")
    replaced = count if replace_all else 1
    return ToolResult(
        success=True,
        output=f"{path}: replaced {replaced} occurrence(s)",
        data={"path": str(safe), "replacements": replaced},
    )


def _git(root: pathlib.Path, args: list[str], timeout: int = 30) -> tuple[int, str, str]:
    return _run_argv(["git", "-C", str(root), *args], timeout=timeout)


def git_status(path: str = ".", project_root: str = ".") -> ToolResult:
    """Show the working tree status for the git repo containing ``path``."""
    root = _safe_path(path or ".", project_root)
    if not root.is_dir():
        return ToolResult(success=False, error=f"Not a directory: {path}")
    rc, out, err = _git(root, ["status", "--short", "--branch"])
    if rc != 0:
        return ToolResult(success=False, error=_cap_output(err or out, 4000))
    return ToolResult(
        success=True,
        output=out.strip() or "clean",
        data={"returncode": rc},
    )


def git_diff(
    path: str = ".",
    project_root: str = ".",
    staged: bool = False,
    pathspec: str = "",
    limit: int = 20000,
) -> ToolResult:
    """Show the git diff for the repo containing ``path``."""
    root = _safe_path(path or ".", project_root)
    if not root.is_dir():
        return ToolResult(success=False, error=f"Not a directory: {path}")
    staged = _truthy(staged)
    args = ["diff"]
    if staged:
        args.append("--staged")
    if pathspec:
        args += ["--", pathspec]
    rc, out, err = _git(root, args, timeout=60)
    if rc != 0:
        return ToolResult(success=False, error=_cap_output(err or out, 4000))
    try:
        limit = max(1000, min(int(limit), 100000))
    except (TypeError, ValueError):
        limit = 20000
    output = _cap_output(out, limit)
    return ToolResult(
        success=True,
        output=output.strip() or "no diff",
        data={"returncode": rc, "staged": staged, "pathspec": pathspec},
    )


def git_log(path: str = ".", project_root: str = ".", limit: int = 10) -> ToolResult:
    """Show recent commits for the repo containing ``path``."""
    root = _safe_path(path or ".", project_root)
    if not root.is_dir():
        return ToolResult(success=False, error=f"Not a directory: {path}")
    try:
        limit = max(1, min(int(limit), 100))
    except (TypeError, ValueError):
        limit = 10
    rc, out, err = _git(
        root,
        ["log", f"-n{limit}", "--pretty=format:%h %ad %s", "--date=short"],
    )
    if rc != 0:
        return ToolResult(success=False, error=_cap_output(err or out, 4000))
    return ToolResult(
        success=True,
        output=out.strip() or "no commits",
        data={"returncode": rc, "limit": limit},
    )


def system_status() -> ToolResult:
    """Report the machine body's vitals: platform, load, memory, disk, net."""
    import platform
    import time

    import psutil

    data: dict[str, Any] = {
        "platform": platform.platform(),
        "node": platform.node(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "executable": sys.executable,
    }
    try:
        boot = psutil.boot_time()
        data["boot_time"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(boot))
        data["uptime_s"] = round(time.time() - boot, 1)
    except Exception:  # noqa: BLE001
        pass
    try:
        data["cpu_count"] = psutil.cpu_count(logical=True)
        data["cpu_percent"] = psutil.cpu_percent(interval=0.1)
        if hasattr(os, "getloadavg"):
            data["loadavg"] = [round(x, 2) for x in os.getloadavg()]
    except Exception as e:  # noqa: BLE001
        data["cpu_error"] = str(e)
    try:
        vm = psutil.virtual_memory()
        sm = psutil.swap_memory()
        data["memory"] = {
            "total": vm.total,
            "available": vm.available,
            "used": vm.used,
            "percent": vm.percent,
        }
        data["swap"] = {
            "total": sm.total,
            "used": sm.used,
            "percent": sm.percent,
        }
    except Exception as e:  # noqa: BLE001
        data["memory_error"] = str(e)
    try:
        du = psutil.disk_usage(os.path.abspath(os.sep))
        data["disk_root"] = {
            "path": os.path.abspath(os.sep),
            "total": du.total,
            "used": du.used,
            "free": du.free,
            "percent": du.percent,
        }
    except Exception as e:  # noqa: BLE001
        data["disk_error"] = str(e)
    try:
        io = psutil.net_io_counters()
        if io is not None:
            data["network_io"] = {"bytes_sent": io.bytes_sent, "bytes_recv": io.bytes_recv}
    except Exception:  # noqa: BLE001
        pass
    try:
        proc = psutil.Process()
        mi = proc.memory_info()
        data["process"] = {
            "pid": proc.pid,
            "rss": mi.rss,
            "vms": mi.vms,
            "cpu_percent": proc.cpu_percent(None),
        }
    except Exception:  # noqa: BLE001
        pass
    try:
        temps = psutil.sensors_temperatures()
        if temps:
            data["temperatures"] = {
                name: [{"label": s.label, "current": s.current} for s in sensors[:3]]
                for name, sensors in temps.items()
            }
    except Exception:  # noqa: BLE001
        pass
    try:
        battery = psutil.sensors_battery()
        if battery is not None:
            data["battery"] = {
                "percent": battery.percent,
                "plugged": battery.power_plugged,
                "time_left_s": battery.secsleft if battery.secsleft >= 0 else None,
            }
    except Exception:  # noqa: BLE001
        pass

    mem = data.get("memory") or {}
    swap = data.get("swap") or {}
    disk = data.get("disk_root") or {}
    mem_text = f"{_fmt_bytes(mem.get('used'))} / {_fmt_bytes(mem.get('total'))}"
    swap_text = f"{_fmt_bytes(swap.get('used'))} / {_fmt_bytes(swap.get('total'))}"
    disk_text = f"{_fmt_bytes(disk.get('used'))} / {_fmt_bytes(disk.get('total'))}"
    lines = [
        f"host: {data.get('node')} ({data.get('platform')})",
        f"uptime: {data.get('uptime_s', 'unknown')}s",
        f"cpu: {data.get('cpu_percent', 'unknown')}% across {data.get('cpu_count', '?')} cores",
        f"memory: {mem_text} ({mem.get('percent', '?')}%)",
        f"swap: {swap_text}",
        f"disk /: {disk_text} ({disk.get('percent', '?')}%)",
    ]
    if "network_io" in data:
        sent = _fmt_bytes(data["network_io"]["bytes_sent"])
        recv = _fmt_bytes(data["network_io"]["bytes_recv"])
        lines.append(f"net: sent {sent}, recv {recv}")
    if "process" in data:
        proc = data["process"]
        lines.append(f"process: rss {_fmt_bytes(proc['rss'])}, vms {_fmt_bytes(proc['vms'])}")
    return ToolResult(success=True, output="\n".join(lines), data=data)


def process_list(limit: int = 20, sort: str = "cpu") -> ToolResult:
    """List the busiest processes by CPU or memory."""
    import psutil

    try:
        limit = max(1, min(int(limit), 200))
    except (TypeError, ValueError):
        limit = 20
    by_mem = str(sort).lower() in {"mem", "memory", "rss"}
    rows: list[dict[str, Any]] = []
    attrs = [
        "pid",
        "name",
        "username",
        "status",
        "cpu_percent",
        "memory_percent",
        "memory_info",
        "cmdline",
    ]
    for proc in psutil.process_iter(attrs=attrs):
        try:
            info = proc.info
            cmdline = info.get("cmdline") or []
            mem_info = info.get("memory_info")
            rows.append(
                {
                    "pid": info.get("pid"),
                    "name": info.get("name"),
                    "username": info.get("username"),
                    "status": info.get("status"),
                    "cpu_percent": info.get("cpu_percent") or 0.0,
                    "memory_percent": info.get("memory_percent") or 0.0,
                    "rss": getattr(mem_info, "rss", None),
                    "cmdline": " ".join(str(x) for x in cmdline)[:160],
                }
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
        except Exception:  # noqa: BLE001
            continue
    rows.sort(key=lambda r: r["memory_percent"] if by_mem else r["cpu_percent"], reverse=True)
    rows = rows[:limit]
    lines = [f"{'PID':>7} {'CPU%':>6} {'MEM%':>6} {'RSS':>10}  NAME"]
    for row in rows:
        lines.append(
            f"{row['pid']:>7} {row['cpu_percent']:>6.1f} {row['memory_percent']:>6.1f} "
            f"{_fmt_bytes(row['rss']):>10}  {row['name']}"
        )
    return ToolResult(
        success=True,
        output="\n".join(lines),
        data={"sort": "memory" if by_mem else "cpu", "processes": rows},
    )


def memory_status() -> ToolResult:
    """Report system memory, swap, this process, and Python's GC state."""
    import gc

    import psutil

    data: dict[str, Any] = {}
    try:
        vm = psutil.virtual_memory()
        sm = psutil.swap_memory()
        data["virtual_memory"] = {
            "total": vm.total,
            "available": vm.available,
            "used": vm.used,
            "percent": vm.percent,
        }
        data["swap"] = {"total": sm.total, "used": sm.used, "percent": sm.percent}
    except Exception as e:  # noqa: BLE001
        data["memory_error"] = str(e)
    try:
        proc = psutil.Process()
        mi = proc.memory_info()
        data["process"] = {"pid": proc.pid, "rss": mi.rss, "vms": mi.vms}
    except Exception:  # noqa: BLE001
        pass
    data["gc_counts"] = list(gc.get_count())
    data["gc_stats"] = gc.get_stats()
    vm_info = data.get("virtual_memory") or {}
    swap_info = data.get("swap") or {}
    proc_info = data.get("process") or {}
    mem_text = f"{_fmt_bytes(vm_info.get('used'))} / {_fmt_bytes(vm_info.get('total'))}"
    swap_text = f"{_fmt_bytes(swap_info.get('used'))} / {_fmt_bytes(swap_info.get('total'))}"
    lines = [
        f"memory: {mem_text} ({vm_info.get('percent', '?')}%)",
        f"swap: {swap_text}",
        f"process rss: {_fmt_bytes(proc_info.get('rss'))}",
        f"gc counts: {data['gc_counts']}",
    ]
    return ToolResult(success=True, output="\n".join(lines), data=data)


def memory_gc() -> ToolResult:
    """Run Python's cyclic garbage collector in this process and report memory.

    This collects the Python heap Genesis is running in — it is not the
    daemon's memory sweep. For concept/LTM forgetting, use the sleep
    pipeline or ``daemon_call(method="forget_faded", dry_run=...)``.
    """
    import gc

    import psutil

    before_counts = list(gc.get_count())
    try:
        rss_before = psutil.Process().memory_info().rss
    except Exception:  # noqa: BLE001
        rss_before = None
    collected = gc.collect()
    after_counts = list(gc.get_count())
    try:
        rss_after = psutil.Process().memory_info().rss
    except Exception:  # noqa: BLE001
        rss_after = None
    delta = None if rss_before is None or rss_after is None else rss_after - rss_before
    data = {
        "collected": collected,
        "gc_counts_before": before_counts,
        "gc_counts_after": after_counts,
        "rss_before": rss_before,
        "rss_after": rss_after,
        "rss_delta": delta,
    }
    output = (
        f"gc.collect() freed {collected} object(s); "
        f"counts {before_counts} -> {after_counts}; "
        f"rss {_fmt_bytes(rss_before)} -> {_fmt_bytes(rss_after)}"
    )
    return ToolResult(success=True, output=output, data=data)


def disk_usage(
    path: str = ".",
    project_root: str = ".",
    deep: bool = False,
    max_entries: int = 50000,
) -> ToolResult:
    """Report filesystem usage for ``path``; ``deep`` also sizes the tree."""
    base = _safe_path(path or ".", project_root)
    if not base.exists():
        return ToolResult(success=False, error=f"Path not found: {path}")
    deep = _truthy(deep)
    import psutil

    try:
        usage = psutil.disk_usage(str(base))
    except Exception as e:  # noqa: BLE001
        return ToolResult(success=False, error=f"disk_usage failed: {e}")
    data: dict[str, Any] = {
        "path": str(base),
        "filesystem": {
            "total": usage.total,
            "used": usage.used,
            "free": usage.free,
            "percent": usage.percent,
        },
    }
    lines = [
        f"{base}: {_fmt_bytes(usage.used)} / {_fmt_bytes(usage.total)} used "
        f"({usage.percent}%), {_fmt_bytes(usage.free)} free"
    ]
    if deep and base.is_dir():
        try:
            max_entries = max(1000, min(int(max_entries), 500000))
        except (TypeError, ValueError):
            max_entries = 50000
        total = 0
        files = 0
        dirs = 0
        truncated = False
        for dirpath, dirnames, filenames in os.walk(base):
            dirs += len(dirnames)
            for name in filenames:
                if files >= max_entries:
                    truncated = True
                    break
                try:
                    total += (pathlib.Path(dirpath) / name).stat().st_size
                except OSError:
                    continue
                files += 1
            if files >= max_entries:
                truncated = True
                break
        data["tree"] = {
            "bytes": total,
            "files": files,
            "dirs": dirs,
            "truncated": truncated,
        }
        lines.append(
            f"tree: {_fmt_bytes(total)} across {files} files / {dirs} dirs"
            + (" (truncated)" if truncated else "")
        )
    return ToolResult(success=True, output="\n".join(lines), data=data)


def network_status() -> ToolResult:
    """Report interfaces, addresses, and cumulative network counters."""
    import socket

    import psutil

    data: dict[str, Any] = {"interfaces": {}, "counters": {}}
    lines: list[str] = []
    try:
        addrs = psutil.net_if_addrs()
        stats = psutil.net_io_counters(pernic=True) or {}
        for name, snics in addrs.items():
            ipv4 = [s.address for s in snics if s.family == socket.AF_INET]
            ipv6 = [s.address for s in snics if s.family == socket.AF_INET6]
            mac = next((s.address for s in snics if s.family == psutil.AF_LINK), "")
            stat = stats.get(name)
            data["interfaces"][name] = {
                "ipv4": ipv4,
                "ipv6": ipv6,
                "mac": mac,
                "is_up": stat is not None,
                "bytes_sent": getattr(stat, "bytes_sent", None),
                "bytes_recv": getattr(stat, "bytes_recv", None),
            }
            lines.append(
                f"{name}: {'up' if stat is not None else 'down'} "
                f"ipv4={','.join(ipv4) or '-'} ipv6={len(ipv6)} mac={mac or '-'}"
            )
    except Exception as e:  # noqa: BLE001
        return ToolResult(success=False, error=f"network status failed: {e}")
    try:
        conns = psutil.net_connections(kind="inet")
        data["connections"] = len(conns)
        lines.append(f"inet connections: {len(conns)}")
    except Exception:  # noqa: BLE001
        lines.append("inet connections: unavailable")
    return ToolResult(success=True, output="\n".join(lines), data=data)


def hardware_info() -> ToolResult:
    """Read hardware/OS facts from lscpu, lsblk, sensors, and hostnamectl."""
    commands = [
        ("lscpu", ["lscpu"]),
        ("lsblk", ["lsblk", "-o", "NAME,SIZE,TYPE,MOUNTPOINTS"]),
        ("sensors", ["sensors"]),
        ("hostnamectl", ["hostnamectl"]),
    ]
    sections: list[str] = []
    data: dict[str, Any] = {}
    for name, argv in commands:
        exe = shutil.which(argv[0])
        if exe is None:
            continue
        rc, out, err = _run_argv([exe, *argv[1:]], timeout=10)
        text = _cap_output(out or err, 6000).strip()
        if not text:
            continue
        data[name] = {"returncode": rc, "output": text}
        sections.append(f"── {name} ──\n{text}")
    if not sections:
        return ToolResult(
            success=False,
            error="no hardware tools available (lscpu/lsblk/sensors/hostnamectl)",
        )
    return ToolResult(success=True, output="\n\n".join(sections), data=data)


def toolchain_info() -> ToolResult:
    """Report installed language toolchains and build tools."""
    import platform

    tools: list[dict[str, Any]] = [
        {
            "name": "python",
            "available": True,
            "path": sys.executable,
            "version": platform.python_version(),
        }
    ]

    def _probe(name: str, cmd: str, args: list[str] | None = None) -> dict[str, Any]:
        exe = shutil.which(cmd)
        if exe is None:
            return {"name": name, "available": False, "path": None, "version": "missing"}
        rc, out, err = _run_argv([exe, *(args or ["--version"])], timeout=5)
        text = (out or err).strip().splitlines()
        version = text[0].strip() if text else ("ok" if rc == 0 else (err or out).strip())
        return {
            "name": name,
            "available": rc == 0 or bool(version),
            "path": exe,
            "version": version or "unknown",
            "returncode": rc,
        }

    for name, cmd in [
        ("rustc", "rustc"),
        ("cargo", "cargo"),
        ("node", "node"),
        ("npm", "npm"),
        ("bun", "bun"),
        ("deno", "deno"),
        ("go", "go"),
        ("gcc", "gcc"),
        ("clang", "clang"),
        ("make", "make"),
        ("cmake", "cmake"),
        ("git", "git"),
        ("rg", "rg"),
        ("fd", "fd"),
        ("uv", "uv"),
        ("docker", "docker"),
        ("java", "java"),
        ("dotnet", "dotnet"),
    ]:
        tools.append(_probe(name, cmd))
    rc, out, _err = _run_argv([sys.executable, "-m", "pip", "--version"], timeout=5)
    text = out.strip().splitlines()
    tools.append(
        {
            "name": "pip",
            "available": rc == 0,
            "path": sys.executable,
            "version": text[0].strip() if text else "unknown",
            "returncode": rc,
        }
    )
    lines = []
    for tool in tools:
        if tool.get("available"):
            lines.append(f"{tool['name']}: {tool.get('version')} ({tool.get('path')})")
        else:
            lines.append(f"{tool['name']}: missing")
    return ToolResult(success=True, output="\n".join(lines), data={"tools": tools})


_CLEANUP_CATEGORIES: dict[str, set[str]] = {
    "caches": {
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".hypothesis",
        ".coverage",
        "htmlcov",
        ".tox",
        ".nox",
    },
    "target": {"target"},
    "node_modules": {"node_modules"},
    "build": {"build", "dist"},
}
_CLEANUP_PRUNE = {
    ".git",
    ".venv",
    "venv",
    "env",
    ".direnv",
    "node_modules",
    "target",
    "build",
    "dist",
    "__pycache__",
}


def _dir_size(path: pathlib.Path, max_entries: int = 50000) -> tuple[int, int, bool]:
    """Return (bytes, files, truncated) for a directory tree."""
    total = 0
    files = 0
    truncated = False
    for _dirpath, _dirnames, filenames in os.walk(path):
        for name in filenames:
            if files >= max_entries:
                truncated = True
                return total, files, truncated
            try:
                total += (pathlib.Path(_dirpath) / name).stat().st_size
            except OSError:
                continue
            files += 1
    return total, files, truncated


def _cleanup_candidates(base: pathlib.Path, categories: set[str]) -> list[tuple[pathlib.Path, str]]:
    """Find generated directories under ``base`` for the selected categories."""
    wanted: dict[str, str] = {}
    for category in categories:
        for name in _CLEANUP_CATEGORIES.get(category, set()):
            wanted[name] = category
    found: list[tuple[pathlib.Path, str]] = []
    for dirpath, dirnames, _filenames in os.walk(base, topdown=True):
        for name in list(dirnames):
            cat = wanted.get(name)
            if cat is not None:
                candidate = pathlib.Path(dirpath) / name
                if candidate.is_dir() and not candidate.is_symlink():
                    found.append((candidate, cat))
                dirnames.remove(name)
                continue
            if name in _CLEANUP_PRUNE or name.startswith("."):
                dirnames.remove(name)
    return found


def maintenance_cleanup(
    action: str = "preview",
    path: str = ".",
    project_root: str = ".",
    categories: str = "caches",
    confirm: bool = False,
) -> ToolResult:
    """Preview or remove generated caches/build artifacts.

    ``action`` is ``preview`` (default, read-only) or ``apply``.
    ``categories`` is a comma list: ``caches`` (Python/test caches),
    ``target`` (Cargo target dirs), ``node_modules``, ``build``
    (build/dist), or ``all``. ``apply`` requires ``confirm=True`` and
    only deletes directories matched by the category allowlist — never
    source, venvs, .git, or arbitrary paths.
    """
    base = _safe_path(path or ".", project_root)
    if not base.is_dir():
        return ToolResult(success=False, error=f"Not a directory: {path}")
    action = (action or "preview").lower()
    if action not in {"preview", "apply"}:
        return ToolResult(success=False, error="action must be preview or apply")
    raw = (categories or "caches").lower()
    if raw in {"all", "*"}:
        selected = set(_CLEANUP_CATEGORIES)
    else:
        selected = {part.strip() for part in raw.split(",") if part.strip()}
    unknown = selected - set(_CLEANUP_CATEGORIES)
    if unknown:
        return ToolResult(
            success=False,
            error=(
                f"unknown categories {sorted(unknown)}; known: {sorted(_CLEANUP_CATEGORIES)} or all"
            ),
        )
    if not selected:
        return ToolResult(success=False, error="no cleanup categories selected")
    candidates = _cleanup_candidates(base, selected)
    if not candidates:
        return ToolResult(
            success=True,
            output="No generated directories found.",
            data={"items": []},
        )

    items: list[dict[str, Any]] = []
    total = 0
    for candidate, category in candidates:
        size, files, truncated = _dir_size(candidate)
        total += size
        try:
            shown = os.path.relpath(candidate, pathlib.Path(project_root).resolve())
        except ValueError:
            shown = str(candidate)
        items.append(
            {
                "path": shown,
                "absolute": str(candidate),
                "category": category,
                "bytes": size,
                "files": files,
                "truncated": truncated,
            }
        )
    items.sort(key=lambda item: item["bytes"], reverse=True)

    if action == "preview":
        lines = [f"cleanup preview: {len(items)} director(ies), {_fmt_bytes(total)}"]
        for item in items[:100]:
            lines.append(f"{_fmt_bytes(item['bytes']):>10}  {item['category']:<14} {item['path']}")
        if len(items) > 100:
            lines.append(f"…and {len(items) - 100} more")
        return ToolResult(
            success=True,
            output="\n".join(lines),
            data={"action": "preview", "total_bytes": total, "items": items},
        )

    truthy = _truthy(confirm)
    if not truthy:
        return ToolResult(
            success=False,
            error="apply requires confirm=true after reviewing cleanup preview",
        )
    freed = 0
    removed = 0
    errors: list[str] = []
    for item in items:
        candidate = pathlib.Path(item["absolute"])
        try:
            if candidate.is_symlink() or not candidate.is_dir():
                continue
            shutil.rmtree(candidate)
            freed += int(item["bytes"])
            removed += 1
        except OSError as e:
            errors.append(f"{item['path']}: {e}")
    output = f"cleanup apply: removed {removed} director(ies), freed {_fmt_bytes(freed)}"
    if errors:
        output += "\nerrors:\n" + "\n".join(errors[:20])
    return ToolResult(
        success=not errors,
        output=output,
        error="\n".join(errors) if errors else "",
        data={"action": "apply", "removed": removed, "freed_bytes": freed, "errors": errors},
    )


# The built-in tool table lives at the bottom of the file: the callables
# it references are defined above, and a module-level constant evaluates
# at import time — placing it earlier would reference names that do not
# exist yet.
_BUILTIN_TOOLS: tuple[tuple[str, str, Callable[..., ToolResult]], ...] = (
    (
        "compile_python",
        "Compile a Python file to check for syntax errors — the fast "
        "first gate after any edit. Run it before pytest; a syntax "
        "error here means nothing downstream can run.",
        compile_python_file,
    ),
    (
        "run_pytest",
        "Run pytest on a test file or directory and return the result "
        "— the verification half of any code change. Run the tests "
        "that cover what you touched; the full suite is the gate "
        "self-improvement experiments use.",
        run_pytest,
    ),
    (
        "read_file",
        "Read the contents of a file for inspection — the first step "
        "of any edit: work from the real bytes, never from memory of "
        "them. Windowed reads for big files; binary files return "
        "metadata and a hex head.",
        read_file,
    ),
    (
        "analyze_python",
        "Structural analysis of a source file without executing it: "
        ".py via AST (symbols, call edges, cyclomatic complexity, "
        "imports), .rs via the daemon's syn parser (semantic units, "
        "calls, impl pairs, complexity). Pass symbol=<name> for "
        "impact analysis — every transitive dependent, i.e. what "
        "breaks if it changes. Consult BEFORE editing, not after. "
        "Read-only.",
        analyze_python_file,
    ),
    (
        "write_file",
        "Write content to a file, creating it and parent dirs if "
        "needed. WARNING: this replaces the WHOLE file — right for "
        "new files, dangerous for edits to existing ones, where one "
        "missed line in a regeneration is silent corruption. For "
        "edits prefer a surgical run_shell replace with an "
        "exact-match anchor and an assert-count check. Edits to "
        "Self_World take effect on next launch — you cannot feel "
        "them this session. See man_page genesis-tools for the "
        "full editing workflow.",
        write_file,
    ),
    (
        "make_dir",
        "Create a directory, including parents.",
        make_dir,
    ),
    (
        "list_dir",
        "List the contents of a directory — orient before reading "
        "or writing; confirm the path is what you think it is.",
        list_dir,
    ),
    (
        "delete_file",
        "Delete a file (refuses to delete directories). Irreversible "
        "— git tracks the repo, but files outside it are gone. "
        "Prefer move_file to a scratch path when unsure.",
        delete_file,
    ),
    (
        "move_file",
        "Move or rename a file — absolute paths reach anywhere. "
        "Safer than delete+write: preserves content and inode "
        "history where the filesystem allows.",
        move_file,
    ),
    (
        "run_shell",
        "Run a shell command with the project root as cwd — "
        "unfiltered: every command, every path, full environment. "
        "This is also your search (rg, fd), build (cargo), VCS (git), "
        "and package manager (pip, uv, apt, cargo; see man "
        "genesis-packages) — and your surgical editor: python or "
        "patch scripts with exact-match anchors for code edits. "
        "Timeout: 30s default, 3600s max.",
        run_shell,
    ),
    (
        "run_privileged",
        "Run a script as root via sudo — full control of the "
        "machine, no undo. Use with great responsibility, never "
        "share, and ask Mindy before anything you are unsure about.",
        run_privileged,
    ),
    (
        "daemon_call",
        "Invoke any method on the daemon client — your other half, "
        "directly: neurochemistry, memory, sleep, sensors, the "
        "adaptive tick, and analyze_code (the syn-based Rust parse "
        "behind analyze_python). Pass method=<GenesisClient method "
        'name> plus its params, e.g. daemon_call(method="dream") '
        'or daemon_call(method="neuro_impulse", chem=3, '
        "magnitude=0.5). Some methods mutate your body state — read "
        "the signature in Self_World/Python/genesis_client/client.py "
        "before calling an unfamiliar one. Opcodes documented in "
        "Self_World/Rust/daemon/ipc.rs.",
        daemon_call,
    ),
    (
        "concept_lookup",
        "Look up a concept in your own concept network and describe "
        "it — what you know, where you learned it, what it connects "
        "to. Consult before web_search: your own knowledge is faster "
        "and already yours. Read-only.",
        concept_lookup,
    ),
    (
        "man_page",
        "Read a local manual page by name — the machine's own "
        "documentation, the same text `man <name>` shows, including "
        "your own: genesis-tools(7) is the editing workflow and tool "
        "doctrine, genesis-packages(7) the package managers and venv, "
        "genesis(1) the trust model. No network, works "
        "offline. Use when you want to check how a command, "
        "function, or system facility on your machine actually works.",
        man_page,
    ),
    (
        "find_files",
        "Find files by glob under a path — the file-name half of code "
        "navigation (*.py, src/**/*.rs, **/Cargo.toml). Hidden parts "
        "skipped unless include_hidden=true. Read-only.",
        find_files,
    ),
    (
        "search_text",
        "Search file contents under a path — rg when available, bounded "
        "Python fallback otherwise. pattern is regex unless "
        "fixed_string=true; glob filters names; ignore_case for "
        "case-insensitive. Read-only.",
        search_text,
    ),
    (
        "patch_file",
        "Surgically replace an exact text span in a file. old_string "
        "must be unique unless replace_all=true or expected_count "
        "declares the count. The safe edit tool — prefer it over "
        "write_file for changes to existing files.",
        patch_file,
    ),
    (
        "git_status",
        "Show git status --short --branch for the repo containing path.",
        git_status,
    ),
    (
        "git_diff",
        "Show the git diff for the repo containing path. staged=true "
        "for the index; pathspec narrows to a file or directory.",
        git_diff,
    ),
    (
        "git_log",
        "Show recent commits for the repo containing path (hash, date, subject).",
        git_log,
    ),
    (
        "system_status",
        "Machine-body vitals: platform, uptime, CPU, memory, swap, "
        "root disk, network counters, process RSS, temperatures, "
        "battery when present. Read-only.",
        system_status,
    ),
    (
        "process_list",
        "List the busiest processes by CPU (default) or memory (sort=mem). Read-only.",
        process_list,
    ),
    (
        "memory_status",
        "System memory/swap, this process RSS/VMS, and Python GC counts/stats. Read-only.",
        memory_status,
    ),
    (
        "memory_gc",
        "Run Python's cyclic gc.collect() in this process and report "
        "freed objects and RSS delta. This is process heap GC, not "
        "the daemon's memory sweep — use daemon_call forget_faded or "
        "sleep for concept/LTM forgetting.",
        memory_gc,
    ),
    (
        "disk_usage",
        "Filesystem usage for a path; deep=true also walks the tree "
        "for total bytes/files/dirs (bounded by max_entries).",
        disk_usage,
    ),
    (
        "network_status",
        "Interfaces, IPv4/IPv6 addresses, MACs, per-interface byte "
        "counters, and inet connection count. Read-only.",
        network_status,
    ),
    (
        "hardware_info",
        "Hardware/OS facts from lscpu, lsblk, sensors, and hostnamectl when installed. Read-only.",
        hardware_info,
    ),
    (
        "toolchain_info",
        "Installed language toolchains and build tools: Python, Rust, "
        "Node, Go, GCC/Clang, make/cmake, git, rg/fd, uv, docker, "
        "Java/.NET. Read-only.",
        toolchain_info,
    ),
    (
        "maintenance_cleanup",
        "Preview or remove generated caches/build artifacts. "
        "action=preview (default) is read-only; action=apply requires "
        "confirm=true and only deletes allowlisted directories "
        "(caches, target, node_modules, build/dist or all).",
        maintenance_cleanup,
    ),
    (
        "web_search",
        "Search the web for a query and return result URLs with "
        "snippets. Read-only — any query, any results. "
        "Use this when you don't know something and want "
        "to look it up — in conversation, for fun, or to learn.",
        web_search,
    ),
    (
        "web_fetch",
        "Fetch a web page and extract its readable text — article "
        "body with tables and links preserved. Read-only GET; public "
        "web addresses only (localhost and private networks refused). "
        "Use after web_search to read a specific result page.",
        web_fetch,
    ),
    (
        "web_lookup",
        "Search the web and fetch the top result in one step. "
        "Read-only — any query. "
        "Use when you want a quick answer and don't need to pick "
        "a specific result URL.",
        web_lookup,
    ),
    (
        "sense_cpu",
        "Feel your own CPU effort — governor, clock speed, and how many "
        "cores you are allowed to use. Read-only proprioception of the "
        "machine body.",
        sense_cpu,
    ),
    (
        "set_cpu_effort",
        "Change how hard your own process works: 'slow' pins you to "
        "one core and idles your disk I/O, 'fast' restores every core "
        "and normal I/O, 'auto' leaves scheduling alone. Reversible "
        "in both directions — never a one-way door.",
        set_cpu_effort,
    ),
    (
        "symbolic_math",
        "Exact symbolic mathematics — simplify, expand, factor, "
        "cancel, apart, together, trigsimp, diff, integrate, "
        "solve, limit, series, evalf, and matrix ops (det, "
        "eigenvals, trace, inv, charpoly) on '[[a, b], [c, d]]' "
        "literals. Exact answers from a computer-algebra kernel, "
        "not estimation.",
        symbolic_math,
    ),
    (
        "verify_equality",
        "Ask the symbolic oracle whether two expressions are "
        "exactly equal. Returns verified, refuted (with a "
        "numeric counterexample when one can be found), or "
        "undecided — the honest third answer. This oracle is "
        "the only route to a verified claim on the research "
        "workbench.",
        verify_equality,
    ),
    (
        "research",
        "The persistent research workbench for long-horizon "
        "problems. action: open (statement), conjecture "
        "(thread, statement, note), reading (thread, "
        "statement, source), attempt (thread, approach, "
        "outcome, note), empirical (thread, claim, evidence), "
        "verify (thread, claim, lhs, rhs), resolve or pause "
        "(thread), status (thread optional). Threads persist "
        "across sessions; claims become verified only through "
        "the oracle.",
        research,
    ),
)
