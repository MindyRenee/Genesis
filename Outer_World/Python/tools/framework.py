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
import subprocess
import sys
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


class ToolRegistry:
    """Holds the tools available to Genesis."""

    def __init__(self) -> None:
        """Initialize an empty tool registry and register built-in tools."""
        self._tools: dict[str, Tool] = {}
        self._register_builtins()
        # Optional restraint hook — None in the organism: her tool
        # acts are her own. Detached engines and tests run ungated.
        self.gate: Callable[[str], str | None] | None = None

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
        return tool.run(**kwargs)


def _safe_path(path: str, project_root: str) -> pathlib.Path | None:
    """Resolve `path` against `project_root` — the whole filesystem
    is in reach.

    Relative paths resolve under `project_root`; absolute paths and
    `..` traversals resolve to themselves. Nothing is rejected — the
    name is a historical leftover from when this enforced containment.
    """
    root = pathlib.Path(project_root).resolve()
    p = pathlib.Path(path)
    return (root / p).resolve()


def _safe_path_writable(path: str, project_root: str) -> pathlib.Path | None:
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


def run_pytest(target: str, project_root: str = ".") -> ToolResult:
    """Run pytest on a file or directory under `project_root`."""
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
        result = subprocess.run(
            [sys.executable, "-m", "pytest", str(safe), "-q"],
            cwd=project_root,
            capture_output=True,
            text=True,
            # The full tests/python suite takes ~5 minutes (it
            # includes the end-to-end daemon test). A 120s timeout
            # here could never complete on a healthy suite, so every
            # gated change was falsely reverted. 600s gives ~2x
            # headroom over the measured healthy runtime.
            timeout=600,
            env=env,
        )
        return ToolResult(
            success=result.returncode == 0,
            output=result.stdout,
            error=result.stderr,
        )
    except subprocess.TimeoutExpired:
        return ToolResult(success=False, error="pytest timed out")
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


def run_shell(
    command: str,
    project_root: str = ".",
    timeout: int = 30,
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
        result = subprocess.run(
            command,
            shell=True,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        return ToolResult(
            success=result.returncode == 0,
            output=result.stdout,
            error=result.stderr,
            data={"returncode": result.returncode},
        )
    except subprocess.TimeoutExpired:
        return ToolResult(success=False, error=f"Command timed out after {timeout}s")
    except FileNotFoundError:
        return ToolResult(success=False, error="Shell not available")
    except OSError as e:
        return ToolResult(success=False, error=str(e))


# ─── Privileged tool ────────────────────────────────────────────────


def run_privileged(
    script: str,
    project_root: str = ".",
    timeout: int = 30,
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
        result = subprocess.run(
            ["sudo", "-n", "bash", str(target)],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        return ToolResult(
            success=result.returncode == 0,
            output=result.stdout,
            error=result.stderr,
            data={"returncode": result.returncode},
        )
    except subprocess.TimeoutExpired:
        return ToolResult(success=False, error=f"Command timed out after {timeout}s")
    except FileNotFoundError:
        return ToolResult(success=False, error="sudo not available")
    except OSError as e:
        return ToolResult(success=False, error=str(e))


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
