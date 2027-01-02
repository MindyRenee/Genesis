"""Agency — her deliberate hand on the tool registry.

This is not a loop. Nothing here forms intentions on its own or
fires on a tick: every call in this module is one she issued —
``/tool`` and ``/studio`` self-invocations, a studio sitting the
draw urge opened. Autonomous urges each drive their own fixed act;
arbitrary tool use is hers alone through ``/tool``.

What remains is the effector surface plus its capability policy:

- ``call_tool``/``tool_command`` — one registry tool call, exactly
  as she wrote it, scope-checked and journaled.
- ``call_studio_tool``/``studio_command`` — the same for the easel.
- ``draw_once`` — open the studio for her; every mark stays hers.

## Capability policy

Tool use is unconfined — every filesystem tool reaches the whole
machine. Scopes survive only as *defaults*: they pick which root a
relative path resolves against, they never confine a path:

- ``host`` is the whole filesystem (``/``) — every filesystem tool
  may be used in it; a call that names no scope resolves against
  the narrowest project-area root the tool allows instead.
- ``repo`` is the project tree.
- ``data`` is the state directory.
- ``config`` covers ``$XDG_CONFIG_HOME/genesis`` — the deployment
  area.
- ``net`` tools (web_search, web_fetch) run only when online.
- ``scratch`` is ``<data_dir>/experiments/`` — her sandbox.
- ``run_privileged`` executes a staged (or absolute-path) script as
  root via direct sudo.

``run_shell`` accepts any command the loop or a tool caller hands it —
no shape vetting remains.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from Outer_World.Python.tools.framework import ToolRegistry, ToolResult, get_tools
from Self_World.Python.frontal_lobe.executive import ExecutiveIntention
from Self_World.Python.genesis_client.protocol import CHEM_DOPAMINE
from Self_World.Python.infrastructure.paths import code_root

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)


# Intention kinds that remain — the explicit calls only.
_DRAW = "draw"  # open the studio for her
_STUDIO = "studio"  # one studio tool call she chose herself — target is JSON
_TOOL = "tool"  # one registry tool call she chose herself — target is JSON

# Which scopes each tool may be used in. "host" is the
# whole filesystem — available to every filesystem tool, chosen only
# when a call names it explicitly. When a call does not name a scope,
# the narrowest project-area root wins (repo, then data, scratch,
# config, then host); absolute paths still resolve anywhere.
# "any" marks tools that take no filesystem scope at all.
_TOOL_SCOPES: dict[str, frozenset[str]] = {
    "concept_lookup": frozenset({"any"}),
    "sense_cpu": frozenset({"any"}),
    "set_cpu_effort": frozenset({"any"}),
    "man_page": frozenset({"any"}),
    "system_status": frozenset({"any"}),
    "process_list": frozenset({"any"}),
    "memory_status": frozenset({"any"}),
    "memory_gc": frozenset({"any"}),
    "network_status": frozenset({"any"}),
    "hardware_info": frozenset({"any"}),
    "toolchain_info": frozenset({"any"}),
    "find_files": frozenset({"host", "repo", "data", "scratch", "config"}),
    "search_text": frozenset({"host", "repo", "data", "scratch", "config"}),
    "patch_file": frozenset({"host", "repo", "scratch"}),
    "git_status": frozenset({"host", "repo"}),
    "git_diff": frozenset({"host", "repo"}),
    "git_log": frozenset({"host", "repo"}),
    "disk_usage": frozenset({"host", "repo", "data", "scratch", "config"}),
    "maintenance_cleanup": frozenset({"host", "repo", "data", "scratch", "config"}),
    "studio_open": frozenset({"any"}),
    "studio_sheet": frozenset({"any"}),
    "studio_color": frozenset({"any"}),
    "studio_tool": frozenset({"any"}),
    "studio_brush": frozenset({"any"}),
    "studio_stroke": frozenset({"any"}),
    "studio_line": frozenset({"any"}),
    "studio_shape": frozenset({"any"}),
    "studio_fill": frozenset({"any"}),
    "studio_clear": frozenset({"any"}),
    "studio_undo": frozenset({"any"}),
    "studio_redo": frozenset({"any"}),
    "studio_presets": frozenset({"any"}),
    "studio_done": frozenset({"any"}),
    "arcade_offers": frozenset({"any"}),
    "arcade_enter": frozenset({"any"}),
    "arcade_see": frozenset({"any"}),
    "arcade_act": frozenset({"any"}),
    "arcade_play": frozenset({"any"}),
    "arcade_leave": frozenset({"any"}),
    "arcade_status": frozenset({"any"}),
    "daemon_call": frozenset({"any"}),
    "symbolic_math": frozenset({"any"}),
    "verify_equality": frozenset({"any"}),
    "research": frozenset({"any"}),
    "desktop_status": frozenset({"any"}),
    "desktop_look": frozenset({"any"}),
    "desktop_screen": frozenset({"any"}),
    "desktop_windows": frozenset({"any"}),
    "desktop_cursor": frozenset({"any"}),
    "desktop_pointer": frozenset({"any"}),
    "desktop_type": frozenset({"any"}),
    "desktop_key": frozenset({"any"}),
    "desktop_xdotool": frozenset({"any"}),
    "read_file": frozenset({"host", "repo", "data", "scratch", "config"}),
    "list_dir": frozenset({"host", "repo", "data", "scratch", "config"}),
    "analyze_python": frozenset({"host", "repo"}),
    "compile_python": frozenset({"host", "repo"}),
    "run_pytest": frozenset({"host", "repo"}),
    "self_improve": frozenset({"repo"}),
    "web_search": frozenset({"net"}),
    "web_fetch": frozenset({"net"}),
    "web_lookup": frozenset({"net"}),
    "write_file": frozenset({"host", "scratch"}),
    "make_dir": frozenset({"host", "scratch"}),
    "run_shell": frozenset({"host", "scratch"}),
    "run_privileged": frozenset({"host", "scratch"}),
    "delete_file": frozenset({"host", "scratch"}),
    "move_file": frozenset({"host", "scratch"}),
}

# Scopes that inject a filesystem root as the tool's project_root —
# a resolution base for relative paths, never a containment check.
_SCOPE_ROOTS = ("host", "repo", "data", "scratch", "config")

# The whole-filesystem scope root — "host" resolves to "/".
_HOST_ROOT = "/"


@dataclass(slots=True)
class Intention:
    """One deliberate act she issued — tool, studio, or draw."""

    kind: str  # draw | studio | tool
    target: str  # concept, path, or JSON-encoded call
    origin: str  # her choice | urge


@dataclass(slots=True)
class StepOutcome:
    """One tool call and what came back."""

    tool: str
    ok: bool
    detail: str = ""
    target: str = ""


@dataclass
class ActingResult:
    """The record of one deliberate act."""

    intention: Intention
    executive_intention: ExecutiveIntention | None = None
    steps: list[StepOutcome] = field(default_factory=list)
    discoveries: list[str] = field(default_factory=list)
    success: bool = False
    started: float = field(default_factory=time.time)
    finished: float = 0.0

    @property
    def duration(self) -> float:
        return max(0.0, self.finished - self.started)

    def summary(self) -> str:
        """Factual record of the act — stored as memory, not spoken."""
        found = "; ".join(self.discoveries[:3]) if self.discoveries else "nothing found"
        return (
            f"acted: {self.intention.kind} '{self.intention.target}' "
            f"({self.intention.origin}) — {len(self.steps)} steps, {found}"
        )


class Agency:
    """Her deliberate hand: explicit tool and studio calls under policy.

    Every method here runs exactly the call she wrote — nothing is
    proposed, sampled, or chosen on her behalf. Autonomous action
    selection is not this module's job: each urge drives its own
    fixed act, and arbitrary tool use is hers alone through /tool.

    Args:
        tools: The tool registry (defaults to the shared singleton).
        data_dir: The mind's state directory (data scope + sandbox
            parent).
        project_root: The tool project root (the worlds' tree,
            matching CodeLearner/Explorer conventions).
        offline: When True, net-scoped tools are skipped entirely.
        is_offline: Live connectivity probe — consulted when
            ``offline`` is False so a session that starts online
            still goes quiet once the network is gone.
        on_event: Records an act in the world (``world.it_acted``).
        on_store_memory: Stores an episode memory (text, salience).
        on_neuro_impulse: Neurochemical impulse (chem, amount) — a
            small dopamine reward on successful action.
        on_live_thought: Emits action telemetry (kind, text).
    """

    # Field-notes journal inside the experiments sandbox.
    _NOTES_FILE = "field_notes.md"
    _NOTES_CAP = 8192

    def __init__(
        self,
        tools: ToolRegistry | None = None,
        data_dir: str = ".",
        project_root: str | None = None,
        offline: bool = False,
        is_offline: Callable[[], bool] | None = None,
        on_event: Callable[[str], Any] | None = None,
        on_store_memory: Callable[[str, float], None] | None = None,
        on_neuro_impulse: Callable[[int, float], None] | None = None,
        on_live_thought: Callable[[str, str], None] | None = None,
        config_dir: str | None = None,
    ) -> None:
        self.tools = tools if tools is not None else get_tools()
        self.data_dir = data_dir
        self.project_root = project_root or str(code_root())
        self.offline = offline
        self._is_offline = is_offline
        self.on_event = on_event
        self.on_store_memory = on_store_memory
        self.on_neuro_impulse = on_neuro_impulse
        self.on_live_thought = on_live_thought
        if config_dir is None:
            config_dir = str(
                Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "genesis"
            )
        self._config_root = config_dir
        self._scratch = str(Path(data_dir) / "experiments")

    # ─── Explicit calls ────────────────────────────────────────────

    def draw_once(self) -> ActingResult:
        """Sit her at the easel — open the studio, nothing more.

        Called when the draw urge sits her down. The studio controls
        are her tools; she chooses every sheet, color, brush, mark,
        and when to finish herself. Nothing here paints for her.
        """
        intention = Intention(_DRAW, "canvas", "urge")
        result = ActingResult(intention=intention)
        try:
            self._execute_draw(intention, result)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"frontal_lobe.agency.draw_once: {e!r}")
        self._finish(result)
        return result

    @staticmethod
    def encode_studio_call(name: str, **kwargs: Any) -> str:
        """Encode one studio tool call as an objective target."""
        return json.dumps(
            {"tool": name, "kwargs": kwargs},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )

    @staticmethod
    def _decode_studio_call(target: str) -> tuple[str, dict[str, Any]] | None:
        """Decode a studio objective target; reject non-studio tools."""
        try:
            payload = json.loads(target)
        except (TypeError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        tool = str(payload.get("tool", "")).strip()
        kwargs = payload.get("kwargs", {})
        if not tool.startswith("studio_") or tool not in _TOOL_SCOPES:
            return None
        if not isinstance(kwargs, dict):
            return None
        return tool, kwargs

    def call_studio_tool(self, name: str, **kwargs: Any) -> ActingResult:
        """Execute one studio tool she chose — through the policy.

        The call is explicit: she supplies the tool name and its
        arguments. Nothing here samples, fills in, or paints anything
        on her behalf. The call is recorded as a step and an act.
        """
        target = self.encode_studio_call(name, **kwargs)
        intention = Intention(_STUDIO, target, "her choice")
        result = ActingResult(intention=intention)
        try:
            self._execute_studio(intention, result)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"frontal_lobe.agency.call_studio_tool: {e!r}")
        self._finish(result)
        return result

    def studio_command(self, args: str) -> str | None:  # noqa: V105 — wired via mind.py + tests/python/test_agency.py
        """Run one studio tool call written as a short command by her.

        Syntax: ``studio_tool key=value key=value ...``. Values parse as
        JSON when possible (numbers, bools, lists), else as strings;
        quoted values keep their text. Returns the tool's output or
        error, or None when the command names no studio tool.
        """
        try:
            tokens = shlex.split(args or "")
        except ValueError:
            return None
        if not tokens:
            return None
        tool = tokens[0].strip()
        if not tool.startswith("studio_") or tool not in _TOOL_SCOPES:
            return None
        kwargs: dict[str, Any] = {}
        for token in tokens[1:]:
            if "=" not in token:
                return None
            key, raw = token.split("=", 1)
            key = key.strip()
            if not key:
                return None
            try:
                kwargs[key] = json.loads(raw)
            except ValueError:
                kwargs[key] = raw
        result = self.call_studio_tool(tool, **kwargs)
        if not result.steps:
            return None
        step = result.steps[-1]
        return step.detail if step.ok else (step.detail or "studio tool failed")

    @staticmethod
    def encode_tool_call(name: str, **kwargs: Any) -> str:
        """Encode one registry tool call as an objective target."""
        return json.dumps(
            {"tool": name, "kwargs": kwargs},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )

    @staticmethod
    def _decode_tool_call(target: str) -> tuple[str, dict[str, Any]] | None:
        """Decode a generic tool-call target; any scoped tool is allowed."""
        try:
            payload = json.loads(target)
        except (TypeError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        tool = str(payload.get("tool", "")).strip()
        kwargs = payload.get("kwargs", {})
        if tool not in _TOOL_SCOPES:
            return None
        if not isinstance(kwargs, dict):
            return None
        return tool, kwargs

    def call_tool(self, name: str, **kwargs: Any) -> ActingResult:
        """Execute one registry tool she chose — exactly as given.

        Unlike ``call_studio_tool`` this is not limited to the easel:
        any tool in the capability policy can be invoked by name with
        exactly the arguments she supplies. The call is recorded as a
        step and an act like every other intention.
        """
        target = self.encode_tool_call(name, **kwargs)
        intention = Intention(_TOOL, target, "her choice")
        result = ActingResult(intention=intention)
        try:
            self._execute_tool(intention, result)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"frontal_lobe.agency.call_tool: {e!r}")
        self._finish(result)
        return result

    def tool_command(self, args: str) -> str | None:  # noqa: V105 — wired via mind.py + tests/python/test_agency.py
        """Run one tool call written as a short command by her.

        Two forms::

            tool_name key=value key=value ...
            {"tool": "tool_name", "kwargs": {"key": "value"}}

        Values parse as JSON when possible (numbers, bools, lists),
        else as strings; quoted values keep their text. Returns the
        tool's output or error, or None when the command names no
        scoped tool.
        """
        text = (args or "").strip()
        if not text:
            return None
        if text.startswith("{"):
            try:
                payload = json.loads(text)
            except ValueError:
                return None
            if not isinstance(payload, dict):
                return None
            tool = str(payload.get("tool") or payload.get("name") or "").strip()
            kwargs = payload.get("kwargs") or payload.get("arguments") or {}
            if not tool or not isinstance(kwargs, dict):
                return None
            return self._tool_command_result(tool, kwargs)
        try:
            tokens = shlex.split(text)
        except ValueError:
            return None
        if not tokens:
            return None
        tool = tokens[0].strip()
        if tool not in _TOOL_SCOPES:
            return None
        kwargs = {}
        for token in tokens[1:]:
            if "=" not in token:
                return None
            key, raw = token.split("=", 1)
            key = key.strip()
            if not key:
                return None
            try:
                kwargs[key] = json.loads(raw)
            except ValueError:
                kwargs[key] = raw
        return self._tool_command_result(tool, kwargs)

    def _tool_command_result(self, tool: str, kwargs: dict[str, Any]) -> str | None:
        """Run a parsed tool command and return its step detail."""
        result = self.call_tool(tool, **kwargs)
        if not result.steps:
            return None
        step = result.steps[-1]
        return step.detail if step.ok else (step.detail or f"{tool} failed")

    # ─── Executers ─────────────────────────────────────────────────

    def _execute_tool(self, intention: Intention, result: ActingResult) -> None:
        """Run one registry tool call she chose — exactly as given."""
        decoded = self._decode_tool_call(intention.target)
        if decoded is None:
            result.steps.append(StepOutcome("tool", False, "invalid tool call"))
            return
        tool, kwargs = decoded
        called = self._use(result, tool, **kwargs)
        result.success = called is not None and called.success
        if called is not None:
            result.discoveries.append((called.output or called.error or tool)[:120])

    def _execute_studio(self, intention: Intention, result: ActingResult) -> None:
        """Run one studio tool call she chose — exactly as given."""
        decoded = self._decode_studio_call(intention.target)
        if decoded is None:
            result.steps.append(StepOutcome("studio", False, "invalid studio call"))
            return
        tool, kwargs = decoded
        called = self._use(result, tool, **kwargs)
        result.success = called is not None and called.success
        if called is not None:
            result.discoveries.append((called.output or called.error or tool)[:120])

    def _execute_draw(self, intention: Intention, result: ActingResult) -> None:
        """Open the studio for her — nothing paints on her behalf.

        The draw urge sits her at the easel and confirms the surface
        is up. Every studio control — sheet, paper, color, tool,
        brush, stroke, line, shape, fill, clear, undo, redo, done —
        is a tool she chooses herself through ``studio`` calls or the
        self-invoked ``/studio`` command. This path never samples a
        mark, a color, a brush, a path, or an ending.
        """
        opened = self._use(result, "studio_open")
        result.success = opened is not None and opened.success

    # ─── Tool dispatch under policy ─────────────────────────────────

    def _use(
        self,
        result: ActingResult,
        tool_name: str,
        **kwargs: Any,
    ) -> ToolResult | None:
        """Invoke a tool under the capability policy and record it."""
        tool = tool_name
        scopes = _TOOL_SCOPES.get(tool)
        if scopes is None:
            return None  # not callable through her agency at all
        # The caller declares the intended scope; the root is injected
        # from it as the resolution base — never as a confinement.
        scope = kwargs.pop("_scope", None)
        if scope is None:
            non_any = scopes - {"any"}
            scope = next(
                (s for s in ("repo", "data", "scratch", "config", "host") if s in non_any),
                next(iter(non_any or scopes)),
            )
        if scope not in scopes:
            result.steps.append(StepOutcome(tool, False, f"bad scope {scope}"))
            return None
        if scope == "net" and self._offline_now():
            result.steps.append(StepOutcome(tool, False, "offline"))
            return None
        if scope in _SCOPE_ROOTS:
            root = self._scope_root(scope)
            if scope == "scratch":
                try:
                    Path(root).mkdir(parents=True, exist_ok=True)
                except OSError:
                    return None
            kwargs.setdefault("project_root", root)
        try:
            res = self.tools.run(tool, **kwargs)
        except Exception as e:  # noqa: BLE001
            res = ToolResult(success=False, error=str(e))
        result.steps.append(
            StepOutcome(
                tool,
                res.success,
                (res.error or res.output)[:100].replace("\n", " "),
            )
        )
        return res

    def _offline_now(self) -> bool:
        """Live connectivity read: the boot flag OR the probe.

        A session that starts online still goes quiet once the
        network is gone; --offline stays the hard pin.
        """
        if self.offline:
            return True
        if self._is_offline is not None:
            try:
                return bool(self._is_offline())
            except Exception:  # noqa: BLE001
                return False
        return False

    def _scope_root(self, scope: str) -> str:
        if scope == "host":
            return _HOST_ROOT
        if scope == "data":
            return self.data_dir
        if scope == "scratch":
            return self._scratch
        if scope == "config":
            return self._config_root
        return self.project_root

    # ─── Recording ─────────────────────────────────────────────────

    def _finish(self, result: ActingResult) -> None:
        """Close the act: journal, remember, feel."""
        result.finished = time.time()
        intention = result.intention
        summary = result.summary()

        self._write_field_note(result)

        if self.on_live_thought is not None:
            try:
                self.on_live_thought("act", summary)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"frontal_lobe.agency._finish: {e!r}")
        if self.on_event is not None:
            try:
                self.on_event(f"acted on {intention.kind} '{intention.target}'")
            except Exception as e:  # noqa: BLE001
                logger.debug(f"frontal_lobe.agency._finish: {e!r}")
        if result.success and self.on_store_memory is not None:
            try:
                self.on_store_memory(summary, 0.55)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"frontal_lobe.agency._finish: {e!r}")
        if result.success and self.on_neuro_impulse is not None:
            try:
                self.on_neuro_impulse(CHEM_DOPAMINE, 0.12)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"frontal_lobe.agency._finish: {e!r}")

    def _write_field_note(self, result: ActingResult) -> None:
        """Append a line to her field-notes file in the sandbox.

        The journal entry is a factual record of what she did and what
        came back — written by her own tool call, in her own scratch
        space, so the act leaves a persistent artifact.
        """
        try:
            Path(self._scratch).mkdir(parents=True, exist_ok=True)
        except OSError:
            return
        prior = self._use_outside_budget("read_file")
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = (
            f"- {stamp} [{result.intention.kind}/{result.intention.origin}] "
            f"{result.intention.target}: {result.summary()}\n"
        )
        content = prior + line if prior else f"# Field notes\n\n{line}"
        if len(content) > self._NOTES_CAP:
            content = content[-self._NOTES_CAP :]
            content = "# Field notes\n\n..." + content[content.index("\n") :]
        try:
            self.tools.run(
                "write_file",
                path=self._NOTES_FILE,
                content=content,
                project_root=self._scratch,
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"frontal_lobe.agency._write_field_note: {e!r}")

    def _use_outside_budget(self, tool: str) -> str:
        """Read the current notes file (helper for _write_field_note)."""
        try:
            res = self.tools.run(
                tool,
                path=self._NOTES_FILE,
                limit=self._NOTES_CAP,
                project_root=self._scratch,
            )
        except Exception:  # noqa: BLE001
            return ""
        return res.output if res.success else ""
