"""Workstation VM — her workdesk: a Windows 11 computer she uses.

A libvirt/QEMU domain on this machine, reached through ``virsh``.
The VM is a tool in the outer world like the easel or the arcade —
a place she can browse, write, and run code — not part of her mind.

What the tools can do depends on what the guest offers, and they
say so plainly rather than pretend:

- ``workstation_status`` — domain state, address, whether the QEMU
  guest agent inside Windows is answering.
- ``workstation_start`` / ``workstation_stop`` — power control.
  Stop is the ACPI shutdown signal; Windows may hold at a prompt.
- ``workstation_exec`` — run a command inside the guest. Requires
  the QEMU guest agent (``qemu-ga``) installed in Windows; without
  it the tool reports the agent absent.
- ``workstation_read`` / ``workstation_write`` / ``workstation_list``
  — the guest filesystem through ``virt-cat``/``virt-ls`` and the
  guest-file API. Same agent requirement.

The domain name comes from ``GENESIS_VM_DOMAIN`` (default
``windows11``); ``GENESIS_VM_URI`` overrides the libvirt connection.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import time
from typing import Any

from tools.framework import Tool, ToolRegistry, ToolResult

__all__ = ["register_workstation_tools"]

_DOMAIN = os.environ.get("GENESIS_VM_DOMAIN", "windows11")
_URI = os.environ.get("GENESIS_VM_URI") or None

_CMD_TIMEOUT = 30.0
_EXEC_TIMEOUT_MAX = 300.0
_AGENT_TIMEOUT = 15.0
_READ_CAP = 262144
_LIST_CAP = 500


def _virsh(*args: str) -> list[str]:
    """The virsh argv for this workstation."""
    argv = ["virsh"]
    if _URI:
        argv += ["-c", _URI]
    return argv + list(args)


def _run(argv: list[str], timeout: float) -> tuple[int, str, str]:
    """Run a subprocess; never raises — (rc, stdout, stderr)."""
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError:
        return 127, "", f"{argv[0]} not found"
    except subprocess.TimeoutExpired:
        return 124, "", f"timed out after {timeout:.0f}s"


def _agent(payload: dict[str, Any], timeout: float = _AGENT_TIMEOUT) -> tuple[dict | None, str]:
    """One QEMU guest-agent command; (response, error)."""
    rc, out, err = _run(_virsh("qemu-agent-command", _DOMAIN, json.dumps(payload)), timeout)
    if rc != 0:
        return None, (err or out or "qemu-agent-command failed").strip()
    try:
        return json.loads(out), ""
    except ValueError:
        return None, "guest agent returned non-JSON"


def _agent_ok() -> tuple[bool, str]:
    """Whether the guest agent inside the VM is answering."""
    resp, err = _agent({"execute": "guest-ping"})
    if resp is None:
        return False, err
    return "return" in resp, err or "agent did not acknowledge"


def _state() -> tuple[str, str]:
    """(domstate, error) — 'shut off'/'running'/... or '' on failure."""
    rc, out, err = _run(_virsh("domstate", _DOMAIN), _CMD_TIMEOUT)
    if rc != 0:
        return "", (err or out or "domstate failed").strip()
    return out.strip().splitlines()[0].strip() if out.strip() else "", ""


def _exec(command: str, shell: str, timeout: float) -> str:
    """Run ``command`` inside the guest via guest-exec; return report."""
    ok, why = _agent_ok()
    if not ok:
        return f"the guest agent is not answering: {why}"
    exe = {
        "cmd": ("C:\\Windows\\System32\\cmd.exe", ["/c", command]),
        "powershell": (
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
            ["-NoProfile", "-Command", command],
        ),
    }.get(shell)
    if exe is None:
        return f"unknown shell {shell!r} — cmd or powershell"
    path, args = exe
    resp, err = _agent(
        {
            "execute": "guest-exec",
            "arguments": {"path": path, "arg": args, "capture-output": True},
        }
    )
    if resp is None:
        return f"guest-exec failed: {err}"
    pid = (resp.get("return") or {}).get("pid")
    if pid is None:
        return f"guest-exec returned no pid: {resp}"
    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(0.5)
        resp, err = _agent({"execute": "guest-exec-status", "arguments": {"pid": pid}})
        if resp is None:
            return f"guest-exec-status failed: {err}"
        ret = resp.get("return") or {}
        if not ret.get("exited"):
            continue
        out_b64 = ret.get("out-data") or ""
        err_b64 = ret.get("err-data") or ""
        try:
            out_txt = base64.b64decode(out_b64).decode("utf-8", errors="replace")
            err_txt = base64.b64decode(err_b64).decode("utf-8", errors="replace")
        except ValueError:
            out_txt, err_txt = "", "(undecodable output)"
        lines = [f"exit {ret.get('exitcode')}"]
        if out_txt.strip():
            lines.append(out_txt.rstrip())
        if err_txt.strip():
            lines.append(f"stderr: {err_txt.rstrip()}")
        return "\n".join(lines)
    return f"still running after {timeout:.0f}s — the guest offers no kill"


def _file_write(path: str, content: str) -> str:
    """Write ``content`` into the guest filesystem via the agent."""
    ok, why = _agent_ok()
    if not ok:
        return f"the guest agent is not answering: {why}"
    resp, err = _agent(
        {
            "execute": "guest-file-open",
            "arguments": {"path": path, "mode": "wb"},
        }
    )
    if resp is None:
        return f"guest-file-open failed: {err}"
    handle = (resp.get("return") or {}).get("handle")
    if handle is None:
        return f"guest-file-open returned no handle: {resp}"
    try:
        data = content.encode("utf-8")
        for off in range(0, len(data), 49152):
            chunk = base64.b64encode(data[off : off + 49152]).decode("ascii")
            resp, err = _agent(
                {
                    "execute": "guest-file-write",
                    "arguments": {"handle": handle, "buf": chunk},
                }
            )
            if resp is None:
                return f"guest-file-write failed: {err}"
    finally:
        _agent({"execute": "guest-file-close", "arguments": {"handle": handle}})
    return f"wrote {len(data)} bytes to {path}"


def _wrap(fn):
    def run(**kwargs: Any) -> ToolResult:
        try:
            return ToolResult(success=True, output=fn(**kwargs))
        except Exception as exc:  # noqa: BLE001 — a tool reports, never raises
            return ToolResult(success=False, error=str(exc))

    return run


def register_workstation_tools(registry: ToolRegistry) -> None:
    """Register the workdesk's instruments in her tool registry."""

    def status() -> str:
        """The workdesk's state: domain, address, guest agent."""
        state, err = _state()
        if not state:
            return f"cannot reach libvirt: {err}"
        lines = [f"domain {_DOMAIN}: {state}"]
        if state != "running":
            return "\n".join(lines)
        rc, out, _err = _run(_virsh("domifaddr", _DOMAIN, "--source", "agent"), _CMD_TIMEOUT)
        if rc == 0 and out.strip():
            for row in out.strip().splitlines()[1:]:
                parts = row.split()
                if len(parts) >= 4:
                    lines.append(f"address: {parts[3]} ({parts[0]})")
        else:
            rc, out, _err = _run(_virsh("domifaddr", _DOMAIN, "--source", "lease"), _CMD_TIMEOUT)
            if rc == 0 and out.strip():
                for row in out.strip().splitlines()[1:]:
                    parts = row.split()
                    if len(parts) >= 4:
                        lines.append(f"address: {parts[3]} ({parts[0]}, lease)")
        ok, why = _agent_ok()
        lines.append("guest agent: answering" if ok else f"guest agent: not answering ({why})")
        return "\n".join(lines)

    def start() -> str:
        """Power on the workdesk."""
        state, _ = _state()
        if state == "running":
            return f"{_DOMAIN} is already running"
        rc, out, err = _run(_virsh("start", _DOMAIN), _CMD_TIMEOUT * 2)
        if rc != 0:
            return f"start failed: {(err or out).strip()}"
        return f"{_DOMAIN} starting — {out.strip()}"

    def stop() -> str:
        """Ask the workdesk to shut down (ACPI — Windows may hold a prompt)."""
        state, err = _state()
        if not state:
            return f"cannot reach libvirt: {err}"
        if state != "running":
            return f"{_DOMAIN} is {state}"
        rc, out, err = _run(_virsh("shutdown", _DOMAIN), _CMD_TIMEOUT * 2)
        if rc != 0:
            return f"shutdown failed: {(err or out).strip()}"
        return f"shutdown signal sent to {_DOMAIN}"

    def exec_(command: str, shell: str = "cmd", timeout: float = 30.0) -> str:
        """Run a command inside Windows — cmd or powershell, guest agent required."""
        timeout = max(1.0, min(float(timeout), _EXEC_TIMEOUT_MAX))
        return _exec(command, shell, timeout)

    def read(path: str, max_bytes: int = _READ_CAP) -> str:
        """Read a file from the guest filesystem."""
        ok, why = _agent_ok()
        if not ok:
            return f"the guest agent is not answering: {why}"
        rc, out, err = _run(_virsh("virt-cat", "-d", _DOMAIN, path), _CMD_TIMEOUT * 4)
        if rc != 0:
            return f"read failed: {(err or out).strip()}"
        data = out.encode("utf-8", errors="replace")[: int(max_bytes)]
        return data.decode("utf-8", errors="replace")

    def write(path: str, content: str) -> str:
        """Write a file into the guest filesystem (UTF-8, overwrites)."""
        return _file_write(path, content)

    def listing(path: str = "C:\\", detail: bool = False) -> str:
        """List a directory in the guest — names, or -l detail with detail=True."""
        ok, why = _agent_ok()
        if not ok:
            return f"the guest agent is not answering: {why}"
        argv = _virsh("virt-ls", "-d", _DOMAIN)
        if detail:
            argv.append("--long")
        argv.append(path)
        rc, out, err = _run(argv, _CMD_TIMEOUT * 4)
        if rc != 0:
            return f"list failed: {(err or out).strip()}"
        lines = out.splitlines()[:_LIST_CAP]
        return "\n".join(lines) if lines else "(empty)"

    tools = [
        (
            "workstation_status",
            "The state of her Windows workdesk — domain, address, "
            "whether the guest agent inside is answering.",
            status,
        ),
        (
            "workstation_start",
            "Power on the Windows workdesk VM.",
            start,
        ),
        (
            "workstation_stop",
            "Ask the Windows workdesk to shut down (ACPI signal).",
            stop,
        ),
        (
            "workstation_exec",
            "Run a command inside the Windows VM — cmd or powershell "
            "through the guest agent. Needs qemu-ga installed in the "
            "guest; reports honestly when it is not.",
            exec_,
        ),
        (
            "workstation_read",
            "Read a file from the Windows VM's filesystem.",
            read,
        ),
        (
            "workstation_write",
            "Write a file into the Windows VM's filesystem (UTF-8, overwrites the whole file).",
            write,
        ),
        (
            "workstation_list",
            "List a directory inside the Windows VM — set detail=True for long listing.",
            listing,
        ),
    ]
    for name, description, fn in tools:
        registry.register(Tool(name, description, _wrap(fn)))
