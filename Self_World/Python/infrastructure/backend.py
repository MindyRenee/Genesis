"""Backend — the daemon's TCP surface, mirrored from ``infrastructure/backend.rs``.

The daemon's canonical control plane is the Unix socket
(``~/.local/share/genesis/genesis.sock``). The Rust side also listens
on TCP — same protocol, same handshake, same commands — for consumers
a filesystem path cannot reach. This module resolves *where* that
listener is, computing the identical answer the Rust side computes so
either half can find the port without a config file.

## Access control

The Unix socket is ``srwx------`` — owner-only. TCP has no filesystem
to lean on, and ``SO_PEERCRED`` reports nothing useful on TCP (uid
``-1``, measured on this host). So the daemon draws the same boundary
with a capability: at startup it writes a random token to
``<data-dir>/backend.token`` — inside the same owner-private directory
the socket lives in — and every TCP client must present that token as
the first line on the wire, before the protocol handshake. Possession
of the token *is* the permission; the data directory's own permissions
guard it. A wrong or missing token closes the connection before a
single protocol byte is served.

## Address

``GENESIS_BACKEND_BIND`` sets the bind address (default ``127.0.0.1``)
and ``GENESIS_BACKEND_PORT`` the port. Unset, the port derives from
the machine's own identity — FNV-1a over ``/etc/machine-id``
(hostname fallback) folded into 20000–29999 — stable per machine,
below the ephemeral range. ``GENESIS_BACKEND=off`` disables the
listener; the Unix socket is unaffected either way.
"""

from __future__ import annotations

import os
from pathlib import Path

BIND_ENV = "GENESIS_BACKEND_BIND"
PORT_ENV = "GENESIS_BACKEND_PORT"
ENABLE_ENV = "GENESIS_BACKEND"

_DEFAULT_BIND = "127.0.0.1"
_PORT_BASE = 20_000
_PORT_SPAN = 10_000

_DISABLED = {"0", "off", "false", "no", "disabled"}


def _fnv1a64(data: bytes) -> int:
    """FNV-1a 64 — small, stable, identical to the Rust mirror."""
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def _machine_key() -> bytes:
    """The machine's stable identity seed — same order as the Rust side."""
    for path in ("/etc/machine-id", "/var/lib/dbus/machine-id", "/etc/hostname"):
        try:
            text = Path(path).read_text().strip()
        except OSError:
            continue
        if text:
            return text.encode()
    return b"genesis"


def default_port() -> int:
    """The port this machine listens on when none is pinned."""
    return _PORT_BASE + _fnv1a64(_machine_key()) % _PORT_SPAN


def listen_addr(
    enable_env: str | None = None,
    bind_env: str | None = None,
    port_env: str | None = None,
    *,
    port_seed: int | None = None,
) -> tuple[str, int] | None:
    """Resolve the backend endpoint as ``(host, port)``, or ``None``.

    Pure over its arguments so the rule is testable without mutating
    process-wide environment state — the same discipline as
    ``data_dir.resolve``. ``listen_addr()`` with no arguments reads
    the process environment.
    """
    enable = os.environ.get(ENABLE_ENV) if enable_env is None else enable_env
    if enable is not None and enable.strip().lower() in _DISABLED:
        return None
    bind = os.environ.get(BIND_ENV) if bind_env is None else bind_env
    host = bind.strip() if bind and bind.strip() else _DEFAULT_BIND
    port_raw = os.environ.get(PORT_ENV) if port_env is None else port_env
    if port_raw is not None and port_raw.strip():
        try:
            port = int(port_raw.strip())
        except ValueError:
            return None
    else:
        port = default_port() if port_seed is None else port_seed
    if not (0 <= port <= 65535):
        return None
    return host, port


def backend_addr() -> tuple[str, int] | None:
    """The daemon's TCP endpoint from the live environment."""
    return listen_addr()


# ─────────────────────────────────────────────────────────────────
#  Capability token
# ─────────────────────────────────────────────────────────────────


def token_path(data_dir: str | Path) -> Path:
    """Where the backend token lives — inside the data directory,
    whose own permissions already guard everything else she owns."""
    return Path(data_dir) / "backend.token"


def read_token(data_dir: str | Path) -> str | None:
    """Read the backend token without minting one — the client side.

    ``None`` when absent or unreadable; the connection will simply
    fail authentication, which is the correct outcome for a missing
    capability. The daemon mints the file via
    ``infrastructure.backend.ensure_token`` on the Rust side.
    """
    try:
        token = token_path(data_dir).read_text().strip()
    except OSError:
        return None
    return token or None


def token_line(token: str) -> bytes:
    """The exact bytes a client must send as its first line — kept in
    one place so neither side can drift from the other's framing."""
    return token.encode() + b"\n"
