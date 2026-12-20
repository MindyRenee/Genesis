"""The machine engine — ``src/math`` reached over IPC.

The parietal faculty's Python half holds the words: parsing what a
question means, formatting the answer, exact arithmetic where the
input is exact (``Fraction`` throughout the text faculties). This
module is the other half of the same split the crate docs name —
"Rust computes; the mind speaks": the daemon's ``MATH_EVAL``
command evaluates one registered op per request and returns a typed
value.

The channel is *advisory*, never authoritative: when the daemon is
absent, predates the command, or rejects the arguments, callers get
``("unavailable" | "unknown_op" | "bad_args", None)`` and keep their
own computation. A mind without a body still does math — it just
doesn't get the machine's speed.

Bind a client once at startup (the mind does this); tests inject a
fake. With no binding, the engine lazily connects to the default
daemon socket.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

_DEFAULT_SOCK = os.path.expanduser("~/.local/share/genesis/genesis.sock")

_client: Any | None = None
_client_tried = False


def bind_client(client: Any) -> None:
    """Give the engine the mind's ``GenesisClient`` (or a fake)."""
    global _client, _client_tried
    _client = client
    _client_tried = True


def _get_client() -> Any | None:
    """The bound client, else a lazy connection to the default socket."""
    global _client, _client_tried
    if _client is not None:
        return _client
    if _client_tried:
        return None
    _client_tried = True
    sock = os.environ.get("GENESIS_SOCK", _DEFAULT_SOCK)
    if not Path(sock).exists():
        return None
    try:
        from genesis_client import GenesisClient

        _client = GenesisClient(sock, request_timeout=10.0)
    except (ImportError, OSError, ValueError):
        _client = None
    return _client


def machine_eval(op: str, *args: Any) -> tuple[str, Any]:
    """Evaluate ``op`` on the body's machine.

    ``op`` is ``"module.function"`` — see the registry in
    ``src/math/eval.rs`` (``number_theory.*``, ``combinatorics.*``,
    ``linear_algebra.*``, ``geometry.*``, ``trig.*``,
    ``complex_analysis.*``, and the data-driven ``real_analysis.*``
    ops). Returns the client's ``(status, value)`` pair:

    - ``("ok", value)`` — computed; ``value`` may be ``None`` for a
      mathematically empty result.
    - ``("unknown_op", None)`` — the daemon doesn't know the op.
    - ``("bad_args", None)`` — the arguments don't fit the op.
    - ``("unavailable", None)`` — no daemon, or it predates the
      command.
    """
    client = _get_client()
    if client is None:
        return ("unavailable", None)
    return client.math_eval(op, *args)


def machine_available() -> bool:
    """Whether the machine engine answers — a cheap liveness probe."""
    status, _ = machine_eval("number_theory.gcd", 12, 18)
    return status == "ok"
