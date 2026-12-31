"""Her web identity — the JSON string she presents on the web.

Every request she makes identifies her. The User-Agent stays the
owner's browser UA (sites treat her like the person whose machine she
lives on, and blocking a bot signature would block her research);
this module is the other half — a canonical JSON string that says who
is actually asking. It is compiled deterministically
(:func:`compile_web_identity`) and carried on her web requests as the
``X-Genesis-Identity`` header, and she can parse it back
(:func:`parse_web_identity`) — the same JSON she sends is the JSON she
reads, so her web identity is data she holds and can reason about, not
a fixed blob.

The identity is facts about the process, not a personality: name,
kind, the package version, and the machine's own host and user (the
same owner-context the User-Agent carries). Nothing here is a
template for what she says or thinks.
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from typing import Any

__all__ = [
    "IDENTITY_HEADER",
    "IDENTITY_SCHEMA",
    "compile_web_identity",
    "identity_header",
    "parse_web_identity",
    "web_identity",
]

# The header that carries the identity string on her requests.
IDENTITY_HEADER = "X-Genesis-Identity"
# Marks a JSON document as *this* identity — parse refuses documents
# without it, so a foreign payload cannot impersonate her identity.
IDENTITY_SCHEMA = "genesis-web-identity/1"

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _package_version() -> str:
    """The package version from Cargo.toml — the identity's version
    stays in sync with the crate it belongs to (defaults to "0" if
    the manifest is unreadable, never a hardcoded string)."""
    try:
        for line in (_REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("version"):
                return stripped.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return "0"


def web_identity() -> dict[str, Any]:
    """The identity document — facts about the process, not a self.

    ``host`` and ``user`` are the machine's own (the same owner-context
    the User-Agent carries), so the JSON string identifies the exact
    process that made the request without pretending to be a person.
    """
    return {
        "name": "genesis",
        "kind": "cognitive-agent",
        "version": _package_version(),
        "host": socket.gethostname(),
        "user": os.environ.get("USER") or os.environ.get("USERNAME") or "",
        "schema": IDENTITY_SCHEMA,
    }


def compile_web_identity() -> str:
    """Compile her web identity to its canonical JSON string.

    Deterministic: keys sorted, separators fixed, no trailing
    whitespace — compiling twice yields the identical string, so the
    identity is comparable and hashable across requests and runs.
    """
    return json.dumps(web_identity(), sort_keys=True, separators=(",", ":"))


def parse_web_identity(text: str) -> dict[str, Any]:
    """Parse a web identity JSON string back into its document.

    Accepts only documents carrying :data:`IDENTITY_SCHEMA` — a
    foreign JSON payload is not her identity, and saying otherwise
    would be impersonation.

    Raises:
        ValueError: If the text is not JSON, not an object, or lacks
            the identity schema tag.
    """
    try:
        data = json.loads(text)
    except (TypeError, json.JSONDecodeError) as e:
        raise ValueError(f"not a JSON document: {e!r}") from e
    if not isinstance(data, dict):
        raise ValueError("identity must be a JSON object")
    if data.get("schema") != IDENTITY_SCHEMA:
        raise ValueError(f"not a genesis web identity (missing {IDENTITY_SCHEMA!r})")
    return data


def identity_header() -> tuple[str, str]:
    """The header to send with a web request: (name, identity string)."""
    return IDENTITY_HEADER, compile_web_identity()
