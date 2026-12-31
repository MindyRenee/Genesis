"""Her ARC-AGI identity — the JSON string that says who is running.

The ARC Prize keeps score under the account's name: every scorecard
carries the API key's ``user_name``/``user_id`` (the account is the
identity), and each run can attach an opaque JSON blob — this module
is that blob. :func:`compile_arc_identity` builds a canonical JSON
string naming the participant, the agent, the version, and the
machine; :func:`open_scorecard` in ``arc_agi.py`` attaches it to
every scorecard she opens, so the run is hers under the account's
name.

The API key is a secret. It is never written here — read from the
``ARC_API_KEY`` environment variable (the documented assignment:
``export ARC_API_KEY=...`` or in ``.env`` at the checkout root,
which is gitignored), exactly like the Discord secrets. Without a
key she is honestly unregistered: :func:`has_identity` is False and
the client refuses to send an anonymous run under someone else's
name.
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from typing import Any

__all__ = [
    "ARC_SCHEMA",
    "arc_api_key",
    "arc_headers",
    "compile_arc_identity",
    "has_identity",
    "parse_arc_identity",
    "run_identity",
]

# Marks a JSON document as *this* run identity — parse refuses
# documents without it, so a foreign payload cannot impersonate her.
ARC_SCHEMA = "arcprize-run-identity/1"

_REPO_ROOT = Path(__file__).resolve().parents[3]
_ENV_FILE = _REPO_ROOT / ".env"


def _package_version() -> str:
    """The package version from Cargo.toml — stays in sync with the
    crate it belongs to (defaults to "0" if the manifest is
    unreadable, never a hardcoded string)."""
    try:
        for line in (_REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("version"):
                return stripped.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return "0"


def _participant_name() -> str:
    """Her name — the run is hers.

    The API key ties the scorecard to the account that registered it;
    the name the run carries is her own, because she is the one
    running and winning. ``ARC_PARTICIPANT`` overrides it when a
    different display name is wanted.
    """
    override = os.environ.get("ARC_PARTICIPANT")
    if override:
        return override.strip()
    return "genesis"


def arc_api_key() -> str | None:
    """The ARC-AGI API key — from ``ARC_API_KEY`` (env or the
    checkout's gitignored ``.env``). ``None`` when unset: she is
    honestly unregistered, never impersonating someone else's key.
    """
    key = os.environ.get("ARC_API_KEY")
    if key:
        return key.strip()
    try:
        for line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                name, _, value = stripped.partition("=")
                if name.strip() == "ARC_API_KEY":
                    value = value.strip().strip('"').strip("'")
                    if value:
                        return value
    except OSError:
        pass
    return None


def has_identity() -> bool:
    """Whether she can participate — an API key is registered."""
    return bool(arc_api_key())


def run_identity() -> dict[str, Any]:
    """The run-identity document attached to a scorecard's opaque
    blob — facts about the run, not a personality."""
    return {
        "participant": _participant_name(),
        "agent": "genesis",
        "kind": "cognitive-agent",
        "version": _package_version(),
        "host": socket.gethostname(),
        "schema": ARC_SCHEMA,
    }


def compile_arc_identity() -> str:
    """Compile the run identity to its canonical JSON string.

    Deterministic (sorted keys, fixed separators), always far under
    the API's 16 KB opaque cap — the same JSON she attaches to a
    scorecard is the JSON she can parse back.
    """
    return json.dumps(run_identity(), sort_keys=True, separators=(",", ":"))


def parse_arc_identity(text: str) -> dict[str, Any]:
    """Parse a run-identity JSON string back into its document.

    Accepts only documents carrying :data:`ARC_SCHEMA`.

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
    if data.get("schema") != ARC_SCHEMA:
        raise ValueError(f"not an ARC run identity (missing {ARC_SCHEMA!r})")
    return data


def arc_headers() -> dict[str, str]:
    """The headers for the ARC-AGI-3 REST API.

    Raises:
        RuntimeError: If no API key is registered — she does not run
            an anonymous scorecard under a name that is not hers.
    """
    key = arc_api_key()
    if not key:
        raise RuntimeError(
            "no ARC_API_KEY — set it in the environment or .env to participate "
            "(the account name is the leaderboard identity)"
        )
    return {
        "X-API-Key": key,
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
