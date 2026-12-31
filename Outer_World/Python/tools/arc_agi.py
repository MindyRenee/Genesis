"""ARC-AGI-3 client — her participation path, under her own name.

The ARC Prize keeps score under the account's name: the REST API
(``https://three.arcprize.org``) authenticates with the ``X-API-Key``
issued from the web console, and every scorecard echoes the account's
``user_name``/``user_id`` back in its summary. :func:`open_scorecard`
attaches her run identity (``arc_identity.compile_arc_identity``) as
the scorecard's opaque JSON, so the run is hers — the account name,
the agent, the version, the machine — not an anonymous submission.

This module covers the scorecard lifecycle (open, retrieve, close) —
the participation path. The per-game session loop (RESET + the ACTION
commands, which are stateful and carry session-affinity cookies) is
the agent's play loop, fed by the spatial solver's inductions; it is
a separate step.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from Outer_World.Python.tools.arc_identity import (
    compile_arc_identity,
    has_identity,
)

__all__ = [
    "API_BASE",
    "ArcError",
    "close_scorecard",
    "list_games",
    "open_scorecard",
    "retrieve_scorecard",
]

API_BASE = "https://three.arcprize.org"

_TIMEOUT_S = 10.0


class ArcError(RuntimeError):
    """An ARC-AGI-3 API failure — transport, auth, or the server's
    own refusal. The message carries what the server said."""


def _post(path: str, payload: dict[str, Any] | None) -> dict[str, Any]:
    from Outer_World.Python.tools.arc_identity import arc_headers

    headers = arc_headers()  # raises honestly without a key
    body = b"" if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{API_BASE}{path}",
        data=body,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as resp:
            return json.loads(resp.read().decode("utf-8", errors="ignore"))
    except urllib.error.HTTPError as e:
        detail = e.read(512).decode("utf-8", errors="ignore").strip()
        if e.code == 401:
            raise ArcError(
                "the ARC API rejected the key (401) — check ARC_API_KEY "
                "and that the account is registered"
            ) from e
        raise ArcError(f"ARC API {e.code}: {detail or e.reason}") from e
    except urllib.error.URLError as e:
        raise ArcError(f"ARC API unreachable: {e.reason}") from e
    except (OSError, TimeoutError) as e:
        raise ArcError(f"ARC API transport failure: {e!r}") from e


def _get(path: str) -> dict[str, Any] | list[Any] | str:
    from Outer_World.Python.tools.arc_identity import arc_headers

    headers = arc_headers()
    req = urllib.request.Request(f"{API_BASE}{path}", headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as resp:
            raw = resp.read().decode("utf-8", errors="ignore").strip()
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return raw
    except urllib.error.HTTPError as e:
        if e.code == 401:
            raise ArcError("the ARC API rejected the key (401) — check ARC_API_KEY") from e
        raise ArcError(f"ARC API {e.code}: {e.reason}") from e
    except urllib.error.URLError as e:
        raise ArcError(f"ARC API unreachable: {e.reason}") from e
    except (OSError, TimeoutError) as e:
        raise ArcError(f"ARC API transport failure: {e!r}") from e


def check_health() -> str:
    """Plain-text API health check — ``"ok"`` when the service is up."""
    result = _get("/api/health")
    return result if isinstance(result, str) else json.dumps(result)


def list_games() -> list[dict[str, Any]]:
    """Metadata for every game the platform exposes — the discovery
    step before opening a scorecard for a title."""
    result = _get("/api/games")
    if isinstance(result, dict):
        return list(result.get("games", []))
    return list(result) if isinstance(result, list) else []


def open_scorecard(
    *,
    source_url: str | None = None,
    tags: list[str] | None = None,
    opaque: dict[str, Any] | None = None,
    competition_mode: bool | None = None,
) -> dict[str, Any]:
    """Open a scorecard — the participation step.

    The opaque payload defaults to her run identity
    (``arc_identity.compile_arc_identity``): the JSON string naming
    the participant, the agent, the version, and the machine, echoed
    back in the summary beside the account's own ``user_name``.
    Returns the server response (``card_id``); the ``card_id`` must
    ride every RESET and the final close.

    Raises:
        ArcError: Transport/auth/server failures.
        RuntimeError: When no API key is registered.
    """
    request: dict[str, Any] = {}
    if source_url is not None:
        request["source_url"] = source_url
    if tags:
        request["tags"] = tags
    if opaque is not None:
        request["opaque"] = opaque
    elif has_identity():
        request["opaque"] = json.loads(compile_arc_identity())
    if competition_mode is not None:
        request["competition_mode"] = competition_mode
    return _post("/api/scorecard/open", request)


def retrieve_scorecard(card_id: str) -> dict[str, Any]:
    """The current (or final) scorecard statistics — works for open
    and closed cards, so she can poll a run's progress. The summary
    echoes the account's ``user_name`` and the opaque identity."""
    result = _get(f"/api/scorecard?card_id={card_id}")
    if not isinstance(result, dict):
        raise ArcError(f"unexpected scorecard response: {type(result).__name__}")
    return result


def close_scorecard(card_id: str) -> dict[str, Any]:
    """Close a scorecard — locks its data and returns the aggregate
    results (score, per-environment breakdown, the echoed identity,
    and the account's ``user_name``/``user_id``)."""
    return _post("/api/scorecard/close", {"card_id": card_id})
