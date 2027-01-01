"""Her ARC-AGI identity and participation path.

The API key ties a scorecard to the account; the run identity JSON
string — attached as the scorecard's opaque payload — carries her own
name. These tests pin the identity contract and the scorecard
request shape.
"""

from __future__ import annotations

import email.message
import json
import urllib.error
import urllib.request
from typing import Any, cast

import pytest

from Outer_World.Python.tools.arc_identity import (
    ARC_SCHEMA,
    arc_api_key,
    arc_headers,
    compile_arc_identity,
    has_identity,
    parse_arc_identity,
    run_identity,
)


def test_run_identity_is_hers() -> None:
    doc = run_identity()
    assert doc["participant"] == "genesis"  # the run is hers
    assert doc["agent"] == "genesis"
    assert doc["schema"] == ARC_SCHEMA
    assert isinstance(doc["version"], str) and doc["version"]


def test_compile_is_deterministic_and_parse_roundtrips() -> None:
    s1 = compile_arc_identity()
    s2 = compile_arc_identity()
    assert s1 == s2
    assert parse_arc_identity(s1) == run_identity()
    # Far under the API's 16 KB opaque cap.
    assert len(s1.encode("utf-8")) < 16 * 1024


def test_parse_refuses_foreign_json() -> None:
    with pytest.raises(ValueError, match="not an ARC run identity"):
        parse_arc_identity('{"participant": "someone-else"}')
    with pytest.raises(ValueError, match="not a JSON document"):
        parse_arc_identity("nope")
    with pytest.raises(ValueError, match="JSON object"):
        parse_arc_identity("[1, 2]")


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARC_API_KEY", "arc-key-123")
    assert arc_api_key() == "arc-key-123"
    assert has_identity()
    headers = arc_headers()
    assert headers["X-API-Key"] == "arc-key-123"
    assert headers["Accept"] == "application/json"


def test_no_key_is_honest_absence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ARC_API_KEY", raising=False)
    import Outer_World.Python.tools.arc_identity as identity

    monkeypatch.setattr(identity, "_ENV_FILE", identity._REPO_ROOT / ".env-nonexistent")
    assert arc_api_key() is None
    assert not has_identity()
    with pytest.raises(RuntimeError, match="ARC_API_KEY"):
        arc_headers()


class _FakeResponse:
    def __init__(self, payload: object) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def read(self, _n: int = -1) -> bytes:
        """Read.

        Args:
            _n: The maximum n.
        """
        return self._body


def test_open_scorecard_carries_key_and_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ARC_API_KEY", "arc-key-123")
    seen: dict[str, Any] = {}

    def fake_urlopen(req: urllib.request.Request, timeout: float) -> _FakeResponse:
        """Fake urlopen.

        Args:
            req: The req.
            timeout: The timeout in seconds.
        """
        seen["url"] = req.full_url
        seen["headers"] = dict(req.headers)
        seen["body"] = json.loads(cast(bytes, req.data).decode("utf-8"))
        return _FakeResponse({"card_id": "8bb3b1b8-4b46-4a29-a13b-ad7850a0f916"})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    from Outer_World.Python.tools.arc_agi import open_scorecard

    resp = open_scorecard(tags=["arc-agi-3"])
    assert resp["card_id"].startswith("8bb3")
    assert seen["url"] == "https://three.arcprize.org/api/scorecard/open"
    # urllib title-cases header names on the wire (X-Api-Key) — HTTP
    # header names are case-insensitive, so look it up that way.
    lowered = {k.lower(): v for k, v in seen["headers"].items()}
    assert lowered["x-api-key"] == "arc-key-123"
    body = seen["body"]
    assert body["tags"] == ["arc-agi-3"]
    # The opaque run identity rides the scorecard — her name, parsed.
    opaque = body["opaque"]
    assert parse_arc_identity(json.dumps(opaque))["participant"] == "genesis"


def test_close_scorecard_sends_card_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARC_API_KEY", "arc-key-123")
    seen: dict[str, Any] = {}

    def fake_urlopen(req: urllib.request.Request, timeout: float) -> _FakeResponse:
        seen["body"] = json.loads(cast(bytes, req.data).decode("utf-8"))
        return _FakeResponse({"card_id": "card-9", "score": 100, "user_name": "genesis"})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    from Outer_World.Python.tools.arc_agi import close_scorecard

    summary = close_scorecard("card-9")
    assert summary["user_name"] == "genesis"
    assert seen["body"] == {"card_id": "card-9"}


def test_401_is_an_honest_auth_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARC_API_KEY", "bad-key")

    def fake_urlopen(req: urllib.request.Request, timeout: float) -> _FakeResponse:
        raise urllib.error.HTTPError(
            req.full_url, 401, "Unauthorized", email.message.Message(), None
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    from Outer_World.Python.tools.arc_agi import ArcError, open_scorecard

    with pytest.raises(ArcError, match="rejected the key"):
        open_scorecard()
