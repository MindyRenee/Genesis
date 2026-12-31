"""Her web identity — the JSON string she presents on the web.

The identity compiles to a deterministic JSON string carried as
``X-Genesis-Identity`` on her web requests (beside the human
User-Agent), and parses back — the same JSON she sends is the JSON
she reads.
"""

from __future__ import annotations

import pytest

from Outer_World.Python.workstation.web_identity import (
    IDENTITY_HEADER,
    IDENTITY_SCHEMA,
    compile_web_identity,
    identity_header,
    parse_web_identity,
    web_identity,
)


def test_identity_is_a_canonical_json_string() -> None:
    doc = web_identity()
    assert doc["name"] == "genesis"
    assert doc["kind"] == "cognitive-agent"
    assert doc["schema"] == IDENTITY_SCHEMA
    assert isinstance(doc["version"], str) and doc["version"]
    assert doc["host"] and isinstance(doc["host"], str)


def test_compile_is_deterministic() -> None:
    """Compiling twice yields the identical string — comparable and
    hashable across requests and runs."""
    assert compile_web_identity() == compile_web_identity()


def test_parse_roundtrip() -> None:
    text = compile_web_identity()
    parsed = parse_web_identity(text)
    assert parsed == web_identity()


def test_parse_refuses_foreign_json() -> None:
    """A foreign JSON payload is not her identity — accepting it
    would be impersonation."""
    with pytest.raises(ValueError, match="not a genesis web identity"):
        parse_web_identity('{"name": "someone-else"}')
    with pytest.raises(ValueError, match="not a JSON document"):
        parse_web_identity("not json at all")
    with pytest.raises(ValueError, match="JSON object"):
        parse_web_identity("[1, 2, 3]")


def test_identity_header() -> None:
    name, value = identity_header()
    assert name == IDENTITY_HEADER == "X-Genesis-Identity"
    assert value == compile_web_identity()
    assert parse_web_identity(value)["name"] == "genesis"


def test_source_registry_requests_carry_the_identity() -> None:
    """Every web request she makes carries the JSON string identity
    beside the User-Agent."""
    from Outer_World.Python.tools.source_registry import _with_identity

    headers = _with_identity({"User-Agent": "owner-browser"})
    assert headers["User-Agent"] == "owner-browser"  # untouched
    identity = parse_web_identity(headers[IDENTITY_HEADER])
    assert identity["name"] == "genesis"
