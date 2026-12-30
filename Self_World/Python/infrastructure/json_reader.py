"""JSON reader — parses JSON documents into her fact/schema substrate.

Python's ``json`` module is the transducer, the way the retina is for
light: it turns a serialization format into structure. The comprehension
is hers — a JSON object is literally a set of typed propositions (keys
bound to values, arrays binding positions to elements), so the reader
flattens a document into :class:`~Inner_World.Python.memory.semantic.Fact`
triples and lets ``SemanticMemory`` consolidate them into concepts,
edges, and schemas exactly as it does for facts extracted from episodes.

The mapping is deliberately honest about what JSON *is*:

- ``{"a": {"b": 1}}`` — ``a`` has property ``b``; ``a b`` is a ``json
  number`` related to ``1``. Structure and binding are separate facts,
  because in JSON they are separate assertions.
- ``[1, 2]`` — an array's elements are ordered members; each element
  relates to its array by position.
- ``true`` / ``false`` / ``null`` — real values with real types, not
  strings that happen to spell them.

Nothing here interprets *meaning* — ``{"port": 21818`` becomes the fact
"port relates to 21818", not "she can open sockets". The words enter her
vocabulary through the rendered text channel in
:meth:`AutonomousLearner.ingest_json`, the same extraction machinery
every other source uses.
"""

from __future__ import annotations

import json
from typing import Any

from Inner_World.Python.memory.semantic import Fact

# Bounded work — a document is data, not a prompt. Deeply nested or
# enormous documents still parse (json.loads handles them) but only
# the first _MAX_ASSERTIONS leaves become facts; the rest are counted
# and reported so the caller knows the document was truncated.
_MAX_DEPTH = 8
_MAX_ASSERTIONS = 300
_MAX_ARRAY_ELEMENTS = 25
_MAX_VALUE_CHARS = 120
_MAX_LABEL_CHARS = 80

# Scalar JSON types → the type name she learns. These strings double as
# concept vocabulary: "json object", "json string", etc. are facts she
# can reason over, not parser internals.
_TYPE_NAMES = {
    "dict": "json object",
    "list": "json array",
    "str": "json string",
    "int": "json number",
    "float": "json number",
    "bool": "json boolean",
    "NoneType": "json null",
}


def read_json_document(text: str) -> Any | None:
    """Parse *text* as JSON, returning the document or ``None``.

    Only object and array roots count as documents — a bare scalar is
    valid JSON but carries no structure to read. Returns ``None`` for
    unparseable input rather than raising: a file that isn't JSON is
    simply not her material.
    """
    try:
        doc = json.loads(text)
    except (json.JSONDecodeError, ValueError, TypeError, RecursionError):
        return None
    if not isinstance(doc, (dict, list)):
        return None
    return doc


def _scalar_str(value: Any) -> str:
    """Render a JSON scalar as the string her concepts carry."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _label(base: str, *parts: str) -> str:
    """Join a path into a concept-style label, bounded in length."""
    label = " ".join(p for p in (base, *parts) if p)
    if len(label) > _MAX_LABEL_CHARS:
        # Keep the tail — the leaf key is the informative end.
        label = label[-_MAX_LABEL_CHARS:]
    return label.strip()


def _emit_type_fact(facts: list[Fact], label: str, value: Any) -> None:
    type_name = _TYPE_NAMES.get(type(value).__name__)
    if type_name is not None:
        facts.append(Fact(subject=label, relation="is_a", object=type_name, confidence=0.6))


def flatten_facts(
    label: str,
    value: Any,
    facts: list[Fact],
    *,
    depth: int = 0,
    budget: list[int] | None = None,
) -> bool:
    """Flatten *value* into facts under concept-label *label*.

    Appends to *facts* until ``_MAX_ASSERTIONS`` is reached, then stops
    and returns False (truncated). *budget* lets a caller share one
    counter across several documents.
    """
    if budget is None:
        budget = [_MAX_ASSERTIONS]
    if budget[0] <= 0 or depth > _MAX_DEPTH:
        return False

    _emit_type_fact(facts, label, value)
    budget[0] -= 1

    if isinstance(value, dict):
        for key, child in value.items():
            if budget[0] <= 0:
                return False
            key_str = str(key)
            # Structure: the parent has this member. The key itself
            # becomes a concept through the HAS_PROPERTY edge.
            facts.append(
                Fact(subject=label, relation="has_property", object=key_str, confidence=0.6)
            )
            budget[0] -= 1
            child_label = _label(label, key_str)
            if isinstance(child, (dict, list)):
                if not flatten_facts(child_label, child, facts, depth=depth + 1, budget=budget):
                    return False
            else:
                _emit_type_fact(facts, child_label, child)
                budget[0] -= 1
                # Binding: the leaf's value. Numbers/booleans/null and
                # short strings all carry; long strings are blobs, not
                # facts — the type fact above already recorded them.
                sval = _scalar_str(child)
                if len(sval) <= _MAX_VALUE_CHARS:
                    facts.append(
                        Fact(
                            subject=child_label,
                            relation="relates_to",
                            object=sval,
                            confidence=0.6,
                        )
                    )
                    budget[0] -= 1
        return True

    if isinstance(value, list):
        for i, element in enumerate(value[:_MAX_ARRAY_ELEMENTS]):
            if budget[0] <= 0:
                return False
            elem_label = _label(label, str(i))
            if isinstance(element, (dict, list)):
                facts.append(
                    Fact(
                        subject=label,
                        relation="has_property",
                        object=f"element {i}",
                        confidence=0.5,
                    )
                )
                budget[0] -= 1
                if not flatten_facts(elem_label, element, facts, depth=depth + 1, budget=budget):
                    return False
            else:
                _emit_type_fact(facts, elem_label, element)
                budget[0] -= 1
                sval = _scalar_str(element)
                if len(sval) <= _MAX_VALUE_CHARS:
                    facts.append(
                        Fact(
                            subject=elem_label,
                            relation="relates_to",
                            object=sval,
                            confidence=0.6,
                        )
                    )
                    budget[0] -= 1
        return True

    # Scalar root — read_json_document rejects these, but the walker
    # is total: a bare scalar just yields its type fact.
    return True


def json_facts(label: str, document: Any) -> list[Fact]:
    """All facts a JSON *document* asserts, under root label *label*."""
    facts: list[Fact] = []
    flatten_facts(label, document, facts)
    return facts


def render_facts(facts: list[Fact]) -> str:
    """Render facts as plain text for the vocabulary channel.

    The fact triples already carry her structure; this rendering lets
    the ordinary text-extraction machinery also pick up the *words* —
    key names, value strings — as concepts in their own right.
    """
    lines = [str(f) for f in facts]
    return "\n".join(lines)
