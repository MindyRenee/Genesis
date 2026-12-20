"""The parietal machine engine — MATH_EVAL codec and facade."""

from __future__ import annotations

import math

from parietal_lobe.math import engine

from genesis_client.client import _pack_mvalue, _unpack_mvalue


def _roundtrip(v):
    buf = _pack_mvalue(v)
    out, pos = _unpack_mvalue(buf, 0)
    assert pos == len(buf)
    return out


def test_mvalue_scalars_roundtrip() -> None:
    assert _roundtrip(None) is None
    assert _roundtrip(True) is True
    assert _roundtrip(False) is False
    assert _roundtrip(42) == 42
    assert _roundtrip(-7) == -7
    assert _roundtrip(2**63) == 2**63  # u64 channel
    assert _roundtrip(1.5) == 1.5
    assert _roundtrip("hello") == "hello"


def test_mvalue_collections_roundtrip() -> None:
    assert _roundtrip([1.0, 2.5, -3.0]) == [1.0, 2.5, -3.0]
    assert _roundtrip([1, 2, 3]) == [1, 2, 3]
    assert _roundtrip([-1, 2]) == [-1, 2]
    assert _roundtrip([(0.0, 0.0), (1.0, 2.0)]) == [(0.0, 0.0), (1.0, 2.0)]
    assert _roundtrip([[1.0, 2.0], [3.0, 4.0]]) == [[1.0, 2.0], [3.0, 4.0]]
    assert _roundtrip([complex(0, 1), complex(1, 0)]) == [complex(0, 1), complex(1, 0)]
    assert _roundtrip(complex(3, -2)) == [complex(3, -2)]
    assert _roundtrip([]) == []


def test_mvalue_rejects_unencodable() -> None:
    import pytest

    with pytest.raises(TypeError):
        _pack_mvalue(object())
    with pytest.raises(ValueError):
        _pack_mvalue(2**70)  # beyond u64 and i64
    with pytest.raises(ValueError):
        _pack_mvalue([[1.0, 2.0], [3.0]])  # ragged


class _FakeClient:
    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    def math_eval(self, op, *args, timeout=None):
        self.calls.append((op, args))
        return self.responder(op, *args)


def test_machine_eval_delegates_to_client() -> None:
    seen = {}

    def responder(op, *args):
        seen["op"] = op
        seen["args"] = args
        return ("ok", 6)

    engine.bind_client(_FakeClient(responder))
    status, value = engine.machine_eval("number_theory.gcd", 48, 18)
    assert (status, value) == ("ok", 6)
    assert seen == {"op": "number_theory.gcd", "args": (48, 18)}


def test_machine_eval_unavailable_without_client() -> None:
    engine.bind_client(None)
    engine._client_tried = True  # don't lazy-connect in tests
    status, value = engine.machine_eval("number_theory.gcd", 1, 2)
    assert status == "unavailable"
    assert value is None
    assert not engine.machine_available()


def test_machine_eval_nan_survives_wire() -> None:
    def responder(op, *args):
        return ("ok", [math.nan, 1.0])

    engine.bind_client(_FakeClient(responder))
    status, value = engine.machine_eval("linear_algebra.norm", [3.0, 4.0])
    assert status == "ok"
    assert math.isnan(value[0]) and value[1] == 1.0
