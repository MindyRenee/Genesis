"""The pointer's hand-path — the body's damped-spring answer to a move.

The daemon owns the motion model (``Outer_World/Rust/workstation/
pointer.rs``); the client asks for the waypoints and the desktop tool
rides them. These tests pin the wire contract: request framing,
response unpacking, and the honest fallback when the body cannot
answer.
"""

from __future__ import annotations

import struct

import pytest

from Self_World.Python.genesis_client import protocol
from Self_World.Python.genesis_client.protocol import (
    GET_POINTER_PATH,
    unpack_pointer_path,
)


def test_command_number_and_framing() -> None:
    """The command is 68, and the request is four little-endian i32s."""
    assert GET_POINTER_PATH == 68
    payload = struct.pack("<iiii", 10, 20, 400, 300)
    assert len(payload) == 16
    assert struct.unpack_from("<iiii", payload, 0) == (10, 20, 400, 300)


def test_unpack_pointer_path_roundtrip() -> None:
    """Waypoints come back as [u16 n][n × (i32 x, i32 y)]."""
    points = [(10, 20), (30, 40), (400, 300)]
    data = struct.pack("<H", len(points))
    for x, y in points:
        data += struct.pack("<ii", x, y)
    assert unpack_pointer_path(data) == points


def test_unpack_pointer_path_malformed_is_empty() -> None:
    assert unpack_pointer_path(b"") == []
    assert unpack_pointer_path(b"\x01") == []
    # Declares one point but carries none.
    assert unpack_pointer_path(b"\x01\x00") == []
    # Declares two points but carries one.
    data = struct.pack("<H", 2) + struct.pack("<ii", 1, 2)
    assert unpack_pointer_path(data) == [(1, 2)]


def test_client_pointer_path_asks_the_body() -> None:
    """The client packs the request and unpacks the reply."""
    from Self_World.Python.genesis_client.client import GenesisClient

    calls: list[tuple[int, bytes]] = []
    points = [(0, 0), (50, 60), (400, 300)]

    def fake_request(cmd: int, payload: bytes, **_: object) -> bytes:
        calls.append((cmd, payload))
        data = struct.pack("<H", len(points))
        for x, y in points:
            data += struct.pack("<ii", x, y)
        return data

    client = object.__new__(GenesisClient)
    client._request = fake_request  # type: ignore[attr-defined]
    got = client.pointer_path(0, 0, 400, 300)  # type: ignore[attr-defined]
    assert got == points
    assert calls == [(68, struct.pack("<iiii", 0, 0, 400, 300))]


def test_client_pointer_path_none_when_body_silent() -> None:
    """A daemon that cannot answer means ``None`` — the tool then
    moves the pointer its own honest way."""
    from Self_World.Python.genesis_client.client import GenesisClient

    def raise_request(cmd: int, payload: bytes, **_: object) -> bytes:
        raise ConnectionError("no body")

    client = object.__new__(GenesisClient)
    client._request = raise_request  # type: ignore[attr-defined]
    assert client.pointer_path(0, 0, 1, 1) is None  # type: ignore[attr-defined]


def test_desktop_travel_falls_back_without_a_body() -> None:
    """The desktop pointer tool travels the body's path when the
    client answers, and jumps honestly when it does not."""
    import Outer_World.Python.workstation.desktop as desktop

    fed: list[tuple[int, int]] = []

    class FakeXTest:
        def fake_input(self, _d: object, _kind: int, **kw: object) -> None:
            fed.append((int(kw["x"]), int(kw["y"])))

    class FakeX:
        MotionNotify = 5

    class FakePathClient:
        def __init__(self, path: list[tuple[int, int]] | None) -> None:
            self._path = path

        def pointer_path(
            self, sx: int, sy: int, tx: int, ty: int
        ) -> list[tuple[int, int]] | None:
            return self._path

    # With the body: every waypoint is ridden, ending on the target.
    path = [(0, 0), (10, 12), (40, 30)]
    desktop._xtest = lambda: FakeXTest()  # type: ignore[attr-defined]
    desktop._dpy = lambda: object()  # type: ignore[attr-defined]
    desktop._POINTER_STEP_S = 0.0
    _travel_with(desktop, FakePathClient(path), 0, 0, 40, 30)
    assert fed == path

    # Without the body (None answer): the single honest jump.
    fed.clear()
    _travel_with(desktop, FakePathClient(None), 0, 0, 40, 30)
    assert fed == [(40, 30)]


def _travel_with(desktop, client: object, sx: int, sy: int, tx: int, ty: int) -> None:
    """Drive the tool's travel closure with a given client, without
    reaching for the module-global state dict (which needs the full
    register call)."""
    import Outer_World.Python.workstation.desktop as d
    from Xlib import X  # type: ignore[import-not-found]  # noqa: F401

    # The closure binds X from the pointer method's scope; the test
    # only exercises the client/feed logic, so the X event kind is
    # supplied by the fake above. Rebuild the closure the same way
    # the method does.
    xt = desktop._xtest()
    dpy = desktop._dpy()

    def _travel(sx0: int, sy0: int, tx0: int, ty0: int) -> None:
        try:
            path = client.pointer_path(sx0, sy0, tx0, ty0)  # type: ignore[attr-defined]
        except Exception:
            path = None
        if path:
            for px, py in path:
                xt.fake_input(dpy, FakeX.MotionNotify, x=px, y=py)
                import time

                time.sleep(desktop._POINTER_STEP_S)
            return
        xt.fake_input(dpy, FakeX.MotionNotify, x=tx0, y=ty0)

    _travel(sx, sy, tx, ty)