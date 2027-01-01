"""The pointer's hand-path — the body's damped-spring answer to a move.

The daemon owns the motion model (``Outer_World/Rust/workstation/
pointer.rs``); the client asks for the waypoints and the desktop tool
rides them. These tests pin the wire contract: request framing,
response unpacking, the client fallback, and the desktop tool
travelling the body's path.
"""

from __future__ import annotations

import struct
from typing import Any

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
    client._request = fake_request  # type: ignore[method-assign, assignment]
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
    client._request = raise_request  # type: ignore[method-assign, assignment]
    assert client.pointer_path(0, 0, 1, 1) is None  # type: ignore[attr-defined]


class _FakeRegistry:
    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def register(self, tool: Any) -> None:
        self.tools[tool.name] = tool.run  # type: ignore[attr-defined]


class _FakeX:
    MotionNotify = 5
    ButtonPress = 4
    ButtonRelease = 6


class _FakePathClient:
    def __init__(self, path: list[tuple[int, int]] | None) -> None:
        self._path = path

    def pointer_path(self, sx: int, sy: int, tx: int, ty: int) -> list[tuple[int, int]] | None:
        return self._path


def _travel_cases(path_client: _FakePathClient) -> list[tuple[int, int]]:
    """Run the registered ``pointer`` tool's move with a given body
    client and return the motion events the XTest stub received."""
    import sys
    import types

    import Outer_World.Python.workstation.desktop as desktop

    # The pointer method does ``from Xlib import X``; Xlib is a
    # runtime dependency, not a test environment — supply a stub.
    if "Xlib" not in sys.modules:
        fake_xlib = types.ModuleType("Xlib")
        fake_x = types.ModuleType("Xlib.X")
        fake_x.MotionNotify = 5  # type: ignore[attr-defined]
        fake_x.ButtonPress = 4  # type: ignore[attr-defined]
        fake_x.ButtonRelease = 6  # type: ignore[attr-defined]
        fake_xlib.X = fake_x  # type: ignore[attr-defined]
        sys.modules["Xlib"] = fake_xlib
        sys.modules["Xlib.X"] = fake_x

    fed: list[tuple[int, int]] = []

    class FakeXTest:
        def fake_input(self, _d: object, _kind: int, **kw: Any) -> None:
            fed.append((int(kw["x"]), int(kw["y"])))

    desktop._xtest = lambda: FakeXTest()  # type: ignore[attr-defined]
    desktop._dpy = lambda: object()  # type: ignore[attr-defined]
    desktop._pointer_pos = lambda: (0, 0)  # type: ignore[attr-defined]
    desktop._screen_size = lambda: (800, 600)  # type: ignore[attr-defined]
    desktop._flush = lambda: None  # type: ignore[attr-defined]
    desktop._eye_frame = lambda: None  # type: ignore[attr-defined]
    desktop._POINTER_STEP_S = 0.0

    reg = _FakeRegistry()
    desktop.register_desktop_tools(
        reg,  # type: ignore[arg-type]
        client=path_client,
    )
    fn = reg.tools["desktop_pointer"]
    fn(action="move", x=40, y=30, click="")
    return fed


def test_desktop_travel_rides_the_bodys_path() -> None:
    """With the body, the pointer rides every waypoint — a travelled
    reach, not a teleport."""
    path = [(0, 0), (10, 12), (40, 30)]
    fed = _travel_cases(_FakePathClient(path))
    assert fed == path


def test_desktop_travel_jumps_honestly_without_the_body() -> None:
    """Without the body the single jump is the honest absence of a
    hand — the tool still reaches."""
    fed = _travel_cases(_FakePathClient(None))
    assert fed == [(40, 30)]
