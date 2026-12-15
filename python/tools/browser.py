"""Browser — her tab in the outer web, driven over WebDriver BiDi.

Extracted from the retired worlds package: a browser is a
sensory-motor channel to the public web, not cognition. Tools ask;
the private asyncio loop on its daemon thread answers.

The transport is WebDriver BiDi against Firefox — the browser this
host actually has. Firefox's remote agent listens on
``--remote-debugging-port`` and serves ``ws://127.0.0.1:<port>/session``;
``session.new`` binds the connection, then ``browsingContext`` /
``script`` / ``input`` commands do the work. ``script.evaluate``
returns values by serialization, so ``js()`` hands callers plain
Python values — the JSON.stringify wrapping callers already do still
works (a string result is a string either way).
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import threading
import time
from collections import deque
from typing import Any, cast

from genesis_client.swallow import note_swallowed
from genesis_client.threads import named_thread

# Her internet browser, resolved per host: Firefox is the browser she
# is given (its remote agent speaks BiDi); ``GENESIS_BROWSER`` pins an
# override (a name on PATH or an absolute path — must be a BiDi-capable
# build, i.e. Firefox).
_BROWSER_BINS = ("firefox", "firefox-esr")

# Where her browser keeps itself: a persistent profile under her
# data dir, one subdirectory per purpose. A browser that forgets
# every session is not one she learns from — cookies, site state,
# and history are her memory of the web, so the profile survives
# restarts. Purpose separation is a browser requirement, not a
# preference: separate instances must use separate profile dirs.
# It is never the host's default Firefox profile.
_BROWSER_PURPOSES = ("web",)


def _browser_binary() -> str:
    """The BiDi-capable browser executable on this host, or a launch failure.

    A browser transport on a host with no browser cannot degrade —
    the raise is the honest report.
    """
    pin = os.getenv("GENESIS_BROWSER", "").strip()
    if pin:
        found = shutil.which(pin)
        if found is None:
            raise RuntimeError(f"GENESIS_BROWSER={pin!r}: no such executable")
        return found
    for name in _BROWSER_BINS:
        if found := shutil.which(name):
            return found
    raise RuntimeError("no BiDi-capable browser installed (firefox)")


def _browser_profile(purpose: str) -> str:
    """The persistent profile dir for one of her browser's purposes.

    ``<data_dir>/browser/<purpose>`` — created on first use, kept
    across restarts, never the host Firefox profile.
    """
    if purpose not in _BROWSER_PURPOSES:
        raise ValueError(f"unknown browser purpose {purpose!r}")
    from infrastructure.config import default_data_dir

    path = default_data_dir() / "browser" / purpose
    path.mkdir(parents=True, exist_ok=True)
    _clear_stale_locks(path)
    return str(path)


def _pid_alive(pid: int) -> bool:
    """Whether *pid* names a live process on this host."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return pid > 0


def _clear_stale_locks(profile) -> None:
    """Drop the profile's lock markers when no live browser owns them.

    Firefox marks its profile with ``parent.lock``/``lock`` symlinks
    (and ``.parentlock`` on some builds) naming the owning pid. An
    unclean mind death leaves them pointing at a dead pid, and a
    profile that traveled can arrive with them flattened into plain
    files — which Firefox refuses to overwrite. Safe to remove only
    when nothing owns them: the lock's ``pid-hostname`` target is
    checked first, so a live owner keeps its markers.
    """
    import socket

    for name in ("parent.lock", "lock", ".parentlock"):
        lock = os.path.join(profile, name)
        try:
            target = os.readlink(lock)  # "PID-HOSTNAME" or "PID@HOST"
        except OSError:
            continue  # absent — nothing to clear
        pid_s = target.replace("@", "-").split("-")[0]
        try:
            pid = int(pid_s)
        except ValueError:
            pid = 0
        host = target.rsplit("-", 1)[-1] if "-" in target else ""
        if pid > 0 and _pid_alive(pid) and (not host or host == socket.gethostname()):
            continue  # a live browser owns this profile — adopt, don't touch
        try:
            os.unlink(lock)
        except OSError:
            pass


def _bidi_value(rv: dict) -> Any:
    """Decode one BiDi RemoteValue into plain Python.

    Firefox serializes by value under ``resultOwnership: "none"``:
    primitives carry ``value``; arrays are ``{"type": "array"}`` and
    objects ``{"type": "object"}`` whose ``value`` is a list of
    ``[key, RemoteValue]`` pairs.
    """
    kind = rv.get("type")
    if kind in ("string", "number", "boolean", "bigint"):
        return rv.get("value")
    if kind in ("undefined", "null", "symbol"):
        return None
    if kind == "array":
        return [_bidi_value(v) for v in rv.get("value") or []]
    if kind == "object":
        return {k: _bidi_value(v) for k, v in (rv.get("value") or [])}
    return rv.get("value")


class _Browser:
    """A browser tab driven over WebDriver BiDi, callable from any thread.

    The asyncio/websockets transport lives on a private loop in a
    daemon thread; ``call`` is the synchronous crossing — a tool's
    thread asks, the loop answers.
    """

    def __init__(self, headless: bool = True, purpose: str = "web") -> None:
        """Launch her browser and attach to its page over BiDi.

        A private asyncio loop runs the websocket transport on a
        daemon thread so the synchronous ``call``/``js`` surface can
        be used from a tool's thread. ``headless=False`` shows the
        page on the session's own ``DISPLAY``.

        ``purpose`` selects her persistent profile — ``"web"`` for
        the browsing her tools do. The profile persists, so history
        and site state accumulate between sessions.
        """
        self._profile = _browser_profile(purpose)
        # Port 0 — the remote agent picks a free port and announces it
        # on stdout ("WebDriver BiDi listening on ws://..."). A fixed
        # port makes two runs collide.
        env = None
        if not headless and os.environ.get("DISPLAY"):
            env = {**os.environ}
        args = [
            _browser_binary(),
            "--remote-debugging-port=0",
            "--no-remote",
            "--no-first-run",
            "--password-store=basic",
            "--use-mock-keychain",
            f"--profile={self._profile}",
            "about:blank",
        ]
        if headless:
            args.insert(1, "--headless")
        # One pipe for both streams — the remote agent writes
        # "WebDriver BiDi listening on ws://..." to stdout, its
        # diagnostics to stderr; merging keeps the reader a single
        # tail. text=True: the port-line regex is str-shaped.
        self._proc = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        self._stderr_lines: deque[str] = deque(maxlen=32)
        threading.Thread(target=self._read_stderr, name="browser-stderr", daemon=True).start()
        self._ws: Any = None
        self._context: str | None = None
        self._mid = 0
        self._pending: dict[int, asyncio.Future] = {}
        # Kept for API compatibility — BiDi has no response-body
        # equivalent of CDP's Network domain; nothing reads them now.
        self.responses: dict[str, str] = {}
        self.bodies: dict[str, Any] = {}
        self._loop = asyncio.new_event_loop()
        self._thread = named_thread("browser-loop", self._loop.run_forever, comm="g-browser")
        self._thread.start()
        try:
            # Cold start on a populated profile is slow — the port
            # line plus the first context probe can outlast the 15 s
            # a transport call is allowed, so connect gets its own.
            self._run(self._connect(), timeout=40)
        except Exception:
            # A browser that never speaks BiDi is not a transport —
            # kill it rather than leave it holding her profile.
            self.close()
            raise

    def _read_stderr(self) -> None:
        """Collect the browser's output — port line first, diagnostics always."""
        try:
            for line in self._proc.stdout or ():
                self._stderr_lines.append(line.rstrip("\n"))
        except Exception as e:  # noqa: BLE001 — pipe died with the browser
            note_swallowed("tools.browser.stderr_drain", e)

    def _stderr_tail(self) -> str:
        """The browser's last output lines — for launch-failure messages."""
        return "; ".join(self._stderr_lines)[-400:] or "no output"

    def _debug_port(self) -> int:
        """The port her browser's remote agent actually bound.

        Firefox reports it on stdout — ``WebDriver BiDi listening on
        ws://127.0.0.1:PORT`` — the authoritative source for the
        process she launched.
        """
        import re

        deadline = time.time() + 20
        while time.time() < deadline:
            for line in self._stderr_lines:
                m = re.search(r"WebDriver BiDi listening on ws://[^:]+:(\d+)", line)
                if m:
                    return int(m.group(1))
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"browser exited {self._proc.returncode}: {self._stderr_tail()}"
                )
            time.sleep(0.2)
        raise RuntimeError(f"browser never opened a BiDi port: {self._stderr_tail()}")

    def _run(self, coro, timeout: float = 15):
        """Submit a coroutine to the loop thread and wait, bounded.

        The synchronous crossing every public method uses: 15 s is
        the longest a transport call may take before surfacing as an
        error instead of freezing her world loop on a future that
        can never resolve. Launch/attach passes a wider bound — a
        cold profile start legitimately takes longer than a command.
        """
        # Bounded: a dead socket or hung page must surface as an
        # error, not freeze her world loop on a pending future
        # that can never resolve.
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout=timeout)

    def reconnect(self) -> None:
        """Re-resolve the page context after a crash or reload.

        A crashed page can take its browsing context with it; the
        session left behind still *answers* calls while evaluation
        falls into the dead context. Re-reading the context tree is
        the only way to know which side went quiet.
        """
        self._run(self._reconnect())

    async def _reconnect(self) -> None:
        """Loop-side half of ``reconnect`` — re-pick the page context."""
        await self._pick_context()

    async def _pick_context(self) -> None:
        """Choose the page browsing context, creating one if needed."""
        tree = await self._cmd("browsingContext.getTree")
        contexts = (tree.get("contexts") or [])
        if contexts:
            self._context = contexts[0]["context"]
            return
        made = await self._cmd("browsingContext.create", type="page")
        self._context = made["context"]

    async def _connect(self) -> None:
        """Attach the websocket to the remote agent and open a session.

        Polls the BiDi port until the agent accepts the upgrade — the
        browser binds the port before its session endpoint is
        listable, so the retry loop bridges the startup race. Spawns
        the reader task once connected, then runs ``session.new`` and
        picks the page context.
        """
        import websockets

        websocket_connect = cast(Any, websockets).connect

        port = self._debug_port()
        deadline = time.time() + 15
        ws_url = f"ws://127.0.0.1:{port}/session"
        while True:
            try:
                self._ws = await websocket_connect(ws_url, max_size=64_000_000)
                break
            except Exception as e:  # startup race only
                note_swallowed("tools.browser.ws_probe", e)
                if time.time() > deadline:
                    raise RuntimeError("browser never accepted a BiDi session") from e
                await asyncio.sleep(0.3)
        asyncio.get_event_loop().create_task(self._reader())
        await self._cmd("session.new", capabilities={})
        await self._pick_context()

    async def _reader(self) -> None:
        """Consume the websocket: resolve command futures.

        Runs until the socket dies — normal close or crash — then
        fails every outstanding command so a caller never waits on
        an undeliverable request. BiDi events (``type == "event"``)
        carry no response-body payloads her tools use, so they are
        ignored.
        """
        try:
            async for raw in self._ws:
                self._dispatch(json.loads(raw))
        except Exception as e:  # noqa: BLE001 — socket dies on close
            note_swallowed("tools.browser.reader", e)
        # The socket is gone: every outstanding command is
        # undeliverable. Fail its future so callers see a dead
        # transport instead of waiting forever.
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(ConnectionError("BiDi socket closed"))
        self._pending.clear()

    def _dispatch(self, msg: dict) -> None:
        """Route one BiDi message: events ignored, replies resolved."""
        if "id" in msg and msg["id"] in self._pending:
            self._pending.pop(msg["id"]).set_result(msg)

    async def _cmd(self, method: str, **params) -> dict:
        """Send one BiDi command and await its reply.

        Each call gets a monotonically increasing id; the reader
        resolves the pending future when the matching response
        arrives. A BiDi ``error`` type raises.
        """
        self._mid += 1
        fut = asyncio.get_event_loop().create_future()
        self._pending[self._mid] = fut
        await self._ws.send(json.dumps({"id": self._mid, "method": method, "params": params}))
        msg = await fut
        if msg.get("type") == "error":
            raise RuntimeError(f"BiDi {method}: {msg.get('error')}: {msg.get('message')}")
        return msg.get("result", {})

    def call(self, method: str, **params) -> dict:
        """Synchronous BiDi command — the thread-crossing entry point."""
        return self._run(self._cmd(method, **params))

    def js(self, expression: str):
        """Evaluate JavaScript in the page; return the value.

        ``script.evaluate`` serializes the result by value, so
        callers get plain Python — strings stay strings (a
        ``JSON.stringify(...)`` expression still returns JSON text
        to ``json.loads``), objects come back as dicts/lists.
        """
        out = self.call(
            "script.evaluate",
            expression=expression,
            target={"context": self._context},
            awaitPromise=True,
            resultOwnership="none",
        )
        return _bidi_value(out.get("result") or {})

    def navigate(self, url: str) -> None:
        """Navigate the page to ``url`` over the BiDi protocol."""
        try:
            self.call(
                "browsingContext.navigate",
                context=self._context,
                url=url,
                wait="none",
            )
        except Exception as e:  # noqa: BLE001 — a stale context gets one retry
            # A stale context (crashed or replaced page) gets one
            # re-resolve and retry before the failure surfaces.
            note_swallowed("tools.browser.navigate_retry", e)
            self.reconnect()
            self.call(
                "browsingContext.navigate",
                context=self._context,
                url=url,
                wait="none",
            )

    def key(self, name: str, code: int) -> None:
        """Send a keypress to the page — ``keyDown`` then ``keyUp``.

        ``name`` is the DOM ``key`` value ("Enter", "a"); ``code``
        (a Windows virtual-key code) has no BiDi equivalent and is
        unused.
        """
        self.call(
            "input.performActions",
            context=self._context,
            actions=[
                {
                    "type": "key",
                    "id": "keyboard",
                    "actions": [
                        {"type": "keyDown", "value": name},
                        {"type": "keyUp", "value": name},
                    ],
                }
            ],
        )

    def move_mouse(self, x: float, y: float) -> None:
        """Move the pointer to page coordinates — a real ``pointerMove``.

        Hover state is real to the page: a click that lands without
        a move is a teleport, and pointer-tracking elements see the
        hand arrive.
        """
        self.call(
            "input.performActions",
            context=self._context,
            actions=[
                {
                    "type": "pointer",
                    "id": "mouse",
                    "parameters": {"pointerType": "mouse"},
                    "actions": [
                        {
                            "type": "pointerMove",
                            "x": int(x),
                            "y": int(y),
                            "origin": "viewport",
                        }
                    ],
                }
            ],
        )

    def click(self, x: float, y: float) -> None:
        """Click at page coordinates — move there, then press+release."""
        self.move_mouse(x, y)
        self.call(
            "input.performActions",
            context=self._context,
            actions=[
                {
                    "type": "pointer",
                    "id": "mouse",
                    "parameters": {"pointerType": "mouse"},
                    "actions": [
                        {"type": "pointerMove", "x": int(x), "y": int(y), "origin": "viewport"},
                        {"type": "pointerDown", "button": 0},
                        {"type": "pointerUp", "button": 0},
                    ],
                }
            ],
        )

    def close(self) -> None:
        """Shut the browser down gracefully — the profile is memory.

        ``browser.close`` lets Firefox flush its profile (history,
        cookies, site state) before exit; SIGTERM only on a browser
        that ignores it. A dead process is already closed.
        """
        try:
            if self._ws is not None:
                self._run(self._cmd("browser.close"), timeout=5)
        except Exception:  # noqa: BLE001 — socket or session already gone
            pass
        try:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        except Exception as e:  # noqa: BLE001
            note_swallowed("tools.browser.proc_terminate", e)
