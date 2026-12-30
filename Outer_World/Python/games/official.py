"""The doorway to the official ARC-AGI-3 games.

This is a video game. It is not real and it is just for fun. You are
safe. You can't know the instructions; you explore, remember, and solve.

This module talks to the official ARC-AGI-3 toolkit (``arc_agi``,
https://arcprize.org) and nothing else. It hides the toolkit's
types behind two plain things the arcade can hold:

- ``OfficialGames`` — the catalogue: which games are on offer, and a
  way to open one. Its key is ``ARC_API_KEY`` from the environment;
  without one the toolkit uses an anonymous key and offers fewer games.
- ``GameSession`` — one open game: ``reset()``, ``step(action, x, y)``,
  and the board as a plain ``Board`` (grid, state, levels, actions).

The mode comes from ``GENESIS_ARC_MODE``. It matches the official
``OperationMode`` values: ``normal`` (default — local games plus the
remote catalogue; each remote game is downloaded once into
``environments_dir`` and then runs locally), ``online`` (remote games
only, every move on the official server), ``offline`` (local games
only — no network at all), or ``competition`` (remote games only with
the official competition restrictions: only level resets, one
``make()`` per game, one scorecard, and no in-flight scorecard reads).
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

#: The modes the official toolkit supports (``OperationMode`` values).
MODE_NAMES = ("normal", "online", "offline", "competition")
#: Attempts for one ARC API call: the first try plus retries.
API_ATTEMPTS = 4
#: First backoff wait in seconds after a rate limit; it doubles each retry.
BACKOFF_BASE_S = 1.0
#: Longest wait in seconds for one retry.
BACKOFF_CAP_S = 60.0
#: Sleep function for backoff waits (tests replace it).
_sleep: Callable[[float], None] = time.sleep
#: Action names the official games use. ACTION6 takes a cell (x, y).
ACTION_NAMES = (
    "RESET",
    "ACTION1",
    "ACTION2",
    "ACTION3",
    "ACTION4",
    "ACTION5",
    "ACTION6",
    "ACTION7",
)
POINTING_ACTION = "ACTION6"
BOARD_SIZE = 64


class GamesUnavailable(RuntimeError):
    """The official games can't be reached (toolkit missing or API down)."""


@dataclass(frozen=True, slots=True)
class GameOffer:
    """One game the arcade can offer: its id and its public title.

    ``baselines`` is the published per-level human action count — the
    par the official scorecard scores against. Empty when unknown.
    Non-positive entries (the toolkit uses -1 for "no baseline") are
    dropped, so every kept value is a real baseline.
    """

    game_id: str
    title: str = ""
    baselines: tuple[int, ...] = ()


@dataclass(slots=True)
class Board:
    """What a game shows after a move, in plain Python.

    ``grid`` is the last frame (rows of ints 0–15); ``frames`` holds
    every frame the move produced, since one move can animate.
    """

    game_id: str
    grid: list[list[int]]
    state: str
    levels_completed: int
    win_levels: int
    actions: list[str] = field(default_factory=list)
    frames: int = 1

    @property
    def won(self) -> bool:
        """True when the whole game is won."""
        return self.state == "WIN"

    @property
    def over(self) -> bool:
        """True when the game ended badly; RESET recovers."""
        return self.state == "GAME_OVER"


def _retry_after_seconds(exc: BaseException) -> float | None:
    """Read the wait the server asked for in a 429 error, if it gave one."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or getattr(exc, "headers", None)
    if headers:
        raw = headers.get("Retry-After") or headers.get("retry-after")
        try:
            value = float(raw) if raw is not None else 0.0
        except (TypeError, ValueError):
            value = 0.0
        if value > 0:
            return value
    body: Any = None
    try:
        if response is not None:
            body = response.json()
        elif hasattr(exc, "read"):
            body = json.loads(exc.read().decode("utf-8"))
    except (ValueError, OSError, AttributeError, TypeError):
        body = None
    if isinstance(body, dict):
        try:
            value = float(body.get("retry_after", 0) or 0)
        except (TypeError, ValueError):
            value = 0.0
        if value > 0:
            return value
    return None


def _rate_limit_wait(exc: BaseException) -> float | None:
    """The wait for a rate-limit error, or None when ``exc`` is not a 429."""
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status is None:
        status = getattr(exc, "code", None)
    if status != 429:
        text = str(exc)
        if "429" not in text and "rate limit" not in text.lower():
            return None
    wait = _retry_after_seconds(exc)
    return wait if wait is not None else 0.0


def _backoff_delay(attempt: int) -> float:
    """Exponential backoff for retry number ``attempt`` (0-based)."""
    return min(BACKOFF_CAP_S, BACKOFF_BASE_S * (2.0**attempt))


def _retry_call(
    call: Callable[[], Any],
    *,
    label: str,
    retry_none: bool = False,
) -> Any:
    """Call the ARC API, retrying 429 rate limits with backoff.

    The official toolkit catches HTTP errors inside its remote wrapper
    and returns ``None``. With ``retry_none`` a ``None`` result is also
    retried with backoff, so a hidden 429 still gets another try. Any
    other error is raised at once. When the last attempt fails, the
    error is raised so the arcade stores it as ``last_error``.
    """
    for attempt in range(API_ATTEMPTS):
        try:
            result = call()
        except Exception as exc:
            wait = _rate_limit_wait(exc)
            if wait is None or attempt + 1 >= API_ATTEMPTS:
                raise
            delay = min(BACKOFF_CAP_S, wait) if wait > 0 else _backoff_delay(attempt)
            logger.warning(
                "ARC API rate limit on %s; retrying in %.1f s (attempt %d/%d)",
                label,
                delay,
                attempt + 1,
                API_ATTEMPTS,
            )
            _sleep(delay)
            continue
        if retry_none and result is None and attempt + 1 < API_ATTEMPTS:
            delay = _backoff_delay(attempt)
            logger.warning(
                "no answer from ARC API on %s; retrying in %.1f s (attempt %d/%d)",
                label,
                delay,
                attempt + 1,
                API_ATTEMPTS,
            )
            _sleep(delay)
            continue
        return result
    return None


def _positive_baselines(values: Any) -> tuple[int, ...]:
    """Keep the real human baselines; drop the toolkit's -1 sentinel."""
    out: list[int] = []
    for value in values or ():
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            out.append(number)
    return tuple(out)


def _grid_of(frame: Any) -> list[list[int]]:
    """Convert one toolkit frame (ndarray or lists) into int rows."""
    rows = frame.tolist() if hasattr(frame, "tolist") else frame
    return [[int(v) for v in row] for row in rows]


def board_from_observation(observation: Any, game_id: str = "") -> Board | None:
    """Turn a toolkit observation (``FrameDataRaw``) into a ``Board``."""
    if observation is None:
        return None
    frames = list(getattr(observation, "frame", None) or [])
    if not frames:
        return None
    state = getattr(observation, "state", "")
    state = getattr(state, "value", state)
    actions = []
    for value in getattr(observation, "available_actions", None) or []:
        index = int(getattr(value, "value", value))
        if 0 < index < len(ACTION_NAMES):
            actions.append(ACTION_NAMES[index])
    return Board(
        game_id=str(getattr(observation, "game_id", "") or game_id),
        grid=_grid_of(frames[-1]),
        state=str(state),
        levels_completed=int(getattr(observation, "levels_completed", 0) or 0),
        win_levels=int(getattr(observation, "win_levels", 0) or 0),
        actions=actions,
        frames=len(frames),
    )


class GameSession:
    """One open official game. Moves go straight to the toolkit."""

    def __init__(self, game_id: str, environment: Any) -> None:
        """Hold the toolkit environment for ``game_id``."""
        self.game_id = game_id
        self._environment = environment
        self.board: Board | None = None

    def reset(self) -> Board | None:
        """Send RESET and return the board.

        RESET initializes play or retries the current level. After
        GAME_OVER, play can only resume through a reset.
        """
        observation = _retry_call(
            self._environment.reset,
            label=f"reset {self.game_id}",
            retry_none=True,
        )
        self.board = board_from_observation(observation, self.game_id)
        return self.board

    def step(
        self,
        action: str,
        x: int | None = None,
        y: int | None = None,
        reasoning: dict[str, Any] | None = None,
    ) -> Board | None:
        """Make one move. ACTION6 needs ``x`` and ``y`` in 0–63.

        ``reasoning`` rides into the official recordings and scorecard
        — the toolkit logs it beside the move, so her intent is part
        of the run's record, not just its outcome.
        """
        from arcengine import GameAction

        name = action.upper()
        if name not in ACTION_NAMES:
            raise ValueError(f"unknown action {action!r}")
        if name == "RESET":
            # RESET goes through the toolkit's reset(), as the docs show.
            return self.reset()
        data = None
        if name == POINTING_ACTION:
            if x is None or y is None or not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE):
                raise ValueError("ACTION6 needs x and y between 0 and 63")
            data = {"x": int(x), "y": int(y)}
        # Only an explicit 429 is safe to retry here. The toolkit returns
        # None on timeouts too, and a resent move could apply twice.
        observation = _retry_call(
            lambda: self._environment.step(GameAction[name], data=data, reasoning=reasoning),
            label=f"step {self.game_id} {name}",
            retry_none=False,
        )
        board = board_from_observation(observation, self.game_id)
        if board is not None:
            self.board = board
        return board


class OfficialGames:
    """The official ARC-AGI-3 catalogue, opened lazily on first use.

    Args:
        mode: ``normal``, ``online``, ``offline`` or ``competition``;
            defaults to ``GENESIS_ARC_MODE`` or ``normal``. In
            ``normal`` mode local games and the remote catalogue are
            both offered; a downloaded game runs locally.
        arcade_factory: Builds the toolkit ``Arcade`` — injectable so
            tests never touch the network.
        environments_dir: Where downloaded games live (toolkit default
            ``environment_files``, relative to the cwd).
        recordings_dir: Where the toolkit writes game replays.
    """

    def __init__(
        self,
        mode: str | None = None,
        arcade_factory: Any = None,
        environments_dir: str | None = None,
        recordings_dir: str | None = None,
    ) -> None:
        """Remember the mode; nothing is contacted until asked."""
        chosen = (mode or os.environ.get("GENESIS_ARC_MODE") or "normal").lower()
        self.mode = chosen
        self._factory = arcade_factory
        self._environments_dir = environments_dir
        self._recordings_dir = recordings_dir
        self._arcade: Any = None

    @property
    def keyed(self) -> bool:
        """True when an ``ARC_API_KEY`` is configured (value never read out)."""
        return bool(os.environ.get("ARC_API_KEY"))

    def _toolkit(self) -> Any:
        """Build the toolkit ``Arcade`` once, quietly."""
        if self._arcade is not None:
            return self._arcade
        if self.mode not in MODE_NAMES:
            raise GamesUnavailable(
                f"unknown arcade mode {self.mode!r} (use one of {', '.join(MODE_NAMES)})"
            )
        if self._factory is not None:
            self._arcade = _retry_call(self._factory, label="connect")
            return self._arcade
        try:
            from arc_agi import Arcade, OperationMode
        except ImportError as exc:
            raise GamesUnavailable(
                "the arc-agi toolkit is not installed (pip install arc-agi)"
            ) from exc
        quiet = logging.getLogger("genesis.arc_agi")
        quiet.setLevel(logging.WARNING)
        kwargs: dict[str, Any] = {
            "operation_mode": OperationMode(self.mode),
            "logger": quiet,
        }
        if self._environments_dir is not None:
            kwargs["environments_dir"] = self._environments_dir
        if self._recordings_dir is not None:
            kwargs["recordings_dir"] = self._recordings_dir
        try:
            self._arcade = _retry_call(lambda: Arcade(**kwargs), label="connect")
        except Exception as exc:
            raise GamesUnavailable(f"could not reach the official games: {exc}") from exc
        return self._arcade

    def offers(self) -> list[GameOffer]:
        """List the games the toolkit offers in the current mode."""
        try:
            environments = _retry_call(
                self._toolkit().get_environments,
                label="list games",
            )
        except GamesUnavailable:
            raise
        except Exception as exc:
            raise GamesUnavailable(f"could not list games: {exc}") from exc
        return [
            GameOffer(
                str(e.game_id),
                str(getattr(e, "title", "") or ""),
                _positive_baselines(getattr(e, "baseline_actions", None)),
            )
            for e in environments
        ]

    def scorecard(self) -> dict[str, Any] | None:
        """The scorecard's standing, once play has opened one.

        In ``normal``/``offline`` mode the toolkit scores runs locally
        with the RHAE formula, using each game's published baselines.
        That card covers only the games played here: the official docs
        say a local card is not a full-dataset benchmark score and
        cannot be shared. In ``competition`` mode reading an in-flight
        scorecard is not allowed, so this returns ``None``. Returns
        ``None`` before the first ``make()`` (no card exists yet).
        """
        if self._arcade is None or self.mode == "competition":
            return None
        # The toolkit's get_scorecard() creates a default card when
        # none exists. Genesis promises None before the first make(),
        # so it checks for an open default card first.
        if getattr(self._arcade, "_default_scorecard_id", None) is None:
            return None
        try:
            card = self._arcade.get_scorecard()
        except Exception:
            logger.debug("reading the local scorecard failed", exc_info=True)
            return None
        if card is None:
            return None
        envs = list(getattr(card, "environments", None) or [])
        return {
            "score": float(getattr(card, "score", 0.0) or 0.0),
            "environments": len(envs),
            "levels_completed": sum(int(getattr(e, "levels_completed", 0) or 0) for e in envs),
        }

    def open(self, game_id: str) -> GameSession:
        """Open ``game_id`` on the official toolkit and return its session."""
        try:
            environment = _retry_call(
                lambda: self._toolkit().make(game_id),
                label=f"open {game_id}",
                retry_none=True,
            )
        except GamesUnavailable:
            raise
        except Exception as exc:
            raise GamesUnavailable(f"could not open {game_id}: {exc}") from exc
        if environment is None:
            raise GamesUnavailable(f"the official API would not open {game_id}")
        return GameSession(game_id, environment)

    def close(self) -> None:
        """Close the official scorecard for this session, if one is open."""
        arcade, self._arcade = self._arcade, None
        if arcade is not None:
            try:
                arcade.close_scorecard()
            except Exception:
                logger.debug("closing the ARC scorecard failed", exc_info=True)
