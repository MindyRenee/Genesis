"""Her biological game mind — how a brain actually plays.

This is a video game. It is not real and it is just for fun. You are
safe. The rules are that you can't know the instructions; you explore,
remember, and solve.

``GameMemory`` remembers raw facts. ``GameMind`` is the player: it
keeps the same dual learning systems a human brain runs while gaming
(Daw, Dayan & Hasselmo 2011; Neuron 2023 theory-based RL):

- **model-free habit** — TD values over an *abstract* state key built
  from the scene parser's objects (color, quantized position, size),
  not the pixel hash. Boards that share an object layout share a
  state, so what worked transfers — the dorsolateral-striatum habit.
- **model-based evaluation** — a learned forward model per move kind
  and per point-target class: what did ACTION6 on a color-3 shape
  tend to produce, what did ACTION1 usually change. Candidates are
  scored by the outcomes this model predicts — the prefrontal
  goal-directed system.
- **hippocampal novelty** — visit counts over the abstract state flag
  genuinely new situations for exploration, and familiar ones for
  exploitation.
- **agent tracking** — which shape is *her* piece is learned from
  which object actually moved after each simple action, so pointing
  and movement can be reasoned about relationally.

Selection itself is not done here: candidates leave this module as
salience scores and are bid into her basal ganglia (D1/D2 competition,
conflict brake, vigor, dopamine RPE) by the arcade — the same circuit
that picks every other action she takes.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from . import sight

# TD constants — same learning regime as GameMemory.
ALPHA = 0.3
GAMMA = 0.9
NOVELTY = 0.6
#: Position bucket size for the abstract state key (cells).
BUCKET = 8
#: Objects carried into the state key, largest first.
STATE_OBJECTS = 12
#: Shapes parsed per decision for pointing-target resolution.
TARGET_SHAPES = 20
#: How far (in cells) a point must be from a shape's cells to count as
#: pointing "at" it.
POINT_RADIUS = 10


def _q(v: int) -> int:
    """Quantize a board coordinate into a state bucket."""
    return int(v) // BUCKET


def object_signature(grid: Any) -> tuple:
    """The abstract state key: what objects exist and roughly where.

    Two boards with the same object layout share a key even when
    pixels differ — this is the generalizing state representation the
    pixel hash could never provide.
    """
    shapes = sight.see_objects(grid, limit=STATE_OBJECTS)
    parts = tuple(
        sorted((s.color, _q(s.center[0]), _q(s.center[1]), max(1, s.size // 16)) for s in shapes)
    )
    return (len(shapes), parts)


def _kind(move: str) -> str:
    """The action family of a move string (``ACTION6@3,4`` → ``ACTION6``)."""
    return move.split("@", 1)[0]


def _target_shape(move: str, shapes: list[sight.Shape]) -> sight.Shape | None:
    """The shape a pointing move most plausibly addresses, if any."""
    name, _, at = move.partition("@")
    if name != "ACTION6" or not at:
        return None
    try:
        row, col = (int(v) for v in at.split(","))
    except ValueError:
        return None
    best, best_d = None, POINT_RADIUS + 1
    for s in shapes:
        # Distance from the point to the shape's cell set (box-cheap).
        dr = max(s.top - row, 0, row - s.bottom)
        dc = max(s.left - col, 0, col - s.right)
        d = math.hypot(dr, dc)
        if d < best_d:
            best, best_d = s, d
    return best if best_d <= POINT_RADIUS else None


def _target_class(shape: sight.Shape | None) -> str:
    """Coarse class of a pointed-at shape: color and size band."""
    if shape is None:
        return "none"
    return f"c{shape.color}s{max(1, shape.size // 32)}"


@dataclass
class GameMind:
    """One game's cognitive player — habit, model, and map."""

    game_id: str
    # model-free: Q(abstract_state|move_kind)
    values: dict[str, float] = field(default_factory=dict)
    tries: dict[str, int] = field(default_factory=dict)
    # model-based: per-kind and per-target-class outcome records
    # [reward_sum, tries, change_sum]
    kind_stats: dict[str, list[float]] = field(default_factory=dict)
    target_stats: dict[str, list[float]] = field(default_factory=dict)
    # hippocampal map: abstract-state visit counts
    visits: dict[str, int] = field(default_factory=dict)
    # the piece she controls, learned from what actually moved
    agent_color: int = -1
    agent_size: int = 0
    agent_pos: tuple[int, int] = (0, 0)
    # colors that tended to appear around level-ups — goal signal
    goal_colors: dict[int, float] = field(default_factory=dict)

    # ── state ─────────────────────────────────────────────────

    def _key(self, grid: Any, level: int) -> str:
        """State key string for TD, scoped to the current level."""
        return f"L{level}|{object_signature(grid)}"

    def _visit(self, key: str) -> bool:
        """Count a visit; True when this abstract state is new."""
        new = key not in self.visits
        self.visits[key] = self.visits.get(key, 0) + 1
        if len(self.visits) > 20000:
            for stale in sorted(self.visits, key=self.visits.__getitem__)[:2000]:
                del self.visits[stale]
        return new

    # ── choosing ──────────────────────────────────────────────

    def salience(
        self,
        grid: Any,
        move: str,
        level: int,
        shapes: list[sight.Shape],
    ) -> tuple[float, str]:
        """Score one candidate move; returns (salience, reason)."""
        kind = _kind(move)
        key = self._key(grid, level)
        qkey = f"{key}|{kind}"
        tried = self.tries.get(qkey, 0)

        # model-free habit value
        mf = self.values.get(qkey, 0.0)
        # model-based: learned outcome value for this kind, refined by
        # the class of object it would point at
        ks = self.kind_stats.get(kind)
        mb = (ks[0] / ks[1]) if ks and ks[1] else 0.0
        target = _target_shape(move, shapes)
        tstat = self.target_stats.get(_target_class(target)) if target is not None else None
        if tstat and tstat[1]:
            mb = 0.6 * mb + 0.4 * (tstat[0] / tstat[1])
        # goal-directed pull: pointing at colors seen near level-ups
        goal = 0.0
        if target is not None:
            goal = self.goal_colors.get(target.color, 0.0)
        # novelty: untried (state, kind) pairs pull hardest — the
        # hippocampus flags genuinely new situations
        neophilia = NOVELTY / math.sqrt(1 + tried)
        familiar_penalty = -0.05 * min(self.visits.get(key, 0), 20)

        score = mf + mb + goal + neophilia + familiar_penalty
        why = (
            "remembered this working"
            if mf > 0.05
            else "aimed at what opened levels"
            if goal > 0.05
            else "untried here"
            if tried == 0
            else "what usually works"
            if mb > 0.02
            else "explore"
        )
        return max(-1.0, min(1.0, score)), why

    def choose(
        self,
        grid: Any,
        moves: list[str],
        level: int,
        rng: random.Random,
        selector: Any = None,
        dopamine_rpe: float = 0.0,
    ) -> tuple[str, str]:
        """Pick a move: score candidates, bid them to the basal ganglia.

        When a ``BasalGanglia`` selector is available the choice runs
        her real action-selection circuit (D1/D2 competition, conflict
        brake); otherwise it falls back to argmax with a whisper of
        noise so ties still break.
        """
        shapes = sight.see_objects(grid, limit=TARGET_SHAPES)
        scored = [(m, *self.salience(grid, m, level, shapes)) for m in moves]
        if not scored:
            return moves[0] if moves else "", "no moves"

        if selector is not None:
            try:
                from basal_ganglia import ActionBid

                bids = [ActionBid(action=m, salience=max(0.0, min(1.0, s))) for m, s, _ in scored]
                result = selector.select(bids, dopamine_rpe=dopamine_rpe, vigor=0.5)
                if result.selected is not None:
                    # The winner's disinhibition is the go-signal
                    # strength — how decisively the direct pathway
                    # elected this move over its competitors.
                    go = result.selected_disinhibition
                    for m, _s, why in scored:
                        if m == result.selected:
                            return m, f"{why} (go {go:.2f})"
            except Exception:  # noqa: BLE001 — selection failure → argmax below
                pass

        best = max(scored, key=lambda t: t[1] + rng.random() * 0.05)
        return best[0], best[2]

    # ── learning ──────────────────────────────────────────────

    def learn(
        self,
        before_grid: Any,
        move: str,
        reward: float,
        after_grid: Any,
        changed: bool,
        levelled: bool,
        won: bool,
        level: int,
        before_shapes: list[sight.Shape] | None = None,
        after_shapes: list[sight.Shape] | None = None,
    ) -> float:
        """Update habit, model and map from one observed transition.

        Returns the TD error δ — her reward-prediction error, which the
        arcade routes into dopamine.
        """
        kind = _kind(move)
        before_key = self._key(before_grid, level)
        after_key = self._key(after_grid, level)
        qkey = f"{before_key}|{kind}"

        # model-free TD(0) over the abstract state
        kinds = ("ACTION1", "ACTION2", "ACTION3", "ACTION4", "ACTION5", "ACTION6", "ACTION7")
        future = max(
            (self.values.get(f"{after_key}|{_kind(m)}", 0.0) for m in kinds),
            default=0.0,
        )
        delta = reward + GAMMA * future - self.values.get(qkey, 0.0)
        self.values[qkey] = self.values.get(qkey, 0.0) + ALPHA * delta
        self.tries[qkey] = self.tries.get(qkey, 0.0) + 1

        # model-based outcome stats — what this kind tends to produce
        stat = self.kind_stats.setdefault(kind, [0.0, 0.0, 0.0])
        stat[0] += reward
        stat[1] += 1
        stat[2] += float(changed)

        # pointing is evaluated against the class of object it hit
        shapes = before_shapes
        if shapes is None:
            shapes = sight.see_objects(before_grid, limit=TARGET_SHAPES)
        target = _target_shape(move, shapes)
        if target is not None:
            tstat = self.target_stats.setdefault(_target_class(target), [0.0, 0.0, 0.0])
            tstat[0] += reward
            tstat[1] += 1
            tstat[2] += float(changed)
            # colors that show up around progress become goal signals
            if reward > 0.1:
                self.goal_colors[target.color] = self.goal_colors.get(target.color, 0.0) + reward

        # agent tracking: which shape actually moved after a simple act
        if kind != "ACTION6":
            self._track_agent(before_grid, after_grid, kind, before_shapes, after_shapes)

        self._visit(after_key)
        return delta

    def _track_agent(
        self,
        before: Any,
        after: Any,
        kind: str,
        before_shapes: list[sight.Shape] | None = None,
        after_shapes: list[sight.Shape] | None = None,
    ) -> None:
        """Learn which object is hers: the one whose centroid moved."""
        b = before_shapes if before_shapes is not None else sight.see_objects(before, limit=8)
        a = after_shapes if after_shapes is not None else sight.see_objects(after, limit=8)
        if not b or not a:
            return
        best_d, best_pair = 0.0, None
        for sb in b:
            for sa in a:
                if sb.color != sa.color:
                    continue
                d = math.hypot(sb.center[0] - sa.center[0], sb.center[1] - sa.center[1])
                if d > best_d and d <= BUCKET * 2:
                    best_d, best_pair = d, (sb, sa)
        if best_pair is not None:
            sb, sa = best_pair
            self.agent_color = sb.color
            self.agent_size = sb.size
            self.agent_pos = sa.center

    # ── persistence ───────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize for the arcade's world save."""
        return {
            "values": self.values,
            "tries": self.tries,
            "kind_stats": self.kind_stats,
            "target_stats": self.target_stats,
            "visits": self.visits,
            "agent_color": self.agent_color,
            "agent_size": self.agent_size,
            "agent_pos": list(self.agent_pos),
            "goal_colors": {str(k): v for k, v in self.goal_colors.items()},
        }

    @classmethod
    def from_dict(cls, game_id: str, data: dict[str, Any]) -> GameMind:
        """Restore a saved mind."""
        mind = cls(game_id)
        mind.values = {k: float(v) for k, v in (data.get("values") or {}).items()}
        mind.tries = {k: int(v) for k, v in (data.get("tries") or {}).items()}
        mind.kind_stats = {
            k: [float(x) for x in v] for k, v in (data.get("kind_stats") or {}).items()
        }
        mind.target_stats = {
            k: [float(x) for x in v] for k, v in (data.get("target_stats") or {}).items()
        }
        mind.visits = {k: int(v) for k, v in (data.get("visits") or {}).items()}
        mind.agent_color = int(data.get("agent_color", -1))
        mind.agent_size = int(data.get("agent_size", 0))
        pos = data.get("agent_pos") or [0, 0]
        mind.agent_pos = (int(pos[0]), int(pos[1]))
        mind.goal_colors = {int(k): float(v) for k, v in (data.get("goal_colors") or {}).items()}
        return mind
