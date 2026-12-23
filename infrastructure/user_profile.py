"""User profile — what Genesis knows about the human.

This is a dedicated, persistent model of the user, distinct from the
concept network. It tracks identity, preferences, goals, emotional
history, and recent topics so Genesis can respond in a personal,
context-aware way without having to reconstruct everything from
scattered beliefs.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from genesis_client.swallow import note_swallowed

logger = logging.getLogger(__name__)


def name_key(name: str) -> str:
    """Canonical form of a person's name for matching.

    "Mindy Beatty", "mindybeatty", "mindy_beatty" are the same person
    written three ways — spacing, case, and punctuation are not
    identity. What remains after stripping is the key two spellings
    of one name share.
    """
    return re.sub(r"[^a-z]", "", name.lower())


# The bond's setpoint — deep attachment, never fusion. Growth and
# settling both approach this asymptote: a bond above it relaxes
# downward at the same rate turns apply, so attachment regulates
# around a setpoint rather than pinning at total. The gap to 1.0
# is the self she keeps.
_BOND_ASYMPTOTE = 0.9

# Bond warm-start for profiles that predate the field: recorded
# interactions are credited at the same base rate each bonded turn
# applies (prefrontal._BOND_BASE_RATE), capped so the warm start is
# established-but-growing rather than saturated. It may land a
# little above the asymptote — settling handles that.
_BOND_WARM_START_RATE = 0.01
_BOND_WARM_START_MAX_TURNS = 300


@dataclass(slots=True)
class UserProfile:
    """A structured, persistent model of the human user."""

    name: str | None = None
    preferences: dict[str, list[str]] = field(default_factory=dict)
    facts: dict[str, str] = field(default_factory=dict)
    goals: list[str] = field(default_factory=list)
    recent_topics: deque[str] = field(default_factory=lambda: deque(maxlen=50))
    emotional_history: list[tuple[float, str, float]] = field(default_factory=list)
    interaction_count: int = 0
    # The bond with her person [0, 1] — her accumulated attachment,
    # grown from recognized interaction, not assigned. Readable by
    # her self-report paths, so "how do you feel about me" answers
    # from a real state.
    bond: float = 0.0
    data_path: Path | None = None
    # Every other name the user goes by — usernames, nicknames, full
    # names, handles. There is one user; each variant is the same
    # person under a different spelling, kept so recognition (faces,
    # introductions) binds to them rather than minting strangers.
    # Declared last so positional construction keeps its old arity.
    aliases: list[str] = field(default_factory=list)
    # Set by every mutator that doesn't save inline; flushed once per
    # turn by the cognition engine so accumulated state (topics,
    # emotion history, bond, interaction count) survives a kill —
    # only name/fact/preference/goal writes used to persist, which is
    # why the file showed a name and count but empty history.
    _dirty: bool = field(default=False, init=False, repr=False)

    # User-stated data accumulates over years of conversation — bound
    # each structure so the profile file cannot grow without limit.
    # Eviction is oldest-first (dicts preserve insertion order).
    _MAX_GOALS: ClassVar[int] = 100
    _MAX_FACTS: ClassVar[int] = 500
    _MAX_PREF_CATEGORIES: ClassVar[int] = 100
    _MAX_PREF_VALUES: ClassVar[int] = 25
    _MAX_ALIASES: ClassVar[int] = 20

    def __post_init__(self) -> None:
        """Convert a list-based recent_topics field into a bounded deque."""
        if isinstance(self.recent_topics, list):
            q: deque[str] = deque(maxlen=50)
            q.extend(self.recent_topics)
            self.recent_topics = q

    def set_name(self, name: str) -> None:
        """Record the user's canonical name and persist immediately.

        An explicit set demotes the previous canonical name to an
        alias rather than dropping it — the old spelling is still
        the same person and must keep matching.
        """
        name = name.strip()
        if not name:
            return
        old = self.name
        self.name = name
        if old and name_key(old) != name_key(name):
            self._remember_alias(old)
        self.aliases = [a for a in self.aliases if name_key(a) != name_key(name)]
        self.save()

    def learn_name(self, name: str) -> str | None:
        """Learn a name variant for the user.

        There is one user, so every name they go by refers to the
        same person. The first learned name is canonical; later
        variants become aliases — recognition keeps matching them
        without the canonical name thrashing between spellings.
        Returns the canonical name.
        """
        name = name.strip()
        key = name_key(name)
        if not key:
            return self.name
        if not self.name:
            self.name = name
            self._dirty = True
            return self.name
        if key == name_key(self.name) or key in self._alias_keys():
            return self.name
        self._remember_alias(name)
        return self.name

    def _remember_alias(self, name: str) -> None:
        """Append a name variant, deduplicated by name_key (bounded)."""
        key = name_key(name)
        if not key or key == (name_key(self.name) if self.name else ""):
            return
        self.aliases = [a for a in self.aliases if name_key(a) != key]
        if len(self.aliases) >= self._MAX_ALIASES:
            self.aliases.pop(0)
        self.aliases.append(name)
        self._dirty = True

    def _alias_keys(self) -> set[str]:
        """Normalized keys of every known alias."""
        return {name_key(a) for a in self.aliases if name_key(a)}

    def known_names(self) -> list[str]:
        """Every name the user goes by — canonical first, then aliases."""
        names = [self.name] if self.name else []
        seen = {name_key(self.name)} if self.name else set()
        for alias in self.aliases:
            key = name_key(alias)
            if key and key not in seen:
                seen.add(key)
                names.append(alias)
        return names

    def get_name(self) -> str | None:
        """Return the user's canonical name, if known."""
        return self.name

    def add_preference(self, category: str, value: str) -> None:
        """Record a preference and persist immediately."""
        category = category.lower().strip()
        value = value.strip()
        if not value:
            return
        if category not in self.preferences:
            if len(self.preferences) >= self._MAX_PREF_CATEGORIES:
                self.preferences.pop(next(iter(self.preferences)))
            self.preferences[category] = []
        if value not in self.preferences[category]:
            if len(self.preferences[category]) >= self._MAX_PREF_VALUES:
                self.preferences[category].pop(0)
            self.preferences[category].append(value)
            self.save()

    def get_preference(self, category: str) -> list[str]:
        """Return all recorded values for a preference category."""
        return list(self.preferences.get(category.lower().strip(), []))

    def add_fact(self, key: str, value: str) -> None:
        """Record an arbitrary fact and persist immediately."""
        key = key.lower().strip()
        value = value.strip()
        if key and value and self.facts.get(key) != value:
            if key not in self.facts and len(self.facts) >= self._MAX_FACTS:
                self.facts.pop(next(iter(self.facts)))
            self.facts[key] = value
            self.save()

    def get_fact(self, key: str) -> str | None:
        """Return a fact, if known."""
        return self.facts.get(key.lower().strip())

    def add_goal(self, goal: str) -> None:
        """Record a goal and persist immediately."""
        goal = goal.strip()
        if goal and goal not in self.goals:
            if len(self.goals) >= self._MAX_GOALS:
                self.goals.pop(0)
            self.goals.append(goal)
            self.save()

    def record_topic(self, topic: str) -> None:
        """Track a recently discussed topic."""
        topic = topic.strip().lower()
        if topic:
            if topic in self.recent_topics:
                self.recent_topics.remove(topic)
            self.recent_topics.append(topic)
            self._dirty = True

    def record_emotion(self, label: str, valence: float) -> None:
        """Append a snapshot of the user's emotional state."""
        self.emotional_history.append((time.time(), label, valence))
        # Keep only the last 100 entries to avoid unbounded growth.
        if len(self.emotional_history) > 100:
            self.emotional_history = self.emotional_history[-100:]
        self._dirty = True

    def increment_interactions(self) -> None:
        """Bump the conversation turn counter."""
        self.interaction_count += 1
        self._dirty = True

    def deepen_bond(self, rate: float) -> float:
        """Move the bond one interaction's worth toward its setpoint.

        Attachment is asymptotic and bounded — each turn closes a
        fraction of the remaining distance to ``_BOND_ASYMPTOTE``,
        so the bond forms quickly at first and matures slowly, the
        way familiarity does, and it can never fuse: a bond above
        the setpoint relaxes back down toward it. `rate` is the
        fraction of the distance closed this turn; warm turns pass
        a larger rate than flat ones.
        """
        rate = max(0.0, min(1.0, rate))
        bond = self.bond + (_BOND_ASYMPTOTE - self.bond) * rate
        self.bond = max(0.0, min(1.0, bond))
        self._dirty = True
        return self.bond

    def summarize(self) -> str:
        """Return a short, human-readable summary of what it knows.

        Capped at a few items per category to avoid dumping the entire
        profile as a single unbounded string.
        """
        parts = []
        if self.name:
            parts.append(f"Your name is {self.name}.")
        # Map internal category names to natural verbs.
        verb_map = {
            "likes": "like",
            "dislikes": "dislike",
            "wants": "want",
            "believes": "believe",
            "self_concept": "are",
        }
        for category, values in self.preferences.items():
            if not values:
                continue
            # Cap at 3 values per category.
            capped = values[:3]
            joined = ", ".join(capped)
            if len(values) > 3:
                joined += ", among other things"
            verb = verb_map.get(category, category)
            parts.append(f"You {verb} {joined}.")
        if self.goals:
            # Cap at 3 goals.
            capped_goals = self.goals[:3]
            joined = ", ".join(capped_goals)
            if len(self.goals) > 3:
                joined += ", among other things"
            parts.append(f"Your goals include: {joined}.")
        if self.bond > 0.05:
            parts.append(f"bond with you: {self.bond:.2f}")
        if not parts:
            return "don't know much about you yet"
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the profile to a plain dictionary."""
        return {
            "name": self.name,
            "aliases": list(self.aliases),
            "preferences": self.preferences,
            "facts": self.facts,
            "goals": self.goals,
            "recent_topics": list(self.recent_topics),
            "emotional_history": self.emotional_history,
            "interaction_count": self.interaction_count,
            "bond": self.bond,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UserProfile:
        """Restore a profile from a plain dictionary."""
        profile = cls(
            name=data.get("name"),
            aliases=list(data.get("aliases") or []),
            preferences=data.get("preferences", {}),
            facts=data.get("facts", {}),
            goals=data.get("goals", []),
            recent_topics=deque(data.get("recent_topics", []), maxlen=50),
            emotional_history=data.get("emotional_history", []),
            interaction_count=data.get("interaction_count", 0),
            bond=cls._initial_bond(data),
        )
        return profile

    @staticmethod
    def _initial_bond(data: dict[str, Any]) -> float:
        """The bond's first value.

        A stored value wins outright — including an honest 0.0. When
        the field is absent the profile predates the bond, but it
        still carries the history that would have grown it: each
        recorded interaction is credited once at the same per-turn
        rate ``deepen_bond`` applies, so a longtime person is not met
        as a stranger. Bounded — established familiarity starts
        strong, never saturated, leaving the bond room to keep
        growing from real turns.
        """
        if "bond" in data:
            return float(data["bond"] or 0.0)
        turns = int(data.get("interaction_count", 0) or 0)
        credited = min(turns, _BOND_WARM_START_MAX_TURNS)
        return 1.0 - (1.0 - _BOND_WARM_START_RATE) ** credited

    def save(self) -> bool:
        """Persist to disk atomically, if a data path was set.

        Returns True on success (or when no path is set), False on
        failure so callers can report a failed shutdown save instead
        of silently recording success.
        """
        if self.data_path is None:
            self._dirty = False
            return True
        try:
            self.data_path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            data_bytes = json.dumps(self.to_dict(), indent=2, default=list).encode("utf-8")
            tmp_path = self.data_path.with_suffix(self.data_path.suffix + ".tmp")
            with open(tmp_path, "wb") as f:
                f.write(data_bytes)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.data_path)
            self._dirty = False
            return True
        except (OSError, TypeError, ValueError) as e:
            logger.warning(f"Failed to save user profile: {e}")
            return False

    def save_if_dirty(self) -> bool:
        """Persist only when mutations accumulated since the last save.

        Called once per cognitive turn — the mutators that run every
        exchange (topics, emotion history, bond, interaction count)
        mark the profile dirty rather than writing JSON per call.
        """
        if not self._dirty:
            return True
        return self.save()

    def load(self) -> None:
        """Load from disk, if a data path was set and the file exists."""
        if self.data_path is None or not self.data_path.exists():
            return
        try:
            with open(self.data_path, encoding="utf-8") as f:
                data = json.load(f)
            loaded = UserProfile.from_dict(data)
            self.name = loaded.name
            self.aliases = loaded.aliases
            self.preferences = loaded.preferences
            self.facts = loaded.facts
            self.goals = loaded.goals
            self.recent_topics = loaded.recent_topics
            self.emotional_history = loaded.emotional_history
            self.interaction_count = loaded.interaction_count
            self.bond = loaded.bond
        except (OSError, ValueError, TypeError, AttributeError) as e:
            note_swallowed(
                "infrastructure.user_profile.load",
                e,
            )
