"""Beliefs — what Genesis infers about a presence's mind.

A presence's scalar fields (familiarity, bond) record what happened;
its *belief* is its model of them — latent state inferred from sparse
observations, with honest uncertainty:

- **mood** — a Beta posterior over "their speech carries positive
  sentiment," updated by observation magnitude (near-neutral speech
  teaches almost nothing).
- **attention** — a decaying estimate of how engaged they are right
  now. Addressed speech spikes it; silence lets it fade.

Every estimate carries its evidence count: decisions can ask not just
"what does it believe" but "how sure is it" — a Beta with evidence 2
and a Beta with evidence 40 can share a mean while meaning very
different things. On sparse data the posteriors honestly stay wide;
it doesn't hallucinate confidence.

Nothing here is learned weights — it is exact Bayesian updating on
deliberately minimal models, so it is correct from the very first
observation. If a learned model ever replaces one of these, this is
the interface it must serve.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

#: Attention e-folds over this many seconds of silence (~20 min).
_ATTENTION_TAU = 1200.0


class Beta:
    """A Beta posterior over a Bernoulli rate — honest uncertainty.

    ``mean`` is its best guess; ``evidence`` is how much data backs
    it. Consumers that need a decision draw ``sample()`` (Thompson
    sampling); consumers that need a verdict check ``evidence``.
    """

    __slots__ = ("alpha", "beta")

    def __init__(self, alpha: float = 1.0, beta: float = 1.0) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)

    @property
    def mean(self) -> float:
        """Posterior mean — the expected rate."""
        return self.alpha / (self.alpha + self.beta)

    @property
    def evidence(self) -> float:
        """Observations behind the posterior (beyond the prior)."""
        return max(0.0, self.alpha + self.beta - 2.0)

    @property
    def variance(self) -> float:
        """Posterior variance — shrinks as evidence accumulates."""
        total = self.alpha + self.beta
        return (self.alpha * self.beta) / (total * total * (total + 1.0))

    def observe(self, positive: bool, weight: float = 1.0) -> None:
        """Update the posterior with one weighted observation."""
        w = max(0.0, weight)
        if positive:
            self.alpha += w
        else:
            self.beta += w

    def sample(self) -> float:
        """Draw a rate from the posterior (Thompson sampling)."""
        return random.betavariate(self.alpha, self.beta)

    def to_dict(self) -> dict[str, float]:
        """Serialize the posterior."""
        return {"a": self.alpha, "b": self.beta}

    @classmethod
    def from_dict(cls, data: Any) -> Beta:
        """Deserialize; malformed payloads yield a fresh prior."""
        try:
            alpha = float(data["a"])
            beta = float(data["b"])
        except (KeyError, TypeError, ValueError):
            return cls()
        if alpha <= 0.0 or beta <= 0.0:
            return cls()
        return cls(alpha, beta)


@dataclass
class PresenceBelief:
    """Its inferred model of one presence's mind.

    All fields are posteriors or decaying estimates — each knows how
    much evidence stands behind it.
    """

    mood: Beta = field(default_factory=Beta)
    attention: float = 0.0
    _attention_at: float = 0.0

    # ── Observations ────────────────────────────────────────────

    def note_activity(self, now: float, weight: float = 1.0) -> None:
        """Record signs of life — updates attention.

        ``weight`` scales the gain: addressed speech (1.0) is full
        engagement, overheard speech less, merely being seen least.
        """
        w = max(0.0, weight)
        if w <= 0.0:
            return
        self.attention = min(1.0, self.attention_now(now) + w)
        self._attention_at = now

    def note_sentiment(self, sentiment: float) -> None:
        """Fold an observed valence [-1..1] into the mood posterior.

        Weighted by magnitude — near-neutral speech is almost no
        evidence either way.
        """
        self.mood.observe(sentiment > 0.0, weight=abs(sentiment))

    # ── Inferred state ──────────────────────────────────────────

    def attention_now(self, now: float) -> float:
        """Attention level decayed to ``now`` without mutating state."""
        if self._attention_at <= 0.0:
            return self.attention
        decay = math.exp(-(now - self._attention_at) / _ATTENTION_TAU)
        return self.attention * decay

    def describe(self, now: float) -> str:
        """A short fragment for status output — only evidenced beliefs."""
        parts: list[str] = []
        m = self.mood
        if m.evidence >= 3.0:
            tone = "warm" if m.mean > 0.6 else "cool" if m.mean < 0.4 else "mixed"
            parts.append(f"mood {tone}")
        if self.attention_now(now) > 0.5:
            parts.append("attentive")
        return ", ".join(parts)

    # ── Persistence ─────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize the belief."""
        return {
            "mood": self.mood.to_dict(),
            "attention": self.attention,
            "attention_at": self._attention_at,
        }

    @classmethod
    def from_dict(cls, data: Any) -> PresenceBelief:
        """Deserialize; malformed payloads yield a fresh belief.

        A corrupted belief section downgrades to priors rather than
        poisoning the presence it's attached to — losing what it
        inferred is recoverable; losing the relationship isn't.
        """
        if not isinstance(data, dict):
            return cls()
        belief = cls()
        try:
            belief.mood = Beta.from_dict(data.get("mood"))
            belief.attention = max(0.0, min(1.0, float(data.get("attention", 0.0))))
            # Persist the decay anchor so restored attention keeps
            # fading from when they were last active, not forever.
            belief._attention_at = max(0.0, float(data.get("attention_at", 0.0)))
        except (TypeError, ValueError):
            return cls()
        return belief
