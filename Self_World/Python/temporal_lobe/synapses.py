"""Experience-dependent synaptic efficacy for associative learning.

This is the plastic substrate used by timing-dependent learning.
It is deliberately separate from Genesis's semantic concept graph and
from the semantic embedding space:

* ConceptNetwork edges encode explicit semantic relationships.
* Embeddings encode representational similarity.
* Synaptic efficacy encodes learned strength between active units.

STDP changes synaptic efficacy; it does not rewrite semantic facts or
move semantic representations.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable

__all__ = ["SynapticStore"]


def _snapshot[T](fn: Callable[[], Iterable[T]], attempts: int = 8) -> list[T]:
    """Materialize a collection that other threads may be mutating.

    ``save_state`` runs on the autosave/shutdown thread while plasticity
    keeps writing weights; iterating a live dict view raises
    ``RuntimeError``. Bounded retry yields a consistent point-in-time
    copy. Mirrors the helper in ``infrastructure/persistence.py``.
    """
    for _ in range(attempts - 1):
        try:
            return list(fn())
        except RuntimeError:
            continue
    return list(fn())


class SynapticStore:
    """Sparse directed store of experience-dependent connection strength.

    A connection is identified by its pre/post active-unit labels, but
    its weight has no semantic meaning. Connections are created lazily
    when plasticity first acts on a pair. Weights are bounded to the
    biologically useful computational range [0, 1].
    """

    MIN_WEIGHT = 0.0
    MAX_WEIGHT = 1.0

    def __init__(self) -> None:
        self._weights: dict[tuple[str, str], float] = {}

    def get_weight(self, pre: str, post: str) -> float:
        """Return synaptic efficacy, or zero when no learned connection exists."""
        return self._weights.get((pre, post), 0.0)

    def set_weight(self, pre: str, post: str, weight: float) -> float:
        """Set and return a bounded synaptic efficacy."""
        weight = float(weight)
        if not math.isfinite(weight):
            raise ValueError("synaptic weight must be finite")
        bounded = max(self.MIN_WEIGHT, min(self.MAX_WEIGHT, weight))
        self._weights[(pre, post)] = bounded
        return bounded

    def apply_delta(self, pre: str, post: str, delta: float) -> float:
        """Apply a plasticity delta to a connection and return its new weight."""
        delta = float(delta)
        if not math.isfinite(delta):
            raise ValueError("synaptic delta must be finite")
        old = self._weights.get((pre, post), 0.0)
        new = max(self.MIN_WEIGHT, min(self.MAX_WEIGHT, old + delta))
        self._weights[(pre, post)] = new
        return new

    def propagate(self, seeds: list[str], amount: float = 1.0) -> dict[str, float]:
        """Propagate activation through expressed learned connections.

        This is the downstream read path for synaptic efficacy. It does
        not create or alter semantic graph edges or embeddings. Each
        directly connected post-unit receives seed activation multiplied
        by its learned efficacy.

        Convergent inputs summate: total drive to a post-unit is the sum
        over all active pre-units (linear synaptic integration), passed
        through a saturating Naka–Rushton nonlinearity
        ``act = total / (1 + total)`` (Naka & Rushton, 1966; Heeger,
        1992; Carandini & Heeger, 2011 divisive normalization). This
        keeps activation in [0, 1) while preserving monotonic fan-in,
        unlike a max-take-all which undercounts convergent evidence.
        """
        if not math.isfinite(amount):
            raise ValueError("synaptic activation must be finite")
        if amount <= 0.0 or not seeds:
            return {}
        seed_set = set(seeds)
        totals: dict[str, float] = {}
        weights = dict(self._weights)
        for (pre, post), weight in weights.items():
            if pre in seed_set and weight > 0.0:
                contribution = float(amount) * weight
                totals[post] = totals.get(post, 0.0) + contribution
        return {post: total / (1.0 + total) for post, total in totals.items() if total > 0.0}

    def has_connection(self, pre: str, post: str) -> bool:
        """Return whether this directed plastic connection has been expressed."""
        return (pre, post) in self._weights

    def connections(self) -> dict[tuple[str, str], float]:
        """Return a snapshot of all expressed plastic connections."""
        return dict(self._weights)

    def save_state(self) -> dict[str, float]:
        """Serialize expressed synaptic efficacies."""
        return {
            f"{pre}\t{post}": weight
            for (pre, post), weight in _snapshot(lambda: self._weights.items())
        }

    def load_state(self, state: dict[str, float]) -> None:
        """Restore expressed synaptic efficacies from persisted state."""
        self._weights = {}
        for key, weight in state.items():
            pre, separator, post = key.partition("\t")
            if not separator or not pre or not post:
                continue
            weight = float(weight)
            if math.isfinite(weight):
                self.set_weight(pre, post, weight)
