"""Typed boundaries and explicit flows between Genesis's latent domains.

The vesica piscis has exactly three regions — self, inner world, and outer
world — and ``LatentDomain`` is the single canonical taxonomy for them,
re-exported here from ``personal_latent_spacetime``. Language, perception,
dream, and drive are not regions; they are modalities carried as the
``category`` on a state, so a boundary can gate on what kind of signal may
cross without inventing a fourth domain.

Every boundary is a registered, dimension-checked linear transduction with
a transmission ``fidelity``: synapses are noisy channels, so confidence
decays across each crossing rather than passing through losslessly. A
category names exactly one coordinate code — the graph learns each
(domain, category) dimension at first crossing and refuses a later state
that reuses the label with a different geometry, because the same kind of
signal cannot silently change its coordinate system.

The graph is directed — real cortex is re-entrant — so ``unreciprocated``
and the topology diagnostics audit which edges lack a return path instead
of assuming feedback exists. ``history_limit`` bounds the audit trail the
way consolidation bounds episodic trace.

E = mc² is treated here as a reminder that transfer has a cost/budget, not
as a physical law for semantic vectors. Latent activations are not mass and
must not be assigned physical joules without a calibrated physical model.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from Inner_World.Python.latent_spaces.personal_latent_spacetime import LatentDomain


@dataclass(frozen=True, slots=True)
class LatentState:
    """A vector owned by one vesica region; coordinates are never shared implicitly.

    ``category`` names the modality or code carried by the state
    (``"utterance"``, ``"percept"``, ``"dream"``, ...) — it describes what
    kind of signal this is, never which region it lives in. That distinction
    is what keeps language out of the domain taxonomy: an utterance heard
    is an outer-world signal, inner speech is an inner-world signal, and
    both are ``"utterance"``-category codes until a boundary moves them.
    """

    domain: LatentDomain
    values: tuple[float, ...]
    category: str
    confidence: float = 1.0
    timestamp: float = 0.0

    def __post_init__(self) -> None:
        if not self.values:
            raise ValueError("latent state must contain at least one coordinate")
        if not all(math.isfinite(v) for v in self.values):
            raise ValueError("latent coordinates must be finite")
        if not self.category.strip():
            raise ValueError("category must be non-empty")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be finite and in [0, 1]")
        if not math.isfinite(self.timestamp):
            raise ValueError("timestamp must be finite")


@dataclass(frozen=True, slots=True)
class Boundary:
    """An explicit typed edge between two domain-specific coordinate systems.

    matrix rows equal target dimensions; each row's columns equal source
    dimensions. This map may change dimensions and need not preserve
    distance — transduction across modalities legitimately reshapes the
    code. ``gain`` scales the transmitted coordinates; ``fidelity`` is the
    channel's transmission reliability in (0, 1], attenuating confidence
    the way a noisy synapse does. A fidelity of 1.0 claims a noiseless
    channel and should be set deliberately, not by default habit.
    """

    name: str
    source: LatentDomain
    target: LatentDomain
    matrix: tuple[tuple[float, ...], ...]
    allowed_categories: frozenset[str] = frozenset()
    gain: float = 1.0
    fidelity: float = 1.0

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("boundary name must be non-empty")
        if self.source is self.target:
            raise ValueError("cross-space boundaries must connect distinct domains")
        if not self.matrix or not self.matrix[0]:
            raise ValueError("boundary matrix must be non-empty")
        width = len(self.matrix[0])
        if any(len(row) != width for row in self.matrix):
            raise ValueError("boundary matrix must be rectangular")
        if not all(math.isfinite(v) for row in self.matrix for v in row):
            raise ValueError("boundary matrix values must be finite")
        if not math.isfinite(self.gain) or self.gain < 0.0:
            raise ValueError("gain must be finite and non-negative")
        if not math.isfinite(self.fidelity) or not 0.0 < self.fidelity <= 1.0:
            raise ValueError("fidelity must be finite and in (0, 1]")
        if any(not category.strip() for category in self.allowed_categories):
            raise ValueError("allowed categories must be non-empty strings")

    @property
    def input_dimensions(self) -> int:
        return len(self.matrix[0])

    @property
    def output_dimensions(self) -> int:
        return len(self.matrix)


@dataclass(frozen=True, slots=True)
class FlowRecord:
    """Auditable record of one boundary crossing.

    ``confidence`` is the transmitted confidence after the boundary's
    fidelity attenuation, not the sender's original certainty; ``fidelity``
    records which channel produced it.
    """

    boundary: str
    source: LatentDomain
    target: LatentDomain
    category: str
    input_dimensions: int
    output_dimensions: int
    input_norm: float
    output_norm: float
    confidence: float
    fidelity: float
    timestamp: float


class LatentSpaceGraph:
    """Connected domain graph with explicit, category-aware boundaries.

    There is no implicit all-to-all mixing: every permitted crossing needs a
    named boundary and a matrix. Multiple boundaries can connect the same
    pair for different categories or functions. Edges are directed — the
    opposite direction is a separate boundary with its own matrix, because
    feedback is a distinct tract, not a negated forward pass.
    """

    def __init__(
        self,
        boundaries: Iterable[Boundary] = (),
        *,
        history_limit: int | None = None,
    ) -> None:
        if history_limit is not None and (
            isinstance(history_limit, bool)
            or not isinstance(history_limit, int)
            or history_limit < 1
        ):
            raise ValueError("history_limit must be a positive integer or None")
        self._boundaries: dict[str, Boundary] = {}
        self._history: deque[FlowRecord] = deque(maxlen=history_limit)
        self._code_dimensions: dict[tuple[LatentDomain, str], int] = {}
        for boundary in boundaries:
            self.add_boundary(boundary)

    @property
    def boundaries(self) -> tuple[Boundary, ...]:
        return tuple(self._boundaries.values())

    @property
    def history(self) -> tuple[FlowRecord, ...]:
        return tuple(self._history)

    def add_boundary(self, boundary: Boundary) -> None:
        """Register a unique edge; reject duplicate names rather than overwrite."""
        if boundary.name in self._boundaries:
            raise ValueError(f"boundary already exists: {boundary.name}")
        # A restricted boundary declares its categories up front, so a
        # conflicting code dimension is caught at registration rather than
        # at the first crossing. Wildcard boundaries teach the graph their
        # code dimensions on first flow instead.
        for category in boundary.allowed_categories:
            self._register_code_dimension(
                boundary.source, category, boundary.input_dimensions, boundary.name
            )
            self._register_code_dimension(
                boundary.target, category, boundary.output_dimensions, boundary.name
            )
        self._boundaries[boundary.name] = boundary

    def _register_code_dimension(
        self, domain: LatentDomain, category: str, dimension: int, context: str
    ) -> None:
        """Bind one (domain, category) code to a single coordinate count.

        The same kind of signal cannot silently change its geometry: a
        second boundary that would give ``domain``/``category`` a different
        dimension is a category error, not a new code.
        """
        key = (domain, category)
        existing = self._code_dimensions.get(key)
        if existing is not None and existing != dimension:
            raise ValueError(
                f"{context}: {domain.value}/{category!r} already uses "
                f"{existing} coordinates, not {dimension}"
            )
        self._code_dimensions[key] = dimension

    def flow(self, boundary_name: str, state: LatentState) -> LatentState:
        """Transform a state across one named boundary while retaining its label."""
        try:
            boundary = self._boundaries[boundary_name]
        except KeyError as exc:
            raise KeyError(f"unknown boundary: {boundary_name}") from exc

        if state.domain is not boundary.source:
            raise ValueError(
                f"{boundary.name} accepts {boundary.source.value}, not {state.domain.value}"
            )
        if len(state.values) != boundary.input_dimensions:
            raise ValueError(
                f"{boundary.name} expects {boundary.input_dimensions} input "
                f"coordinates, received {len(state.values)}"
            )
        if boundary.allowed_categories and state.category not in boundary.allowed_categories:
            raise ValueError(f"category {state.category!r} is not permitted across {boundary.name}")

        self._register_code_dimension(
            state.domain, state.category, len(state.values), boundary.name
        )
        output = tuple(
            boundary.gain
            * sum(weight * value for weight, value in zip(row, state.values, strict=True))
            for row in boundary.matrix
        )
        if not all(math.isfinite(v) for v in output):
            raise ValueError("boundary produced non-finite coordinates")
        self._register_code_dimension(boundary.target, state.category, len(output), boundary.name)

        # Confidence crosses as transmitted certainty: the boundary's
        # fidelity is the channel noise every synapse adds.
        transmitted = state.confidence * boundary.fidelity
        result = LatentState(
            domain=boundary.target,
            values=output,
            category=state.category,
            confidence=transmitted,
            timestamp=state.timestamp,
        )
        self._history.append(
            FlowRecord(
                boundary=boundary.name,
                source=state.domain,
                target=boundary.target,
                category=state.category,
                input_dimensions=len(state.values),
                output_dimensions=len(output),
                input_norm=math.sqrt(sum(v * v for v in state.values)),
                output_norm=math.sqrt(sum(v * v for v in output)),
                confidence=transmitted,
                fidelity=boundary.fidelity,
                timestamp=state.timestamp,
            )
        )
        return result

    def reachable(self, source: LatentDomain, target: LatentDomain) -> bool:
        """Return whether registered directed boundaries connect two domains."""
        if source is target:
            return True
        seen = {source}
        frontier = [source]
        while frontier:
            current = frontier.pop()
            for edge in self._boundaries.values():
                if edge.source is current and edge.target not in seen:
                    if edge.target is target:
                        return True
                    seen.add(edge.target)
                    frontier.append(edge.target)
        return False

    def unreciprocated(self) -> tuple[str, ...]:
        """Boundaries with no directed return path — every tract needs its opposite.

        The return may be polysynaptic (cortex loops through relays), so any
        directed path from the target back to the source counts. An edge
        listed here is feedforward without feedback: it can drive its target
        but never be answered, corrected, or re-entered by it.
        """
        return tuple(
            boundary.name
            for boundary in self._boundaries.values()
            if not self.reachable(boundary.target, boundary.source)
        )

    def topology(self) -> dict[str, Any]:
        """Return domain/edge diagnostics without exposing latent values."""
        return {
            "domains": tuple(domain.value for domain in LatentDomain),
            "boundary_count": len(self._boundaries),
            "boundaries": tuple(
                {
                    "name": edge.name,
                    "source": edge.source.value,
                    "target": edge.target.value,
                    "input_dimensions": edge.input_dimensions,
                    "output_dimensions": edge.output_dimensions,
                    "categories": tuple(sorted(edge.allowed_categories)),
                    "gain": edge.gain,
                    "fidelity": edge.fidelity,
                    "return_path": self.reachable(edge.target, edge.source),
                }
                for edge in self._boundaries.values()
            ),
            # Every region must be able to signal self — self is the apex
            # everything loops back to. A domain that cannot reach SELF
            # can be driven but can never answer.
            "domains_without_self_path": tuple(
                domain.value
                for domain in LatentDomain
                if domain is not LatentDomain.SELF and not self.reachable(domain, LatentDomain.SELF)
            ),
            "unreciprocated": self.unreciprocated(),
            "flow_count": len(self._history),
            # Flow magnitudes — the audit norms recorded at each
            # crossing, aggregated so boundary traffic intensity is
            # visible without exposing latent values themselves.
            "flow_norms": {
                "input_mean": (
                    sum(r.input_norm for r in self._history) / len(self._history)
                    if self._history
                    else 0.0
                ),
                "output_mean": (
                    sum(r.output_norm for r in self._history) / len(self._history)
                    if self._history
                    else 0.0
                ),
                "input_max": max((r.input_norm for r in self._history), default=0.0),
                "output_max": max((r.output_norm for r in self._history), default=0.0),
            },
        }


def energy_from_mass(mass_kg: float, *, c_m_per_s: float = 299_792_458.0) -> float:
    """Return physical rest energy E=mc² in joules for a physical mass.

    This helper is deliberately separate from latent-space flow. Do not pass
    semantic activation magnitudes as mass; they have no such calibrated unit.
    """
    if not math.isfinite(mass_kg) or mass_kg < 0.0:
        raise ValueError("mass_kg must be finite and non-negative")
    if not math.isfinite(c_m_per_s) or c_m_per_s <= 0.0:
        raise ValueError("c_m_per_s must be finite and positive")
    return mass_kg * c_m_per_s**2
