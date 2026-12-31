"""Geometric latent-state model for Genesis's self subsystem.

This module is NumPy-native so the self model does not require PyTorch or a
pretrained model. It implements explicit, testable geometric operations:
a positive-definite narrative metric, agency/ownership coordinates,
Grassmannian projection, a residual-based consistency metric, and a
structure-preserving linear Hamiltonian flow.

The names describe mathematical constructions, not claims of consciousness,
qualia, biological equivalence, or measured subjective experience. In
particular, the consistency metric is a residual-induced metric, not Fisher
information unless a probability model and likelihood are supplied.
"""

from __future__ import annotations

import hashlib
import math
import threading
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

__all__ = [
    "AgencyOwnershipFiberBundle",
    "AutopoieticSymplecticFlow",
    "GrassmannianSubspaceModule",
    "NarrativeAgencyBaseManifold",
    "SelfConsistencyInformationGeometry",
    "SelfLatentSpaceArchitecture",
]


def _matrix(value: Any, name: str) -> FloatArray:
    """Convert a finite rank-2 input to float64 without silently reshaping it."""
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2:
        raise ValueError(f"{name} must be a rank-2 array; got shape {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _orthonormal_lift(source_dim: int, target_dim: int, *, shift: float) -> FloatArray:
    """Deterministic isometric lift R^source_dim → R^target_dim.

    QR-orthonormalized sin/cos features give a fixed, distance-preserving
    coordinate map — the same unlearned-projection family used by the
    fiber bundle, here serving as an explicit cross-domain map. Row
    vectors lift as ``x @ lift``; ``target_dim`` must be >= ``source_dim``.
    """
    if target_dim < source_dim:
        raise ValueError("orthonormal lift requires target_dim >= source_dim")
    rows = np.arange(1, target_dim + 1, dtype=np.float64)[:, None]
    cols = np.arange(1, source_dim + 1, dtype=np.float64)[None, :]
    raw = np.sin((rows * cols + shift) * np.sqrt(2.0)) + np.cos(
        (rows * cols - shift) * np.sqrt(3.0)
    )
    basis, _ = np.linalg.qr(raw, mode="reduced")
    return basis.T.copy()


@dataclass(slots=True)
class NarrativeAgencyBaseManifold:
    """Construct a positive-definite metric over narrative coordinates.

    The efficacy scalar is bounded before exponentiation to prevent overflow.
    The metric is exp(-efficacy) I + alpha x xᵀ, which is positive definite
    for finite x and strictly positive efficacy scale.
    """

    base_dim: int = 4
    coupling: float = 0.1

    def __post_init__(self) -> None:
        _positive_int(self.base_dim, "base_dim")
        if not np.isfinite(self.coupling) or self.coupling < 0:
            raise ValueError("coupling must be finite and non-negative")

    def forward(self, narrative_coords: Any, causal_efficacy: Any) -> tuple[FloatArray, FloatArray]:
        coords = _matrix(narrative_coords, "narrative_coords")
        efficacy = np.asarray(causal_efficacy, dtype=np.float64)
        if coords.shape[1] != self.base_dim:
            raise ValueError(
                f"narrative_coords must have {self.base_dim} columns; got {coords.shape[1]}"
            )
        if efficacy.shape not in {(coords.shape[0],), (coords.shape[0], 1)}:
            raise ValueError("causal_efficacy must have shape (batch,) or (batch, 1)")
        if not np.isfinite(efficacy).all():
            raise ValueError("causal_efficacy must contain only finite values")
        weight = np.exp(-np.clip(efficacy.reshape(-1), -5.0, 5.0))
        identity = np.broadcast_to(
            np.eye(self.base_dim, dtype=np.float64),
            (coords.shape[0], self.base_dim, self.base_dim),
        )
        metric = weight[:, None, None] * identity
        metric = metric + self.coupling * np.einsum("bi,bj->bij", coords, coords)
        return metric.copy(), weight


@dataclass(slots=True)
class AgencyOwnershipFiberBundle:
    """Encode inputs into base coordinates plus data-dependent torus phases.

    Torus phases are derived from distinct input coordinates, not from adding
    fixed offsets to one scalar (which would create redundant phases).
    """

    input_dim: int = 8
    toroidal_factors: int = 4
    fiber_dim: int = 32

    def __post_init__(self) -> None:
        _positive_int(self.input_dim, "input_dim")
        _positive_int(self.toroidal_factors, "toroidal_factors")
        _positive_int(self.fiber_dim, "fiber_dim")

    @property
    def output_dim(self) -> int:
        return self.fiber_dim + 2 * self.toroidal_factors

    def forward(self, ego_inputs: Any) -> FloatArray:
        inputs = _matrix(ego_inputs, "ego_inputs")
        if inputs.shape[1] != self.input_dim:
            raise ValueError(f"ego_inputs must have {self.input_dim} columns")
        # Deterministic, bounded projection: no hidden random initialization,
        # external model, or falsely implied training. The caller can replace
        # this projection with a learned encoder when a learning rule exists.
        source = np.tanh(inputs)
        indices = np.arange(1, self.input_dim + 1, dtype=np.float64)
        rows = np.arange(1, self.fiber_dim + 1, dtype=np.float64)[:, None]
        projection = np.sin(rows * indices[None, :] * np.sqrt(2.0))
        projection /= np.linalg.norm(projection, axis=1, keepdims=True)
        base = np.tanh(source @ projection.T)
        phase_indices = np.arange(self.toroidal_factors) % self.input_dim
        phases = np.pi * np.tanh(inputs[:, phase_indices])
        torus = np.concatenate((np.sin(phases), np.cos(phases)), axis=1)
        return np.concatenate((base, torus), axis=1)


@dataclass(slots=True)
class GrassmannianSubspaceModule:
    """Project states onto a fixed k-dimensional subspace of Rⁿ.

    The basis is constructed deterministically and orthonormalized by QR.
    A projector is symmetric and idempotent up to floating-point tolerance.
    """

    latent_dim: int
    subspace_dim: int

    def __post_init__(self) -> None:
        _positive_int(self.latent_dim, "latent_dim")
        _positive_int(self.subspace_dim, "subspace_dim")
        if self.subspace_dim > self.latent_dim:
            raise ValueError("subspace_dim cannot exceed latent_dim")
        rows = np.arange(1, self.latent_dim + 1, dtype=np.float64)[:, None]
        cols = np.arange(1, self.subspace_dim + 1, dtype=np.float64)[None, :]
        raw = np.sin(rows * cols * np.sqrt(2.0)) + np.cos(rows * cols * np.sqrt(3.0))
        basis, _ = np.linalg.qr(raw, mode="reduced")
        self._basis = basis
        self._projector = basis @ basis.T

    _basis: FloatArray = field(init=False)
    _projector: FloatArray = field(init=False)

    def forward(self, states: Any) -> tuple[FloatArray, FloatArray]:
        values = _matrix(states, "states")
        if values.shape[1] != self.latent_dim:
            raise ValueError(f"states must have {self.latent_dim} columns")
        return values @ self._projector, self._projector.copy()

    def coordinates(self, states: Any) -> FloatArray:
        """Recover the k-dimensional coordinates on the subspace.

        ``forward`` returns states in ambient space; this returns the
        same information in the subspace's own basis — the coefficients
        ``basisᵀx`` a Grassmannian point actually lives in.
        """
        values = _matrix(states, "states")
        if values.shape[1] != self.latent_dim:
            raise ValueError(f"states must have {self.latent_dim} columns")
        return values @ self._basis


@dataclass(slots=True)
class SelfConsistencyInformationGeometry:
    """Measure prediction residuals with an explicitly defined metric.

    The predictor is an identity map by default: without training data, a
    randomly initialized prediction network would add arbitrary behavior.
    An optional linear map may be supplied by the caller. The residual metric
    I + r rᵀ is positive definite, but is not called Fisher information.
    """

    latent_dim: int
    predictor: FloatArray | None = None

    def __post_init__(self) -> None:
        _positive_int(self.latent_dim, "latent_dim")
        if self.predictor is not None:
            self.predictor = _matrix(self.predictor, "predictor")
            if self.predictor.shape != (self.latent_dim, self.latent_dim):
                raise ValueError("predictor must have shape (latent_dim, latent_dim)")

    def forward(
        self, self_states: Any, observed_actions: Any
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        states = _matrix(self_states, "self_states")
        actions = _matrix(observed_actions, "observed_actions")
        if states.shape[1] != self.latent_dim:
            raise ValueError(f"self_states must have {self.latent_dim} columns")
        if actions.shape != states.shape:
            raise ValueError("observed_actions must match self_states shape")
        predicted = states if self.predictor is None else states @ self.predictor.T
        residual = predicted - actions
        metric = np.broadcast_to(
            np.eye(self.latent_dim, dtype=np.float64),
            (states.shape[0], self.latent_dim, self.latent_dim),
        ).copy()
        metric += np.einsum("bi,bj->bij", residual, residual)
        loss = np.einsum("bi,bi->b", residual, residual)
        return metric, loss, predicted


@dataclass(slots=True)
class AutopoieticSymplecticFlow:
    """Advance a canonical linear Hamiltonian system with a symplectic step.

    H(z) = 1/2 zᵀ K z, with symmetric positive-definite K. The implicit
    midpoint update is symplectic for this linear Hamiltonian system, unlike
    explicit Euler, which generally does not preserve the symplectic form.
    This is a mathematical dynamical model, not a biological self-preservation
    mechanism.
    """

    dim: int
    stiffness: float = 1.0

    def __post_init__(self) -> None:
        _positive_int(self.dim, "dim")
        if self.dim % 2:
            raise ValueError("symplectic phase-space dimension must be even")
        if not np.isfinite(self.stiffness) or self.stiffness <= 0:
            raise ValueError("stiffness must be finite and positive")
        half = self.dim // 2
        self._J = np.block(
            [
                [np.zeros((half, half)), np.eye(half)],
                [-np.eye(half), np.zeros((half, half))],
            ]
        )
        self._A = self._J * self.stiffness

    _J: FloatArray = field(init=False)
    _A: FloatArray = field(init=False)

    def forward(self, z: Any, dt: float = 0.01) -> FloatArray:
        state = _matrix(z, "z")
        if state.shape[1] != self.dim:
            raise ValueError(f"z must have {self.dim} columns")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        half_step = 0.5 * dt * self._A
        left = np.eye(self.dim) - half_step
        right = np.eye(self.dim) + half_step
        return np.linalg.solve(left, (right @ state.T)).T


class SelfLatentSpaceArchitecture:
    """Compose the geometric self-state modules into one explicit pipeline.

    Each observed signal is encoded into the agency fiber; the symplectic
    flow then evolves the previous self-state forward as the prior
    prediction, so the consistency residual is surprise relative to the
    self-model's own dynamics (predictive processing). Welford statistics
    accumulate a distribution over self-states over time.
    """

    def __init__(
        self,
        base_dim: int = 4,
        input_dim: int = 8,
        latent_fiber_dim: int = 32,
        subspace_dim: int = 16,
        toroidal_factors: int = 4,
        flow_stiffness: float = 1.0,
    ) -> None:
        self.base_manifold = NarrativeAgencyBaseManifold(base_dim=base_dim)
        self.agency_bundle = AgencyOwnershipFiberBundle(
            input_dim=input_dim,
            toroidal_factors=toroidal_factors,
            fiber_dim=latent_fiber_dim,
        )
        total_dim = self.agency_bundle.output_dim
        self.grassmannian = GrassmannianSubspaceModule(total_dim, subspace_dim)
        self.consistency_geometry = SelfConsistencyInformationGeometry(total_dim)
        self.autopoietic_flow = AutopoieticSymplecticFlow(total_dim, flow_stiffness)
        from Inner_World.Python.latent_spaces.boundaries import (
            Boundary,
            LatentSpaceGraph,
        )
        from Inner_World.Python.latent_spaces.personal_latent_spacetime import (
            LatentDomain,
            PersonalLatentSpacetime,
        )

        # Personal latent spacetime — independent self/inner/outer metrics.
        self.personal_spacetime = PersonalLatentSpacetime(
            dimensions={
                LatentDomain.SELF: self.agency_bundle.output_dim,
                LatentDomain.INNER: 64,
                LatentDomain.OUTER: 64,
            }
        )
        self._personal_self_domain = LatentDomain.SELF
        self._latent_time = 0.0
        # Online sufficient statistics over observed self-states (Welford
        # mean/M2), matching the language latent space: the self model
        # tracks a distribution of states, not only the latest point.
        self_dim = self.agency_bundle.output_dim
        self._mean = np.zeros(self_dim, dtype=np.float64)
        self._m2 = np.zeros((self_dim, self_dim), dtype=np.float64)
        # observe_signal() runs from the think path and from inner-life
        # world-event paths on different threads — one lock, same
        # discipline as the language latent space.
        self._lock = threading.RLock()
        # Typed latent-domain boundaries (self/inner/outer) — explicit flows only.
        self.domain_graph = LatentSpaceGraph()
        # Language is a modality, not a vesica region: comprehended inbound
        # utterances enter from the outer world, self-generated outbound
        # language rises from the inner world, and both may cross into self
        # geometry only through these registered boundaries. The matrix is
        # a deterministic isometric lift — an unlearned placeholder a
        # learned encoder can replace — not semantic grounding.
        from Inner_World.Python.latent_spaces.language_latent_space import (
            _LATENT_DIM as _LANG_DIM,
        )

        self._language_dim = _LANG_DIM
        language_lift = _orthonormal_lift(_LANG_DIM, self_dim, shift=0.75)
        lift_matrix = tuple(tuple(float(v) for v in row) for row in language_lift.T)
        self.domain_graph.add_boundary(
            Boundary(
                name="inbound_language_to_self",
                source=LatentDomain.OUTER,
                target=LatentDomain.SELF,
                matrix=lift_matrix,
            )
        )
        self.domain_graph.add_boundary(
            Boundary(
                name="outbound_language_to_self",
                source=LatentDomain.INNER,
                target=LatentDomain.SELF,
                matrix=lift_matrix,
            )
        )
        # Isometric lifts into the 64-d inner and outer personal spaces.
        # Distinct shifts keep the two geometries from coinciding; the lift
        # is the only sanctioned path signal takes into those domains.
        self._domain_lifts = {
            LatentDomain.INNER: _orthonormal_lift(self_dim, 64, shift=0.0),
            LatentDomain.OUTER: _orthonormal_lift(self_dim, 64, shift=1.31),
        }
        # Kind prefixes that declare an inner- or outer-world origin.
        self._kind_domains = {
            "thought": LatentDomain.INNER,
            "dream": LatentDomain.INNER,
            "drive": LatentDomain.INNER,
            "world": LatentDomain.OUTER,
            "percept": LatentDomain.OUTER,
        }
        # Every tract needs its opposite: the language boundaries above are
        # feedforward, so self also holds the return edges — efference and
        # re-entry back into the outer and inner worlds. They reuse the same
        # isometric lifts the signal records take into those domains, which
        # makes each pair a consistent geometry rather than two unrelated
        # maps. Return flows carry their own categories (predictions,
        # imagery, efference copy) — never the inbound "utterance" code,
        # which belongs to the 32-d language geometry, not the 64-d world
        # spaces the return edges write into.
        for return_domain in (LatentDomain.OUTER, LatentDomain.INNER):
            lift = self._domain_lifts[return_domain]
            self.domain_graph.add_boundary(
                Boundary(
                    name=f"self_to_{return_domain.value}",
                    source=LatentDomain.SELF,
                    target=return_domain,
                    matrix=tuple(tuple(float(v) for v in row) for row in lift.T),
                )
            )
        self._language_crossings = 0
        self._last_state: FloatArray | None = None
        self._observations = 0
        self._last_snapshot: dict[str, Any] = {}

    @property
    def observations(self) -> int:
        """Number of real signals integrated by observe_signal()."""
        with self._lock:
            return self._observations

    def observe_signal(
        self,
        content: str,
        *,
        kind: str,
        salience: float = 0.4,
        inbound: bool = True,
        addressed: bool = False,
        metadata: dict[str, Any] | None = None,
        dt: float = 0.01,
    ) -> dict[str, Any]:
        """Integrate a real thought or world event into the self-state.

        A stable digest turns actual content into bounded, reproducible
        features. The symplectic flow evolves the previous observation
        forward by ``dt`` to form the prior prediction; the consistency
        residual is surprise relative to the self-model's own dynamics —
        predictive processing, not a copy of the last state. The first
        observation predicts itself, avoiding fabricated initial surprise.
        This is deterministic feature coding, not semantic understanding.
        """
        with self._lock:
            return self._observe_signal(
                content,
                kind=kind,
                salience=salience,
                inbound=inbound,
                addressed=addressed,
                metadata=metadata,
                dt=dt,
            )

    def _observe_signal(
        self,
        content: str,
        *,
        kind: str,
        salience: float = 0.4,
        inbound: bool = True,
        addressed: bool = False,
        metadata: dict[str, Any] | None = None,
        dt: float = 0.01,
    ) -> dict[str, Any]:
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        if not isinstance(kind, str) or not kind:
            raise ValueError("kind must be a non-empty string")
        if not np.isfinite(salience) or not 0.0 <= salience <= 1.0:
            raise ValueError("salience must be finite and in [0, 1]")
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        payload = (kind + "\\0" + content[:4096]).encode("utf-8", errors="replace")
        digest = hashlib.sha256(payload).digest()
        ego = (np.frombuffer(digest[:8], dtype=np.uint8).astype(np.float64) / 127.5) - 1.0
        efficacy_value = 0.0
        if metadata:
            raw_efficacy = metadata.get("causal_efficacy", metadata.get("success", 0.0))
            try:
                efficacy_value = float(raw_efficacy)
            except (TypeError, ValueError):
                efficacy_value = 0.0
            if not np.isfinite(efficacy_value):
                efficacy_value = 0.0
        narrative = np.array(
            [
                [
                    salience,
                    float(inbound),
                    float(addressed),
                    min(len(content), 4096) / 4096.0,
                ]
            ],
            dtype=np.float64,
        )
        fiber = self.agency_bundle.forward(ego.reshape(1, -1))
        metric, efficacy_weight = self.base_manifold.forward(
            narrative, np.array([[efficacy_value]], dtype=np.float64)
        )
        # The symplectic flow is the self's autonomous dynamics: evolving the
        # previous observation forward by dt yields the prior prediction for
        # this one, so the consistency residual measures surprise relative
        # to the self-model's own evolution rather than to a copied last
        # state. The first observation predicts itself — no fabricated
        # initial surprise.
        predicted = (
            fiber.copy()
            if self._last_state is None
            else self.autopoietic_flow.forward(self._last_state.reshape(1, -1), dt=dt)
        )
        subspace, projector = self.grassmannian.forward(fiber)
        subspace_coords = self.grassmannian.coordinates(subspace)
        consistency_metric, coherence_loss, _ = self.consistency_geometry.forward(predicted, fiber)
        transition_residual = float(np.sqrt(max(0.0, float(coherence_loss[0]))))
        # Welford update over observed self-states — the self model keeps a
        # distribution (mean/M2), not only the most recent point.
        self._observations += 1
        observation = fiber[0]
        delta = observation - self._mean
        self._mean += delta / self._observations
        centered = observation - self._mean
        self._m2 += np.outer(delta, centered)
        covariance = (
            self._m2 / (self._observations - 1)
            if self._observations > 1
            else np.zeros_like(self._m2)
        )
        self._last_state = observation.copy()
        self._latent_time += float(dt)
        self.personal_spacetime.record(
            self._personal_self_domain,
            fiber[0],
            time_s=self._latent_time,
            event_id=f"self-signal:{self._observations}",
            confidence=salience,
            causes=(kind,),
        )
        # Signals whose kind declares an inner- or outer-world origin also
        # enter that personal spacetime domain, lifted isometrically — the
        # explicit cross-domain map. SELF always records; INNER/OUTER only
        # when the kind prefix says the signal came from there.
        routed = self._kind_domains.get(kind.split(":", 1)[0])
        if routed is not None:
            self.personal_spacetime.record(
                routed,
                observation @ self._domain_lifts[routed],
                time_s=self._latent_time,
                event_id=f"{routed.value}-signal:{self._observations}",
                confidence=salience,
                causes=(kind,),
            )
        self._last_snapshot = {
            "observations": self._observations,
            "kind": kind,
            "narrative_base_metric": metric[0].tolist(),
            "efficacy_weight": float(efficacy_weight[0]),
            "agency_fiber_states": fiber[0].tolist(),
            "grassmannian_subspace_states": subspace[0].tolist(),
            "grassmannian_subspace_coordinates": subspace_coords[0].tolist(),
            "grassmannian_projection_operator": projector.tolist(),
            "consistency_information_metric": consistency_metric[0].tolist(),
            "coherence_loss": float(coherence_loss[0]),
            "predicted_transition_state": predicted[0].tolist(),
            # The flow output IS the transition prediction now — the
            # symplectic evolution of the previous self-state is what the
            # consistency residual was measured against.
            "autopoietic_evolved_states": predicted[0].tolist(),
            "transition_residual": transition_residual,
            "state_mean": self._mean.tolist(),
            "state_covariance_diagonal": np.diag(covariance).tolist(),
        }
        return deepcopy(self._last_snapshot)

    def snapshot(self) -> dict[str, Any]:
        """Return a detached snapshot of the most recent integrated signal."""
        with self._lock:
            return deepcopy(self._last_snapshot)

    def personal_spacetime_snapshot(self):
        """Independent self/inner/outer latent-spacetime diagnostics."""
        return self.personal_spacetime.snapshot()

    def domain_topology(self):
        """Typed-boundary diagnostics for the latent domain graph."""
        return self.domain_graph.topology()

    def cross_language_state(
        self,
        values: Any,
        *,
        category: str = "utterance",
        confidence: float = 1.0,
        direction: str = "inbound",
    ) -> dict[str, Any]:
        """Flow a language latent vector across the registered language boundary.

        Language is a modality, not a vesica region: an inbound utterance
        (heard or read) crosses OUTER→SELF, while outbound language she
        produced crosses INNER→SELF. Either way the state passes through an
        explicit boundary matrix, the crossing lands in the domain graph's
        audit history, and the crossed self-domain state is recorded in
        personal spacetime so cone relations see language influence on the
        self apex.
        """
        with self._lock:
            return self._cross_language_state(
                values, category=category, confidence=confidence, direction=direction
            )

    def _cross_language_state(
        self, values: Any, *, category: str, confidence: float, direction: str
    ) -> dict[str, Any]:
        from Inner_World.Python.latent_spaces.boundaries import LatentState
        from Inner_World.Python.latent_spaces.personal_latent_spacetime import LatentDomain

        if direction == "inbound":
            boundary_name = "inbound_language_to_self"
            source_domain = LatentDomain.OUTER
        elif direction == "outbound":
            boundary_name = "outbound_language_to_self"
            source_domain = LatentDomain.INNER
        else:
            raise ValueError("direction must be 'inbound' or 'outbound'")
        if not isinstance(category, str) or not category.strip():
            raise ValueError("category must be a non-empty string")
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be finite and in [0, 1]")
        vector = np.asarray(values, dtype=np.float64).reshape(-1)
        if vector.size != self._language_dim or not np.isfinite(vector).all():
            raise ValueError(f"language state must have {self._language_dim} finite coordinates")
        state = LatentState(
            domain=source_domain,
            values=tuple(float(v) for v in vector),
            category=category,
            confidence=float(confidence),
            timestamp=self._latent_time,
        )
        crossed = self.domain_graph.flow(boundary_name, state)
        self._language_crossings += 1
        self.personal_spacetime.record(
            self._personal_self_domain,
            np.asarray(crossed.values, dtype=np.float64),
            time_s=self._latent_time,
            event_id=f"language-crossing:{self._language_crossings}",
            confidence=confidence,
            causes=("language", category),
        )
        return {
            "boundary": boundary_name,
            "source": source_domain.value,
            "target": LatentDomain.SELF.value,
            "values": list(crossed.values),
            "category": crossed.category,
            "confidence": crossed.confidence,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize only bounded, JSON-compatible dynamic state."""
        with self._lock:
            return {
                "version": 1,
                "observations": self._observations,
                "last_state": None if self._last_state is None else self._last_state.tolist(),
                "latent_time": self._latent_time,
                "mean": self._mean.tolist(),
                "m2": self._m2.tolist(),
                "personal_spacetime": self.personal_spacetime.to_dict(),
                "last_snapshot": deepcopy(self._last_snapshot),
            }

    def restore(self, data: dict[str, Any]) -> None:
        """Validate a saved state fully before mutating the live instance."""
        with self._lock:
            self._restore(data)

    def _restore(self, data: dict[str, Any]) -> None:
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("unsupported self latent state")
        observations = data.get("observations")
        if isinstance(observations, bool) or not isinstance(observations, int) or observations < 0:
            raise ValueError("invalid self latent observation count")
        raw_state = data.get("last_state")
        state = None if raw_state is None else np.asarray(raw_state, dtype=np.float64)
        if observations == 0:
            if state is not None:
                raise ValueError("empty self latent state cannot have a previous vector")
        elif (
            state is None
            or state.shape != (self.agency_bundle.output_dim,)
            or not np.isfinite(state).all()
        ):
            raise ValueError("invalid self latent previous vector")
        snapshot = data.get("last_snapshot", {})
        if not isinstance(snapshot, dict):
            raise ValueError("invalid self latent snapshot")
        if observations:
            for key, shape in (
                (
                    "narrative_base_metric",
                    (self.base_manifold.base_dim, self.base_manifold.base_dim),
                ),
                ("agency_fiber_states", (self.agency_bundle.output_dim,)),
                ("grassmannian_subspace_states", (self.agency_bundle.output_dim,)),
                (
                    "grassmannian_projection_operator",
                    (self.agency_bundle.output_dim, self.agency_bundle.output_dim),
                ),
                (
                    "consistency_information_metric",
                    (self.agency_bundle.output_dim, self.agency_bundle.output_dim),
                ),
                ("predicted_transition_state", (self.agency_bundle.output_dim,)),
                ("autopoietic_evolved_states", (self.agency_bundle.output_dim,)),
            ):
                array = np.asarray(snapshot.get(key), dtype=np.float64)
                if array.shape != shape or not np.isfinite(array).all():
                    raise ValueError(f"invalid self latent snapshot field: {key}")
            loss = float(snapshot.get("coherence_loss", float("nan")))
            efficacy = float(snapshot.get("efficacy_weight", float("nan")))
            if not np.isfinite(loss) or loss < 0.0 or not np.isfinite(efficacy) or efficacy <= 0.0:
                raise ValueError("invalid self latent scalar state")
        # Cumulative latent time and the Welford statistics are optional in
        # older checkpoints; when absent they restart from zero, which is
        # the honest degraded state rather than a fabricated history.
        raw_time = data.get("latent_time", 0.0)
        try:
            latent_time = 0.0 if raw_time is None else float(raw_time)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid self latent time") from exc
        if isinstance(raw_time, bool) or not math.isfinite(latent_time) or latent_time < 0.0:
            raise ValueError("invalid self latent time")
        dim = self.agency_bundle.output_dim
        raw_mean = data.get("mean")
        mean = (
            np.zeros(dim, dtype=np.float64)
            if raw_mean is None
            else np.asarray(raw_mean, dtype=np.float64)
        )
        if mean.shape != (dim,) or not np.isfinite(mean).all():
            raise ValueError("invalid self latent mean")
        raw_m2 = data.get("m2")
        m2 = (
            np.zeros((dim, dim), dtype=np.float64)
            if raw_m2 is None
            else np.asarray(raw_m2, dtype=np.float64)
        )
        if m2.shape != (dim, dim) or not np.isfinite(m2).all():
            raise ValueError("invalid self latent second moment")
        spacetime_data = data.get("personal_spacetime")
        if spacetime_data is not None and not isinstance(spacetime_data, dict):
            raise ValueError("invalid personal latent spacetime checkpoint")
        # The spacetime checkpoint restores atomically on its own; it runs
        # only after every other field has validated, so a bad payload
        # cannot leave a half-restored self state.
        if spacetime_data is not None:
            self.personal_spacetime.restore(spacetime_data)
        self._observations = observations
        self._last_state = None if state is None else state.copy()
        self._latent_time = latent_time
        self._mean = mean
        self._m2 = m2
        self._last_snapshot = deepcopy(snapshot)
