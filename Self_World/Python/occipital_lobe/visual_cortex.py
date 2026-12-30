"""Visual cortex — the learned "what" stream, restored on neural signals.

The architecture mirrors the ventral hierarchy, with the division of
labor biology actually uses:

    eye (genesis_body.Eye, Rust)
      └─ afferents: ganglion / rg / by / bipolar / rod / motion maps
    occipital_lobe::cortex (Rust, ``Eye.ventral_features``)
      └─ V1→V4: oriented Gabor energy → position × channel ×
         orientation descriptor (the innate, experience-expectant stage)
    VTCFeatureSpace (occipital_lobe.vtc)
      └─ incremental PCA → 32-dim view-invariant descriptor
    MemoryBridge (occipital_lobe.mtl_bridge)
      └─ one-shot ridge binding VTC → concept embeddings (MTL)
    ConceptNetwork / EmbeddingStore
      └─ the semantic memory the bridge binds into

What changed from the retired Python occipital package: V1 sparse
coding and V4 dictionary learning are gone — the Rust cortical stage
replaced them with the standard computational model (oriented
quadrature filtering + pooling) computed on the eye's actual
retinogeniculate signals rather than on pixels. The learned,
experience-dependent stages — VTC and the MTL bridge — are unchanged
code that was always the memory half of the system.

The predictive loop is preserved: ``see`` compares the current VTC
vector against the top-down prediction generated for the last
recognized concept, and ``imagine`` runs concept → VTC for the
generative direction.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from Self_World.Python.occipital_lobe.mtl_bridge import MemoryBridge
from Self_World.Python.occipital_lobe.vtc import VTCFeatureSpace

try:
    _body: Any = __import__("genesis_body")
except Exception:  # noqa: BLE001 — the eye is optional; degrade silently
    _body = None

if TYPE_CHECKING:
    from Self_World.Python.temporal_lobe.concepts import ConceptNetwork, EmbeddingStore

logger = logging.getLogger(__name__)

#: V4-descriptor length produced by ``occipital_lobe::cortex`` —
#: 8×8 macrocells × 6 afferent channels × 4 orientations.
VENTRAL_FEATURE_DIM = 8 * 8 * 6 * 4


@dataclass
class VisualPercept:
    """A complete visual percept from the cortical hierarchy.

    This is what Genesis cognitively experiences when it sees
    something — the result of the eye's afferents through the Rust
    V1→V4 stage, the VTC invariant descriptor, and the MTL
    recognition, plus the predictive error against the top-down
    prediction.
    """

    # Recognized concept (if any)
    concept: str | None = None
    confidence: float = 0.0

    # Top-k concept matches
    candidates: list[tuple[str, float]] = field(default_factory=list)

    # Scene readout from the eye's look()
    v1_summary: str = ""
    dominant_color: str = ""
    brightness: float = 0.0
    illuminant: str = ""

    # VTC invariant descriptor
    vtc_vector: np.ndarray | None = None

    # Predictive coding error: ||vtc - predicted_vtc||
    vtc_prediction_error: float = 0.0

    # Overall surprise — prediction error plus recognition failure
    surprise: float = 0.0

    # Whether this was a novel experience (high surprise, no recognition)
    is_novel: bool = False

    def describe(self) -> str:
        """Topic marker for the language engine.

        The percept's semantics travel in ``Thought`` metadata
        (concept, candidates, color, surprise); this returns the topic
        the content slot composes around. The first-person voice is
        composed by the generator, not recited from here.
        """
        return "see"


class VisualCortex:
    """The learned ventral stream: eye afferents → VTC → MTL.

    The front-end (transduction, afferent maps, oriented form
    analysis) is the mathematical eye and the Rust occipital stage;
    this class owns the plastic half — the VTC feature space and the
    medial-temporal bridge that binds visual descriptors to concepts
    in one shot.

    Usage:
        cortex = VisualCortex(embeddings, network)
        percept = cortex.see(image_array)      # recognize
        cortex.learn_from_image(image, "tree") # bind concept
        vtc = cortex.imagine("tree")           # top-down generate
    """

    def __init__(
        self,
        embeddings: EmbeddingStore | None = None,
        network: ConceptNetwork | None = None,
        eye=None,
        vtc_n_components: int = 32,
        embedding_dim: int = 193,
    ) -> None:
        """Initialize the visual cortex.

        Args:
            embeddings: concept embedding store (for MTL bridge).
            network: concept network (for concept lookup).
            eye: a ``genesis_body.Eye`` to perceive through. When
                ``None`` one is created lazily — a dedicated eye for
                offline images (e.g. Wikipedia lead images), which is
                the same transduction she applies to the world.
            vtc_n_components: number of VTC PCA components.
            embedding_dim: dimensionality of concept embeddings.
        """
        self.embeddings = embeddings
        self.network = network
        self._eye = eye
        self._eye_failed = eye is None and _body is None

        # VTC — the learned invariant "what" representation
        self.vtc = VTCFeatureSpace(
            input_dim=VENTRAL_FEATURE_DIM,
            n_components=vtc_n_components,
        )

        # MTL bridge — VTC → concept embeddings
        self.mtl = MemoryBridge(
            vtc_dim=vtc_n_components,
            embedding_dim=embedding_dim,
        )

        # Top-down prediction state: the VTC vector predicted for the
        # last recognized concept — the generative comparison target.
        self._vtc_prediction: np.ndarray | None = None

        # The most recent percept — the status surface reports what
        # she last saw through this stream (regime, surprise, error).
        self._last_percept: VisualPercept | None = None

        # Load persisted state
        self._load_all()

    # ── The eye ────────────────────────────────────────────────

    def _get_eye(self):
        """Get or lazily create the mathematical eye."""
        if self._eye is None and not self._eye_failed:
            if _body is not None and hasattr(_body, "Eye"):
                try:
                    self._eye = _body.Eye(42)
                except Exception as e:  # noqa: BLE001
                    logger.debug(f"visual_cortex._get_eye: {e!r}")
                    self._eye_failed = True
            else:
                self._eye_failed = True
        return self._eye

    def _ventral_features(self, frame: np.ndarray) -> tuple[dict, np.ndarray | None]:
        """Run one frame through the eye and return (look, features).

        ``look`` is the eye's full cortical readout dict (scene
        percept + Retinex illumination + the chromatic-adapted frame
        ``adapted_rgb24`` with its dimensions); ``features`` is the
        V4-like descriptor from the retained ganglion maps — the input
        VTC consumes. ``Eye.look`` applies the Retinex light/surface
        split before perceiving, so those ganglion maps and the
        descriptor come from the adapted surface frame, not raw pixels.
        Returns ``(look, None)`` when the eye isn't built.
        """
        eye = self._get_eye()
        if eye is None or frame.ndim != 3 or frame.shape[2] != 3:
            return {}, None
        try:
            h, w = frame.shape[:2]
            data = np.ascontiguousarray(frame, dtype=np.uint8)
            # Each call is a different still — the eye's frame-to-frame
            # state (retinal persistence, gaze deltas) would otherwise
            # difference unrelated images in the motion channel.
            reset = getattr(eye, "reset", None)
            if reset is not None:
                reset()
            look = eye.look(w, h, data.tobytes(), 1.0 / 30.0, 1.0)
            feats = np.asarray(eye.ventral_features(), dtype=np.float64)
            if feats.size != VENTRAL_FEATURE_DIM:
                return look, None
            return look, feats
        except Exception as e:  # noqa: BLE001
            logger.debug(f"visual_cortex._ventral_features: {e!r}")
            return {}, None

    # ── Seeing ─────────────────────────────────────────────────

    def see(
        self,
        frame: np.ndarray,
        learn: bool = True,
    ) -> VisualPercept:
        """Process an image through the cortical hierarchy.

        Args:
            frame: H×W×3 uint8 RGB image.
            learn: if True, update the VTC PCA basis.

        Returns:
            VisualPercept with recognition result and prediction error.
        """
        look, feats = self._ventral_features(frame)
        if feats is None:
            percept = VisualPercept(
                v1_summary="The view is too small to resolve.",
                is_novel=True,
            )
            self._last_percept = percept
            return percept

        # VTC: project the V4-like descriptor into invariant space.
        # process() expects (n_units, n_features); a single descriptor
        # is one "unit" — its mean over axis 0 is itself.
        vtc_vector = self.vtc.process(feats.reshape(1, -1), learn=learn)

        # MTL: concept recognition
        concept, confidence = self.mtl.recognize(vtc_vector)
        candidates = self.mtl.recognize_all(vtc_vector, k=5)

        # Predictive coding: compare against the top-down prediction
        # for the previously recognized concept, then update the
        # prediction from this recognition (concept → VTC).
        vtc_error = self._compute_vtc_error(vtc_vector)
        if concept and confidence > 0.3 and self.embeddings is not None:
            concept_vec = self.embeddings.get_concept_vector(concept)
            if concept_vec is not None:
                predicted_vtc = self.mtl.generate(concept_vec)
                if predicted_vtc is not None:
                    self._vtc_prediction = predicted_vtc

        surprise = vtc_error + (0.5 if (confidence < 0.3 or concept is None) else 0.0)
        is_novel = surprise > 0.5 and (confidence < 0.3 or concept is None)

        percept = VisualPercept(
            concept=concept,
            confidence=confidence,
            candidates=candidates,
            v1_summary=str(look.get("visual_regime", "") or ""),
            dominant_color=str(look.get("dominant_color", "") or ""),
            brightness=float(look.get("scene_luminance", 0.0) or 0.0),
            illuminant=str(look.get("illuminant_name", "") or ""),
            vtc_vector=vtc_vector,
            vtc_prediction_error=vtc_error,
            surprise=surprise,
            is_novel=is_novel,
        )
        self._last_percept = percept
        return percept

    def learn_from_image(
        self,
        frame: np.ndarray,
        concept_name: str,
    ) -> bool:
        """Learn a visual-concept association from an image encountered in context.

        This is called automatically when Genesis encounters an image
        while learning (e.g., the lead image of a Wikipedia article
        about "tree"). The image goes through the eye — transduction,
        afferent maps, cortical form analysis — and the resulting VTC
        descriptor is associated with the concept in one shot.

        Args:
            frame: H×W×3 uint8 RGB image.
            concept_name: concept ID in the network (e.g., "tree").

        Returns:
            True if the association was learned.
        """
        if self.embeddings is None:
            logger.debug("Cannot learn visual association — no embedding store")
            return False

        # Get concept embedding
        concept_vec = self.embeddings.get_concept_vector(concept_name)
        if concept_vec is None:
            logger.debug(f"Cannot learn visual association — no embedding for '{concept_name}'")
            return False

        # Process image through the eye → VTC (learning enabled so
        # the feature space adapts to this image too)
        percept = self.see(frame, learn=True)
        if percept.vtc_vector is None:
            logger.debug("Cannot learn visual association — VTC vector is None")
            return False

        # Learn the association in the MTL bridge
        self.mtl.learn_association(
            vtc_vector=percept.vtc_vector,
            concept_name=concept_name,
            concept_embedding=concept_vec,
        )

        # Save state
        self._save_all()

        logger.info(
            f"Visual cortex learned: '{concept_name}' from image "
            f"({self.mtl.n_examples} total associations, "
            f"{self.mtl.n_concepts} concepts)"
        )
        return True

    def imagine(self, concept_name: str) -> np.ndarray | None:
        """Generate a VTC feature vector from a concept (imagination).

        This is the top-down generative path: concept → VTC → predicted
        visual features. Used for imagination and connecting to the
        art/drawing system.

        Args:
            concept_name: concept to imagine.

        Returns:
            Predicted VTC vector, or None if not possible.
        """
        if self.embeddings is None:
            return None
        concept_vec = self.embeddings.get_concept_vector(concept_name)
        if concept_vec is None:
            return None
        return self.mtl.generate(concept_vec)

    def pretrain(self, frames: list[np.ndarray], n_iters: int = 1) -> None:
        """Adapt the VTC feature space on a set of natural images.

        Unsupervised — the PCA basis learns the principal variations
        of the cortical descriptors, giving the system a foundation
        before teaching specific concepts, mirroring how the visual
        system refines its feature space through experience.

        Args:
            frames: list of H×W×3 uint8 RGB images.
            n_iters: number of passes over the image set.
        """
        logger.info(f"Pre-training visual cortex on {len(frames)} images, {n_iters} iterations")
        for iteration in range(n_iters):
            for i, frame in enumerate(frames):
                self.see(frame, learn=True)
                if (i + 1) % 10 == 0:
                    logger.info(
                        f"  pretrain iter {iteration + 1}/{n_iters} image {i + 1}/{len(frames)}"
                    )
        self._save_all()
        logger.info("Pre-training complete")

    # ── Predictive coding error ────────────────────────────────

    def _compute_vtc_error(self, vtc: np.ndarray) -> float:
        """Compute VTC prediction error against the top-down prediction."""
        if self._vtc_prediction is not None and self._vtc_prediction.shape == vtc.shape:
            diff = vtc - self._vtc_prediction
            return float(np.linalg.norm(diff))
        return 0.0

    # ── Persistence ────────────────────────────────────────────

    def _save_all(self) -> None:
        """Save all components to disk."""
        try:
            self.vtc.save()
            self.mtl.save()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"visual_cortex._save_all: {e!r}")

    def _load_all(self) -> None:
        """Load all components from disk."""
        vtc_loaded = self.vtc.load()
        mtl_loaded = self.mtl.load()
        if vtc_loaded or mtl_loaded:
            logger.info(
                f"Visual cortex loaded: VTC={'yes' if vtc_loaded else 'no'} "
                f"MTL={'yes' if mtl_loaded else 'no'} "
                f"({self.mtl.n_examples} teaching examples, "
                f"{self.mtl.n_concepts} concepts)"
            )

    def save(self) -> None:
        """Save all visual cortex state to disk."""
        self._save_all()

    # ── Status ─────────────────────────────────────────────────

    def status(self) -> dict:
        """Return status summary for CLI/debugging."""
        status: dict[str, Any] = {
            "vtc_samples": self.vtc._n_samples,
            "vtc_has_pca": self.vtc._components is not None,
            "mtl_examples": self.mtl.n_examples,
            "mtl_concepts": self.mtl.n_concepts,
            "mtl_trained": self.mtl.W is not None,
            # Reconstruction fidelity — how faithfully the bridge
            # round-trips embeddings and VTC cycles.
            "mtl_embedding_reconstruction_mse": self.mtl.embedding_reconstruction_mse,
            "mtl_embedding_reconstruction_relative_error": (
                self.mtl.embedding_reconstruction_relative_error
            ),
            "mtl_embedding_reconstruction_cosine": self.mtl.embedding_reconstruction_cosine,
            "mtl_vtc_cycle_reconstruction_mse": self.mtl.vtc_cycle_reconstruction_mse,
            "mtl_vtc_cycle_reconstruction_relative_error": (
                self.mtl.vtc_cycle_reconstruction_relative_error
            ),
        }
        last = self._last_percept
        if last is not None:
            status["last_percept"] = {
                "concept": last.concept,
                "confidence": round(last.confidence, 4),
                "v1_summary": last.v1_summary,
                "dominant_color": last.dominant_color,
                "brightness": round(last.brightness, 4),
                "illuminant": last.illuminant,
                "vtc_prediction_error": round(last.vtc_prediction_error, 4),
                "surprise": round(last.surprise, 4),
                "is_novel": last.is_novel,
            }
        return status
