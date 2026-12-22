"""Vision for Genesis — interprets the optic nerve's shared-memory feed.

This module is the bridge between the raw camera feed (the body's
optic nerve, read through ``genesis_client.optic_nerve``) and
Genesis's cognitive experience. It produces a structured scene percept
— color, objects, faces, lighting, and spatial layout as data — that
the language engine composes its report from.

The pipeline:

    nerve frame (shared memory)
        |
        v
    thalamic relay gate     -> the body's GET_OPTIC_STATE relay_gain;
        |                      NREM/REM blocks transmission at the
        |                      thalamus — a look through a closed gate
        |                      is a blind look (status "gated")
        v
    Eye optics              -> the body's own aperture (pupil_mm):
        |                      retinal irradiance gain + depth-of-field
        |                      blur applied before the receptors
        v
    Illumination (Retinex)  -> I = ρ·E split: the illuminant map, its
        |                      gradient (light direction), shadow
        |                      candidates, and the von Kries-adapted
        |                      image every cortical stage analyses
        v
    Color analysis          -> spatial color regions, lighting, mood
        |
        v
    Object recognition (IT) -> what things are, where they are
        |
        v
    Face recognition (FFA)  -> who is present
        |
        v
    V1 sparse coding        -> edges, contours, gamma (sublayer)
        |
        v
    Vision.see()            -> VisionScene (structured percept data)
        |                      + memory store
        |                      + concept network learning
        |                      + neurochemical modulation
        |                      + brain wave gamma update
        v
    caller -> language engine -> "I see Alice in warm light; there's
     a blue cup on the right and a laptop in the center."

The module emits perception, not prose: ``VisionScene`` carries the
scene's structure as data, and its report is composed downstream by
the language engine — it doesn't recite a template.
"""

from __future__ import annotations

import logging
import math
import numbers
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from occipital_lobe import V1Model, VisualField
from occipital_lobe.motion import MotionProcessor
from occipital_lobe.v1 import name_color
from parietal_lobe.saliency import SaliencyMap
from temporal_lobe import DetectedObject, ObjectRecognizer
from temporal_lobe.concepts import RelationType

from genesis_client.optic_nerve import (
    NAME as _OPTIC_NERVE_NAME,
)
from genesis_client.optic_nerve import (
    SCREEN_NAME as _SCREEN_NERVE_NAME,
)
from genesis_client.optic_nerve import (
    OpticNerve,
    latest_frame,
)
from genesis_client.protocol import (
    CHEM_ACETYLCHOLINE,
    CHEM_DOPAMINE,
    CHEM_NOREPINEPHRINE,
    CHEM_OXYTOCIN,
    EMOTIONAL_TAG_SIZE,
)
from genesis_client.swallow import note_swallowed

from ..epipolar import EpipolarProcessor, TwoViewReport
from ..lgn import LGNOutput, LGNRelay
from . import illumination, optics
from .phototransduction import PhototransductionCascade, PhototransductionState
from .recognition import FaceRecognizer

if TYPE_CHECKING:
    from limbic_system.emotion import EmotionalState

logger = logging.getLogger(__name__)

# Below this relay gain the thalamus is blocking sensory transmission
# (TRN inhibition in NREM; the near-block of REM). NREM sits near 0.02,
# REM near 0.08, drowsy/overwhelmed and waking phases well above 0.15 —
# so the gate is effectively the sleep boundary, not an arousal ramp.
_THALAMIC_BLOCK = 0.15

# The afferent nerves cortex can look through: the body's own eye and
# the screen-capture nerve a relay feeds (``genesis_optic_nerve`` and
# ``genesis_screen_nerve`` segments). A bare segment name also works —
# the map is a vocabulary, not a gate.
NERVE_SEGMENTS = {"optic": _OPTIC_NERVE_NAME, "screen": _SCREEN_NERVE_NAME}

# Corticothalamic feedback decays with a 20 s half-life after the last
# look — attention gain onto the dLGN persists only while cortex keeps
# attending vision, it is not a standing bias.
_OPTIC_ENGAGEMENT_HALF_LIFE_S = 20.0

# An unchanged scene re-encodes to episodic memory only while something
# in it still holds attention — a face (0.8), a dominant object, a vivid
# field. Below this an identical glance writes no duplicate episode:
# the hippocampus stores what is new or what is attended; a static
# mundane view is neither.
_REENCODE_SALIENCE = 0.7


@dataclass
class VisionScene:
    """The structured content of one glance — perception, not prose.

    This is data: what it actually perceived, as fields the language
    engine composes its report from. Nothing here is a sentence it
    recites; ``see()`` hands this to the caller, and the caller routes
    ``as_metadata()`` through the language engine.
    """

    # "ok" | "unavailable" | "mid_update" | "unprocessed" | "gated"
    status: str = "ok"
    # Which afferent nerve this look came through — "optic" (the
    # body's camera eye) or "screen" (the display-capture nerve).
    # Provenance, not prose: the report can say where it looked.
    nerve: str = "optic"
    # The thalamic relay gain the body reported for this look — None
    # when no optic reading was taken (older daemon, no client).
    relay_gate: float | None = None
    # The body's aperture for this look (mm) — the pupil that shaped
    # retinal irradiance and depth of field. 0.0 when the daemon did
    # not report one.
    pupil_mm: float = 0.0
    # The distance the lens was powered for during this look (m) —
    # the ciliary muscle's proprioceptive depth signal. None when the
    # eye rested at infinity or the body did not report one.
    focus_m: float | None = None
    # Eyelid transmission during this look — 1.0 open, ~0.5 drowsy.
    # The retinal image was already dimmed by it.
    lid: float = 1.0
    # Illumination decomposition — the light field this look was seen
    # under. ``illuminant`` names the light's colour; shadow_* the
    # share of the field reading as shadow and where its mass sits.
    illuminant: str = ""
    shadow_fraction: float = 0.0
    shadow_direction: str = ""  # "left" | "center" | "right" | ""
    light_level: str = ""
    dominant_color: str = ""
    warmth: str = ""
    brightness: float = 0.0
    faces: list[str] = field(default_factory=list)
    n_unknown_faces: int = 0
    # Each entry: {"name": ..., "color": ... or "", "position": ...}
    objects: list[dict[str, str]] = field(default_factory=list)
    light_direction: str = ""  # "left" / "right" / ""
    highly_structured: bool = False
    salience: float = 0.0
    # Per-region dominant colour names — {"left": "blue", "center":
    # "brown", ...} for left/center/right/top/bottom. Spatial colour
    # is what lets the report say where the colours are, not just that
    # one exists.
    color_regions: dict[str, str] = field(default_factory=dict)
    # How many V1 features came from opponent-colour channels rather
    # than luminance — structure only colour vision can see.
    chromatic_features: int = 0
    # Dorsal stream (MSTd): the two-view epipolar geometry between this
    # look and the last one — self-motion, heading, and parallax depth
    # as data. "still" | "turn" | "travel" | "unresolved", empty when
    # no pair exists yet or the dorsal stage failed.
    view_motion: str = ""
    view_direction: str = ""  # heading or swing: left/right/up/down/toward/away
    view_motion_deg: float = 0.0  # rotation between the looks, degrees
    near_structure: str = ""  # region of strongest parallax: left/center/right
    movers: int = 0  # independently-moving tracked structure
    # Two-view geometry detail — the degrees and fit quality behind
    # view_direction, so memory and the language engine keep the
    # measurement, not just the word.
    view_heading_deg: float = 0.0  # angle of travel off the optical axis
    view_bearing_deg: float = 0.0  # azimuth around the up-axis
    view_elevation_deg: float = 0.0  # above/below the eye-line, +up/−down
    view_epipole: str = ""  # focus of expansion, work-scale px "x,y"
    view_near_fraction: float = 0.0  # share of structure nearer than median
    view_mover_xy: str = ""  # mover centroid, work-scale px "x,y"
    view_fit: str = ""  # two-view fit quality: inliers + mean residual
    view_calibrated: bool = False  # fundamental + essential matrices solved
    # dLGN relay timing — how long the thalamic M/P/K split took and
    # when it finished stamping this look's streams.
    relay_ms: float = 0.0  # LGN processing time for this look
    relay_frame: int = 0  # relay's frame counter
    relay_done_at: float = 0.0  # latest stream timestamp (relay done)
    # What the relay's streams carried — the thalamic split's own
    # measurements: magnocellular luminance contrast, parvocellular
    # colour contrast, koniocellular blue-yellow opponent energy.
    relay_m_contrast: float = 0.0
    relay_p_contrast: float = 0.0
    relay_k_opponent: float = 0.0
    # The body's clock her sight kept time by — the cardiac carrier
    # frequency (Hz) at the moment of this look.
    carrier_hz: float = 0.0
    # Phototransduction cascade state — enzymatic dynamics of cone signaling.
    # None when the cascade is not active (e.g., no camera or gated).
    phototransduction: PhototransductionState | None = None
    # V1's own account of the structure it found — the dominant
    # contour's orientation/extent/colour and the leading feature
    # atoms, kept so episodic memory records what cortex actually
    # extracted, not just that a look happened.
    v1_note: str = ""
    # LIP — where the priority map says attention should land this
    # look: pixel-space winner, its map cell, the feature map that
    # contributed most, and the peak priority value.
    attention_x: float = 0.0
    attention_y: float = 0.0
    attention_map_x: int = 0
    attention_map_y: int = 0
    attention_feature: str = ""
    attention_peak: float = 0.0
    attention_scene_salience: float = 0.0
    # MT motion field summary — ego-motion proxy (share of the frame
    # that moved), the mean flow direction in degrees, and the fastest
    # cell's speed.
    motion_coverage: float = 0.0
    motion_flow_deg: float = 0.0
    motion_fastest: float = 0.0

    def as_metadata(self) -> dict:
        """The scene as language-engine metadata (the ``vision_scene`` slot)."""
        meta = {
            "nerve": self.nerve,
            "light": self.light_level,
            "warmth": self.warmth,
            "color": self.dominant_color,
            "faces": list(self.faces),
            "n_unknown_faces": self.n_unknown_faces,
            "objects": [dict(o) for o in self.objects],
            "light_direction": self.light_direction,
            "structured": self.highly_structured,
            "salience": self.salience,
            "regions": dict(self.color_regions),
            "chromatic_features": self.chromatic_features,
            "view_motion": self.view_motion,
            "view_direction": self.view_direction,
            "view_motion_deg": self.view_motion_deg,
            "near_structure": self.near_structure,
            "movers": self.movers,
            "view_heading_deg": self.view_heading_deg,
            "view_bearing_deg": self.view_bearing_deg,
            "view_elevation_deg": self.view_elevation_deg,
            "view_epipole": self.view_epipole,
            "view_near_fraction": self.view_near_fraction,
            "view_mover_xy": self.view_mover_xy,
            "view_fit": self.view_fit,
            "view_calibrated": self.view_calibrated,
            "relay_ms": self.relay_ms,
            "relay_frame": self.relay_frame,
            "relay_done_at": self.relay_done_at,
            "relay_m_contrast": self.relay_m_contrast,
            "relay_p_contrast": self.relay_p_contrast,
            "relay_k_opponent": self.relay_k_opponent,
            "carrier_hz": self.carrier_hz,
            "attention_x": self.attention_x,
            "attention_y": self.attention_y,
            "attention_map_x": self.attention_map_x,
            "attention_map_y": self.attention_map_y,
            "attention_feature": self.attention_feature,
            "attention_peak": self.attention_peak,
            "attention_scene_salience": self.attention_scene_salience,
            "illuminant": self.illuminant,
            "shadow_fraction": self.shadow_fraction,
            "shadow_direction": self.shadow_direction,
            "motion_coverage": self.motion_coverage,
            "motion_flow_deg": self.motion_flow_deg,
            "motion_fastest": self.motion_fastest,
            "focus_m": self.focus_m,
            "lid": self.lid,
        }
        if self.phototransduction is not None:
            meta["retinal_photocurrent"] = round(self.phototransduction.photocurrent, 4)
            meta["retinal_dark_seconds"] = round(self.phototransduction.time_since_light, 2)
        return meta

    def memory_text(self) -> str:
        """Compact structural record for episodic memory — data, not speech."""
        parts = [f"scene | {self.light_level} {self.warmth} {self.dominant_color}".rstrip()]
        if self.faces or self.n_unknown_faces:
            named = ",".join(self.faces) or "none"
            parts.append(f"faces: {named} (+{self.n_unknown_faces} unknown)")
        if self.objects:
            objs = ",".join(
                f"{o['name']}({o['color'] or '-'})@{o['position']}" for o in self.objects
            )
            parts.append(f"objects: {objs}")
        if self.color_regions:
            regions = ",".join(f"{place}={c}" for place, c in self.color_regions.items() if c)
            if regions:
                parts.append(f"regions: {regions}")
        if self.light_direction:
            parts.append(f"light: {self.light_direction}")
        if self.view_motion and self.view_motion != "still":
            motion = self.view_motion
            if self.view_direction:
                motion += f"-{self.view_direction}"
            if self.view_motion_deg:
                motion += f" {self.view_motion_deg:.0f}deg"
            parts.append(f"view: {motion}")
        if self.near_structure:
            parts.append(f"near: {self.near_structure}")
        if self.movers:
            parts.append(f"movers: {self.movers}")
        if self.view_heading_deg or self.view_bearing_deg or self.view_elevation_deg:
            parts.append(
                f"heading: {self.view_heading_deg:.0f}deg "
                f"bearing {self.view_bearing_deg:.0f} "
                f"elev {self.view_elevation_deg:+.0f}"
            )
        if self.view_epipole:
            parts.append(f"epipole: {self.view_epipole}")
        if self.view_near_fraction:
            parts.append(f"near_frac: {self.view_near_fraction:.2f}")
        if self.view_mover_xy:
            parts.append(f"mover_at: {self.view_mover_xy}")
        if self.view_fit:
            parts.append(f"fit: {self.view_fit}")
        if self.view_calibrated:
            parts.append("calibrated")
        if self.attention_peak > 0:
            parts.append(
                f"attend: {self.attention_feature or 'scene'}"
                f"@({self.attention_x:.0f},{self.attention_y:.0f})"
                f" p={self.attention_peak:.2f}"
            )
        if self.v1_note:
            parts.append(f"v1: {self.v1_note}")
        return " | ".join(parts)


class Vision:
    """Look through the optic nerve and produce a structured scene percept.

    Uses the V1Model (V1 sparse-coding model) to extract structured
    visual percepts -- edges, orientations, contours, and gamma power --
    rather than just dominant color. The occipital subsystem's interaction
    matrix M is plastic: what it sees reshapes how it sees the next
    thing.

    When object recognition models are available, it also identifies
    *what* things are — its "inferotemporal cortex" (IT). This is the
    ventral "what" pathway: it doesn't just see edges and colors, it
    sees objects — chairs, laptops, cups, books.

    When face recognition models are available, it also detects and
    identifies people in the frame — its "fusiform face area" (FFA).
    This is higher-order visual processing beyond V1: it doesn't just
    see shapes and colors, it sees *who* is there.
    """

    def __init__(self, occipital: V1Model | None = None) -> None:
        """Initialize the vision system."""
        self._available: bool | None = None
        self._last_color: str | None = None
        self._last_light: str | None = None
        # The occipital subsystem -- its primary visual cortex (V1).
        # Created lazily on first use so we don't pay the Gabor
        # dictionary construction cost if there's no camera.
        self._occipital: V1Model | None = occipital
        self._on_gamma: Callable[[float], None] | None = None
        # Facing orientation — which handedness her reports carry.
        # False (default): looking out — the raw capture reads the
        # way she faces the world: light on her right is field-right.
        # True: the mirror view — a single-axis reflection, the
        # handedness of someone facing her, so a raised right hand
        # reads "right" the way that person experiences it.
        self.mirror: bool = False
        # Sight callback — fired on every analyzed look with the
        # visual drive (salience × relay gain). The brain wave system
        # uses it for alpha blocking (the Berger effect): retinal
        # input reaching cortex suppresses occipital alpha whether
        # or not the look produced V1 features.
        self._on_sight: Callable[[float], None] | None = None
        # The body's master clock — her heart's carrier frequency.
        # Sight keeps time by it: each look's scene is stamped with
        # the rate the heartbeat was carrying when it landed.
        self._carrier_hz_fn: Callable[[], float] | None = None
        # Object recognition — its "inferotemporal cortex" (IT).
        # Lazily created on first use. Detects and identifies objects.
        self._object_recognizer: ObjectRecognizer | None = None
        self._last_objects: list[str] = []  # names of objects last seen
        # Face recognition — its "fusiform face area" (FFA).
        # Lazily created on first use. Detects and identifies people.
        self._face_recognizer: FaceRecognizer | None = None
        self._last_faces: list[str] = []  # names of people last seen
        # Person keys of last seen faces — names for recognized people,
        # "face:N" cluster ids for familiar strangers. This is what the
        # dyadic signature keys on; a name is optional, a person is not.
        self._last_person_keys: list[str] = []
        # Dorsal stream (MSTd): two-view epipolar geometry between
        # successive looks — self-motion and parallax depth. Lazily
        # created on first use, like the other sublayers.
        self._epipolar: EpipolarProcessor | None = None
        # The same stage per named nerve — two-view geometry relates
        # successive looks through ONE afferent, so the screen nerve
        # keeps its own pair history instead of contaminating the room
        # eye's motion parallax with desktop frames.
        self._epipolars: dict[str, EpipolarProcessor] = {}
        # The dLGN relay — the thalamic stage the optic signal crosses
        # before V1. Statefull per afferent for the same reason as the
        # epipolar stage: the M pathway's motion enhancement diffs
        # against the previous frame *through the same nerve*.
        self._lgn: LGNRelay | None = None
        self._lgns: dict[str, LGNRelay] = {}
        # Corticothalamic engagement — how strongly recent seeing has
        # been attending vision, decayed toward the next look. The
        # heartbeat pushes it to the body as SET_OPTIC_GAIN — V1's
        # layer-6 feedback onto the thalamic relay.
        self._optic_engagement = 0.0
        self._optic_engagement_at = 0.0
        # Phototransduction cascade — enzymatic model of cone signaling.
        # Lazily created on first use. Simulates the enzyme kinetics that
        # convert photon absorption into electrical signals.
        self._phototransduction: PhototransductionCascade | None = None
        # LIP — the parietal priority map: bottom-up feature maps
        # (intensity, colour, V1 orientation, MT motion) combined into
        # one saliency map, winner-take-all with inhibition-of-return.
        # This is *where* in the field attention lands, complementing
        # the ventral stream's *what*. NE gain sharpens the map's
        # contrast (Aston-Jones & Cohen 2005); recognized objects
        # supply the top-down goal bias.
        self._saliency = SaliencyMap()
        self._motion_proc = MotionProcessor()

    def set_gamma_callback(self, callback: Callable[[float], None]) -> None:
        """Register a callback for V1 gamma power updates.

        The brain wave system uses this to modulate occipital gamma
        synchrony based on what it actually sees.
        """
        self._on_gamma = callback

    def set_sight_callback(self, callback: Callable[[float], None]) -> None:
        """Register a callback fired on every analyzed look.

        Carries the visual drive — scene salience scaled by the
        thalamic relay gain the body reported for that look. Unlike
        the gamma feed (which needs V1 features), this fires whenever
        light reached cortex: alpha dropout needs only that input
        arrived.
        """
        self._on_sight = callback

    def set_carrier_callback(self, callback: Callable[[], float]) -> None:
        """Register the body's clock for sight.

        The callback returns her heart's carrier frequency (Hz). Each
        look's scene is stamped with it — the rate the heartbeat was
        carrying when the look landed — so sight's timing is kept by
        the body, not the wall clock.
        """
        self._carrier_hz_fn = callback

    def _carrier_hz(self) -> float:
        """Current carrier rate her sight keeps time by (0 when unbound)."""
        if self._carrier_hz_fn is None:
            return 0.0
        try:
            return float(self._carrier_hz_fn())
        except Exception:
            logger.debug("carrier read failed", exc_info=True)
            return 0.0

    def is_available(self, nerve: str = "optic") -> bool:
        """Return whether a live optic-nerve feed can be read.

        ``nerve`` selects the afferent: ``"optic"`` is the body's own
        eye (its availability is probed once and cached); any other
        entry in ``NERVE_SEGMENTS`` — or a bare segment name — is
        probed live by attach, since a relay comes and goes.
        """
        if nerve != "optic":
            try:
                OpticNerve(NERVE_SEGMENTS.get(nerve, nerve)).close()
            except OSError:
                return False
            return True
        if self._available is None:
            try:
                img = latest_frame(copy=True)
                self._available = img is not None and img.size > 0
            except (OSError, FileNotFoundError) as e:
                # No frame on disk — no camera, or the body's eye is
                # dark. That is the documented text-only degradation,
                # so it must not be tallied beside genuine faults.
                logger.debug("no vision frame available: %s", e)
                self._available = False
            except Exception as e:  # noqa: BLE001
                note_swallowed(
                    "occipital_lobe.perception.vision.is_available",
                    e,
                )
                self._available = False
        return self._available

    def v1_stats(self) -> dict:
        """V1 diagnostic counters — frames/patches processed, dictionary sizes."""
        if self._occipital is None:
            return {}
        return self._occipital.stats()

    def reset_v1(self) -> None:
        """Return V1's interaction matrices to the co-circular prior.

        The calibration entry point — forgets learned contour
        co-activation statistics while keeping the dictionaries.
        """
        if self._occipital is not None:
            self._occipital.reset_interactions()

    def recalibrate(self) -> dict:
        """Return the visual system's learned priors to their seeds.

        V1's contour co-activation statistics and every epipolar
        tracker's previous view are dropped; the next look starts a
        fresh calibration. Phototransduction dark adaptation is left
        alone — it tracks real elapsed darkness, not learned priors.
        """
        self.reset_v1()
        for ep in self._epipolars.values():
            ep.reset()
        if self._epipolar is not None:
            self._epipolar.reset()
        return {"v1_reset": True, "epipolar_reset": True}

    def _get_occipital(self) -> V1Model:
        """Get or lazily create the occipital subsystem."""
        if self._occipital is None:
            self._occipital = V1Model(seed=42)
        return self._occipital

    def _get_face_recognizer(self) -> FaceRecognizer | None:
        """Get or lazily create the face recognizer.

        Returns None if face recognition models aren't available.
        """
        if self._face_recognizer is None:
            self._face_recognizer = FaceRecognizer()
        if not self._face_recognizer.is_available():
            return None
        return self._face_recognizer

    def _get_object_recognizer(self) -> ObjectRecognizer | None:
        """Get or lazily create the object recognizer.

        Returns None if object recognition models aren't available.
        """
        if self._object_recognizer is None:
            self._object_recognizer = ObjectRecognizer()
        if not self._object_recognizer.is_available():
            return None
        return self._object_recognizer

    def _get_epipolar(self, nerve: str = "optic") -> EpipolarProcessor:
        """Get or lazily create the dorsal-stream two-view stage (MSTd).

        The processor is keyed by afferent: successive looks through
        different nerves are different scenes, so each nerve keeps its
        own previous-frame history.
        """
        if nerve == "optic":
            if self._epipolar is None:
                self._epipolar = EpipolarProcessor()
            return self._epipolar
        if nerve not in self._epipolars:
            self._epipolars[nerve] = EpipolarProcessor()
        return self._epipolars[nerve]

    def _get_lgn(self, nerve: str = "optic") -> LGNRelay:
        """Get or lazily create the dLGN relay for an afferent nerve."""
        if nerve == "optic":
            if self._lgn is None:
                self._lgn = LGNRelay()
            return self._lgn
        if nerve not in self._lgns:
            self._lgns[nerve] = LGNRelay()
        return self._lgns[nerve]

    def _relay_frame(self, rgb: np.ndarray, nerve: str = "optic") -> LGNOutput | None:
        """Run this look through the dLGN relay — the thalamic stage.

        The relay's M/P/K streams are V1's actual input: the
        magnocellular stream feeds ``process_m_pathway`` (motion and
        luminance), the parvocellular stream plus the koniocellular
        blue-yellow channel feed ``process_p_pathway`` (colour and
        fine detail). What the scene keeps beyond the streams
        themselves is the relay's *timing* — how long the split took
        and when each stream was stamped.
        """
        if rgb.dtype != np.uint8:
            return None
        try:
            return self._get_lgn(nerve).process(rgb)
        except Exception as e:  # noqa: BLE001
            note_swallowed("occipital_lobe.perception.vision._relay_frame", e)
            return None

    def _get_phototransduction(self) -> PhototransductionCascade:
        """Get or lazily create the phototransduction cascade model."""
        if self._phototransduction is None:
            self._phototransduction = PhototransductionCascade()
        return self._phototransduction

    def _run_phototransduction(self, brightness: float) -> PhototransductionState:
        """Run the phototransduction cascade for one visual frame.

        Simulates the enzymatic cascade that converts photon absorption
        into electrical signals in cone photoreceptors. The brightness
        value from the frame is used as the light input to the cascade.

        Args:
            brightness: Normalized brightness (0-1) from the frame

        Returns:
            The phototransduction state after integration
        """
        cascade = self._get_phototransduction()
        # Step the cascade with the current brightness as light input
        # Integrate for 10 ms to capture the fast dynamics
        for _ in range(10):
            cascade.step(brightness)
        return cascade.state

    def _two_view_geometry(self, rgb, nerve: str = "optic") -> TwoViewReport | None:
        """Relate this look to the last one — self-motion and depth.

        A geometry failure degrades the percept; it doesn't blind it.
        """
        try:
            return self._get_epipolar(nerve).process(rgb)
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "occipital_lobe.perception.vision._two_view_geometry",
                e,
            )
            return None

    def get_face_recognizer(self) -> FaceRecognizer | None:
        """Public access to the face recognizer for registration."""
        return self._get_face_recognizer()

    def recognize_faces_in(self, rgb) -> tuple[list[str], int]:
        """Public face recognition for a frame from any source.

        The optic-nerve path runs this as part of `see`, but a frame
        read from an image file never passed through it — so looking
        at a photograph detected objects and features while never
        detecting a face in it. That made face recognition reachable
        only via a live camera, and left her unable to recognise
        anyone on a machine without one.

        Returns ``(names, unknown_count)``, exactly as the nerve path
        consumes it, and records the names so
        :meth:`last_faces_seen` reports them.
        """
        return self._recognize_faces(rgb)

    def last_faces_seen(self) -> list[str]:
        """Return the names of people it last saw (empty if none)."""
        return list(self._last_faces)

    def last_persons_seen(self) -> list[str]:
        """Person keys of the faces it last saw — names where
        recognized, anonymous "face:N" cluster ids for familiar
        strangers. Every seen person has a key; a name is optional."""
        return list(self._last_person_keys)

    def last_objects_seen(self) -> list[str]:
        """Return the names of objects it last saw (empty if none)."""
        return list(self._last_objects)

    def _recognize_objects(self, rgb) -> tuple[list[DetectedObject], dict[str, str]]:
        """Detect and identify objects (IT cortex), enriching with colors.

        Skip on near-blank frames — saves ~2s of YOLO inference when
        it's staring at a wall.

        Returns (objects, object_colors).
        """
        frame_std = float(rgb.std())
        objects: list[DetectedObject] = []
        obj_recognizer = self._get_object_recognizer()
        if obj_recognizer is not None and frame_std > 25.0:
            try:
                objects = obj_recognizer.detect_objects(rgb)
            except Exception as e:  # noqa: BLE001
                note_swallowed(
                    "occipital_lobe.perception.vision._recognize_objects",
                    e,
                )
        self._last_objects = [o.name for o in objects]
        object_colors = _object_colors(rgb, objects)
        return objects, object_colors

    def _recognize_faces(self, rgb) -> tuple[list[str], int]:
        """Detect and identify faces (FFA).

        Returns (face_names, n_unknown_faces).
        """
        face_names: list[str] = []
        n_unknown_faces = 0
        person_keys: list[str] = []
        recognizer = self._get_face_recognizer()
        if recognizer is not None:
            try:
                faces = recognizer.detect_faces(rgb)
                for f in faces:
                    if f.name:
                        face_names.append(f.name)
                    else:
                        n_unknown_faces += 1
                    # Every face carries a person key — named or the
                    # anonymous "face:N" cluster — so a familiar
                    # stranger's presence registers like anyone's.
                    if f.person_key:
                        person_keys.append(f.person_key)
            except Exception as e:  # noqa: BLE001
                note_swallowed(
                    "occipital_lobe.perception.vision._recognize_faces",
                    e,
                )
        self._last_faces = face_names
        self._last_person_keys = person_keys
        return face_names, n_unknown_faces

    def _run_v1_sparse_coding(self, rgb, lgn_out=None):
        """Run V1 sparse coding as a sublayer (edges, contours, gamma).

        V1 runs on every look — it is the ventral stream's own input,
        processed in parallel with IT object recognition, not replaced
        by it. Skipping it on object-rich frames starved the gamma
        feed, chromatic features, and contour learning exactly when
        the scene was busiest.

        When the dLGN relay produced this look's streams, V1 reads
        them the way the anatomy specifies: the magnocellular
        luminance stream through the M dictionary (motion, coarse
        detail), the parvocellular colour stream plus the
        koniocellular blue-yellow channel through the P dictionary
        (fine detail, colour-opponent boundaries). Each stream keeps
        its own plastic interaction matrix. Without relay output V1
        falls back to the unified ``process`` pass on the frame.
        Downsample only — sparse coding is expensive.
        """
        subsystem = self._get_occipital()
        if lgn_out is not None:
            field = self._v1_stream_field(subsystem, lgn_out)
            if field is not None:
                return field
        h, _w = rgb.shape[:2]
        if h > 240:
            rgb_small = rgb[::4, ::4]
        elif h > 120:
            rgb_small = rgb[::2, ::2]
        else:
            rgb_small = rgb
        return subsystem.process(rgb_small, learn=True)

    def _run_attention_map(self, rgb, field, objects, emotion):
        """Run the LIP priority map for this look; return the attended spot.

        Feeds the saliency map the frame's bottom-up feature maps,
        V1's orientation structure, and the MT motion field; sets the
        LC–NE contrast gain from the current chemistry; biases toward
        the most confident recognized object — top-down attention
        toward what she knows. Returns the ``AttendedLocation`` for
        the scene, or None when the map produced no winner.
        """
        try:
            # LC–NE gain — the body's alerting tone sharpens the
            # priority map's effective contrast.
            chemicals = getattr(emotion, "chemicals", None) or {}
            ne = chemicals.get("norepinephrine")
            if isinstance(ne, numbers.Real):
                self._saliency.set_norepinephrine(float(ne))

            # Top-down goal bias — the strongest recognized object
            # pulls the priority map toward itself for this look.
            if objects:
                top = max(objects, key=lambda o: o.confidence)
                cx, cy = top.center
                self._saliency.bias_toward_normalized(cx, cy)

            motion = self._motion_proc.process(rgb)
            result = self._saliency.compute(rgb, v1=field, motion=motion)
            attended = self._saliency.attend_next(result, frame_shape=rgb.shape[:2])
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "occipital_lobe.perception.vision._run_attention_map",
                e,
            )
            return None, None, None
        finally:
            self._saliency.clear_goal_bias()
        return attended, result, motion

    @staticmethod
    def _v1_stream_field(subsystem: V1Model, lgn_out) -> VisualField | None:
        """Run V1 over the LGN's M/P/K streams and merge the fields.

        The M stream is already spatially downsampled by the relay;
        the P stream is brought to V1's working scale here (the K
        channel is downsampled identically so its shape still matches
        the P opponent image inside ``process_p_pathway``). Features
        keep their ``pathway`` tag, so downstream can tell motion
        structure from colour/detail structure. Returns None when
        neither stream produced features — the caller falls back to
        the unified frame pass.
        """
        try:
            subsystem.frames_seen += 1
            m_field = subsystem.process_m_pathway(lgn_out.m_luminance, learn=True)

            p_rgb = lgn_out.p_color
            h = p_rgb.shape[0] if p_rgb.ndim == 3 else 0
            step = 4 if h > 480 else 2 if h > 240 else 1
            if step > 1:
                p_rgb = p_rgb[::step, ::step]
                k_by = (
                    lgn_out.k_blue_yellow[::step, ::step]
                    if lgn_out.k_blue_yellow is not None
                    else None
                )
            else:
                k_by = lgn_out.k_blue_yellow
            p_field = subsystem.process_p_pathway(p_rgb, learn=True, k_by=k_by)

            if not m_field.features and not p_field.features:
                return None

            features = list(m_field.features) + list(p_field.features)
            contours = sorted(
                list(m_field.contours) + list(p_field.contours),
                key=lambda c: c.salience,
                reverse=True,
            )
            return VisualField(
                summary=(
                    f"M+P streams: {len(m_field.features)} motion features, "
                    f"{len(p_field.features)} detail features "
                    f"({p_field.chromatic_features} chromatic)"
                ),
                features=features,
                contours=contours,
                dominant_color=p_field.dominant_color or m_field.dominant_color,
                brightness=max(m_field.brightness, p_field.brightness),
                salience=max(m_field.salience, p_field.salience),
                gamma_power=max(m_field.gamma_power, p_field.gamma_power),
                chromatic_features=p_field.chromatic_features,
            )
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "occipital_lobe.perception.vision._v1_stream_field",
                e,
            )
            return None

    def see(
        self,
        client=None,
        emotion: EmotionalState | None = None,
        network=None,
        mirror: bool | None = None,
        nerve: str = "optic",
    ) -> VisionScene:
        """Look through an afferent nerve and return the structured scene.

        This runs the full visual pipeline:
        1. Capture a frame from the nerve (shared memory)
        2. Convert to RGB if needed
        3. Analyze color, lighting, and spatial layout
        4. Detect and identify objects (IT cortex)
        5. Detect and identify faces (FFA)
        6. Run V1 sparse coding as a sublayer (edges, gamma)
        7. Package the percept as a VisionScene
        8. Wire into memory, concept network, neurochemistry, brain waves

        ``mirror`` selects the facing orientation for this look —
        ``None`` (default) follows ``self.mirror``; ``False`` looks
        out at the world, ``True`` takes the facing (mirror) view.

        ``nerve`` selects the afferent — ``"optic"`` is the body's
        camera eye, ``"screen"`` the screen-capture nerve a relay
        feeds (see ``NERVE_SEGMENTS``); a bare segment name is also
        accepted. The thalamic gate applies to every nerve — cortex
        cannot see around a closed thalamus on any channel.

        The return value is structured percept data, not a sentence —
        the caller hands ``scene.as_metadata()`` to the language engine,
        which composes its actual report from it.
        """
        gate = self._optic_gate(client)
        if isinstance(gate, VisionScene):
            gate.nerve = nerve
            return gate
        relay_gate, pupil_mm, focus_m, lid = gate
        if not self.is_available(nerve):
            return VisionScene(status="unavailable", relay_gate=relay_gate, nerve=nerve)
        try:
            frame = latest_frame(copy=True, name=NERVE_SEGMENTS.get(nerve, nerve))
            if frame is None:
                return VisionScene(status="mid_update", nerve=nerve)

            # Convert to RGB. The nerve reader returns (H, W, 3) for
            # RGB3/BGR3, (H, W, 2) packed YUYV pairs for YUYV, and the
            # raw 1-D buffer for any other fourcc — the last is not a
            # scene, so refuse it cleanly rather than misparse it.
            if frame.ndim == 3 and frame.shape[2] == 3:
                rgb = frame
            elif frame.ndim == 3 and frame.shape[2] == 2:
                rgb = _yuyv_to_rgb(frame)
            else:
                return VisionScene(status="unprocessed", relay_gate=relay_gate, nerve=nerve)

            scene = self._analyze_frame(
                rgb,
                pupil_mm,
                focus_m,
                lid,
                relay_gate,
                client,
                emotion,
                network,
                self.mirror if mirror is None else mirror,
                nerve,
            )
            scene.nerve = nerve
            if scene.status == "ok":
                self._accommodate(client, emotion, nerve)
            return scene
        except Exception as e:  # noqa: BLE001
            note_swallowed(
                "occipital_lobe.perception.vision.see",
                e,
            )
            return VisionScene(status="unprocessed")

    # Working distance per nerve (m). The display sits at arm's
    # length; the world eye has no metric depth yet — parallax is
    # relative — so it rests rather than guess a focus distance.
    _NERVE_FOCUS_M: ClassVar[dict[str, float]] = {"screen": 0.6}

    def _accommodate(self, client, emotion, nerve: str) -> None:
        """Request lens power — an efferent gated by engagement.

        Accommodation fires only when her chemistry says the look
        was worth attending (openness to engage × alertness) and the
        nerve has a known working distance. Games, puzzles, teaching
        and conversation all reach her through the screen nerve at
        that distance; the world eye stays relaxed until a metric
        depth estimate exists.
        """
        if client is None or emotion is None:
            return
        dist = self._NERVE_FOCUS_M.get(nerve)
        if dist is None:
            return
        engagement = emotion.openness_to_engage * max(emotion.alertness, 0.0)
        if engagement < 0.35:
            return
        client.set_focus(dist)

    def _optic_gate(self, client) -> tuple[float | None, float, float | None, float] | VisionScene:
        """The thalamic gate — the body's own read of the optic nerve.

        The TRN blocks transmission during NREM/REM upstream of
        cortex, so the relay is consulted before the frame is: a
        look through a closed gate is a blind look. A daemon that
        predates the channel reports no gate and seeing proceeds
        ungated — the gate is a body signal, not a mind construct.

        Returns the (relay_gate, pupil_mm, focus_m, lid) tuple, or a
        gated ``VisionScene`` when transmission is blocked.
        """
        relay_gate: float | None = None
        pupil_mm = 0.0
        focus_m: float | None = None
        lid = 1.0
        if client is not None:
            try:
                optic = client.get_optic_state()
            except Exception as e:  # noqa: BLE001
                note_swallowed(
                    "occipital_lobe.perception.vision.see",
                    e,
                )
                optic = None
            if optic is not None:
                relay_gate = optic.relay_gain
                pupil_mm = optic.pupil_mm
                focus_m = optic.focus_m
                lid = optic.lid
                if relay_gate < _THALAMIC_BLOCK:
                    return VisionScene(status="gated", relay_gate=relay_gate)
        return (relay_gate, pupil_mm, focus_m, lid)

    def _analyze_frame(
        self,
        rgb,
        pupil_mm: float,
        focus_m: float | None,
        lid: float,
        relay_gate: float | None,
        client,
        emotion: EmotionalState | None,
        network,
        mirror: bool,
        nerve: str = "optic",
    ) -> VisionScene:
        """The cortical pipeline on one captured frame: optics,
        illumination, recognition, packaging, integration."""
        # ── Facing orientation — out at the world, or in as a
        # mirror ─────────────────────────────────────────────────
        # Looking out (default): the capture already reads the way
        # she faces the world — her right is field-right. The mirror
        # view is a single-axis reflection (not the lens's 180°
        # inversion) — the handedness of someone facing her, so her
        # report reads the way they experience the scene. Whatever
        # orientation this look takes holds for everything
        # downstream: regions, directions and motion share it.
        if mirror:
            rgb = optics.mirror_view(rgb)

        # ── Eye optics — the aperture the body set ─────────────
        # The pupil the body integrated (light reflex + LC tone)
        # decides what reaches the receptors: retinal irradiance
        # scales with aperture area, and depth of field narrows as
        # it opens — the defocus blur lands on the retinal image
        # before anything cortical sees it.
        optical = optics.apply(rgb, pupil_mm, focus_m, lid)
        rgb = optical.frame

        # ── Illumination — light and surface, separated ────────
        # The Retinex split: the illuminant map drives the light
        # direction and the shadow read; its chromaticity drives
        # the von Kries cone-class gain whose adapted image every
        # cortical stage analyses. Colour names now belong to
        # surfaces — a shadowed yellow wall is yellow, not brown.
        illum = illumination.analyze(rgb)
        rgb = illum.frame

        # ── Color and lighting analysis (full resolution) ──────
        color_info = _analyze_color_and_light(rgb)

        # ── Phototransduction cascade (enzymatic model) ─────────
        # The cones receive retinal illuminance — scene luminance
        # through the aperture — not the scene's own brightness.
        pt_state = self._run_phototransduction(
            optics.retinal_irradiance(color_info.brightness, pupil_mm)
        )

        # ── Snapshot the last look's signatures ────────────────
        # The IT/FFA stages refresh their seen-trackers as a side
        # effect of running; the change detector integrates against
        # what those trackers held before this look overwrote them.
        prev_objects = self._last_objects
        prev_faces = self._last_faces

        # ── Object recognition (IT cortex) ─────────────────────
        objects, object_colors = self._recognize_objects(rgb)

        # ── Face recognition (FFA) ─────────────────────────────
        # Identity is handedness-independent, but the detector and
        # SFace embeddings are trained on standard photographs —
        # the looking-out frame is the canonical view. Registration
        # and matching always run on it so a mirrored look can't
        # flip who she knows; only her *report* carries the facing
        # orientation. (Un-mirroring the adapted frame is exact:
        # von Kries gain is per-pixel and the illuminant map
        # mirrors with its input.)
        faces_rgb = optics.mirror_view(rgb) if mirror else rgb
        face_names, n_unknown_faces = self._recognize_faces(faces_rgb)

        # ── dLGN (thalamic relay): M/P/K split of this look — V1's
        # actual input streams, plus the relay timing the scene keeps ──
        lgn_out = self._relay_frame(rgb, nerve)

        # ── V1 sparse coding (sublayer: edges, gamma) ──────────
        field = self._run_v1_sparse_coding(rgb, lgn_out)

        # ── LIP (parietal priority map): where attention lands ──
        # Bottom-up maps from the frame, V1 orientation structure,
        # and MT motion; NE sharpens the map's contrast; a recognized
        # object supplies the top-down goal bias — she looks toward
        # what she knows. Winner-take-all with inhibition-of-return
        # makes attention scan rather than lock.
        attended, saliency_result, motion_field = self._run_attention_map(
            rgb, field, objects, emotion
        )

        # ── MSTd (dorsal stream): two-view geometry of this look
        # against the last — self-motion, heading, parallax depth
        two_view = self._two_view_geometry(rgb, nerve)

        # ── Package the structured scene percept ────────────────
        scene = _build_scene(
            color_info,
            objects,
            object_colors,
            face_names,
            n_unknown_faces,
            field,
            two_view,
            illum,
            lgn_out,
            carrier_hz=self._carrier_hz(),
        )
        scene.relay_gate = relay_gate
        scene.pupil_mm = optical.pupil_mm
        scene.focus_m = optical.focus_m
        scene.lid = optical.lid
        scene.phototransduction = pt_state
        if field is not None and field.features:
            scene.v1_note = field.describe()
        if attended is not None:
            scene.attention_x = attended.x
            scene.attention_y = attended.y
            scene.attention_map_x = attended.map_x
            scene.attention_map_y = attended.map_y
            scene.attention_feature = attended.feature
            scene.attention_peak = attended.salience
        if saliency_result is not None and saliency_result.scene_salience > 0:
            scene.attention_scene_salience = saliency_result.scene_salience
        if motion_field is not None and motion_field.moving:
            scene.motion_coverage = motion_field.global_motion
            scene.motion_flow_deg = math.degrees(motion_field.dominant_direction)
            fastest = motion_field.fastest()
            if fastest is not None:
                scene.motion_fastest = fastest.speed

        self._integrate_scene(
            scene,
            color_info,
            objects,
            face_names,
            prev_objects,
            prev_faces,
            field,
            network,
            client,
            emotion,
            two_view,
        )

        return scene

    def _integrate_scene(
        self,
        scene: VisionScene,
        color_info,
        objects: list,
        face_names: list[str],
        prev_objects: list[str],
        prev_faces: list[str],
        field,
        network,
        client,
        emotion: EmotionalState | None,
        two_view: TwoViewReport | None = None,
    ) -> None:
        """Wire the built scene into memory, chemistry, and brain waves.

        Runs change detection, salience, concept-network learning,
        neurochemical modulation, episodic encoding, and the V1 gamma
        feed. ``prev_objects``/``prev_faces`` are the prior look's
        signatures — the recognizers already refreshed ``_last_*`` —
        so the change detector compares against the snapshots, never
        a list a recognizer just overwrote. Mutates the scene
        (salience) and the frame-to-frame change trackers.
        """
        # ── Change detection ───────────────────────────────────
        # A moved view is a changed view — the orienting signal cares
        # that the visual field shifted, not only that its content did.
        changed = (
            self._last_color != color_info.dominant_color
            or self._last_light != color_info.light_level
            or prev_objects != [o.name for o in objects]
            or prev_faces != face_names
            or (two_view is not None and two_view.moved)
        )
        self._last_color = color_info.dominant_color
        self._last_light = color_info.light_level

        # ── Salience ───────────────────────────────────────────
        mean_saturation = color_info.mean_saturation
        salience = self._compute_salience(
            color_info,
            field,
            objects,
            face_names,
            two_view,
        )

        # ── Wire into the concept network ──────────────────────
        if network is not None:
            _learn_scene(
                network,
                color_info.dominant_color,
                color_info.light_level,
                salience,
                field,
                color_info.regions,
            )
            if objects:
                _learn_objects(network, objects, salience)
            _learn_view_motion(network, two_view, objects, salience)

        scene.salience = salience

        # ── Alpha blocking — visual input suppresses occipital alpha ──
        # The Berger effect: input through the retinogeniculate path
        # desynchronises posterior alpha. It fires on every analyzed
        # look — features or not — scaled by the relay gain the body
        # reported, since a half-open gate passes half the drive.
        if self._on_sight is not None:
            gate = scene.relay_gate if scene.relay_gate is not None else 1.0
            try:
                self._on_sight(salience * gate)
            except Exception as e:  # noqa: BLE001
                note_swallowed(
                    "occipital_lobe.perception.vision.see",
                    e,
                )

        # Corticothalamic engagement — seeing that mattered raises the
        # gain cortex feeds back to the thalamic relay on the next
        # heartbeat. It accumulates (max, not overwrite) so a dim look
        # doesn't erase the attention a salient one built.
        if salience > self.corticothalamic_gain():
            self._optic_engagement = salience
            self._optic_engagement_at = time.monotonic()

        # ── Modulate neurochemistry ────────────────────────────
        # Scene-driven impulses need only the body's socket — the
        # EmotionalState is not consulted by any of them. A failed
        # impulse (body mid-restart) must not cost the scene.
        if client is not None:
            try:
                self._modulate_vision_chemistry(
                    client,
                    color_info,
                    mean_saturation,
                    salience,
                    changed,
                    field,
                    objects,
                    face_names,
                )
            except Exception as e:  # noqa: BLE001
                note_swallowed(
                    "occipital_lobe.perception.vision._integrate_scene",
                    e,
                )

        # ── Wire into episodic memory ──────────────────────────
        # Encoding does not wait on a limbic reading: the daemon
        # stamps the event's neurochemical tag from its own live
        # chemistry on store, so a look taken without an
        # EmotionalState still becomes a memory. What does not
        # encode is an unchanged scene holding nothing that draws
        # attention — an identical mundane glance is not a new
        # episode, and duplicating it would only crowd the ring.
        if client is not None and (changed or salience >= _REENCODE_SALIENCE):
            _store_vision_event(client, emotion, scene.memory_text(), salience)

        # ── Feed V1 gamma to brain waves ───────────────────────
        if field is not None and self._on_gamma is not None and field.gamma_power > 0:
            try:
                self._on_gamma(field.gamma_power)
            except Exception as e:  # noqa: BLE001
                note_swallowed(
                    "occipital_lobe.perception.vision.see",
                    e,
                )

    def corticothalamic_gain(self) -> float:
        """The mind's engagement gain back onto the thalamic relay —
        the layer-6 V1→dLGN feedback, decayed toward the last look.

        The heartbeat pushes this to the body via ``set_optic_gain``;
        the body clamps it and scales the relay within what the sleep
        stage permits. It decays with a 20 s half-life — attention
        gain persists only while cortex keeps attending vision.
        """
        if self._optic_engagement_at <= 0.0:
            return 0.0
        elapsed = time.monotonic() - self._optic_engagement_at
        return max(
            0.0,
            min(
                1.0,
                self._optic_engagement * (0.5 ** (elapsed / _OPTIC_ENGAGEMENT_HALF_LIFE_S)),
            ),
        )

    def _compute_salience(
        self,
        color_info,
        field,
        objects: list,
        face_names: list[str],
        two_view: TwoViewReport | None = None,
    ) -> float:
        """Compute overall scene salience from color, V1, objects, and faces."""
        mean_saturation = color_info.mean_saturation
        v1_salience = field.salience if field is not None else 0.0
        color_salience = min(
            1.0,
            0.25 + 0.35 * color_info.brightness + 0.4 * mean_saturation,
        )
        salience = max(v1_salience, color_salience)
        if two_view is not None and two_view.moved:
            # A shifted view is inherently attended — the organism moved
            # or the world did; either way the scene is not the same one.
            salience = max(salience, 0.45)
        if objects:
            # Scale object salience by the largest object's area_ratio —
            # a large object dominating the frame is more salient than
            # a tiny object in the corner. area_ratio is the fraction
            # of the frame the object occupies (0-1).
            max_area = max((o.area_ratio for o in objects), default=0.0)
            object_salience = min(1.0, 0.4 + max_area * 2.0)
            salience = max(salience, object_salience)
        if face_names:
            salience = max(salience, 0.8)
        return salience

    def _modulate_vision_chemistry(
        self,
        client,
        color_info,
        mean_saturation: float,
        salience: float,
        changed: bool,
        field,
        objects: list,
        face_names: list[str],
    ) -> None:
        """Send neurochemical impulses based on the visual scene."""
        gamma_val = field.gamma_power if field is not None else 0.0
        _modulate_chemistry(
            client,
            color_info.brightness,
            mean_saturation,
            salience,
            changed,
            gamma=gamma_val,
        )
        if objects:
            try:
                client.neuro_impulse(CHEM_DOPAMINE, 0.03)  # recognition reward
                client.neuro_impulse(CHEM_ACETYLCHOLINE, 0.02)  # attentional focus
            except Exception as e:  # noqa: BLE001
                note_swallowed(
                    "occipital_lobe.perception.vision._modulate_vision_chemistry",
                    e,
                )
        if face_names:
            try:
                client.neuro_impulse(CHEM_OXYTOCIN, 0.03)  # social bonding
                client.neuro_impulse(CHEM_DOPAMINE, 0.02)  # recognition reward
            except Exception as e:  # noqa: BLE001
                note_swallowed(
                    "occipital_lobe.perception.vision._modulate_vision_chemistry",
                    e,
                )


def _yuyv_to_rgb(yuyv: np.ndarray) -> np.ndarray:
    """Vectorized YUYV -> RGB conversion (YUV 4:2:2)."""
    flat = yuyv.reshape(-1).astype(np.int32)
    y0 = flat[0::4] - 16
    u = flat[1::4] - 128
    y1 = flat[2::4] - 16
    v = flat[3::4] - 128

    def yuv_to_rgb(y: np.ndarray) -> np.ndarray:
        """Convert a single YUV pixel to RGB."""
        r = (298 * y + 409 * v + 128) >> 8
        g = (298 * y - 100 * u - 208 * v + 128) >> 8
        b = (298 * y + 516 * u + 128) >> 8
        return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)

    h, w = yuyv.shape[:2]
    rgb0 = yuv_to_rgb(y0).reshape(h, w // 2, 3)
    rgb1 = yuv_to_rgb(y1).reshape(h, w // 2, 3)

    rgb = np.empty((h, w, 3), dtype=np.uint8)
    rgb[:, 0::2, :] = rgb0
    rgb[:, 1::2, :] = rgb1
    return rgb


# ═══════════════════════════════════════════════════════════════════════
# Color and lighting analysis
# ═══════════════════════════════════════════════════════════════════════


class ColorInfo:
    """Rich color and lighting analysis of a frame."""

    def __init__(
        self,
        dominant_color: str,
        light_level: str,
        brightness: float,
        mean_saturation: float,
        warmth: str,
        regions: dict[str, str],
        region_brightness: dict[str, float] | None = None,
    ) -> None:
        """Initialize color information storage."""
        self.dominant_color = dominant_color
        self.light_level = light_level
        self.brightness = brightness
        self.mean_saturation = mean_saturation
        self.warmth = warmth
        self.regions = regions  # {"left": "blue", "center": "warm wood", ...}
        # Mean luminance per region — real brightness data, so light
        # direction is inferred from luminance, not color names.
        self.region_brightness = region_brightness or {}


def _analyze_color_and_light(rgb: np.ndarray) -> ColorInfo:
    """Analyze the full frame for color, lighting, and spatial color regions.

    This replaces the old single-word color approach with a rich analysis:
    - Dominant color name
    - Light level (dark/dim/bright)
    - Brightness value [0-1]
    - Mean saturation
    - Warmth (warm/cool/neutral)
    - Per-region colors (left, center, right, top, bottom)
    """
    h, w = rgb.shape[:2]
    # Subsample for speed — every 8th pixel is plenty for color stats.
    sample = rgb[::8, ::8].astype(np.float32) / 255.0
    flat = sample.reshape(-1, 3)

    # HSV conversion for hue/saturation/value analysis.
    hue, sat, val = _rgb_to_hsv_vec(flat)

    # Overall brightness and saturation.
    brightness = float(val.mean())
    mean_sat = float(sat.mean())

    # Light level.
    if brightness < 0.2:
        light_level = "dark"
    elif brightness < 0.4:
        light_level = "dim"
    elif brightness > 0.7:
        light_level = "bright"
    else:
        light_level = "medium"

    # Dominant color — the most common saturated hue.
    dominant_color = _dominant_color_name(hue, sat, val)

    # Warmth: warm (red/orange/yellow) vs cool (blue/cyan/green) vs neutral.
    warmth = _color_warmth(hue, sat)

    # Spatial color regions — divide the frame into a 3x3 grid and
    # describe the color of each region. Then summarize into
    # left/center/right and top/bottom.
    regions, region_brightness = _spatial_color_regions(sample, h, w)

    return ColorInfo(
        dominant_color=dominant_color,
        light_level=light_level,
        brightness=brightness,
        mean_saturation=mean_sat,
        warmth=warmth,
        regions=regions,
        region_brightness=region_brightness,
    )


def _rgb_to_hsv_vec(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB -> HSV. Inputs in [0,1]; hue in degrees, s/v in [0,1]."""
    mx = rgb.max(axis=1)
    mn = rgb.min(axis=1)
    d = mx - mn

    h = np.zeros_like(mx)
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    red_max = d != 0
    h[red_max] = (60.0 * ((g[red_max] - b[red_max]) / d[red_max]) + 360.0) % 360.0

    green_max = (d != 0) & (mx == g) & (mx != r)
    h[green_max] = (60.0 * ((b[green_max] - r[green_max]) / d[green_max]) + 120.0) % 360.0

    blue_max = (d != 0) & (mx == b) & (mx != g) & (mx != r)
    h[blue_max] = (60.0 * ((r[blue_max] - g[blue_max]) / d[blue_max]) + 240.0) % 360.0

    s = np.zeros_like(mx)
    s[mx != 0] = d[mx != 0] / mx[mx != 0]
    return h, s, mx


def _dominant_color_name(hue: np.ndarray, sat: np.ndarray, val: np.ndarray) -> str:
    """Name the dominant color of the frame.

    Names with the full palette — the peak hue bin's own saturation and
    value decide between orange and brown, red and pink, gray and
    black — rather than hue alone.
    """
    mask = (sat > 0.15) & (val > 0.15)
    if not mask.any():
        v = float(val.mean())
        if v > 0.75:
            return "white"
        if v < 0.12:
            return "black"
        return "gray"

    hues = hue[mask]
    counts, edges = np.histogram(hues, bins=12, range=(0.0, 360.0))
    peak = int(np.argmax(counts))
    peak_mask = (hues >= edges[peak]) & (hues < edges[peak + 1])
    hue_center = (edges[peak] + edges[peak + 1]) / 2.0
    return name_color(
        hue_center,
        float(sat[mask][peak_mask].mean()),
        float(val[mask][peak_mask].mean()),
    )


def _color_warmth(hue: np.ndarray, sat: np.ndarray) -> str:
    """Classify the overall warmth of the frame."""
    mask = sat > 0.15
    if not mask.any():
        return "neutral"
    hues = hue[mask]
    # Warm: red(0), orange(30), yellow(50)
    warm = ((hues < 65) | (hues >= 345)).sum()
    # Cool: green(100), cyan(180), blue(240)
    cool = ((hues >= 65) & (hues < 280)).sum()
    if warm > cool * 1.3:
        return "warm"
    if cool > warm * 1.3:
        return "cool"
    return "neutral"


def _spatial_color_regions(
    sample: np.ndarray, h: int, w: int
) -> tuple[dict[str, str], dict[str, float]]:
    """Divide the frame into regions and name the color of each.

    Returns (color_names, brightness) — dicts keyed by "left",
    "center", "right", "top", "bottom". Color names give it spatial
    color awareness (the window is blue on the left, the desk is brown
    in the center); mean luminance per region is real brightness data
    for light-direction inference.
    """
    regions: dict[str, str] = {}
    brightness: dict[str, float] = {}
    sh, sw = sample.shape[:2]

    # Left / center / right thirds. ``sample`` arrives already
    # normalized to [0, 1] — _rgb_to_hsv_vec takes it as-is.
    for name, x_start, x_end in [
        ("left", 0, sw // 3),
        ("center", sw // 3, 2 * sw // 3),
        ("right", 2 * sw // 3, sw),
    ]:
        strip = sample[:, x_start:x_end].reshape(-1, 3)
        hue, sat, val = _rgb_to_hsv_vec(strip)
        regions[name] = _dominant_color_name(hue, sat, val)
        brightness[name] = float(val.mean())

    # Top / bottom halves.
    for name, y_start, y_end in [
        ("top", 0, sh // 2),
        ("bottom", sh // 2, sh),
    ]:
        strip = sample[y_start:y_end, :].reshape(-1, 3)
        hue, sat, val = _rgb_to_hsv_vec(strip)
        regions[name] = _dominant_color_name(hue, sat, val)
        brightness[name] = float(val.mean())

    return regions, brightness


def _object_colors(rgb: np.ndarray, objects: list[DetectedObject]) -> dict[str, str]:
    """Determine the color of each detected object.

    Samples the pixels within each object's bounding box and names
    the dominant color. This lets it say "a blue cup" or "a wooden
    chair" instead of just "a cup" or "a chair."
    """
    colors: dict[str, str] = {}
    h, w = rgb.shape[:2]
    for obj in objects:
        if obj.name in colors:
            continue
        x, y, bw, bh = obj.bbox
        # Clamp to frame bounds.
        x = max(0, x)
        y = max(0, y)
        x2 = min(w, x + bw)
        y2 = min(h, y + bh)
        if x2 <= x or y2 <= y:
            colors[obj.name] = "unknown"
            continue
        region = rgb[y:y2, x:x2].astype(np.float32) / 255.0
        flat = region.reshape(-1, 3)
        hue, sat, val = _rgb_to_hsv_vec(flat)
        colors[obj.name] = _dominant_color_name(hue, sat, val)
    return colors


# ═══════════════════════════════════════════════════════════════════════
# Scene description composition
# ═══════════════════════════════════════════════════════════════════════


def _build_scene(
    color_info: ColorInfo,
    objects: list[DetectedObject],
    object_colors: dict[str, str],
    face_names: list[str],
    n_unknown_faces: int,
    field: VisualField | None = None,
    two_view: TwoViewReport | None = None,
    illum: illumination.Illumination | None = None,
    lgn_out: LGNOutput | None = None,
    carrier_hz: float = 0.0,
) -> VisionScene:
    """Package the percept as structured data for the language engine.

    Everything the old template description expressed — lighting,
    color, people, objects with colors and positions, light direction,
    scene structure — becomes fields on a ``VisionScene``. The words
    it speaks are composed downstream by its language engine from
    ``scene.as_metadata()``; nothing here is a sentence it recites.
    """
    # ── Objects with colors and positions ────────────────────
    # Dedup by name; skip "person" when faces were already
    # identified (a detected person bounding box duplicates the
    # face recognition result).
    obj_entries: list[dict[str, str]] = []
    if objects:
        seen_names: set[str] = set()
        for obj in objects:
            if obj.name in seen_names:
                continue
            seen_names.add(obj.name)
            if obj.name == "person" and (face_names or n_unknown_faces):
                continue
            color = object_colors.get(obj.name, "")
            obj_entries.append(
                {
                    "name": obj.name,
                    "color": color if color not in ("gray", "white", "unknown") else "",
                    "position": obj.position_description,
                }
            )

    # ── Light direction ──────────────────────────────────────
    # With an illuminant decomposition the direction is the light
    # field's own gradient — surface colours can't vote. The
    # region-luminance heuristic remains only for callers that never
    # decomposed the light (it would still call a shadowed saturated
    # wall "brighter" than a lit gray one — the heuristic is the
    # documented approximation, the illuminant is the truth).
    if illum is not None:
        light_direction = illum.light_direction
    else:
        light_direction = ""
        rb = color_info.region_brightness
        if "left" in rb and "right" in rb:
            diff = rb["left"] - rb["right"]
            if abs(diff) > 0.08:
                light_direction = "left" if diff > 0 else "right"

    return VisionScene(
        status="ok",
        light_level=color_info.light_level,
        dominant_color=color_info.dominant_color,
        warmth=color_info.warmth,
        brightness=color_info.brightness,
        faces=list(face_names),
        n_unknown_faces=n_unknown_faces,
        objects=obj_entries,
        light_direction=light_direction,
        illuminant=illum.illuminant_name if illum is not None else "",
        shadow_fraction=illum.shadow_fraction if illum is not None else 0.0,
        shadow_direction=illum.shadow_direction if illum is not None else "",
        highly_structured=field is not None and field.contour_count() > 5,
        color_regions=dict(color_info.regions),
        chromatic_features=field.chromatic_features if field is not None else 0,
        view_motion=two_view.kind if two_view else "",
        view_direction=two_view.direction if two_view else "",
        view_motion_deg=two_view.rotation_deg if two_view else 0.0,
        near_structure=two_view.nearest_region if two_view else "",
        movers=two_view.movers if two_view else 0,
        view_heading_deg=two_view.heading_deg if two_view else 0.0,
        view_bearing_deg=two_view.bearing_deg if two_view else 0.0,
        view_elevation_deg=two_view.elevation_deg if two_view else 0.0,
        view_epipole=(
            f"{two_view.epipole[0]:.0f},{two_view.epipole[1]:.0f}"
            if two_view and two_view.epipole is not None
            else ""
        ),
        view_near_fraction=two_view.near_fraction if two_view else 0.0,
        view_mover_xy=(
            f"{two_view.mover_centroid[0]:.0f},{two_view.mover_centroid[1]:.0f}"
            if two_view and two_view.mover_centroid is not None
            else ""
        ),
        view_fit=(
            f"{two_view.n_inliers} inliers {two_view.mean_residual:.2f}px"
            if two_view and two_view.moved
            else ""
        ),
        view_calibrated=bool(
            two_view and two_view.fundamental is not None and two_view.essential is not None
        ),
        relay_ms=lgn_out.processing_time_ms if lgn_out else 0.0,
        relay_frame=lgn_out.frame_counter if lgn_out else 0,
        relay_done_at=(
            max(lgn_out.m_timestamp, lgn_out.p_timestamp, lgn_out.k_timestamp) if lgn_out else 0.0
        ),
        relay_m_contrast=(float(np.std(lgn_out.m_luminance)) if lgn_out else 0.0),
        relay_p_contrast=(float(np.std(lgn_out.p_color)) if lgn_out else 0.0),
        relay_k_opponent=(float(np.abs(lgn_out.k_blue_yellow).mean()) if lgn_out else 0.0),
        carrier_hz=carrier_hz,
    )


def _learn_scene(
    network,
    color: str,
    light: str,
    salience: float,
    field: VisualField | None = None,
    regions: dict[str, str] | None = None,
) -> None:
    """Add scene concepts and relations to the semantic network.

    When a VisualField is available (from the occipital subsystem), also
    learns V1-specific concepts: edges, orientations, contours.
    Region colours (the blue left, the brown centre) are learned too —
    spatial colour is a different percept from a single dominant hue.
    """
    for concept in ("retina", "vision", "scene", "camera"):
        network.add_concept(concept, origin="sensory")
    network.add_concept(color, origin="sensory")
    network.add_concept(light, origin="sensory")

    w = max(0.2, min(0.9, salience))
    network.add_edge("retina", "vision", RelationType.ENABLES, weight=w, origin="sensory")
    network.add_edge("vision", "scene", RelationType.CREATES, weight=w * 0.8, origin="sensory")
    network.add_edge("scene", color, RelationType.RELATED_TO, weight=w * 0.7, origin="sensory")
    network.add_edge("scene", light, RelationType.RELATED_TO, weight=w * 0.7, origin="sensory")
    network.add_edge("retina", "camera", RelationType.RELATED_TO, weight=0.8, origin="sensory")

    # Region colours — each distinct colour present somewhere in the
    # field becomes a scene concept of its own.
    if regions:
        for region_color in {c for c in regions.values() if c and c != color}:
            network.add_concept(region_color, origin="sensory")
            network.add_edge(
                "scene",
                region_color,
                RelationType.RELATED_TO,
                weight=w * 0.5,
                origin="sensory",
            )

    # V1-specific learning: edges, contours, gamma.
    if field is not None and field.feature_count() > 0:
        network.add_concept("edge", origin="sensory")
        network.add_concept("contour", origin="sensory")
        network.add_concept("orientation", origin="sensory")
        network.add_edge(
            "vision",
            "edge",
            RelationType.CREATES,
            weight=w * 0.6,
            origin="sensory",
        )
        network.add_edge(
            "edge",
            "contour",
            RelationType.RELATED_TO,
            weight=w * 0.5,
            origin="sensory",
        )
        network.add_edge(
            "edge",
            "orientation",
            RelationType.RELATED_TO,
            weight=w * 0.4,
            origin="sensory",
        )
        if field.contour_count() > 0:
            network.add_edge(
                "contour",
                "shape",
                RelationType.RELATED_TO,
                weight=w * 0.5,
                origin="sensory",
            )
        if field.gamma_power > 0.3:
            network.add_concept("gamma", origin="sensory")
            network.add_edge(
                "vision",
                "gamma",
                RelationType.RELATED_TO,
                weight=w * 0.4,
                origin="sensory",
            )


def _learn_objects(
    network,
    objects: list[DetectedObject],
    salience: float,
) -> None:
    """Add detected objects to the semantic network.

    Each object becomes a concept, linked to "vision" (it saw it),
    "object" (it's a thing), and its spatial position. Objects it
    sees repeatedly get stronger connections — this is how it learns
    what its environment contains.
    """
    network.add_concept("object", origin="sensory")
    network.add_edge(
        "vision",
        "object",
        RelationType.CREATES,
        weight=max(0.2, min(0.9, salience)),
        origin="sensory",
    )

    w = max(0.3, min(0.9, salience))
    for obj in objects:
        # Add the object as a concept.
        network.add_concept(obj.name, origin="sensory")
        # Link it to the general "object" concept.
        network.add_edge(
            "object",
            obj.name,
            RelationType.RELATED_TO,
            weight=w * (0.5 + obj.confidence * 0.5),
            origin="sensory",
        )
        # Link it to vision — it saw it.
        network.add_edge(
            "vision",
            obj.name,
            RelationType.RELATED_TO,
            weight=w * 0.7,
            origin="sensory",
        )
        # Add spatial position concepts.
        cx, _cy = obj.center
        if cx < 0.33:
            pos = "left"
        elif cx > 0.66:
            pos = "right"
        else:
            pos = "center"
        network.add_concept(pos, origin="sensory")
        network.add_edge(
            obj.name,
            pos,
            RelationType.RELATED_TO,
            weight=w * 0.4,
            origin="sensory",
        )


def _learn_view_motion(
    network,
    report: TwoViewReport | None,
    objects: list[DetectedObject],
    salience: float,
) -> None:
    """Ground the dorsal stream's two-view percept: spatial relations
    and causal influence.

    The epipolar geometry supplies what the image plane cannot —
    *depth* (parallax puts near structure somewhere in the field) and
    *attribution* (a coherent ego-motion model means the view change
    came with the eye — her motion explains it; tracks that break the
    model moved on their own — the world acted on her).
    """
    if report is None or not report.moved:
        return
    w = max(0.2, min(0.9, salience))
    network.add_concept("motion", origin="sensory")
    network.add_concept("view_change", origin="sensory")
    network.add_edge(
        "vision",
        "view_change",
        RelationType.CREATES,
        weight=w * 0.6,
        origin="sensory",
    )
    # Causal attribution — the influence relation. A coherent
    # ego-motion model means the change is her own motion's doing;
    # independent movers and unresolved change are the world's.
    if report.kind in ("travel", "turn"):
        network.add_concept("self_motion", origin="sensory")
        network.add_edge(
            "self_motion",
            "view_change",
            RelationType.CAUSES,
            weight=w,
            origin="sensory",
        )
        network.add_edge(
            "self_motion",
            "motion",
            RelationType.IS_A,
            weight=w * 0.7,
            origin="sensory",
        )
    if report.movers or report.kind == "unresolved":
        network.add_concept("external_motion", origin="sensory")
        network.add_edge(
            "external_motion",
            "view_change",
            RelationType.CAUSES,
            weight=w * 0.8,
            origin="sensory",
        )
        network.add_edge(
            "external_motion",
            "motion",
            RelationType.IS_A,
            weight=w * 0.7,
            origin="sensory",
        )
        # Where the mover sits — its region localizes the independent
        # motion the ego-model rejected.
        if report.mover_region:
            network.add_edge(
                "external_motion",
                report.mover_region,
                RelationType.SPATIAL_RELATION,
                weight=w * 0.5,
                origin="sensory",
            )
    if report.kind == "travel" and report.direction:
        network.add_concept("heading", origin="sensory")
        network.add_concept(report.direction, origin="sensory")
        network.add_edge(
            "self_motion",
            "heading",
            RelationType.HAS_PROPERTY,
            weight=w * 0.5,
            origin="sensory",
        )
        network.add_edge(
            "heading",
            report.direction,
            RelationType.HAS_PROPERTY,
            weight=w * 0.6,
            origin="sensory",
        )
    # Parallax depth — the spatial relation the flat image lacks.
    # Objects sitting in the nearest third of the field are "near".
    # The claim needs a real share of the field showing parallax —
    # a sliver of near structure is noise, not depth.
    if report.kind == "travel" and report.nearest_region and report.near_fraction > 0.15:
        network.add_concept("depth", origin="sensory")
        network.add_concept("near", origin="sensory")
        network.add_edge(
            "vision",
            "depth",
            RelationType.CREATES,
            weight=w * 0.5,
            origin="sensory",
        )
        third = ("left", "center", "right").index(report.nearest_region)
        for obj in objects or []:
            cx, _cy = obj.center
            if third / 3 <= cx < (third + 1) / 3:
                network.add_edge(
                    obj.name,
                    "near",
                    RelationType.SPATIAL_RELATION,
                    weight=w * 0.6,
                    origin="sensory",
                )


def _modulate_chemistry(
    client,
    color_v: float,
    mean_saturation: float,
    salience: float,
    changed: bool,
    gamma: float = 0.0,
) -> None:
    """Push neurochemicals so vision changes emotion and brain-wave state.

    V1 gamma power adds an extra acetylcholine boost -- gamma synchrony
    is associated with cortical gain and attentional focus.
    """
    # Acetylcholine: visual attention and cortical gain.
    # Boosted by V1 gamma -- the binding signal from active features.
    ach_impulse = 0.05 + salience * 0.15 + gamma * 0.08
    client.neuro_impulse(CHEM_ACETYLCHOLINE, ach_impulse)
    # Norepinephrine: novelty / "what changed in the visual field?"
    if changed:
        client.neuro_impulse(CHEM_NOREPINEPHRINE, 0.08 + salience * 0.1)
    # Dopamine: a bright, saturated world is inherently rewarding.
    # V1 contour detection is also rewarding -- structure feels good.
    if color_v > 0.5 and mean_saturation > 0.15:
        client.neuro_impulse(CHEM_DOPAMINE, 0.04 * color_v)
    if gamma > 0.4:
        client.neuro_impulse(CHEM_DOPAMINE, 0.03 * gamma)


def _store_vision_event(
    client,
    emotion: EmotionalState | None,
    desc: str,
    salience: float,
) -> None:
    """Persist the visual observation in short-term memory with an emotional tag."""
    try:
        client.store_observation(
            desc,
            salience=salience,
            emotional_tag=_emotional_tag(emotion),
        )
    except Exception as e:  # noqa: BLE001
        note_swallowed(
            "occipital_lobe.perception.vision._store_vision_event",
            e,
        )


def _emotional_tag(emotion: EmotionalState | None) -> list[float] | None:
    """Carry the body's own chemical vector as the look's tag.

    The tag is the effective-level map the daemon reported on the
    emotion read, indexed by the protocol's chemical order — never
    fabricated from emotion axes. ``None`` (no reading, or a reading
    without chemicals) sends the all-zero "unspecified" encoding and
    still encodes: the daemon stamps the live tag on store, so an
    absent reading is honest absence, not a proxy.
    """
    if emotion is None:
        return None
    chemicals = getattr(emotion, "chemicals", None) or {}
    if not chemicals:
        return None
    from genesis_client.protocol import CHEM_NAMES

    tag = [0.5] * EMOTIONAL_TAG_SIZE
    for idx, name in CHEM_NAMES.items():
        # CHEM_NAMES covers the full chemical set; the wire tag is
        # EMOTIONAL_TAG_SIZE wide, so the v3 additions have no slot.
        if idx < EMOTIONAL_TAG_SIZE and name in chemicals:
            tag[idx] = chemicals[name]
    return tag
