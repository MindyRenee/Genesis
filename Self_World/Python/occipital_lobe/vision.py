"""Vision — sight as optics, transduction, and cortical geometry.

Sight here is not a data pipeline. It is one biological organ
modelled as mathematics, read through the afferent nerves.

The eye itself is Rust: ``genesis_body.Eye`` is the ``eye-rs`` port
in ``Self_World/Rust/occipital_lobe/vision``. Its parts are the physics and
physiology themselves:

- schematic-eye paraxial optics — vergence tracing and ABCD matrices,
  defocus in diopters, geometric blur and Airy diffraction
- accommodation — dual phasic/tonic integrator with a Smith predictor
  for the ciliary delay
- pupil light reflex — delayed negative feedback on log retinal
  illuminance
- phototransduction — four-state ODE (rhodopsin, transducin, PDE,
  cGMP) with a suppression LUT for steady light
- retina — difference-of-Gaussians center-surround, cone fundamentals
  and L−M / S−(L+M) opponent coordinates
- eye movements — Listing's law torsion, main-sequence kinematics,
  minimum-jerk saccades, first-passage latency, Lévy scanpaths
- the closed-loop ``Eye`` that integrates all of these per frame into
  retinogeniculate maps (``AfferentMaps``)

Cortex reads those maps, never pixels:

- ventral "what" stream — Retinex light/surface split
  (``occipital_lobe::illumination``), V1→V4 oriented Gabor quadrature
  energy (``occipital_lobe::cortex``), then incremental PCA and ridge
  binding in ``visual_cortex.py`` (VTC → MTL)
- recognizers — objects in ``occipital_lobe.object_recognition``
  (IT), faces in ``genesis_body.FaceRecognizer``
  (``occipital_lobe.recognition`` is its words-side doc)
- dorsal "where" stream — MSTd two-view epipolar geometry and MT
  optic flow in ``occipital_lobe.epipolar``/``occipital_lobe.motion``,
  feeding the parietal priority map

This module is the words-side percept built on that faculty:
``VisionScene`` is structured data for the language engine, not a
sentence it recites.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

from Self_World.Python.genesis_client.protocol import (
    CHEM_ACETYLCHOLINE,
    CHEM_DOPAMINE,
    CHEM_NOREPINEPHRINE,
    CHEM_OXYTOCIN,
    EMOTIONAL_TAG_SIZE,
)
from Self_World.Python.infrastructure.config import default_data_dir
from Self_World.Python.occipital_lobe.epipolar import EpipolarProcessor, TwoViewReport
from Self_World.Python.occipital_lobe.motion import MotionField, MotionProcessor
from Self_World.Python.occipital_lobe.object_recognition import DetectedObject, ObjectRecognizer
from Self_World.Python.occipital_lobe.sight.optic_nerve import (
    NAME as _OPTIC_NERVE_NAME,
)
from Self_World.Python.occipital_lobe.sight.optic_nerve import (
    OpticNerve,
    latest_frame,
)
from Self_World.Python.temporal_lobe.concepts import RelationType

try:
    _body: Any = __import__("genesis_body")
except Exception:  # noqa: BLE001 — the eye is optional; text-only degrades
    _body = None

if TYPE_CHECKING:
    from Self_World.Python.limbic_system.emotion import EmotionalState
    from Self_World.Python.occipital_lobe.visual_spacetime import VisualSpacetimeBridge

logger = logging.getLogger(__name__)


def _finite_or(value: Any, default: float) -> float:
    """Return finite floats; malformed/non-finite inputs use ``default``."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


def _adapted_frame(eye_state: dict | None, fallback: np.ndarray) -> np.ndarray:
    """Return the eye's Retinex chromatic-adapted frame, else ``fallback``.

    ``Eye.look`` splits retinal radiance into illuminant and surface
    (Land's Retinex) and hands back the partially von Kries-adapted
    frame at analysis resolution. Every cortical analysis consumes that
    frame: colour names belong to surfaces, not to the colour of the
    light. Older eye builds and the no-eye fallback carry no adapted
    frame, so the raw view stands in.
    """
    if not eye_state:
        return fallback
    raw = eye_state.get("adapted_rgb24")
    width = eye_state.get("adapted_width")
    height = eye_state.get("adapted_height")
    if raw is None or not width or not height:
        return fallback
    try:
        w = int(width)
        h = int(height)
        data = np.frombuffer(bytes(raw), dtype=np.uint8)
        if w <= 0 or h <= 0 or data.size != w * h * 3:
            return fallback
        return data.reshape(h, w, 3)
    except (TypeError, ValueError):
        return fallback


# Below this relay gain the thalamus is blocking sensory transmission
# (TRN inhibition in NREM; the near-block of REM). NREM sits near 0.02,
# REM near 0.08, drowsy/overwhelmed and waking phases well above 0.15 —
# so the gate is effectively the sleep boundary, not an arousal ramp.
_THALAMIC_BLOCK = 0.15

# The afferent nerves cortex can look through, mapped to their
# shared-memory segments. Today there is one — the body's own eye —
# but the map is a vocabulary, not a gate: a bare segment name also
# works, so any nerve-style publisher can join without a code change.
NERVE_SEGMENTS = {"optic": _OPTIC_NERVE_NAME}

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

# A negative optic-availability probe is re-tried on this cadence —
# the eye attaches late (the daemon and retina come up in their own
# order), so "no frame yet" must not be cached as blindness for the
# life of the process. A positive probe stays cached: the eye existed.
_OPTIC_REPROBE_S = 2.0

# Nominal frame interval the eye integrates at when the caller doesn't
# track one — 30 fps, the cadence the afferent nerves publish at.
_DEFAULT_FRAME_DT = 1.0 / 30.0


def face_recognizer(data_dir=None):
    """The body's face recognizer — ``genesis_body.FaceRecognizer``.

    Classical CV in Rust: skin-chroma segmentation for detection,
    16×16 YCbCr patch-embedding cosine matching for identity, named faces
    plus anonymous "face:N" clusters persisted beside her data. No
    model files, no cv2 — always available when the extension is.
    Returns None when the body is absent or too old to carry it.
    """
    try:
        _body: Any = __import__("genesis_body")
    except ImportError:
        return None
    cls = getattr(_body, "FaceRecognizer", None)
    if cls is None:
        return None
    return cls(str(data_dir) if data_dir is not None else None)


@dataclass
class VisionScene:
    """The structured content of one glance — perception, not prose.

    This is data: what it actually perceived, as fields the language
    engine composes its report from. Nothing here is a sentence it
    recites; ``see()`` hands this to the caller, and the caller routes
    ``as_metadata()`` through the language engine.
    """

    # "ok" | "unavailable" | "mid_update" | "unprocessed" | "gated"
    # | "stale" (the body's feed froze — a dead writer's last frame
    # must not pose as a live scene)
    status: str = "ok"
    # Which afferent nerve this look came through — "optic" (the
    # body's camera eye) or the name of another nerve segment.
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
    # The eye's own read of the light field — photometric regime and
    # scene luminance as the retina measured them.
    visual_regime: str = ""
    scene_luminance: float = 0.0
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
    # Whether this look ran the DNN identification stages — False
    # means faces/objects are empty because recognition was off,
    # not because the scene held none. Downstream presence marking
    # must not read stale last-seen trackers as this look's finding.
    recognized: bool = False
    n_unknown_faces: int = 0
    # Faces matching an anonymous cluster — people she has seen
    # before but never named. Distinct from strangers: "familiar"
    # is recognition without identity.
    n_familiar_faces: int = 0
    # Each entry: {"name": ..., "color": ... or "", "position": ...}
    objects: list[dict[str, str]] = field(default_factory=list)
    # V1/V2 gamma-bound proto-objects — pre-recognition assemblies the
    # binding stage grouped this look. Each entry: {"color", "position",
    # "size", "coherence"} — candidate surfaces, not identified objects
    # (``objects`` above is the recognizer's verdict; this is what
    # cortex bound before anyone named it).
    proto_objects: list[dict] = field(default_factory=list)
    light_direction: str = ""  # "left" / "right" / ""
    highly_structured: bool = False
    salience: float = 0.0
    # Per-region dominant colour names — {"left": "blue", "center":
    # "brown", ...} for left/center/right/top/bottom. Spatial colour
    # is what lets the report say where the colours are, not just that
    # one exists.
    color_regions: dict[str, str] = field(default_factory=dict)
    # Dorsal stream (MSTd): the two-view epipolar geometry between this
    # look and the last one — self-motion, heading, and parallax depth
    # as data. "still" | "turn" | "travel" | "unresolved", empty when
    # no pair exists yet or the dorsal stage failed.
    view_motion: str = ""
    view_direction: str = ""  # heading or swing: left/right/up/down/toward/away
    view_motion_deg: float = 0.0  # rotation between the looks, degrees
    near_structure: str = ""  # region of strongest parallax: left/center/right
    movers: int = 0  # independently-moving tracked structure
    # The geometry's own confidence and precision — how many tracks
    # the ego-motion model explained, the residual it left, the share
    # of the view reading nearer than median depth, and where the
    # independent movers sit.
    view_tracks: int = 0
    view_inliers: int = 0
    view_residual_px: float = 0.0
    view_near_fraction: float = 0.0
    view_mover_region: str = ""  # left/center/right — where movers sit
    view_mover_height: str = ""  # upper/middle/lower — how high movers sit
    view_heading_deg: float = 0.0  # travel angle off the optical axis
    # The recovered camera geometry itself — the essential and
    # fundamental matrices and unit translation the two-view solve
    # produced, as rounded lists (None entries where the solve didn't
    # reach that stage). The scalars above are its readout; this is
    # the matrix a downstream transform consumes.
    view_geometry: dict = field(default_factory=dict)
    # Phototransduction cascade state — the eye's own enzymatic model
    # runs inside ``genesis_body.Eye``; the scene carries no separate
    # reading. Kept as a slot for callers that inspect it.
    phototransduction: object | None = None
    # Dorsal stream (LIP): where the priority map selected attention
    # to land this look — {"x", "y", "salience", "feature"} in
    # frame pixels. None when no dorsal callback is wired.
    attended: dict | None = None

    def as_metadata(self) -> dict:
        """The scene as language-engine metadata (the ``vision_scene`` slot)."""
        return {
            "nerve": self.nerve,
            "light": self.light_level,
            "warmth": self.warmth,
            "color": self.dominant_color,
            "faces": list(self.faces),
            "n_unknown_faces": self.n_unknown_faces,
            "n_familiar_faces": self.n_familiar_faces,
            "objects": [dict(o) for o in self.objects],
            "proto_objects": [dict(o) for o in self.proto_objects],
            "light_direction": self.light_direction,
            "structured": self.highly_structured,
            "salience": self.salience,
            "regions": dict(self.color_regions),
            "view_motion": self.view_motion,
            "view_direction": self.view_direction,
            "view_motion_deg": self.view_motion_deg,
            "near_structure": self.near_structure,
            "movers": self.movers,
            "view_tracks": self.view_tracks,
            "view_inliers": self.view_inliers,
            "view_residual_px": self.view_residual_px,
            "view_near_fraction": self.view_near_fraction,
            "view_mover_region": self.view_mover_region,
            "view_mover_height": self.view_mover_height,
            "view_geometry": self.view_geometry,
            "view_heading_deg": self.view_heading_deg,
            "illuminant": self.illuminant,
            "shadow_fraction": self.shadow_fraction,
            "shadow_direction": self.shadow_direction,
            "focus_m": self.focus_m,
            "lid": self.lid,
            # The eye's own read of the light field — photometric
            # regime and scene luminance as the retina measured them.
            "visual_regime": self.visual_regime,
            "scene_luminance": self.scene_luminance,
            "phototransduction": self.phototransduction,
            "attended": self.attended,
        }

    def memory_text(self) -> str:
        """Compact structural record for episodic memory — data, not speech."""
        parts = [f"scene | {self.light_level} {self.warmth} {self.dominant_color}".rstrip()]
        if self.faces or self.n_unknown_faces or self.n_familiar_faces:
            named = ",".join(self.faces) or "none"
            bits = []
            if self.n_familiar_faces:
                bits.append(f"{self.n_familiar_faces} familiar")
            if self.n_unknown_faces:
                bits.append(f"{self.n_unknown_faces} unknown")
            parts.append(f"faces: {named} (+{', '.join(bits)})")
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
        return " | ".join(parts)


class Vision:
    """Look through the optic nerve and produce a structured scene percept.

    The transduction is the mathematical eye — ``genesis_body.Eye``
    (the ``eye-rs`` port: optics, accommodation, pupil, retina, eye
    movements). What the frame *means* is assembled here from the
    recognizers downstream of the eye: object recognition (IT), face
    recognition (FFA), two-view geometry (MSTd), and optic flow (MT)
    feeding the parietal priority map.

    When ``genesis_body`` is not built, the eye stage is skipped and
    the scene still assembles from the recognizers — a dimmer but
    honest percept.
    """

    def __init__(self) -> None:
        """Initialize the vision system."""
        self._available: bool | None = None
        self._optic_probe_at = 0.0
        # Per-nerve last-look signatures — the change detector compares
        # this look against the previous one *through the same
        # afferent*. Nerves are not consecutive: a look through one
        # named nerve followed by another is a scene change by
        # definition, not by
        # content — sharing the trackers across nerves would report
        # "changed" on every alternation and diff objects across
        # unrelated scenes. (The epipolar and motion stages key their
        # histories the same way.)
        self._scene_prev: dict[str, dict] = {}
        # Per-nerve subsampled luminance of the last ambient tick —
        # the change read that keeps the always-on stream honest
        # without re-running scene analysis every frame.
        self._ambient_prev: dict[str, np.ndarray] = {}
        # Persistent nerve attachments for the ambient stream — a
        # one-shot latest_frame() would mmap-unmap the segment every
        # tick. The view stays valid while the nerve is attached;
        # counters detect a frozen feed (dead retina publishing
        # under a live name).
        self._ambient_nerves: dict[str, OpticNerve] = {}
        self._ambient_counters: dict[str, int] = {}
        self._ambient_stale_ticks: dict[str, int] = {}
        # The mathematical eye — one per named afferent, lazily
        # created on first use so we don't pay its construction cost
        # if there's no camera. The closed-loop state (retinal
        # persistence, gaze, pupil) is only meaningful between
        # consecutive frames of the same scene stream: sharing one
        # eye across nerves would difference unrelated scenes in the
        # motion channel and carry one scene's gaze into another.
        self._eyes: dict[str, object] = {}
        # Per-nerve wall-clock of the last perceived frame — the eye's
        # integration step ``dt``.
        self._eye_last: dict[str, float] = {}
        self._on_gamma: Callable[[float], None] | None = None
        # Calibrated bridge to the shared self/inner/outer causal
        # workspace, attached by the caller via
        # set_visual_spacetime_bridge; raw camera pixels are never
        # treated as world position without one.
        self._visual_spacetime_bridge: VisualSpacetimeBridge | None = None
        # Facing orientation — which frame her reports carry.
        # "without" (default): looking out — the raw capture reads the
        # way she faces the world: light on her right is field-right.
        # "within": the mirror view — a single-axis reflection, the
        # handedness of someone facing her, so a raised right hand
        # reads "right" the way that person experiences it.
        # "up"/"down": the optical axis tipped to a pole — the image
        # itself is unchanged, but her geometry reports through the
        # tipped frame.
        self.facing: str = "without"
        # Sight callback — fired on every analyzed look with the
        # visual drive (salience × relay gain). The brain wave system
        # uses it for alpha blocking (the Berger effect): retinal
        # input reaching cortex suppresses occipital alpha whether
        # or not the look produced structure.
        self._on_sight: Callable[[float], None] | None = None
        # Object recognition — its "inferotemporal cortex" (IT).
        # Lazily created on first use. Detects and identifies objects.
        self._object_recognizer: ObjectRecognizer | None = None
        self._last_objects: list[str] = []  # names of objects last seen
        # Face recognition — its "fusiform face area" (FFA).
        # Lazily created on first use. Detects and identifies people.
        self._face_recognizer: Any | None = None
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
        # successive looks through ONE afferent, so each named nerve
        # keeps its own pair history instead of contaminating another
        # afferent's motion parallax with unrelated frames.
        self._epipolars: dict[str, EpipolarProcessor] = {}
        # Corticothalamic engagement — how strongly recent seeing has
        # been attending vision, decayed toward the next look. The
        # heartbeat pushes it to the body as SET_OPTIC_GAIN — V1's
        # layer-6 feedback onto the thalamic relay.
        self._optic_engagement = 0.0
        self._optic_engagement_at = 0.0
        # Dorsal stream — MT/V5 optic flow per named nerve (separate
        # afferents keep separate frame histories, like the epipolar
        # stages) and
        # the callback that hands the neural signals to the parietal
        # priority map. Projected in by Mind; vision never imports
        # parietal beyond the shared estimator modules.
        self._motions: dict[str, MotionProcessor] = {}
        self._on_dorsal: Callable | None = None

    # ── Wiring ─────────────────────────────────────────────────────

    def set_gamma_callback(self, callback: Callable[[float], None]) -> None:
        """Register a callback for visual-gain updates.

        The brain wave system uses this to modulate occipital gamma
        synchrony based on what it actually sees. The drive is the
        scene's salience — the attended-structure signal the eye's
        ganglion output stands behind.
        """
        self._on_gamma = callback

    def set_visual_spacetime_bridge(self, bridge) -> None:
        """Connect a calibrated VisualSpacetimeBridge to this visual cortex."""
        from Self_World.Python.occipital_lobe.visual_spacetime import VisualSpacetimeBridge

        if not isinstance(bridge, VisualSpacetimeBridge):
            raise TypeError("bridge must be a VisualSpacetimeBridge")
        self._visual_spacetime_bridge = bridge

    def set_sight_callback(self, callback: Callable[[float], None]) -> None:
        """Register a callback fired on every analyzed look.

        Carries the visual drive — scene salience scaled by the
        thalamic relay gain the body reported for that look. Unlike
        the gamma feed (which needs attended structure), this fires
        whenever light reached cortex: alpha dropout needs only that
        input arrived.
        """
        self._on_sight = callback

    def set_dorsal_callback(self, callback: Callable | None) -> None:
        """Register the dorsal-stream sink for each analyzed look.

        Called as ``callback(rgb, field, motion_field, objects)``
        after the eye has perceived the frame — ``field`` is ``None``
        now that the V1 sparse-coding stage is gone; the parietal
        priority map reads the frame, the optic flow, and the
        recognized objects. Whatever it returns (the attended
        location, typically) lands on the scene.
        """
        self._on_dorsal = callback

    def set_face_recognizer(self, recognizer: Any | None) -> None:
        """Install a configured face recognizer.

        Mind binds the recognizer to its own data directory so known
        faces persist across sessions; vision keeps the default
        data-dir recognizer when this is never called.
        """
        self._face_recognizer = recognizer

    # ── Sublayers ──────────────────────────────────────────────────

    def _get_eye(self, nerve: str = "optic"):
        """Get or lazily create the mathematical eye for this afferent."""
        eye = self._eyes.get(nerve)
        if eye is None and _body is not None and hasattr(_body, "Eye"):
            try:
                eye = _body.Eye(42)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"vision._get_eye: {e!r}")
                eye = False
            self._eyes[nerve] = eye
        return eye or None

    def _perceive_eye(self, rgb: np.ndarray, nerve: str) -> dict | None:
        """Run one frame through the mathematical eye.

        Returns the eye's ``FrameState`` dict, or ``None`` when the
        extension isn't built or the frame isn't a plain RGB24 image.
        The eye integrates at the look cadence — ``dt`` is the wall
        time since this nerve's last perceived frame.
        """
        eye = self._get_eye(nerve)
        if eye is None or rgb.ndim != 3 or rgb.shape[2] != 3:
            return None
        now = time.monotonic()
        last = self._eye_last.get(nerve, 0.0)
        dt = now - last if last > 0.0 else _DEFAULT_FRAME_DT
        self._eye_last[nerve] = now
        dt = min(max(dt, 1.0 / 240.0), 1.0)
        try:
            h, w = rgb.shape[:2]
            data = np.ascontiguousarray(rgb, dtype=np.uint8)
            # look() is the cortical readout — FrameState plus the
            # Retinex illumination split (illuminant, light direction,
            # shadow candidates). perceive_rgb24 is the raw fallback.
            if hasattr(eye, "look"):
                return eye.look(w, h, data.tobytes(), dt, 1.0)
            return eye.perceive_rgb24(w, h, data.tobytes(), dt, 1.0)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"vision._perceive_eye: {e!r}")
            return None

    def _motion_field(self, rgb: np.ndarray, nerve: str) -> MotionField | None:
        """MT/V5 optic flow between this look and the nerve's last one.

        One processor per named afferent — different nerves' frames
        aren't consecutive, so sharing one would report cross-feed
        motion (the same reason the epipolar stages are per-nerve).
        """
        if self._on_dorsal is None:
            return None
        processor = self._motions.get(nerve)
        if processor is None:
            processor = self._motions[nerve] = MotionProcessor()
        return processor.process(rgb)

    def _dorsal_attention(
        self,
        rgb: np.ndarray,
        objects: list,
        nerve: str,
        proto_figures: list[dict] | None = None,
    ) -> dict | None:
        """MT → LIP: hand this look to the parietal priority map.

        The dorsal where-pathway runs beside the ventral scene
        build: optic flow between consecutive frames feeds the
        priority map's dynamic channel, which selects where
        attention lands next. The callback (projected in by Mind)
        owns the map itself — vision only supplies the neural
        signals. Returns the attended location for the scene, or
        ``None`` when no dorsal sink is wired.

        ``proto_figures`` are this look's gamma-bound assemblies —
        they fill the priority map's ``v1`` slot, the position-
        tagged feature channel the old sparse-coding stage used to
        feed. Binding output *is* the V1/V2 signal the map was
        built to read.
        """
        if self._on_dorsal is None:
            return None
        try:
            motion = self._motion_field(rgb, nerve)
            v1 = _proto_v1_view(proto_figures)
            attended = self._on_dorsal(rgb, v1, motion, objects)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"vision._dorsal_attention: {e!r}")
            return None
        if attended is None:
            return None
        out = {
            "x": attended.x,
            "y": attended.y,
            "salience": attended.salience,
            "feature": attended.feature,
            "map_y": getattr(attended, "map_y", None),
            "map_x": getattr(attended, "map_x", None),
            "scene_salience": getattr(attended, "scene_salience", None),
        }
        # The optic-flow field's own summary — how much of the view
        # moved and which way it flowed, plus where the quickest
        # motion sits. Dorsal-stream data riding the same report.
        if motion is not None:
            out["flow_motion"] = round(motion.global_motion, 3)
            out["flow_direction_deg"] = round(math.degrees(motion.dominant_direction), 1)
            fastest = motion.fastest()
            if fastest is not None:
                out["flow_fastest"] = {
                    "x": round(fastest.x, 1),
                    "y": round(fastest.y, 1),
                    "speed": round(fastest.speed, 2),
                }
        return out

    def _proto_figures(self, nerve: str, frame_shape) -> list[dict]:
        """V1/V2 gamma-bound proto-objects from the last look's afferents.

        ``genesis_body.Eye.proto_objects`` runs the Kuramoto binding on
        the retained afferent maps — the same look ``_perceive_eye``
        just fed, so call it on that nerve's eye only after a frame
        arrived. Field-filling assemblies (a surface covering half the
        binding grid or more) are the ground, not figures, and are
        dropped. Returns normalized-centroid dicts the dorsal map and
        the scene readout share; empty when the eye didn't run or bound
        nothing.
        """
        eye = self._get_eye(nerve)
        proto_fn = getattr(eye, "proto_objects", None) if eye is not None else None
        if proto_fn is None:
            return []
        try:
            protos = proto_fn()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"vision._proto_figures: {e!r}")
            return []
        h, w = frame_shape[:2]
        grid = 64.0  # occipital_lobe::cortex::CORTICAL_GRID
        figures = []
        for o in protos:
            try:
                size = int(o.get("size", 0))
                if size <= 0 or size >= 0.5 * grid * grid:
                    continue
                row, col = o["centroid"]
                cx = min(max(col / grid, 0.0), 1.0)
                cy = min(max(row / grid, 0.0), 1.0)
                figures.append(
                    {
                        "color": str(o.get("color_name", "") or ""),
                        "color_index": int(o.get("color_index", 0)),
                        "size": size,
                        "coherence": _finite_or(o.get("coherence"), 0.0),
                        "cx": cx,
                        "cy": cy,
                        "x": cx * w,
                        "y": cy * h,
                    }
                )
            except Exception as e:  # noqa: BLE001 — one bad assembly must not blind the look
                logger.debug(f"vision._proto_figures entry: {e!r}")
        figures.sort(key=lambda f: f["size"], reverse=True)
        return figures[:8]

    def is_available(self, nerve: str = "optic") -> bool:
        """Return whether a live optic-nerve feed can be read.

        ``nerve`` selects the afferent: ``"optic"`` is the body's own
        eye — a positive probe is cached for the process's life, but a
        negative one is re-tried every ``_OPTIC_REPROBE_S`` because the
        eye attaches late and "no frame yet" is not blindness. Any
        other named nerve — an entry in ``NERVE_SEGMENTS`` or a bare
        segment name — is probed live by attach, since such a feed
        comes and goes.
        """
        if nerve != "optic":
            try:
                OpticNerve(NERVE_SEGMENTS.get(nerve, nerve)).close()
            except OSError:
                return False
            return True
        now = time.monotonic()
        if self._available is True:
            return True
        if self._available is False and now - self._optic_probe_at < _OPTIC_REPROBE_S:
            return False
        self._optic_probe_at = now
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
            logger.debug(f"vision.is_available: {e!r}")
            self._available = False
        return self._available

    def _get_face_recognizer(self) -> Any | None:
        """Get or lazily create the face recognizer.

        The recognizer lives in the body — ``genesis_body.FaceRecognizer``,
        classical CV with no model files. Returns None when the
        extension is absent or too old to carry it.
        """
        if self._face_recognizer is None:
            self._face_recognizer = face_recognizer(default_data_dir())
        if self._face_recognizer is None or not self._face_recognizer.is_available():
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

    def _two_view_geometry(self, rgb, nerve: str = "optic") -> TwoViewReport | None:
        """Relate this look to the last one — self-motion and depth.

        A geometry failure degrades the percept; it doesn't blind it.
        """
        try:
            return self._get_epipolar(nerve).process(rgb)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"vision._two_view_geometry: {e!r}")
            return None

    # ── Public percept API ─────────────────────────────────────────

    def get_face_recognizer(self) -> Any | None:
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

        The anonymous-cluster pass runs read-only here — a face in a
        photograph can match a familiar stranger but cannot mint
        identities or accrue sightings for people who were never
        actually in the room.
        """
        names, n_unknown, _n_familiar = self._recognize_faces(rgb, learn_strangers=False)
        return names, n_unknown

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
                logger.debug(f"vision._recognize_objects: {e!r}")
        self._last_objects = [o.name for o in objects]
        object_colors = _object_colors(rgb, objects)
        return objects, object_colors

    def _recognize_faces(self, rgb, learn_strangers: bool = True) -> tuple[list[str], int, int]:
        """Detect and identify faces (FFA).

        Returns (face_names, n_unknown_faces, n_familiar_faces) —
        familiar counts the anonymous-cluster matches: people she has
        seen before but never named, which are not strangers.
        """
        face_names: list[str] = []
        n_unknown_faces = 0
        n_familiar_faces = 0
        person_keys: list[str] = []
        recognizer = self._get_face_recognizer()
        if recognizer is not None:
            try:
                h, w = rgb.shape[:2]
                faces = recognizer.detect_faces(
                    np.ascontiguousarray(rgb, dtype=np.uint8).tobytes(),
                    w,
                    h,
                    learn_strangers,
                )
                for f in faces:
                    if f.get("name"):
                        face_names.append(f["name"])
                    elif f.get("tier") == "familiar":
                        n_familiar_faces += 1
                    else:
                        n_unknown_faces += 1
                    # Every face carries a person key — named or the
                    # anonymous "face:N" cluster — so a familiar
                    # stranger's presence registers like anyone's.
                    if f.get("person_key"):
                        person_keys.append(f["person_key"])
            except Exception as e:  # noqa: BLE001
                logger.debug(f"vision._recognize_faces: {e!r}")
        self._last_faces = face_names
        self._last_person_keys = person_keys
        return face_names, n_unknown_faces, n_familiar_faces

    # ── The look ───────────────────────────────────────────────────

    def see(
        self,
        client=None,
        emotion: EmotionalState | None = None,
        network=None,
        mirror: bool | None = None,
        nerve: str = "optic",
        facing: str | None = None,
        recognize: bool = False,
    ) -> VisionScene:
        """Look through an afferent nerve and return the structured scene.

        One look joins the faculties of sight:
        1. Read the thalamic gate — a closed gate is a blind look
        2. Capture a frame from the nerve (shared memory)
        3. Convert to RGB if needed
        4. Run the mathematical eye over the frame (``genesis_body.Eye``)
        5. Analyze color, lighting, and spatial layout
        6. Detect and identify objects (IT cortex) and faces (FFA)
        7. Relate this look to the last (MSTd two-view geometry)
        8. Package the percept as a VisionScene
        9. Wire into memory, concept network, neurochemistry, brain waves

        ``facing`` selects the orientation this look reports through —
        ``None`` (default) follows ``self.facing``; ``"without"`` looks
        out at the world, ``"within"`` takes the facing (mirror) view,
        ``"up"``/``"down"`` tip the optical axis to a pole. ``mirror``
        is the legacy switch — ``True`` means ``"within"``.

        ``nerve`` selects the afferent — ``"optic"`` is the body's
        camera eye; any other name in ``NERVE_SEGMENTS`` or a bare
        segment name is also accepted (see ``NERVE_SEGMENTS``). The
        thalamic gate applies to every nerve — cortex cannot see
        around a closed thalamus on any channel.

        ``recognize`` runs the DNN identification stages (YOLO
        objects, YuNet+SFace faces) — seconds of cv2.dnn inference
        that does not belong on every glance. It is opt-in: the
        percept (eye, colour, lighting, geometry, motion) is the
        look; naming what is in it is a deliberate second act.
        Face/object identification is meant to move into the Rust
        body — until then it stays available but off the metronome's
        clock.

        The return value is structured percept data, not a sentence —
        the caller hands ``scene.as_metadata()`` to the language engine,
        which composes its actual report from it.
        """
        gate = self._optic_gate(client, nerve)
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
                rgb = yuyv_to_rgb(frame)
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
                self.facing
                if facing is None and mirror is None
                else facing or ("within" if mirror else "without"),
                nerve,
                recognize=recognize,
            )
            scene.nerve = nerve
            scene.recognized = recognize
            return scene
        except Exception as e:  # noqa: BLE001
            logger.debug(f"vision.see: {e!r}")
            return VisionScene(status="unprocessed")

    def ambient_tick(self, client=None, nerve: str = "optic") -> float | None:
        """One tick of the always-on visual stream.

        Transduction without analysis — the thalamic gate, the
        latest frame, the mathematical eye's closed-loop step, and a
        cheap change/light read. This is what keeps her eyes open
        between volition looks: alpha stays blocked while light
        arrives, the corticothalamic engagement gain stays fed, and
        the eye's integrator runs on real frame cadence instead of
        look-to-look gaps. Scene analysis (IT/FFA/geometry/memory/
        chemistry) stays with ``see()`` — attention, not the stream,
        decides what becomes a percept.

        Returns the visual drive (0..1) for this tick, or ``None``
        when the look was gated or no frame is flowing.
        """
        gate = self._optic_gate(client, nerve)
        if isinstance(gate, VisionScene):
            return None
        relay_gate, _pupil_mm, focus_m, _lid = gate
        if not self.is_available(nerve):
            return None
        try:
            # Persistent attachment — the ambient stream reads the
            # segment in place instead of paying an mmap+memcpy per
            # tick. A missing segment is darkness, not a fault.
            nerve_obj = self._ambient_nerves.get(nerve)
            if nerve_obj is None:
                try:
                    nerve_obj = OpticNerve(NERVE_SEGMENTS.get(nerve, nerve))
                except (FileNotFoundError, OSError):
                    return None
                self._ambient_nerves[nerve] = nerve_obj
            counter = nerve_obj.read_header()[0]
            if counter == 0:
                return None
            # A frozen counter means the writer died under a live
            # name — the body's freshness check covers "optic";
            # every other afferent gets the same verdict here.
            if counter == self._ambient_counters.get(nerve):
                stale = self._ambient_stale_ticks.get(nerve, 0) + 1
                self._ambient_stale_ticks[nerve] = stale
                if stale >= 3:
                    return None
            else:
                self._ambient_stale_ticks[nerve] = 0
            self._ambient_counters[nerve] = counter
            frame = nerve_obj.latest(copy=False)
            if frame is None:
                return None
            if frame.ndim == 3 and frame.shape[2] == 3:
                rgb = frame
            elif frame.ndim == 3 and frame.shape[2] == 2:
                rgb = yuyv_to_rgb(frame)
            else:
                return None

            # Same orientation rule as a look — the stream reads the
            # view she is actually facing.
            if self.facing == "within":
                rgb = mirror_view(rgb)

            # The body's ciliary report keeps the lens accommodated
            # between looks, same as a look does.
            if focus_m is not None and focus_m > 0.0:
                eye = self._get_eye(nerve)
                if eye is not None:
                    try:
                        eye.set_focus_distance(float(focus_m))
                    except Exception as e:  # noqa: BLE001
                        logger.debug(f"vision.ambient_tick: {e!r}")

            # The eye integrates at real frame cadence — dt is the
            # wall time since this nerve's last frame, not the last
            # look. Retinal persistence, gaze, and pupil stay live.
            self._perceive_eye(rgb, nerve)

            # Cheap stream read on a subsampled grid: light arriving
            # is the drive — alpha blocks on input, not on change —
            # with scene change adding a transient bump on top.
            small = rgb[::8, ::8].astype(np.float32)
            gray = small.mean(axis=2) / 255.0
            prev = self._ambient_prev.get(nerve)
            self._ambient_prev[nerve] = gray
            light = float(gray.mean())
            diff = (
                float(np.abs(gray - prev).mean())
                if prev is not None and prev.shape == gray.shape
                else 0.0
            )
            gate_gain = relay_gate if relay_gate is not None else 1.0
            drive = min(1.0, max(0.0, 0.15 + 0.85 * light + 0.5 * diff) * gate_gain)

            # Engagement accumulates like a look's — the stream keeps
            # the relay gain fed while light arrives; it decays on
            # the same half-life when the room goes dark or she
            # sleeps.
            if drive > self.corticothalamic_gain():
                self._optic_engagement = drive
                self._optic_engagement_at = time.monotonic()

            if self._on_sight is not None and drive > 0.0:
                try:
                    self._on_sight(drive)
                except Exception as e:  # noqa: BLE001
                    logger.debug(f"vision.ambient_tick: {e!r}")
            return drive
        except Exception as e:  # noqa: BLE001
            logger.debug(f"vision.ambient_tick: {e!r}")
            return None

    def _optic_gate(
        self, client, nerve: str = "optic"
    ) -> tuple[float | None, float, float | None, float] | VisionScene:
        """The thalamic gate — the body's own read of the optic nerve.

        The TRN blocks transmission during NREM/REM upstream of
        cortex, so the relay is consulted before the frame is: a
        look through a closed gate is a blind look. A daemon that
        predates the channel reports no gate and seeing proceeds
        ungated — the gate is a body signal, not a mind construct.

        The same reading carries the feed's freshness: a writer that
        died without unlinking its segment (SIGKILL) leaves a live
        name over a frozen counter, and ``latest()`` would serve the
        same frame forever — a ghost scene analysed on every look.
        ``eye_present`` + not ``frames_fresh`` is the body's own
        verdict that the feed it once had has frozen; the look
        reports ``stale`` rather than analyse a corpse. The check
        applies only to ``"optic"`` — the afferent the body samples;
        another nerve's freshness is its publisher's own affair.

        Returns the (relay_gate, pupil_mm, focus_m, lid) tuple, or a
        gated/stale ``VisionScene`` when transmission is blocked or
        the feed is dead.
        """
        relay_gate: float | None = None
        pupil_mm = 0.0
        focus_m: float | None = None
        lid = 1.0
        if client is not None:
            try:
                optic = client.get_optic_state()
            except Exception as e:  # noqa: BLE001
                logger.debug(f"vision.see: {e!r}")
                optic = None
            if optic is not None:
                relay_gate = optic.relay_gain
                pupil_mm = optic.pupil_mm
                focus_m = optic.focus_m
                lid = optic.lid
                if relay_gate is not None and relay_gate < _THALAMIC_BLOCK:
                    return VisionScene(status="gated", relay_gate=relay_gate)
                if nerve == "optic" and optic.eye_present and not optic.frames_fresh:
                    return VisionScene(status="stale", relay_gate=relay_gate)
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
        facing: str,
        nerve: str = "optic",
        recognize: bool = False,
    ) -> VisionScene:
        """Perceive one captured frame: the eye, recognition,
        geometry, packaging, integration."""
        # ── Facing orientation — out at the world, in as a mirror,
        # or tipped to a pole ─────────────────────────────────────
        # Looking out ("without", default): the capture already reads
        # the way she faces the world — her right is field-right. The
        # "within" view is a single-axis reflection (not the lens's
        # 180° inversion) — the handedness of someone facing her, so
        # her report reads the way they experience the scene. "Up"
        # and "down" tip the optical axis to a pole — the image is
        # unchanged, but geometry reports through the tipped frame.
        # Whatever orientation this look takes holds for everything
        # downstream: regions, directions and motion share it.
        if facing == "within":
            view_rgb = mirror_view(rgb)
        else:
            view_rgb = rgb

        # ── The eye — transduction in closed loop ────────────────
        # The mathematical eye (genesis_body.Eye) integrates the
        # frame through its own optics, accommodation, pupil, and
        # retina — the FrameState carries what the body did not
        # already report: gaze, regime, luminance, focus quality.
        # The body's ciliary report is mirrored onto the mathematical
        # eye — same lens, same distance. `focus_m` here is the optic
        # gate's reading; None means infinity or unreported, which
        # leaves the eye's own lens where it was.
        if focus_m is not None and focus_m > 0.0:
            eye = self._get_eye(nerve)
            if eye is not None:
                try:
                    eye.set_focus_distance(float(focus_m))
                except Exception as e:  # noqa: BLE001
                    logger.debug(f"vision._focus_eye: {e!r}")

        # The eye sees the same orientation downstream analysis uses:
        # the Retinex light direction it reports stays in the view's
        # frame (a mirrored "within" look flips light side with regions).
        eye_state = self._perceive_eye(view_rgb, nerve)
        if eye_state is not None:
            if pupil_mm <= 0.0:
                pupil_mm = _finite_or(eye_state.get("pupil_mm"), pupil_mm)
            if focus_m is None:
                # The eye's own ciliary proprioception — the object
                # distance its lens power is actually focused on
                # (infinity reads as None: relaxed is not a distance).
                fm = _finite_or(eye_state.get("focus_m"), 0.0)
                if 0.0 < fm < 1.0e6:
                    focus_m = fm
            lid = _finite_or(eye_state.get("lid_transmission"), lid)

        # ── Retinex-adapted frame — the surface image cortex reads ──
        # The eye split radiance into light and surface; every analysis
        # below (colour, recognizers, geometry, dorsal attention) reads
        # the adapted frame, falling back to the raw view only when no
        # eye ran.
        percept_rgb = _adapted_frame(eye_state, view_rgb)

        # ── V1/V2 binding — gamma-coherent proto-objects ─────────
        # The binding stage groups this look's afferents into
        # pre-recognition assemblies: they feed the dorsal priority
        # map's v1 slot, ride the scene as candidate surfaces, and
        # count toward salience as bound structure. Same look, same
        # afferents — a parallel faculty, not a pipeline stage.
        proto_figures = (
            self._proto_figures(nerve, percept_rgb.shape) if eye_state is not None else []
        )

        # ── Color and lighting analysis ─────────────────────────
        color_info = _analyze_color_and_light(percept_rgb)

        # ── Snapshot this nerve's last look's signatures ─────────
        # Change detection diffs against the previous look *through
        # this same afferent* — the recognizers refresh their
        # seen-trackers as a side effect of running, and the public
        # last-seen getters stay global (the most recent look on any
        # nerve is what "last saw" means), but "did anything change"
        # is only meaningful within one scene stream.
        prev_sig = self._scene_prev.get(nerve, {})
        prev_objects = prev_sig.get("objects", [])
        prev_faces = prev_sig.get("faces", [])
        prev_color = prev_sig.get("color")
        prev_light = prev_sig.get("light")

        # ── Object recognition (IT cortex) ─────────────────────
        # Opt-in only — YOLO is seconds of DNN inference, not a
        # per-glance cost. ``recognize=False`` leaves the lists empty;
        # the last-seen trackers keep their previous values, which is
        # what "last recognized" means anyway.
        objects: list = []
        object_colors: dict = {}
        face_names: list[str] = []
        n_unknown_faces = 0
        n_familiar_faces = 0
        if recognize:
            objects, object_colors = self._recognize_objects(percept_rgb)

            # ── Face recognition (FFA) ─────────────────────────
            # Identity is handedness-independent, but the detector and
            # SFace embeddings are trained on standard photographs —
            # the looking-out frame is the canonical view. Registration
            # and matching always run on it so a mirrored look can't
            # flip who she knows; only her *report* carries the facing
            # orientation. (Un-mirroring the view is exact: the frame is
            # a pure axis flip.)
            faces_rgb = mirror_view(percept_rgb) if facing == "within" else percept_rgb
            face_names, n_unknown_faces, n_familiar_faces = self._recognize_faces(faces_rgb)

        # ── MSTd (dorsal stream): two-view geometry of this look
        # against the last — self-motion, heading, parallax depth
        two_view = self._two_view_geometry(percept_rgb, nerve)
        if two_view is not None:
            # The report carries this look's facing orientation — the
            # workspace needs it so a mirrored look's directions land
            # un-flipped in the canonical frame.
            two_view.facing = facing
        if two_view is not None and self._visual_spacetime_bridge is not None:
            try:
                # Camera report timestamps and the shared workspace use
                # the same monotonic clock; coordinate conversion remains
                # the responsibility of the explicitly calibrated bridge.
                self._visual_spacetime_bridge.publish(two_view, time_s=time.monotonic())
            except Exception as error:  # noqa: BLE001 — causal telemetry must not blind vision
                logger.debug(f"vision.visual_spacetime: {error!r}")

        # ── Retinex illumination — the eye's light/surface split ──
        # look() carries the occipital_lobe::illumination fields;
        # adapt them to the attribute interface _build_scene reads.
        illum = None
        if eye_state is not None and "illuminant_name" in eye_state:
            illum = SimpleNamespace(
                illuminant_name=str(eye_state.get("illuminant_name", "") or ""),
                shadow_fraction=float(eye_state.get("shadow_fraction", 0.0) or 0.0),
                shadow_direction=str(eye_state.get("shadow_direction", "") or ""),
                light_direction=str(eye_state.get("light_direction", "") or ""),
            )

        # ── Package the structured scene percept ────────────────
        scene = _build_scene(
            color_info,
            objects,
            object_colors,
            face_names,
            n_unknown_faces,
            n_familiar_faces,
            None,
            two_view,
            illum,
        )
        scene.relay_gate = relay_gate
        scene.pupil_mm = pupil_mm
        scene.focus_m = focus_m
        scene.lid = lid
        if eye_state is not None:
            scene.visual_regime = str(eye_state.get("visual_regime", "") or "")
            scene.scene_luminance = _finite_or(eye_state.get("scene_luminance"), 0.0)
            scene.highly_structured = bool(eye_state.get("highly_structured", False))
            # Phototransduction cascade readout — the ganglion peaks
            # are the cascade's output as cortex sees it (rg/by
            # channels plus the peak firing rate).
            peaks = {
                k: eye_state.get(k)
                for k in ("rg_ganglion_peak", "by_ganglion_peak", "peak_rate")
                if eye_state.get(k) is not None
            }
            if peaks:
                scene.phototransduction = peaks
        # Dorsal stream: optic flow → parietal priority map, with the
        # bound proto-objects as its v1 feature input.
        scene.attended = self._dorsal_attention(percept_rgb, objects, nerve, proto_figures)
        scene.proto_objects = [
            {
                "color": f["color"],
                "position": _figure_position(f["cx"], f["cy"]),
                "size": f["size"],
                "coherence": round(f["coherence"], 2),
            }
            for f in proto_figures
        ]

        self._integrate_scene(
            scene,
            color_info,
            objects,
            face_names,
            prev_objects,
            prev_faces,
            prev_color,
            prev_light,
            network,
            client,
            emotion,
            two_view,
            proto_figures,
        )

        # Record this look as the nerve's new baseline for the next
        # change detection — written after integration so a failed
        # look never poisons the comparison.
        self._scene_prev[nerve] = {
            "color": color_info.dominant_color,
            "light": color_info.light_level,
            "objects": [o.name for o in objects],
            "faces": list(face_names),
        }

        return scene

    def _integrate_scene(
        self,
        scene: VisionScene,
        color_info,
        objects: list,
        face_names: list[str],
        prev_objects: list[str],
        prev_faces: list[str],
        prev_color: str | None,
        prev_light: str | None,
        network,
        client,
        emotion: EmotionalState | None,
        two_view: TwoViewReport | None = None,
        proto_objects: list[dict] | None = None,
    ) -> None:
        """Wire the built scene into memory, chemistry, and brain waves.

        Runs change detection, salience, concept-network learning,
        neurochemical modulation, episodic encoding, and the visual
        gain feed. ``prev_*`` are this nerve's prior-look signatures —
        the recognizers already refreshed the global last-seen trackers,
        so the change detector compares against the per-nerve
        snapshot, never a list a recognizer just overwrote. Mutates
        the scene (salience).
        """
        # ── Change detection ───────────────────────────────────
        # A moved view is a changed view — the orienting signal cares
        # that the visual field shifted, not only that its content did.
        changed = (
            prev_color != color_info.dominant_color
            or prev_light != color_info.light_level
            or prev_objects != [o.name for o in objects]
            or prev_faces != face_names
            or (two_view is not None and two_view.moved)
        )

        # ── Salience ───────────────────────────────────────────
        mean_saturation = color_info.mean_saturation
        salience = self._compute_salience(
            color_info,
            objects,
            face_names,
            two_view,
            proto_objects,
        )

        # ── Wire into the concept network ──────────────────────
        if network is not None:
            _learn_scene(
                network,
                color_info.dominant_color,
                color_info.light_level,
                salience,
                color_info.regions,
            )
            if objects:
                _learn_objects(network, objects, salience)
            _learn_view_motion(network, two_view, objects, salience)

        scene.salience = salience

        # ── Alpha blocking — visual input suppresses occipital alpha ──
        # The Berger effect: input through the retinogeniculate path
        # desynchronises posterior alpha. It fires on every analyzed
        # look — structure or not — scaled by the relay gain the body
        # reported, since a half-open gate passes half the drive.
        if self._on_sight is not None:
            gate = scene.relay_gate if scene.relay_gate is not None else 1.0
            try:
                self._on_sight(salience * gate)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"vision._integrate_scene: {e!r}")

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
                    objects,
                    face_names,
                )
            except Exception as e:  # noqa: BLE001
                logger.debug(f"vision._integrate_scene: {e!r}")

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

        # ── Feed visual gain to brain waves ────────────────────
        # The gamma-band drive is the scene's attended structure —
        # faces, objects, and motion all raise it; a blank wall
        # leaves it dark.
        if self._on_gamma is not None:
            gamma_power = min(1.0, salience)
            if gamma_power > 0:
                try:
                    self._on_gamma(gamma_power)
                except Exception as e:  # noqa: BLE001
                    logger.debug(f"vision._integrate_scene: {e!r}")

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
        objects: list,
        face_names: list[str],
        two_view: TwoViewReport | None = None,
        proto_objects: list[dict] | None = None,
    ) -> float:
        """Compute overall scene salience from color, objects, and faces."""
        mean_saturation = _finite_or(color_info.mean_saturation, 0.0)
        color_salience = _finite_or(
            0.25 + 0.35 * _finite_or(color_info.brightness, 0.0) + 0.4 * mean_saturation,
            0.0,
        )
        salience = color_salience
        if two_view is not None and two_view.moved:
            # A shifted view is inherently attended — the organism moved
            # or the world did; either way the scene is not the same one.
            salience = max(salience, 0.45)
        if proto_objects:
            # Bound proto-objects are structure cortex actually
            # segmented — pre-recognition, so they earn a middling term
            # below recognized objects and faces, weighted by how
            # coherently the assemblies locked.
            n = min(len(proto_objects), 4)
            mean_coh = sum(_finite_or(o.get("coherence"), 0.0) for o in proto_objects) / max(
                len(proto_objects), 1
            )
            structure = (0.30 + 0.07 * n) * min(1.0, mean_coh * 2.0)
            salience = max(salience, min(0.55, structure))
        if objects:
            # Scale object salience by the largest object's area_ratio —
            # a large object dominating the frame is more salient than
            # a tiny object in the corner. area_ratio is the fraction
            # of the frame the object occupies (0-1).
            max_area = max((_finite_or(o.area_ratio, 0.0) for o in objects), default=0.0)
            object_salience = _finite_or(0.4 + max_area * 2.0, 0.0)
            salience = max(salience, object_salience)
        if face_names:
            salience = max(salience, 0.8)
        return _finite_or(salience, 0.0)

    def _modulate_vision_chemistry(
        self,
        client,
        color_info,
        mean_saturation: float,
        salience: float,
        changed: bool,
        objects: list,
        face_names: list[str],
    ) -> None:
        """Send neurochemical impulses based on the visual scene."""
        gamma_val = min(1.0, salience)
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
            except Exception as e:  # noqa: BLE001
                logger.debug(f"vision._modulate_vision_chemistry: {e!r}")
        if face_names:
            try:
                client.neuro_impulse(CHEM_OXYTOCIN, 0.03)  # social bonding
            except Exception as e:  # noqa: BLE001
                logger.debug(f"vision._modulate_vision_chemistry: {e!r}")


# ═══════════════════════════════════════════════════════════════════════
# Frame helpers
# ═══════════════════════════════════════════════════════════════════════


def mirror_view(frame: np.ndarray) -> np.ndarray:
    """Flip the frame across the vertical axis — the mirror view.

    Applied at presentation when the look faces in: the raw capture
    reads the way she looks *out* at the world; the mirror is the view
    someone facing her holds — upright, left-right swapped. Everything
    downstream (colour regions, object positions, two-view motion)
    then lives in that frame, so what she reports carries the facing
    view's handedness. Returns a contiguous copy — downstream OpenCV
    paths do not all accept the negative stride of a bare ``[:, ::-1]``
    view.
    """
    if frame.ndim < 2 or frame.shape[1] == 0:
        return frame
    return np.ascontiguousarray(frame[:, ::-1])


def yuyv_to_rgb(yuyv: np.ndarray) -> np.ndarray:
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
# Color naming
# ═══════════════════════════════════════════════════════════════════════


def name_color(hue: float, sat: float, val: float) -> str:
    """Full-palette colour name from hue (deg), saturation, value ∈ [0,1].

    Hue alone cannot tell orange from brown, yellow from beige, or
    red from pink — those differ in lightness, not wavelength. This
    names the colours a trichromat actually distinguishes: the
    saturated hue band plus black, white, gray, brown, beige, olive,
    and pink.
    """
    if val < 0.10:
        return "black"
    if sat < 0.14:
        return "white" if val > 0.75 else "gray"
    # Brown is dark, desaturated orange — same hue, different lightness.
    if 15 <= hue < 70 and val < 0.45 and sat < 0.75:
        return "brown"
    # Beige is the pale mirror of brown — cream, tan, khaki, skin
    # tones: warm hue, modest saturation, mid-high value.
    if 20 <= hue < 60 and sat < 0.5 and val >= 0.5:
        return "beige"
    # Olive is dark, muted yellow-green — a leaf in shadow.
    if 60 <= hue < 95 and val < 0.5:
        return "olive"
    # Pink is pale, unsaturated red/magenta.
    if sat < 0.5 and val > 0.55 and (hue < 20 or hue >= 300):
        return "pink"
    return _name_hue(hue)


def _name_hue(hue: float) -> str:
    """Map hue in degrees to a coarse colour name."""
    if hue < 15 or hue >= 345:
        return "red"
    if hue < 45:
        return "orange"
    if hue < 65:
        return "yellow"
    if hue < 150:
        return "green"
    if hue < 200:
        return "cyan"
    if hue < 260:
        return "blue"
    if hue < 300:
        return "violet"
    return "magenta"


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
    # Conditional mean of the hues in the modal bin — the bin's midpoint
    # quantizes every hue ±15°, flipping names at band edges (a 3° red
    # landing in the 0–30 bin would name "orange"). The sample mean
    # keeps the true hue. Within a 30° bin no wrap-around is possible,
    # so a linear mean is the correct circular estimator here.
    hue_center = float(hues[peak_mask].mean())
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
# Proto-object readout helpers
# ═══════════════════════════════════════════════════════════════════════


def _proto_v1_view(proto_figures: list[dict] | None):
    """Adapt gamma-bound proto-objects to the priority map's ``v1`` slot.

    ``parietal.saliency`` reads ``v1.features`` — objects with ``x``,
    ``y`` (frame pixels) and ``strength`` — and splats them into its
    orientation channel. Each bound assembly contributes one feature
    at its centroid, weighted by coherence and a saturating size term
    so a large coherent figure outweighs a fragment. Returns ``None``
    when nothing bound — the map then runs on intensity/color/motion
    alone, exactly as before.
    """
    if not proto_figures:
        return None
    feats = [
        SimpleNamespace(
            x=f["x"],
            y=f["y"],
            strength=_finite_or(f.get("coherence"), 0.0)
            * min(1.0, _finite_or(f.get("size"), 0.0) / 512.0),
        )
        for f in proto_figures
    ]
    return SimpleNamespace(features=feats)


def _figure_position(cx: float, cy: float) -> str:
    """Where a proto-object's centroid sits — the same thirds/halves
    buckets ``DetectedObject.position_description`` reports, minus the
    recognizer's identity."""
    h_pos = "left" if cx < 0.33 else ("right" if cx > 0.66 else "center")
    v_pos = "top" if cy < 0.33 else ("bottom" if cy > 0.66 else "middle")
    if h_pos == "center" and v_pos == "middle":
        return "in the center"
    if h_pos == "center":
        return f"in the {v_pos} center"
    if v_pos == "middle":
        return f"on the {h_pos}"
    return f"in the {v_pos} {h_pos}"


# ═══════════════════════════════════════════════════════════════════════
# Scene composition
# ═══════════════════════════════════════════════════════════════════════


def _build_scene(
    color_info: ColorInfo,
    objects: list[DetectedObject],
    object_colors: dict[str, str],
    face_names: list[str],
    n_unknown_faces: int,
    n_familiar_faces: int = 0,
    field=None,
    two_view: TwoViewReport | None = None,
    illum=None,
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
    # The Retinex illuminant gradient is the real estimate — the
    # bright side of the light field, not of the surfaces. The
    # region-luminance heuristic remains the fallback when the eye
    # didn't run.
    light_direction = "" if illum is None else illum.light_direction
    if not light_direction:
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
        n_familiar_faces=n_familiar_faces,
        objects=obj_entries,
        light_direction=light_direction,
        illuminant="" if illum is None else illum.illuminant_name,
        shadow_fraction=0.0 if illum is None else illum.shadow_fraction,
        shadow_direction="" if illum is None else illum.shadow_direction,
        highly_structured=False,
        color_regions=dict(color_info.regions),
        view_motion=two_view.kind if two_view else "",
        view_direction=two_view.direction if two_view else "",
        view_motion_deg=two_view.rotation_deg if two_view else 0.0,
        near_structure=two_view.nearest_region if two_view else "",
        movers=two_view.movers if two_view else 0,
        view_tracks=two_view.n_tracks if two_view else 0,
        view_inliers=two_view.n_inliers if two_view else 0,
        view_residual_px=two_view.mean_residual if two_view else 0.0,
        view_near_fraction=two_view.near_fraction if two_view else 0.0,
        view_mover_region=(
            _region_of(two_view.mover_centroid, two_view.frame_w)
            if two_view and two_view.mover_centroid and two_view.frame_w
            else ""
        ),
        view_mover_height=(
            _height_of(two_view.mover_centroid, two_view.frame_h)
            if two_view and two_view.mover_centroid and two_view.frame_h
            else ""
        ),
        view_heading_deg=two_view.heading_deg if two_view else 0.0,
        view_geometry=_geometry_dict(two_view) if two_view else {},
    )


def _geometry_dict(report: TwoViewReport) -> dict:
    """Compact serialization of the two-view camera geometry.

    Matrices round to 4 decimals — enough to reconstruct the solve's
    output for a downstream transform, small enough for metadata.
    """
    out: dict = {}
    for name in ("essential", "fundamental", "translation"):
        mat = getattr(report, name, None)
        if mat is None:
            continue
        arr = np.asarray(mat, dtype=float)
        out[name] = np.round(arr, 4).tolist()
    if report.epipole is not None:
        out["epipole"] = [round(report.epipole[0], 2), round(report.epipole[1], 2)]
    return out


def _region_of(centroid: tuple[float, float], frame_w: int) -> str:
    """Left/center/right third containing a work-frame centroid.

    ``centroid`` is ``(y, x)`` in the epipolar work frame; ``frame_w``
    is that frame's width in pixels.
    """
    _cy, cx = centroid
    third = frame_w / 3.0
    if cx < third:
        return "left"
    if cx < 2 * third:
        return "center"
    return "right"


def _height_of(centroid: tuple[float, float], frame_h: int) -> str:
    """Upper/middle/lower third containing a work-frame centroid.

    ``centroid`` is ``(y, x)`` in the epipolar work frame; ``frame_h``
    is that frame's height in pixels — the vertical counterpart of
    ``_region_of``'s horizontal thirds.
    """
    cy, _cx = centroid
    third = frame_h / 3.0
    if cy < third:
        return "upper"
    if cy < 2 * third:
        return "middle"
    return "lower"


def _learn_scene(
    network,
    color: str,
    light: str,
    salience: float,
    regions: dict[str, str] | None = None,
) -> None:
    """Add scene concepts and relations to the semantic network.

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
    if report.kind == "travel" and report.nearest_region:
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

    The visual-gain drive adds an extra acetylcholine boost — attended
    structure is the binding signal from active features.
    """
    # Acetylcholine: visual attention and cortical gain.
    # Boosted by the gain signal — the binding read of attended structure.
    ach_impulse = 0.05 + salience * 0.15 + gamma * 0.08
    client.neuro_impulse(CHEM_ACETYLCHOLINE, ach_impulse)
    # Norepinephrine: novelty / "what changed in the visual field?"
    if changed:
        client.neuro_impulse(CHEM_NOREPINEPHRINE, 0.08 + salience * 0.1)
    # Dopamine: a bright, saturated world is inherently rewarding.
    # Attended structure is also rewarding — structure feels good.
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
        logger.debug(f"vision._store_vision_event: {e!r}")


def _emotional_tag(emotion: EmotionalState | None) -> list[float] | None:
    """Build a neurochemical tag from an EmotionalState.

    Advisory only — the daemon stamps the stored tag from its own
    live chemistry on receipt. ``None`` (a look taken without an
    emotional reading) sends the all-zero "unspecified" encoding and
    still encodes: the tag modulates the trace, it is not a license
    to write it.
    """
    if emotion is None:
        return None
    tag = [0.5] * EMOTIONAL_TAG_SIZE
    # Dopamine (0), finite and uncapped
    valence = _finite_or(emotion.valence, 0.0)
    tag[0] = _finite_or(0.5 + valence * 0.3, 0.5)
    # Serotonin (1)
    tag[1] = _finite_or(0.5 + valence * 0.2, 0.5)
    # Norepinephrine (2)
    tag[2] = _finite_or(emotion.alertness, 0.5)
    # Cortisol (6)
    if emotion.label in ("stressed", "anxious", "overwhelmed"):
        tag[6] = 0.7
    elif valence < -0.2:
        tag[6] = 0.6
    else:
        tag[6] = 0.2
    # BDNF / plasticity (11)
    tag[11] = _finite_or(emotion.plasticity, 0.5)
    return tag
