"""Face recognition for Genesis — the words side of ``recognition.rs``.

The math lives in the body: ``Self_World/Rust/occipital_lobe/
recognition.rs``, exposed to Python as ``genesis_body.FaceRecognizer``.
This module is its counterpart — the vocabulary and the explanation,
not a second implementation.

The pipeline, as the Rust computes it:

    optic frame (RGB24)
        |
        v
    YCbCr skin-locus mask  ->  per-pixel "is this skin" decision
        |
        v
    connected components   ->  candidate blobs (area/aspect filtered)
        |
        v
    16x16 YCbCr patch embed ->  L2-normalized vector per candidate
        |
        v
    cosine match           ->  named exemplar, familiar cluster, or new
        |
        v
    "I see Mindy" / "I see someone I don't recognize"

Identification is honest about its limits: a 768-d patch embedding is
a far weaker signature than the retired 128-d SFace embedding, so the
match thresholds sit higher and same-person patches across lighting
and pose will occasionally miss. That is the deliberate trade — the
metronome's clock and her person-tracking stay alive on classical CV
until a proper learned recognizer lands in the body.

The person store keeps the old registry's language so memory survives
the generational change: ``known_faces.json`` maps each name to its
exemplars, ``face_clusters.json`` holds the anonymous "face:N"
clusters — people she has seen but never named. A cluster needs two
sightings before it persists (one-shot detections are usually
posters, not people), and naming a cluster folds its history — and
any shadow clusters of the same human — into the named person.

Biological basis:
- The fusiform face area (FFA) is specialized for face recognition.
- An unnamed recurring face is still *someone*: the anonymous
  clusters let presence, aura, and dyadic signatures accrue to a
  familiar stranger before any introduction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["DetectedFace", "KnownFace"]


@dataclass
class DetectedFace:
    """A face detected in a frame, with optional identity.

    This is the vocabulary ``genesis_body.FaceRecognizer.detect_faces``
    speaks — it returns a list of dicts with these same fields, which
    callers may materialize into this shape when they need the type.
    """

    bbox: tuple[int, int, int, int]  # x, y, w, h
    name: str | None = None  # recognized name, or None if unknown
    confidence: float = 0.0  # recognition confidence (0-1)
    embedding: Any | None = None  # kept inside the body, not exposed
    # Person key for the dyadic signature: the name when recognized,
    # else the stable anonymous cluster id ("face:3"). An unnamed face
    # is still *someone* — the key lets a familiar stranger accumulate
    # a signature before any introduction.
    person_key: str | None = None
    # "named" | "familiar" (seen cluster, no name) | "new" (first sighting)
    tier: str = "new"


@dataclass
class KnownFace:
    """A stored face exemplar for a known person.

    One entry per exemplar inside ``known_faces.json``'s per-name
    list — the Rust store keeps up to 20 per name so pose and
    lighting variation accumulate.
    """

    name: str
    embedding: list[float]  # 768-d YCbCr patch embedding
    registered_at: float  # timestamp
