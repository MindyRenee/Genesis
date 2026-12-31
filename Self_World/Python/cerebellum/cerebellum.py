"""Cerebellum — the forward model: prediction-error machinery.

Cerebellar circuits contribute to predictive motor and cognitive
processing through cerebellar output pathways. This reduced forward
model forecasts perceptual context and learns from prediction errors.
Its callback requests modulation from the daemon's shared chemical
system; it does not represent cerebellar synthesis of dopamine or
norepinephrine, nor the detailed deep-nuclear/thalamocortical circuit.
"""

from __future__ import annotations

from .motor import SensorimotorLayer
from .predictive import PredictiveCodingLayer


class Cerebellum:  # noqa: V102 — wired: instantiated in mind.py, hooked into frontal_lobe + desktop tools
    """The cerebellar region: supervised error-driven learning.

    Attributes:
        predictive_coding: the forward model — predict, compare,
            correct.
        sensorimotor: the efference-copy comparator — each act's
            predicted reafference against what the frame carried,
            error signals leaving as neuro-impulses.
    """

    def __init__(self, on_neuro_impulse) -> None:
        self.predictive_coding = PredictiveCodingLayer(  # noqa: V101 — read by frontal_lobe/prefrontal.py + status.py
            on_neuro_impulse=on_neuro_impulse,
        )
        self.sensorimotor = SensorimotorLayer(
            on_neuro_impulse=on_neuro_impulse,
        )

    def calibration_report(self) -> dict[str, dict[str, float | bool]]:
        """The motor layer's per-action calibration table."""
        return self.sensorimotor.calibration_report()
