"""LimbicSystem — affect regulation and felt-state machinery.

The emotional regulator owns its neurochemistry: it reads body state,
drives the affect dynamics, and injects neuromodulatory impulses.
Sentiment analysis (``limbic_system/sentiment.py``) and the feeling
reporter live in this package; the reporter is grown by the frontal
projection that feeds it.
"""

from __future__ import annotations

from limbic_system.emotional_regulator import EmotionalRegulator


class LimbicSystem:
    """The limbic region: the felt side of every state.

    Attributes:
        regulator: affect dynamics — reads the body, drives emotion.
        amygdala: conditioned-value organ — cues associated to
            unconditioned stimuli, with the low-road startle path.
    """

    def __init__(
        self,
        get_emotion,
        neuro_impulse,
        get_state,
        config,
        socket_path: str,
    ) -> None:
        self.regulator = EmotionalRegulator(
            get_emotion=get_emotion,
            neuro_impulse=neuro_impulse,
            get_state=get_state,
            config=config,
            socket_path=socket_path,
        )
        from limbic_system.amygdala import Amygdala

        self.amygdala = Amygdala()
        self.regulator.set_amygdala(self.amygdala)
