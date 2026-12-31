"""Audio device selection for capture streams.

PortAudio's ALSA ``default`` device maps to the hardware capture node,
which is exclusive on many systems (ALSA has no dmix equivalent for
capture): two simultaneous ``RawInputStream`` clients race, and the
loser gets ``paDeviceUnavailable``. The PulseAudio/PipeWire device
does software mixing, so every listener can hold its own stream.

``capture_device`` prefers a pulse/pipewire input device and falls
back to ``None`` — the system default — when none exists, preserving
the old behaviour on non-PipeWire systems.
"""

from __future__ import annotations

import functools
import logging

logger = logging.getLogger(__name__)

# Device-name substrings that indicate a software-mixed endpoint.
_MIXED_NAMES = ("pulse", "pipewire")


@functools.lru_cache(maxsize=1)
def capture_device() -> int | None:
    """PortAudio device index for shared capture, or ``None``.

    Queries ``sounddevice`` once and caches the result — the device
    list is stable for the life of the process, and every stream open
    would otherwise pay the query cost. Returns ``None`` when no
    mixed endpoint exists (caller then uses the system default) or
    when sounddevice itself is unavailable.
    """
    try:
        import sounddevice as sd

        devices = sd.query_devices()
    except Exception as e:  # noqa: BLE001 — any probe failure means "use default"
        logger.warning(f"audio device query failed: {e}")
        return None
    for index, dev in enumerate(devices):
        name = str(dev.get("name") or "").lower()
        if any(marker in name for marker in _MIXED_NAMES) and dev.get("max_input_channels", 0) > 0:
            return index
    return None


@functools.lru_cache(maxsize=1)
def playback_device() -> int | None:
    """PortAudio device index for shared playback, or ``None``.

    Same mixed-endpoint preference as :func:`capture_device`, on the
    output side: a pulse/pipewire sink mixes every writer, while the
    ALSA ``default`` playback node can be exclusive. Returns ``None``
    when no mixed endpoint exists or sounddevice is unavailable —
    the caller then uses the system default output.
    """
    try:
        import sounddevice as sd

        devices = sd.query_devices()
    except Exception as e:  # noqa: BLE001 — any probe failure means "use default"
        logger.warning(f"audio device query failed: {e}")
        return None
    for index, dev in enumerate(devices):
        name = str(dev.get("name") or "").lower()
        if any(marker in name for marker in _MIXED_NAMES) and dev.get("max_output_channels", 0) > 0:
            return index
    return None
