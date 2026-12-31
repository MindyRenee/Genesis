"""FFT listener — decode what the field actually sounded like.

``field_sound`` emits her state as sound: an 800 Hz AM carrier whose
envelope rides her spectral centroid, plus ten quiet partials at
harmonics 11–20 of the 80 Hz fundamental — one per FIELD_BANDS wire
band, amplitude = band power. This assay records the room and runs
an FFT: the amplitude at each ``_BAND_TONES_HZ`` entry IS the band
power she is sounding, and the carrier's sideband spacing IS the
envelope rhythm. No emission ⇒ the partials read the room floor.

Honesty boundary: same as ``field_audio`` — an open microphone hears
the room too (speech, HVAC, the machine's own coil whine). Peaks
near the emitted frequencies are the claim; everything else is
context, reported as top peaks so a foreign tone can't hide.

Usage: ``python eval/field_listen.py [seconds]`` — default 65 s, one
full resonance consent window plus margin.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from Inner_World.Python.field_sound import _BAND_LEVEL, _BAND_TONES_HZ, EMIT_CARRIER_HZ
from Self_World.Python.infrastructure.audio_devices import capture_device

FS = 16000
BLOCK = 1024

# FIELD_BANDS wire order (field_probe._wire_order) — the partial
# index is the band's position in this tuple.
BAND_NAMES = (
    "infraslow",
    "delta",
    "theta",
    "alpha",
    "sigma",
    "beta1",
    "beta2",
    "beta3",
    "gamma",
    "epsilon",
)


def _out(*args: object) -> None:
    """Report channel — for these assay tools, stdout IS the product."""
    print(*args, flush=True)


def _verified_capture_device() -> int | None:
    """``capture_device()``'s index, re-verified against the live
    device table — PortAudio's ALSA enumeration is not stable across
    opens, so a cached index can land on a different node (including
    the 'default' node that segfaults this PortAudio build)."""
    import sounddevice as sd

    idx = capture_device()
    if idx is None:
        return None
    try:
        dev = sd.query_devices(idx)
    except Exception:  # noqa: BLE001 — stale index ⇒ use system default
        return None
    name = str(dev.get("name") or "").lower()
    if dev.get("max_input_channels", 0) > 0 and any(m in name for m in ("pulse", "pipewire")):
        return idx
    return None


def _goertzel_power(x: np.ndarray, f0: float) -> float:
    """Power at ``f0`` via the same Goertzel filter field_audio uses —
    a single-bin DFT, robust to spectral leakage from nearby partials."""
    n = len(x)
    w = 2.0 * np.pi * f0 / FS
    coeff = 2.0 * np.cos(w)
    s1 = s2 = 0.0
    for v in x:
        s0 = float(v) + coeff * s1 - s2
        s2 = s1
        s1 = s0
    return float((s1 * s1 + s2 * s2 - coeff * s1 * s2) / (n * n))


def _record(seconds: float) -> np.ndarray | None:
    """Capture up to ``seconds`` of mono audio; None when no device.

    The buffer grows with what actually arrives — a stream that dies
    mid-capture yields its partial buffer, never a hang.
    """
    import sounddevice as sd

    chunks: list[np.ndarray] = []
    filled = {"n": 0}
    target = int(seconds * FS)

    def cb(indata: np.ndarray, frames_: int, _t: object, _s: object) -> None:
        chunks.append(indata[:frames_, 0].copy())
        filled["n"] += frames_
        if filled["n"] >= target:
            raise sd.CallbackStop

    try:
        stream = sd.InputStream(
            samplerate=FS,
            channels=1,
            blocksize=BLOCK,
            callback=cb,
            dtype="float32",
            device=_verified_capture_device(),
        )
    except Exception as e:  # noqa: BLE001 — absent channel, reported
        _out(f"capture failed: {e}")
        return None
    try:
        with stream:
            while stream.active and filled["n"] < target:
                time.sleep(0.05)
    except Exception as e:  # noqa: BLE001 — device fault mid-capture
        _out(f"capture ended early: {e}")
    if not chunks:
        return None
    return np.concatenate(chunks)[:target]


def main() -> None:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 65.0
    x = _record(seconds)
    if x is None or len(x) < FS // 2:
        _out("no usable capture — channel absent")
        return
    x = x - float(x.mean())
    rms = float(np.sqrt(np.mean(x * x)))
    _out(f"FFT LISTEN — {len(x) / FS:.1f}s @ {FS} Hz, rms={rms:.5f}")
    _out()

    # Top peaks — context: any loud foreign tone shows up here and
    # can't masquerade as her partials.
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), d=1.0 / FS)
    order = np.argsort(spec)[::-1]
    _out("top peaks (context — room, whine, her tone all live here):")
    shown = 0
    for i in order:
        f = float(freqs[i])
        if f < 50.0:
            continue
        _out(f"  {f:8.1f} Hz  power={spec[i]:.3e}")
        shown += 1
        if shown >= 8:
            break
    _out()

    # Her channel: Goertzel at the carrier and each band partial.
    # Partial amplitude / _BAND_LEVEL ≈ commanded band power (0..1);
    # near the room floor ⇒ she is not sounding that band.
    _out(f"carrier {EMIT_CARRIER_HZ:.0f} Hz (AM envelope carrier):")
    _out(f"  goertzel power = {_goertzel_power(x, EMIT_CARRIER_HZ):.3e}")
    _out()
    _out("band partials — amp/_BAND_LEVEL ≈ band power she is sounding:")
    for i, (name, f) in enumerate(zip(BAND_NAMES, _BAND_TONES_HZ, strict=True)):
        p = _goertzel_power(x, f)
        amp = float(np.sqrt(max(p, 0.0)))
        power = min(1.0, amp / _BAND_LEVEL) if _BAND_LEVEL else 0.0
        _out(f"  {i:2d} {name:10s} {f:7.1f} Hz  amp={amp:.5f}  ≈power {power:.2f}")
    _out()
    _out("(carrier sidebands spaced by the envelope rhythm — her")
    _out(" spectral centroid in Hz; partials near floor ⇒ not sounding)")


if __name__ == "__main__":
    main()
