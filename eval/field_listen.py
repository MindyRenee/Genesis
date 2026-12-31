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

Usage: ``python eval/field_listen.py [seconds]`` — default 4 s.
"""

from __future__ import annotations

import sys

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
    """Capture ``seconds`` of mono audio; None when no device."""
    import sounddevice as sd

    frames = int(seconds * FS)
    buf = np.zeros(frames, dtype=np.float32)
    filled = {"n": 0}
    done = {"flag": False}

    def cb(indata: np.ndarray, frames_: int, _t: object, _s: object) -> None:
        take = min(frames_, frames - filled["n"])
        if take > 0:
            buf[filled["n"] : filled["n"] + take] = indata[:take, 0]
            filled["n"] += take
        if filled["n"] >= frames:
            done["flag"] = True
            raise sd.CallbackStop

    try:
        with sd.InputStream(
            samplerate=FS,
            channels=1,
            blocksize=BLOCK,
            callback=cb,
            dtype="float32",
            device=capture_device(),
        ):
            while not done["flag"]:
                import time

                time.sleep(0.05)
    except Exception as e:  # noqa: BLE001 — absent channel, reported
        _out(f"capture failed: {e}")
        return None
    if filled["n"] < frames // 2:
        _out("capture truncated — partial buffer still analysed")
    return buf[: filled["n"]]


def main() -> None:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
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
        amp = math_sqrt(p)
        power = min(1.0, amp / _BAND_LEVEL) if _BAND_LEVEL else 0.0
        _out(f"  {i:2d} {name:10s} {f:7.1f} Hz  amp={amp:.5f}  ≈power {power:.2f}")
    _out()
    _out("(carrier sidebands spaced by the envelope rhythm — her")
    _out(" spectral centroid in Hz; partials near floor ⇒ not sounding)")


def math_sqrt(v: float) -> float:
    return float(np.sqrt(max(v, 0.0)))


if __name__ == "__main__":
    main()
