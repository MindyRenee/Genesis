"""Plain-math light-cone field — no object, no autograd, no API surface.

Every quantity here is a function of its arguments. There is no class and
no hidden state: callers own the plastic/elastic buffers and pass them in.
This is the numpy counterpart to the optional PyTorch backend
(``light_cone_torch.TorchLightConeField``); where torch keeps four
``nn.Parameter`` scalars for gradient descent, these functions take the
same four numbers as plain keyword arguments. Her plasticity is explicit
state change (``observe``/``relax``), not backpropagation, so nothing here
needs a framework.

The coordinate embedding is a visualization of a causal boundary, not a
physical claim about cognition.
"""

from __future__ import annotations

import math

import numpy as np


def _as_float_array(value, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind not in "iuf":
        raise TypeError(f"{name} must use numeric dtypes")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _as_complex_values(observation, name: str = "observation") -> np.ndarray:
    arr = np.asarray(observation)
    if arr.dtype.kind not in "fc":
        raise TypeError(f"{name} must be floating-point or complex")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    return arr.astype(np.complex128).reshape(-1)


def cone_points(
    time,
    angle,
    *,
    signal_speed: float = 1.0,
    angular_speed: float = 0.0,
    phase_bias: float = 0.0,
) -> np.ndarray:
    """Map times and angles to [..., 3] points on the causal boundary.

    Positive time selects the future sheet, negative time the past sheet.
    The signed-time phase makes the sheets counter-rotate when followed
    outward from their shared apex, while preserving
    y**2 + z**2 == (signal_speed * abs(time))**2.
    """
    if not math.isfinite(signal_speed) or signal_speed <= 0:
        raise ValueError("signal_speed must be finite and positive")
    for name, value in (("angular_speed", angular_speed), ("phase_bias", phase_bias)):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    t = _as_float_array(time, "time")
    a = _as_float_array(angle, "angle")
    t, a = np.broadcast_arrays(t, a)
    phase = a - angular_speed * t + phase_bias
    radius = signal_speed * np.abs(t)
    y = radius * np.cos(phase)
    z = radius * np.sin(phase)
    return np.stack((t, y, z), axis=-1)


def encode(
    observation,
    *,
    phase_bias: float = 0.0,
    log_amplitude_gain: float = 0.0,
) -> np.ndarray:
    """Apply gain and phase to complex features.

    Real-valued feature arrays are accepted and converted to complex
    values.
    """
    if not math.isfinite(phase_bias) or not math.isfinite(log_amplitude_gain):
        raise ValueError("phase_bias and log_amplitude_gain must be finite")
    values = _as_complex_values(observation)
    gain = math.exp(log_amplitude_gain)
    phasor = complex(math.cos(phase_bias), math.sin(phase_bias))
    return (gain * phasor * values).astype(np.complex128)


def observe(
    plastic_state,
    elastic_state,
    observation,
    *,
    elastic_rate: float = 0.5,
    plastic_rate: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply temporary elastic response and compute a plastic update.

    Returns ``(new_plastic_state, elastic_response)``. Buffers grow to fit
    new observations and never silently shrink; the caller keeps ownership
    of both arrays. Newly added dimensions start at zero.
    """
    for name, rate in (("elastic_rate", elastic_rate), ("plastic_rate", plastic_rate)):
        if not math.isfinite(rate) or not 0.0 <= rate <= 1.0:
            raise ValueError(f"{name} must be finite and in [0, 1]")
    plastic = np.asarray(plastic_state, dtype=np.complex128).reshape(-1)
    elastic = np.asarray(elastic_state, dtype=np.complex128).reshape(-1)
    if plastic.size != elastic.size:
        raise ValueError("plastic_state and elastic_state must have equal size")
    values = _as_complex_values(observation)

    size = max(plastic.size, values.size)
    if size > plastic.size:
        pad = size - plastic.size
        plastic = np.concatenate((plastic, np.zeros(pad, dtype=np.complex128)))
        elastic = np.concatenate((elastic, np.zeros(pad, dtype=np.complex128)))

    padded = np.zeros_like(plastic)
    padded[: values.size] = values
    response = plastic + np.complex128(elastic_rate) * (padded - plastic)
    new_plastic = plastic + np.complex128(plastic_rate) * (padded - plastic)
    return new_plastic, response.astype(np.complex128)


def relax(
    elastic_state,
    plastic_state,
    recovery_rate: float = 0.5,
) -> np.ndarray:
    """Relax temporary state toward persistent memory without unlearning."""
    if not math.isfinite(recovery_rate) or not 0.0 <= recovery_rate <= 1.0:
        raise ValueError("recovery_rate must be finite and in [0, 1]")
    elastic = np.asarray(elastic_state, dtype=np.complex128).reshape(-1)
    plastic = np.asarray(plastic_state, dtype=np.complex128).reshape(-1)
    if elastic.size != plastic.size:
        raise ValueError("elastic_state and plastic_state must have equal size")
    return (elastic + np.complex128(recovery_rate) * (plastic - elastic)).astype(np.complex128)


def spine(distance) -> np.ndarray:
    """Return points on the vertical spine through Self, shape [..., 3]."""
    d = _as_float_array(distance, "distance")
    zero = np.zeros_like(d)
    return np.stack((zero, zero, d), axis=-1)


def time_sunburst(ray_count: int, radius: float) -> np.ndarray:
    """Return horizontal time-sunburst endpoints, shape [ray_count, 3]."""
    if isinstance(ray_count, bool) or not isinstance(ray_count, int) or ray_count < 2:
        raise ValueError("ray_count must be an integer of at least 2")
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and positive")
    angles = np.arange(ray_count, dtype=np.float64) * (2.0 * math.pi / ray_count)
    x = radius * np.cos(angles)
    y = radius * np.sin(angles)
    z = np.zeros_like(x)
    return np.stack((x, y, z), axis=-1)
