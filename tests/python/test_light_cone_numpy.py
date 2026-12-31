"""Tests for the plain-math light-cone field functions."""

import numpy as np
import pytest

from Inner_World.Python.latent_spaces import light_cone_numpy as lc


def test_cone_points_preserves_causal_boundary_and_axis_convention():
    times = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    angles = np.zeros_like(times)
    points = lc.cone_points(times, angles, signal_speed=3.0, angular_speed=0.7)

    np.testing.assert_allclose(points[:, 0], times)
    np.testing.assert_allclose(
        points[:, 1] ** 2 + points[:, 2] ** 2,
        (3.0 * np.abs(times)) ** 2,
        atol=1e-5,
    )
    np.testing.assert_allclose(points[2], np.zeros(3))


def test_cone_points_counter_rotation_has_opposite_phase_evolution():
    positive = lc.cone_points(np.array([1.0, 2.0]), np.zeros(2), angular_speed=0.5)
    negative = lc.cone_points(np.array([-1.0, -2.0]), np.zeros(2), angular_speed=0.5)

    phase_positive = np.arctan2(positive[:, 2], positive[:, 1])
    phase_negative = np.arctan2(negative[:, 2], negative[:, 1])
    assert phase_positive[1] < phase_positive[0]
    assert phase_negative[1] > phase_negative[0]


def test_elastic_response_and_plastic_memory_are_separate():
    plastic = np.zeros(1, dtype=np.complex64)
    elastic = np.zeros(1, dtype=np.complex64)
    new_plastic, response = lc.observe(
        plastic,
        elastic,
        np.array([4.0 + 2.0j]),
        elastic_rate=1.0,
        plastic_rate=0.25,
    )
    np.testing.assert_allclose(response, np.array([4.0 + 2.0j]))
    np.testing.assert_allclose(new_plastic, np.array([1.0 + 0.5j]))

    relaxed = lc.relax(response, new_plastic, recovery_rate=1.0)
    np.testing.assert_allclose(relaxed, new_plastic)


def test_buffers_expand_without_silently_shrinking():
    plastic = np.zeros(0, dtype=np.complex64)
    elastic = np.zeros(0, dtype=np.complex64)
    plastic, elastic = lc.observe(plastic, elastic, np.array([1.0, 2.0, 3.0]), plastic_rate=0.0)
    plastic, _ = lc.observe(plastic, elastic, np.array([5.0]), plastic_rate=0.0)
    assert plastic.size == 3
    np.testing.assert_allclose(plastic, np.zeros(3, dtype=np.complex64))


def test_spine_and_sunburst_use_separate_axes():
    spine = lc.spine(np.array([-2.0, 0.0, 2.0]))
    rays = lc.time_sunburst(8, 5.0)

    np.testing.assert_allclose(spine[:, 0], np.zeros(3))
    np.testing.assert_allclose(spine[:, 1], np.zeros(3))
    np.testing.assert_allclose(spine[:, 2], np.array([-2.0, 0.0, 2.0]))
    np.testing.assert_allclose(rays[:, 2], np.zeros(8))
    np.testing.assert_allclose(np.linalg.norm(rays[:, :2], axis=1), np.full(8, 5.0))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"signal_speed": 0.0},
        {"elastic_rate": -0.1},
        {"plastic_rate": 1.1},
        {"angular_speed": float("nan")},
    ],
)
def test_invalid_parameters_rejected(kwargs):
    if "signal_speed" in kwargs or "angular_speed" in kwargs:
        with pytest.raises(ValueError):
            lc.cone_points(np.array([1.0]), np.array([0.0]), **kwargs)
    else:
        with pytest.raises(ValueError):
            lc.observe(
                np.zeros(1, dtype=np.complex64),
                np.zeros(1, dtype=np.complex64),
                np.array([1.0]),
                **kwargs,
            )


def test_encode_applies_gain_and_phase():
    encoded = lc.encode(np.array([1.0, 2.0]), phase_bias=0.25, log_amplitude_gain=0.5)
    assert encoded.dtype == np.complex128
    gain = np.exp(0.5)
    expected = gain * np.exp(0.25j) * np.array([1.0 + 0.0j, 2.0 + 0.0j])
    np.testing.assert_allclose(encoded, expected.astype(np.complex128), atol=1e-6)
