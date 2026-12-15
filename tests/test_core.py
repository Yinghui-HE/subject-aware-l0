"""Numerical checks, including a dense solver independent of the FFT update."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from subject_aware_l0.baselines import bilateral, composite, tvl1_per_channel
from subject_aware_l0.l0 import _adjoint, _gradient, smooth
from subject_aware_l0.weights import penalty_map, protection_map


def dense_smoothing(image, penalty, *, beta_init, beta_max, kappa=2):
    """Tiny-image oracle: explicitly construct D and solve normal equations."""
    height, width, channels = image.shape
    count = height * width
    dx = np.zeros((count, count))
    dy = np.zeros_like(dx)
    for y in range(height):
        for x in range(width):
            row = y * width + x
            dx[row, row] -= 1
            dx[row, y * width + (x + 1) % width] += 1
            dy[row, row] -= 1
            dy[row, ((y + 1) % height) * width + x] += 1
    source = image.reshape(count, channels)
    result = source.copy()
    weights = np.broadcast_to(penalty, (height, width)).ravel()
    beta = beta_init
    while beta < beta_max:
        horizontal, vertical = dx @ result, dy @ result
        keep = np.sum(horizontal ** 2 + vertical ** 2, axis=1) >= weights / beta
        horizontal[~keep] = 0
        vertical[~keep] = 0
        matrix = np.eye(count) + beta * (dx.T @ dx + dy.T @ dy)
        result = np.linalg.solve(matrix, source + beta * (dx.T @ horizontal + dy.T @ vertical))
        beta *= kappa
    return result.reshape(image.shape)


class L0Tests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(2831).uniform(0.2, 0.8, (3, 4, 3))

    def test_fft_matches_dense_scalar_and_spatial_solves(self):
        for penalty in (0.03, np.linspace(0, 0.04, 12).reshape(3, 4)):
            with self.subTest(penalty_shape=np.shape(penalty)):
                actual = smooth(self.image, penalty, beta_init=0.08, beta_max=128)
                expected = dense_smoothing(self.image, penalty, beta_init=0.08, beta_max=128)
                assert_allclose(actual, expected, atol=2e-12, rtol=0)

    def test_gradient_adjoint_identity(self):
        rng = np.random.default_rng(1)
        horizontal, vertical = rng.normal(size=(2, *self.image.shape))
        gx, gy = _gradient(self.image)
        assert_allclose(np.sum(gx * horizontal + gy * vertical),
                        np.sum(self.image * _adjoint(horizontal, vertical)), atol=1e-14)

    def test_constant_and_singleton_images(self):
        for shape in ((3, 4, 3), (1, 7, 3), (6, 1, 3), (1, 1, 3)):
            with self.subTest(shape=shape):
                source = np.full(shape, [0.2, 0.45, 0.7])
                assert_allclose(smooth(source, 0.02), source, atol=1e-13)
        for shape in ((1, 4, 3), (4, 1, 3)):
            source = np.random.default_rng(0).random(shape)
            assert_allclose(smooth(source, 0.02, beta_max=8),
                            dense_smoothing(source, 0.02, beta_init=0.04, beta_max=8), atol=1e-13)

    def test_zero_penalty_is_exact_non_aliasing_identity(self):
        for penalty in (0, np.zeros(self.image.shape[:2])):
            output, info = smooth(self.image, penalty, return_info=True)
            assert_array_equal(output, self.image)
            self.assertFalse(np.shares_memory(output, self.image))
            self.assertEqual(info["iterations"], 0)

    def test_scalar_equals_constant_map(self):
        assert_array_equal(smooth(self.image, 0.02),
                           smooth(self.image, np.full(self.image.shape[:2], 0.02)))

    def test_joint_rgb_threshold(self):
        source = np.array([[[0.2] * 3, [0.65] * 3]])
        # Joint squared gradient is .6075 > .5, though each channel is < .5.
        assert_allclose(smooth(source, 0.04, beta_max=0.1), source, atol=1e-15)
        single_channel = source.copy()
        single_channel[..., 1:] = 0.2
        self.assertGreater(np.max(np.abs(smooth(single_channel, 0.04, beta_max=0.1)
                                           - single_channel)), 0.01)

    def test_periodic_translation_equivariance_and_mean(self):
        weights = np.linspace(0, 0.04, 12).reshape(3, 4)
        actual = smooth(self.image, weights)
        shifted = smooth(np.roll(self.image, (1, 2), (0, 1)), np.roll(weights, (1, 2), (0, 1)))
        assert_allclose(shifted, np.roll(actual, (1, 2), (0, 1)), atol=1e-11)
        assert_allclose(actual.mean(axis=(0, 1)), self.image.mean(axis=(0, 1)), atol=1e-12)

    def test_schedule_is_recorded(self):
        _, info = smooth(self.image, 0.02, beta_max=0.3, return_info=True)
        assert_allclose(info["beta_values"], [0.04, 0.08, 0.16])
        self.assertEqual(info["iterations"], 3)
        self.assertEqual(info["boundary"], "periodic")
        self.assertGreaterEqual(info["beta_after_last"], info["beta_max"])

    def test_reject_invalid_inputs_and_schedules(self):
        for penalty in (-0.01, np.nan, np.ones((3, 1)), np.ones((3, 4, 1))):
            with self.subTest(penalty_shape=np.shape(penalty)), self.assertRaises(ValueError):
                smooth(self.image, penalty)
        for settings in ({"kappa": 1}, {"kappa": np.inf}, {"beta_max": 0},
                         {"beta_init": 1e5}, {"beta_init": 0}, {"kappa": 1.000001}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                smooth(self.image, 0.02, **settings)
        for image in (np.zeros((3, 4)), np.zeros((3, 4, 3), dtype=np.uint8),
                      self.image + 1, self.image * np.nan):
            with self.assertRaises(ValueError):
                smooth(image, 0.02)


class ProtectionAndBaselineTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((7, 7), dtype=bool)
        self.mask[3, 3] = True

    def test_hard_and_exact_soft_halo(self):
        assert_array_equal(protection_map(self.mask, mode="hard"), self.mask)
        soft = protection_map(self.mask, mode="soft", radius_px=3)
        self.assertEqual(soft[3, 3], 1)
        assert_allclose(soft[3, 4], 2 / 3, atol=1e-7)
        assert_allclose(soft[4, 4], 1 - np.sqrt(2) / 3, atol=1e-7)
        self.assertEqual(soft[3, 6], 0)
        for mask in (np.zeros((7, 7)), np.ones((7, 7))):
            assert_array_equal(protection_map(mask, mode="soft"), mask)
        assert_array_equal(protection_map(self.mask.astype(np.uint8) * 255, mode="hard"),
                           self.mask)

    def test_penalty_endpoints_and_equal_lambdas(self):
        protection = protection_map(self.mask, mode="soft", radius_px=3)
        weights = penalty_map(protection, lambda_foreground=0.001, lambda_background=0.04)
        self.assertEqual(weights[3, 3], 0.001)
        self.assertEqual(weights[0, 0], 0.04)
        assert_allclose(penalty_map(protection, lambda_foreground=0.02, lambda_background=0.02),
                        0.02, atol=1e-17)

    def test_compositing_preserves_subject_and_allows_unclipped_l0(self):
        original = np.full((7, 7, 3), 0.4)
        smoothed = np.full_like(original, 1.1)
        protection = protection_map(self.mask, mode="soft", radius_px=3)
        output = composite(original, smoothed, protection)
        assert_array_equal(output[self.mask], original[self.mask])
        assert_array_equal(output[protection == 0], smoothed[protection == 0])
        assert_allclose(output[3, 4], 0.4 * 2 / 3 + 1.1 / 3, atol=1e-7)

    def test_baseline_constants_and_quantization(self):
        original = np.full((9, 11, 3), [0.2, 0.4, 0.8])
        assert_allclose(bilateral(original, diameter=5, sigma_color=0.1, sigma_space=3),
                        original, atol=2e-7)
        assert_allclose(tvl1_per_channel(original, fidelity=1, iterations=30),
                        original, atol=1 / 255)
        noninteger = np.full_like(original, 0.501)
        output = tvl1_per_channel(noninteger, fidelity=1, iterations=30)
        assert_allclose(output * 255, np.rint(output * 255), atol=1e-12)

    def test_reject_ambiguous_masks_and_invalid_parameters(self):
        for call in (
            lambda: protection_map(self.mask.astype(float) * 0.5, mode="soft"),
            lambda: protection_map(self.mask, mode="boundary"),
            lambda: protection_map(self.mask, mode="soft", radius_px=0),
            lambda: penalty_map(np.full((2, 2), 1.1), lambda_foreground=0, lambda_background=0.04),
            lambda: bilateral(np.zeros((7, 7, 3)), diameter=4, sigma_color=0.1, sigma_space=3),
            lambda: tvl1_per_channel(np.zeros((7, 7, 3)), fidelity=1, iterations=0),
        ):
            with self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
