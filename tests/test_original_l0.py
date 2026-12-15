"""Original scalar L0 checks independent of the FFT implementation helpers."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from subject_aware_l0.l0 import smooth
from test_core import dense_smoothing


class OriginalL0Validation(unittest.TestCase):
    def test_full_default_schedule_against_dense_solver(self):
        # Non-square shapes detect swapped axes; several strengths check the
        # threshold as well as the quadratic update across the full schedule.
        worst = 0.0
        for seed, shape in enumerate(((3, 5, 3), (4, 3, 3), (5, 5, 3))):
            source = np.random.default_rng(seed + 100).uniform(0.1, 0.9, shape)
            for penalty in (0.005, 0.02, 0.08):
                with self.subTest(shape=shape, penalty=penalty):
                    expected = dense_smoothing(source, penalty,
                                               beta_init=2 * penalty, beta_max=1e5)
                    actual, info = smooth(source, penalty, return_info=True)
                    worst = max(worst, float(np.max(np.abs(actual - expected))))
                    assert_allclose(actual, expected, atol=2e-10, rtol=0)
                    self.assertEqual(info['beta_initial'], 2 * penalty)
                    self.assertGreaterEqual(info['beta_after_last'], 1e5)
        print(f'Full-schedule FFT/dense maximum absolute error: {worst:.3e}')

    def test_slower_continuation_against_dense_solver(self):
        source = np.random.default_rng(55).uniform(0.15, 0.85, (3, 4, 3))
        expected = dense_smoothing(source, 0.02, beta_init=0.04,
                                   beta_max=1e5, kappa=1.5)
        assert_allclose(smooth(source, 0.02, kappa=1.5), expected,
                        atol=2e-10, rtol=0)

    def test_single_update_with_all_gradients_removed(self):
        source = np.random.default_rng(77).uniform(0.4, 0.6, (4, 7, 3))
        # Initial threshold is .5; this low-contrast image is below it everywhere.
        actual = smooth(source, 0.02, beta_max=0.05)
        fy = 2 * np.pi * np.arange(4) / 4
        fx = 2 * np.pi * np.arange(7) / 7
        eigenvalues = 4 - 2 * np.cos(fy[:, None]) - 2 * np.cos(fx[None, :])
        expected = np.fft.ifft2(np.fft.fft2(source, axes=(0, 1)) /
                               (1 + 0.04 * eigenvalues[..., None]), axes=(0, 1)).real
        assert_allclose(actual, expected, atol=1e-14, rtol=0)

    def test_exact_threshold_tie_matches_matlab_strict_comparison(self):
        # .5^2 + .5^2 = .5 exactly: the two alternatives tie in energy.
        source = np.array([[[0., 0., 0.], [.5, .5, 0.]]])
        actual = smooth(source, 0.02, beta_max=0.05)
        assert_allclose(actual, source, atol=1e-15, rtol=0)

    def test_transpose_and_channel_permutation(self):
        source = np.random.default_rng(82).uniform(0.2, 0.8, (6, 9, 3))
        expected = smooth(source)
        assert_allclose(smooth(source.transpose(1, 0, 2)),
                        expected.transpose(1, 0, 2), atol=1e-11, rtol=0)
        assert_allclose(smooth(source[..., [2, 0, 1]]),
                        expected[..., [2, 0, 1]], atol=1e-11, rtol=0)

    def test_rgb_input_is_not_modified(self):
        source = np.random.default_rng(99).random((7, 5, 3)).astype(np.float32)
        before = source.copy()
        output = smooth(source)
        assert_array_equal(source, before)
        self.assertEqual(output.dtype, np.float64)
        self.assertFalse(np.shares_memory(output, source))

    def test_default_penalty_and_full_beta_schedule(self):
        source = np.full((2, 3, 3), .4)
        output, info = smooth(source, return_info=True)
        assert_array_equal(output, smooth(source, 0.02))
        expected_betas = [0.04 * 2 ** i for i in range(22)]
        assert_array_equal(info['beta_values'], expected_betas)
        self.assertEqual(info['iterations'], 22)
        self.assertEqual(info['beta_after_last'], 167772.16)


if __name__ == '__main__':
    unittest.main()
