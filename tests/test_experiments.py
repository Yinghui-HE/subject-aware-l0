import unittest
from copy import deepcopy

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from subject_aware_l0.experiments import DEFAULT_SETTINGS, compare


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(2831).uniform(0.2, 0.8, (12, 14, 3))
        self.mask = np.zeros((12, 14), dtype=bool)
        self.mask[4:8, 5:9] = True
        self.settings = deepcopy(DEFAULT_SETTINGS)
        self.settings["soft_radius_px"] = 2
        self.settings["metrics"]["background_exclusion_px"] = 2
        self.settings["metrics"]["boundary_band_px"] = 1
        self.settings["metrics"]["border_band_px"] = 1
        self.settings["beta_max"] = 32
        self.settings["tvl1"]["iterations"] = 10

    def test_common_schedule_composite_endpoints_and_inputs(self):
        original = self.image.copy()
        outputs, records, protection, _ = compare(self.image, self.mask, settings=self.settings)
        self.assertEqual(len(outputs), 6)
        schedules = [records[key]["solver"]["beta_values"] for key in
                     ("global_l0", "weighted_l0_hard", "weighted_l0_soft")]
        self.assertEqual(schedules[0], schedules[1])
        self.assertEqual(schedules[0], schedules[2])
        assert_array_equal(outputs["composite_l0"][self.mask], self.image[self.mask])
        assert_array_equal(outputs["composite_l0"][protection["soft"] == 0],
                           outputs["global_l0"][protection["soft"] == 0])
        assert_array_equal(self.image, original)

    def test_equal_penalties_reduce_both_weighted_methods_to_global(self):
        self.settings["lambda_foreground"] = self.settings["lambda_background"]
        outputs, _, _, _ = compare(self.image, self.mask, settings=self.settings)
        for name in ("weighted_l0_hard", "weighted_l0_soft"):
            assert_allclose(outputs[name], outputs["global_l0"], atol=1e-13)

    def test_extra_controls_preserve_subject_and_share_background_measurements(self):
        outputs, records, _, _ = compare(self.image, self.mask, settings=self.settings, extra_controls=True)
        self.assertEqual(len(outputs), 8)
        for name, background in (("composite_bilateral", "bilateral"),
                                 ("composite_tvl1", "tvl1_per_channel")):
            assert_array_equal(outputs[name][self.mask], self.image[self.mask])
            self.assertEqual(records[name]["metrics"]["background_detail"],
                             records[background]["metrics"]["background_detail"])

    def test_reject_invalid_regions_and_halo_measurement(self):
        for mask in (np.zeros_like(self.mask), np.ones_like(self.mask)):
            with self.assertRaises(ValueError):
                compare(self.image, mask, settings=self.settings)
        self.settings["metrics"]["background_exclusion_px"] = 1
        with self.assertRaises(ValueError):
            compare(self.image, self.mask, settings=self.settings)


if __name__ == "__main__":
    unittest.main()
