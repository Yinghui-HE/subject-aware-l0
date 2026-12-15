import unittest

import numpy as np

from subject_aware_l0.metrics import measure


class MetricTests(unittest.TestCase):
    def test_known_region_errors(self):
        original = np.zeros((9, 9, 3))
        mask = np.zeros((9, 9), dtype=bool)
        mask[2:7, 2:7] = True
        output = original.copy()
        output[mask] = 0.2
        report = measure(original, output, mask=mask,
                         settings={"boundary_band_px": 1, "background_exclusion_px": 1,
                                   "border_band_px": 1})
        self.assertEqual(report["subject"]["pixels"], 25)
        self.assertEqual(report["subject_interior"]["pixels"], 9)
        self.assertAlmostEqual(report["subject"]["mae"], 0.2)
        self.assertAlmostEqual(report["subject"]["rmse"], 0.2)
        self.assertEqual(report["background"]["mae"], 0)
        self.assertEqual(report["image_border"]["mae"], 0)

    def test_background_edge_reduction_and_empty_regions(self):
        x = np.arange(7) / 6
        original = np.broadcast_to(x[None, :, None], (5, 7, 3)).copy()
        output = np.full_like(original, 0.5)
        report = measure(original, output, mask=np.zeros((5, 7)), settings={})
        self.assertEqual(report["subject"]["pixels"], 0)
        self.assertIsNone(report["subject"]["rmse"])
        self.assertEqual(report["boundary"]["pixels"], 0)
        self.assertEqual(report["background_detail"]["edges"], 5 * 6 + 4 * 7)
        self.assertEqual(report["background_detail"]["gradient_reduction"], 1)
        self.assertAlmostEqual(report["background_detail"]["gradient_mean_before"],
                               (5 * 6) / 58 * np.sqrt(3) / 6)
        full_subject = measure(original, output, mask=np.ones((5, 7)), settings={})
        self.assertEqual(full_subject["background_detail"]["edges"], 0)
        self.assertIsNone(full_subject["background_detail"]["gradient_reduction"])

    def test_constant_background_has_undefined_ratio(self):
        source = np.full((4, 4, 3), 0.5)
        report = measure(source, source, mask=np.zeros((4, 4)), settings={})
        self.assertEqual(report["background_detail"]["gradient_mean_before"], 0)
        self.assertIsNone(report["background_detail"]["gradient_ratio"])

    def test_gradient_edges_do_not_cross_mask_or_wrap(self):
        source = np.zeros((1, 5, 3))
        source[:, 2] = 1
        mask = np.array([[0, 0, 1, 0, 0]])
        report = measure(source, source, mask=mask,
                         settings={"background_exclusion_px": 0})
        self.assertEqual(report["background_detail"]["edges"], 2)
        self.assertEqual(report["background_detail"]["gradient_mean_before"], 0)

    def test_unclipped_diagnostics_and_invalid_settings(self):
        source = np.zeros((4, 4, 3))
        output = source - 0.1
        report = measure(source, output, mask=np.ones((4, 4)), settings={})
        self.assertEqual(report["numerical"]["outside_unit_fraction"], 1)
        self.assertAlmostEqual(report["subject"]["mae"], 0.1)
        with self.assertRaises(ValueError):
            measure(source, source, mask=np.ones((4, 4)), settings={"typo": 1})


if __name__ == "__main__":
    unittest.main()
