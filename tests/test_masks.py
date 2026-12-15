"""Reject invalid prompts before expensive SAM inference."""

import unittest
import numpy as np

from subject_aware_l0.masks import generate_mask


class MaskPromptTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((10, 12, 3), dtype=np.uint8)

    def test_rejects_outside_or_reversed_boxes(self):
        for box in [[0,0,13,10], [3,2,1,8], [0,0,float('nan'),8]]:
            with self.subTest(box=box), self.assertRaises(ValueError):
                generate_mask(self.image, prompts={'box_xyxy':box}, predictor=object())

    def test_rejects_unaligned_point_labels(self):
        with self.assertRaises(ValueError):
            generate_mask(self.image, prompts={'box_xyxy':[0,0,12,10],
                'points_xy':[[3,4]], 'point_labels':[]}, predictor=object())

    def test_rejects_wrong_input_units(self):
        with self.assertRaises(ValueError):
            generate_mask(self.image.astype(float), prompts={'box_xyxy':[0,0,12,10]}, predictor=object())


if __name__ == '__main__':
    unittest.main()
