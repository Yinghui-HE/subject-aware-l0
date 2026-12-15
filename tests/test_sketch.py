import unittest
import numpy as np
from subject_aware_l0.sketch import pencil_sketch


class SketchTests(unittest.TestCase):
    def test_flat_image_has_no_marks(self):
        edges, sketch = pencil_sketch(np.full((40, 40, 3), 0.5))
        self.assertFalse(edges.any())
        self.assertTrue((sketch == 255).all())

    def test_step_contour_and_repeatability(self):
        image = np.zeros((48, 48, 3))
        image[:, 24:] = 1
        edges, sketch = pencil_sketch(image)
        self.assertGreater(edges.sum(), 35)
        self.assertTrue((sketch[:, :18] == 255).all())
        self.assertTrue((sketch[:, 30:] == 255).all())
        self.assertTrue((sketch < 255).any())
        np.testing.assert_array_equal(sketch, pencil_sketch(image)[1])
