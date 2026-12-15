"""Check prompt coordinates across repeated full-frame and crop refinement."""

import importlib.util
from pathlib import Path
import unittest
import numpy as np

path=Path(__file__).resolve().parents[1]/'scripts/refine_masks.py'
spec=importlib.util.spec_from_file_location('refinement',path)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class RefinementCoordinateTests(unittest.TestCase):
    def test_full_frame_prompts_scale_by_axis(self):
        data={'prompts':{'box_xyxy':[2,3,8,9], 'points_xy':[[1,2]], 'point_labels':[1]}}
        box,points,labels=module.source_prompts(data,np.array([2,3]))
        np.testing.assert_array_equal(box,[4,9,16,27])
        np.testing.assert_array_equal(points,[[2,6]])
        self.assertEqual(labels,[1])

    def test_crop_prompts_restore_origin_without_rescaling(self):
        data={'roi_source_xyxy':[100,200,300,500],
              'prompts_in_crop_pixels':{'box_xyxy':[2,3,8,9], 'points_xy':[[1,2]], 'point_labels':[0]}}
        box,points,labels=module.source_prompts(data,np.array([2,3]))
        np.testing.assert_array_equal(box,[102,203,108,209])
        np.testing.assert_array_equal(points,[[101,202]])
        self.assertEqual(labels,[0])


if __name__=='__main__':unittest.main()
