"""Guard against foreground-driven selection and repeated-scene weighting."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_evaluation import closest, scene_mean


class EvaluationTests(unittest.TestCase):
    def test_matching_ignores_foreground_error(self):
        rows=[{'background_reduction':.49,'subject_mae':.9},
              {'background_reduction':.8,'subject_mae':0}]
        self.assertIs(closest(rows,.5),rows[0])

    def test_undefined_background_is_not_a_match(self):
        self.assertIsNone(closest([{'background_reduction':None}],.5))

    def test_equal_scene_weight(self):
        rows=[{'scene_id':'snow','error':1}]*3+[{'scene_id':'rock','error':0}]
        self.assertEqual(scene_mean(rows,'error'),.5)

    def test_ties_keep_grid_order(self):
        rows=[{'background_reduction':.25},{'background_reduction':.75}]
        self.assertIs(closest(rows,.5),rows[0])
