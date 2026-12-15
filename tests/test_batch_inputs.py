"""Protect batch bookkeeping and retain provisional mask warnings."""

import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

path = Path(__file__).resolve().parents[1] / 'scripts/run_experiments.py'
spec = importlib.util.spec_from_file_location('batch_runner', path)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class BatchInputTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        for name in ['image.png', 'mask.png', 'metadata.json']:
            (self.root / name).touch()
        self.row = {'image_id':'example_01', 'scene_id':'scene_a',
                    'image_path':'image.png', 'mask_path':'mask.png',
                    'prompt_metadata_path':'metadata.json',
                    'review_status':'needs_refinement', 'review_notes':'Hair is missing.'}

    def write_review(self, rows):
        path = self.root / 'review.csv'
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(self.row))
            writer.writeheader(); writer.writerows(rows)
        return path

    def test_retains_mask_review_warning(self):
        rows = runner.load_review(self.write_review([self.row]), self.root)
        self.assertEqual(rows[0]['review_notes'], 'Hair is missing.')
        self.assertEqual(rows[0]['review_status'], 'needs_refinement')

    def test_rejects_duplicate_ids(self):
        with self.assertRaises(ValueError):
            runner.load_review(self.write_review([self.row, self.row]), self.root)

    def test_rejects_paths_outside_project(self):
        self.row['mask_path'] = '../other_mask.png'
        with self.assertRaises(ValueError):
            runner.load_review(self.write_review([self.row]), self.root)


if __name__ == '__main__':
    unittest.main()
