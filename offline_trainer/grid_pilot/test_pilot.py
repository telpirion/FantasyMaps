"""Run with python -m unittest discover -s offline_trainer/grid_pilot."""
import csv
import unittest

import numpy as np
from PIL import Image

from compare import hit
from crops import HERE, boxes, maps, tile


class PilotTests(unittest.TestCase):
    def test_partition(self):
        train = list(maps("train"))
        held = list(maps("held"))
        self.assertEqual((len(train), len(held)), (87, 20))
        self.assertEqual(len({blob for blob, _, _ in train + held}), 107)
        for _, cols, rows in train + held:
            self.assertGreater(min(cols, rows), 0)
        # Portrait raster whose filename gives rows first.
        self.assertEqual(dict((k, (c, r)) for k, c, r in train)[
            "9481b9362821972719d2d5ea963796923a886522"
        ], (25, 80))

    def test_boxes_exclude_partial_cells(self):
        labels = boxes(([0.1, 0.4, 0.7], [0.25, 0.75]))
        np.testing.assert_allclose(labels, [[0.25, 0.5, 0.3, 0.5], [0.55, 0.5, 0.3, 0.5]])
        self.assertEqual(boxes(([0.5], [0.1, 0.7])).shape, (0, 4))

    def test_crops_are_repeatable_and_in_bounds(self):
        data = [(Image.new("RGB", (1031, 763)), 1031 / 27, 763 / 20)]
        for index in range(16):
            image, edges = tile(data, index)
            self.assertEqual(image.shape, (256, 256, 3))
            targets = boxes(edges)
            np.testing.assert_array_equal(targets, boxes(tile(data, index)[1]))
            center, size = targets[:, :2], targets[:, 2:]
            self.assertGreater(len(size), 0)
            self.assertTrue((size > 0).all())
            self.assertTrue((center - size / 2 >= -1e-6).all())
            self.assertTrue((center + size / 2 <= 1 + 1e-6).all())

    def test_both_axes_must_match(self):
        self.assertTrue(hit(70, 69, 71))
        self.assertFalse(hit(70, 70, 71.01))
        self.assertFalse(hit(None, 70, 70))

    def test_results_cover_only_held_maps(self):
        with (HERE / "results.csv").open() as stream:
            results = list(csv.DictReader(stream))
        self.assertEqual([r["blob"] for r in results], [b for b, _, _ in maps("held")])
        for row in results:
            for method in ("stock", "tuned"):
                step = float(row[method]) if row[method] else None
                self.assertEqual(
                    hit(step, float(row["dx"]), float(row["dy"])),
                    bool(int(row[method + "_hit"])),
                )


if __name__ == "__main__":
    unittest.main()
