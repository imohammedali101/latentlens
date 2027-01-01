"""Area 09: scoring and the raw-pixel baseline."""
import unittest

import torch

from src import metrics, pixel_search


class MetricTests(unittest.TestCase):
    def test_four_of_five_scores_point_eight(self):
        retrieved = torch.tensor([[9, 9, 9, 9, 2]])
        self.assertAlmostEqual(metrics.precision_at_k(retrieved, torch.tensor([9])).item(), 0.8)

    def test_per_class_and_overall(self):
        p = torch.tensor([1.0, 0.0, 0.5])
        out = metrics.summarize(p, torch.tensor([0, 0, 1]))
        self.assertAlmostEqual(out["overall"], 0.5)
        self.assertAlmostEqual(out["per_class"][0], 0.5)
        self.assertAlmostEqual(out["per_class"][1], 0.5)
        self.assertIsNone(out["per_class"][2])


class PixelTests(unittest.TestCase):
    def test_features_are_flattened_pixels(self):
        x = torch.rand(3, 1, 28, 28)
        f = pixel_search.features(x)
        self.assertEqual(f.shape, (3, 784))
        self.assertTrue(torch.equal(f[1], x[1].reshape(-1)))


if __name__ == "__main__":
    unittest.main()
