"""Area 02: split, scaling and masks. No dataset download needed."""
import unittest

import torch

from src import data, masks


class SplitTests(unittest.TestCase):
    def test_sizes_and_disjoint(self):
        train, val = data.split_indices(1628)
        self.assertEqual((len(train), len(val)), (55000, 5000))
        self.assertEqual(len(set(train.tolist()) & set(val.tolist())), 0)

    def test_same_seed_same_split_and_checksum(self):
        a, b = data.split_indices(1628), data.split_indices(1628)
        self.assertEqual(data.split_checksum(*a), data.split_checksum(*b))
        self.assertNotEqual(data.split_checksum(*a), data.split_checksum(*data.split_indices(1629)))

    def test_scaling(self):
        x = data.to_float(torch.tensor([[[0, 255]]], dtype=torch.uint8))
        self.assertEqual(x.shape, (1, 1, 1, 2))
        self.assertEqual((x.min().item(), x.max().item()), (0.0, 1.0))

    def test_test_set_needs_explicit_flag(self):
        with self.assertRaises(PermissionError):
            data.load_test({"data_root": "data"})


class MaskTests(unittest.TestCase):
    def test_centre_quarter_zeroed_and_input_unchanged(self):
        x = torch.ones(3, 1, 28, 28)
        spec = masks.load_mask_spec()
        y = masks.apply_mask(x, spec)
        self.assertEqual(x.sum().item(), 3 * 784)
        self.assertEqual(y.sum().item(), 3 * (784 - 196))
        self.assertEqual(y[0, 0, 7:21, 7:21].abs().sum().item(), 0)

    def test_identical_for_every_call(self):
        x = torch.rand(4, 1, 28, 28)
        spec = masks.load_mask_spec()
        self.assertTrue(torch.equal(masks.apply_mask(x, spec), masks.apply_mask(x, spec)))


class CoverageTests(unittest.TestCase):
    def test_share_of_non_zero_pixels_under_the_mask(self):
        x = torch.zeros(3, 1, 28, 28)
        x[0, 0, 0, :4] = 1.0          # nothing under the mask
        x[1, 0, 10, 10] = 1.0         # one pixel under it,
        x[1, 0, 0, :3] = 0.5          # three outside
        got = masks.covered_fraction(x, masks.load_mask_spec())  # image 2 is blank
        self.assertEqual(got.tolist(), [0.0, 0.25, 0.0])

    def test_low_coverage_group_is_the_lowest_quarter(self):
        from experiments import mask_check

        covered = torch.tensor([0.9, 0.1, 0.5, 0.2, 0.8, 0.7, 0.6, 0.4])
        self.assertEqual(sorted(mask_check.low_group(covered, 0.25).nonzero().flatten().tolist()), [1, 3])


if __name__ == "__main__":
    unittest.main()
