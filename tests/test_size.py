"""Area 06: index and model bytes, PCA projection sizes."""
import unittest

import torch

from experiments import b_size
from src import storage
from src.model import VAE


class StorageTests(unittest.TestCase):
    def test_index_bytes_include_dtype(self):
        self.assertEqual(storage.index_bytes(torch.zeros(10, 16)), 640)
        self.assertEqual(storage.index_bytes(torch.zeros(10, 784, dtype=torch.uint8)), 7840)

    def test_encoder_bytes_exclude_decoder(self):
        model = VAE(2)
        enc = storage.encoder_bytes(model)
        total = sum(p.numel() * p.element_size() for p in model.parameters())
        self.assertGreater(enc, 0)
        self.assertLess(enc, total)

    def test_pca_projects_to_k_and_recovers_low_rank_data(self):
        g = torch.Generator().manual_seed(0)
        x = torch.rand(100, 2, generator=g) @ torch.rand(2, 20, generator=g)
        mean, comps = b_size.fit_pca(x, 2)
        z = b_size.project(x, mean, comps)
        self.assertEqual(z.shape, (100, 2))
        torch.testing.assert_close(z @ comps + mean, x, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
