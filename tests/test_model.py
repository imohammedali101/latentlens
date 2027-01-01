"""Area 03: model shapes (including a short batch) and deterministic search."""
import unittest

import torch

from src import search
from src.model import VAE


class ModelTests(unittest.TestCase):
    def test_shapes_including_short_batch(self):
        for latent in (2, 16):
            model = VAE(latent)
            for n in (128, 7, 1):
                logits, mu, logvar = model(torch.rand(n, 1, 28, 28))
                self.assertEqual(logits.shape, (n, 1, 28, 28))
                self.assertEqual(mu.shape, (n, latent))
                self.assertEqual(logvar.shape, (n, latent))

    def test_reparameterize_uses_noise_and_passes_gradient(self):
        model = VAE(2)
        mu = torch.zeros(3, 2, requires_grad=True)
        logvar = torch.full((3, 2), 2.0).log().requires_grad_()
        eps = torch.ones(3, 2)
        z = model.reparameterize(mu, logvar, eps)
        torch.testing.assert_close(z, torch.full((3, 2), 2.0 ** 0.5))
        z.sum().backward()
        self.assertTrue(torch.equal(mu.grad, torch.ones(3, 2)))


class SearchTests(unittest.TestCase):
    def test_top_five_in_distance_order(self):
        catalog = torch.arange(10.0).unsqueeze(1)
        ids = torch.arange(100, 110)
        got = search.topk(torch.tensor([[0.0], [9.0]]), catalog, ids)
        self.assertEqual(got[0].tolist(), [100, 101, 102, 103, 104])
        self.assertEqual(got[1].tolist(), [109, 108, 107, 106, 105])

    def test_ties_resolved_by_catalog_id_whatever_the_order(self):
        catalog = torch.zeros(8, 3)
        ids = torch.tensor([7, 3, 5, 0, 6, 1, 4, 2])
        got = search.topk(torch.zeros(2, 3), catalog, ids)
        self.assertEqual(got.tolist(), [[0, 1, 2, 3, 4]] * 2)

    def test_batching_does_not_change_results(self):
        g = torch.Generator().manual_seed(0)
        q, c = torch.rand(11, 4, generator=g), torch.rand(50, 4, generator=g)
        ids = torch.arange(50)
        self.assertTrue(torch.equal(search.topk(q, c, ids, batch=3), search.topk(q, c, ids, batch=100)))


if __name__ == "__main__":
    unittest.main()
