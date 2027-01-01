"""Area 05: all three assigned betas, paired clean and masked queries."""
import unittest

import torch

from experiments import a_beta
from src import config, eval as ev
from src.model import VAE


class BetaTests(unittest.TestCase):
    def test_runs_cover_three_betas_and_two_seeds(self):
        cfg = config.load_config("a")
        runs = a_beta.runs(cfg)
        self.assertEqual(sorted(runs), sorted((16, b, s) for b in (0.5, 1.0, 4.0) for s in (1628, 1629)))

    def test_clean_and_masked_rows_use_same_queries(self):
        g = torch.Generator().manual_seed(0)
        split = {"x": torch.rand(20, 1, 28, 28, generator=g), "y": torch.arange(20) % 10,
                 "ids": torch.arange(20)}
        rows = ev.vae_search_rows(VAE(2).eval(), split, split, "val")
        self.assertEqual([r["condition"] for r in rows], ["clean", "masked"])
        self.assertEqual(rows[0]["query_ids"], rows[1]["query_ids"])


if __name__ == "__main__":
    unittest.main()
