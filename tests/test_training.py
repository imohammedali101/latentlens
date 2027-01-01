"""Area 04: loss reductions, required tests, logging and timing."""
import unittest

import torch

from src import config, loss, timing, train
from src.model import VAE


def fake_data(n_train=300, n_val=70):
    g = torch.Generator().manual_seed(3)
    return {
        "train": {"x": torch.rand(n_train, 1, 28, 28, generator=g)},
        "val": {"x": torch.rand(n_val, 1, 28, 28, generator=g)},
    }


class LossTests(unittest.TestCase):
    def test_kl_exactly_zero_at_prior(self):
        kl = loss.kl_per_dim(torch.zeros(5, 16), torch.zeros(5, 16))
        self.assertEqual(kl.abs().max().item(), 0.0)

    def test_shapes_with_short_final_batch(self):
        out = loss.vae_loss(torch.zeros(3, 1, 28, 28), torch.rand(3, 1, 28, 28),
                            torch.zeros(3, 16), torch.zeros(3, 16), 1.0)
        for key in ("total", "recon", "kl"):
            self.assertEqual(out[key].shape, ())
        self.assertEqual(out["kl_dim"].shape, (16,))
        # logits 0 -> probability 0.5 -> log 2 nats per pixel, summed over pixels
        self.assertAlmostEqual(out["recon"].item(), 784 * 0.6931472, places=2)

    def test_identities(self):
        g = torch.Generator().manual_seed(0)
        logits, x = torch.randn(4, 1, 28, 28, generator=g), torch.rand(4, 1, 28, 28, generator=g)
        mu, lv = torch.randn(4, 6, generator=g), torch.randn(4, 6, generator=g)
        a = loss.vae_loss(logits, x, mu, lv, 1.0)
        torch.testing.assert_close(a["kl_dim"].sum(), a["kl"])
        torch.testing.assert_close(a["total"], a["recon"] + a["kl"])
        b = loss.vae_loss(*(t.repeat(3, *[1] * (t.ndim - 1)) for t in (logits, x, mu, lv)), 1.0)
        torch.testing.assert_close(a["total"], b["total"])


class TrainingTests(unittest.TestCase):
    cfg = dict(epochs=1, lr=1e-3, batch_size=128, eval_seed=1628)

    def test_same_seed_same_first_epoch_loss(self):
        data = fake_data()
        device = config.get_device()
        a = train.train_model(self.cfg, data, 2, 1.0, 1628, device)[1]
        b = train.train_model(self.cfg, data, 2, 1.0, 1628, device)[1]
        self.assertEqual(a[0]["train"]["total"], b[0]["train"]["total"])
        self.assertEqual(a[0]["val"]["total"], b[0]["val"]["total"])

    def test_history_logs_every_term_for_both_splits(self):
        history = train.train_model(dict(self.cfg, epochs=2), fake_data(), 16, 0.5, 1628,
                                    config.get_device())[1]
        self.assertEqual([h["epoch"] for h in history], [1, 2])
        for split in ("train", "val"):
            row = history[0][split]
            self.assertEqual(len(row["kl_dim"]), 16)
            self.assertAlmostEqual(row["total"], row["recon"] + 0.5 * row["kl"], places=3)

    def test_epoch_averages_are_weighted_by_image_count(self):
        data = fake_data(n_val=130)  # batches of 128 and 2
        model = VAE(2)
        whole = train.epoch_eval(model, data["val"]["x"], 1.0, 128, 1628)
        model.eval()
        with torch.no_grad():
            mu, lv = model.encode(data["val"]["x"])
        self.assertAlmostEqual(whole["kl"], loss.kl_per_dim(mu, lv).sum(1).mean().item(), places=4)


class TimingTests(unittest.TestCase):
    def test_warmup_is_not_timed(self):
        calls = []
        ms = timing.median_ms(calls.append, list(range(10)), warmup=3)
        self.assertEqual(calls, [0, 1, 2] + list(range(10)))
        self.assertGreaterEqual(ms, 0.0)


if __name__ == "__main__":
    unittest.main()
