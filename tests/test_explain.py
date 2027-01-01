"""Area 07: the numbers the app shows must agree with the training code."""
import subprocess
import sys
import unittest

import torch

from src import config, explain, loss, search
from src.model import VAE


class ActivationTests(unittest.TestCase):
    def test_every_layer_of_one_pass_is_recorded(self):
        torch.manual_seed(0)
        model, x = VAE(4).eval(), torch.rand(1, 1, 28, 28)
        layers = explain.activations(model, x)
        self.assertEqual([(k, tuple(v.shape)) for k, v in layers.items()], [
            ("input", (1, 28, 28)), ("conv1", (32, 14, 14)), ("conv2", (64, 7, 7)), ("summary", (1, 16, 16)),
            ("code", (1, 2, 2)), ("expand", (1, 16, 16)), ("unpack", (64, 7, 7)), ("deconv", (32, 14, 14)),
            ("output", (1, 28, 28))])
        with torch.no_grad():
            mu, _ = model.encode(x)
            drawn = torch.sigmoid(model.decode(mu))[0]
        torch.testing.assert_close(layers["code"].flatten(), mu[0])
        torch.testing.assert_close(layers["output"], drawn)


class CodeMapTests(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(0)
        self.codes = torch.zeros(400, 8)
        self.codes[:, :3] = torch.randn(400, 3, generator=gen) * torch.tensor([5.0, 3.0, 2.0])
        self.ids = torch.arange(400) + 1000
        self.query = self.codes[7:8] + 0.01

    def test_neighbours_come_from_the_full_codes_even_if_not_sampled(self):
        m = explain.code_map(self.codes, self.query, self.ids, sample=50, seed=1)
        true_rows = explain.nearest(self.query, self.codes, self.ids)[0].tolist()
        self.assertEqual([m["rows"][i] for i in m["neighbours"]], true_rows)
        self.assertEqual(len(m["rows"]), len(set(m["rows"])))
        self.assertLessEqual(len(m["rows"]), 55)
        self.assertEqual(len(m["points"]), len(m["rows"]))

    def test_three_directions_keep_distances_when_the_codes_have_only_three(self):
        m = explain.code_map(self.codes, self.query, self.ids, sample=50, seed=1)
        self.assertAlmostEqual(m["kept"], 1.0, places=5)
        a, b = m["rows"][0], m["rows"][1]
        self.assertAlmostEqual(float((m["points"][0] - m["points"][1]).norm()),
                               float((self.codes[a] - self.codes[b]).norm()), places=3)


class TraceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = VAE(4).eval()
        self.x = torch.rand(1, 1, 28, 28)
        self.eps = torch.tensor([0.5, -1.0, 0.0, 2.0])
        self.t = explain.trace(self.model, self.x, self.eps)

    def test_sample_is_mean_plus_spread_times_noise(self):
        torch.testing.assert_close(self.t["sigma"], torch.exp(0.5 * self.t["logvar"]))
        torch.testing.assert_close(self.t["z"], self.t["mu"] + self.t["sigma"] * self.eps)

    def test_pixel_map_adds_up_to_reconstruction_term(self):
        self.assertEqual(self.t["pixel_loss"].shape, (28, 28))
        self.assertAlmostEqual(self.t["pixel_loss"].sum().item(), self.t["R"], places=2)
        expected = loss.reconstruction_per_image(self.model.decode(self.t["z"][None]), self.x).item()
        self.assertAlmostEqual(self.t["R"], expected, places=3)

    def test_kl_per_dimension_adds_up(self):
        self.assertAlmostEqual(self.t["kl_dim"].sum().item(), self.t["K"], places=5)

    def test_output_is_a_probability_image(self):
        self.assertEqual(self.t["recon"].shape, (28, 28))
        self.assertTrue(0 <= self.t["recon"].min() and self.t["recon"].max() <= 1)


class NearestTests(unittest.TestCase):
    def test_five_nearest_with_distances_and_ties_by_id(self):
        catalog = torch.zeros(7, 2)
        catalog[6] = torch.tensor([3.0, 4.0])
        ids = torch.arange(10, 17)
        rows, distances = explain.nearest(torch.tensor([[3.0, 4.0]]), catalog, ids)
        self.assertEqual(rows.tolist(), [6, 0, 1, 2, 3])
        self.assertEqual(distances.tolist(), [0.0, 5.0, 5.0, 5.0, 5.0])
        self.assertEqual(ids[rows].tolist(), search.topk(torch.tensor([[3.0, 4.0]]), catalog, ids)[0].tolist())

    def test_features_without_a_model_are_pixels(self):
        x = torch.rand(2, 1, 28, 28)
        self.assertEqual(explain.features(None, x).shape, (2, 784))
        self.assertEqual(explain.features(VAE(3), x).shape, (2, 3))


class NoTkinterTests(unittest.TestCase):
    def test_plotting_never_loads_tkinter(self):
        code = ("import sys, matplotlib; from src import eval, explain; import experiments.f_seeds; "
                "assert 'tkinter' not in sys.modules, 'tkinter loaded'; "
                "assert matplotlib.get_backend().lower() == 'agg', matplotlib.get_backend()")
        done = subprocess.run([sys.executable, "-c", code], cwd=config.ROOT, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr[-600:])


if __name__ == "__main__":
    unittest.main()
