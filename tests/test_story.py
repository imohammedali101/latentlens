"""Area 07: the plain-language pages quote only saved results."""
import sys
import unittest

from src import config

sys.path.insert(0, str(config.ROOT / "app"))


class FactsTests(unittest.TestCase):
    def test_facts_are_computed_from_the_tables(self):
        import story

        test = [{"method": "raw", "clean_p5": 0.8, "masked_p5": 0.6},
                {"method": "pca16", "clean_p5": 0.7, "masked_p5": 0.5},
                {"method": "vae_z16_b4", "clean_p5": 0.75, "masked_p5": 0.4}]
        costs = [{"method": "raw", "index_bytes": 800, "median_ms": 3.0, "model_bytes": 0},
                 {"method": "pca16", "index_bytes": 20, "median_ms": 0.5, "model_bytes": 5},
                 {"method": "vae_z16", "index_bytes": 20, "median_ms": 1.0, "model_bytes": 50},
                 {"method": "vae_z16", "index_bytes": 20, "median_ms": 2.0, "model_bytes": 50}]
        f = story.facts(test, costs, "vae_z16_b4")
        self.assertEqual(f["index_times_smaller"], 40)
        self.assertEqual(f["times_faster"], 2.0)
        self.assertEqual(f["vae"], {"clean": 0.75, "masked": 0.4})
        self.assertEqual(f["raw"]["masked"], 0.6)
        self.assertEqual(f["most_accurate_when_hidden"], "raw")

    def test_a_score_is_said_as_a_count_out_of_five(self):
        import story

        self.assertEqual(story.out_of_five(0.403), "2.0 of 5")
        self.assertEqual(story.out_of_five(0.818), "4.1 of 5")


if __name__ == "__main__":
    unittest.main()
