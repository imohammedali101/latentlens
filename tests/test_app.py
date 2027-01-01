"""Area 07: every part of the map is complete and connected, and every page runs."""
import sys
import unittest

import torch

from src import config, eval as ev

sys.path.insert(0, str(config.ROOT / "app"))
import parts  # noqa: E402

CHECKPOINTS = config.ROOT / "artifacts" / "checkpoints"


class NameTests(unittest.TestCase):
    def test_methods_are_named_in_words(self):
        import common

        self.assertEqual(common.method_name("raw"), "Raw pixels")
        self.assertEqual(common.method_name("pca16"), "PCA, 16 numbers")
        self.assertEqual(common.method_name("vae_z2_b1"), "VAE, 2 numbers, β = 1")
        self.assertEqual(common.method_name("vae_z16"), "VAE, 16 numbers")
        self.assertEqual(common.method_name("raw uint8 (stored images)"), "Raw pixels, stored as bytes")


class SourceTests(unittest.TestCase):
    def test_shown_code_is_labelled_with_its_own_file(self):
        import common
        from src import explain, swap

        for fn, name in ((explain.nearest, "src/explain.py"), (swap.swap_losses, "src/swap.py")):
            path, line = common.location(fn)
            self.assertEqual(path, name)
            self.assertIn("def ", "".join((config.ROOT / path).read_text().splitlines()[line - 1:line + 2]))


class PartsTests(unittest.TestCase):
    def test_every_part_is_complete(self):
        for p in parts.PARTS:
            with self.subTest(p["key"]):
                for field in ("title", "one_line", "plain", "equation", "why"):
                    self.assertTrue(p[field].strip(), field)
                self.assertTrue(p["symbols"] and p["questions"] and p["code"])
                for target in p["code"]:
                    self.assertTrue(callable(target))

    def test_connections_point_to_real_parts(self):
        keys = [p["key"] for p in parts.PARTS]
        self.assertEqual(len(keys), len(set(keys)))
        for source, target in parts.EDGES:
            self.assertIn(source, keys)
            self.assertIn(target, keys)
        self.assertEqual({k for edge in parts.EDGES for k in edge}, set(keys))

    def test_neighbours_follow_the_edges(self):
        self.assertEqual(parts.sources("sample"), ["latent", "noise"])
        self.assertIn("decoder", parts.targets("sample"))

    def test_every_part_has_a_place_on_the_map(self):
        for p in parts.PARTS:
            self.assertEqual(len(p["pos"]), 2)


class SceneTests(unittest.TestCase):
    def test_journey_shows_real_layers_with_plain_captions(self):
        import scene3d
        from src.model import VAE

        stages = scene3d.journey_data(VAE(16).eval(), torch.rand(1, 1, 28, 28))
        self.assertEqual(len(stages), 9)
        for stage in stages:
            self.assertTrue(stage["title"] and stage["caption"])
            self.assertLessEqual(len(stage["planes"]), 8)
            for plane in stage["planes"]:
                self.assertEqual(len(plane), stage["w"] * stage["h"])
                self.assertTrue(all(0 <= v <= 255 for v in plane) or stage["signed"])
        self.assertEqual([s["w"] * s["h"] for s in (stages[0], stages[4])], [784, 16])

    def test_map_data_marks_the_query_and_its_five(self):
        import base64

        import scene3d

        codes = torch.randn(60, 6, generator=torch.Generator().manual_seed(0))
        data = scene3d.map_data(codes, codes[:1], torch.arange(60), torch.rand(60, 1, 28, 28),
                                torch.arange(60) % 10, ["a"] * 10)
        self.assertEqual(len(data["neighbours"]), 5)
        self.assertEqual(len(base64.b64decode(data["pictures"])), 784 * len(data["points"]))
        self.assertEqual(len(data["labels"]), len(data["points"]))

    def test_three_js_is_shipped_with_its_licence_and_served(self):
        static = config.ROOT / "app" / "static"
        for name in ("three.module.js", "three.core.js", "THREE_LICENSE.txt"):
            self.assertTrue((static / name).is_file(), name)
        self.assertIn("enableStaticServing = true", (config.ROOT / ".streamlit/config.toml").read_text())


@unittest.skipUnless(CHECKPOINTS.exists() and any(CHECKPOINTS.glob("*.pt")), "needs trained models")
class PageTests(unittest.TestCase):
    def run_page(self, page):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(config.ROOT / "app" / "main.py"), default_timeout=120)
        app.run()
        if page:
            app.switch_page(f"views/{page}.py").run()
        self.assertEqual(list(app.exception), [], page)
        return app

    def test_every_page_runs_in_both_levels(self):
        for page in ("", "upgrades", "map", "how", "play", "beta", "search", "experiments"):
            with self.subTest(page or "start"):
                app = self.run_page(page)
                app.radio(key="level").set_value("With maths").run()
                self.assertEqual(list(app.exception), [], page)

    def test_the_story_page_opens_first(self):
        app = self.run_page("")
        self.assertEqual(app.title[0].value, "Can a computer find clothes that look alike?")

    def test_equations_appear_only_when_asked_for(self):
        for page in ("how", "play", "beta", "search"):
            with self.subTest(page):
                app = self.run_page(page)
                self.assertEqual(len(app.latex), 0)
                app.radio(key="level").set_value("With maths").run()
                self.assertGreater(len(app.latex), 0)

    def test_every_required_experiment_has_a_card(self):
        app = self.run_page("experiments")
        buttons = {b.label for b in app.button}
        self.assertTrue({f"Open experiment {k}" for k in "ABCDEF"} <= buttons)
        next(b for b in app.button if b.label == "Open experiment D").click().run()
        self.assertEqual(app.session_state["experiment"], "D · Collapse")

    def test_every_part_opens(self):
        app = self.run_page("how")
        app.radio(key="level").set_value("With maths").run()
        for p in parts.PARTS:
            app.session_state["part"] = p["key"]
            app.run()
            self.assertEqual(list(app.exception), [], p["key"])

    def test_every_experiment_opens(self):
        app = self.run_page("experiments")
        for name in app.button_group[0].options:
            app.session_state["experiment"] = name
            app.run()
            self.assertEqual(list(app.exception), [], name)
            self.assertTrue(app.success, name)

    def open_upgrade(self, key):
        app = self.run_page("upgrades")
        app.session_state["upgrade"] = key
        app.run()
        self.assertEqual(list(app.exception), [], key)
        return app

    def press(self, app, label):
        next(b for b in app.button if b.label == label).click().run()
        self.assertEqual(list(app.exception), [], label)

    def test_every_upgrade_has_its_five_parts(self):
        for key in ("U1", "U2", "U3", "U4", "U5"):
            with self.subTest(key):
                headings = [h.value for h in self.open_upgrade(key).subheader]
                self.assertEqual(headings, ["What it is", "Try it", "What you should see",
                                            "How we built it", "How the VAE helps"])

    def test_clicking_a_picture_searches_for_it(self):
        app = self.open_upgrade("U1")
        before = app.session_state["image"]
        self.press(app, "Bag")
        self.assertNotEqual(app.session_state["image"], before)
        self.assertTrue(any("of 5 are Bag" in m.value for m in app.markdown))

    def test_hiding_the_middle_adds_the_after_side(self):
        app = self.open_upgrade("U2")
        count = lambda: sum("of 5 are" in m.value for m in app.markdown)
        self.assertEqual(count(), 1)
        app.toggle(key="u2_hide").set_value(True).run()
        self.assertEqual(count(), 2)

    def test_timing_and_shuffling_buttons_give_results(self):
        app = self.open_upgrade("U3")
        self.assertEqual(len(app.dataframe), 0)
        self.press(app, "Time it")
        self.assertEqual(len(app.dataframe[0].value), 3)
        app = self.open_upgrade("U4")
        self.press(app, "Shuffle codes")
        self.assertTrue(any("got worse by" in m.value for m in app.markdown))

    def test_demo_case_buttons_pick_the_recorded_images(self):
        rows = {r["case"]: r for r in ev.read_table(config.ROOT / "results/tables/07-demo/demo_cases.csv")}
        app = self.run_page("search")
        for case, label in (("ordinary", "Ordinary case"), ("failure", "Failure case")):
            next(b for b in app.button if b.label == label).click().run()
            self.assertEqual(list(app.exception), [], case)
            self.assertEqual(app.session_state["image"], rows[case]["image_number"], case)
            self.assertTrue(app.toggle[0].value, "the cases are defined on the masked query")

    def test_storage_rows_can_be_told_apart(self):
        app = self.run_page("experiments")
        app.session_state["experiment"] = "U3 · Storage and speed"
        app.run()
        table = app.dataframe[0].value
        self.assertEqual(int(table.duplicated(["method", "seed"]).sum()), 0)
        self.assertNotIn("None", table.astype(str).values.ravel().tolist())
        for column in table:
            self.assertEqual(len({type(v) for v in table[column]}), 1, column)


if __name__ == "__main__":
    unittest.main()
