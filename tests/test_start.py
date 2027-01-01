"""Area 07: one command checks the environment, makes models if needed and opens the app."""
import unittest

import start


class StartTests(unittest.TestCase):
    def test_trains_quick_models_only_when_there_are_none(self):
        first = start.commands(have_models=False)
        self.assertEqual(first[0][1:], ["run_all.py", "--quick"])
        self.assertEqual(first[1][1:4], ["-m", "streamlit", "run"])
        self.assertEqual(len(start.commands(have_models=True)), 1)

    def test_names_what_is_missing(self):
        self.assertEqual(start.missing(["json", "no_such_module_here"]), ["no_such_module_here"])


if __name__ == "__main__":
    unittest.main()
