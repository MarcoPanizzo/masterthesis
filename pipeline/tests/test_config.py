import tempfile
import unittest
from pathlib import Path

from vulnscan.config import load_config


class ConfigTests(unittest.TestCase):
    def test_defaults_and_user_override_are_merged(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".vulnscan.yml"
            path.write_text("languages:\n  java:\n    binary_model:\n      threshold: 0.7\n", encoding="utf-8")
            config = load_config(path)
        self.assertEqual(config["languages"]["java"]["binary_model"]["threshold"], 0.7)
        self.assertEqual(config["limits"]["batch_size"], 8)

    def test_invalid_action_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".vulnscan.yml"
            path.write_text("policy:\n  binary_only_action: explode\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "binary_only_action"):
                load_config(path)


if __name__ == "__main__":
    unittest.main()

