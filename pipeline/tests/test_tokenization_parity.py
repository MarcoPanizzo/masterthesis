"""Production/training tokenization parity using a real checkpoint."""
import os
import unittest
from pathlib import Path

from vulnscan.adapters import encode_head_tail, prepare_batch


@unittest.skipUnless(os.getenv("VULNSCAN_TEST_CHECKPOINT"), "set VULNSCAN_TEST_CHECKPOINT for model parity test")
class TokenizationParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vulnscan.adapters import _load_training_module

        common = _load_training_module()
        checkpoint = Path(os.environ["VULNSCAN_TEST_CHECKPOINT"])
        cls.tokenizer = common.load_tokenizer(checkpoint)
        cls.training_collator = common.HeadTailCollator(cls.tokenizer)
        cls.source_codes = [
            "public int add(int left, int right) { return left + right; }",
            "public void nearLimit() {\n"
            + "\n".join(f"int value{i} = {i};" for i in range(70))
            + "\n}",
            "public void overLimit() {\n"
            + "\n".join(f"String value{i} = \"token{i}\";" for i in range(300))
            + "\n}",
        ]

    def test_production_ids_match_training_collator(self):
        observed_counts = []
        observed_truncation = []
        for source_code in self.source_codes:
            expected_ids = self.training_collator.encode(source_code)
            actual_ids, token_count, truncated = encode_head_tail(
                self.tokenizer, source_code
            )
            self.assertEqual(actual_ids, expected_ids)
            self.assertEqual(truncated, token_count > 512)
            self.assertEqual(len(actual_ids), min(token_count, 512))
            observed_counts.append(token_count)
            observed_truncation.append(truncated)

        self.assertLess(observed_counts[0], observed_counts[1])
        self.assertLessEqual(observed_counts[1], 512)
        self.assertGreater(observed_counts[2], 512)
        self.assertEqual(observed_truncation, [False, False, True])

    def test_dynamic_padding_matches_training_path(self):
        expected = self.tokenizer.pad(
            [
                {"input_ids": self.training_collator.encode(source_code)}
                for source_code in self.source_codes
            ],
            padding=True,
            return_tensors="pt",
        )
        actual, counts, truncated = prepare_batch(
            self.tokenizer, self.source_codes
        )

        self.assertTrue(actual["input_ids"].equal(expected["input_ids"]))
        self.assertTrue(actual["attention_mask"].equal(expected["attention_mask"]))
        self.assertEqual(truncated, [count > 512 for count in counts])


if __name__ == "__main__":
    unittest.main()
