import unittest

from vulnscan.contracts import BinaryPrediction, ExtractedMethod, SeverityPrediction
from vulnscan.engine import aggregate_severity, classify_findings, exit_code_for


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.method = ExtractedMethod("m1", "A.java", "java", "run", 3, 8, [5], "void run(){}", 12)
        self.binary = BinaryPrediction("m1", "binary", 1.0, 0.73, 0.47, True, False, 10, 1.2)

    def test_coarse_mode_sums_probability_mass(self):
        prediction = SeverityPrediction("m1", "severity", {"low": .0, "medium": .35, "high": .35, "critical": .30}, 1)
        tier, confidence = aggregate_severity(prediction, "coarse")
        self.assertEqual(tier, "high_critical")
        self.assertAlmostEqual(confidence, .65)

    def test_block_takes_exit_precedence(self):
        severity = SeverityPrediction("m1", "severity", {"low": .1, "medium": .1, "high": .4, "critical": .4}, 1)
        findings = classify_findings([self.method], [self.binary], [severity], "coarse", {
            "binary_only_action": "notify",
            "severity_actions": {"low_medium": "observe", "high_critical": "block"},
        })
        self.assertEqual(findings[0].resolved_action, "block")
        self.assertEqual(exit_code_for(findings), 1)

    def test_ignore_removes_finding(self):
        findings = classify_findings([self.method], [self.binary], [], None, {
            "binary_only_action": "ignore", "severity_actions": {}})
        self.assertEqual(findings, [])

    def test_overloads_have_distinct_fingerprints_that_ignore_line_numbers(self):
        string_method = ExtractedMethod(
            "m1", "A.java", "java", "run", 3, 8, [5], "void run(String x){}", 20,
            "A#run(String)",
        )
        bytes_method = ExtractedMethod(
            "m2", "A.java", "java", "run", 10, 15, [12], "void run(byte[] x){}", 20,
            "A#run(byte[])",
        )
        moved_string_method = ExtractedMethod(
            "m3", "A.java", "java", "run", 30, 35, [32], "void run(String x){}", 20,
            "A#run(String)",
        )
        predictions = [
            BinaryPrediction(method.method_id, "binary", 1.0, 0.73, 0.47, True, False, 10, 1.2)
            for method in (string_method, bytes_method, moved_string_method)
        ]
        findings = classify_findings(
            [string_method, bytes_method, moved_string_method], predictions, [], None,
            {"binary_only_action": "notify", "severity_actions": {}},
        )

        self.assertNotEqual(findings[0].fingerprint, findings[1].fingerprint)
        self.assertEqual(findings[0].fingerprint, findings[2].fingerprint)


if __name__ == "__main__":
    unittest.main()
