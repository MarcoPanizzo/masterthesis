import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vulnscan.cli import run
from vulnscan.contracts import BinaryPrediction, ExtractedMethod, SeverityPrediction


class FakeAdapter:
    def __init__(self, predictions):
        self.predictions = predictions

    def predict_batch(self, methods):
        return self.predictions


class FakeRegistry:
    def __init__(self, binary_predictions, severity_predictions=()):
        self.binary_predictions = binary_predictions
        self.severity_predictions = severity_predictions
        self.created_tasks = []

    def create(self, _name, **kwargs):
        task = kwargs["task"]
        self.created_tasks.append(task)
        predictions = (
            self.binary_predictions if task == "binary" else self.severity_predictions
        )
        return FakeAdapter(predictions)


class CliTimingTests(unittest.TestCase):
    def setUp(self):
        self.method = ExtractedMethod(
            "m1",
            "A.java",
            "java",
            "run",
            1,
            1,
            [1],
            "void run() {}",
            13,
            "A#run()",
        )

    def execute(self, registry, severity_enabled=True):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / ".vulnscan.yml"
            config.write_text(
                "languages:\n"
                "  java:\n"
                "    severity_model:\n"
                f"      enabled: {str(severity_enabled).lower()}\n",
                encoding="utf-8",
            )
            report_path = root / "report.json"
            arguments = argparse.Namespace(
                config=config,
                repo=root,
                base="a" * 40,
                head="b" * 40,
                report=report_path,
                no_notify=True,
            )
            with (
                patch("vulnscan.cli.git_diff", return_value={"A.java": {1}}),
                patch(
                    "vulnscan.cli.JavaMethodExtractor.extract",
                    return_value=([self.method], []),
                ),
            ):
                exit_code = run(arguments, registry=registry)
            return exit_code, json.loads(report_path.read_text(encoding="utf-8"))

    def test_positive_records_binary_and_severity_load_separately(self):
        binary = BinaryPrediction(
            "m1", "binary", 1.0, 0.73, 0.47, True, False, 10, 1.2
        )
        severity = SeverityPrediction(
            "m1",
            "severity",
            {"low": 0.1, "medium": 0.1, "high": 0.4, "critical": 0.4},
            1.1,
        )
        registry = FakeRegistry([binary], [severity])

        exit_code, report = self.execute(registry)

        self.assertEqual(exit_code, 0)
        self.assertEqual(registry.created_tasks, ["binary", "severity"])
        timings = report["timing_breakdown_ms"]
        self.assertIn("binary_model_load", timings)
        self.assertIn("stage1", timings)
        self.assertIn("severity_model_load", timings)
        self.assertIn("stage2", timings)
        self.assertGreaterEqual(timings["binary_model_load"], 0)
        self.assertGreaterEqual(timings["severity_model_load"], 0)

    def test_negative_does_not_record_unused_severity_stage(self):
        binary = BinaryPrediction(
            "m1", "binary", -1.0, 0.27, 0.47, False, False, 10, 1.2
        )
        registry = FakeRegistry([binary])

        exit_code, report = self.execute(registry)

        self.assertEqual(exit_code, 0)
        self.assertEqual(registry.created_tasks, ["binary"])
        timings = report["timing_breakdown_ms"]
        self.assertIn("binary_model_load", timings)
        self.assertIn("stage1", timings)
        self.assertNotIn("severity_model_load", timings)
        self.assertNotIn("stage2", timings)

    def test_binary_only_never_loads_severity_for_a_positive(self):
        binary = BinaryPrediction(
            "m1", "binary", 1.0, 0.73, 0.47, True, False, 10, 1.2
        )
        registry = FakeRegistry([binary])

        exit_code, report = self.execute(registry, severity_enabled=False)

        self.assertEqual(exit_code, 0)
        self.assertEqual(registry.created_tasks, ["binary"])
        timings = report["timing_breakdown_ms"]
        self.assertIn("binary_model_load", timings)
        self.assertNotIn("severity_model_load", timings)
        self.assertNotIn("stage2", timings)


if __name__ == "__main__":
    unittest.main()
