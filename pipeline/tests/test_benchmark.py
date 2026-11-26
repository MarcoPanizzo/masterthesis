import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


PIPELINE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("vulnscan_benchmark", PIPELINE / "benchmark.py")
benchmark = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(benchmark)


def benchmark_args(root: Path, scanner: Path | None = None) -> argparse.Namespace:
    binary = root / "binary"
    severity = root / "severity"
    binary.mkdir(exist_ok=True)
    severity.mkdir(exist_ok=True)
    return argparse.Namespace(
        dataset=root / "dataset.csv",
        binary_checkpoint=binary,
        severity_checkpoint=severity,
        output_dir=root / "output",
        schema=PIPELINE / "vulnscan-report.schema.json",
        vulnscan=scanner or root / "vulnscan",
        time_command=Path("/usr/bin/time"),
        samples=2,
        seed=benchmark.DEFAULT_SEED,
        selection_only=False,
        summarize_only=False,
    )


def valid_report(severity_enabled: bool = False) -> dict:
    return {
        "schema_version": "1.0",
        "run_metadata": {
            "config": {
                "languages": {
                    "java": {"severity_model": {"enabled": severity_enabled}}
                }
            }
        },
        "summary_counts": {
            "methods_scanned": 1,
            "findings": 0,
            "observe": 0,
            "notify": 0,
            "block": 0,
        },
        "timing_breakdown_ms": {
            "diff": 1.0,
            "extraction": 2.0,
            "binary_model_load": 3.0,
            "stage1": 4.0,
            "total": 10.0,
        },
        "findings": [],
        "errors": [],
        "partial_scan": False,
        "exit_code": 0,
    }


class BenchmarkSelectionTests(unittest.TestCase):
    def test_selection_is_deterministic_balanced_and_interleaved(self):
        rows = []
        for label in (0, 1):
            for index in range(4):
                row_index = label * 10 + index
                rows.append(
                    {
                        "row_index": row_index,
                        "commit_id": f"commit-{row_index}",
                        "ground_truth": label,
                        "code": f"public void method{row_index}() {{ int value = {index}; }}",
                    }
                )

        first, first_manifest = benchmark.select_samples(rows, 4, 123)
        second, second_manifest = benchmark.select_samples(rows, 4, 123)

        self.assertEqual(
            [row["row_index"] for row in first],
            [row["row_index"] for row in second],
        )
        self.assertEqual([row["ground_truth"] for row in first], [0, 1, 0, 1])
        self.assertEqual(first_manifest, second_manifest)
        self.assertTrue(all(row["status"] == "accepted" for row in first_manifest))

    def test_odd_sample_count_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = benchmark_args(root)
            args.samples = 3
            args.dataset.write_text("code,commit_id,is_vul\n", encoding="utf-8")
            args.selection_only = True

            with self.assertRaisesRegex(ValueError, "even integer"):
                benchmark.validate_arguments(args)


class BenchmarkRepositoryTests(unittest.TestCase):
    def test_two_commit_repository_contains_only_the_added_method_diff(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = {
                "row_index": 7,
                "source": benchmark.wrap_method(7, "public void run() {}"),
            }

            repo, base, head = benchmark.create_sample_repository(root, sample)
            patch = benchmark.run_git(repo, "diff", base, head, "--")

            self.assertNotEqual(base, head)
            self.assertIn("public void run() {}", patch)
            self.assertEqual(benchmark.run_git(repo, "rev-list", "--count", "HEAD"), "2")

    def test_modes_only_differ_in_severity_enablement(self):
        with tempfile.TemporaryDirectory() as directory:
            args = benchmark_args(Path(directory))
            binary = benchmark.mode_config(args, "binary_only")
            coarse = benchmark.mode_config(args, "binary_coarse")

        self.assertFalse(binary["languages"]["java"]["severity_model"]["enabled"])
        self.assertTrue(coarse["languages"]["java"]["severity_model"]["enabled"])
        self.assertEqual(binary["policy"]["binary_only_action"], "notify")
        self.assertEqual(coarse["policy"]["severity_actions"]["low_medium"], "observe")


class BenchmarkReportTests(unittest.TestCase):
    def setUp(self):
        self.schema = json.loads(
            (PIPELINE / "vulnscan-report.schema.json").read_text(encoding="utf-8")
        )

    def test_valid_report_has_no_validation_errors(self):
        self.assertEqual(benchmark.validate_report(valid_report(), self.schema, 0), [])

    def test_missing_timings_and_wrong_method_count_are_reported(self):
        report = valid_report()
        report["summary_counts"]["methods_scanned"] = 0
        del report["timing_breakdown_ms"]["stage1"]

        errors = benchmark.validate_report(report, self.schema, 0)

        self.assertIn("expected exactly one scanned method", errors)
        self.assertIn("missing required timing: stage1", errors)

    def test_peak_rss_parser_uses_numeric_line_after_nonzero_exit_message(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rss.txt"
            path.write_text(
                "Command exited with non-zero status 1\n123456\n", encoding="utf-8"
            )

            self.assertEqual(benchmark.parse_peak_rss(path), 123456)

    def test_summary_reports_mode_statistics_alerts_and_paired_deltas(self):
        binary = {
            "sample_index": 0,
            "ground_truth": 1,
            "mode": "binary_only",
            "valid": True,
            "methods_scanned": 1,
            "findings": 1,
            "observe": 0,
            "notify": 1,
            "block": 0,
            "scanner_total_ms": 100.0,
            "process_wall_ms": 120.0,
            "peak_rss_kb": 1024,
        }
        coarse = {
            **binary,
            "mode": "binary_coarse",
            "observe": 1,
            "notify": 0,
            "scanner_total_ms": 130.0,
            "process_wall_ms": 160.0,
            "peak_rss_kb": 2048,
            "severity_model_load_ms": 10.0,
            "stage2_ms": 20.0,
        }

        summary, rows = benchmark.build_summary([binary, coarse], {"seed": 1})

        self.assertEqual(summary["validation"]["invalid_runs"], 0)
        self.assertEqual(summary["modes"]["binary_only"]["alerts"]["notify"], 1)
        self.assertEqual(summary["modes"]["binary_coarse"]["alerts"]["observe"], 1)
        self.assertEqual(
            summary["paired_deltas"]["scanner_total_ms"]["median"], 30.0
        )
        self.assertEqual(
            summary["stage2_triggered_paired_deltas"]["peak_rss_mib"]["median"],
            1.0,
        )
        self.assertEqual(
            summary["stage2_triggered_paired_deltas"]["paired_samples"], 1
        )
        self.assertEqual(summary["modes"]["binary_coarse"]["stage2_runs"], 1)
        self.assertTrue(any(row["section"] == "paired_delta" for row in rows))

    def test_percentile_uses_documented_linear_interpolation(self):
        self.assertAlmostEqual(benchmark.percentile([1, 2, 3, 4], 0.95), 3.85)


@unittest.skipUnless(Path("/usr/bin/time").is_file(), "GNU time is required")
class BenchmarkExecutionTests(unittest.TestCase):
    def setUp(self):
        self.schema = json.loads(
            (PIPELINE / "vulnscan-report.schema.json").read_text(encoding="utf-8")
        )

    def test_execute_run_captures_valid_report_and_peak_rss(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scanner = root / "fake-vulnscan"
            report_literal = repr(valid_report())
            scanner.write_text(
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                "path = sys.argv[sys.argv.index('--report') + 1]\n"
                f"report = {report_literal}\n"
                "with open(path, 'w', encoding='utf-8') as stream:\n"
                "    json.dump(report, stream)\n",
                encoding="utf-8",
            )
            scanner.chmod(0o755)
            args = benchmark_args(root, scanner)
            workspace = root / "workspace"
            reports = root / "reports"
            workspace.mkdir()
            reports.mkdir()
            sample = {"row_index": 1, "commit_id": "abc", "ground_truth": 0}

            run = benchmark.execute_run(
                args,
                workspace,
                reports,
                0,
                sample,
                root,
                "a" * 40,
                "b" * 40,
                "binary_only",
                1,
                self.schema,
            )

            self.assertTrue(run["valid"])
            self.assertEqual(run["methods_scanned"], 1)
            self.assertIsInstance(run["peak_rss_kb"], int)
            self.assertGreaterEqual(run["peak_rss_kb"], 0)

    def test_execute_run_preserves_missing_report_as_invalid_record(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = benchmark_args(root, Path("/bin/false"))
            workspace = root / "workspace"
            reports = root / "reports"
            workspace.mkdir()
            reports.mkdir()
            sample = {"row_index": 1, "commit_id": "abc", "ground_truth": 0}

            run = benchmark.execute_run(
                args,
                workspace,
                reports,
                0,
                sample,
                root,
                "a" * 40,
                "b" * 40,
                "binary_only",
                1,
                self.schema,
            )

            self.assertFalse(run["valid"])
            self.assertIn("scanner did not create a report", run["validation_errors"])
            self.assertEqual(run["process_exit_code"], 1)
            self.assertIsInstance(run["peak_rss_kb"], int)


if __name__ == "__main__":
    unittest.main()
