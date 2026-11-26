import json
import tempfile
import unittest
from pathlib import Path

from vulnscan.contracts import ScanReport
from vulnscan.reporting import write_report


class ReportingTests(unittest.TestCase):
    def test_report_is_valid_json_and_has_contract_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            write_report(ScanReport(summary_counts={"findings": 0}), path)
            value = json.loads(path.read_text())
        self.assertEqual(value["schema_version"], "1.0")
        self.assertEqual(value["exit_code"], 0)
        self.assertIn("partial_scan", value)


if __name__ == "__main__":
    unittest.main()

