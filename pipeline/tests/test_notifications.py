import unittest

from vulnscan.contracts import ClassifiedFinding, ScanReport
from vulnscan.notifications import MARKER, render_markdown


class NotificationTests(unittest.TestCase):
    def test_report_contains_marker_and_location(self):
        finding = ClassifiedFinding("a" * 64,
            {"file_path": "A.java", "start_line": 7, "method_name": "run"},
            {"probability": .8}, None, None, None, None, "notify")
        report = ScanReport(summary_counts={"methods_scanned": 1, "findings": 1}, findings=[finding])
        body = render_markdown(report)
        self.assertIn(MARKER, body)
        self.assertIn("A.java:7", body)


if __name__ == "__main__":
    unittest.main()

