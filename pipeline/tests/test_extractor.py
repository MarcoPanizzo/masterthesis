import tempfile
import unittest
from pathlib import Path

from vulnscan.extractor import JavaMethodExtractor


class JavaMethodExtractorTests(unittest.TestCase):
    def setUp(self):
        self.extractor = JavaMethodExtractor()
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.repo = Path(self.temporary_directory.name)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def write_java(self, source: str, name: str = "Example.java") -> Path:
        path = self.repo / name
        path.write_text(source, encoding="utf-8")
        return path

    def test_extracts_complete_standard_method_containing_changed_line(self):
        self.write_java(
            """public class Example {
    public int add(int left, int right) {
        int result = left + right;
        return result;
    }
}
"""
        )

        methods, warnings = self.extractor.extract(
            self.repo, {"Example.java": {3}}
        )

        self.assertEqual(warnings, [])
        self.assertEqual(len(methods), 1)
        method = methods[0]
        self.assertEqual(method.method_name, "add")
        self.assertEqual((method.start_line, method.end_line), (2, 5))
        self.assertEqual(method.changed_lines, [3])
        self.assertEqual(method.method_signature, "Example#add(int,int)")
        self.assertIn("public int add(int left, int right)", method.source_code)
        self.assertIn("return result;", method.source_code)

    def test_extracts_constructor(self):
        self.write_java(
            """public class Example {
    private final String value;

    public Example(String value) {
        this.value = value;
    }
}
"""
        )

        methods, warnings = self.extractor.extract(
            self.repo, {"Example.java": {5}}
        )

        self.assertEqual(warnings, [])
        self.assertEqual(len(methods), 1)
        method = methods[0]
        self.assertEqual(method.method_name, "Example")
        self.assertEqual((method.start_line, method.end_line), (4, 6))
        self.assertEqual(method.changed_lines, [5])
        self.assertEqual(method.method_signature, "Example#Example(String)")
        self.assertIn("public Example(String value)", method.source_code)

    def test_skips_method_that_does_not_overlap_changed_lines(self):
        self.write_java(
            """public class Example {
    public void unchanged() {
        System.out.println("unchanged");
    }

    public void changed() {
        System.out.println("changed");
    }
}
"""
        )

        methods, warnings = self.extractor.extract(
            self.repo, {"Example.java": {7}}
        )

        self.assertEqual(warnings, [])
        self.assertEqual([method.method_name for method in methods], ["changed"])

    def test_malformed_file_warns_and_retains_valid_method(self):
        self.write_java(
            """public class Example {
    public void validMethod() {
        System.out.println("still parseable");
    }

    public void brokenMethod( {
        System.out.println("missing parameter");
    }
}
"""
        )

        methods, warnings = self.extractor.extract(
            self.repo, {"Example.java": {3}}
        )

        self.assertEqual(len(warnings), 1)
        self.assertIn("syntax tree contains errors", warnings[0])
        self.assertEqual([method.method_name for method in methods], ["validMethod"])

    def test_overloaded_methods_have_distinct_signatures(self):
        self.write_java(
            """public class Example {
    public void process(String value) {
        System.out.println(value);
    }

    public void process(byte[] value) {
        System.out.println(value.length);
    }
}
"""
        )

        methods, warnings = self.extractor.extract(
            self.repo, {"Example.java": {3, 7}}
        )

        self.assertEqual(warnings, [])
        self.assertEqual(
            [method.method_signature for method in methods],
            ["Example#process(String)", "Example#process(byte[])"],
        )


if __name__ == "__main__":
    unittest.main()
