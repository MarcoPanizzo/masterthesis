import subprocess
import tempfile
import unittest
from pathlib import Path

from vulnscan.diff import ZERO_SHA, parse_unified_diff, resolve_base_sha


class DiffTests(unittest.TestCase):
    def test_added_and_context_lines_are_counted_correctly(self):
        patch = """diff --git a/A.java b/A.java
--- a/A.java
+++ b/A.java
@@ -9,2 +9,3 @@
 unchanged
-old
+new
+extra
"""
        self.assertEqual(parse_unified_diff(patch), {"A.java": {10, 11}})

    def test_deleted_file_is_ignored(self):
        patch = """--- a/A.java
+++ /dev/null
@@ -1 +0,0 @@
-gone
"""
        self.assertEqual(parse_unified_diff(patch), {})


class BaseShaResolutionTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.repo = Path(self.temporary_directory.name)
        self.git("init", "--quiet")
        self.git("config", "user.name", "Vulnscan Test")
        self.git("config", "user.email", "vulnscan@example.test")

    def tearDown(self):
        self.temporary_directory.cleanup()

    def git(self, *arguments: str) -> str:
        result = subprocess.run(
            ["git", *arguments],
            cwd=self.repo,
            text=True,
            capture_output=True,
            check=True,
        )
        return result.stdout.strip()

    def commit_file(self, content: str, message: str) -> str:
        (self.repo / "Example.java").write_text(content, encoding="utf-8")
        self.git("add", "Example.java")
        self.git("commit", "--quiet", "-m", message)
        return self.git("rev-parse", "HEAD")

    def test_nonzero_base_sha_is_unchanged(self):
        head = self.commit_file("class Example {}\n", "root")
        base = "1" * 40

        self.assertEqual(resolve_base_sha(self.repo, base, head), base)

    def test_zero_sha_uses_head_parent_when_available(self):
        parent = self.commit_file("class Example {}\n", "root")
        head = self.commit_file("class Example { int value; }\n", "change")

        self.assertEqual(resolve_base_sha(self.repo, ZERO_SHA, head), parent)

    def test_zero_sha_uses_empty_tree_for_root_commit(self):
        head = self.commit_file("class Example {}\n", "root")
        expected_empty_tree = self.git("hash-object", "-t", "tree", "/dev/null")

        self.assertEqual(resolve_base_sha(self.repo, ZERO_SHA, head), expected_empty_tree)


if __name__ == "__main__":
    unittest.main()
