"""Git diff parsing and changed-line discovery."""
from collections import defaultdict
from pathlib import Path
import re
import subprocess

HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
ZERO_SHA = "0" * 40


def parse_unified_diff(text: str) -> dict[str, set[int]]:
    changed: dict[str, set[int]] = defaultdict(set)
    target: str | None = None
    new_line = 0
    for line in text.splitlines():
        if line.startswith("+++ "):
            name = line[4:].split("\t", 1)[0]
            target = None if name == "/dev/null" else (name[2:] if name.startswith("b/") else name)
        elif line.startswith("@@ "):
            match = HUNK.match(line)
            if match:
                new_line = int(match.group(1))
        elif target is not None and line.startswith("+") and not line.startswith("+++"):
            changed[target].add(new_line)
            new_line += 1
        elif target is not None and line.startswith("-") and not line.startswith("---"):
            continue
        elif target is not None and not line.startswith("\\"):
            new_line += 1
    return dict(changed)


def resolve_base_sha(repo: Path, base_sha: str, head_sha: str) -> str:
    """Resolve GitLab's zero before-SHA to a usable diff base.

    A newly created branch may receive an all-zero CI_COMMIT_BEFORE_SHA. In
    that case, compare the head with its first parent. A repository root
    commit has no parent, so compare it with Git's canonical empty tree.
    """
    if base_sha != ZERO_SHA:
        return base_sha

    parent = subprocess.run(
        ["git", "rev-parse", "--verify", f"{head_sha}^"],
        cwd=repo,
        text=True,
        capture_output=True,
        check=False,
    )
    if parent.returncode == 0:
        return parent.stdout.strip()

    empty_tree = subprocess.run(
        ["git", "hash-object", "-t", "tree", "--stdin"],
        cwd=repo,
        text=True,
        input="",
        capture_output=True,
        check=False,
    )
    if empty_tree.returncode:
        raise RuntimeError(f"could not resolve empty Git tree: {empty_tree.stderr.strip()}")
    return empty_tree.stdout.strip()


def git_diff(repo: Path, base_sha: str, head_sha: str) -> dict[str, set[int]]:
    base_sha = resolve_base_sha(repo, base_sha, head_sha)
    command = ["git", "diff", "--no-ext-diff", "--unified=0", "--find-renames", base_sha, head_sha, "--"]
    result = subprocess.run(command, cwd=repo, text=True, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(f"git diff failed: {result.stderr.strip()}")
    return parse_unified_diff(result.stdout)
