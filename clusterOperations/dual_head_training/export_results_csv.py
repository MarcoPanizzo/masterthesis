#!/usr/bin/env python3
"""Collect experiment test results into one analysis-friendly CSV file."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recursively combine best_model/test_results.json files into CSV."
    )
    parser.add_argument(
        "--results_dir",
        type=Path,
        default=Path("results_single_task"),
        help="Root containing experiment directories (default: results_single_task).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination CSV (default: <results_dir>/results_summary.csv).",
    )
    parser.add_argument(
        "--expected_runs",
        type=int,
        default=None,
        help="Fail unless this many test result files are found (use 12 for the ablation).",
    )
    return parser.parse_args()


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read valid JSON from {path}: {exc}") from exc


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dictionaries; serialize lists to keep one row per run."""
    result: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            result.update(flatten(child, child_prefix))
    elif isinstance(value, list):
        result[prefix] = json.dumps(value, separators=(",", ":"))
    else:
        result[prefix] = value
    return result


def first_existing(paths: list[Path]) -> Path | None:
    return next((path for path in paths if path.is_file()), None)


def infer_from_name(run_name: str) -> dict[str, str]:
    """Fallback for old runs that do not contain saved training configuration."""
    inferred: dict[str, str] = {}
    if run_name.startswith("codebert_"):
        inferred["model_name"] = "microsoft/codebert-base"
    elif run_name.startswith("roberta_"):
        inferred["model_name"] = "roberta-base"

    inferred["language"] = "c_cpp" if "_c_cpp" in run_name else (
        "java" if "_java" in run_name else ""
    )
    for task in ("single_vul", "single_score", "single_severity", "multitask"):
        if run_name.endswith(f"_{task}") or run_name == task:
            inferred["task"] = task
            break
    return inferred


def collect_row(results_root: Path, result_path: Path) -> dict[str, Any]:
    model_dir = result_path.parent
    run_dir = model_dir.parent if model_dir.name == "best_model" else model_dir
    row: dict[str, Any] = {
        "run_name": run_dir.name,
        "run_path": str(run_dir.relative_to(results_root)),
        "test_results_path": str(result_path.relative_to(results_root)),
    }

    configuration_path = first_existing(
        [
            model_dir / "training_config.json",
            model_dir / "config.json",
            run_dir / "training_config.json",
        ]
    )
    configuration: dict[str, Any] = {}
    if configuration_path is not None:
        loaded = read_json(configuration_path)
        if isinstance(loaded, dict):
            configuration = loaded

    inferred = infer_from_name(run_dir.name)
    for key in ("model_name", "language", "task"):
        row[key] = configuration.get(key, inferred.get(key, ""))

    # Prefix configuration values to avoid collisions with test metrics.
    row.update({f"config.{key}": val for key, val in flatten(configuration).items()})
    row.update(flatten(read_json(result_path)))
    return row


def main() -> None:
    args = parse_args()
    results_root = args.results_dir.expanduser().resolve()
    if not results_root.is_dir():
        raise SystemExit(f"Results directory does not exist: {results_root}")

    result_paths = sorted(results_root.rglob("test_results.json"))
    if not result_paths:
        raise SystemExit(f"No test_results.json files found below {results_root}")
    if args.expected_runs is not None and len(result_paths) != args.expected_runs:
        raise SystemExit(
            f"Expected {args.expected_runs} runs but found {len(result_paths)} below "
            f"{results_root}"
        )

    rows = [collect_row(results_root, path) for path in result_paths]
    leading = ["run_name", "model_name", "language", "task", "run_path", "test_results_path"]
    remaining = sorted(set().union(*(row.keys() for row in rows)) - set(leading))
    columns = leading + remaining

    output = (args.output or results_root / "results_summary.csv").expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} runs and {len(columns)} columns to {output}")


if __name__ == "__main__":
    main()
