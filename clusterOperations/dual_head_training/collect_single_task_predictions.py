#!/usr/bin/env python3
"""Collect systematic-comparison prediction CSVs under descriptive filenames."""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

from aggregate_single_task_results import row_for


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results_dir",
        action="append",
        required=True,
        type=Path,
        help="Repeat for every results root to search",
    )
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument(
        "--include_strategy",
        action="append",
        choices=("unweighted", "weighted", "focal"),
        default=None,
        help=(
            "Strategy to collect; repeat to include multiple strategies. "
            "Defaults to unweighted and focal."
        ),
    )
    parser.add_argument("--expected_runs", type=int, default=40)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace same-named files already present in the output directory",
    )
    return parser.parse_args()


def short_model(model_name: str) -> str:
    lowered = model_name.lower()
    if "codebert" in lowered:
        return "codebert"
    if "roberta" in lowered:
        return "roberta"
    return lowered.rsplit("/", 1)[-1].replace("-base", "")


def short_task(task: str) -> str:
    return task.removeprefix("single_").removesuffix("_vuln")


def destination_name(row: dict) -> str:
    scope = "vuln_only" if row["vulnerable_only"] else "all_data"
    seed = row["seed"] if row["seed"] is not None else "unknown"
    parts = (
        short_model(row["model_name"]),
        row["language"],
        short_task(row["task"]),
        scope,
        row["balance_strategy"],
        f"seed{seed}",
        "test_predictions",
    )
    return "_".join(str(part) for part in parts) + ".csv"


def main():
    args = arguments()
    roots = [path.expanduser().resolve() for path in args.results_dir]
    missing_roots = [str(path) for path in roots if not path.is_dir()]
    if missing_roots:
        raise SystemExit(f"Missing result directories: {missing_roots}")

    strategies = set(args.include_strategy or ("unweighted", "focal"))
    rows = [
        row_for(root, result_path)
        for root in roots
        for result_path in sorted(root.rglob("test_results.json"))
    ]
    rows = [row for row in rows if row["balance_strategy"] in strategies]

    if len(rows) != args.expected_runs:
        selected = ", ".join(sorted(strategies))
        raise SystemExit(
            f"Expected {args.expected_runs} runs after strategy filter "
            f"({selected}), found {len(rows)}"
        )

    missing_predictions = [row["run_id"] for row in rows if not row["has_predictions"]]
    if missing_predictions:
        raise SystemExit(
            "Missing test_predictions.csv for: " + ", ".join(missing_predictions)
        )

    names = [destination_name(row) for row in rows]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise SystemExit("Duplicate destination filenames: " + ", ".join(duplicates))

    output_dir = args.output_dir.expanduser().resolve()
    existing = [str(output_dir / name) for name in names if (output_dir / name).exists()]
    if existing and not args.overwrite:
        raise SystemExit(
            "Destination files already exist; use --overwrite to replace them: "
            + ", ".join(existing)
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for row, name in sorted(zip(rows, names), key=lambda item: item[1]):
        source = Path(row["test_predictions_path"])
        destination = output_dir / name
        shutil.copy2(source, destination)
        manifest_rows.append(
            {
                "filename": name,
                "model_name": row["model_name"],
                "language": row["language"],
                "task": row["task"],
                "vulnerable_only": row["vulnerable_only"],
                "balance_strategy": row["balance_strategy"],
                "seed": row["seed"],
                "run_id": row["run_id"],
                "source_path": str(source),
            }
        )

    manifest_path = output_dir / "prediction_files_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_rows[0].keys())
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Collected {len(rows)} prediction files in {output_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
