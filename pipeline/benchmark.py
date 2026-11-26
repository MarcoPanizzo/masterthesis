#!/usr/bin/env python3
"""Reproducible operational benchmark for the Java vulnerability scanner."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import tempfile
import textwrap
import time
from typing import Any, Iterable

import yaml

from vulnscan.extractor import JavaMethodExtractor


REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = REPOSITORY / "testDatasets" / "output" / "java" / "test.csv"
DEFAULT_BINARY_CHECKPOINT = (
    REPOSITORY
    / "clusterOperations"
    / "bestModels"
    / "codebert_java_vul_all"
    / "best_model"
)
DEFAULT_SEVERITY_CHECKPOINT = (
    REPOSITORY
    / "clusterOperations"
    / "bestModels"
    / "codebert_java_severity_vulnerable"
    / "best_model"
)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "benchmark_results"
DEFAULT_SCHEMA = Path(__file__).resolve().parent / "vulnscan-report.schema.json"
DEFAULT_SEED = 42
MODES = ("binary_only", "binary_coarse")

SUMMARY_METRICS = (
    ("diff_ms", "diff_ms", 1.0, "ms"),
    ("extraction_ms", "extraction_ms", 1.0, "ms"),
    ("binary_model_load_ms", "binary_model_load_ms", 1.0, "ms"),
    ("stage1_ms", "stage1_ms", 1.0, "ms"),
    ("severity_model_load_ms", "severity_model_load_ms", 1.0, "ms"),
    ("stage2_ms", "stage2_ms", 1.0, "ms"),
    ("scanner_total_ms", "scanner_total_ms", 1.0, "ms"),
    ("process_wall_ms", "process_wall_ms", 1.0, "ms"),
    ("peak_rss_mib", "peak_rss_kb", 1 / 1024, "MiB"),
)

SUMMARY_FIELDS = [
    "mode",
    "section",
    "metric",
    "unit",
    "n",
    "mean",
    "median",
    "p95",
    "min",
    "max",
    "total",
]

RUN_FIELDS = [
    "sample_index",
    "row_index",
    "commit_id",
    "ground_truth",
    "mode",
    "mode_order",
    "base_sha",
    "head_sha",
    "process_exit_code",
    "report_exit_code",
    "valid",
    "validation_errors",
    "methods_scanned",
    "findings",
    "observe",
    "notify",
    "block",
    "diff_ms",
    "extraction_ms",
    "binary_model_load_ms",
    "stage1_ms",
    "severity_model_load_ms",
    "stage2_ms",
    "scanner_total_ms",
    "process_wall_ms",
    "peak_rss_kb",
    "probability",
    "assigned_tier",
    "action",
    "token_count",
    "truncated",
    "report_errors",
]

MANIFEST_FIELDS = [
    "status",
    "sample_index",
    "row_index",
    "commit_id",
    "ground_truth",
    "fixture_name",
    "source_sha256",
    "rejection_reason",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_scanner = REPOSITORY / ".venv" / "bin" / "vulnscan"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--binary-checkpoint", type=Path, default=DEFAULT_BINARY_CHECKPOINT)
    parser.add_argument("--severity-checkpoint", type=Path, default=DEFAULT_SEVERITY_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--vulnscan", type=Path, default=default_scanner)
    parser.add_argument("--time-command", type=Path, default=Path("/usr/bin/time"))
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--selection-only",
        action="store_true",
        help="select and validate fixtures without loading model checkpoints",
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="regenerate summaries from an existing output directory without inference",
    )
    return parser.parse_args(argv)


def validate_arguments(args: argparse.Namespace) -> None:
    if args.summarize_only:
        for name in ("runs.json", "environment.json", "sample_manifest.csv"):
            if not (args.output_dir / name).is_file():
                raise FileNotFoundError(
                    f"cannot summarize: missing {args.output_dir / name}"
                )
        return
    if args.samples < 2 or args.samples % 2:
        raise ValueError("--samples must be an even integer of at least 2")
    if not args.dataset.is_file():
        raise FileNotFoundError(f"dataset not found: {args.dataset}")
    if not args.selection_only:
        for name, path in (
            ("binary checkpoint", args.binary_checkpoint),
            ("severity checkpoint", args.severity_checkpoint),
        ):
            if not path.is_dir():
                raise FileNotFoundError(f"{name} not found: {path}")
        if not args.vulnscan.is_file():
            raise FileNotFoundError(f"vulnscan executable not found: {args.vulnscan}")
        if not args.time_command.is_file():
            raise FileNotFoundError(f"GNU time executable not found: {args.time_command}")
        if not args.schema.is_file():
            raise FileNotFoundError(f"report schema not found: {args.schema}")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            f"output directory is not empty: {args.output_dir}; choose a new directory"
        )


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row_index, row in enumerate(csv.DictReader(stream)):
            try:
                label = int(float(row["is_vul"]))
            except (KeyError, TypeError, ValueError):
                continue
            if label not in {0, 1} or not row.get("code"):
                continue
            rows.append(
                {
                    "row_index": row_index,
                    "commit_id": row.get("commit_id", ""),
                    "ground_truth": label,
                    "code": row["code"],
                }
            )
    return rows


def fixture_name(row_index: int) -> str:
    return f"BenchmarkSample{row_index:05d}"


def wrap_method(row_index: int, code: str) -> str:
    name = fixture_name(row_index)
    body = textwrap.indent(code.strip(), "    ")
    return f"public class {name} {{\n{body}\n}}\n"


def select_samples(
    rows: list[dict[str, Any]], sample_count: int, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    per_label = sample_count // 2
    by_label = {label: [row for row in rows if row["ground_truth"] == label] for label in (0, 1)}
    random.Random(seed).shuffle(by_label[0])
    random.Random(seed + 1).shuffle(by_label[1])
    extractor = JavaMethodExtractor()
    accepted: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="vulnscan-selection-") as directory:
        root = Path(directory)
        candidate_path = root / "Candidate.java"
        for label in (0, 1):
            label_accepted = 0
            for row in by_label[label]:
                source = wrap_method(row["row_index"], row["code"])
                candidate_path.write_text(source, encoding="utf-8")
                changed_lines = set(range(1, source.count("\n") + 1))
                methods, warnings = extractor.extract(root, {"Candidate.java": changed_lines})
                reason = ""
                if warnings:
                    reason = "; ".join(warnings)
                elif len(methods) != 1:
                    reason = f"expected one extractable method, found {len(methods)}"

                entry = {
                    "status": "rejected" if reason else "accepted",
                    "sample_index": "",
                    "row_index": row["row_index"],
                    "commit_id": row["commit_id"],
                    "ground_truth": label,
                    "fixture_name": fixture_name(row["row_index"]),
                    "source_sha256": sha256(source.encode("utf-8")).hexdigest(),
                    "rejection_reason": reason,
                }
                if reason:
                    manifest.append(entry)
                    continue

                selected = {**row, "source": source}
                accepted.append(selected)
                entry["sample_index"] = len(accepted) - 1
                manifest.append(entry)
                label_accepted += 1
                if label_accepted == per_label:
                    break
            if label_accepted != per_label:
                raise RuntimeError(
                    f"only {label_accepted} extractable samples found for label {label}; "
                    f"needed {per_label}"
                )

    # Interleave labels so a long run is not ordered entirely by ground truth.
    clean = [row for row in accepted if row["ground_truth"] == 0]
    vulnerable = [row for row in accepted if row["ground_truth"] == 1]
    accepted = [item for pair in zip(clean, vulnerable) for item in pair]
    sample_index_by_row = {row["row_index"]: index for index, row in enumerate(accepted)}
    for entry in manifest:
        if entry["status"] == "accepted":
            entry["sample_index"] = sample_index_by_row[entry["row_index"]]
    return accepted, manifest


def run_git(repo: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=repo,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"git {' '.join(arguments)} failed: {result.stderr.strip()}"
        )
    return result.stdout.strip()


def create_sample_repository(parent: Path, sample: dict[str, Any]) -> tuple[Path, str, str]:
    repo = parent / f"sample-{sample['row_index']}"
    repo.mkdir()
    run_git(repo, "init", "--quiet")
    run_git(repo, "config", "user.name", "Vulnscan Benchmark")
    run_git(repo, "config", "user.email", "vulnscan-benchmark@example.test")
    name = fixture_name(sample["row_index"])
    java_path = repo / f"{name}.java"
    java_path.write_text(f"public class {name} {{\n}}\n", encoding="utf-8")
    run_git(repo, "add", java_path.name)
    run_git(repo, "commit", "--quiet", "-m", "Add empty benchmark baseline")
    base_sha = run_git(repo, "rev-parse", "HEAD")
    java_path.write_text(sample["source"], encoding="utf-8")
    run_git(repo, "add", java_path.name)
    run_git(repo, "commit", "--quiet", "-m", "Add benchmark method")
    head_sha = run_git(repo, "rev-parse", "HEAD")
    return repo, base_sha, head_sha


def mode_config(args: argparse.Namespace, mode: str) -> dict[str, Any]:
    severity_enabled = mode == "binary_coarse"
    return {
        "schema_version": "1.0",
        "enabled": True,
        "fail_mode": "closed",
        "limits": {"max_methods_per_mr": 1, "batch_size": 1},
        "languages": {
            "java": {
                "enabled": True,
                "binary_model": {
                    "adapter": "codebert_custom_head",
                    "checkpoint": str(args.binary_checkpoint.resolve()),
                    "threshold": 0.47,
                },
                "severity_model": {
                    "enabled": severity_enabled,
                    "adapter": "codebert_custom_head",
                    "checkpoint": str(args.severity_checkpoint.resolve()),
                    "granularity": "coarse",
                },
            }
        },
        "policy": {
            "binary_only_action": "notify",
            "severity_actions": {
                "low_medium": "observe",
                "high_critical": "notify",
            },
        },
        "notifications": {
            "mr_comment": False,
            "create_issue": False,
            "issue_labels": [],
            "webhook_url_env": "VULNSCAN_WEBHOOK_URL",
        },
    }


def validate_report(report: dict[str, Any], schema: dict[str, Any], process_code: int) -> list[str]:
    errors: list[str] = []
    try:
        from jsonschema import validate

        validate(report, schema)
    except ImportError:
        errors.append("jsonschema is required to validate benchmark reports")
    except Exception as exc:  # jsonschema exposes several validation subclasses
        errors.append(f"schema validation failed: {exc}")
    if report.get("errors"):
        errors.append(f"scanner reported errors: {report['errors']}")
    if report.get("summary_counts", {}).get("methods_scanned") != 1:
        errors.append("expected exactly one scanned method")
    if report.get("exit_code") != process_code:
        errors.append(
            f"process exit {process_code} disagrees with report exit {report.get('exit_code')}"
        )
    timings = report.get("timing_breakdown_ms", {})
    for required in ("diff", "extraction", "binary_model_load", "stage1", "total"):
        if required not in timings:
            errors.append(f"missing required timing: {required}")
    severity_enabled = (
        report.get("run_metadata", {})
        .get("config", {})
        .get("languages", {})
        .get("java", {})
        .get("severity_model", {})
        .get("enabled", False)
    )
    if report.get("findings") and severity_enabled:
        for required in ("severity_model_load", "stage2"):
            if required not in timings:
                errors.append(f"missing required timing: {required}")
    return errors


def parse_peak_rss(path: Path) -> int | None:
    """Read GNU time's maximum-RSS value, including non-zero child exits."""
    if not path.is_file():
        return None
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):
        value = line.strip()
        if value.isdigit():
            return int(value)
    return None


def flatten_run(
    sample_index: int,
    sample: dict[str, Any],
    mode: str,
    mode_order: int,
    base_sha: str,
    head_sha: str,
    process_code: int,
    process_wall_ms: float,
    peak_rss_kb: int | None,
    report: dict[str, Any],
    validation_errors: list[str],
) -> dict[str, Any]:
    counts = report.get("summary_counts", {})
    timings = report.get("timing_breakdown_ms", {})
    finding = report.get("findings", [{}])[0] if report.get("findings") else {}
    binary = finding.get("binary_prediction", {})
    return {
        "sample_index": sample_index,
        "row_index": sample["row_index"],
        "commit_id": sample["commit_id"],
        "ground_truth": sample["ground_truth"],
        "mode": mode,
        "mode_order": mode_order,
        "base_sha": base_sha,
        "head_sha": head_sha,
        "process_exit_code": process_code,
        "report_exit_code": report.get("exit_code"),
        "valid": not validation_errors,
        "validation_errors": " | ".join(validation_errors),
        "methods_scanned": counts.get("methods_scanned"),
        "findings": counts.get("findings"),
        "observe": counts.get("observe"),
        "notify": counts.get("notify"),
        "block": counts.get("block"),
        "diff_ms": timings.get("diff"),
        "extraction_ms": timings.get("extraction"),
        "binary_model_load_ms": timings.get("binary_model_load"),
        "stage1_ms": timings.get("stage1"),
        "severity_model_load_ms": timings.get("severity_model_load"),
        "stage2_ms": timings.get("stage2"),
        "scanner_total_ms": timings.get("total"),
        "process_wall_ms": round(process_wall_ms, 3),
        "peak_rss_kb": peak_rss_kb,
        "probability": binary.get("probability"),
        "assigned_tier": finding.get("assigned_tier"),
        "action": finding.get("resolved_action"),
        "token_count": binary.get("token_count"),
        "truncated": binary.get("truncated"),
        "report_errors": json.dumps(report.get("errors", []), sort_keys=True),
    }


def execute_run(
    args: argparse.Namespace,
    workspace: Path,
    reports_dir: Path,
    sample_index: int,
    sample: dict[str, Any],
    repo: Path,
    base_sha: str,
    head_sha: str,
    mode: str,
    mode_order: int,
    schema: dict[str, Any],
) -> dict[str, Any]:
    run_name = f"sample-{sample_index:02d}-{mode}"
    config_path = workspace / f"{run_name}.yml"
    report_path = reports_dir / f"{run_name}.json"
    rss_path = workspace / f"{run_name}.rss"
    config_path.write_text(
        yaml.safe_dump(mode_config(args, mode), sort_keys=False), encoding="utf-8"
    )
    command = [
        str(args.time_command),
        "-f",
        "%M",
        "-o",
        str(rss_path),
        str(args.vulnscan),
        "--repo",
        str(repo),
        "--config",
        str(config_path),
        "--base",
        base_sha,
        "--head",
        head_sha,
        "--report",
        str(report_path),
        "--no-notify",
    ]
    started = time.perf_counter()
    process = subprocess.run(command, text=True, capture_output=True, check=False)
    process_wall_ms = (time.perf_counter() - started) * 1000
    peak_rss_kb = parse_peak_rss(rss_path)

    validation_errors: list[str]
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            report = {"errors": [], "summary_counts": {}, "timing_breakdown_ms": {}}
            validation_errors = [f"scanner report is unreadable: {exc}"]
        else:
            validation_errors = validate_report(report, schema, process.returncode)
    else:
        report = {"errors": [], "summary_counts": {}, "timing_breakdown_ms": {}}
        validation_errors = ["scanner did not create a report"]
    if process.stderr.strip():
        # Keep stderr in the JSON record without treating normal scanner output
        # as a failure; validation is based on exit/report consistency.
        stderr = process.stderr.strip()
    else:
        stderr = ""
    flat = flatten_run(
        sample_index,
        sample,
        mode,
        mode_order,
        base_sha,
        head_sha,
        process.returncode,
        process_wall_ms,
        peak_rss_kb,
        report,
        validation_errors,
    )
    return {
        **flat,
        "command": command,
        "stdout": process.stdout,
        "stderr": stderr,
        "report": report,
    }


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def numeric_values(
    runs: Iterable[dict[str, Any]], source: str, scale: float = 1.0
) -> list[float]:
    values = []
    for run in runs:
        value = run.get(source)
        if value in (None, ""):
            continue
        values.append(float(value) * scale)
    return values


def percentile(values: list[float], fraction: float) -> float | None:
    """Return a linearly interpolated percentile (NumPy/R-7 convention)."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def descriptive_statistics(values: list[float]) -> dict[str, int | float | None]:
    if not values:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "p95": None,
            "min": None,
            "max": None,
        }
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 3),
        "median": round(statistics.median(values), 3),
        "p95": round(percentile(values, 0.95), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def build_summary(
    runs: list[dict[str, Any]], environment: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    valid_runs = [run for run in runs if run.get("valid") is True]
    sample_ids = {int(run["sample_index"]) for run in runs}
    labels = {
        int(run["sample_index"]): int(run["ground_truth"])
        for run in runs
    }
    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "p95_method": "linear interpolation at (n - 1) * 0.95 (NumPy/R-7)",
        "environment": environment,
        "sample_design": {
            "samples": len(sample_ids),
            "clean": sum(label == 0 for label in labels.values()),
            "vulnerable": sum(label == 1 for label in labels.values()),
            "balanced_by_ground_truth": (
                sum(label == 0 for label in labels.values())
                == sum(label == 1 for label in labels.values())
            ),
        },
        "validation": {
            "runs": len(runs),
            "valid_runs": len(valid_runs),
            "invalid_runs": len(runs) - len(valid_runs),
        },
        "modes": {},
        "paired_deltas": {},
        "stage2_triggered_paired_deltas": {},
    }
    csv_rows: list[dict[str, Any]] = []

    for mode in MODES:
        mode_runs = [run for run in runs if run["mode"] == mode]
        mode_valid = [run for run in mode_runs if run.get("valid") is True]
        metrics = {}
        for metric, source, scale, unit in SUMMARY_METRICS:
            stats = descriptive_statistics(numeric_values(mode_valid, source, scale))
            metrics[metric] = {**stats, "unit": unit}
            csv_rows.append(
                {
                    "mode": mode,
                    "section": "metric",
                    "metric": metric,
                    "unit": unit,
                    **stats,
                    "total": "",
                }
            )
        alerts = {
            key: sum(int(run.get(key) or 0) for run in mode_valid)
            for key in ("methods_scanned", "findings", "observe", "notify", "block")
        }
        for metric, total in alerts.items():
            csv_rows.append(
                {
                    "mode": mode,
                    "section": "alert_count",
                    "metric": metric,
                    "unit": "count",
                    "n": len(mode_valid),
                    "mean": "",
                    "median": "",
                    "p95": "",
                    "min": "",
                    "max": "",
                    "total": total,
                }
            )
        summary["modes"][mode] = {
            "runs": len(mode_runs),
            "valid_runs": len(mode_valid),
            "invalid_runs": len(mode_runs) - len(mode_valid),
            "stage2_runs": sum(run.get("stage2_ms") not in (None, "") for run in mode_valid),
            "alerts": alerts,
            "metrics": metrics,
        }

    by_sample: dict[int, dict[str, dict[str, Any]]] = {}
    for run in valid_runs:
        by_sample.setdefault(int(run["sample_index"]), {})[run["mode"]] = run
    paired = [pair for pair in by_sample.values() if set(pair) == set(MODES)]
    stage2_pairs = [
        pair
        for pair in paired
        if pair["binary_coarse"].get("stage2_ms") not in (None, "")
    ]
    for metric, source, scale, unit in SUMMARY_METRICS:
        differences = []
        for pair in paired:
            binary_value = pair["binary_only"].get(source)
            coarse_value = pair["binary_coarse"].get(source)
            if binary_value in (None, "") or coarse_value in (None, ""):
                continue
            differences.append((float(coarse_value) - float(binary_value)) * scale)
        stats = descriptive_statistics(differences)
        summary["paired_deltas"][metric] = {**stats, "unit": unit}
        csv_rows.append(
            {
                "mode": "binary_coarse-minus-binary_only",
                "section": "paired_delta",
                "metric": metric,
                "unit": unit,
                **stats,
                "total": "",
            }
        )
        stage2_differences = []
        for pair in stage2_pairs:
            binary_value = pair["binary_only"].get(source)
            coarse_value = pair["binary_coarse"].get(source)
            if binary_value in (None, "") or coarse_value in (None, ""):
                continue
            stage2_differences.append(
                (float(coarse_value) - float(binary_value)) * scale
            )
        stage2_stats = descriptive_statistics(stage2_differences)
        summary["stage2_triggered_paired_deltas"][metric] = {
            **stage2_stats,
            "unit": unit,
        }
        csv_rows.append(
            {
                "mode": "binary_coarse-minus-binary_only",
                "section": "paired_delta_stage2_triggered",
                "metric": metric,
                "unit": unit,
                **stage2_stats,
                "total": "",
            }
        )
    summary["paired_deltas"]["paired_samples"] = len(paired)
    summary["stage2_triggered_paired_deltas"]["paired_samples"] = len(stage2_pairs)
    return summary, csv_rows


def checkpoint_checksums() -> dict[str, str]:
    manifest = Path(__file__).resolve().parent / "models.SHA256SUMS"
    if not manifest.is_file():
        return {}
    checksums = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative = line.split(maxsplit=1)
        checksums[relative.strip()] = digest
    return checksums


def runtime_details() -> dict[str, Any]:
    packages = {}
    for package in ("torch", "transformers", "tree-sitter", "tree-sitter-java", "PyYAML"):
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    total_ram = None
    try:
        total_ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        pass
    cpu_model = None
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    return {
        "cpu_model": cpu_model,
        "total_ram_bytes": total_ram,
        "package_versions": packages,
        "checkpoint_artifact_sha256": checkpoint_checksums(),
    }


def write_summaries(output_dir: Path, runs: list[dict[str, Any]], environment: dict[str, Any]) -> None:
    enriched_environment = {**environment, **runtime_details()}
    summary, csv_rows = build_summary(runs, enriched_environment)
    write_json(output_dir / "summary.json", summary)
    write_csv(output_dir / "summary.csv", csv_rows, SUMMARY_FIELDS)


def environment_metadata(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "seed": args.seed,
        "samples": args.samples,
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": sha256(args.dataset.read_bytes()).hexdigest(),
        "binary_checkpoint": str(args.binary_checkpoint.resolve()),
        "severity_checkpoint": str(args.severity_checkpoint.resolve()),
        "repository_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPOSITORY,
            text=True,
            capture_output=True,
            check=False,
        ).stdout.strip(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "vulnscan_executable": str(args.vulnscan.resolve()),
        "time_command": str(args.time_command),
        "selection_only": args.selection_only,
        **runtime_details(),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    validate_arguments(args)
    if args.summarize_only:
        runs = json.loads((args.output_dir / "runs.json").read_text(encoding="utf-8"))
        environment = json.loads(
            (args.output_dir / "environment.json").read_text(encoding="utf-8")
        )
        write_summaries(args.output_dir, runs, environment)
        invalid = sum(not run.get("valid", False) for run in runs)
        print(f"Summarized {len(runs)} runs ({invalid} invalid): {args.output_dir}")
        return 1 if invalid else 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = args.output_dir / "reports"
    reports_dir.mkdir()

    rows = load_rows(args.dataset)
    samples, manifest = select_samples(rows, args.samples, args.seed)
    write_csv(args.output_dir / "sample_manifest.csv", manifest, MANIFEST_FIELDS)
    write_json(
        args.output_dir / "selected_samples.json",
        [
            {
                key: value
                for key, value in sample.items()
                if key not in {"code", "source"}
            }
            for sample in samples
        ],
    )
    write_json(args.output_dir / "environment.json", environment_metadata(args))
    if args.selection_only:
        print(f"Selected {len(samples)} samples; outputs: {args.output_dir}")
        return 0

    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    runs: list[dict[str, Any]] = []
    first_order = list(MODES)
    if random.Random(args.seed + 2).randrange(2):
        first_order.reverse()
    with tempfile.TemporaryDirectory(prefix="vulnscan-benchmark-") as directory:
        workspace = Path(directory)
        repositories = workspace / "repositories"
        repositories.mkdir()
        for sample_index, sample in enumerate(samples):
            repo, base_sha, head_sha = create_sample_repository(repositories, sample)
            modes = list(first_order)
            if sample_index % 2:
                modes.reverse()
            for mode_order, mode in enumerate(modes, start=1):
                print(
                    f"[{len(runs) + 1}/{len(samples) * len(MODES)}] "
                    f"sample={sample_index} row={sample['row_index']} mode={mode}",
                    flush=True,
                )
                run = execute_run(
                    args,
                    workspace,
                    reports_dir,
                    sample_index,
                    sample,
                    repo,
                    base_sha,
                    head_sha,
                    mode,
                    mode_order,
                    schema,
                )
                runs.append(run)
                write_csv(args.output_dir / "runs.csv", runs, RUN_FIELDS)
                write_json(args.output_dir / "runs.json", runs)

    invalid = sum(not run["valid"] for run in runs)
    environment = json.loads(
        (args.output_dir / "environment.json").read_text(encoding="utf-8")
    )
    write_summaries(args.output_dir, runs, environment)
    print(f"Completed {len(runs)} runs ({invalid} invalid); outputs: {args.output_dir}")
    return 1 if invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())
