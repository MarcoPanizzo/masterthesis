"""Command-line orchestration for the vulnerability scanner."""
import argparse
from pathlib import Path
import os
import sys
import time

from .adapters import ModelRegistry
from .config import load_config
from .contracts import ScanReport
from .diff import git_diff, resolve_base_sha
from .engine import classify_findings, exit_code_for, summary
from .extractor import JavaMethodExtractor
from .notifications import dispatch
from .reporting import write_report


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(".vulnscan.yml"))
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--base", default=os.getenv("CI_MERGE_REQUEST_DIFF_BASE_SHA") or os.getenv("CI_COMMIT_BEFORE_SHA"))
    parser.add_argument("--head", default=os.getenv("CI_COMMIT_SHA", "HEAD"))
    parser.add_argument("--report", type=Path, default=Path("vulnscan-report.json"))
    parser.add_argument("--no-notify", action="store_true", help="Do not call GitLab or webhook APIs")
    return parser.parse_args(argv)


def run(args, registry=None) -> int:
    started = time.perf_counter()
    report = ScanReport(run_metadata={
        "base_sha": args.base, "head_sha": args.head,
        "commit_sha": os.getenv("CI_COMMIT_SHA", args.head),
        "merge_request_iid": os.getenv("CI_MERGE_REQUEST_IID"),
    })
    config = None
    try:
        config = load_config(args.config)
        report.run_metadata["config"] = config
        if not config["enabled"]:
            report.summary_counts = summary([], 0)
            return _finish(report, args.report, started)
        if not args.base:
            raise ValueError("base SHA is required (--base or GitLab CI environment variable)")
        diff_started = time.perf_counter()
        effective_base = resolve_base_sha(args.repo, args.base, args.head)
        if effective_base != args.base:
            report.run_metadata["requested_base_sha"] = args.base
            report.run_metadata["base_sha"] = effective_base
        changed = git_diff(args.repo, effective_base, args.head)
        enabled_java = config["languages"].get("java", {}).get("enabled", False)
        java_changes = {path: lines for path, lines in changed.items() if enabled_java and path.endswith(".java")}
        report.timing_breakdown_ms["diff"] = _ms(diff_started)
        if not java_changes:
            report.summary_counts = summary([], 0)
            return _finish(report, args.report, started)
        extract_started = time.perf_counter()
        methods, warnings = JavaMethodExtractor().extract(args.repo, java_changes)
        report.errors.extend({"stage": "extract", "message": warning, "severity": "warning"} for warning in warnings)
        report.timing_breakdown_ms["extraction"] = _ms(extract_started)
        limit = config["limits"]["max_methods_per_mr"]
        if len(methods) > limit:
            methods = sorted(methods, key=lambda item: len(item.changed_lines), reverse=True)[:limit]
            report.partial_scan = True
        if not methods:
            report.summary_counts = summary([], 0)
            return _finish(report, args.report, started)
        registry = registry or ModelRegistry()
        language = config["languages"]["java"]
        batch_size = config["limits"]["batch_size"]
        binary_cfg = language["binary_model"]
        binary_load_started = time.perf_counter()
        binary_adapter = registry.create(binary_cfg["adapter"], checkpoint=binary_cfg["checkpoint"],
            task="binary", threshold=binary_cfg["threshold"], batch_size=batch_size)
        report.timing_breakdown_ms["binary_model_load"] = _ms(binary_load_started)
        stage1 = time.perf_counter()
        binary = binary_adapter.predict_batch(methods)
        report.timing_breakdown_ms["stage1"] = _ms(stage1)
        positives = {item.method_id for item in binary if item.is_vulnerable}
        severity, granularity = [], None
        severity_cfg = language["severity_model"]
        if positives and severity_cfg["enabled"]:
            selected = [method for method in methods if method.method_id in positives]
            severity_load_started = time.perf_counter()
            severity_adapter = registry.create(severity_cfg["adapter"], checkpoint=severity_cfg["checkpoint"],
                task="severity", batch_size=batch_size)
            report.timing_breakdown_ms["severity_model_load"] = _ms(severity_load_started)
            stage2 = time.perf_counter()
            severity = severity_adapter.predict_batch(selected)
            report.timing_breakdown_ms["stage2"] = _ms(stage2)
            granularity = severity_cfg["granularity"]
        report.findings = classify_findings(methods, binary, severity, granularity, config["policy"])
        report.summary_counts = summary(report.findings, len(methods))
        report.exit_code = exit_code_for(report.findings)
        if not args.no_notify:
            api_started = time.perf_counter()
            dispatch(report, config)
            report.timing_breakdown_ms["notifications"] = _ms(api_started)
    except Exception as exc:
        report.errors.append({"stage": "runtime", "message": str(exc), "severity": "error"})
        report.exit_code = 1 if config and config.get("fail_mode") == "closed" else 0
        print(f"vulnscan: {exc}", file=sys.stderr)
    return _finish(report, args.report, started)


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)


def _finish(report: ScanReport, path: Path, started: float) -> int:
    report.timing_breakdown_ms["total"] = _ms(started)
    write_report(report, path)
    return report.exit_code


def main(argv=None) -> int:
    return run(arguments(argv))


if __name__ == "__main__":
    raise SystemExit(main())
