"""Severity aggregation and policy evaluation."""
from dataclasses import asdict
from hashlib import sha256

from .contracts import BinaryPrediction, ClassifiedFinding, ExtractedMethod, SeverityPrediction


def aggregate_severity(prediction: SeverityPrediction, granularity: str) -> tuple[str, float]:
    probabilities = prediction.raw_probs
    if granularity == "fine":
        return max(probabilities.items(), key=lambda item: item[1])
    if granularity != "coarse":
        raise ValueError(f"unknown severity granularity: {granularity}")
    tiers = {
        "low_medium": probabilities["low"] + probabilities["medium"],
        "high_critical": probabilities["high"] + probabilities["critical"],
    }
    return max(tiers.items(), key=lambda item: item[1])


def classify_findings(
    methods: list[ExtractedMethod],
    binary: list[BinaryPrediction],
    severity: list[SeverityPrediction],
    granularity: str | None,
    policy: dict,
) -> list[ClassifiedFinding]:
    method_by_id = {item.method_id: item for item in methods}
    severity_by_id = {item.method_id: item for item in severity}
    findings = []
    for prediction in binary:
        if not prediction.is_vulnerable:
            continue
        method = method_by_id[prediction.method_id]
        severity_prediction = severity_by_id.get(prediction.method_id)
        if severity_prediction:
            tier, confidence = aggregate_severity(severity_prediction, granularity or "coarse")
            action = policy["severity_actions"][tier]
        else:
            tier, confidence = None, None
            action = policy["binary_only_action"]
        if action == "ignore":
            continue
        stable_method_name = method.method_signature or method.method_name
        fingerprint = sha256(f"{method.file_path}\0{stable_method_name}".encode()).hexdigest()
        metadata = {
            "method_id": method.method_id, "file_path": method.file_path, "language": method.language,
            "method_name": method.method_name, "start_line": method.start_line, "end_line": method.end_line,
            "changed_lines": method.changed_lines, "char_length": method.char_length,
            "method_signature": method.method_signature,
        }
        findings.append(ClassifiedFinding(fingerprint, metadata, asdict(prediction),
            asdict(severity_prediction) if severity_prediction else None, granularity if severity_prediction else None,
            tier, confidence, action))
    return findings


def exit_code_for(findings: list[ClassifiedFinding]) -> int:
    return 1 if any(item.resolved_action == "block" for item in findings) else 0


def summary(findings: list[ClassifiedFinding], scanned_methods: int) -> dict[str, int]:
    counts = {"methods_scanned": scanned_methods, "findings": len(findings),
              "observe": 0, "notify": 0, "block": 0}
    for finding in findings:
        counts[finding.resolved_action] += 1
    return counts
