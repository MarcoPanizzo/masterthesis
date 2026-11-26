"""Typed contracts passed between scanner layers."""
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExtractedMethod:
    method_id: str
    file_path: str
    language: str
    method_name: str
    start_line: int
    end_line: int
    changed_lines: list[int]
    source_code: str
    char_length: int
    method_signature: str | None = None


@dataclass(frozen=True)
class BinaryPrediction:
    method_id: str
    model_id: str
    raw_logit: float
    probability: float
    threshold: float
    is_vulnerable: bool
    truncated: bool
    token_count: int
    inference_ms: float


@dataclass(frozen=True)
class SeverityPrediction:
    method_id: str
    model_id: str
    raw_probs: dict[str, float]
    inference_ms: float


@dataclass
class ClassifiedFinding:
    fingerprint: str
    method_metadata: dict[str, Any]
    binary_prediction: dict[str, Any]
    severity_prediction: dict[str, Any] | None
    severity_granularity: str | None
    assigned_tier: str | None
    tier_confidence: float | None
    resolved_action: str


@dataclass
class ScanReport:
    schema_version: str = "1.0"
    run_metadata: dict[str, Any] = field(default_factory=dict)
    summary_counts: dict[str, int] = field(default_factory=dict)
    timing_breakdown_ms: dict[str, float] = field(default_factory=dict)
    findings: list[ClassifiedFinding] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)
    partial_scan: bool = False
    exit_code: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
