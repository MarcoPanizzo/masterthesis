"""Configuration loading, defaults, environment expansion, and validation."""
from copy import deepcopy
from pathlib import Path
import os
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "schema_version": "1.0",
    "enabled": True,
    "fail_mode": "open",
    "limits": {"max_methods_per_mr": 100, "batch_size": 8},
    "languages": {
        "java": {
            "enabled": True,
            "binary_model": {
                "adapter": "codebert_custom_head",
                "checkpoint": "/models/java/codebert_binary/best_model",
                "threshold": 0.47,
            },
            "severity_model": {
                "enabled": True,
                "adapter": "codebert_custom_head",
                "checkpoint": "/models/java/codebert_severity/best_model",
                "granularity": "coarse",
            },
        }
    },
    "policy": {
        "binary_only_action": "notify",
        "severity_actions": {"low_medium": "observe", "high_critical": "notify"},
    },
    "notifications": {
        "mr_comment": True,
        "create_issue": False,
        "issue_labels": ["security", "ml-scan", "experimental"],
        "webhook_url_env": "VULNSCAN_WEBHOOK_URL",
    },
}

VALID_ACTIONS = {"ignore", "observe", "notify", "block"}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: Path) -> dict[str, Any]:
    user = {}
    if path.is_file():
        user = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(user, dict):
            raise ValueError("configuration root must be a mapping")
    config = _merge(DEFAULT_CONFIG, user)
    if "VULNSCAN_ENABLED" in os.environ:
        config["enabled"] = os.environ["VULNSCAN_ENABLED"].lower() in {"1", "true", "yes"}
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    if config.get("schema_version") != "1.0":
        raise ValueError("only schema_version 1.0 is supported")
    if config.get("fail_mode") not in {"open", "closed"}:
        raise ValueError("fail_mode must be open or closed")
    limits = config["limits"]
    if not isinstance(limits["max_methods_per_mr"], int) or limits["max_methods_per_mr"] < 1:
        raise ValueError("limits.max_methods_per_mr must be a positive integer")
    if not isinstance(limits["batch_size"], int) or limits["batch_size"] < 1:
        raise ValueError("limits.batch_size must be a positive integer")
    if config["policy"]["binary_only_action"] not in VALID_ACTIONS:
        raise ValueError("invalid policy.binary_only_action")
    for action in config["policy"]["severity_actions"].values():
        if action not in VALID_ACTIONS:
            raise ValueError(f"invalid severity action: {action}")
    for language, settings in config["languages"].items():
        threshold = settings["binary_model"]["threshold"]
        if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
            raise ValueError(f"languages.{language}.binary_model.threshold must be in [0,1]")
        granularity = settings["severity_model"]["granularity"]
        if granularity not in {"coarse", "fine"}:
            raise ValueError(f"languages.{language}.severity_model.granularity must be coarse or fine")
        required = {"low_medium", "high_critical"} if granularity == "coarse" else {"low", "medium", "high", "critical"}
        if settings["severity_model"]["enabled"] and not required <= config["policy"]["severity_actions"].keys():
            raise ValueError(f"policy.severity_actions needs keys: {sorted(required)}")

