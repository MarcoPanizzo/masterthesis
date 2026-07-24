#!/usr/bin/env python3
"""Extract dataset properties from text files containing paper descriptions.

Usage:
    python scripts/extract_dataset_features.py --input-dir path/to/texts --output-json out.json

This script uses heuristics and regexes to pull a broader set of dataset
properties commonly described in papers. It extracts ~10 main properties
per paper (see keys below) and writes a JSON mapping filenames -> properties.

Main extracted properties (approx):
    - dataset_name
    - description
    - size_examples
    - granularity
    - languages
    - weaknesses (CWEs / vulnerability types)
    - annotation_format
    - source_type (real-world / synthetic)
    - availability_urls
    - modalities (what the dataset contains: code, commits, patches, text, binaries)

Optional: license, splits, imbalance, year, confidence
"""
from __future__ import annotations

import argparse
import json
import os
import re
from typing import Dict, List, Optional


COMMON_LANGUAGES = [
    "C++",
    "C#",
    "C",
    "Java",
    "JavaScript",
    "Python",
    "Go",
    "Ruby",
    "PHP",
    "Swift",
    "Kotlin",
]


def first_sentences(text: str, n: int = 2) -> str:
    sents = re.split(r'(?<=[.!?])\s+', text.strip())
    return " ".join(s for s in sents[:n] if s)


def find_numbers_with_units(text: str) -> List[str]:
    patterns = [
        r"(\b[0-9][0-9,]{0,}[0-9]?\b)\s*(?:samples|instances|examples|files|functions|commits|rows|lines|snippets|vulnerabilities|vulns)",
        r"(\b[0-9][0-9,]{0,}[0-9]?\b)\s*(?:entries|observations|records)",
    ]
    found = []
    for p in patterns:
        for m in re.finditer(p, text, flags=re.I):
            found.append(m.group(0))
    return found


def extract_cwes(text: str) -> List[str]:
    cwe = re.findall(r"CWE[-\s]?(\d{1,5})", text, flags=re.I)
    return [f"CWE-{c}" for c in sorted(set(cwe), key=lambda x: int(x))]


def detect_languages(text: str) -> List[str]:
    found = []
    for lang in COMMON_LANGUAGES:
        # match whole word, case-insensitive
        if re.search(r"\b" + re.escape(lang) + r"\b", text, flags=re.I):
            found.append(lang)
    return found


def detect_granularity(text: str) -> Optional[str]:
    patterns = {
        "function": [r"function[- ]level", r"function-level", r"at the function level", r"per function"],
        "file": [r"file[- ]level", r"file-level", r"per file"],
        "line": [r"line[- ]level", r"line-level", r"per line"],
        "commit": [r"commit[- ]level", r"commit-level", r"per commit"],
        "method": [r"method[- ]level", r"method-level"],
        "class": [r"class[- ]level", r"class-level"],
    }
    for key, pats in patterns.items():
        for p in pats:
            if re.search(p, text, flags=re.I):
                return key
    return None


def detect_license(text: str) -> Optional[str]:
    licenses = ["MIT", "Apache", "GPL", "BSD", "CC BY", "CC0", "Proprietary"]
    for lic in licenses:
        if re.search(re.escape(lic), text, flags=re.I):
            return lic
    return None


def extract_urls(text: str) -> List[str]:
    return re.findall(r"https?://\S+", text)


def detect_modalities(text: str) -> List[str]:
    candidates = [
        (r"source code|source-code|code snippets|code samples", "code"),
        (r"commit(s)?|git|repository|github", "commits"),
        (r"function(s)?\b|method(s)?\b", "functions/methods"),
        (r"file(s)?\b|file-level|per file", "files"),
        (r"patch(es)?|diff(s)?", "patches/diffs"),
        (r"binary|executable|bytecode", "binaries"),
        (r"stack trace|crash|log(s)?", "logs/traces"),
        (r"natural language|textual|issue report|bug report", "text/issue reports"),
        (r"abstract syntax tree|AST\b", "ASTs"),
    ]
    found = []
    for pat, label in candidates:
        if re.search(pat, text, flags=re.I):
            found.append(label)
    return found


def detect_splits(text: str) -> Optional[str]:
    if re.search(r"cross[- ]validation|k[- ]fold", text, flags=re.I):
        return "cross-validation"
    if re.search(r"train[\w\s\-/]*test|train/test|train and test|training and test", text, flags=re.I):
        return "train/test"
    if re.search(r"train[\w\s\-/]*val|validation set", text, flags=re.I):
        return "train/validation/test"
    return None


def detect_imbalance(text: str) -> Optional[bool]:
    if re.search(r"imbalanc|long[- ]tail|skew(ed)? distribution|class imbalance", text, flags=re.I):
        return True
    return None


def detect_time_range(text: str) -> Optional[str]:
    m = re.search(r"(19|20)\d{2}\s*(?:to|-)\s*(19|20)\d{2}", text)
    if m:
        return m.group(0)
    return None


def detect_annotation_format(text: str) -> Optional[str]:
    formats = ["JSON", "CSV", "XML", "SARIF", "YAML", "TSV"]
    for f in formats:
        if re.search(r"\b" + re.escape(f) + r"\b", text, flags=re.I):
            return f
    # generic keywords
    if re.search(r"annotat(ed|ion)|labels|ground truth|gold standard", text, flags=re.I):
        return "annotated"
    return None


def extract_dataset_name(text: str, filename: str) -> str:
    # try the title line (first non-empty line)
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if len(line) < 200 and line[0].isupper():
            return line
        break
    # fallback to filename
    return os.path.splitext(os.path.basename(filename))[0]


def extract_year(text: str) -> Optional[str]:
    # return first plausible year (1900-2099) near top
    m = re.search(r"\b(19|20)\d{2}\b", text)
    if m:
        return m.group(0)
    return None


def source_type(text: str) -> Optional[str]:
    if re.search(r"synthetic|generated dataset|artificial", text, flags=re.I):
        return "synthetic"
    if re.search(r"real[- ]?world|real world|open[- ]?source|GitHub|public repository", text, flags=re.I):
        return "real-world"
    return None


def extract_features(text: str, filename: str) -> Dict:
    features: Dict[str, Optional[object]] = {}
    # Core, user-requested set of ~10 properties
    features["dataset_name"] = extract_dataset_name(text, filename)
    features["description"] = first_sentences(text, n=2)
    features["size_examples"] = find_numbers_with_units(text)
    features["granularity"] = detect_granularity(text)
    features["languages"] = detect_languages(text)
    features["weaknesses"] = extract_cwes(text)
    features["annotation_format"] = detect_annotation_format(text)
    features["source_type"] = source_type(text)
    features["availability_urls"] = extract_urls(text)
    features["modalities"] = detect_modalities(text)

    # Optional/extra metadata
    features["license"] = detect_license(text)
    features["year"] = extract_year(text)
    features["splits"] = detect_splits(text)
    features["imbalance"] = detect_imbalance(text)
    features["time_range"] = detect_time_range(text)
    features["notes"] = None

    # crude confidence: fraction of non-empty core features (the first 10)
    core_keys = ["size_examples", "granularity", "languages", "weaknesses", "annotation_format", "source_type", "availability_urls", "modalities"]
    found = sum(1 for k in core_keys if features.get(k))
    features["confidence"] = round(found / len(core_keys), 2)
    return features


def process_directory(input_dir: str) -> Dict[str, Dict]:
    results: Dict[str, Dict] = {}
    for root, _dirs, files in os.walk(input_dir):
        for fn in files:
            if not fn.lower().endswith(".txt"):
                continue
            path = os.path.join(root, fn)
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read()
            except Exception as e:
                print(f"Warning: failed to read {path}: {e}")
                continue
            features = extract_features(text, fn)
            results[fn] = features
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Extract dataset features from paper text files")
    p.add_argument("--input-dir", required=True)
    p.add_argument("--output-json", default="dataset_features.json")
    args = p.parse_args()

    out = process_directory(args.input_dir)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(out)} records to {args.output_json}")


if __name__ == "__main__":
    main()
