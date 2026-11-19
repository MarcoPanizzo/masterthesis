#!/usr/bin/env python3
"""Validate the six expected CSVs and optionally prepare a tiny GPU smoke-test dataset."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

FILES = {
    'train_balanced_is_vul.csv': 'is_vul_numeric',
    'train_balanced_score.csv': 'cvss_score_category',
    'train_balanced_severity.csv': 'severity_category',
    'train_unbalanced.csv': ('is_vul_numeric', 'cvss_score_category', 'severity_category'),
    'validation.csv': ('is_vul_numeric', 'cvss_score_category', 'severity_category'),
    'test.csv': ('is_vul_numeric', 'cvss_score_category', 'severity_category'),
}

def validate_label(value, name, column):
    if not isinstance(value, str):
        raise ValueError(f'{name}:{column}: label must be a bracketed, space-separated string; got {value!r}')
    value = value.strip()
    if not (value.startswith('[') and value.endswith(']')):
        raise ValueError(f'{name}:{column}: expected label like [1 0], got {value[:80]!r}')
    parsed = np.fromstring(value.strip('[]'), sep=' ', dtype=int)
    if parsed.size == 0:
        raise ValueError(f'{name}:{column}: empty label array')
    return parsed.size


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True, type=Path)
    p.add_argument('--sample-dir', type=Path, default=None)
    p.add_argument('--train-rows', type=int, default=64)
    p.add_argument('--eval-rows', type=int, default=16)
    args = p.parse_args()
    frames = {}
    for filename, required_labels in FILES.items():
        path = args.data_dir / filename
        if not path.is_file():
            raise SystemExit(f'Missing CSV: {path}')
        df = pd.read_csv(path, dtype=str)
        cols = ['abstract_func'] + ([required_labels] if isinstance(required_labels, str) else list(required_labels))
        missing = [col for col in cols if col not in df.columns]
        if missing:
            raise SystemExit(f'{path}: missing columns {missing}; available: {df.columns.tolist()}')
        if df.empty:
            raise SystemExit(f'{path}: empty CSV')
        if df['abstract_func'].isna().any():
            raise SystemExit(f'{path}: null text detected')
        for col in cols[1:]:
            if df[col].isna().any():
                raise SystemExit(f'{path}: null values in {col}')
            sizes = {validate_label(v, filename, col) for v in df[col]}
            if len(sizes) != 1:
                raise SystemExit(f'{path}: inconsistent label vector lengths for {col}: {sizes}')
        frames[filename] = df
        print(f'OK: {filename} {len(df):,} rows; labels: {cols[1:]}', flush=True)
    if args.sample_dir:
        args.sample_dir.mkdir(parents=True, exist_ok=True)
        for filename, df in frames.items():
            n = args.eval_rows if filename in ('validation.csv', 'test.csv') else args.train_rows
            sample = df.sample(n=min(len(df), n), random_state=42)
            sample.to_csv(args.sample_dir / filename, index=False)
            print(f'Sampled {filename}: {len(sample)} rows', flush=True)
    print('CSV validation passed.', flush=True)

if __name__ == '__main__':
    main()
