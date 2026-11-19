#!/usr/bin/env python3
"""Check the supplied C/C++ datasets before submitting GPU jobs."""
import csv
from collections import Counter
from pathlib import Path
import argparse

p = argparse.ArgumentParser()
p.add_argument('--data-dir', default='data/megavul_datasets')
args = p.parse_args()
base = Path(args.data_dir)
files = {
    'c_train_balanced_is_vul.csv': 'is_vul_numeric',
    'c_train_balanced_score.csv': 'cvss_score_category',
    'c_train_balanced_severity.csv': 'severity_category',
    'c_train_unbalanced.csv': None,
    'c_validation.csv': None,
    'c_test.csv': None,
}
expected = ('is_vul_numeric', 'cvss_score_category', 'severity_category')
lengths = {k: set() for k in expected}
for filename, _ in files.items():
    path = base / filename
    if not path.is_file():
        raise SystemExit(f'MISSING: {path}')
    counts = Counter()
    with path.open(newline='', encoding='utf-8') as f:
        r = csv.DictReader(f)
        missing = {'abstract_func', *expected} - set(r.fieldnames or [])
        if missing:
            raise SystemExit(f'{path}: missing columns: {sorted(missing)}')
        for linenum, row in enumerate(r, 2):
            counts['rows'] += 1
            for label in expected:
                raw = (row[label] or '').strip().strip('[]').replace(',', ' ')
                try:
                    vals = [int(float(v)) for v in raw.split()]
                except ValueError as e:
                    raise SystemExit(f'{path} row {linenum}: invalid {label}: {row[label]!r}') from e
                if not vals:
                    raise SystemExit(f'{path} row {linenum}: empty {label}')
                lengths[label].add(len(vals))
                if label == 'cvss_score_category':
                    if len(vals) != 10 or sum(vals) != 1 or any(v not in (0, 1) for v in vals):
                        raise SystemExit(f'{path} row {linenum}: expected 10-class one-hot score, got {vals}')
                    counts[f'score_{vals.index(1)}'] += 1
    if not counts['rows']:
        raise SystemExit(f'{path}: no rows')
    print(f'{filename}: {counts["rows"]} rows, score counts = '
          f'{dict(sorted((int(k[6:]), v) for k,v in counts.items() if k.startswith("score_")))}', flush=True)
for label, lens in lengths.items():
    print(f'{label}: vector lengths across datasets = {sorted(lens)}', flush=True)
    if len(lens) != 1:
        raise SystemExit(f'ERROR: inconsistent {label} dimensions across datasets: {lens}')
print('PASS: all six datasets present, score is 10-class one-hot, and label dimensions agree.')
