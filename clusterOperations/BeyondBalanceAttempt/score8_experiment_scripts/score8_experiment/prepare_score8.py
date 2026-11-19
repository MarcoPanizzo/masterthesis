#!/usr/bin/env python3
"""Prepare separate 8-label CVSS CSVs; never modify original 11-class CSVs."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

OLD_CLASSES = (0, 4, 5, 6, 7, 8, 9, 10)
MAPPING = {old: new for new, old in enumerate(OLD_CLASSES)}
FILES = ('train_balanced_score.csv', 'validation.csv', 'test.csv')


def parse_one_hot(value, file, row):
    if not isinstance(value, str):
        raise ValueError(f'{file} row {row}: missing / non-string label: {value!r}')
    v = value.strip()
    if not (v.startswith('[') and v.endswith(']')):
        raise ValueError(f'{file} row {row}: expected bracketed one-hot vector: {v[:70]!r}')
    arr = np.fromstring(v[1:-1], sep=' ', dtype=np.int64)
    if arr.size != 11 or np.any((arr != 0) & (arr != 1)) or arr.sum() != 1:
        raise ValueError(f'{file} row {row}: expected exactly one 1 in 11 binary positions: {v[:70]!r}')
    return int(arr.argmax())


def encode8(new_label):
    x = np.zeros(8, dtype=int)
    x[new_label] = 1
    return '[' + ' '.join(map(str, x)) + ']'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source-dir', type=Path, default=Path('data/megavul_datasets'))
    p.add_argument('--output-dir', type=Path, default=Path('data/megavul_score8'))
    p.add_argument('--verify-only', action='store_true', help='Check already prepared files instead of generating')
    args = p.parse_args()
    if args.source_dir.resolve() == args.output_dir.resolve():
        p.error('Source and output must be DIFFERENT directories')

    if args.verify_only:
        for name in FILES:
            f = args.output_dir / name
            if not f.is_file():
                raise SystemExit(f'Missing prepared file: {f}')
            df = pd.read_csv(f, dtype=str, keep_default_na=False)
            if not len(df) or 'abstract_func' not in df or 'cvss_score_category' not in df:
                raise SystemExit(f'Invalid prepared file: {f}')
            for i, val in enumerate(df['cvss_score_category'], start=2):
                x = np.fromstring(val.strip('[]'), sep=' ', dtype=int)
                if (x.size != 8 or x.sum() != 1 or np.any((x != 0) & (x != 1))
                        or not val.startswith('[') or not val.endswith(']')):
                    raise SystemExit(f'Invalid 8-class label at {f}:{i}: {val}')
            print(f'VERIFIED {f}: {len(df)} rows')
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit = {'mapping_old_to_new': {str(k): v for k, v in MAPPING.items()},
             'excluded_old_classes': [1, 2, 3], 'files': {}}
    for name in FILES:
        source = args.source_dir / name
        if not source.is_file():
            raise SystemExit(f'Input file missing: {source}')
        # dtype=str preserves the non-target columns without inferred numeric transformations.
        df = pd.read_csv(source, dtype=str, keep_default_na=False)
        if df.empty or 'abstract_func' not in df or 'cvss_score_category' not in df:
            raise SystemExit(f'{source}: missing rows or expected columns')
        if df['abstract_func'].eq('').any():
            raise SystemExit(f'{source}: empty abstract_func')
        old = [parse_one_hot(v, name, i) for i, v in enumerate(df['cvss_score_category'], start=2)]
        counts = {str(i): int(old.count(i)) for i in range(11)}
        if name == 'train_balanced_score.csv' and any(v in (1, 2, 3) for v in old):
            raise SystemExit('Balanced score TRAIN unexpectedly contains classes 1–3; review experiment')
        keep = [v in MAPPING for v in old]
        result = df.loc[keep].copy()
        result['cvss_score_category'] = [encode8(MAPPING[v]) for v, k in zip(old, keep) if k]
        target = args.output_dir / name
        if target.exists():
            raise SystemExit(f'Refusing to overwrite existing file: {target}. Move it away if regeneration is intended.')
        result.to_csv(target, index=False)
        audit['files'][name] = {'source_rows': len(df), 'saved_rows': len(result),
                                'excluded_rows': len(df) - len(result), 'old_class_counts': counts}
        print(f'{name}: {len(df)} -> {len(result)} rows; excluded {len(df) - len(result)}', flush=True)
    audit_path = args.output_dir / 'score8_mapping_and_counts.json'
    with audit_path.open('w') as f:
        json.dump(audit, f, indent=2)
    print('Wrote', audit_path)
    print('Original 11-class CSVs were not modified.')

if __name__ == '__main__':
    main()
