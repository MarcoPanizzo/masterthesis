#!/usr/bin/env python3
"""Aggregate extracted dataset properties across the corpus and print a summary.

Run in the same folder as `dataset_features.json` produced earlier.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def top_n(counter, n=10):
    return counter.most_common(n)


def summarize(records):
    totals = len(records)
    counts = {
        'has_size': 0,
        'has_granularity': 0,
        'has_languages': 0,
        'has_weaknesses': 0,
        'has_annotation': 0,
        'has_source': 0,
        'has_urls': 0,
        'has_modalities': 0,
        'has_license': 0,
        'has_splits': 0,
    }

    lang_c = Counter()
    gran_c = Counter()
    weak_c = Counter()
    ann_c = Counter()
    source_c = Counter()
    mod_c = Counter()
    lic_c = Counter()
    splits_c = Counter()
    imbalance_yes = 0
    time_ranges = Counter()

    for fn, rec in records.items():
        if rec.get('size_examples'):
            counts['has_size'] += 1
        if rec.get('granularity'):
            counts['has_granularity'] += 1
            gran_c.update([rec.get('granularity')])
        if rec.get('languages'):
            counts['has_languages'] += 1
            lang_c.update(rec.get('languages'))
        if rec.get('weaknesses'):
            counts['has_weaknesses'] += 1
            weak_c.update(rec.get('weaknesses'))
        if rec.get('annotation_format'):
            counts['has_annotation'] += 1
            ann_c.update([rec.get('annotation_format')])
        if rec.get('source_type'):
            counts['has_source'] += 1
            source_c.update([rec.get('source_type')])
        if rec.get('availability_urls'):
            counts['has_urls'] += 1
        if rec.get('modalities'):
            counts['has_modalities'] += 1
            mod_c.update(rec.get('modalities'))
        if rec.get('license'):
            counts['has_license'] += 1
            lic_c.update([rec.get('license')])
        if rec.get('splits'):
            counts['has_splits'] += 1
            splits_c.update([rec.get('splits')])
        if rec.get('imbalance'):
            imbalance_yes += 1
        if rec.get('time_range'):
            time_ranges.update([rec.get('time_range')])

    summary = {
        'total_papers': totals,
        'counts': counts,
        'top_languages': top_n(lang_c, 15),
        'granularity_distribution': top_n(gran_c, 10),
        'top_weaknesses': top_n(weak_c, 20),
        'annotation_formats': top_n(ann_c, 10),
        'source_types': top_n(source_c, 10),
        'modalities': top_n(mod_c, 20),
        'licenses': top_n(lic_c, 10),
        'splits': top_n(splits_c, 10),
        'imbalance_mentions': imbalance_yes,
        'time_ranges': top_n(time_ranges, 10),
    }
    return summary


def print_summary(s):
    print(f"Total papers: {s['total_papers']}")
    print("\nCounts (papers mentioning property):")
    for k, v in s['counts'].items():
        print(f" - {k}: {v}")

    def p(title, items):
        print(f"\n{title}:")
        for k, v in items:
            print(f"  - {k}: {v}")

    p('Top languages', s['top_languages'])
    p('Granularity distribution', s['granularity_distribution'])
    p('Top weaknesses (CWEs)', s['top_weaknesses'])
    p('Annotation formats', s['annotation_formats'])
    p('Source types', s['source_types'])
    p('Modalities', s['modalities'])
    p('Licenses', s['licenses'])
    p('Splits', s['splits'])
    print(f"\nPapers mentioning class imbalance: {s['imbalance_mentions']}")
    p('Time ranges found', s['time_ranges'])


def main():
    path = 'dataset_features.json'
    records = load(path)
    summary = summarize(records)
    print_summary(summary)
    # also write a JSON summary
    from pathlib import Path
    Path('aggregate_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\nWrote aggregate_summary.json')


if __name__ == '__main__':
    main()
