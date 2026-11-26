# Operational benchmark results

This directory contains the raw and aggregated outputs from the operational
Java pipeline benchmark rerun with seed `42` on 2026-11-26. The protocol is
in `../BENCHMARK_PROTOCOL.md`; the driver is `../benchmark.py`.

## Recorded execution

```bash
.venv/bin/python pipeline/benchmark.py \
  --samples 30 \
  --seed 42 \
  --output-dir pipeline/benchmark_results
```

For a separate reproduction, use an absent or empty output directory:

```bash
.venv/bin/python pipeline/benchmark.py \
  --samples 30 \
  --seed 42 \
  --output-dir pipeline/benchmark_results_reproduced
```

Prerequisites are the held-out dataset at
`testDatasets/output/java/test.csv`, both checkpoints under
`clusterOperations/bestModels`, Git, GNU `/usr/bin/time`, and the project
installed with `pip install -e 'pipeline[test,benchmark]'`. Verify the model
files with `sha256sum --check pipeline/models.SHA256SUMS`.

## Acceptance result

| Check | Result |
|---|---:|
| Selected methods | 30 |
| Ground-truth clean / vulnerable | 15 / 15 |
| Binary-only / coarse runs | 30 / 30 |
| Valid / invalid runs | 60 / 0 |
| Reports with scanner errors | 0 |
| Samples rejected during extraction | 0 |
| Samples with both modes present | 30 |

Every run scanned exactly one changed method, produced a schema-valid report,
had matching process/report exit codes, and recorded peak resident memory.

## Thesis-ready operational table

Values are per single-method simulated commit. P95 uses linear interpolation
at `(n - 1) * 0.95`.

| Metric | Binary only | Binary + coarse severity |
|---|---:|---:|
| Valid runs | 30 | 30 |
| Median diff discovery | 2.351 ms | 2.346 ms |
| Median Java extraction | 1.232 ms | 1.247 ms |
| Median binary-model load | 2683.689 ms | 2677.572 ms |
| Median Stage 1 inference | 131.685 ms | 130.228 ms |
| Median scanner total | 2822.208 ms | 2819.009 ms |
| P95 scanner total | 2896.414 ms | 3160.460 ms |
| Median process wall time | 3802.405 ms | 3804.564 ms |
| P95 process wall time | 3894.789 ms | 4193.847 ms |
| Median peak RSS | 1082.252 MiB | 1088.521 MiB |
| P95 peak RSS | 1101.660 MiB | 1473.409 MiB |
| Findings | 7 | 7 |
| Observe actions | 0 | 4 |
| Notify actions | 7 | 3 |
| Block actions | 0 | 0 |

Binary-checkpoint loading dominated cold-process latency. Overall median wall
time stayed near 3.80 seconds because the severity checkpoint loads only for
a positive binary prediction.

## Conditional Stage 2 cost

Seven coarse-mode runs reached Stage 2:

| Metric | Result |
|---|---:|
| Median severity-model load | 97.469 ms |
| Median Stage 2 inference | 172.567 ms |
| Median paired wall-time increase | 302.771 ms |
| Median paired peak-RSS increase | 362.277 MiB |

The coarse policy preserved all seven binary findings but routed four
`low_medium` findings to `observe`; three `high_critical` findings remained
`notify`. This is a policy-volume result, not evidence of improved binary
detection.

## Interpretation boundaries

- This is an operational benchmark, not a model-quality evaluation.
- The deliberately balanced sample is unlike naturally imbalanced production
  commits, so 7/30 must not be reported as a production alert rate.
- Only seven runs triggered severity; their Stage 2 statistics are descriptive.
- Each run used a fresh process, but operating-system file caches were not
  cleared.
- Results were measured on an AMD Ryzen 7 PRO 7840U with 16 logical CPUs,
  27.05 GiB RAM, Python 3.10.12, PyTorch 2.14.1, and Transformers 4.57.6.
- GNU `time` measured whole-process peak RSS, not model-only allocation.
- The recorded repository base commit is
  `67753b7c3138a7827f39efc02ddcaba884841427`; the implementation and results
  should be committed together for an immutable replication snapshot.

## Artifact map

- `sample_manifest.csv`: accepted and rejected source rows.
- `selected_samples.json`: compact selected-row identities.
- `runs.csv` and `runs.json`: flattened and complete per-run records.
- `reports/`: the 60 original scanner reports.
- `summary.csv` and `summary.json`: aggregate metrics and validation results.
- `environment.json`: captured environment, checksums, sample count, and seed.

Regenerate summaries without repeating inference with:

```bash
.venv/bin/python pipeline/benchmark.py \
  --output-dir pipeline/benchmark_results \
  --summarize-only
```
