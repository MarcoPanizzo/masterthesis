# Operational benchmark results

This directory preserves the raw and aggregated outputs from the operational
Java pipeline benchmark executed on 2026-11-26. The benchmark protocol is in
`../BENCHMARK_PROTOCOL.md`; the driver is `../benchmark.py`.

## Recorded execution

```bash
.venv/bin/python pipeline/benchmark.py \
  --samples 30 \
  --seed 20261126 \
  --output-dir pipeline/benchmark_results
```

The output directory must be empty or absent for a new run. To reproduce the
experiment without replacing these artifacts, use a different destination:

```bash
.venv/bin/python pipeline/benchmark.py \
  --samples 30 \
  --seed 20261126 \
  --output-dir pipeline/benchmark_results_reproduced
```

Prerequisites:

- `testDatasets/output/java/test.csv` is present;
- the selected binary and severity checkpoints are present under
  `clusterOperations/bestModels`;
- the environment has Git and GNU `/usr/bin/time`;
- the project is installed with `pip install -e 'pipeline[test,benchmark]'`;
- `sha256sum --check pipeline/models.SHA256SUMS` succeeds.

The held-out dataset file has SHA-256
`af88ba3e2eb7421eb21be5c47459a1d08af9360ee00cb0ccb684830adc5e86b3`.
The four selected model artifacts and their expected checksums are recorded in
`summary.json`; all four were verified successfully after the run.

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
Binary decisions and positive probabilities were identical between paired
modes. The first mode was balanced across the sample: each mode ran first 15
times.

## Thesis-ready operational table

Values are per single-method simulated commit. P95 uses linear interpolation
at `(n - 1) * 0.95`.

| Metric | Binary only | Binary + coarse severity |
|---|---:|---:|
| Valid runs | 30 | 30 |
| Median diff discovery | 2.354 ms | 2.337 ms |
| Median Java extraction | 1.348 ms | 1.276 ms |
| Median binary-model load | 2687.710 ms | 2679.070 ms |
| Median Stage 1 inference | 111.136 ms | 109.851 ms |
| Median scanner total | 2830.855 ms | 2821.643 ms |
| P95 scanner total | 2949.749 ms | 3135.261 ms |
| Median process wall time | 3824.513 ms | 3822.939 ms |
| P95 process wall time | 3984.002 ms | 4144.926 ms |
| Median peak RSS | 1076.586 MiB | 1085.713 MiB |
| P95 peak RSS | 1108.706 MiB | 1463.005 MiB |
| Findings | 4 | 4 |
| Observe actions | 0 | 1 |
| Notify actions | 4 | 3 |
| Block actions | 0 | 0 |

The binary checkpoint load dominated cold-process latency: its median was
about 2.68 seconds, compared with roughly 0.11 seconds for Stage 1 inference.
Overall median wall time was about 3.82 seconds in both modes because the
severity model loaded only after a positive binary prediction.

## Conditional Stage 2 cost

Four of the 30 coarse-mode runs reached Stage 2. For those four runs:

| Metric | Result |
|---|---:|
| Median severity-model load | 98.498 ms |
| Median Stage 2 inference | 169.776 ms |
| Median paired wall-time increase | 198.781 ms |
| Median paired peak-RSS increase | 366.631 MiB |

The coarse policy preserved all four binary findings but routed one
`low_medium` result to `observe`; the other three `high_critical` results
remained `notify`. This demonstrates policy-volume reduction, not improved
binary detection.

## Interpretation boundaries

- This is an operational benchmark, not a model-quality evaluation.
- The sample is deliberately balanced, whereas the held-out dataset and real
  production commits are imbalanced. The observed 4/30 finding count must not
  be reported as a production alert rate.
- Only four runs triggered severity, so conditional Stage 2 statistics are
  descriptive and have substantial uncertainty.
- Every run used a fresh process, but operating-system file caches were not
  cleared. This reflects a shared-runner style environment rather than a
  strict cold-disk benchmark.
- Results come from one machine: AMD Ryzen 7 PRO 7840U, 16 logical CPUs,
  27.05 GiB RAM, Python 3.10.12, PyTorch 2.14.1, and Transformers 4.57.6.
- Peak RSS covers the scanner process as measured by GNU `time`; it is not a
  model-only allocation measurement.
- The recorded repository base commit is
  `67753b7c3138a7827f39efc02ddcaba884841427`. The benchmark implementation
  and result artifacts were working-tree additions at execution time and must
  be committed together for an immutable replication snapshot.

## Artifact map

- `sample_manifest.csv`: accepted/rejected source rows, fixture names, labels,
  commit IDs, and source hashes.
- `selected_samples.json`: compact selected-row identity list.
- `runs.csv`: flattened per-run values for statistics and plotting.
- `runs.json`: complete run records, commands, reports, stdout, and stderr.
- `reports/`: the 60 original scanner JSON artifacts.
- `summary.csv`: tidy per-mode metrics, alert totals, overall paired deltas,
  and Stage-2-triggered paired deltas.
- `summary.json`: hierarchical statistics and execution environment.
- `environment.json`: environment captured when the benchmark began.

Regenerate only the aggregate files after changing summary code with:

```bash
.venv/bin/python pipeline/benchmark.py \
  --output-dir pipeline/benchmark_results \
  --summarize-only
```
