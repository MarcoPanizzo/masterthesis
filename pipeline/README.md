# ML Vulnerability Pipeline

This directory contains the executable implementation of the design in
`gitlab_ci_cd_ml_vulnerability_pipeline_design_specification.md`. It scans only changed Java
methods, runs the thesis binary model, optionally cascades positives through the four-class
severity model, applies repository policy, writes a JSON artifact, and can update GitLab Merge
Requests and Issues.

## Layout

- `vulnscan/`: scanner layers and CLI.
- `templates/vulnscan.yml`: reusable GitLab CI/CD component.
- `.vulnscan.example.yml`: repository configuration example.
- `vulnscan-report.schema.json`: artifact contract.
- `Dockerfile`: shared runtime image; derive a Java image that adds the checkpoints.
- `benchmark.py`: reproducible operational benchmark driver.
- `BENCHMARK_PROTOCOL.md`: frozen sampling and measurement protocol.
- `benchmark_results/`: preserved raw runs, summaries, and reproduction notes.
- `benchmark_visualizations.ipynb`: executable notebook for the benchmark figures.
- `benchmark_figures/`: thesis-ready PNG and PDF exports from the notebook.
- `THESIS_IMPLEMENTATION_AND_RESULTS.md`: thesis-ready Phase 5 chapter draft.
- `PHASE5_EVIDENCE_INDEX.md`: evidence provenance and final screenshot checklist.
- `tests/`: unit and optional model-parity tests.

## Included thesis models

The downloaded model collection remains in its canonical training-artifact location,
`clusterOperations/bestModels`, rather than being duplicated into this directory. The pipeline uses:

| Stage | Checkpoint | Saved task |
|---|---|---|
| Binary Java detection | `codebert_java_vul_all/best_model` | `single_vul` |
| Java severity | `codebert_java_severity_vulnerable/best_model` | `single_severity_vuln` |

The binary checkpoint metadata records the calibrated threshold `0.47`. The severity checkpoint
records the vulnerable-only class order Low, Medium, High, Critical. `models.SHA256SUMS` pins the
encoder and custom-head files used for replication. Verify them from the repository root with:

```bash
sha256sum --check pipeline/models.SHA256SUMS
```

The other CodeBERT C/C++ and RoBERTa checkpoints are retained as experimental comparison artifacts,
but are not copied into the Java pipeline image.

## Checkpoint compatibility

The adapter loads the existing `SingleHeadModel` checkpoint format from
`clusterOperations/dual_head_training/dual_head_common.py`:

- binary: `single_vul` (`single_head.pt` plus encoder/tokenizer files);
- severity: `single_severity_vuln`, with output order Low, Medium, High, Critical.

The checkpoint directories configured in `.vulnscan.yml` must contain all files written by
`SingleHeadModel.save_checkpoint`. Models are loaded on CPU and run under
`torch.inference_mode()`.

## Local setup and smoke test

From the repository root:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e 'pipeline[test]'
cp pipeline/.vulnscan.example.yml .vulnscan.yml
vulnscan --repo . --base HEAD~1 --head HEAD --no-notify
```

For this repository, use the ready-made local configuration that points directly to the downloaded
checkpoints:

```bash
vulnscan --repo . --config pipeline/.vulnscan.local.yml \
  --base HEAD~1 --head HEAD --report pipeline/local-report.json --no-notify
```

The report is written to `vulnscan-report.json`. Use `--no-notify` for local runs. If no supported
file changed, the scanner exits before importing PyTorch or loading a checkpoint.

Run the dependency-light unit suite without installing the package:

```bash
PYTHONPATH=pipeline python3 -m unittest discover -s pipeline/tests -v
```

To compare production tokenization with the training helper using a real checkpoint:

```bash
VULNSCAN_TEST_CHECKPOINT=/models/java/codebert_binary/best_model \
  PYTHONPATH=pipeline python3 -m unittest pipeline.tests.test_tokenization_parity -v
```

## Docker image

The supplied Dockerfile builds the Java runtime from the repository root and copies only the two
selected CodeBERT Java checkpoints. The root `.dockerignore` prevents the remaining model variants
and research data from being sent as Docker build context:

```bash
docker build -f pipeline/Dockerfile -t vulnscan-java:0.1.0 .
```

The image installs PyTorch from the official CPU-only wheel index before
installing the scanner package. The default version can be overridden for a
controlled rebuild:

```bash
docker build \
  --build-arg TORCH_VERSION=2.14.1 \
  -f pipeline/Dockerfile \
  -t vulnscan-java:0.1.0 .
```

After building, verify that no CUDA runtime is active. Because the image has a
`vulnscan` entrypoint, override it for this diagnostic command:

```bash
docker run --rm --entrypoint python vulnscan-java:0.1.0 -c \
  'import torch; print(torch.__version__); print(torch.cuda.is_available())'
```

The version should contain `+cpu` and CUDA availability should be `False`.

Pin the resulting immutable image tag or digest in `templates/vulnscan.yml`. Model weights are large
binary artifacts, so use Git LFS or an external artifact release if this repository will be cloned by
other researchers. Never store API tokens in the image or repository.

## GitLab integration

Copy `.vulnscan.example.yml` to the target repository as `.vulnscan.yml`, publish this directory as
a GitLab CI/CD component project, and include it from the target `.gitlab-ci.yml`:

```yaml
include:
  - component: gitlab.example.com/security/vulnscan/vulnscan@0.1.0
    inputs:
      image: registry.example.com/security/vulnscan-java:0.1.0
```

For MR comments or Issues, add a masked Project Access Token named
`VULNSCAN_GITLAB_TOKEN` with `api` scope and Developer role. A webhook URL is read indirectly from
the variable named by `notifications.webhook_url_env`; it is never stored in the JSON report.

## Recommended test progression

1. **Unit tests on every commit.** Exercise diff parsing, configuration rejection, coarse/fine
   aggregation, all policy actions, exit precedence, report serialization, and Markdown rendering.
2. **Checkpoint contract test.** Run the optional tokenization parity test against both real
   checkpoints. Add a small frozen set of methods and compare probabilities to `evaluate.py` within
   a tight numeric tolerance.
3. **Synthetic repository integration test.** Create two commits containing an unchanged method, a
   changed method, an overloaded method, a constructor, malformed Java, a rename, and a non-Java
   edit. Confirm only overlapping methods appear and validate the report with
   `vulnscan-report.schema.json`.
4. **Mock API tests.** Simulate no existing MR note, an existing marker note, an existing issue
   fingerprint, HTTP 429, HTTP 500, and timeout behavior. Check both `fail_mode: open` and `closed`.
5. **GitLab sandbox matrix.** Test disabled, empty diff, binary-only notify, coarse severity observe,
   high/critical block, and a follow-up fix that updates the same MR note. Keep policies non-blocking
   until the observed false-positive rate is acceptable.
6. **Historical replay evaluation.** Replay held-out vulnerable and benign Java commits. Archive each
   report and measure latency, peak RAM, truncation rate, alerts per MR, block rate, end-to-end
   precision/recall/F1/PR-AUC/MCC, and coarse high/critical recall.

The first live rollout should use `fail_mode: open`, `low_medium: observe`, and
`high_critical: notify`. Enabling `block` is an enforcement decision and should follow sandbox
measurement, especially given the model's current precision.

## Operational benchmark

The frozen benchmark compares binary-only scanning with binary plus coarse
severity on the same 30 held-out Java methods. It uses 15 clean and 15
vulnerable ground-truth rows, seed `42`, a fresh scanner process for
every sample/mode pair, and GNU `time` for peak resident memory. Read
`BENCHMARK_PROTOCOL.md` before interpreting the results: the sample is
deliberately balanced and is not an estimate of production alert prevalence.

Install the benchmark validation dependency with the project:

```bash
. .venv/bin/activate
pip install -e 'pipeline[test,benchmark]'
```

The held-out dataset must exist at `testDatasets/output/java/test.csv`, and the
two selected checkpoints must remain under `clusterOperations/bestModels`.
Verify the model artifacts before running:

```bash
sha256sum --check pipeline/models.SHA256SUMS
```

Run a selection-only check without loading a model:

```bash
python pipeline/benchmark.py \
  --samples 30 \
  --seed 42 \
  --selection-only \
  --output-dir /tmp/vulnscan-benchmark-selection
```

Run the complete benchmark into a new output directory:

```bash
python pipeline/benchmark.py \
  --samples 30 \
  --seed 42 \
  --output-dir pipeline/benchmark_results_reproduced
```

The output directory must be empty or absent so an earlier result set cannot
be overwritten accidentally. Regenerate summaries for an existing completed
run without repeating inference:

```bash
python pipeline/benchmark.py \
  --output-dir pipeline/benchmark_results \
  --summarize-only
```

The recorded run and a thesis-ready interpretation are in
`benchmark_results/README.md`. Exact timings vary with CPU load, filesystem
caching, package versions, and hardware; compare the structure and trends as
well as the raw values.

Generate the thesis figures from the preserved results with:

```bash
pip install -e 'pipeline[visualization]'
MPLCONFIGDIR=/tmp/vulnscan-matplotlib \
  jupyter nbconvert --to notebook --execute --inplace \
  pipeline/benchmark_visualizations.ipynb
```

The notebook exports `stage_latency_breakdown` and `memory_alert_routing` as
both 300-DPI PNG files and vector PDF files under `pipeline/benchmark_figures/`.
