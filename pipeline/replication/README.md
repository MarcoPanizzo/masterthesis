# Controlled real-model replication fixture

This directory preserves the Java methods used for the first end-to-end local
scan with the real CodeBERT binary and severity checkpoints. The examples are
workflow fixtures: they were deliberately selected to produce stable negative
and positive binary outcomes, so they must not be presented as an unbiased
model evaluation sample.

## Provenance

Both methods come from the held-out Java test split at
`testDatasets/output/java/test.csv`. Their corresponding saved binary
predictions are in
`clusterOperations/bestModels/codebert_java_vul_all/best_model/test_predictions.csv`.

| Fixture | Test row | MegaVul commit | Label | Saved probability | Saved verdict |
|---|---:|---|---:|---:|---|
| `CleanSample.java` | 1878 | `1120bc7e511710b1b774adf29ba47106292365e7` | 0 | 0.030714476 | Negative |
| `VulnerableSample.java` | 4460 | `456752ebc1ef4c0db980cb5b01a0b3cd0a9e0bae` | 1 | 0.66031826 | Positive |

The fixtures wrap the extracted methods in small Java classes so Tree-sitter
can parse them as repository files. Compilation is not required for method
extraction or ML inference. Formatting changes explain the small difference
between the saved vulnerable probability (`0.66031826`) and the observed
pipeline probability (`0.66308025`).

## Recreate the two-commit repository

From the thesis repository root:

```bash
chmod +x pipeline/replication/create_sandbox.sh
pipeline/replication/create_sandbox.sh /tmp/vulnscan-sandbox-replica
```

The first commit contains only the clean baseline. The second commit adds only
the controlled vulnerable method. Obtain the commit identifiers with:

```bash
BASE_SHA=$(git -C /tmp/vulnscan-sandbox-replica rev-parse HEAD~1)
HEAD_SHA=$(git -C /tmp/vulnscan-sandbox-replica rev-parse HEAD)
```

## Run the scanner

```bash
source .venv/bin/activate
vulnscan \
  --repo /tmp/vulnscan-sandbox-replica \
  --config pipeline/.vulnscan.local.yml \
  --base "$BASE_SHA" \
  --head "$HEAD_SHA" \
  --report /tmp/vulnscan-sandbox-replica/local-report.json \
  --no-notify
```

Validate the report contract:

```bash
python - <<'PY'
import json
from jsonschema import validate

with open("pipeline/vulnscan-report.schema.json", encoding="utf-8") as stream:
    schema = json.load(stream)
with open("/tmp/vulnscan-sandbox-replica/local-report.json", encoding="utf-8") as stream:
    report = json.load(stream)

validate(report, schema)
print("Report schema: valid")
PY
```

Compare stable fields with `reference-result.json`: one scanned method, one
finding, a binary probability above `0.47`, the `high_critical` coarse tier,
the `notify` action, exit code zero, and no errors. Exact timing values are not
expected to match across machines.

## Reproduce the container smoke test

Build the image from the thesis repository root, then run it as its non-root
`scanner` user. The supplementary host group permits atomic report creation in
the mounted sandbox, while `safe.directory` is restricted to that one mount:

```bash
docker build -f pipeline/Dockerfile -t vulnscan-java:0.1.0 .

docker run --rm \
  --group-add "$(id -g)" \
  -e GIT_CONFIG_COUNT=1 \
  -e GIT_CONFIG_KEY_0=safe.directory \
  -e GIT_CONFIG_VALUE_0=/workspace \
  -v /tmp/vulnscan-sandbox-replica:/workspace \
  -v "$PWD/pipeline/.vulnscan.example.yml:/config/.vulnscan.yml:ro" \
  vulnscan-java:0.1.0 \
  --repo /workspace \
  --config /config/.vulnscan.yml \
  --base "$BASE_SHA" \
  --head "$HEAD_SHA" \
  --report /workspace/container-report.json \
  --no-notify
```

`container-smoke-test.json` records the verified image properties and stable
result fields from the first successful container run.
