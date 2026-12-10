# MegaVul vulnerability and CVSS training

This pipeline jointly trains vulnerability detection and normalized CVSS regression with RoBERTa and CodeBERT. It is archived in this repository under `clusterOperations/dual_head_training`, but the files are intended to be uploaded directly into a cluster project named `megavul_training`.

## Cluster layout

```text
megavul_training/
├── train.py
├── evaluate.py
├── dual_head_common.py
├── run_dual_head.sh
├── dual_head_smoke.sbatch
├── dual_head_full.sbatch
├── run_single_task_ablation.sh
├── single_task_ablation_smoke.sbatch
├── single_task_ablation_full.sbatch
├── requirements.txt
├── logs/
├── data/
│   ├── c_cpp/
│   │   ├── train.csv
│   │   ├── val.csv
│   │   └── test.csv
│   └── java/
│       ├── train.csv
│       ├── val.csv
│       └── test.csv
└── .venv/                         # created on the cluster
```

The scripts, `data`, `.venv`, cache, and result directories are therefore all contained in `megavul_training`.

## Environment and smoke test

Log into the cluster and enter the project directory:

```bash
cd /path/to/megavul_training
module load cuda/12.6.2-gcc-12.1.0
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# The V100 requires compute capability 7.0. The generic CUDA 13.2 wheel omits it.
python -m pip install torch==2.7.1+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
mkdir -p logs
sbatch dual_head_smoke.sbatch
```

PyTorch is deliberately installed separately rather than listed as a generic dependency in `requirements.txt`. Verify the wheel before submission:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.get_arch_list())"
```

The architecture list must contain `sm_70` for a Tesla V100. CUDA may report as unavailable on a login node with no allocated GPU, but the Slurm runner repeats the architecture check inside the GPU job. It also loads `cuda/12.6.2-gcc-12.1.0` before activating `.venv`, keeping the module aligned with the `cu126` wheel.

The smoke array runs all four configurations on small samples and writes to `results_dual_head_smoke`. All Slurm output and error files are written under `logs/`. Slurm does not create this directory automatically, so run `mkdir -p logs` before the first submission. Check the jobs with:

```bash
squeue -u "$USER"
sacct -j JOB_ID --format=JobID,JobName,State,Elapsed,ExitCode
tail -f logs/dual_smoke_JOB_ID_0.out
```

Array mapping:

| Task | Model | Dataset |
|---:|---|---|
| 0 | CodeBERT | C/C++ |
| 1 | CodeBERT | Java |
| 2 | RoBERTa | C/C++ |
| 3 | RoBERTa | Java |

At most two array tasks run concurrently.

## Full training

After all smoke tasks succeed:

```bash
sbatch dual_head_full.sbatch
```

Full outputs go to `results_dual_head/{codebert,roberta}_{c_cpp,java}`. Each output contains `training_history.json` and a `best_model` directory with the encoder, tokenizer, dual heads, training configuration, calibrated `inference_config.json`, and `test_results.json`.

## Direct commands

Normally the Slurm array runs these automatically. Equivalent training commands inside a GPU allocation are:

```bash
python train.py --data_dir data/c_cpp --model_name microsoft/codebert-base --output_dir results_dual_head/codebert_c_cpp --epochs 5 --batch_size 32 --lr 2e-5 --weight_decay 0.01 --score_loss_weight 1.0 --seed 42
python train.py --data_dir data/java --model_name microsoft/codebert-base --output_dir results_dual_head/codebert_java --epochs 5 --batch_size 32 --lr 2e-5 --weight_decay 0.01 --score_loss_weight 1.0 --seed 42
python train.py --data_dir data/c_cpp --model_name roberta-base --output_dir results_dual_head/roberta_c_cpp --epochs 5 --batch_size 32 --lr 2e-5 --weight_decay 0.01 --score_loss_weight 1.0 --seed 42
python train.py --data_dir data/java --model_name roberta-base --output_dir results_dual_head/roberta_java --epochs 5 --batch_size 32 --lr 2e-5 --weight_decay 0.01 --score_loss_weight 1.0 --seed 42
```

Evaluation commands follow the same layout:

```bash
python evaluate.py --data_dir data/c_cpp --model_dir results_dual_head/codebert_c_cpp/best_model --batch_size 32 --seed 42
python evaluate.py --data_dir data/java --model_dir results_dual_head/codebert_java/best_model --batch_size 32 --seed 42
python evaluate.py --data_dir data/c_cpp --model_dir results_dual_head/roberta_c_cpp/best_model --batch_size 32 --seed 42
python evaluate.py --data_dir data/java --model_dir results_dual_head/roberta_java/best_model --batch_size 32 --seed 42
```

Training uses V100-compatible FP16, 10% linear warmup, linear decay, and gradient clipping. Evaluation calibrates the vulnerability threshold only on validation and evaluates test once.

## Optional path overrides

No absolute path is embedded. The runner derives `PROJECT_ROOT` and `PIPELINE_DIR` from the location of `run_dual_head.sh`. Its defaults are:

| Variable | Default |
|---|---|
| `PROJECT_ROOT` | directory containing `run_dual_head.sh` |
| `PIPELINE_DIR` | `$PROJECT_ROOT` |
| `DATA_ROOT` | `$PROJECT_ROOT/data` |
| `RESULT_ROOT` | `$PROJECT_ROOT/results_dual_head` |
| `VENV_PATH` | `$PROJECT_ROOT/.venv` |
| `HF_HOME` | `$PROJECT_ROOT/.cache/huggingface` |
| `CUDA_MODULE` | `cuda/12.6.2-gcc-12.1.0` |

Override a location only if necessary:

```bash
sbatch --export=ALL,DATA_ROOT=/path/to/data,RESULT_ROOT=/scratch/user/results,VENV_PATH=/path/to/venv dual_head_full.sbatch
```

If the module name later changes, override it with `--export=ALL,CUDA_MODULE=cuda/12.4`. Other supported overrides are `TRAIN_EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE`, `WEIGHT_DECAY`, `SCORE_LOSS_WEIGHT`, and `SEED`.

## Repairing an incompatible PyTorch installation

If a log reports `no kernel image is available for execution on the device` and says that the wheel supports `sm_75` but not `sm_70`, replace that wheel inside the environment:

```bash
cd /path/to/megavul_training
module load cuda/12.6.2-gcc-12.1.0
source .venv/bin/activate
python -m pip uninstall -y torch
python -m pip install torch==2.7.1+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

Then submit `dual_head_smoke.sbatch` again. Existing incomplete smoke directories may be reused; no valid checkpoint was produced by a run that failed before its first training batch.

## Stage 2: single-target ablation

`train.py` and `evaluate.py` support four task modes:

| Task | Output and objective | Best-checkpoint metric |
|---|---|---|
| `multitask` | Original vulnerability + masked CVSS heads | Validation F1 at 0.5 |
| `single_vul` | One binary vulnerability head | Validation F1 at 0.5 |
| `single_score` | One sigmoid-bounded CVSS regression head | Validation MAE (minimum) |
| `single_severity` | One five-class severity head | Validation Macro-F1 |

`multitask` remains the default and retains the original `dual_heads.pt` checkpoint format. Single-target models use `single_head.pt`. Score and severity modes dynamically filter `score_mask == 1`; `--vulnerable_only` additionally requires `is_vul == 1` and changes severity to four contiguous classes. Loss weighting is controlled explicitly with `--balance_strategy` and never modifies a CSV.

### Run all single-target experiments

First run the 12-task smoke array:

```bash
cd /path/to/megavul_training
mkdir -p logs
sbatch single_task_ablation_smoke.sbatch
```

After all tasks complete successfully:

```bash
sbatch single_task_ablation_full.sbatch
```

The array mapping is:

| IDs | Encoder | Language | Tasks in order |
|---:|---|---|---|
| 0–2 | CodeBERT | C/C++ | vulnerability, score, severity |
| 3–5 | CodeBERT | Java | vulnerability, score, severity |
| 6–8 | RoBERTa | C/C++ | vulnerability, score, severity |
| 9–11 | RoBERTa | Java | vulnerability, score, severity |

Full outputs are written under `results_single_task/`, for example:

```text
results_single_task/codebert_c_cpp_single_vul/
results_single_task/codebert_c_cpp_single_score/
results_single_task/codebert_c_cpp_single_severity/
```

### Export all ablation results to CSV

After the 12 runs finish, combine their test metrics into one CSV with:

```bash
python export_results_csv.py \
  --results_dir results_single_task \
  --output results_single_task/results_summary.csv \
  --expected_runs 12
```

The script recursively discovers `test_results.json` files, creates one row per
run, and flattens nested metric names into columns such as
`binary_detection.f1` and `score_regression.vulnerable_only.mae_cvss_0_10`.
Lists such as confusion matrices are stored as compact JSON inside one CSV
cell. `--expected_runs 12` is optional, but is recommended because it prevents
an incomplete job array from silently producing a partial summary.

### Exact direct commands

The following template runs one configuration; replace the model, language, task, and output name for the other combinations:

```bash
python train.py \
  --task single_vul \
  --data_dir data/c_cpp \
  --model_name microsoft/codebert-base \
  --output_dir results_single_task/codebert_c_cpp_single_vul \
  --epochs 5 --batch_size 32 --lr 2e-5 --weight_decay 0.01 --seed 42

python evaluate.py \
  --task single_vul \
  --data_dir data/c_cpp \
  --model_dir results_single_task/codebert_c_cpp_single_vul/best_model \
  --batch_size 32 --seed 42
```

The complete experiment matrix is:

```text
models:    microsoft/codebert-base, roberta-base
languages: c_cpp, java
tasks:     single_vul, single_score, single_severity
```

Evaluation automatically reads the saved task from `best_model/inference_config.json`; passing `--task` explicitly provides an additional consistency check.

## Vulnerable-only CVSS pilot: CodeBERT on C/C++

This pilot tests whether CodeBERT can predict CVSS scores after vulnerability
status is already known. It trains and evaluates only on rows satisfying
`is_vul == 1` and `score_mask == 1`. The preparation notebook filters each
existing split independently; it does not pool or re-split samples.

Run the final **Vulnerable-only CVSS regression splits** cell in
`testDatasets/megavul_roberta_codebert_preparation.ipynb`. It writes these
additional files alongside the existing dataset directories:

```text
testDatasets/output/vuln_only_c_cpp_train.csv
testDatasets/output/vuln_only_c_cpp_val.csv
testDatasets/output/vuln_only_c_cpp_test.csv
testDatasets/output/vuln_only_java_train.csv
testDatasets/output/vuln_only_java_val.csv
testDatasets/output/vuln_only_java_test.csv
```

For the initial C/C++ pilot, upload only the first three files to the cluster's
`megavul_training/data/` directory. Upload the updated Python/shell/Slurm files,
then submit the one-GPU smoke job:

```bash
cd /path/to/megavul_training
mkdir -p logs
sbatch vuln_only_score_smoke.sbatch
```

Confirm successful completion and inspect its result:

```bash
sacct -j JOB_ID --format=JobID,JobName,State,Elapsed,ExitCode
grep -HnE "Traceback|ERROR|Exception|CUDA error|out of memory" logs/vuln_score_smoke_JOB_ID.err
cat results_vuln_only_score/codebert_c_cpp_single_score/best_model/test_results.json
```

The error scan should print nothing and Slurm should report `COMPLETED 0:0`.
The smoke metrics are only a functional check. If it succeeds, submit:

```bash
sbatch vuln_only_score_full.sbatch
```

The full result is written to:

```text
results_vuln_only_score/codebert_c_cpp_single_score/best_model/test_results.json
```

It reports vulnerable-only test MAE/RMSE on normalized and native CVSS scales,
plus constant mean and median baselines fitted from the training-score
distribution. The model should be compared with those baselines before more
encoder/language combinations are scheduled.

Both the explicit CSV files and the loader enforce the vulnerable-only rule.
For reproducibility, the checkpoint metadata records the exact train and
validation paths, sample counts, seed, optimizer settings, and selected epoch.

### Expanded evaluation of the frozen score checkpoint

After the full pilot has trained, upload the updated `evaluate.py`,
`requirements.txt`, and `vuln_only_score_evaluate.sbatch`. Install the added
SciPy dependency once:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Submit evaluation only—this does not call `train.py` or modify the checkpoint:

```bash
mkdir -p logs
sbatch vuln_only_score_evaluate.sbatch
```

On completion, download both:

```text
results_vuln_only_score/codebert_c_cpp_single_score/best_model/test_results.json
results_vuln_only_score/codebert_c_cpp_single_score/best_model/test_predictions.csv
```

Place them locally in:

```text
clusterOperations/visualization/results/vuln_only_score/
```

Then open `clusterOperations/visualization/vulnerable_score_evaluation.ipynb`
and run all cells. It creates numerical tables and six publication-resolution
figures under `clusterOperations/visualization/figures/vuln_only_score/`.

## Complete the vulnerable-only unbalanced matrix

The completed CodeBERT C/C++ score run is retained as the first unbalanced
vulnerable-only result. The remaining seven runs use the same hyperparameters
and no score-bin sampling, oversampling, regression weighting, or severity
class weighting. `single_severity_vuln` is a separate four-class task with
class order `Low, Medium, High, Critical`; the earlier five-class severity
experiment is unchanged.

Array mapping:

| ID | Encoder | Language | Task |
|---:|---|---|---|
| 0 | CodeBERT | C/C++ | four-class severity |
| 1 | CodeBERT | Java | score regression |
| 2 | CodeBERT | Java | four-class severity |
| 3 | RoBERTa | C/C++ | score regression |
| 4 | RoBERTa | C/C++ | four-class severity |
| 5 | RoBERTa | Java | score regression |
| 6 | RoBERTa | Java | four-class severity |

Upload the updated `dual_head_common.py`, `train.py`, `evaluate.py`, and
`requirements.txt`, plus:

```text
run_vuln_only_unbalanced.sh
vuln_only_unbalanced_smoke.sbatch
vuln_only_unbalanced_full.sbatch
```

Ensure all six `vuln_only_{language}_{split}.csv` files are directly under
`megavul_training/data/`. Submit the smoke array first:

```bash
cd /path/to/megavul_training
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p logs
sbatch vuln_only_unbalanced_smoke.sbatch
```

After all seven tasks report `COMPLETED 0:0` and the error scan is empty:

```bash
sacct -j JOB_ID --format=JobID,JobName,State,Elapsed,ExitCode
grep -HnE "Traceback|ERROR|Exception|CUDA error|out of memory" logs/vuln_unbal_smoke_JOB_ID_*.err
find results_vuln_only_unbalanced -name test_results.json -print
find results_vuln_only_unbalanced -name test_predictions.csv -print
```

Each `find` command should list seven files. Then submit:

```bash
sbatch vuln_only_unbalanced_full.sbatch
```

Full results are stored in `results_vuln_only_unbalanced/`. Every task writes
`test_predictions.csv`; severity runs report macro/weighted F1, accuracy,
MCC, quadratic weighted kappa, within-one-band accuracy, per-class metrics,
and the four-by-four confusion matrix. All runs use seed 42 unless overridden.

If training finished before the unified prediction export was added, upload
the updated evaluator plus `evaluate_vuln_only_unbalanced.sh` and
`vuln_only_unbalanced_evaluate.sbatch`, then run:

```bash
sbatch vuln_only_unbalanced_evaluate.sbatch
```

This array opens the seven existing `best_model` checkpoints and performs only
inference/evaluation. It never invokes `train.py`. Existing model weights and
training histories are untouched; `test_results.json` is expanded and
`test_predictions.csv` is created or replaced.

## Unified evaluation outputs

`evaluate.py` uses the checkpoint task metadata and supports all training modes,
independently of whether the training data were naturally imbalanced, weighted,
sampled, or otherwise balanced. Every run writes the same two artifact names:

```text
best_model/test_results.json
best_model/test_predictions.csv
```

The CSV schema is task-specific:

- `multitask`: vulnerability probability/decision, true and predicted CVSS,
  derived severity, and the combined High/Critical blocking decision.
- `single_vul`: true label, calibrated probability, threshold, prediction,
  and correctness.
- `single_score`: true/predicted normalized and native CVSS, residuals, derived
  severity, and High/Critical decisions.
- `single_severity` and `single_severity_vuln`: true/predicted class IDs and
  names, per-class probabilities, confidence, correctness, and ordinal class
  distance.

The JSON contains comprehensive task metrics and training-derived baselines.
Binary tasks include calibration-independent ranking metrics, operating-point
metrics, MCC, balanced accuracy, specificity, NPV, Brier score, and the full
confusion matrix. Score tasks include regression errors, baselines,
correlations, R-squared, derived severity/gate metrics, and commit-level
bootstrap intervals. Severity tasks include probability quality, ordinal and
nominal metrics, per-class results, confusion matrices, and a training-majority
baseline.

Existing checkpoints can be evaluated again without retraining. For a
directory-layout checkpoint use:

```bash
python evaluate.py --data_dir data/c_cpp \
  --model_dir results_dual_head/codebert_c_cpp/best_model \
  --batch_size 32 --seed 42
```

For vulnerable-only explicit files use:

```bash
python evaluate.py \
  --train_file data/vuln_only_c_cpp_train.csv \
  --val_file data/vuln_only_c_cpp_val.csv \
  --test_file data/vuln_only_c_cpp_test.csv \
  --model_dir results_vuln_only_unbalanced/codebert_c_cpp_severity/best_model \
  --batch_size 32 --seed 42
```

The task normally comes from `inference_config.json` or `training_config.json`.
Passing `--task` is optional and acts as a consistency check.

## Cohesive unweighted versus focal single-task comparison

This comparison does not include or change the dual-head model. The audit and
loss definitions are recorded in `SINGLE_TASK_COMPARISON_PLAN.md`.

Training supports:

```text
--balance_strategy unweighted|weighted|focal
--vulnerable_only
--focal_gamma 2.0
--focal_epsilon 0.001
```

`unweighted` disables positive/class/sample weights. `weighted` preserves the
historical square-root positive/class weights. `focal` uses the task-specific
focal definitions in the comparison plan. Validation and test are never
resampled or rebalanced.

### New execution sets

The missing-unweighted array contains 8 runs: all-data vulnerability and
all-data five-class severity for two encoders and two languages. Existing
unweighted all-data score and vulnerable-only score/severity checkpoints are
kept rather than duplicated.

The focal array contains 20 runs: vulnerability, all-data score,
vulnerable-only score, all-data severity, and vulnerable-only severity for
both encoders and both languages.

Smoke tests:

```bash
sbatch single_task_unweighted_smoke.sbatch
sbatch single_task_focal_smoke.sbatch
```

Full runs after both smoke arrays pass:

```bash
sbatch single_task_unweighted_full.sbatch
sbatch single_task_focal_full.sbatch
```

New outputs are isolated under:

```text
results_single_task_comparison/unweighted/
results_single_task_comparison/focal/
```

### Normalize existing evaluation artifacts

To add the unified metrics and prediction CSV to the historical 12-run
all-data suite without retraining:

```bash
sbatch existing_single_task_evaluate.sbatch
```

The vulnerable-only evaluation-only jobs remain:

```bash
sbatch vuln_only_score_evaluate.sbatch
sbatch vuln_only_unbalanced_evaluate.sbatch
```

### Build comparison tables without merging predictions

After all runs and evaluations finish:

```bash
python aggregate_single_task_results.py \
  --results_dir results_single_task \
  --results_dir results_vuln_only_score \
  --results_dir results_vuln_only_unbalanced \
  --results_dir results_single_task_comparison \
  --output_dir comparison_exports \
  --include_strategy unweighted \
  --include_strategy focal \
  --expected_runs 40
```

This writes `comparison_exports/metrics_summary.csv` and
`comparison_exports/prediction_index.csv`. Prediction rows are not combined;
the index points to each run's independent `test_predictions.csv`. Specifically,
the two `--include_strategy` options exclude the eight older statically
weighted reference runs from the main systematic comparison. The expected 40
runs are 20 strictly unweighted runs and their 20 focal-loss counterparts.

### Collect the 40 prediction files in one folder

To keep the prediction rows separate while gathering all files needed for the
systematic comparison, run:

```bash
python collect_single_task_predictions.py \
  --results_dir results_single_task \
  --results_dir results_vuln_only_score \
  --results_dir results_vuln_only_unbalanced \
  --results_dir results_single_task_comparison \
  --output_dir comparison_exports/test_predictions \
  --expected_runs 40
```

By default, this includes only `unweighted` and `focal` runs. For example, a
copied file is named
`codebert_c_cpp_score_vuln_only_focal_seed42_test_predictions.csv`. The output
folder also contains `prediction_files_manifest.csv`, which maps every renamed
file to its original run and path. The script refuses to overwrite existing
files unless `--overwrite` is supplied explicitly.
