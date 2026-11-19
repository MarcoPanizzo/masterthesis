#!/usr/bin/env bash
# Shared runner: invoked by sbatch, not directly from the login node.
set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:?Submit with sbatch while in your repository root}"
cd "$REPO_DIR"
VENV_PATH="${VENV_PATH:-$REPO_DIR/.venv}"
if [[ ! -f "$VENV_PATH/bin/activate" ]]; then
  echo "ERROR: missing environment $VENV_PATH; install dependencies before submission" >&2
  exit 1
fi
source "$VENV_PATH/bin/activate"

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export HF_HOME="${HF_HOME:-/data/projects/secriskllm/hf_cache}"
# If both models have already been cached, optionally set HF_HUB_OFFLINE=1 before sbatch.

python - <<'PY'
import sys, torch, transformers, datasets
print('Python:', sys.version, flush=True)
print('PyTorch:', torch.__version__, flush=True)
print('Transformers:', transformers.__version__, flush=True)
print('CUDA available:', torch.cuda.is_available(), flush=True)
if not torch.cuda.is_available():
    raise SystemExit('ERROR: CUDA unavailable inside allocated GPU job')
print('GPU:', torch.cuda.get_device_name(0), flush=True)
PY
nvidia-smi

MODELS=("FacebookAI/roberta-base:RoBERTa" "microsoft/codebert-base:CodeBERT")
CONFIGS=(
  "train_balanced_is_vul.csv:is_vul_numeric:balanced_is_vul"
  "train_balanced_score.csv:cvss_score_category:balanced_score"
  "train_balanced_severity.csv:severity_category:balanced_severity"
  "train_unbalanced.csv:is_vul_numeric:unbalanced_is_vul"
  "train_unbalanced.csv:cvss_score_category:unbalanced_score"
  "train_unbalanced.csv:severity_category:unbalanced_severity"
)
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if (( TASK_ID < 0 || TASK_ID > 11 )); then echo "Invalid task ID: $TASK_ID" >&2; exit 1; fi
MODEL_IDX=$((TASK_ID / 6))
CONFIG_IDX=$((TASK_ID % 6))
IFS=: read -r MODEL_PATH MODEL_NAME <<< "${MODELS[$MODEL_IDX]}"
IFS=: read -r TRAIN_FILE LABEL_COL SUFFIX <<< "${CONFIGS[$CONFIG_IDX]}"

MODE="${RUN_MODE:-full}"
if [[ "$MODE" == "smoke" ]]; then
  DATA_DIR="${SMOKE_DATA_DIR:-$REPO_DIR/smoke_data}"
  EPOCHS=1
  RESULT_PATH="$REPO_DIR/results_smoke/${MODEL_NAME}_${SUFFIX}"
elif [[ "$MODE" == "full" ]]; then
  DATA_DIR="${DATA_DIR:-$REPO_DIR/data/megavul_datasets}"
  EPOCHS="${TRAIN_EPOCHS:-3}"
  RESULT_PATH="$REPO_DIR/results_full/${MODEL_NAME}_${SUFFIX}"
else
  echo "RUN_MODE must be smoke or full" >&2; exit 1
fi

for file in "$TRAIN_FILE" validation.csv test.csv; do
  if [[ ! -f "$DATA_DIR/$file" ]]; then echo "Missing: $DATA_DIR/$file" >&2; exit 1; fi
done
mkdir -p "$RESULT_PATH"
echo "JOB=$SLURM_JOB_ID TASK=$TASK_ID MODE=$MODE MODEL=$MODEL_PATH TRAIN=$TRAIN_FILE LABEL=$LABEL_COL EPOCHS=$EPOCHS"
echo "DATA_DIR=$DATA_DIR RESULT_PATH=$RESULT_PATH"

# Per-run result paths avoid concurrent writes to the same final.csv.
srun --ntasks=1 beyondBalance \
  --train "$DATA_DIR/$TRAIN_FILE" \
  --val "$DATA_DIR/validation.csv" \
  --test "$DATA_DIR/test.csv" \
  --column-key-text abstract_func \
  --column-key-label "$LABEL_COL" \
  --weighted-loss-strategy EW \
  --model-path "$MODEL_PATH" \
  --freeze-embeddings False \
  --epoch "$EPOCHS" \
  --batch-size 8 \
  --lr 0.00005 \
  --weight-decay 0 \
  --result-path "$RESULT_PATH"
echo "TRAINING COMPLETED: $MODEL_NAME $SUFFIX"
