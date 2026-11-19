#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:?Submit from repository root}"
cd "$REPO_DIR"
source "$REPO_DIR/.venv/bin/activate"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export HF_HOME="${HF_HOME:-/data/projects/secriskllm/hf_cache}"

DATA_DIR="${DATA_DIR:-$REPO_DIR/data/megavul_datasets}"
RESULT_ROOT="${RESULT_ROOT:-$REPO_DIR/results_cpp}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-3}"

MODELS=("FacebookAI/roberta-base" "microsoft/codebert-base")
MODEL_NAMES=("RoBERTa" "CodeBERT")
CONFIGS=(
  "c_train_balanced_is_vul.csv:is_vul_numeric:balanced_is_vul"
  "c_train_balanced_score.csv:cvss_score_category:balanced_score"
  "c_train_balanced_severity.csv:severity_category:balanced_severity"
  "c_train_unbalanced.csv:is_vul_numeric:unbalanced_is_vul"
  "c_train_unbalanced.csv:cvss_score_category:unbalanced_score"
  "c_train_unbalanced.csv:severity_category:unbalanced_severity"
)
TASK_ID="${SLURM_ARRAY_TASK_ID:?Missing SLURM_ARRAY_TASK_ID}"
if (( TASK_ID < 0 || TASK_ID > 11 )); then
  echo "ERROR: Invalid array ID $TASK_ID" >&2; exit 2
fi
MODEL_IDX=$((TASK_ID / 6))
CONFIG_IDX=$((TASK_ID % 6))
MODEL_PATH="${MODELS[$MODEL_IDX]}"
MODEL_NAME="${MODEL_NAMES[$MODEL_IDX]}"
IFS=: read -r TRAIN_FILE LABEL_COL SUFFIX <<< "${CONFIGS[$CONFIG_IDX]}"
TRAIN="$DATA_DIR/$TRAIN_FILE"
VAL="$DATA_DIR/c_validation.csv"
TEST="$DATA_DIR/c_test.csv"
RESULT="$RESULT_ROOT/${MODEL_NAME}_${SUFFIX}"

for f in "$TRAIN" "$VAL" "$TEST"; do
  if [[ ! -s "$f" ]]; then echo "ERROR: Missing/empty CSV: $f" >&2; exit 3; fi
done
if [[ -d "$RESULT" && -n "$(ls -A "$RESULT")" ]]; then
  echo "ERROR: $RESULT already exists and is nonempty. Preserve results or move this directory before rerunning." >&2
  exit 4
fi

python - "$TRAIN" "$VAL" "$TEST" "$LABEL_COL" <<'PY'
import csv, sys
train, val, test, label = sys.argv[1:]
for name in (train, val, test):
    with open(name, encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        missing = {'abstract_func', label} - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f'ERROR: {name}: missing columns {sorted(missing)}')
        row = next(reader, None)
        if row is None:
            raise SystemExit(f'ERROR: no rows in {name}')
        if label == 'cvss_score_category':
            vec = [int(x) for x in row[label].strip().strip('[]').replace(',', ' ').split()]
            if len(vec) != 10 or sum(vec) != 1 or any(x not in (0, 1) for x in vec):
                raise SystemExit(f'ERROR: {name}: score labels must be 10-dimensional one-hot')
print('Input file checks passed.', flush=True)
PY

python - <<'PY'
import torch
assert torch.cuda.is_available(), 'CUDA is not available'
print('GPU:', torch.cuda.get_device_name(0), flush=True)
PY

mkdir -p "$RESULT"
{
  printf 'task=%s\nmodel=%s\ntrain=%s\nvalidation=%s\ntest=%s\nlabel=%s\n' \
    "$TASK_ID" "$MODEL_PATH" "$TRAIN" "$VAL" "$TEST" "$LABEL_COL"
  printf 'epochs=%s\nbatch_size=8\nlr=0.00005\nloss_strategy=EW\n' "$TRAIN_EPOCHS"
  printf 'git_commit='; git rev-parse HEAD 2>/dev/null || true
} > "$RESULT/experiment_info.txt"

echo "Starting task $TASK_ID: $MODEL_NAME $SUFFIX"
echo "TRAIN=$TRAIN VAL=$VAL TEST=$TEST RESULT=$RESULT"
srun --ntasks=1 beyondBalance \
  --train "$TRAIN" \
  --val "$VAL" \
  --test "$TEST" \
  --column-key-text abstract_func \
  --column-key-label "$LABEL_COL" \
  --weighted-loss-strategy EW \
  --model-path "$MODEL_PATH" \
  --freeze-embeddings False \
  --epoch "$TRAIN_EPOCHS" \
  --batch-size 8 \
  --lr 0.00005 \
  --weight-decay 0 \
  --result-path "$RESULT"
echo "TRAINING COMPLETED: $MODEL_NAME $SUFFIX"
