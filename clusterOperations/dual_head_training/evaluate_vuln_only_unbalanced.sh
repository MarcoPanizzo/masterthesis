#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$SCRIPT_DIR}"
PIPELINE_DIR="${PIPELINE_DIR:-$SCRIPT_DIR}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
RESULT_ROOT="${RESULT_ROOT:-$PROJECT_ROOT/results_vuln_only_unbalanced}"
VENV_PATH="${VENV_PATH:-$PROJECT_ROOT/.venv}"
CUDA_MODULE="${CUDA_MODULE:-cuda/12.6.2-gcc-12.1.0}"
cd "$PROJECT_ROOT"

if ! type module >/dev/null 2>&1; then
  [[ -f /etc/profile.d/modules.sh ]] || { echo "Environment Modules unavailable" >&2; exit 1; }
  source /etc/profile.d/modules.sh
fi
module load "$CUDA_MODULE"
[[ -f "$VENV_PATH/bin/activate" ]] || { echo "Missing environment: $VENV_PATH" >&2; exit 1; }
source "$VENV_PATH/bin/activate"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

MODEL_TAGS=(codebert codebert codebert roberta roberta roberta roberta)
LANGUAGES=(c_cpp java java c_cpp c_cpp java java)
TASK_TAGS=(severity score severity score severity score severity)
ID="${SLURM_ARRAY_TASK_ID:?Missing array ID}"
(( ID >= 0 && ID <= 6 )) || { echo "Array ID must be 0-6" >&2; exit 2; }
TAG="${MODEL_TAGS[$ID]}"; LANGUAGE="${LANGUAGES[$ID]}"; TASK_TAG="${TASK_TAGS[$ID]}"
if [[ "$TASK_TAG" == score ]]; then TASK=single_score; else TASK=single_severity_vuln; fi

TRAIN_FILE="$DATA_ROOT/vuln_only_${LANGUAGE}_train.csv"
VAL_FILE="$DATA_ROOT/vuln_only_${LANGUAGE}_val.csv"
TEST_FILE="$DATA_ROOT/vuln_only_${LANGUAGE}_test.csv"
MODEL_DIR="$RESULT_ROOT/${TAG}_${LANGUAGE}_${TASK_TAG}/best_model"
for file in "$TRAIN_FILE" "$VAL_FILE" "$TEST_FILE" "$MODEL_DIR/single_head.pt"; do
  [[ -s "$file" ]] || { echo "Missing $file" >&2; exit 3; }
done

echo "EVALUATION_ONLY TASK_ID=$ID LANGUAGE=$LANGUAGE TASK=$TASK MODEL_DIR=$MODEL_DIR"
srun python "$PIPELINE_DIR/evaluate.py" --task "$TASK" \
  --balance_strategy unweighted --vulnerable_only \
  --train_file "$TRAIN_FILE" --val_file "$VAL_FILE" --test_file "$TEST_FILE" \
  --model_dir "$MODEL_DIR" --batch_size "${BATCH_SIZE:-32}" \
  --num_workers "${SLURM_CPUS_PER_TASK:-4}" --seed "${SEED:-42}" \
  --bootstrap_iterations "${BOOTSTRAP_ITERATIONS:-1000}"
