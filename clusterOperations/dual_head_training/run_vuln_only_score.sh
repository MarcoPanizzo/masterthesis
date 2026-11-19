#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$SCRIPT_DIR}"
PIPELINE_DIR="${PIPELINE_DIR:-$SCRIPT_DIR}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
RESULT_ROOT="${RESULT_ROOT:-$PROJECT_ROOT/results_vuln_only_score}"
VENV_PATH="${VENV_PATH:-$PROJECT_ROOT/.venv}"
CUDA_MODULE="${CUDA_MODULE:-cuda/12.6.2-gcc-12.1.0}"
LANGUAGE="${LANGUAGE:-c_cpp}"
cd "$PROJECT_ROOT"

if ! type module >/dev/null 2>&1; then
  [[ -f /etc/profile.d/modules.sh ]] || { echo "Environment Modules unavailable" >&2; exit 1; }
  source /etc/profile.d/modules.sh
fi
module load "$CUDA_MODULE"
[[ -f "$VENV_PATH/bin/activate" ]] || { echo "Missing environment: $VENV_PATH" >&2; exit 1; }
source "$VENV_PATH/bin/activate"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/.cache/huggingface}"

TRAIN_FILE="$DATA_ROOT/vuln_only_${LANGUAGE}_train.csv"
VAL_FILE="$DATA_ROOT/vuln_only_${LANGUAGE}_val.csv"
TEST_FILE="$DATA_ROOT/vuln_only_${LANGUAGE}_test.csv"
OUT="$RESULT_ROOT/codebert_${LANGUAGE}_single_score"
for file in "$TRAIN_FILE" "$VAL_FILE" "$TEST_FILE"; do
  [[ -s "$file" ]] || { echo "Missing $file" >&2; exit 3; }
done

python - <<'PY'
import torch
if not torch.cuda.is_available(): raise SystemExit("CUDA unavailable")
major,minor=torch.cuda.get_device_capability(0); required=f"sm_{major}{minor}"; arches=torch.cuda.get_arch_list()
print("PyTorch:",torch.__version__,"GPU:",torch.cuda.get_device_name(0),"required:",required,"wheel:",arches,flush=True)
if required not in arches: raise SystemExit(f"PyTorch wheel lacks {required}")
PY

TRAIN_EXTRA=(); EVAL_EXTRA=()
if [[ "${RUN_MODE:-full}" == smoke ]]; then
  TRAIN_EXTRA+=(--epochs 1 --max_train_samples 128 --max_val_samples 64)
  EVAL_EXTRA+=(--max_val_samples 64 --max_test_samples 64)
fi

srun python "$PIPELINE_DIR/train.py" --task single_score \
  --balance_strategy unweighted --vulnerable_only \
  --train_file "$TRAIN_FILE" --val_file "$VAL_FILE" \
  --model_name microsoft/codebert-base --output_dir "$OUT" \
  --epochs "${TRAIN_EPOCHS:-5}" --batch_size "${BATCH_SIZE:-32}" \
  --lr "${LEARNING_RATE:-2e-5}" --weight_decay "${WEIGHT_DECAY:-0.01}" \
  --seed "${SEED:-42}" --num_workers "${SLURM_CPUS_PER_TASK:-4}" "${TRAIN_EXTRA[@]}"

srun python "$PIPELINE_DIR/evaluate.py" --task single_score \
  --balance_strategy unweighted --vulnerable_only \
  --train_file "$TRAIN_FILE" --val_file "$VAL_FILE" --test_file "$TEST_FILE" --model_dir "$OUT/best_model" \
  --batch_size "${BATCH_SIZE:-32}" --num_workers "${SLURM_CPUS_PER_TASK:-4}" \
  --seed "${SEED:-42}" "${EVAL_EXTRA[@]}"
