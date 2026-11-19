#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$SCRIPT_DIR}"
PIPELINE_DIR="${PIPELINE_DIR:-$SCRIPT_DIR}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
if [[ "${RUN_MODE:-full}" == smoke ]]; then
  RESULT_ROOT="${RESULT_ROOT:-$PROJECT_ROOT/results_single_task_smoke}"
else
  RESULT_ROOT="${RESULT_ROOT:-$PROJECT_ROOT/results_single_task}"
fi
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
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/.cache/huggingface}"

MODELS=("microsoft/codebert-base" "roberta-base"); TAGS=("codebert" "roberta")
LANGS=("c_cpp" "java"); TASKS=("single_vul" "single_score" "single_severity")
ID="${SLURM_ARRAY_TASK_ID:?Missing array ID}"; (( ID >= 0 && ID <= 11 )) || exit 2
MODEL_INDEX=$((ID/6)); REMAINDER=$((ID%6)); LANG_INDEX=$((REMAINDER/3)); TASK_INDEX=$((REMAINDER%3))
MODEL="${MODELS[$MODEL_INDEX]}"; TAG="${TAGS[$MODEL_INDEX]}"; LANG="${LANGS[$LANG_INDEX]}"; TASK="${TASKS[$TASK_INDEX]}"
DATA="$DATA_ROOT/$LANG"; OUT="$RESULT_ROOT/${TAG}_${LANG}_${TASK}"
for split in train val test; do [[ -s "$DATA/$split.csv" ]] || { echo "Missing $DATA/$split.csv" >&2; exit 3; }; done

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
echo "TASK_ID=$ID MODEL=$MODEL LANGUAGE=$LANG TASK=$TASK OUTPUT=$OUT"
srun python "$PIPELINE_DIR/train.py" --task "$TASK" --data_dir "$DATA" --model_name "$MODEL" --output_dir "$OUT" \
  --epochs "${TRAIN_EPOCHS:-5}" --batch_size "${BATCH_SIZE:-32}" --lr "${LEARNING_RATE:-2e-5}" \
  --weight_decay "${WEIGHT_DECAY:-0.01}" --seed "${SEED:-42}" --num_workers "${SLURM_CPUS_PER_TASK:-4}" "${TRAIN_EXTRA[@]}"
srun python "$PIPELINE_DIR/evaluate.py" --task "$TASK" --data_dir "$DATA" --model_dir "$OUT/best_model" \
  --batch_size "${BATCH_SIZE:-32}" --num_workers "${SLURM_CPUS_PER_TASK:-4}" --seed "${SEED:-42}" "${EVAL_EXTRA[@]}"
