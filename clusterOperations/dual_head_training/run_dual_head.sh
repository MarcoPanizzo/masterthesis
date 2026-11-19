#!/usr/bin/env bash
set -euo pipefail

# Default cluster layout: megavul_training contains these scripts and data/.
# Every location remains overrideable for other layouts.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$SCRIPT_DIR}"
PIPELINE_DIR="${PIPELINE_DIR:-$SCRIPT_DIR}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
if [[ "${RUN_MODE:-full}" == "smoke" ]]; then
  RESULT_ROOT="${RESULT_ROOT:-$PROJECT_ROOT/results_dual_head_smoke}"
else
  RESULT_ROOT="${RESULT_ROOT:-$PROJECT_ROOT/results_dual_head}"
fi
VENV_PATH="${VENV_PATH:-$PROJECT_ROOT/.venv}"
CUDA_MODULE="${CUDA_MODULE:-cuda/12.6.2-gcc-12.1.0}"

cd "$PROJECT_ROOT"

if ! type module >/dev/null 2>&1; then
  if [[ -f /etc/profile.d/modules.sh ]]; then
    # shellcheck source=/dev/null
    source /etc/profile.d/modules.sh
  else
    echo "ERROR: the Environment Modules command is unavailable" >&2
    exit 1
  fi
fi
module load "$CUDA_MODULE"
echo "Loaded CUDA module: $CUDA_MODULE" >&2

[[ -f "$VENV_PATH/bin/activate" ]] || { echo "Missing environment: $VENV_PATH" >&2; exit 1; }
source "$VENV_PATH/bin/activate"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/.cache/huggingface}"
MODELS=("microsoft/codebert-base" "roberta-base"); TAGS=("codebert" "roberta"); LANGS=("c_cpp" "java")
ID="${SLURM_ARRAY_TASK_ID:?Missing array ID}"; (( ID >= 0 && ID <= 3 )) || exit 2
MI=$((ID/2)); LI=$((ID%2)); MODEL="${MODELS[$MI]}"; TAG="${TAGS[$MI]}"; LANG="${LANGS[$LI]}"
DATA="$DATA_ROOT/$LANG"; OUT="$RESULT_ROOT/${TAG}_${LANG}"
for split in train val test; do [[ -s "$DATA/$split.csv" ]] || { echo "Missing $DATA/$split.csv" >&2; exit 3; }; done
python - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is unavailable inside the Slurm job")

major, minor = torch.cuda.get_device_capability(0)
required_arch = f"sm_{major}{minor}"
built_arches = torch.cuda.get_arch_list()
print(
    "PyTorch:", torch.__version__,
    "GPU:", torch.cuda.get_device_name(0),
    "required architecture:", required_arch,
    "wheel architectures:", built_arches,
    flush=True,
)
if required_arch not in built_arches:
    raise SystemExit(
        f"ERROR: this PyTorch wheel does not contain {required_arch} kernels. "
        "A Tesla V100 requires compute capability 7.0. Install the "
        "V100-compatible CUDA wheel described in README.md."
    )
PY
TRAIN_EXTRA=(); EVAL_EXTRA=()
if [[ "${RUN_MODE:-full}" == smoke ]]; then TRAIN_EXTRA+=(--epochs 1 --max_train_samples 128 --max_val_samples 64); EVAL_EXTRA+=(--max_val_samples 64 --max_test_samples 64); fi
srun python "$PIPELINE_DIR/train.py" --data_dir "$DATA" --model_name "$MODEL" --output_dir "$OUT" --epochs "${TRAIN_EPOCHS:-5}" --batch_size "${BATCH_SIZE:-32}" --lr "${LEARNING_RATE:-2e-5}" --weight_decay "${WEIGHT_DECAY:-0.01}" --score_loss_weight "${SCORE_LOSS_WEIGHT:-1.0}" --seed "${SEED:-42}" --num_workers "${SLURM_CPUS_PER_TASK:-4}" "${TRAIN_EXTRA[@]}"
srun python "$PIPELINE_DIR/evaluate.py" --data_dir "$DATA" --model_dir "$OUT/best_model" --batch_size "${BATCH_SIZE:-32}" --num_workers "${SLURM_CPUS_PER_TASK:-4}" --seed "${SEED:-42}" "${EVAL_EXTRA[@]}"
