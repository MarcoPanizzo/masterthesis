#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$SCRIPT_DIR}"
PIPELINE_DIR="${PIPELINE_DIR:-$SCRIPT_DIR}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
if [[ "${RUN_MODE:-full}" == smoke ]]; then
  RESULT_ROOT="${RESULT_ROOT:-$PROJECT_ROOT/results_single_task_comparison_smoke}"
else
  RESULT_ROOT="${RESULT_ROOT:-$PROJECT_ROOT/results_single_task_comparison}"
fi
VENV_PATH="${VENV_PATH:-$PROJECT_ROOT/.venv}"
CUDA_MODULE="${CUDA_MODULE:-cuda/12.6.2-gcc-12.1.0}"
SET="${EXPERIMENT_SET:?Set EXPERIMENT_SET to unweighted_missing or focal}"
ID="${SLURM_ARRAY_TASK_ID:?Missing array ID}"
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

MODELS=(microsoft/codebert-base roberta-base); TAGS=(codebert roberta); LANGUAGES=(c_cpp java)
if [[ "$SET" == unweighted_missing ]]; then
  (( ID >= 0 && ID < 8 )) || { echo "unweighted_missing requires array ID 0-7" >&2; exit 2; }
  MODEL_INDEX=$((ID/4)); REMAINDER=$((ID%4)); LANGUAGE_INDEX=$((REMAINDER/2)); CONFIG_INDEX=$((REMAINDER%2))
  TASKS=(single_vul single_severity); TASK_TAGS=(vul severity)
  TASK="${TASKS[$CONFIG_INDEX]}"; TASK_TAG="${TASK_TAGS[$CONFIG_INDEX]}"; VULNERABLE_ONLY=false
  STRATEGY=unweighted
elif [[ "$SET" == focal ]]; then
  (( ID >= 0 && ID < 20 )) || { echo "focal requires array ID 0-19" >&2; exit 2; }
  MODEL_INDEX=$((ID/10)); REMAINDER=$((ID%10)); LANGUAGE_INDEX=$((REMAINDER/5)); CONFIG_INDEX=$((REMAINDER%5))
  TASKS=(single_vul single_score single_score single_severity single_severity)
  TASK_TAGS=(vul score score severity severity)
  SCOPES=(all all vulnerable all vulnerable)
  TASK="${TASKS[$CONFIG_INDEX]}"; TASK_TAG="${TASK_TAGS[$CONFIG_INDEX]}"
  [[ "${SCOPES[$CONFIG_INDEX]}" == vulnerable ]] && VULNERABLE_ONLY=true || VULNERABLE_ONLY=false
  STRATEGY=focal
else
  echo "Unknown EXPERIMENT_SET=$SET" >&2; exit 2
fi

MODEL="${MODELS[$MODEL_INDEX]}"; TAG="${TAGS[$MODEL_INDEX]}"; LANGUAGE="${LANGUAGES[$LANGUAGE_INDEX]}"
SCOPE=all; [[ "$VULNERABLE_ONLY" == true ]] && SCOPE=vulnerable
if [[ "$TASK" == single_severity && "$VULNERABLE_ONLY" == true ]]; then TASK=single_severity_vuln; fi
if [[ "$VULNERABLE_ONLY" == true ]]; then
  TRAIN_FILE="$DATA_ROOT/vuln_only_${LANGUAGE}_train.csv"; VAL_FILE="$DATA_ROOT/vuln_only_${LANGUAGE}_val.csv"; TEST_FILE="$DATA_ROOT/vuln_only_${LANGUAGE}_test.csv"
else
  TRAIN_FILE="$DATA_ROOT/$LANGUAGE/train.csv"; VAL_FILE="$DATA_ROOT/$LANGUAGE/val.csv"; TEST_FILE="$DATA_ROOT/$LANGUAGE/test.csv"
fi
OUT="$RESULT_ROOT/$STRATEGY/${TAG}_${LANGUAGE}_${TASK_TAG}_${SCOPE}"
for file in "$TRAIN_FILE" "$VAL_FILE" "$TEST_FILE"; do [[ -s "$file" ]] || { echo "Missing $file" >&2; exit 3; }; done

python - <<'PY'
import torch
if not torch.cuda.is_available(): raise SystemExit("CUDA unavailable")
major,minor=torch.cuda.get_device_capability(0); required=f"sm_{major}{minor}"; arches=torch.cuda.get_arch_list()
print("PyTorch:",torch.__version__,"GPU:",torch.cuda.get_device_name(0),"required:",required,"wheel:",arches,flush=True)
if required not in arches: raise SystemExit(f"PyTorch wheel lacks {required}")
PY

SCOPE_ARGS=(); [[ "$VULNERABLE_ONLY" == true ]] && SCOPE_ARGS+=(--vulnerable_only)
TRAIN_EXTRA=(); EVAL_EXTRA=()
if [[ "${RUN_MODE:-full}" == smoke ]]; then
  TRAIN_EXTRA+=(--epochs 1 --max_train_samples 128 --max_val_samples 64)
  EVAL_EXTRA+=(--max_val_samples 64 --max_test_samples 64 --bootstrap_iterations 0)
fi

echo "SET=$SET ID=$ID MODEL=$MODEL LANGUAGE=$LANGUAGE TASK=$TASK SCOPE=$SCOPE STRATEGY=$STRATEGY OUT=$OUT"
srun python "$PIPELINE_DIR/train.py" --task "$TASK" --balance_strategy "$STRATEGY" "${SCOPE_ARGS[@]}" \
  --train_file "$TRAIN_FILE" --val_file "$VAL_FILE" --model_name "$MODEL" --output_dir "$OUT" \
  --epochs "${TRAIN_EPOCHS:-5}" --batch_size "${BATCH_SIZE:-32}" --lr "${LEARNING_RATE:-2e-5}" \
  --weight_decay "${WEIGHT_DECAY:-0.01}" --seed "${SEED:-42}" --num_workers "${SLURM_CPUS_PER_TASK:-4}" \
  --focal_gamma "${FOCAL_GAMMA:-2.0}" "${TRAIN_EXTRA[@]}"

srun python "$PIPELINE_DIR/evaluate.py" --task "$TASK" --balance_strategy "$STRATEGY" "${SCOPE_ARGS[@]}" \
  --train_file "$TRAIN_FILE" --val_file "$VAL_FILE" --test_file "$TEST_FILE" --model_dir "$OUT/best_model" \
  --batch_size "${BATCH_SIZE:-32}" --num_workers "${SLURM_CPUS_PER_TASK:-4}" --seed "${SEED:-42}" "${EVAL_EXTRA[@]}"
