#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$SCRIPT_DIR}"; PIPELINE_DIR="${PIPELINE_DIR:-$SCRIPT_DIR}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"; RESULT_ROOT="${RESULT_ROOT:-$PROJECT_ROOT/results_single_task}"
VENV_PATH="${VENV_PATH:-$PROJECT_ROOT/.venv}"; CUDA_MODULE="${CUDA_MODULE:-cuda/12.6.2-gcc-12.1.0}"
cd "$PROJECT_ROOT"
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load "$CUDA_MODULE"; source "$VENV_PATH/bin/activate"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

MODELS=(codebert roberta); LANGUAGES=(c_cpp java); TASKS=(single_vul single_score single_severity)
ID="${SLURM_ARRAY_TASK_ID:?Missing array ID}"; ((ID>=0 && ID<12)) || exit 2
MODEL_INDEX=$((ID/6)); REMAINDER=$((ID%6)); LANGUAGE_INDEX=$((REMAINDER/3)); TASK_INDEX=$((REMAINDER%3))
TAG="${MODELS[$MODEL_INDEX]}"; LANGUAGE="${LANGUAGES[$LANGUAGE_INDEX]}"; TASK="${TASKS[$TASK_INDEX]}"
if [[ "$TASK" == single_score ]]; then STRATEGY=unweighted; else STRATEGY=weighted; fi
MODEL_DIR="$RESULT_ROOT/${TAG}_${LANGUAGE}_${TASK}/best_model"; DATA="$DATA_ROOT/$LANGUAGE"
for file in "$DATA/train.csv" "$DATA/val.csv" "$DATA/test.csv" "$MODEL_DIR/single_head.pt"; do [[ -s "$file" ]] || { echo "Missing $file" >&2; exit 3; }; done
echo "EVALUATION_ONLY ID=$ID MODEL=$TAG LANGUAGE=$LANGUAGE TASK=$TASK STRATEGY=$STRATEGY"
srun python "$PIPELINE_DIR/evaluate.py" --task "$TASK" --balance_strategy "$STRATEGY" --data_dir "$DATA" \
  --model_dir "$MODEL_DIR" --batch_size "${BATCH_SIZE:-32}" --num_workers "${SLURM_CPUS_PER_TASK:-4}" \
  --seed "${SEED:-42}" --bootstrap_iterations "${BOOTSTRAP_ITERATIONS:-1000}"
