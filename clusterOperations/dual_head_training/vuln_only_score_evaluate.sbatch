#!/bin/bash
#SBATCH --job-name=vuln_score_eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu-low
#SBATCH --account=secriskllm
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail

PIPELINE_DIR="${PIPELINE_DIR:-$SLURM_SUBMIT_DIR}"
PROJECT_ROOT="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
RESULT_ROOT="${RESULT_ROOT:-$PROJECT_ROOT/results_vuln_only_score}"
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

MODEL_DIR="$RESULT_ROOT/codebert_c_cpp_single_score/best_model"
for file in "$DATA_ROOT/vuln_only_c_cpp_train.csv" "$DATA_ROOT/vuln_only_c_cpp_val.csv" \
            "$DATA_ROOT/vuln_only_c_cpp_test.csv" "$MODEL_DIR/single_head.pt"; do
  [[ -s "$file" ]] || { echo "Missing $file" >&2; exit 3; }
done

srun python "$PIPELINE_DIR/evaluate.py" --task single_score \
  --balance_strategy unweighted --vulnerable_only \
  --train_file "$DATA_ROOT/vuln_only_c_cpp_train.csv" \
  --val_file "$DATA_ROOT/vuln_only_c_cpp_val.csv" \
  --test_file "$DATA_ROOT/vuln_only_c_cpp_test.csv" \
  --model_dir "$MODEL_DIR" --batch_size "${BATCH_SIZE:-32}" \
  --num_workers "${SLURM_CPUS_PER_TASK:-4}" --seed "${SEED:-42}" \
  --bootstrap_iterations "${BOOTSTRAP_ITERATIONS:-1000}"
