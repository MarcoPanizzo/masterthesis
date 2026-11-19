#!/bin/bash
#SBATCH --job-name=single_unweighted
#SBATCH --array=0-7%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu-low
#SBATCH --account=secriskllm
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
set -euo pipefail
export RUN_MODE=full EXPERIMENT_SET=unweighted_missing
PIPELINE_DIR="${PIPELINE_DIR:-$SLURM_SUBMIT_DIR}"; export PIPELINE_DIR
bash "$PIPELINE_DIR/run_single_task_comparison.sh"
