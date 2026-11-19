#!/bin/bash
#SBATCH --job-name=bb_train
#SBATCH --array=0-11%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu-low
#SBATCH --account=secriskllm
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail
export RUN_MODE=full
bash "$SLURM_SUBMIT_DIR/run_one.sh"
