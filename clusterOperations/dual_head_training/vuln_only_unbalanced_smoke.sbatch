#!/bin/bash
#SBATCH --job-name=vuln_unbal_smoke
#SBATCH --array=0-6%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu-low
#SBATCH --account=secriskllm
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
set -euo pipefail
export RUN_MODE=smoke
PIPELINE_DIR="${PIPELINE_DIR:-$SLURM_SUBMIT_DIR}"
export PIPELINE_DIR
bash "$PIPELINE_DIR/run_vuln_only_unbalanced.sh"
