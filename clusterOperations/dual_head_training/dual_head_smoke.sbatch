#!/bin/bash
#SBATCH --job-name=dual_smoke
#SBATCH --array=0-3%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu-low
#SBATCH --account=secriskllm
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
set -euo pipefail
export RUN_MODE=smoke
if [[ -z "${PIPELINE_DIR:-}" ]]; then
  for candidate in \
    "$SLURM_SUBMIT_DIR" \
    "$SLURM_SUBMIT_DIR/megavul_training" \
    "$SLURM_SUBMIT_DIR/clusterOperations/dual_head_training" \
    "$SLURM_SUBMIT_DIR/vulnerability_cvss_training"; do
    if [[ -f "$candidate/run_dual_head.sh" ]]; then
      PIPELINE_DIR="$candidate"
      break
    fi
  done
fi
[[ -n "${PIPELINE_DIR:-}" ]] || { echo "Cannot locate run_dual_head.sh; set PIPELINE_DIR" >&2; exit 1; }
export PIPELINE_DIR
bash "$PIPELINE_DIR/run_dual_head.sh"
