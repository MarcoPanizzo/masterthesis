#!/bin/bash
#SBATCH --job-name=bb_score8
#SBATCH --array=0-1%1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu-low
#SBATCH --account=secriskllm
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source .venv/bin/activate
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export HF_HOME="${HF_HOME:-/data/projects/secriskllm/hf_cache}"

# Override when submitting if your prepared files live elsewhere:
# sbatch --export=ALL,DATA_DIR=/absolute/path/to/csvs train_score8_corrected.sbatch
DATA_DIR="${DATA_DIR:-$PWD/data/megavul_datasets}"
TRAIN="$DATA_DIR/train_balanced_score_8class.csv"
VAL="$DATA_DIR/validation_score_8class.csv"
TEST="$DATA_DIR/test_score_8class.csv"

for file in "$TRAIN" "$VAL" "$TEST"; do
  if [[ ! -s "$file" ]]; then
    echo "ERROR: Missing or empty CSV: $file" >&2
    exit 2
  fi
done

# Check every row has an 8-dimensional, strictly one-hot target.
python - "$TRAIN" "$VAL" "$TEST" <<'PY'
import csv, sys
from collections import Counter
for filename in sys.argv[1:]:
    counts=Counter()
    with open(filename, newline='', encoding='utf-8') as f:
        reader=csv.DictReader(f)
        if not {'abstract_func', 'cvss_score_category'}.issubset(reader.fieldnames or []):
            raise SystemExit(f'Missing required columns in {filename}: {reader.fieldnames}')
        for rownum, row in enumerate(reader, 2):
            value=row['cvss_score_category'].strip().strip('[]')
            try:
                values=[int(x) for x in value.replace(',', ' ').split()]
            except ValueError as exc:
                raise SystemExit(f'Invalid label in {filename} row {rownum}: {value}') from exc
            if len(values) != 8 or any(v not in (0,1) for v in values) or sum(values) != 1:
                raise SystemExit(f'Invalid 8-class one-hot label in {filename} row {rownum}: {value}')
            counts[values.index(1)]+=1
    if not counts:
        raise SystemExit(f'No data rows: {filename}')
    print(f'{filename}: {sum(counts.values())} rows; class counts {dict(sorted(counts.items()))}', flush=True)
PY

python - <<'PY'
import torch
assert torch.cuda.is_available(), 'CUDA unavailable on assigned GPU'
print('CUDA GPU:', torch.cuda.get_device_name(0), flush=True)
PY

case "${SLURM_ARRAY_TASK_ID}" in
  0) MODEL='FacebookAI/roberta-base'; NAME='RoBERTa_balanced_score_8class' ;;
  1) MODEL='microsoft/codebert-base'; NAME='CodeBERT_balanced_score_8class' ;;
  *) echo 'Invalid array index' >&2; exit 2 ;;
esac

RESULT="$PWD/results_score8/$NAME"
if [[ -d "$RESULT" ]] && [[ -n "$(ls -A "$RESULT")" ]]; then
  echo "ERROR: Nonempty output directory $RESULT; not overwriting prior results" >&2
  exit 3
fi
mkdir -p "$RESULT"
{
  printf 'job=%s\ntask=%s\nmodel=%s\ntrain=%s\nval=%s\ntest=%s\n' \
    "$SLURM_JOB_ID" "$SLURM_ARRAY_TASK_ID" "$MODEL" "$TRAIN" "$VAL" "$TEST"
  printf 'target=cvss_score_category\nepochs=3\nbatch_size=8\nlr=5e-05\nstrategy=EW\nseed=42 (framework default)\n'
  git rev-parse HEAD 2>/dev/null || true
} > "$RESULT/experiment_info.txt"

echo "TRAINING: $NAME"
echo "TRAIN=$TRAIN"
echo "VAL=$VAL"
echo "TEST=$TEST"
echo "RESULT=$RESULT"

srun --ntasks=1 beyondBalance \
  --train "$TRAIN" \
  --val "$VAL" \
  --test "$TEST" \
  --column-key-text abstract_func \
  --column-key-label cvss_score_category \
  --weighted-loss-strategy EW \
  --model-path "$MODEL" \
  --freeze-embeddings False \
  --epoch 3 \
  --batch-size 8 \
  --lr 0.00005 \
  --weight-decay 0 \
  --result-path "$RESULT"

echo "TRAINING COMPLETED: $NAME"
