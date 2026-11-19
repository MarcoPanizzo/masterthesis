Place cpp_full.sbatch, cpp_run_one.sh, check_cpp_datasets.py in the repository root.
CSV files assumed under data/megavul_datasets/; override with --data-dir and DATA_DIR.

mkdir -p logs
source .venv/bin/activate
python check_cpp_datasets.py
sbatch --array=0-2,6-8%1 cpp_full.sbatch       # balanced only
sbatch --array=3-5,9-11%1 cpp_full.sbatch     # remaining unbalanced (after balanced done)
sbatch cpp_full.sbatch                       # OR all 12, not in addition to above

Outputs go to results_cpp/. Check sacct and output files.
Do NOT prune checkpoint-* for a running task or one that needs recovery.
