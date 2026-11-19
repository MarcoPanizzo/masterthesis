Beyond Balance – 8-class balanced CVSS follow-up
==================================================

Copy prepare_score8.py and train_score8.sbatch into the root of the already cloned
repository, alongside the previous full.sbatch and .venv/.

1) From the cluster, in the repository root:
   source .venv/bin/activate
   python prepare_score8.py
   python prepare_score8.py --verify-only

2) Make sure no large checkpoint runs are active and the project has sufficient
   quota headroom. Your earlier unbalanced runs occupied many GB. This script
   deliberately preserves the original checkpoint behavior for comparability.
   mkdir -p logs

3) Submit the two new experiments SEQUENTIALLY with one job array:
   sbatch train_score8.sbatch
   # --array=0-1%1 runs RoBERTa first, CodeBERT second, max one at a time.
   # The scheduler may choose task order; the scripts identify tasks by ID.

4) Track jobs, replacing JOB_ID:
   squeue -u mpanizzo
   sacct -j JOB_ID --format=JobID,State,Elapsed,ExitCode
   tail -f logs/bb_score8_JOB_ID_0.out

5) Check outputs:
   find results_score8 -name final.csv
   find results_score8 -path '*/final_model/model.safetensors'

Data rules:
- Existing original 11-class CSV files stay untouched.
- New 8-position label mapping is old 0->new 0; old 4..10->new 1..7.
- Training class counts remain 93 for each of eight classes (744 rows), assuming
  the original data match your earlier validated counts.
- Validation/test rows in original classes 1,2,3 are excluded, NOT rebalanced;
  the counts are recorded in data/megavul_score8/score8_mapping_and_counts.json.
- Non-CVSS columns remain unchanged, including severity and vulnerability labels.
- Results go ONLY to results_score8/; your previous 12-run results stay intact.
- Slurm time limit is four hours PER task, adjustable if necessary.
- The repository still uses its original sigmoid/BCE prediction rule; zero-F1
  remains possible even with eight output classes. Compare on the same filtered
  evaluation population when discussing original-vs-updated metrics.
- Do not clean checkpoints until final.csv and final_model are backed up.
