# Single-task balancing comparison audit

The prepared CSV datasets are inputs and are not modified by this experiment.
The comparison covers only `single_vul`, `single_score`, `single_severity`, and
the four-class vulnerable-only severity equivalent.

## Existing experiments

The repository contains logs for the completed 12-run all-data single-task
array (`single_ablation_275636`) and scripts/results references for the later
vulnerable-only matrix. Full cluster checkpoints are not copied into this
repository, so the final manifest must be generated on the cluster where the
result directories exist.

| Existing group | Scope | Historical loss | Decision |
|---|---|---|---|
| all-data vulnerability (4 runs) | all data | square-root `pos_weight` BCE | preserve as static-weighted reference; rerun unweighted |
| all-data score (4 runs) | all data | unweighted Smooth L1 | keep as strict-unweighted baseline |
| all-data five-class severity (4 runs) | all data | square-root class-weighted CE | preserve as static-weighted reference; rerun unweighted |
| vulnerable-only score (4 runs) | vulnerable valid-score rows | unweighted Smooth L1 | keep as strict-unweighted baseline |
| vulnerable-only four-class severity (4 runs) | vulnerable valid-score rows | unweighted CE | keep as strict-unweighted baseline |

No existing checkpoint or result directory is deleted or renamed. New pure
baselines go under `results_single_task_comparison/unweighted/`; focal runs go
under `results_single_task_comparison/focal/`.

## Missing and new runs

- Missing strict-unweighted baselines: 8 runs (vulnerability and all-data
  severity, across two encoders and two languages).
- New focal suite: 20 runs (five task/scope configurations across two encoders
  and two languages).

Static `weighted` behavior remains available for exact backward-compatible
references but is not resubmitted automatically.

## Focal definitions

- Binary: elementwise BCE multiplied by dampened frequency alpha and
  `(1 - p_t)^gamma`.
- Severity: elementwise CE multiplied by normalized square-root class alpha and
  `(1 - p_class)^gamma`.
- Score: elementwise Smooth L1 multiplied by
  `(|prediction-target| + epsilon)^gamma`; all-data score also uses dampened
  vulnerable/non-vulnerable alpha, while vulnerable-only score uses uniform
  sample alpha.

Default focal parameters are `gamma=2.0` and `epsilon=1e-3` and are recorded in
every checkpoint configuration.
