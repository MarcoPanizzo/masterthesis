# Independent Dual-Head Vulnerability Detection and CVSS Triage Experiments

## 1. Purpose and research context

This experimental phase replaced the earlier Beyond Balance training workflow with a transparent PyTorch and Hugging Face Transformers implementation. The change was motivated by the behavior observed in the previous experiments: several Beyond Balance models converged to nearly constant predictions, and the multi-label representation made it possible for a model to predict no class at all. This behavior was especially visible in the balanced CVSS experiments and in the later C/C++ vulnerability experiment.

The new pipeline was designed to answer two related questions:

1. Can a conventional binary vulnerability head learn a useful vulnerability-ranking signal from the newly prepared MegaVul splits?
2. Can a second regression head estimate a normalized CVSS score sufficiently well to support High/Critical vulnerability triage?

Two pretrained encoders were compared:

- `microsoft/codebert-base`, representing a model pretrained partly on source code;
- `roberta-base`, representing a general-purpose language model with the same broad encoder family.

Both models were trained independently on C/C++ and Java, producing four experiments in total.

## 2. Differences from the previous Beyond Balance approach

The earlier approach used Beyond Balance to formulate vulnerability detection, CVSS score prediction, and severity prediction as multi-label classification tasks. Labels were represented as one-hot vectors, but each output position was treated as an independent sigmoid prediction. For binary vulnerability detection, this meant using two independent output logits rather than one binary logit. A fixed threshold of 0.5 could therefore produce an all-zero output vector.

The new approach changed both the implementation and the task formulation:

| Aspect | Beyond Balance experiments | New independent pipeline |
|---|---|---|
| Implementation | Beyond Balance wrapper | Explicit PyTorch training loop |
| Vulnerability target | Two-position one-hot vector | One binary logit |
| Vulnerability loss | Multi-label BCE variant | `BCEWithLogitsLoss` |
| CVSS target | Discrete class | Continuous normalized score |
| CVSS loss | Multi-label BCE variant | Masked Smooth L1 regression |
| Prediction | Independent sigmoid thresholding | Calibrated binary probability threshold |
| Input in earlier campaign | `abstract_func` | Raw `code` field |
| Long-input handling | Standard truncation | Explicit head-and-tail preservation |
| Evaluation threshold | Fixed at 0.5 | Calibrated on validation data |

Consequently, the new and old experiments are not identical replications. They represent successive methodological stages. Direct comparisons are possible for broad vulnerability-detection behavior, but the CVSS metrics are not numerically interchangeable because the target changed from classification to regression.

## 3. Dataset construction and composition

The training code consumed the CSV files produced by the dataset-preparation notebook. The notebook itself was not modified during this phase. Each language directory contained `train.csv`, `val.csv`, and `test.csv`, with the following columns:

- `code`: source-code function;
- `commit_id`: source commit identifier;
- `is_vul`: binary vulnerability label;
- `score`: CVSS score normalized to `[0,1]`;
- `score_mask`: indicator specifying whether the score is usable.

### 3.1 C/C++

| Split | Total | Vulnerable | Non-vulnerable | Vulnerable prevalence |
|---|---:|---:|---:|---:|
| Train | 226,668 | 10,009 | 216,659 | 4.42% |
| Validation | 27,277 | 1,152 | 26,125 | 4.22% |
| Test | 34,695 | 1,185 | 33,510 | 3.42% |

### 3.2 Java

| Split | Total | Vulnerable | Non-vulnerable | Vulnerable prevalence |
|---|---:|---:|---:|---:|
| Train | 31,037 | 1,778 | 29,259 | 5.73% |
| Validation | 7,206 | 264 | 6,942 | 3.66% |
| Test | 4,561 | 178 | 4,383 | 3.90% |

These distributions are strongly imbalanced. Accuracy alone is therefore unsuitable: a classifier predicting every example as non-vulnerable would already obtain approximately 96–97% accuracy on some splits while detecting no vulnerabilities.

## 4. Input representation and tokenization

The tokenizer was loaded with `AutoTokenizer.from_pretrained(model_name)`. Code was tokenized without initial truncation so that both the beginning and end of long functions could be retained.

For sequences longer than 512 tokens, the following representation was constructed:

```text
[CLS] + tokens[1:384] + tokens[-128:-1] + [SEP]
```

This produces exactly 512 positions:

- one classification token;
- 383 tokens from the function head;
- 127 tokens from the function tail;
- one separator token.

Shorter sequences were left intact. Padding was applied dynamically within each batch, reducing unnecessary computation compared with padding every example to 512 positions in advance.

The motivation for head-and-tail truncation was that vulnerability-relevant context can occur near either end of a function. Nevertheless, this remains a lossy representation for functions exceeding 512 tokens, and the possible effect of omitted middle regions is a limitation.

## 5. Model architecture

Each model contained one shared Transformer encoder and two task-specific heads. The hidden state at token position zero (`<s>`) was extracted from `last_hidden_state`, followed by dropout with probability 0.1.

The heads were:

1. Vulnerability head: `Linear(hidden_size, 1)`, producing one vulnerability logit.
2. CVSS head: `Linear(hidden_size, 1)`, followed by a sigmoid to constrain predictions to `[0,1]`.

The pretrained RoBERTa pooler was not used. This is consistent with the implemented architecture, which consumes the token-zero hidden state directly.

## 6. Training objective

### 6.1 Vulnerability loss

The binary detection loss was:

```text
BCEWithLogitsLoss(pos_weight=sqrt(N_negative / N_positive))
```

The resulting weights were:

| Dataset | Positive weight |
|---|---:|
| C/C++ | 4.6526 |
| Java | 4.0566 |

The square root moderated the full class ratio. For example, the C/C++ negative-to-positive ratio was approximately 21.65, while its square-root weight was 4.65. This reduces the risk of extremely large positive gradients but may also provide insufficient emphasis on recall. It should be treated as a design choice requiring ablation.

### 6.2 CVSS regression loss

The CVSS objective used Smooth L1 loss with no immediate reduction. It was masked so that only vulnerable examples with `score_mask == 1` contributed:

```text
valid_mask = (is_vul == 1) AND (score_mask == 1)
loss_score = sum(raw_score_loss * valid_mask) / max(sum(valid_mask), 1)
```

The total objective was:

```text
loss = loss_vulnerability + 1.0 * loss_score
```

This prevents non-vulnerable functions and missing scores from influencing CVSS regression.

## 7. Hyperparameters

All four completed runs used:

| Hyperparameter | Value |
|---|---:|
| Epochs | 5 |
| Batch size | 32 |
| Initial learning rate | `2e-5` |
| Weight decay | 0.01 |
| Score-loss weight | 1.0 |
| Warmup | 10% of optimization steps |
| Scheduler | Linear warmup and linear decay |
| Maximum gradient norm | 1.0 |
| Dropout | 0.1 |
| Seed | 42 |
| Precision | FP16 automatic mixed precision |
| Maximum tokens | 512 |

These settings followed the specification for the independent pipeline. They were not the same as the previous Beyond Balance settings or the parser defaults in Microsoft’s CodeBERT code-search script.

The earlier Beyond Balance campaign used three epochs, batch size 8, learning rate `5e-5`, weight decay 0.0, and seed 42. Microsoft’s `run_classifier.py` also defines defaults of three epochs, batch size 8, learning rate `5e-5`, weight decay 0.0, and seed 42. However, parser defaults should not be interpreted as a universal CodeBERT recipe: the CodeBERT repository’s code-search README shows a separate command using batch size 32, learning rate `1e-5`, and eight epochs.

The official sources are:

- <https://github.com/microsoft/CodeBERT/blob/master/CodeBERT/codesearch/run_classifier.py>
- <https://github.com/microsoft/CodeBERT/blob/master/CodeBERT/codesearch/README.md>

## 8. Reproducibility controls

Seed 42 was applied to:

```text
Python random
NumPy
PyTorch CPU
PyTorch CUDA
all CUDA devices
```

This controls model-head initialization, dropout, and shuffled DataLoader ordering. The seed was also stored in every checkpoint’s `training_config.json`.

Seed control improves repeatability but does not by itself guarantee bit-for-bit determinism on a GPU. The pipeline did not force deterministic algorithms globally, and some CUDA operations may remain nondeterministic. A replication package should therefore retain:

- all source scripts and Slurm files;
- `training_config.json` for every experiment;
- `training_history.json`;
- calibrated `inference_config.json`;
- final `test_results.json`;
- package versions from `pip freeze`;
- CUDA module and GPU model;
- dataset hashes;
- ideally, results from multiple seeds.

## 9. Cluster execution environment

Experiments ran through Slurm on NVIDIA Tesla V100 or V100S GPUs with 32 GB memory. Each task requested:

- one GPU;
- four CPU cores;
- 16 GB host RAM;
- the `gpu-low` partition;
- the `secriskllm` account.

The array contained four tasks and allowed two concurrent GPUs:

| Array task | Model | Dataset |
|---:|---|---|
| 0 | CodeBERT | C/C++ |
| 1 | CodeBERT | Java |
| 2 | RoBERTa | C/C++ |
| 3 | RoBERTa | Java |

The final software environment used:

- CUDA module `cuda/12.6.2-gcc-12.1.0`;
- PyTorch `2.7.1+cu126`;
- FP16 rather than BF16, because V100 Volta GPUs support FP16 Tensor Cores but not BF16 Tensor Cores.

An initial smoke test exposed an incompatible `torch 2.15.0+cu132` wheel that omitted V100 compute capability 7.0 (`sm_70`). The environment was corrected to PyTorch 2.7.1 with CUDA 12.6. The runner was updated to load the matching module and verify `sm_70` before training.

A second operational issue appeared when FP16 overflow caused `GradScaler` to skip an optimizer update while the learning-rate scheduler still advanced. The full run was stopped early, the loop was corrected so the scheduler advances only after a real optimizer update, and the experiment was restarted. The reported results come from the corrected run.

## 10. Model selection and evaluation protocol

At the end of each epoch, validation precision, recall, F1 at threshold 0.5, and PR-AUC were computed. The checkpoint with the highest validation F1 at 0.5 was saved.

After training, the best checkpoint was reloaded. The vulnerability threshold was calibrated on the validation split by sweeping from 0.10 through 0.90 in increments of 0.01. The threshold maximizing validation F1 was frozen and used once on the test split.

Test metrics included:

- positive-class precision, recall, and F1;
- PR-AUC, also called Average Precision;
- ROC-AUC;
- TP, FP, TN, and FN;
- CVSS MAE and RMSE on `[0,1]` and `[0,10]`;
- end-to-end High/Critical gate precision, recall, and F1.

The High/Critical ground truth was `is_vul == 1` and normalized score `>= 0.70`. A predicted block required both vulnerability probability above the calibrated threshold and predicted score `>= 0.70`.

## 11. Training behavior

| Experiment | Selected epoch | Best validation F1 at 0.5 | Observation |
|---|---:|---:|---|
| CodeBERT C/C++ | 2 | 0.204 | Validation PR-AUC peaked early and later declined |
| CodeBERT Java | 2 | 0.204 | F1 peaked at epoch 2; PR-AUC was similar at epoch 3 |
| RoBERTa C/C++ | 1 | 0.000 | No positive predictions at threshold 0.5 in any epoch |
| RoBERTa Java | 3 | 0.183 | Validation PR-AUC peaked earlier than F1 |

For CodeBERT and RoBERTa Java, training loss continued to fall while validation ranking quality eventually declined. This is evidence of overfitting. The RoBERTa C/C++ run remained unstable: although its ROC-AUC later showed some ranking signal, it never crossed probability 0.5 for vulnerable examples during validation.

## 12. Final vulnerability-detection results

| Model | Dataset | Calibrated threshold | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| CodeBERT | C/C++ | 0.35 | 0.202 | 0.253 | 0.225 | 0.153 | 0.777 |
| CodeBERT | Java | 0.36 | 0.171 | 0.438 | **0.246** | **0.181** | 0.776 |
| RoBERTa | C/C++ | 0.10 | 0.034 | 1.000 | 0.066 | 0.075 | 0.720 |
| RoBERTa | Java | 0.21 | 0.146 | 0.399 | 0.214 | 0.145 | **0.779** |

### 12.1 Confusion matrices

| Model | Dataset | TP | FP | TN | FN |
|---|---|---:|---:|---:|---:|
| CodeBERT | C/C++ | 300 | 1,187 | 32,323 | 885 |
| CodeBERT | Java | 78 | 377 | 4,006 | 100 |
| RoBERTa | C/C++ | 1,185 | 33,510 | 0 | 0 |
| RoBERTa | Java | 71 | 416 | 3,967 | 107 |

CodeBERT was the strongest detector overall. On Java it achieved the highest F1 and PR-AUC, while on C/C++ it produced higher precision but lower recall. The PR-AUC values should be interpreted relative to prevalence: random ranking would yield approximately 0.034 on C/C++ and 0.039 on Java. CodeBERT therefore achieved approximately four to five times the random PR-AUC baseline.

Nevertheless, absolute performance remained weak. Even the best detector had precision 0.171, meaning most alerts were false positives, and recall 0.438, meaning more than half of true vulnerabilities were missed.

RoBERTa C/C++ failed as a thresholded classifier. Its selected threshold was the lower boundary of the search, 0.10, and every test sample was classified as vulnerable. The ROC-AUC of 0.720 indicates some ordering information, but the probabilities were unsuitable for the specified operating thresholds.

## 13. CVSS regression results

| Model | Dataset | MAE `[0,1]` | RMSE `[0,1]` | MAE `[0,10]` | RMSE `[0,10]` |
|---|---|---:|---:|---:|---:|
| CodeBERT | C/C++ | 0.171 | 0.204 | 1.710 | 2.040 |
| CodeBERT | Java | 0.159 | 0.195 | 1.591 | 1.953 |
| RoBERTa | C/C++ | **0.153** | **0.182** | **1.533** | **1.818** |
| RoBERTa | Java | 0.157 | 0.188 | 1.572 | 1.883 |

RoBERTa produced slightly lower regression error than CodeBERT. However, an average error of approximately 1.5–1.7 CVSS points remains large near operational severity boundaries. For example, an error of this magnitude can move a prediction from Medium to High or from High to Critical.

The regression metric was computed only on true vulnerable test examples with valid scores. It therefore evaluates the score head independently from vulnerability detection.

## 14. End-to-end High/Critical gate

| Model | Dataset | Precision | Recall | F1 | True High/Critical | Predicted blocks |
|---|---|---:|---:|---:|---:|---:|
| CodeBERT | C/C++ | 0.000 | 0.000 | 0.000 | 752 | 0 |
| CodeBERT | Java | 0.000 | 0.000 | 0.000 | 81 | 0 |
| RoBERTa | C/C++ | 0.000 | 0.000 | 0.000 | 752 | 0 |
| RoBERTa | Java | 0.222 | 0.025 | 0.044 | 81 | 9 |

The gate was ineffective. Three configurations blocked no samples. RoBERTa Java blocked nine samples but found only two of 81 true High/Critical vulnerabilities. The most likely explanation is compression of regression predictions toward the mean, such that few predictions reached the fixed normalized threshold of 0.70. This behavior can coexist with moderate MAE because MAE does not specifically reward correct identification of the upper tail.

## 15. Comparison with Beyond Balance

### 15.1 Metric compatibility

The old summary used fields named `Average Precision`, `Average Recall`, and `Average F1`. These are macro classification metrics over output classes. They are not the same as the new PR-AUC/Average Precision ranking metric. Comparing old `Average Precision` directly with new `pr_auc` would be incorrect.

For an approximate vulnerability comparison, macro metrics were reconstructed from the new confusion matrices:

| Pipeline | Model and data | Macro F1 | Accuracy | Observed behavior |
|---|---|---:|---:|---|
| Beyond Balance balanced | CodeBERT, earlier data | 0.605 | 0.810 | Learned both classes according to summary |
| Beyond Balance unbalanced | CodeBERT, earlier data | 0.485 | 0.942 | Majority-class behavior |
| New dual-head | CodeBERT C/C++ | 0.597 | 0.940 | Detected 300 vulnerabilities |
| New dual-head | CodeBERT Java | 0.595 | 0.895 | Detected 78 vulnerabilities |
| Beyond Balance balanced | RoBERTa, earlier data | 0.482 | 0.640 | Weak performance |
| Beyond Balance unbalanced | RoBERTa, earlier data | 0.485 | 0.942 | Majority-class behavior |
| New dual-head | RoBERTa C/C++ | 0.033 | 0.034 | All-positive collapse |
| New dual-head | RoBERTa Java | 0.576 | 0.885 | Detected 71 vulnerabilities |

These figures do not establish a controlled model-to-model improvement because the datasets differ. The old campaign used a smaller dataset and, in its initial form, abstracted functions. The new campaign used new language-specific splits and raw code. Training distributions, loss functions, output representations, and hyperparameters also changed.

### 15.2 Vulnerability detection

The old unbalanced CodeBERT and RoBERTa results both had macro recall 0.5, macro F1 0.485, and accuracy 0.942. Together with the earlier raw-prediction investigation, these figures are consistent with majority-class prediction: the high accuracy largely reflected the number of non-vulnerable examples.

The new CodeBERT models were more informative. They identified true vulnerabilities, achieved PR-AUC well above prevalence, and reached approximate macro F1 near 0.60. The new CodeBERT pipeline therefore represents a meaningful improvement over the old unbalanced constant-output behavior, although it did not exceed the old balanced CodeBERT summary numerically.

The new RoBERTa result was inconsistent. Java improved relative to both old RoBERTa summary rows, but C/C++ collapsed in the opposite direction by predicting every example as vulnerable.

### 15.3 CVSS prediction

The Beyond Balance balanced score experiments produced macro F1 of 0.0 for both original RoBERTa and CodeBERT; the modified eight-class CodeBERT experiment reached approximately 0.001. The unbalanced score runs reached macro F1 around 0.088, consistent with majority-class behavior.

The new regression heads produced finite MAE and RMSE, demonstrating that they learned a continuous relationship that the old thresholded class outputs did not capture. However, numerical improvement cannot be quantified through F1 because the task definition changed. A controlled comparison would require converting both old and new predictions to the same score categories and evaluating them on the same test set.

### 15.4 Severity and operational gating

The old severity macro F1 ranged from approximately 0.058 to 0.194. The new end-to-end gate achieved F1 from 0.0 to 0.044. These values are not directly comparable: old severity was a multiclass target, whereas the new gate combines binary vulnerability detection with a CVSS threshold. Both nevertheless indicate that severity-oriented operational prediction remains unresolved.

## 16. Interpretation

The new implementation solved several methodological and engineering problems:

- training and evaluation are explicit and inspectable;
- vulnerability detection uses a conventional binary formulation;
- missing scores are masked correctly;
- validation and test are separated during threshold selection;
- checkpoint and evaluation artifacts are compact and reproducible;
- CodeBERT no longer collapses to constant majority predictions.

It did not yet produce a deployment-quality detector. The best F1 was 0.246, false-positive rates remained operationally costly, and the High/Critical gate was effectively unusable. The appropriate interpretation is therefore not that the new approach solved vulnerability detection, but that it established a functional, controlled baseline and revealed the next modeling problems.

## 17. Threats to validity

### 17.1 Internal validity

- Only one seed was run, so variance is unknown.
- Checkpoint selection used F1 at threshold 0.5, while final inference used calibrated thresholds between 0.10 and 0.36. This mismatch can select a suboptimal checkpoint.
- The threshold search lower bound of 0.10 was active for RoBERTa C/C++, indicating poor calibration or a search boundary problem.
- The score threshold 0.70 was fixed rather than calibrated for the regression head.
- FP16 and CUDA kernels may not be bitwise deterministic.

### 17.2 Construct validity

- Function-level labels may contain noise and may not localize the vulnerable statement.
- Head-and-tail truncation can remove relevant middle regions.
- Regression MAE does not directly measure High/Critical classification quality.
- A shared encoder may create interference between detection and regression tasks.

### 17.3 External validity

- Results cover MegaVul-derived C/C++ and Java splits only.
- Performance on other vulnerability datasets, projects, time periods, and languages is unknown.
- The very low vulnerability prevalence makes results sensitive to dataset construction and deduplication.

### 17.4 Comparison validity

- Beyond Balance and the new pipeline used different datasets, input representations, objectives, and hyperparameters.
- Old macro precision must not be confused with new PR-AUC.
- CVSS classification and CVSS regression are different tasks.

## 18. Recommended next steps

### Phase 1: preserve and diagnose the baseline

Before retraining, freeze the current artifacts and perform inexpensive analyses:

1. Archive code, Slurm files, package versions, model checkpoints, and JSON results.
2. Calculate SHA-256 hashes for all six CSV files.
3. Plot vulnerability probability distributions by class.
4. Plot CVSS target versus prediction and predicted-score histograms.
5. Plot precision-recall and threshold-versus-F1 curves.
6. Calculate bootstrap confidence intervals for F1, PR-AUC, recall, and CVSS MAE.
7. Break results down by project, function length, CWE if available, and CVSS band.

These diagnostics are particularly important for confirming score compression and understanding the RoBERTa C/C++ failure.

### Phase 2: correct evaluation/model-selection alignment

Before a large hyperparameter campaign, revise checkpoint selection:

1. Prefer validation PR-AUC for checkpointing because it is threshold-independent and appropriate for imbalance; or calibrate the threshold at every epoch and select validation-calibrated F1.
2. Add early stopping with a small patience, since validation quality often peaked early.
3. Record per-epoch calibrated thresholds and score distributions.
4. Preserve both the best-PR-AUC and best-calibrated-F1 checkpoints when they differ.

This change is likely more important than simply increasing epochs.

### Phase 3: run a small, controlled training matrix

Do not begin with a large grid. Use the following sequence so each change has an interpretable purpose.

#### Experiment A: matched legacy hyperparameters

Run both models with:

```text
epochs = 3
batch size = 8
learning rate = 5e-5
weight decay = 0.0
warmup = 0
seed = 42
```

This makes the optimization settings closer to the earlier Beyond Balance and CodeBERT parser defaults. It will not make the tasks identical, but it isolates part of the effect of the new objective. Because batch size 8 is expensive on C/C++, pilot this configuration on Java first, then run C/C++ only if the result is informative.

#### Experiment B: imbalance weighting

Keep the current architecture and optimizer fixed while comparing:

```text
sqrt class ratio (current)
full negative/positive ratio
```

Optionally add focal loss only after these two are understood. Compare PR-AUC, calibrated F1, and recall at a fixed precision. Do not use accuracy as the selection metric.

#### Experiment C: seeds

For the most promising configuration, run at least three seeds, for example 42, 123, and 2026. Report mean and standard deviation. This is necessary before making strong CodeBERT-versus-RoBERTa claims.

### Phase 4: redesign High/Critical prediction

The fixed regression gate should not be used as the deployment decision in its current form. Recommended options, in increasing order of intervention, are:

1. Calibrate a predicted-score threshold on validation data for High/Critical F1 or for a required recall.
2. Apply a simple calibration model to regression outputs using validation data.
3. Add a third binary `high_critical_head` trained only where CVSS is available.
4. Replace scalar regression with ordinal severity prediction or a joint regression-plus-severity objective.

A dedicated High/Critical head is likely better aligned with the intended CI/CD decision than expecting Smooth L1 regression to model the extreme upper tail.

### Phase 5: pipeline work

The engineering pipeline can be developed now, but the current model should not yet be used as an automatic merge blocker. The recommended division is:

- build an offline inference pipeline with versioned models, batched scanning, JSON output, and configurable thresholds;
- label all decisions as experimental or advisory;
- keep vulnerability and severity thresholds configurable;
- log probabilities and model versions for later calibration;
- postpone enforcement/blocking until target precision and recall are defined and achieved.

This allows pipeline development to proceed without treating weak model results as deployment-ready.

## 19. Recommended decision

The next step should not be an unrestricted hyperparameter search, nor should model development stop entirely in favor of pipeline integration. A focused intermediate plan is preferable:

1. Preserve the current four runs as the official baseline.
2. Perform probability and CVSS-distribution diagnostics.
3. Align checkpoint selection with PR-AUC or calibrated F1 and add early stopping.
4. Run the legacy-matched configuration first on Java.
5. Run one controlled class-weight comparison.
6. Repeat the best configuration across multiple seeds.
7. In parallel, build only the model-agnostic, advisory part of the inference pipeline.
8. Redesign or calibrate High/Critical prediction before implementing any blocking policy.

This plan provides stronger thesis evidence while limiting additional GPU cost. It also creates a clean transition from experimental modeling to a reproducible vulnerability-analysis pipeline.
