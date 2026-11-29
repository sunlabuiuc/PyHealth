# LifeSnaps: learning rate and training budget

Measured on 2026-11-28 with the PyHealth example, using real LifeSnaps data and
frozen pretrained BERT. These are new runs, separate from the historical text,
target and calendar controls and from the independent research reproduction.

## Question and setup

Can learning-rate changes or a larger training budget improve the participant-
held-out result, and does CLSP then outperform its supervised comparator?

- Learning rate: 0.0003, 0.001, 0.003. One rate is used across all stages.
- Budget: 1x or 3x. In supervised/pretrain/probe/fine-tune order, epochs are
  30/30/10/20 or 90/90/30/60. All stages scale together; pretraining duration is
  not isolated. These are maximum epochs, with validation-selected classification
  checkpoints; contrastive pretraining uses its final epoch.
- Seeds: 0, 1, 2. Six configurations per seed; each trains both supervised and
  CLSP models: 18 paired executions, or 36 fitted model pipelines.
- Fixed: Adam, batch512, dropout0.1, reference differentiable soft targets,
  256 training-only pretraining days, frozen bert-base-uncased embeddings,
  default architecture, participant60/20/20 split and train-only quantile scaling.
- Within each seed, all candidates have identical splits, preprocessing and text
  cache keys. Test sizes are37/46/39 labeled days. Validation AUC selects each
  classification checkpoint and each model's configuration independently.
- Prespecified default: lr0.001, budget1. Exact configuration ties prefer smaller
  budget, then smaller learning rate. Supervised and CLSP get the same candidate
  count, but CLSP uses more total training stages and is not compute-matched.
- CPU execution with one PyTorch thread and OMP/MKL thread limits of1.

All scores are probability ROC-AUC percentages, mean +/- population SD across
three seeds. SD is not a confidence interval; seeds change both participant split
and initialization, and their participants overlap. The configuration grid is
compared on validation data. Selection is saved before scoring the prespecified
default and selected checkpoints on test data. No test-score reselection occurs.
Checkpoint round trips reproduce validation scores. Class-presence checks use
split labels before training; test performance is not evaluated during search.

## Validation comparison

| Learning rate | Budget multiplier | supervised validation AUC (%) | clsp validation AUC (%) |
|---|---|---|---|
| 0.0003 | 1 | 59.31 +/- 3.68 | 53.51 +/- 4.80 |
| 0.001 | 1 | 62.01 +/- 2.17 | 57.44 +/- 4.78 |
| 0.003 | 1 | 58.23 +/- 6.15 | 59.33 +/- 5.60 |
| 0.0003 | 3 | 60.48 +/- 3.10 | 60.06 +/- 6.56 |
| 0.001 | 3 | 62.30 +/- 2.36 | 56.67 +/- 6.58 |
| 0.003 | 3 | 58.23 +/- 6.15 | 67.93 +/- 7.57 |

## Test comparison after selection

| Model | Prespecified default test AUC (%) | Validation-selected test AUC (%) |
|---|---|---|
| supervised | 52.72 +/- 4.82 | 56.83 +/- 11.42 |
| clsp | 50.36 +/- 11.34 | 52.58 +/- 6.44 |

| Seed | Model | Selected learning rate | Selected budget_scale | Test AUC (%) |
|---|---|---|---|---|
| 0 | supervised | 0.0003 | 3 | 72.76 |
| 0 | clsp | 0.003 | 3 | 51.28 |
| 1 | supervised | 0.003 | 1 | 51.17 |
| 1 | clsp | 0.003 | 1 | 61.04 |
| 2 | supervised | 0.001 | 1 | 46.57 |
| 2 | clsp | 0.003 | 3 | 45.43 |

![Validation sensitivity and selected-test comparison](lifesnaps_hyperparameters.png)

## Findings

At lr0.003, increasing the budget raises CLSP mean validation AUC from59.33 to
67.93%; at lr0.001 it changes57.44 to56.67%. Thus the benefit of more epochs
depends on learning rate. In supervised training, lr0.001 has the highest mean
validation score at either budget, and the larger budget changes it only slightly.

Validation-selected CLSP improves mean test AUC from50.36 to52.58% (+2.23 percentage
points before rounding); supervised changes52.72 to56.83% (+4.12 points). These
averages hide variable paired changes: CLSP improves in two seeds and falls in
one; supervised improves in one, falls in one and is unchanged in one. Selected
CLSP exceeds the selected supervised comparator in only one of three seeds.
This search does not establish a stable CLSP advantage or a reliable benefit
from simply increasing training time. Better validation scores did not reliably
translate into better held-out-participant scores.

The new default runs are not numerically identical to the historical
52.83/50.03% supervised/CLSP control means. Auditing confirmed identical splits,
preprocessing and text cache keys, but tiny early numerical differences and later
checkpoint choices differ. The precise numerical cause was not isolated. All
comparisons above use newly rerun defaults within this grid; historical control
results remain unchanged and are not pooled with these runs.

The test participants had already been examined in earlier project studies, so
this is exploratory follow-up, not independent confirmation. Three small splits,
a limited grid, fixed256-day pretraining subset and validation checkpoint
sensitivity limit generalization. Neither longer training nor more pretraining
data has been exhaustively tested. Loss curves describe optimization; declining
training loss alone does not establish generalization.

## Reproduce and inspect

From the repository root, with the LifeSnaps data and BERT files prepared as in
[README](README.md):

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python examples/lifesnaps_stressdetection_wearable_clsp_grid.py \
  --root /path/to/rais_anonymized --output /tmp/lifesnaps-hyperparameters
```

The root entry point delegates to the [grid implementation](lifesnaps_stressdetection_wearable_clsp_grid.py).
`--text-cache-root` optionally reuses compatible embeddings. `--resume` requires
an identical saved plan and source hashes. `--synthetic --seeds 0` performs an
offline software check with random text vectors and one epoch per base stage.

Public evidence: [validation grid](lifesnaps_validation_grid.csv),
[selected/default test rows](lifesnaps_selected_test.csv),
[epoch losses and validation curves](lifesnaps_learning_curves.csv).
Local outputs additionally retain plan/source hashes, selection, splits,
preprocessing, checkpoints and private predictions. Those local artifacts are
excluded from the contribution. The grid ran with the pre-generalization stress
label interface; inferring that same label from the schema preserves its math.
The source hashes in the recorded run describe the executed version.

The existing [MLP feature/task experiment](lifesnaps_stressdetection_findings.md)
answers the separate Dataset/Task question; these model grids do not replace it.
The [SleepEDF study](sleepedf_hyperparameters.md) additionally tests the model's
supervised interface on an existing upstream PyHealth dataset.
