# Existing SleepEDF dataset: learning rate and dropout

Measured on 2026-11-28 using the existing upstream PyHealth `SleepEDFDataset`.
This is a supervised portability experiment for `WearableCLSP`, not stress
prediction, cross-dataset transfer of fitted weights or text contrastive pretraining.

## Question and setup

How sensitive is the supervised encoder to learning rate and dropout on a dataset
that already exists in PyHealth?

- Data: the first night of the first10 prespecified Sleep Cassette participants
  from [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/).
  The pilot contains2,560 windows, of which1,809 are awake. No balancing is applied.
- Native dataset events feed an example-local task. Each30-second window contains
  two EEG channels and horizontal EOG, sampled at100Hz. For each channel, RMS
  amplitude in microvolts is calculated in24 consecutive1.25-second bins and
  transformed by log1p. The input tensor is3x24, not LifeSnaps hourly measurements.
  Context contains age and sex. Awake is1; scored stages1/2/3/4/R are0;
  unknown/movement annotations are omitted. At most256 evenly spaced valid
  windows per recording are selected, without sampling by class.
- Seeds0/1/2 each split participants60/20/20 (6 train,2 validation,2 test).
  Each test split has512 windows; the independent participant count is only2.
  Normalization is fitted only on training participants.
- Learning rates0.0003/0.001/0.003 crossed with dropout0/0.1:18 supervised models.
  Adam, batch128,20 maximum epochs, default encoder dimensions, no BERT, no
  pretrained LifeSnaps weights. All candidates share within-seed inputs/splits.
- Best validation AUC selects epochs and configurations. Prespecified default is
  lr0.001/dropout0.1. Exact ties prefer lower rate then lower dropout.
  Both selected and default checkpoints are evaluated after selection is saved.
- One PyTorch CPU thread, OMP/MKL limits1. The model infers the binary `awake`
  target from its schema; it is not renamed `stress` for this experiment.

All scores are probability ROC-AUC percentages, mean +/- population SD across
three seeds. SD is not a confidence interval; seeds change both participant split
and initialization, and their participants overlap. The configuration grid is
compared on validation data. Selection is saved before scoring the prespecified
default and selected checkpoints on test data. No test-score reselection occurs.
Checkpoint round trips reproduce validation scores. Class-presence checks use
split labels before training; test performance is not evaluated during search.

## Validation comparison

| Learning rate | Dropout | supervised validation AUC (%) |
|---|---|---|
| 0.0003 | 0 | 88.57 +/- 5.74 |
| 0.001 | 0 | 91.42 +/- 3.28 |
| 0.003 | 0 | 92.21 +/- 2.86 |
| 0.0003 | 0.1 | 88.24 +/- 5.93 |
| 0.001 | 0.1 | 91.53 +/- 3.30 |
| 0.003 | 0.1 | 92.49 +/- 2.66 |

## Test comparison after selection

| Model | Prespecified default test AUC (%) | Validation-selected test AUC (%) |
|---|---|---|
| supervised | 85.27 +/- 0.73 | 85.19 +/- 1.55 |

| Seed | Model | Selected learning rate | Selected dropout | Test AUC (%) |
|---|---|---|---|---|
| 0 | supervised | 0.003 | 0.1 | 85.94 |
| 1 | supervised | 0.003 | 0.0 | 83.03 |
| 2 | supervised | 0.003 | 0.1 | 86.61 |

![Learning-rate/dropout validation and test comparison](sleepedf_hyperparameters.png)

## Findings

Mean validation AUC increases with learning rate in this tested range at both
dropout settings. Dropout0.1 changes the mean by-0.33,+0.11,+0.28 percentage
points at rates0.0003,0.001,0.003 respectively; it is not consistently beneficial.
All three seeds choose lr0.003, but they do not all choose the same dropout.

Validation selection does not improve mean test AUC:85.19% versus85.27% for the
prespecified default. Two seeds improve and one declines enough to offset them.
This is evidence of validation/test variability, not proof of equivalence,
statistical superiority of the default or a universal best hyperparameter.
The small ten-participant cohort and only two validation/test people per split
limit certainty; thousands of windows do not create thousands of independent people.

This supplies runnable hyperparameter comparisons on an existing PyHealth
dataset, with measured settings and findings. It validates only the supervised
mode's adaptation; LifeSnaps remains the primary stress/text-pretraining study.
The binary sleep/wake task and RMS features are illustrative and do not reproduce
a standard sleep-stage benchmark or establish a clinical result.

## Reproduce and inspect

Prepare `SC-subjects.xls` and matching PSG/hypnogram files under
`sleep-cassette/`, using the official release linked above. Use a writable root;
the existing metadata parser creates `sleepedf-cassette-pyhealth.csv`, and the
example retains downloaded recordings. The published pilot uses only10 first
nights; supplying a different cohort produces a different experiment.

```sh
python -m pip install xlrd
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python examples/sleepedf_sleepwake_wearable_clsp.py \
  --root /path/to/sleep-edfx --seeds 0 1 2 --epochs 20 \
  --output /tmp/sleepedf-hyperparameters
```

The root entry point delegates to the [grid implementation](sleepedf_sleepwake_wearable_clsp.py),
which uses [window/task helpers](sleepedf_sleepwake_utils.py). An offline check is available:

```sh
python examples/sleepedf_sleepwake_wearable_clsp.py --synthetic \
  --seeds 0 --epochs 1 --output /tmp/sleepedf-grid-smoke
```

The synthetic scores are software validation only. Public evidence is limited to
[validation grid](sleepedf_validation_grid.csv), [selected/default test rows](sleepedf_selected_test.csv)
and [learning curves](sleepedf_learning_curves.csv). Plans with source hashes,
participant splits, train-fitted transforms and weights remain local. Both this
study and the [LifeSnaps rate/budget study](lifesnaps_hyperparameters.md) retain
negative findings and separate validation performance from selected-test evidence.
