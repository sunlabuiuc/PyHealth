# Research Results

## Project

Boosting Phonocardiogram Classification Performance
with Function-Generated Data

CS 598 — Deep Learning for Healthcare, Fall 2026

## Contributors

- Franko Hysaj (fhysaj2@illinois.edu): ResNet1D model,
  model tests, hyperparameter ablation and experimental execution.
- Michael Moser (mjmoser2@illinois.edu): BMD-HS task,
  patient splitting and task ablation.
- Tejaswi Sapkota (sapkota3@illinois.edu): synthetic PCG
  generation and integrated experimental workflow.

Reference paper:
[Nonaka et al.](https://proceedings.mlr.press/v297/nonaka26a.html)

## Research Objective

Investigate whether synthetic heart-sound pretraining
improves real-world aortic stenosis classification
using a waveform-based 1D ResNet18.

## Dataset

- Original BMD-HS dataset: 109 patients, 872 recordings.
- Eligible binary classification cohort: 58 patients,
  464 recordings.
- Excluded patients: 51.
- Training per run: 36 patients, 288 recordings.
- Validation per run: 10 patients, 80 recordings.
- Fixed test cohort: 12 patients, 96 recordings.
- Test class distribution: 64 AS and 32 Normal recordings.
- Synthetic training pool: 10,000 recordings.
- Synthetic validation pool: 2,000 recordings.
- Splitting was performed at patient level.

The shared original real dataset was stored under
smoke-data/real. The full experiment used its own
full-mode split plans and synthetic data.

## Experimental Setup

- Model: 1D ResNet18.
- Residual blocks: [2, 2, 2, 2].
- Base width: 64.
- Learning rate: 0.00002.
- Batch size: 32.
- Waveform normalization enabled.
- No data augmentation.
- Optimizer: Adam.
- Early stopping patience: 5 validation evaluations.
- Validation frequency: every epoch.
- Checkpoint selection: minimum validation loss.
- Maximum epochs: Real 50, Syn 30, Syn-to-Real 50, Mixed 50.
- Positive class: AS, including AS with co-occurring disease.
- Negative class: Normal.
- Other-disease-only and unavailable diagnoses excluded.
- Five seeded runs.
- Classification threshold: 0.5.
- GPU: NVIDIA Tesla T4.

## Training Protocols

1. Real: training exclusively on real recordings.
2. Syn: training exclusively on synthetic recordings.
3. Syn-to-Real: synthetic pretraining followed by
   real-data fine-tuning.
4. Mixed: joint training on real and synthetic data.

Mixed training constitutes our proposed novel
research extension.

## Final Held-Out Results

All results represent mean plus or minus sample
standard deviation across five runs.

| Protocol   | AUROC           | AUPRC           | F1              | Sensitivity     | Specificity     | PPV             | NPV             |
|:-----------|:----------------|:----------------|:----------------|:----------------|:----------------|:----------------|:----------------|
| Real       | 0.8326 ± 0.2125 | 0.8911 ± 0.1405 | 0.6768 ± 0.3800 | 0.6250 ± 0.3551 | 0.9000 ± 0.0601 | 0.7412 ± 0.4144 | 0.6053 ± 0.1629 |
| Syn        | 0.5408 ± 0.0481 | 0.6923 ± 0.0372 | 0.7836 ± 0.0451 | 0.9406 ± 0.1328 | 0.1000 ± 0.1717 | 0.6782 ± 0.0143 | 0.6813 ± 0.4595 |
| Syn → Real | 0.9380 ± 0.0070 | 0.9608 ± 0.0053 | 0.8489 ± 0.0476 | 0.7750 ± 0.0809 | 0.9062 ± 0.0383 | 0.9441 ± 0.0171 | 0.6757 ± 0.0675 |
| Mixed      | 0.8907 ± 0.0159 | 0.9429 ± 0.0082 | 0.7514 ± 0.0682 | 0.6469 ± 0.1238 | 0.8750 ± 0.1013 | 0.9219 ± 0.0520 | 0.5653 ± 0.0685 |

## Comparison With Original Paper

| Protocol   | Original AUROC   | Our AUROC       |
|:-----------|:-----------------|:----------------|
| Real       | 0.7165 ± 0.0351  | 0.8326 ± 0.2125 |
| Syn        | 0.5000 ± 0.0000  | 0.5408 ± 0.0481 |
| Syn → Real | 0.7857 ± 0.0074  | 0.9380 ± 0.0070 |
| Mixed      | Not reported     | 0.8907 ± 0.0159 |

The original benchmark is Table 17 of Nonaka et al.
(2025), ResNet18, BMD-HS, Normal versus AS.

## Principal Findings

- Synthetic pretraining improved mean test AUROC by
  0.1054
  (12.66%
  relative improvement).

- Synthetic pretraining outperformed Real-only
  training in 4 of five runs.

- Mixed training improved mean AUROC over Real-only
  training by
  6.98%
  relative.

- Sequential synthetic pretraining outperformed
  Mixed training in all five runs.

- Synthetic-only training generalized poorly to real
  recordings despite near-perfect synthetic validation.

- Synthetic pretraining substantially reduced
  observed between-run variability.

## Limitations

- This is a partial reproduction, not an exact
  replication of the original study.

- The cohort, splits, preprocessing, training
  configuration and absence of augmentation differ
  from the original paper.

- The main four-protocol comparison uses one model, one disease and one public
  dataset were investigated.

- The held-out cohort contains only 12 patients.
  Recordings from the same patient are correlated.

- All five runs share the same held-out cohort.
  Standard deviations describe between-run
  variability, not independent population uncertainty.

- Real-only Run 1 performed unusually poorly.
  This run is retained in all official results.

- An exploratory sensitivity analysis excluding
  Run 1 produces a paired mean AUROC improvement
  of 0.0112. This is supplementary
  analysis, not a replacement for the main result.

- Early stopping resulted in different realized
  optimization steps and training exposures.

- Training was interrupted and successfully resumed
  using saved checkpoints. Numerical equivalence
  to uninterrupted training was not established.

- Undefined predictive values were reported as zero,
  following the evaluation implementation.

- The observed findings do not establish clinical
  diagnostic effectiveness.

## Supplementary Hyperparameter Ablation

A separate, post-experiment validation-only ablation compared
learning rates 2e-5 and 1e-4 across three paired patient splits.

| Learning rate | Validation AUROC | AUPRC | F1 |
|---|---|---|---|
| 2e-5 | 0.8123 ± 0.2806 | 0.8609 ± 0.2115 | 0.6235 ± 0.5417 |
| 1e-4 | 0.9651 ± 0.0196 | 0.9766 ± 0.0140 | 0.9084 ± 0.0516 |

The higher learning rate improved mean validation AUROC
by 0.1528, primarily through improved performance in Run 1.

This suggests that optimization sensitivity may contribute
to the unstable Real-only baseline. It does not establish
whether synthetic pretraining retains its advantage under
separately optimized learning rates.

The original held-out results remain unchanged. No additional
test predictions were generated for this ablation.

See [Hyperparameter ablation results](ablation/ABLATION_RESULTS.md).

## Reproducibility

Experimental source revision:

`507ab69a9906bf6b248a76f45a9cc72d9f97cb1d`

Execution environment:

- Python 3.13.16
- PyTorch 2.14.1+cu130
- NumPy 2.4.6
- NVIDIA Tesla T4

The final submission branch was subsequently rebased onto
newer upstream PyHealth code. The reported experiments
were conducted on the original revision above.

All 20 selected checkpoints were frozen before
held-out evaluation.

Frozen configuration SHA-256:

`5d349a3b3eb1d004e9dc08d41ade87bcd8bf8790b79472a4ae693871bd3775e4`

All per-run metrics, aggregate statistics and
publication figures are provided alongside this
document.

## Figures

### Original Paper Comparison

[Paper comparison](https://github.com/michaelmoser8875/PyHealth/blob/e6b25e9b7cc31ffd5822bbcb442d9d2a7fea0d77/examples/resnet1d/results/figures/figure_1_paper_comparison.png)

### Performance Across Runs

[Run stability](https://github.com/michaelmoser8875/PyHealth/blob/e6b25e9b7cc31ffd5822bbcb442d9d2a7fea0d77/examples/resnet1d/results/figures/figure_2_run_stability.png)

### Aggregated Performance

[Aggregated performance](https://github.com/michaelmoser8875/PyHealth/blob/e6b25e9b7cc31ffd5822bbcb442d9d2a7fea0d77/examples/resnet1d/results/figures/figure_3_aggregated_performance.png)

### ROC Curves

[ROC curves](https://github.com/michaelmoser8875/PyHealth/blob/e6b25e9b7cc31ffd5822bbcb442d9d2a7fea0d77/examples/resnet1d/results/figures/figure_4_roc_curves.png)

### Precision-Recall Curves

[Precision-recall curves](https://github.com/michaelmoser8875/PyHealth/blob/e6b25e9b7cc31ffd5822bbcb442d9d2a7fea0d77/examples/resnet1d/results/figures/figure_5_precision_recall_curves.png)

## Conclusion

Our partial reproduction supports the central finding
that synthetic pretraining followed by real-data
fine-tuning can improve heart-sound classification.
The proposed Mixed training extension improved
average AUROC relative to Real-only training but
did not outperform sequential pretraining in this
experimental setting.
