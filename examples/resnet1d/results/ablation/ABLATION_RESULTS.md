# ResNet1D Hyperparameter Ablation

## Objective

Investigate the effect of learning rate on Real-only
ResNet1D training performance and stability.

## Experimental Design

- Learning rates: 2e-5 and 1e-4.
- Three paired seeds and patient split indices: 0, 1, 2.
- Architecture: ResNet18, base width 64.
- Residual blocks: [2, 2, 2, 2].
- Optimizer: Adam.
- Batch size: 32.
- Maximum epochs: 20.
- Early stopping patience: 5.
- Checkpoint selection: minimum validation loss.
- Training recordings per run: 288.
- Validation recordings per run: 80.
- No held-out test evaluation.

## Results

|   Learning rate | auroc           | auprc           | f1              | validation_loss   | completed_epochs   | selected_epoch    | optimization_steps   | training_minutes   |
|----------------:|:----------------|:----------------|:----------------|:------------------|:-------------------|:------------------|:---------------------|:-------------------|
|          2e-05  | 0.8123 ± 0.2806 | 0.8609 ± 0.2115 | 0.6235 ± 0.5417 | 0.2933 ± 0.1913   | 15.3333 ± 8.0829   | 12.3333 ± 10.0167 | 138.0000 ± 72.7461   | 6.3408 ± 3.3434    |
|          0.0001 | 0.9651 ± 0.0196 | 0.9766 ± 0.0140 | 0.9084 ± 0.0516 | 0.1778 ± 0.0534   | 16.6667 ± 0.5774   | 11.6667 ± 0.5774  | 150.0000 ± 5.1962    | 6.9547 ± 0.2976    |

## Findings

The higher learning rate improved mean validation
AUROC by 0.1528
(15.28 percentage points).

It improved AUROC in 2
of three paired runs.

The most substantial improvement occurred in Seed 1,
where validation AUROC increased from
0.4896 to
0.9518.

The higher learning rate also reduced observed
between-run variability.

These findings suggest that optimization sensitivity
may contribute to the unstable Real-only baseline
observed in the main experiment.

## Limitations

- Exploratory analysis with only three paired runs.
- Validation results do not establish test performance.
- The average improvement is largely driven by Seed 1.
- Early stopping produced unequal realized training
  exposures despite identical stopping rules.
- The ablation was conducted after the main experiment.
- It does not establish whether synthetic pretraining
  remains beneficial under separately optimized
  learning rates.
- Main experimental configurations, checkpoints and
  held-out results were not modified.

## Figures

[Aggregated ablation](https://github.com/michaelmoser8875/PyHealth/blob/e6b25e9b7cc31ffd5822bbcb442d9d2a7fea0d77/examples/resnet1d/results/figures/figure_6_learning_rate_ablation.png)

[Paired comparison](https://github.com/michaelmoser8875/PyHealth/blob/e6b25e9b7cc31ffd5822bbcb442d9d2a7fea0d77/examples/resnet1d/results/figures/figure_7_paired_ablation.png)
