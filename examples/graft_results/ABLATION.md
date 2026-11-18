# GBSG ablation study

This study examines the feature-selection penalty and nonlinear residual in
GRAFT. Each of five configurations was evaluated on three folds with seeds
42, 43 and 44, for 45 fits. The nine default-model fits are also reported in
the [baseline experiment](README.md). [results.json](results.json) contains
the full-precision measurements.

## Configurations

The full model uses gate penalties of 0, 0.001, 0.01 and 0.1. A fifth
configuration removes the residual network and keeps the default penalty 0.01.
Penalty zero disables the sparsity penalty but retains stochastic gates.
The linear-only model retains gates, local Kaplan-Meier imputation, ranking
loss and Cox calibration.

All configurations share the source cohort, split memberships, training-only
normalization, numeric seeds, optimizer settings, batch size, 1,000-epoch cap,
patience 8, calibration data and metric definitions described in the baseline
experiment. Checkpoint selection uses validation loss within each configuration.
Test results were not used to choose a configuration or change the defaults.

## Results

Values are means across nine fits. A hard-zero gate is exactly zero after
clamping. The separate count above 0.5 is descriptive and does not measure
how many features were removed.

| Configuration | C-index ↑ | IBS ↓ | Gates > 0.5 | Hard-zero gates | Epochs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full, penalty 0 | 0.6687 | 0.1788 | 5.44 | 0 | 40.7 |
| Full, penalty 0.001 | 0.6684 | 0.1793 | 5.11 | 0 | 33.7 |
| Full, penalty 0.01 | 0.6676 | 0.1795 | 3.56 | 0 | 33.3 |
| Full, penalty 0.1 | 0.6486 | 0.1815 | 1.00 | 6 | 268.3 |
| Linear-only, penalty 0.01 | 0.6596 | 0.1834 | 2.78 | 0 | 40.7 |

Mean gate values are 0.5805, 0.5558, 0.5168, 0.1401 and 0.4899, respectively.
Across-fit sample standard deviations for C-index/IBS are 0.01365/0.00350,
0.01366/0.00386, 0.01387/0.00386, 0.01255/0.00362 and 0.01033/0.00369.

Paired changes below subtract the full model at penalty 0.01 on the same
seed/fold. Positive C-index and negative IBS changes indicate improvement.
Parentheses contain the sample standard deviation of the paired differences.

| Configuration | Δ C-index (SD) | Δ IBS (SD) | Better C-index / IBS |
| --- | ---: | ---: | ---: |
| Full, penalty 0 | +0.001091 (0.001259) | -0.000642 (0.001201) | 9/9, 9/9 |
| Full, penalty 0.001 | +0.000785 (0.000987) | -0.000222 (0.000221) | 9/9, 9/9 |
| Full, penalty 0.1 | -0.018948 (0.007636) | +0.002042 (0.001993) | 0/9, 2/9 |
| Linear-only, penalty 0.01 | -0.007980 (0.013873) | +0.003899 (0.002563) | 0/9, 0/9 |

## Interpretation

Weakening the penalty slightly improves C-index and IBS on this seven-feature
cohort while retaining larger gates. The improvements are small and do not
identify a generally optimal penalty; the default remains 0.01.

Penalty 0.1 zeroes six gates in every fit and lowers C-index in every paired
comparison. Mean IBS also increases. It runs for 170–325 epochs, compared with
21–52 at the default penalty. Since validation loss includes the penalty,
changes in stopping behavior are part of this comparison.

The linear-only model has lower C-index and higher IBS in all nine paired
comparisons. This supports using the residual model under the tested recipe.
However, removing the network changes initialization RNG consumption: identical
numeric seeds do not produce identical initial coefficients. The comparison
therefore does not isolate the residual with all shared initial weights fixed.

Repeated cross-validation reuses patients. The paired summaries are descriptive,
not independent replications or significance tests. The splitting, preprocessing
and calibration qualifications in the baseline report also apply here.

## Running the ablation

The example's `--ablation` option runs all five configurations with matching
partitions and preprocessing. From the repository root:

```sh
# Offline demonstration for one synthetic split.
python examples/gbsg_survival_graft.py --ablation --epochs 3 \
  --output-dir runs/graft-ablation-demo

# Real GBSG: repeat all three folds and seeds for the complete study.
for seed in 42 43 44; do
  for fold in 1 2 3; do
    python examples/gbsg_survival_graft.py --ablation \
      --gbsg-root /path/to/gbsg_csv --protocol graft-cv \
      --seed "$seed" --fold "$fold" --epochs 1000 --patience 8 \
      --output-dir "runs/graft-ablation-${seed}-${fold}"
  done
done
```

Use new output directories. Each configuration has its own `run.json`,
`results.json` and `graft.pt`; `ablation.json` collects all five configurations
for that seed/fold. The recorded study reused the baseline's nine fits, whereas
the command above recomputes them. Synthetic runs demonstrate execution only.
