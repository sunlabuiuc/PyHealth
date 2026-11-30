# WHAS500 reproduction and constraint-window ablation

We reproduced Section 4.1 of [Jin et al. (CHIL 2025)](https://proceedings.mlr.press/v287/jin25a.html) on the public WHAS500 benchmark (500 patients, 14 covariates, 215 observed events). Each of 50 trials used a patient-disjoint 300/100/100 split, training-only scaling, nested covariate replacements on held-out data, and validation-only radius selection. See the [example instructions](whas500_survival_drlcox_README.md) for the protocol.

## Reproduction (γ = 3)

Mean test discrimination over seeds 42–91. Shift 0 is clean; shift 8 replaces eight predictors.

| Model | C-index, shift 0 | C-index, shift 8 | iAUC, shift 0 | iAUC, shift 8 |
|---|---:|---:|---:|---:|
| DRL-Cox | 0.7664 | **0.5879** | 0.7931 | **0.5988** |
| Regular Cox | **0.7704** | 0.5112 | **0.7983** | 0.5103 |
| Ridge Cox | 0.7690 | 0.5184 | 0.7977 | 0.5187 |
| Lasso Cox | 0.7621 | 0.5196 | 0.7922 | 0.5213 |
| Elastic-net Cox | 0.7408 | 0.4936 | 0.7756 | 0.4903 |

DRL-Cox had the highest mean C-index and iAUC among these five methods at each shifted level (1–8). At shift 8 its paired advantages over regular Cox were 7.67 and 8.85 percentage points, respectively. Across the eight shared shift levels, the mean absolute differences from the published DRL-Cox curves (approximately digitized from Figure 1) were 0.70 pp for C-index and 0.56 pp for iAUC. The results reproduce the central robustness trend, not every published point: our fixed partitions, nested perturbations and CLARABEL solver differ from the reference run.

## Constraint-window ablation

A separate 50-trial experiment used γ = 1, 3, 5 and 10 at shifts 0, 1, 4 and 8. For each seed and shift, all windows shared the radius selected by γ = 3 on validation. The ablation used tie-inclusive risk sets and training-based iAUC censoring weights; its absolute scores should be interpreted separately from the reference-mode reproduction.

| γ | Mean five-radius fitting path (s) | Mean shift-8 C-index | Mean shift-8 iAUC |
|---:|---:|---:|---:|
| 1 | 0.367 | 0.5848 | 0.6016 |
| 3 | 0.699 | 0.5849 | 0.6018 |
| 5 | 1.122 | 0.5851 | 0.6019 |
| 10 | 2.543 | 0.5841 | 0.6010 |

The mean fitting path was 6.93 times longer at γ = 10 than at γ = 1, while the spread of the mean discrimination scores was below 0.11 percentage points for either metric. Retaining more constraints increased cost without a consistent discrimination gain under these covariate-only shifts.

Both measured real-data runs completed all candidate fits and metric evaluations (reproduction: 650 fits, 2,250 evaluations; ablation: 1,000 fits, 1,600 evaluations). The synthetic full-pipeline smoke run completed all 24 evaluations. Some fits had an `optimal_inaccurate` status; the solver independently checked their objective, and the fully optimal-only sensitivity analysis supported the same findings. Limitations include a single historical dataset, overlapping splits across seeds, simulated covariate shifts, and a bounded radius grid. The public benchmark includes length of stay; these results are not a prospective admission-time clinical evaluation.

The recorded runs used Python 3.12.16, CVXPY 1.9.3, CLARABEL 0.11.1, lifelines 0.30.3 and scikit-survival 0.28.0. Run the example to regenerate the complete CSVs, configurations and plots locally:

```bash
python examples/whas500_survival_drlcox.py --profile reproduction --trials 50 --strict
python examples/whas500_survival_drlcox.py --profile ablation --trials 50 --strict
```
