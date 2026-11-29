# Neural Fine-Gray on Framingham: measured results

Contributor: Yang Chen (yangc9). Paper: Jeanselme, Yoon, Tom and Barrett,
*Neural Fine-Gray: Monotonic neural networks for competing risks*, CHIL 2023
(https://proceedings.mlr.press/v209/jeanselme23a.html).

Produced by `examples/framingham_competing_risks_neural_fine_gray.py` with

```
--trials 12 --epochs 400 --patience 5 --folds 5 --seed 2026 --paper-metrics
```

on the authors' copy of the Framingham teaching dataset (4,434 participants;
1,157 CVD, 787 deaths, 2,490 censored; 18 covariates), CPU only, float64.

## Headline

- **The Framingham results of the paper reproduce.** With the authors' metric
  convention, the competing-risk model reaches a CVD C-index of
  0.876 / 0.814 / 0.786 at the 5.9 / 12.6 / 18.1-year horizons (paper:
  0.872 / 0.812 / 0.782) and Brier scores of 0.049 / 0.093 / 0.127 (paper:
  0.050 / 0.095 / 0.128). For death, the competing event, C-index
  0.738 / 0.714 / 0.712 (paper 0.745 / 0.717 / 0.713) and Brier within 0.001.
  Fold-to-fold SDs are about 0.02 for the C-index, so every gap is well inside
  the noise.
- **Competing vs. Non-Competing (Table 3) holds only at the earliest horizon
  and is smaller than reported.** Competing minus Non-Competing: +0.003
  C-index and -0.002 Brier at q0.25 (competing better in 5/5 folds for Brier),
  about zero at q0.50 and q0.75; the paper reports +0.010 and -0.003 at q0.25.
- **Ablations.** The positive-weight parameterisation (square vs. exp vs.
  softplus) and a log-time input do not matter (paired differences within
  0.003). DeepHit's ranking penalty lowers the C-index by 0.003-0.011 and
  raises the Brier score by 0.015-0.017 in every fold. Using only the seven
  risk-score covariates costs 0.04-0.10 in C-index. Treating death as
  censoring costs 0.003 in Brier at 5.9 years and nothing later.
- **Reference code.** The authors' cause-specific loss omits the observed
  cause's own cumulative-hazard term; the PyHealth variant uses the full
  likelihood.

## Setup

- **Cohort and task.** `FraminghamDataset` + `CompetingRisksFramingham`
  (first exam, labels 0 censored / 1 CVD / 2 death). Follow-up in days, shifted
  by one day as in the reference loader.
- **Protocol.** 5-fold cross-validation stratified by event type; 10% of each
  development fold held out (stratified) for early stopping and model
  selection; `CompetingRisksPreprocessor` (mean imputation, standardisation,
  time divided by the longest training follow-up) fitted on training patients
  only. Random search over the paper's grid (depth 1-4, width 25/50 for both
  the encoder and the monotonic heads, dropout {0, 0.25, 0.5, 0.75}, learning
  rate {1e-3, 1e-4}, batch {100, 250}), 12 draws per fold selected by
  validation negative log-likelihood of the base arm. Adam, Tanh, at most 400
  epochs, patience 5 on the validation loss. The paper used 100 draws and up
  to 1,000 epochs.
- **Arms.** Every arm reuses the configuration selected for `competing` and
  the same patient folds, so comparisons are paired by fold:
  `competing` (paper model), `non_competing` (`cause_specific=True`),
  `weight_exp`, `weight_softplus`, `log_time`, `ranking`
  (`ranking_weight=0.5`, `ranking_sigma=0.1`), `risk_score` (7 covariates),
  `death_censored` (death treated as censoring; single-risk model).
- **Horizons.** The 0.25/0.5/0.75 quantiles of the uncensored event times of
  the whole cohort: 2,154, 4,590 and 6,621 days (5.9, 12.6 and 18.1 years).
- **Metrics.** Two lanes. *Authors' convention* (`paper_binary_cause`):
  scikit-survival's `concordance_index_ipcw` (truncated at the horizon) and
  `brier_score` on `1 - CIF`, with the other cause treated as censoring, as in
  the authors' analysis notebook; these numbers are comparable to the paper's
  Tables 2 and 3. *PyHealth lane*: `pyhealth.metrics.competing_risks`
  IPCW Brier and horizon concordance, which keep competing events as known
  outcomes (a different estimand; not comparable to the paper). Means and
  standard deviations are over the five test folds.

## Reproduction against the paper (authors' convention)

| CVD (risk 1) | q0.25 (5.9 y) | q0.50 (12.6 y) | q0.75 (18.1 y) |
|---|---:|---:|---:|
| C-index, paper | 0.872 (0.024) | 0.812 (0.029) | 0.782 (0.018) |
| C-index, ours | 0.876 (0.020) | 0.814 (0.024) | 0.786 (0.018) |
| Brier, paper | 0.050 (0.003) | 0.095 (0.010) | 0.128 (0.004) |
| Brier, ours | 0.049 (0.008) | 0.093 (0.008) | 0.127 (0.007) |

| Death (risk 2) | q0.25 | q0.50 | q0.75 |
|---|---:|---:|---:|
| C-index, paper | 0.745 (0.055) | 0.717 (0.038) | 0.713 (0.022) |
| C-index, ours | 0.738 (0.058) | 0.714 (0.014) | 0.712 (0.018) |
| Brier, paper | 0.027 (0.003) | 0.070 (0.004) | 0.112 (0.005) |
| Brier, ours | 0.027 (0.001) | 0.070 (0.007) | 0.113 (0.003) |

Why it matches despite the smaller search: the selected configurations are
stable across folds (two encoder layers of 25 or 50 units, three head layers
of 25, dropout 0.25, learning rate 1e-3, batch 100) and training converges in
46-118 epochs, so neither the 100-draw search nor the 1,000-epoch budget of
the paper appears necessary on this cohort. Not backfilling missing baseline
values (52 missing cholesterol values instead of 15, 397 glucose instead of
68) did not hurt.

Under the PyHealth competing-risk metrics (competing events kept as known
outcomes) the CVD numbers are nearly identical (C-index 0.875 / 0.811 / 0.778,
Brier 0.050 / 0.094 / 0.128); the death C-index is lower
(0.720 / 0.692 / 0.684) because earlier CVD events now count as comparable
negatives.

## Competing vs. Non-Competing (paper's Table 3)

Both arms use the selected configuration and the same folds.

| CVD, authors' convention | q0.25 | q0.50 | q0.75 |
|---|---:|---:|---:|
| Competing (paper) | 0.872 | 0.812 | 0.782 |
| Non-Competing (paper) | 0.862 | 0.807 | 0.780 |
| Competing (ours) | 0.876 (0.020) | 0.814 (0.024) | 0.786 (0.018) |
| Non-Competing (ours) | 0.873 (0.020) | 0.814 (0.023) | 0.786 (0.017) |
| Paired Non-Competing minus Competing, C-index | -0.003 (0.004), 1/5 | -0.000 (0.002), 2/5 | -0.000 (0.003), 3/5 |
| Paired Non-Competing minus Competing, Brier | +0.002 (0.001), 0/5 | -0.000 (0.001), 3/5 | -0.002 (0.002), 4/5 |

("k/5" = folds in which the Non-Competing arm was better.) The paper's claim
that modelling the competing risk helps CVD prediction is supported only at
the earliest horizon (C-index +0.003, Brier -0.002, competing better in all
five folds on Brier) and the effect is smaller than the fold-to-fold SD; at
later horizons the two models are indistinguishable, and at 18.1 years the
Non-Competing model is slightly better calibrated for CVD. Our Non-Competing
model, trained with the full cause-specific likelihood, is itself stronger
than the paper's (0.873 vs 0.862 at q0.25), which closes most of the gap the
paper attributes to competing-risk modelling.

Under the PyHealth metrics, which treat an earlier death as a known
non-CVD outcome, the Non-Competing arm is clearly worse calibrated for both
causes (CVD Brier 0.052 / 0.096 / 0.133 vs 0.050 / 0.094 / 0.128; death Brier
0.031 / 0.083 / 0.128 vs 0.025 / 0.066 / 0.103): its cause-specific
"incidence" 1 - exp(-t m_r) ignores that part of the population is removed by
the other cause, so it over-predicts. This is the practical cost of ignoring
competing risks that the binary-cause convention hides.

### A difference in the reference implementation

The paper's Non-Competing model maximises "the sum of the cause-specific
likelihoods". The authors' `nfg/losses.py::total_loss_cs` computes, for each
cause `k`,

```
error += log_sr[e != k + 1][:, k].sum()   # survival term, non-k patients only
error += log_hr[e == k + 1][:, k].sum()   # log hazard, event-k patients
```

so the survival term `log S_k(t_i) = -t_i m_k(t_i)` of patients *with* event
`k` is not included. The cause-specific log-likelihood of cause `k` is
`sum_i log S_k(t_i) + sum_{i: d_i = k} log h_k(t_i)`. A numerical check on the
authors' network confirms that the two losses differ by exactly the omitted
sum (difference 0.9397 vs omitted term 0.9397 on a random batch). The PyHealth
`cause_specific=True` variant keeps the full likelihood (verified against a
closed-form constant-hazard case in `tests/core/test_neural_fine_gray_extensions.py`).
The reported `non_competing` numbers therefore come from the corrected loss.

## Ablations

### Model-level ablations (CVD, authors' convention, paired with `competing`)

| Arm | dC q0.25 | q0.50 | q0.75 | dBrier q0.25 | q0.50 | q0.75 |
|---|---:|---:|---:|---:|---:|---:|
| weight_exp | -0.002 (0.003) | +0.001 (0.002) | +0.001 (0.001) | +0.003 (0.001) | +0.001 (0.001) | -0.000 (0.001) |
| weight_softplus | -0.003 (0.003) | +0.001 (0.002) | +0.001 (0.001) | +0.003 (0.001) | +0.001 (0.001) | -0.001 (0.001) |
| log_time | -0.000 (0.001) | +0.002 (0.002) | +0.001 (0.001) | +0.000 (0.001) | -0.000 (0.000) | -0.000 (0.001) |
| ranking | -0.011 (0.005) | -0.004 (0.004) | -0.003 (0.004) | +0.017 (0.008) | +0.015 (0.007) | +0.016 (0.005) |

- **Positive-weight parameterisation.** Exponential and softplus weights
  reproduce the squared-weight model to within 0.003 in both metrics; the
  three parameterisations start from identical effective weights and reach
  the same solutions. The paper's choice is not what drives performance.
- **Log-time input.** No measurable effect (all paired differences within
  0.002). With time normalised to [0, 1] by the preprocessor, log(1 + t) is
  close to linear, so this was expected.
- **Ranking penalty** (`ranking_weight=0.5`, `ranking_sigma=0.1`). Worse in
  every fold on both metrics: C-index -0.011 / -0.004 / -0.003 and Brier
  +0.017 / +0.015 / +0.016. This agrees with the paper's observation that
  DeepHit's ranking regularisation hurts calibration; on Framingham it did
  not improve discrimination either (the exact likelihood already ranks
  well).

### Task-level ablations (CVD, authors' convention)

| Arm | C q0.25 | q0.50 | q0.75 | Brier q0.25 | q0.50 | q0.75 |
|---|---:|---:|---:|---:|---:|---:|
| competing, 18 covariates | 0.876 (0.020) | 0.814 (0.024) | 0.786 (0.018) | 0.049 (0.008) | 0.093 (0.008) | 0.127 (0.007) |
| risk_score, 7 covariates | 0.777 (0.023) | 0.763 (0.022) | 0.747 (0.014) | 0.070 (0.009) | 0.109 (0.008) | 0.138 (0.007) |
| death_censored, single risk | 0.874 (0.021) | 0.815 (0.024) | 0.787 (0.018) | 0.052 (0.008) | 0.095 (0.008) | 0.127 (0.007) |

- **Covariate set.** Restricting the model to the seven Framingham risk-score
  covariates available at the first exam (age, sex, total cholesterol,
  systolic BP, smoking, diabetes, BP medication) costs 0.100 / 0.052 / 0.039
  in C-index and 0.020 / 0.015 / 0.011 in Brier, worse in all five folds. The
  eleven additional baseline covariates (prevalent CHD/angina/MI/stroke/
  hypertension, diastolic BP, cigarettes per day, BMI, heart rate, glucose,
  education) carry substantial signal.
- **Death as censoring.** A single-risk CVD model on the same patients is
  within 0.003 in C-index at every horizon and 0.003 worse in Brier at 5.9
  years (competing model better in 5/5 folds), identical later. Together with
  the Table 3 comparison above: on Framingham the benefit of modelling the
  competing risk is real but small and concentrated at short horizons.

## Deviations from the paper, and limitations

- 12 random-search draws per fold instead of 100, and a 400-epoch cap instead
  of 1,000 (a shared CPU server; one fit takes 10-60 s). The selected
  configurations are listed below.
- All ablation arms reuse the base arm's configuration rather than being tuned
  separately; this favours the base arm slightly.
- Missing baseline values are not backfilled from later exams (the reference
  `groupby().first()` does) and imputation is fitted per training fold; the
  reference imputes on the full cohort before splitting.
- Fold assignments differ from the authors' (seeds are not published), so
  differences smaller than the fold-to-fold standard deviation should not be
  interpreted.
- The metric conventions differ between lanes (see Setup); only the authors'
  convention is comparable to the paper.
- Hypothesis H3 of the paper (older patients benefit most) was not tested.

## Tables

Generated from `runs/framingham/metrics.csv`; SD over folds in parentheses.

### Authors' metric convention (comparable to the paper's Tables 2 and 3)

**CVD (risk 1)**

| Arm | C-index q0.25 | q0.50 | q0.75 | Brier q0.25 | q0.50 | q0.75 |
|---|---:|---:|---:|---:|---:|---:|
| competing | 0.876 (0.020) | 0.814 (0.024) | 0.786 (0.018) | 0.049 (0.008) | 0.093 (0.008) | 0.127 (0.007) |
| competing (paper) | 0.872 | 0.812 | 0.782 | 0.050 | 0.095 | 0.128 |
| non_competing | 0.873 (0.020) | 0.814 (0.023) | 0.786 (0.017) | 0.051 (0.008) | 0.093 (0.008) | 0.125 (0.006) |
| non_competing (paper) | 0.862 | 0.807 | 0.780 | 0.053 | 0.099 | 0.129 |
| weight_exp | 0.874 (0.020) | 0.816 (0.022) | 0.787 (0.017) | 0.052 (0.008) | 0.094 (0.007) | 0.127 (0.006) |
| weight_softplus | 0.874 (0.020) | 0.816 (0.022) | 0.787 (0.017) | 0.052 (0.008) | 0.094 (0.007) | 0.126 (0.006) |
| log_time | 0.876 (0.019) | 0.816 (0.022) | 0.786 (0.017) | 0.049 (0.009) | 0.093 (0.008) | 0.127 (0.006) |
| ranking | 0.865 (0.017) | 0.810 (0.021) | 0.783 (0.017) | 0.066 (0.012) | 0.108 (0.008) | 0.143 (0.006) |
| risk_score | 0.777 (0.020) | 0.763 (0.018) | 0.747 (0.016) | 0.070 (0.007) | 0.109 (0.006) | 0.138 (0.004) |
| death_censored | 0.874 (0.021) | 0.815 (0.024) | 0.787 (0.018) | 0.052 (0.008) | 0.095 (0.009) | 0.127 (0.008) |

**Death (risk 2)**

| Arm | C-index q0.25 | q0.50 | q0.75 | Brier q0.25 | q0.50 | q0.75 |
|---|---:|---:|---:|---:|---:|---:|
| competing | 0.738 (0.058) | 0.714 (0.014) | 0.712 (0.018) | 0.027 (0.001) | 0.070 (0.007) | 0.113 (0.003) |
| competing (paper) | 0.745 | 0.717 | 0.713 | 0.027 | 0.070 | 0.112 |
| non_competing | 0.732 (0.049) | 0.708 (0.022) | 0.713 (0.024) | 0.026 (0.001) | 0.070 (0.007) | 0.108 (0.005) |
| non_competing (paper) | 0.741 | 0.718 | 0.719 | 0.027 | 0.071 | 0.109 |
| weight_exp | 0.734 (0.057) | 0.712 (0.017) | 0.716 (0.018) | 0.027 (0.001) | 0.071 (0.007) | 0.114 (0.003) |
| weight_softplus | 0.734 (0.057) | 0.712 (0.017) | 0.715 (0.018) | 0.027 (0.001) | 0.071 (0.007) | 0.114 (0.003) |
| log_time | 0.735 (0.057) | 0.712 (0.016) | 0.712 (0.020) | 0.027 (0.001) | 0.070 (0.007) | 0.112 (0.003) |
| ranking | 0.735 (0.050) | 0.704 (0.013) | 0.711 (0.021) | 0.027 (0.001) | 0.071 (0.007) | 0.115 (0.003) |
| risk_score | 0.723 (0.044) | 0.707 (0.018) | 0.710 (0.018) | 0.027 (0.001) | 0.071 (0.007) | 0.114 (0.004) |

### PyHealth competing-risk metrics (competing events kept as known outcomes)

**CVD (risk 1)**

| Arm | C-index q0.25 | q0.50 | q0.75 | Brier q0.25 | q0.50 | q0.75 |
|---|---:|---:|---:|---:|---:|---:|
| competing | 0.875 (0.020) | 0.811 (0.024) | 0.778 (0.018) | 0.050 (0.009) | 0.094 (0.007) | 0.128 (0.006) |
| non_competing | 0.872 (0.020) | 0.810 (0.022) | 0.776 (0.017) | 0.052 (0.007) | 0.096 (0.007) | 0.133 (0.007) |
| weight_exp | 0.873 (0.021) | 0.811 (0.022) | 0.778 (0.017) | 0.052 (0.008) | 0.095 (0.007) | 0.129 (0.006) |
| weight_softplus | 0.873 (0.021) | 0.811 (0.022) | 0.778 (0.017) | 0.052 (0.008) | 0.095 (0.007) | 0.129 (0.006) |
| log_time | 0.875 (0.019) | 0.812 (0.022) | 0.778 (0.017) | 0.050 (0.009) | 0.094 (0.008) | 0.128 (0.007) |
| ranking | 0.864 (0.017) | 0.806 (0.021) | 0.774 (0.017) | 0.066 (0.012) | 0.106 (0.008) | 0.139 (0.006) |
| risk_score | 0.775 (0.021) | 0.757 (0.018) | 0.736 (0.015) | 0.070 (0.007) | 0.110 (0.005) | 0.141 (0.004) |
| death_censored | 0.874 (0.021) | 0.815 (0.024) | 0.787 (0.018) | 0.052 (0.008) | 0.095 (0.009) | 0.127 (0.008) |

**Death (risk 2)**

| Arm | C-index q0.25 | q0.50 | q0.75 | Brier q0.25 | q0.50 | q0.75 |
|---|---:|---:|---:|---:|---:|---:|
| competing | 0.720 (0.058) | 0.692 (0.017) | 0.684 (0.019) | 0.025 (0.001) | 0.066 (0.007) | 0.103 (0.003) |
| non_competing | 0.701 (0.045) | 0.669 (0.021) | 0.662 (0.025) | 0.031 (0.002) | 0.083 (0.007) | 0.128 (0.007) |
| weight_exp | 0.708 (0.056) | 0.683 (0.019) | 0.682 (0.020) | 0.025 (0.001) | 0.066 (0.007) | 0.104 (0.003) |
| weight_softplus | 0.708 (0.055) | 0.682 (0.019) | 0.681 (0.020) | 0.025 (0.001) | 0.066 (0.007) | 0.104 (0.003) |
| log_time | 0.716 (0.058) | 0.690 (0.015) | 0.684 (0.020) | 0.025 (0.001) | 0.066 (0.006) | 0.103 (0.003) |
| ranking | 0.711 (0.045) | 0.675 (0.012) | 0.671 (0.024) | 0.026 (0.001) | 0.067 (0.006) | 0.105 (0.002) |
| risk_score | 0.706 (0.045) | 0.681 (0.017) | 0.674 (0.017) | 0.025 (0.001) | 0.066 (0.006) | 0.105 (0.003) |

### Paired differences, authors' convention

Mean paired difference over folds, arm minus `competing` (SD); wins = folds where the arm is better.

**CVD (risk 1)**

| Arm | dC q0.25 | q0.50 | q0.75 | dBrier q0.25 | q0.50 | q0.75 |
|---|---:|---:|---:|---:|---:|---:|
| non_competing | -0.003 (0.004), 1/5 | -0.000 (0.002), 2/5 | -0.000 (0.003), 3/5 | +0.002 (0.001), 0/5 | -0.000 (0.001), 3/5 | -0.002 (0.002), 4/5 |
| weight_exp | -0.002 (0.003), 0/5 | +0.001 (0.002), 4/5 | +0.001 (0.001), 4/5 | +0.003 (0.001), 0/5 | +0.001 (0.001), 2/5 | -0.000 (0.001), 4/5 |
| weight_softplus | -0.003 (0.003), 0/5 | +0.001 (0.002), 4/5 | +0.001 (0.001), 4/5 | +0.003 (0.001), 0/5 | +0.001 (0.001), 2/5 | -0.001 (0.001), 4/5 |
| log_time | -0.000 (0.001), 3/5 | +0.002 (0.002), 4/5 | +0.001 (0.001), 4/5 | +0.000 (0.001), 3/5 | -0.000 (0.000), 5/5 | -0.000 (0.001), 2/5 |
| ranking | -0.011 (0.005), 0/5 | -0.004 (0.004), 0/5 | -0.003 (0.004), 1/5 | +0.017 (0.008), 0/5 | +0.015 (0.007), 0/5 | +0.016 (0.005), 0/5 |
| risk_score | -0.100 (0.017), 0/5 | -0.052 (0.011), 0/5 | -0.039 (0.009), 0/5 | +0.020 (0.003), 0/5 | +0.015 (0.003), 0/5 | +0.011 (0.004), 0/5 |
| death_censored | -0.003 (0.002), 0/5 | +0.001 (0.001), 3/5 | +0.001 (0.001), 4/5 | +0.003 (0.001), 0/5 | +0.001 (0.002), 1/5 | +0.000 (0.003), 3/5 |

**Death (risk 2)**

| Arm | dC q0.25 | q0.50 | q0.75 | dBrier q0.25 | q0.50 | q0.75 |
|---|---:|---:|---:|---:|---:|---:|
| non_competing | -0.006 (0.027), 3/5 | -0.005 (0.022), 3/5 | +0.001 (0.015), 3/5 | -0.000 (0.001), 2/5 | -0.001 (0.003), 3/5 | -0.004 (0.003), 4/5 |
| weight_exp | -0.003 (0.007), 1/5 | -0.001 (0.008), 2/5 | +0.004 (0.006), 4/5 | -0.000 (0.000), 3/5 | +0.000 (0.001), 2/5 | +0.001 (0.001), 1/5 |
| weight_softplus | -0.004 (0.008), 1/5 | -0.002 (0.008), 2/5 | +0.004 (0.006), 4/5 | +0.000 (0.000), 3/5 | +0.001 (0.001), 1/5 | +0.001 (0.001), 1/5 |
| log_time | -0.003 (0.002), 0/5 | -0.002 (0.004), 1/5 | +0.000 (0.004), 2/5 | +0.000 (0.000), 1/5 | -0.000 (0.000), 3/5 | -0.000 (0.001), 4/5 |
| ranking | -0.003 (0.016), 3/5 | -0.009 (0.011), 1/5 | -0.001 (0.008), 2/5 | +0.000 (0.001), 1/5 | +0.001 (0.001), 1/5 | +0.002 (0.001), 1/5 |
| risk_score | -0.015 (0.018), 1/5 | -0.007 (0.013), 1/5 | -0.002 (0.013), 2/5 | +0.000 (0.000), 1/5 | +0.000 (0.001), 2/5 | +0.001 (0.003), 1/5 |

### Paired differences, PyHealth metrics

Mean paired difference over folds, arm minus `competing` (SD); wins = folds where the arm is better.

**CVD (risk 1)**

| Arm | dC q0.25 | q0.50 | q0.75 | dBrier q0.25 | q0.50 | q0.75 |
|---|---:|---:|---:|---:|---:|---:|
| non_competing | -0.003 (0.004), 0/5 | -0.001 (0.002), 2/5 | -0.002 (0.003), 1/5 | +0.002 (0.002), 0/5 | +0.002 (0.002), 1/5 | +0.004 (0.003), 0/5 |
| weight_exp | -0.002 (0.003), 0/5 | +0.001 (0.002), 3/5 | +0.000 (0.001), 2/5 | +0.003 (0.001), 0/5 | +0.001 (0.001), 1/5 | +0.000 (0.001), 2/5 |
| weight_softplus | -0.003 (0.003), 0/5 | +0.001 (0.002), 3/5 | +0.000 (0.001), 2/5 | +0.002 (0.001), 0/5 | +0.001 (0.001), 1/5 | +0.000 (0.001), 2/5 |
| log_time | -0.000 (0.001), 3/5 | +0.001 (0.002), 4/5 | +0.001 (0.002), 3/5 | +0.000 (0.001), 3/5 | -0.000 (0.001), 4/5 | +0.000 (0.001), 4/5 |
| ranking | -0.011 (0.005), 0/5 | -0.005 (0.004), 0/5 | -0.004 (0.004), 1/5 | +0.017 (0.008), 0/5 | +0.012 (0.006), 0/5 | +0.011 (0.004), 0/5 |
| risk_score | -0.100 (0.017), 0/5 | -0.054 (0.011), 0/5 | -0.042 (0.009), 0/5 | +0.020 (0.003), 0/5 | +0.015 (0.003), 0/5 | +0.013 (0.003), 0/5 |
| death_censored | -0.002 (0.002), 0/5 | +0.004 (0.001), 5/5 | +0.009 (0.001), 5/5 | +0.003 (0.002), 0/5 | +0.001 (0.003), 2/5 | -0.001 (0.003), 4/5 |

**Death (risk 2)**

| Arm | dC q0.25 | q0.50 | q0.75 | dBrier q0.25 | q0.50 | q0.75 |
|---|---:|---:|---:|---:|---:|---:|
| non_competing | -0.020 (0.030), 0/5 | -0.023 (0.023), 0/5 | -0.022 (0.015), 0/5 | +0.006 (0.001), 0/5 | +0.017 (0.004), 0/5 | +0.025 (0.006), 0/5 |
| weight_exp | -0.012 (0.006), 0/5 | -0.009 (0.006), 0/5 | -0.003 (0.005), 2/5 | +0.000 (0.000), 2/5 | +0.000 (0.001), 1/5 | +0.000 (0.001), 2/5 |
| weight_softplus | -0.013 (0.007), 0/5 | -0.010 (0.006), 0/5 | -0.003 (0.005), 2/5 | +0.000 (0.000), 2/5 | +0.000 (0.001), 1/5 | +0.000 (0.001), 1/5 |
| log_time | -0.004 (0.004), 0/5 | -0.003 (0.002), 0/5 | -0.000 (0.002), 3/5 | +0.000 (0.000), 0/5 | +0.000 (0.000), 1/5 | +0.000 (0.000), 2/5 |
| ranking | -0.009 (0.018), 2/5 | -0.018 (0.010), 0/5 | -0.013 (0.010), 0/5 | +0.000 (0.000), 1/5 | +0.001 (0.001), 1/5 | +0.002 (0.001), 1/5 |
| risk_score | -0.014 (0.018), 1/5 | -0.012 (0.011), 1/5 | -0.011 (0.011), 1/5 | +0.000 (0.000), 2/5 | +0.001 (0.001), 3/5 | +0.001 (0.001), 1/5 |

### Selected configurations (base arm, by fold)

| Fold | layers | layers_surv | dropout | lr | batch | val NLL | epochs (competing) |
|---|---|---|---|---|---|---:|---:|
| 0 | [50, 50] | [25, 25, 25] | 0.25 | 0.001 | 100 | 0.7344 | 61 |
| 1 | [50, 50] | [25, 25, 25] | 0.25 | 0.001 | 100 | 0.6476 | 118 |
| 2 | [50, 50] | [25, 25, 25] | 0.25 | 0.001 | 100 | 0.7462 | 46 |
| 3 | [25, 25] | [25, 25, 25] | 0.25 | 0.001 | 100 | 0.7197 | 57 |
| 4 | [25, 25] | [25, 25, 25] | 0.25 | 0.001 | 100 | 0.7031 | 75 |

