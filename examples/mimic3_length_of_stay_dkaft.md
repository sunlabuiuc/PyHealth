# DKAFT on MIMIC-III length of stay: results

Results of `examples/mimic3_length_of_stay_dkaft.py`, which reproduces the
LoS-MIMIC experiments of Wu et al., "Uncertainty-Aware Time-to-Event
Prediction using Deep Kernel Accelerated Failure Time Models", MLHC 2021
([paper](https://proceedings.mlr.press/v149/wu21a.html),
[original code](https://github.com/ZhiliangWu/DKAFT)).

**Scope.** We did not run the full MIMIC-III database. The results below come
from the **MIMIC-III Clinical Database Demo v1.4** (open access, 100
patients), which runs the whole pipeline on real MIMIC-III data. Only 51
patients pass the cohort criteria (41 train / 4 validation / 6 test), so these
numbers show that the pipeline runs end to end; with 6 test patients they are
**not** evidence for or against the paper's claims.

Running the same script on full MIMIC-III v1.4 (`--root`) produces the
comparable numbers; on an 18-core laptop CPU one training run takes about
3-4 minutes (about 4 s per epoch for 20,000 patients).

## Setup

| | Paper (LoS-MIMIC) | This example |
|---|---|---|
| Cohort | First admission, age > 15, 31,986 admissions | First ICU stay, age >= 18, at least 48 h in the ICU, after PyHealth's YAIB base cohort |
| Features | 136 hourly + 10 static (Purushotham et al. scripts) | 48 hourly + 4 static (PyHealth YAIB pipeline), each with a missing-value indicator |
| Window | First 48 h | First 48 h |
| Target | Hospital LoS (days), log-normal | Same |
| Split | 10% test; cross-validation on the rest | 81/9/10% split by patient (fixed), 3 model seeds |
| Encoder | n_sta_repr 4, n_seq_emb 64, n_seq_repr 64, GRU | Same |
| GP | SVGP / PPGP (GPyTorch), RBF kernel | Same model, plain PyTorch (matches GPyTorch to ~1e-6) |
| DML | SNR triplet loss, semihard mining, MAP@R early stopping | Same; equal-width histogram bins (the original binning is not published) |

Training: Adam, encoder lr 3e-4 with weight decay 1e-2, head lr 1e-2, early
stopping on the validation loss (patience 10, at most 100 epochs), batch size
16 and 16 inducing points (the demo has 41 training patients; the script's
defaults for full MIMIC-III are 128 and 512). MC Dropout uses p = 0.2 and 50
passes. Command:

```bash
python examples/mimic3_length_of_stay_dkaft.py --root <mimic-iii-demo-1.4> \
    --num-inducing 16 --batch-size 16 --seeds 0 1 2
```

## Results on the MIMIC-III demo (6 test patients, mean ± std over 3 seeds)

### Output heads (H1, H4) and the paper's Table 1

| Model | MAD (days) | log-RMSE | C-index | CRPS | Inference (s) | Paper MAD | Paper log-RMSE | Paper CRPS |
|---|---|---|---|---|---|---|---|---|
| RNN+AFT | 7.359 ± 4.311 | 0.839 ± 0.432 | 0.422 ± 0.336 | 0.511 ± 0.234 | 0.006 | 2.476 ± 0.040 | 0.575 ± 0.003 | - |
| MC Dropout | 7.222 ± 3.568 | 0.865 ± 0.380 | 0.356 ± 0.269 | 0.522 ± 0.200 | 0.048 | - | - | 0.323 |
| DKAFT (SVGP) | 2.291 ± 0.335 | 0.422 ± 0.061 | 0.778 ± 0.102 | 0.303 ± 0.020 | 0.006 | 2.428 ± 0.056 | 0.572 ± 0.003 | 0.316 |
| DKAFT (PPGP) | 2.582 ± 0.717 | 0.436 ± 0.069 | 0.733 ± 0.133 | 0.283 ± 0.030 | 0.006 | 2.351 ± 0.021 | 0.563 ± 0.001 | 0.308 |

### Uncertainty (H2): quantile performance

Spearman correlation between the variance quantile and the RMSE of the
predictions at or below it (positive = more accurate when more confident):
DKAFT (PPGP) -0.04 ± 0.19, DKAFT (SVGP) -0.31 ± 0.15, MC Dropout
-0.55 ± 0.41. With 6 test patients each quantile holds 1-6 patients, so the
curves are not interpretable; the paper also skips QP curves for its smaller
dataset (134 test patients).

### Deep metric learning (H3)

| Model | MAD (days) | log-RMSE | C-index | CRPS | Paper MAD | Paper log-RMSE |
|---|---|---|---|---|---|---|
| DKAFT (PPGP) | 2.582 ± 0.717 | 0.436 ± 0.069 | 0.733 ± 0.133 | 0.283 ± 0.030 | 2.351 ± 0.021 | 0.563 ± 0.001 |
| DKAFT (PPGP) + DML | 2.336 ± 0.331 | 0.439 ± 0.042 | 0.711 ± 0.139 | 0.287 ± 0.015 | 2.346 ± 0.042 | 0.557 ± 0.002 |

### Censoring extension (DKAFT (PPGP), log-RMSE on the uncensored test set)

The paper derives a survival-function term for right-censored samples but
never evaluates it (all its samples are observed). We censor 10/30/50% of the
training and validation patients at a uniform time between the end of the
48-hour window and their discharge. Without censoring, log-RMSE is
0.436 ± 0.069.

| Censored | Survival loss (paper, sigma_f + sigma_obs) | Survival loss, sqrt(sigma_f^2 + sigma_obs^2) | Drop censored | Censoring time as discharge |
|---|---|---|---|---|
| 10% | 0.474 ± 0.028 | 0.480 ± 0.032 | 0.484 ± 0.095 | 0.454 ± 0.092 |
| 30% | 0.553 ± 0.069 | 0.548 ± 0.069 | 0.547 ± 0.043 | 0.562 ± 0.079 |
| 50% | 0.814 ± 0.197 | 0.823 ± 0.170 | 0.693 ± 0.045 | 0.518 ± 0.107 |

## Findings

Read every point with the 6-patient test set in mind; standard deviations
across seeds are often as large as the differences.

* **H1 (accuracy).** Both DKAFT heads have lower MAD and log-RMSE than
  RNN+AFT (log-RMSE 0.42-0.44 vs 0.84), the direction the paper reports. The
  gap is far larger than in the paper because the linear head fits poorly on
  41 training patients, so it should not be read as an effect size.
* **H2 (uncertainty).** Not testable at this size: no model's QP curve rises
  consistently, and the Spearman correlations vary widely across seeds.
* **H3 (DML).** No clear effect: MAD 2.34 vs 2.58 days, log-RMSE 0.44 vs
  0.44, within the seed-to-seed spread. The paper reports a small gain
  (log-RMSE 0.557 vs 0.563).
* **H4 (calibration and efficiency).** DKAFT has lower CRPS than MC Dropout
  (0.28-0.30 vs 0.52), as in the paper (0.308 vs 0.323), and predicts about
  8x faster (0.006 s vs 0.048 s for the test set), because MC Dropout needs 50
  forward passes. The speed result does not depend on the sample size.
* **Censoring extension.** Error grows with the censored fraction for every
  strategy. On this data the paper's survival-function loss is not better than
  the simple alternatives; at 50% censoring, treating censoring times as
  discharges gives the lowest error, and the two standard deviations for the
  survival term (sum vs sqrt) give nearly identical results. A larger test set
  is needed to compare the strategies.

## Differences from the paper

* **Data size.** The demo cohort has 51 patients (6 for testing), against
  31,986 admissions in the paper. Full MIMIC-III was not run.
* **Features.** PyHealth's YAIB pipeline: 48 hourly variables and 4 static
  variables (age, sex, height, weight), forward-filled and z-scored, with
  missing-value indicators. The paper uses 136 hourly and 10 static features
  from the Purushotham et al. scripts (including admission type).
* **Cohort.** First ICU stay with at least 48 hours in the ICU, adults aged
  18 or more (YAIB), instead of the first admission of patients older than 15.
* **Evaluation.** A fixed patient split with 3 model seeds instead of
  cross-validation; standard deviations are over seeds.
* **DML.** Equal-width histogram bins (the paper says histogram bins; the
  original code's precomputed bins are not published), the best validation
  epoch is kept (the original keeps the last), and censored patients are left
  out of pre-training.
* **Not reproduced.** The ExactGP head (O(n^3), run only on PRAEGNANT in the
  paper), the PRAEGNANT dataset (private), the Cox and AFT regression
  baselines on time-aggregated features, the paired t-tests and two-factor
  ANOVA, and the empirical CDF plot of normalized residuals (CRPS is reported
  instead). DML is evaluated for DKAFT (PPGP) only.
