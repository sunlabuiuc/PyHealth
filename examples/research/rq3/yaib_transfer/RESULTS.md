# Bidirectional transfer on the public ICU demos

The five tasks use MIMIC-IV Demo 2.2 and eICU-CRD Demo 2.0.1. See [RUN.md](RUN.md) for the measured PyHealth source, command and post-run changes. The ten native aggregate files are under `leaderboard/research/rq3/`. This example evaluates the feasibility of a retrospective transfer protocol.

For each direction and seed (42, 1337, 2024), fit the processor and model on the source training partition. Compare its source holdout with the eligible target cohort using that same frozen fit. The five tasks contribute 30 primary fits and 60 split evaluations. Remaining stay uses six additional fits as controls. Of 96 paired seed-level metrics, 90 have both scores.

## Reading the table

M denotes MIMIC-IV and E denotes eICU. The first domain supplies training data. Positive change means worse target performance. Change is source minus target for AUROC and average precision (AP), and target minus source otherwise. ECE is expected calibration error. Kidney errors are in mg/dL and remaining-stay errors are in hours. Means require all three paired seeds. Differences are computed before rounding.

The native files report variation across seeds. The intervals below instead resample evaluation patients in clusters with the fitted models fixed. Each interval requires all three original seeds and at least 1,900 valid draws out of 2,000, a reporting convention for this example. The interval column shows the bounds for the change. A dash means no estimate is reported.

| Task | Direction | Metric | Paired seeds | Source | Target | Change | 95% interval | Valid draws |
|---|---|---|---:|---:|---:|---:|---|---:|
| Mortality | M → E | AUROC | 2/3 | — | — | — | — | — |
| Mortality | M → E | AP | 2/3 | — | — | — | — | — |
| Mortality | M → E | ECE | 3/3 | 0.1753 | 0.0400 | -0.1353 | [-0.2732, -0.0468] | 2000 |
| Mortality | M → E | Brier | 3/3 | 0.1500 | 0.0504 | -0.0996 | [-0.2133, 0.0100] | 2000 |
| Mortality | E → M | AUROC | 3/3 | 0.6757 | 0.7213 | -0.0456 | [-0.2828, 0.1659] | 1974 |
| Mortality | E → M | AP | 3/3 | 0.1478 | 0.2952 | -0.1474 | [-0.4501, 0.1347] | 1974 |
| Mortality | E → M | ECE | 3/3 | 0.0190 | 0.0512 | 0.0322 | [-0.0132, 0.0857] | 2000 |
| Mortality | E → M | Brier | 3/3 | 0.0371 | 0.0907 | 0.0537 | [0.0024, 0.1103] | 2000 |
| Creatinine | M → E | MAE | 3/3 | 0.3094 | 0.4263 | 0.1169 | [-0.0198, 0.2445] | 1991 |
| Creatinine | M → E | RMSE | 3/3 | 0.3868 | 0.7378 | 0.3510 | [0.1681, 0.5506] | 1991 |
| Creatinine | E → M | MAE | 3/3 | 0.3135 | 0.3067 | -0.0068 | [-0.1250, 0.1363] | 2000 |
| Creatinine | E → M | RMSE | 3/3 | 0.5289 | 0.5253 | -0.0036 | [-0.2604, 0.2704] | 2000 |
| Remaining stay | M → E | MAE | 3/3 | 54.1915 | 40.7394 | -13.4521 | [-31.8666, 9.9714] | 1999 |
| Remaining stay | M → E | RMSE | 3/3 | 73.1673 | 58.7940 | -14.3733 | [-31.0398, 18.0097] | 1999 |
| Remaining stay | E → M | MAE | 3/3 | 42.2811 | 58.4288 | 16.1477 | [3.8663, 28.3538] | 2000 |
| Remaining stay | E → M | RMSE | 3/3 | 63.1892 | 79.6184 | 16.4293 | [2.9485, 29.7066] | 2000 |
| AKI | M → E | AUROC | 3/3 | 0.5887 | 0.5444 | 0.0443 | — | 1870 |
| AKI | M → E | AP | 3/3 | 0.2127 | 0.1333 | 0.0795 | — | 1870 |
| AKI | M → E | ECE | 3/3 | 0.0685 | 0.0765 | 0.0079 | [-0.0686, 0.0156] | 2000 |
| AKI | M → E | Brier | 3/3 | 0.0926 | 0.1150 | 0.0223 | [-0.0354, 0.0532] | 2000 |
| AKI | E → M | AUROC | 3/3 | 0.5845 | 0.5460 | 0.0385 | [-0.0486, 0.1306] | 2000 |
| AKI | E → M | AP | 3/3 | 0.1594 | 0.1625 | -0.0031 | [-0.0896, 0.0729] | 2000 |
| AKI | E → M | ECE | 3/3 | 0.0305 | 0.0738 | 0.0433 | [0.0096, 0.0735] | 2000 |
| AKI | E → M | Brier | 3/3 | 0.1030 | 0.1107 | 0.0077 | [-0.0134, 0.0324] | 2000 |
| Sepsis | M → E | AUROC | 1/3 | — | — | — | — | — |
| Sepsis | M → E | AP | 1/3 | — | — | — | — | — |
| Sepsis | M → E | ECE | 3/3 | 0.0287 | 0.0028 | -0.0259 | [-0.0844, -0.0112] | 1999 |
| Sepsis | M → E | Brier | 3/3 | 0.0208 | 0.0177 | -0.0031 | [-0.0601, 0.0194] | 1999 |
| Sepsis | E → M | AUROC | 3/3 | 0.6958 | 0.7027 | -0.0069 | — | 1897 |
| Sepsis | E → M | AP | 3/3 | 0.0684 | 0.0631 | 0.0052 | — | 1897 |
| Sepsis | E → M | ECE | 3/3 | 0.0063 | 0.0007 | -0.0055 | [-0.0107, 0.0075] | 2000 |
| Sepsis | E → M | Brier | 3/3 | 0.0128 | 0.0193 | 0.0064 | [-0.0067, 0.0196] | 2000 |

## Missing comparisons and limits

- The MIMIC-IV source holdout had no positives for mortality at seed 2024 and sepsis at seeds 42 and 1337. AUROC and AP are undefined for those three splits. No values were imputed. Four of the 32 rows therefore lack a three-seed paired mean.
- Four more rows retain their means but have too few valid draws for intervals. M → E AKI has 1,870 and E → M sepsis has 1,897 for AUROC and AP. The other 24 rows have intervals.
- Hospital eligibility in eICU for AKI and sepsis depends on outcomes before splitting. Native label windows, post-onset observations, and feature timing differ across datasets. Consequently the changes combine cohort selection, endpoint definitions, measurement and distribution differences. The directions reuse cohorts. These results do not establish prospective validity or performance in the full databases.
- The eICU sepsis demo includes 868 stays. The earlier reference implies 867. The additional stay is consistent with nurse-charted respiration supplementing vital signs. Historical membership remains unverified. See [the task notes](sepsis/NOTES.md) and [interpretation limits](README.md).
