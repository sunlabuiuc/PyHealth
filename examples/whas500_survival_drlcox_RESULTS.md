# WHAS500 reproduction and constraint-window ablation: measured results

**Paper:** Y. Jin, L. Wise, and I. Ch. Paschalidis (2025), *Distributionally
Robust Learning in Survival Analysis*, CHIL, PMLR 287:369–380.
[Paper](https://arxiv.org/abs/2506.01348) ·
[Reference implementation](https://github.com/noc-lab/drl_cox).

This independent implementation reproduces the WHAS500 covariate-shift
experiment in Section 4.1 and evaluates the effect of the retained risk-set
constraint window, γ. Our contribution comprises a native PyHealth dataset,
a right-censored survival task, the DRL-Cox model, and a runnable end-to-end
example. The private PRESTO dataset and the paper's sample-splitting Cox, AFT,
and random survival forest baselines are outside our proposal's scope.

## 1. Experimental setup and successful execution

The public WHAS500 data contain 500 patients, 14 covariates, 215 observed
events, and 285 right-censored observations (57%). Each trial uses a seeded,
patient-disjoint 300/100/100 training/validation/test split. Continuous
covariates are min-max scaled using training data only, and duration is
rescaled by a positive factor based on training-duration variability.

DRL-Cox and the four conventional Cox models are fitted on clean training
data. For covariate-shift intensity *k*, the first *k* ordered covariates of
held-out patients are replaced by normal draws plus a per-column random
offset, following the authors' reference code. The same patients, outcomes,
and paired random draws are used across methods. Replacements are nested
across shift levels. The validation cohort, shifted in the same way as the
test cohort, is used to select ε; test metrics do not select the radius.

The model solves the paper's exponential-cone program (Eq. 5) with a shared
cumulative-logsumexp epigraph and dual norm q = 2. Regular Cox, ridge, lasso,
and elastic-net Cox use lifelines; the three penalized models use the
reference implementation's penalizer of 0.5 and appropriate L1 ratios.

| Run | Data | Trials | Shift levels | DRL-Cox candidate fits | Complete C-index/iAUC evaluations |
|---|---|---:|---|---:|---:|
| Synthetic full-pipeline smoke run (archived) | 120 artificial patients | 1 | 0, 4, 8 | 4/4 | 24/24 |
| Quick verification after numerical-retry fix | WHAS500 | 5 | 0, 1, 4, 8 | 80/80 | 160/160 |
| Paper-style reproduction, γ = 3 | WHAS500 | 50 | 0–8 | 650/650 | 2,250/2,250 |
| Constraint-window ablation, γ = 1, 3, 5, 10 | WHAS500 | 50 | 0, 1, 4, 8 | 1,000/1,000 | 1,600/1,600 |
| Final synthetic rerun after numerical recovery (console verified) | 120 artificial patients | 1 | 0, 4, 8 | 4/4 | 24/24 |

An evaluation is one method/seed/shift combination with both metrics. A
candidate fit is one DRL-Cox seed/γ/ε combination; fitted coefficients are
reused across shift conditions. The synthetic run contains 79 artificial
events and 41 censored observations and exercises the actual dataset, task,
model, baselines and metrics without real patient records.

All four archived runs have complete, unique evaluation keys, finite scores
in [0, 1], and empty `failures.csv` files. The means and sample standard
deviations were independently recomputed from the uploaded per-seed metrics
and matched their saved summaries. The final implementation passed the
complete **23/23 focused tests** on Python 3.12.16 (45.15 s total wall time,
one warning from litdata/PyTorch buffer deserialization, no test failures).
This includes both numerical-recovery regression tests. The final synthetic
rerun on the updated code also completed **4/4 candidate fits and 24/24
evaluations**, as confirmed by its console output. The archived synthetic
CSV summaries and solver-status table below describe the earlier smoke run;
the final rerun was verified separately from its console output.

After rebasing the contribution onto upstream `178f09c8`, commit `ca73c312`
passed the same 23 focused tests again (34.82 s total, the same third-party
warning) and a fresh smoke run completed 24/24 evaluations. These checks
were made before the later test-discovery, export-style, and documentation cleanup.

### Reproduce these commands

```bash
python examples/whas500_survival_drlcox.py --profile smoke --results-dir results/whas500_smoke
python examples/whas500_survival_drlcox.py --profile quick --results-dir results/whas500_quick_retry --strict
python examples/whas500_survival_drlcox.py --profile reproduction --results-dir results/whas500_reproduction
python examples/whas500_survival_drlcox.py --profile ablation --trials 50 --results-dir results/whas500_ablation
python examples/whas500_survival_drlcox.py --profile smoke --results-dir results/whas500_smoke_final
```

Use new output directories when repeating the commands. Seeds are 42–91 for
both 50-trial experiments. The recorded environment was Windows, Python
3.12.16, PyHealth 2.1.0, PyTorch 2.15.0, CVXPY 1.9.3, CLARABEL 0.11.1,
scikit-survival 0.28.0, and lifelines 0.30.3. The recorded Git revision
`5213360c89061b2b570b6b4f1e6d7d200f24ca2b` is the upstream base commit at
experiment time; the contribution was still in the working tree. The
sanitized run configurations preserve the full settings and package versions.

## 2. Reproduction: robustness under covariate shift

The reproduction profile uses γ = 3 and the reference code's 13-radius
grid `[0, 0.001, 0.005, 0.01, 0.05, 0.09, 0.1, 0.11, 0.2, 0.3, 0.4,
0.5, 1]`. It uses the reference index-prefix risk sets and evaluation-cohort
censoring weights for cumulative/dynamic iAUC, to facilitate comparison with
the authors. Both this example and the authors' `metrics.py` use the second
return of `cumulative_dynamic_auc`, its survival-weighted summary, rather
than an unweighted mean of the per-time AUC array. C-index counts strictly later, comparable follow-up pairs and
gives half credit for tied risk scores. We additionally include an unshifted
control (k = 0), which is not plotted in the paper's Figure 1.

![Our complete five-method robustness curves, with across-seed standard deviations.](whas500_drlcox_results/reproduction_all_methods.png)

### Hypothesis 1: DRL-Cox degrades less than conventional Cox methods

The results support this hypothesis for both discrimination metrics and all
four evaluated baselines. On clean data, ordinary Cox has the highest mean
score and DRL-Cox is close: C-index 0.7664 versus 0.7704, and iAUC 0.7931
versus 0.7983. After introducing covariate shift, DRL-Cox has the highest
mean C-index and iAUC among the five evaluated methods at every level 1–8.

| Method | Clean C-index | Shift 8 C-index | C-index loss (pp) | Clean iAUC | Shift 8 iAUC | iAUC loss (pp) |
|---|---:|---:|---:|---:|---:|---:|
| **DRL-Cox (γ = 3)** | **0.7664** | **0.5879** | **17.85** | **0.7931** | **0.5988** | **19.43** |
| Regular Cox | 0.7704 | 0.5112 | 25.92 | 0.7983 | 0.5103 | 28.81 |
| Ridge Cox | 0.7690 | 0.5184 | 25.07 | 0.7977 | 0.5187 | 27.90 |
| Lasso Cox | 0.7621 | 0.5196 | 24.25 | 0.7922 | 0.5213 | 27.10 |
| Elastic-net Cox | 0.7408 | 0.4936 | 24.72 | 0.7756 | 0.4903 | 28.53 |

Values are means across 50 trials. A percentage point (pp) is an absolute
score difference multiplied by 100. DRL-Cox reduces the mean clean-to-severe
shift loss relative to regular Cox by 31.1% for C-index and 32.5% for iAUC.
This is a reduction in degradation, not a claim of a 31% improvement in
absolute discrimination or clinical outcome.

![Mean score drops from the same seed's clean test set to shift 8.](whas500_drlcox_results/degradation_shift8.png)

At k = 8, DRL-Cox achieves a C-index of 0.5879 ± 0.0490 and iAUC of
0.5988 ± 0.0684 (mean ± across-seed SD). The following differences pair each
DRL-Cox result with the baseline evaluated on the same seed and shift.

| Baseline | DRL-Cox C-index advantage (pp, mean ± SD) | C-index wins / 50 | DRL-Cox iAUC advantage (pp, mean ± SD) | iAUC wins / 50 |
|---|---:|---:|---:|---:|
| Regular Cox | +7.67 ± 4.10 | 48 | +8.85 ± 5.15 | 46 |
| Ridge Cox | +6.95 ± 3.33 | 49 | +8.01 ± 4.28 | 48 |
| Lasso Cox | +6.83 ± 2.86 | 50 | +7.75 ± 3.72 | 49 |
| Elastic-net Cox | +9.43 ± 4.43 | 48 | +10.85 ± 5.41 | 47 |

### Comparison with the published Figure 1

![Our DRL-Cox and regular Cox mean curves versus approximate digitized paper curves.](whas500_drlcox_results/paper_comparison.png)

We digitized the published Figure 1(a,c) curves at each of the eight shift
levels from the high-resolution image embedded in the paper PDF. The plot
grid was calibrated against labeled ticks, and each line's center position
was converted to score units. These are approximate graph readings, not the
authors' unavailable per-trial numerical records.

| Shift | Paper DRL C-index (approx.) | Our DRL C-index | Paper DRL iAUC (approx.) | Our DRL iAUC |
|---:|---:|---:|---:|---:|
| 1 | 0.630 | 0.6275 | 0.641 | 0.6400 |
| 4 | 0.607 | 0.5977 | 0.618 | 0.6090 |
| 5 | 0.589 | 0.5971 | 0.599 | 0.6089 |
| 6 | 0.602 | 0.5953 | 0.613 | 0.6075 |
| 8 | 0.596 | 0.5879 | 0.605 | 0.5988 |

Across the eight shared shift levels, the mean absolute differences between
our DRL-Cox curves and the digitized paper curves are approximately **0.70 pp
for C-index and 0.56 pp for iAUC**. At shift 8, the paper gives approximate
DRL-Cox advantages over regular Cox of 8.1 and 9.0 pp, respectively; we
measure 7.67 and 8.85 pp. This close agreement supports a successful
reproduction of the paper's central WHAS500 robustness result within our
stated scope. It does not establish exact point-for-point reproduction or
replication of the other three published baselines.

The original figure shows a modest recovery around shift 6, whereas our
DRL-Cox curves are smoother and do not reproduce that recovery. Unlike the
reference code, which combines and reshuffles held-out records for separate
shift conditions, we preserve patient partitions and nest the perturbations.
Different random draws and the open-source CLARABEL solver rather than
MOSEK can also contribute to numerical differences. The elastic-net curve
in our runs has identical discrimination scores at shifted levels 1–8 for
every seed; this is consistent with nested replacements and a strongly
shrunk model whose risk ranking is dominated by the first replaced feature.
The coefficient vectors were not retained in the archived metrics, so that
mechanistic explanation remains a hypothesis rather than a directly verified
property of the baseline.

## 3. Novel ablation: the accuracy–cost trade-off of γ

The paper reduces the number of event-specific constraints by retaining a
window of γ candidate risk sets and fixes γ = 3 in its reported experiments.
We evaluate γ = 1, 3, 5, and 10 for 50 identical split seeds and all four
shift conditions 0, 1, 4, and 8. This directly addresses the proposed second
hypothesis, that more retained constraints increase computation and may yield
diminishing gains in robustness.

All windows use the same five candidate radii `[0.001, 0.005, 0.01, 0.05,
0.1]`. For each seed and shift, the best validation iAUC at γ = 3 selects
one shared ε for all four windows, preventing separate hyperparameter choices
from confounding the γ comparison. This ablation uses tie-inclusive risk
sets and a training-derived censoring distribution for iAUC, with a common
supported evaluation horizon. Its absolute iAUC scores therefore should not
be compared directly with the reproduction profile's reference-mode scores.

| γ | Mean event constraints | Five-radius fitting time (s, mean ± SD) | Shift 8 C-index (mean ± SD) | Shift 8 iAUC (mean ± SD) |
|---:|---:|---:|---:|---:|
| 1 | 129.1 | 0.367 ± 0.060 | 0.5848 ± 0.0480 | 0.6016 ± 0.0619 |
| 3 | 384.3 | 0.699 ± 0.105 | 0.5849 ± 0.0479 | 0.6018 ± 0.0619 |
| 5 | 635.5 | 1.122 ± 0.185 | 0.5851 ± 0.0477 | 0.6019 ± 0.0616 |
| 10 | 1,246.0 | 2.543 ± 0.390 | 0.5841 ± 0.0473 | 0.6010 ± 0.0611 |

![Five-radius fitting time and paired changes in discrimination relative to gamma 1 at shift 8.](whas500_drlcox_results/gamma_tradeoff.png)

**Computational cost:** moving from γ = 1 to γ = 10 increases mean retained
event constraints by about 9.65 times and mean fitting-path time by 6.93
times. A path includes problem construction, all five radius fits, and any
numerical retries, not the entire data-loading/evaluation experiment. The
reproduction's 13-radius γ = 3 path independently averaged 1.848 ± 0.255 s;
it is not directly comparable with the paper's reported per-trial time on
different hardware and software.

**Predictive performance:** at shift 8, the largest difference between the
four mean C-index scores is only 0.104 pp, and between the iAUC means only
0.094 pp. At every investigated shift, the spread across γ means is less
than 0.11 pp for either metric. The paired mean changes at shift 8 relative
to γ = 1 are:

| γ | C-index change (pp, mean ± SD) | iAUC change (pp, mean ± SD) |
|---:|---:|---:|
| 3 | +0.009 ± 0.140 | +0.020 ± 0.166 |
| 5 | +0.032 ± 0.210 | +0.036 ± 0.269 |
| 10 | −0.071 ± 0.264 | −0.058 ± 0.356 |

Thus the computational part of Hypothesis 2 is strongly supported, but
performance does not improve monotonically with the constraint window. γ = 5
has a very small mean advantage, while γ = 10 is slightly worse than γ = 1.
The reference γ = 3 is a reasonable tractability choice; however, γ = 1
is especially attractive for the tested covariate-only perturbation because
it achieves nearly the same discrimination at much lower fitting cost.

This result has a useful methodological interpretation. At γ = 1, only the
candidate with zero time displacement is retained, so the optimized duration
transport coefficient α is effectively zero for positive ε, while the
regularization on β remains. At shift 8, the median selected α values for
γ = 1, 3, 5, 10 are approximately 0.000011, 0.104, 0.162, and 0.271.
Larger windows therefore yield a nonzero duration-transport coefficient,
yet bring little extra discrimination under perturbations that
change covariates rather than survival outcomes. This is a plausible
explanation, not a general guarantee of the optimal γ for other datasets or
duration-shift experiments.

**Radius-grid limitation:** in the reproduction, ε = 0.11 is chosen in
369/400 shifted seed/level conditions, while clean validation more often
selects smaller radii. In the ablation, 149/150 shifted seed/level conditions
choose the largest candidate, ε = 0.1. The common bounded grid is a controlled
comparison, but the near-flat γ result is conditional on that grid; an
expanded-radius sensitivity experiment would test whether it persists.

## 4. Numerical reliability and limitations

| Run | Final CLARABEL `optimal` fits | Final `optimal_inaccurate` fits | Inaccurate-status evaluations using a selected DRL-Cox fit | Logged missing fits/evaluations |
|---|---:|---:|---:|---:|
| Smoke | 4 | 0 | 0 / 12 | 0 |
| Quick retry | 72 | 8 | 5 / 80 | 0 |
| Reproduction | 571 | 79 (12.2%) | 40 / 450 | 0 |
| Ablation | 897 | 103 (10.3%) | 44 / 800 | 0 |

The solver wrapper checks a candidate's finite coefficients, accepted solver
status, and agreement between its reported objective and an independently
evaluated direct objective, to the configured tolerance
`|J_direct - J_solver| <= 0.005 * max(1, |J_direct|)`. An accepted
`optimal_inaccurate` result still carries its reported status: a successful
evaluation is not a claim that every optimization met the solver's full
accuracy tolerance. A recovery attempt is logged for 110 reproduction fits
and 221 ablation fits. All final accepted fits used CLARABEL. SCS fallback
was separately exercised by the forced-failure regression test. Fit-level
objective checks took place during running; the archive stores direct
objective values and statuses, but not all coefficient vectors and both
objectives needed to independently repeat every individual gap check.

A diagnostic sensitivity calculation retained only the 45 reproduction
seeds at shift 8 with a selected fully `optimal` DRL-Cox fit. The paired
advantage over regular Cox remains +7.74 pp C-index and +8.93 pp iAUC. In
the 45 ablation seeds for which all four selected shift-8 fits have status
`optimal`, the spread of γ means remains approximately 0.108 pp C-index and
0.097 pp iAUC. These diagnostics are supplementary; the primary reported
means retain all verified evaluations rather than excluding runs after
observing their outcomes.

Other limitations include: repeated, overlapping splits of a single small
historical dataset (seed SD is descriptive, not a confidence interval);
validation shift conditions matching the test shift mechanism; a deliberately
simulated corruption procedure rather than an external clinical cohort; and
the four conventional Cox baselines specified in our proposal rather than
all seven baseline methods evaluated in the paper. The original
14-feature benchmark includes hospital length of stay, so these experiments
should not be interpreted as prospective admission-time clinical prediction.
No claims are made for the private PRESTO experiment or real-world clinical
deployment.

## 5. Evidence files

The accompanying folder [`whas500_drlcox_results/`](whas500_drlcox_results/)
contains aggregate-only measured evidence, without patient data or caches:

- `reproduction_summary.csv`, `reproduction_paired_summary.csv`, and
  `reproduction_degradation_summary.csv`: full nine-level reproduction
  results and paired comparisons.
- `paper_figure1_comparison.csv`: measured means and approximate digitized
  Figure 1 values for all five shared methods and eight published levels.
- `reproduction_shift8_paired.csv`: paired severe-shift effects, wins, and
  clean-to-shift losses for all included methods.
- `ablation_summary.csv`, `ablation_paired_summary.csv`,
  `ablation_degradation_summary.csv`, and `gamma_ablation_tradeoff.csv`:
  ablation results, fitting costs, and paired differences.
- `epsilon_selection_counts.csv`, `solver_and_trial_audit.csv`, and
  `solver_status_sensitivity.csv`: hyperparameter choices, actual completion,
  solver statuses, and the numerical-status diagnostic.
- Sanitized JSON configurations and the four figures in this document.

The example script also produces the full per-seed metrics, fit diagnostics,
split summaries, and failure logs on a fresh run. These can be regenerated
using the commands above. The successful synthetic and real-data evaluations
demonstrate the complete dataset → task → model → evaluation pipeline.
