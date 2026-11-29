# WHAS500: distributionally robust Cox survival prediction

**Paper:** Y. Jin, L. Wise, and I. Ch. Paschalidis, *Distributionally Robust
Learning in Survival Analysis*, CHIL 2025, PMLR 287:369–380.
[Paper](https://arxiv.org/abs/2506.01348) ·
[Authors' reference repository](https://github.com/noc-lab/drl_cox).

This independent implementation reproduces the public WHAS500 experiment and
extends it with an ablation of the risk-set constraint window. The new PyHealth
dataset, survival task, and model form a complete pipeline. The PRESTO dataset
and other baselines outside the proposal are not included.

## Installation and reproducible commands

Use the PyHealth 2.x development checkout with Python 3.12. Install the optional
solver/experiment dependencies from the repository root:

```bash
python -m pip install -e ".[drlcox]" pytest
```

If the optional extra has not yet been added to `pyproject.toml`, install the
same packages directly (`cvxpy`, `clarabel`, `lifelines`, `scikit-survival`,
`matplotlib`) alongside the editable PyHealth installation.

Run the focused tests:

```bash
python -m pytest tests/core/test_whas500_survival.py tests/core/test_drl_cox_solver.py tests/core/test_drl_cox.py tests/core/test_whas500_drlcox_experiment.py -q
```

The same test classes are compatible with PyHealth's `unittest` discovery:

```bash
python -m unittest discover -t tests -s tests/core -p 'test_drl_cox*.py' -v
python -m unittest discover -t tests -s tests/core -p 'test_whas500*.py' -v
```

The optional conic-solver and scikit-survival metric tests skip when their
respective dependencies are unavailable; installing the `drlcox` extra
exercises all 23 focused cases.

Run the **synthetic full-pipeline demo first**. This requires no real patient
file and generates results from the actual dataset/task/model APIs, not a
standalone imitation of the pipeline.

```bash
python examples/whas500_survival_drlcox.py --profile smoke --results-dir results/whas500_smoke
```

Then run a time-limited real-data experiment and the submitted 50-trial ablation:

```bash
python examples/whas500_survival_drlcox.py --profile quick --results-dir results/whas500_quick
python examples/whas500_survival_drlcox.py --profile ablation --trials 50 --results-dir results/whas500_ablation
```

For the closest reproduction of Figure 1, at the original trial count:

```bash
python examples/whas500_survival_drlcox.py --profile reproduction --results-dir results/whas500_reproduction
```

The reference-like profile has 50 seeds × 13 radii, but fits each training
cohort only once per gamma/radius and reuses it across all shift levels. If the
deadline is close, explicitly reduce the trial count (e.g. `--trials 5`) and
report that limitation. Do not report a reduced run as the original 50 trials.

| Profile | Data | Trials | Gamma | Shift levels | Epsilon grid |
|---|---|---:|---|---|---|
| smoke | synthetic | 1 | 1,3,5,10 | 0,4,8 | 0.01 |
| quick | WHAS500 | 5 | 1,3,5,10 | 0,1,4,8 | 0.005,0.01,0.05,0.1 |
| reproduction | WHAS500 | 50 | 3 | 0–8 | 13 reference values |
| ablation | WHAS500 | 10 | 1,3,5,10 | 0,1,4,8 | 0.001,0.005,0.01,0.05,0.1 |

All settings are overridable. For a particularly clean **controlled gamma
ablation**, use one fixed positive radius chosen from the validation protocol:

```bash
python examples/whas500_survival_drlcox.py --profile ablation --epsilons 0.01 --results-dir results/gamma_fixed_radius
```

The example's default output directory is unique per run. If specifying your
own directory, use a new or empty directory to preserve previous experiments.
You can stop an expensive run; completed rows are saved after each seed.

## Pipeline and scientific protocol

1. `WHAS500Dataset` validates and ingests `whas500.csv` using a native PyHealth
   YAML schema. `prepare_whas500_csv` obtains the public, bundled WHAS500 data
   from scikit-survival and assigns stable structural row IDs and an artificial
   index timestamp. Synthetic rows use exactly the same schema.
2. `WHAS500SurvivalPrediction` returns `features`, `duration`, and `event`.
   This preserves right censoring; an event indicator of zero is not an
   observed death. Duration and event never appear in the feature vector.
3. Each seed produces a fixed patient-disjoint 60/20/20 split (300/100/100
   for WHAS500). Train-only min/max scaling is applied to the six continuous
   covariates, the binary features are unchanged, and time is multiplied by
   `2 / train_duration_std`. The additive time origin used in the reference
   code cancels from the model's time gaps and is unnecessary.
4. Fit DRL-Cox on the complete clean training split and fit four conventional
   baselines with lifelines: regular Cox, ridge (penalty 0.5, L1 ratio 0), lasso
   (0.5, 1), and elastic-net (0.5, 0.5). All use the same training covariates.
5. Replace the first `k` ordered predictors of held-out rows with normal draws
   (mean 1, standard deviation 1) plus a per-column Laplace directional offset,
   following the reference WHAS500 implementation. Zero corruption is an
   additional clean control. Random replacements are nested across k and shared
   across models, while patient splits and outcome labels stay unchanged.
6. Choose epsilon using validation integrated AUC only. By default shifted
   validation data approximate the authors' shift-aware selection. For the
   gamma sweep, choose the radius at gamma=3 and keep it fixed across all gammas
   at that seed/shift (`--epsilon-policy shared`). `per-gamma` separately tunes
   each model, which answers a different question. `--validation clean` is an
   alternative extension when the future shift is unknown.
7. Evaluate the independent held-out test set using concordance and integrated
   time-dependent AUC; record elapsed fitting time, objective checks, and
   unsuccessful fits. Higher risk scores mean higher relative hazard.

### Equation implemented

For sorted follow-up times `t[0] >= ... >= t[n-1]`, let `eta = X @ beta`.
For each observed event indexed by `i`, retain candidates `k` from `i` through
`min(i + gamma - 1, n - 1)`. Let `R(k)` be the candidate's risk set. The convex
problem is

```
min beta, alpha >= 0, s:
    epsilon * ||(beta, alpha)||_q + sum(s_i for observed events i) / n

s_i >= log(exp(eta_i) + sum(exp(eta_j) for j in R(k)))
       - eta_i - alpha * (t_i - t_k)
```

The extra `exp(eta_i)` is intentional (paper Eq. 3), as is dividing by **all**
patients and including censored records in the risk sets. All gaps are
nonnegative, so restricting alpha to nonnegative values loses no optimum.
The implementation shares cumulative logsumexp epigraph variables, yielding
the same finite-window program using O(n + gamma*n) two-argument cone terms.
It independently recomputes the objective from the fitted coefficients, and
tests the compact program against an explicitly enumerated conic program. This
is not an L2-penalized Cox approximation. A window of `None` retains all
candidates; the CLI experiments use the four proposed finite windows.

### Metrics and deliberate differences from the reference

- **C-index:** observed events are compared only with strictly later follow-up;
  equal risks earn half credit and equal times are excluded, following the
  authors' reference code. This is a discrimination metric, not classification
  accuracy.
- **iAUC:** we use the second return value of scikit-survival's
  `cumulative_dynamic_auc`, the survival-weighted AUC summary. The authors'
  `metrics.py` also takes the second return value; its `np.mean` is applied to
  that scalar, not to the array of time-specific AUCs. The `reproduction`
  profile uses `--auc-mode reference`
  (the evaluated cohort as the censoring reference and the authors' interior
  time grid, with an endpoint adjustment only if needed to retain cases and
  controls). The other profiles use `--auc-mode train` (training-based censoring
  weights, administrative censoring at the 90th percentile of training follow-up,
  and a common interior grid). These are distinct AUC protocols; do not mix their
  numerical results or describe the train protocol as exact reproduction.
- **Tied durations:** `--tie-mode prefix` reproduces the index-prefix constraints
  in the reference code, with stable sorting. `--tie-mode inclusive` implements
  the mathematical risk set containing everyone whose follow-up is at least the
  candidate time. The reference profile defaults to prefix; other profiles to
  inclusive.
- **Randomness:** the reference combines and reshuffles validation and test
  records for each shift. This implementation keeps those groups fixed and pairs
  the shifts across all methods, preventing patients switching evaluation roles.
  Random draws thus need not match the authors' run exactly. CLARABEL is the
  default open-source exponential-cone solver instead of the reference run's
  MOSEK. If a fit fails or is reported inaccurate, the solver is retried from
  a cold start. If both CLARABEL attempts fail objective/status verification,
  SCS is attempted if available. Solver statuses, recovery attempts, and
  independently checked objective values are logged; runtimes include retries.
- WHAS500 is a historical benchmark. Its 14 published predictors include length
  of stay (`los`), which is not necessarily available at admission. Do not
  interpret the benchmark as a clinical admission-time risk system. An optional
  task feature-set extension excludes `los`:

```bash
python examples/whas500_survival_drlcox.py --profile quick --feature-set no-los --results-dir results/whas500_no_los
```

## Files produced by an actual experiment

| Output | Purpose |
|---|---|
| `config.json` | Effective configuration, seeds, data size, package versions, and git commit |
| `splits.csv` | Per-seed split sizes, event counts, time-scaling factor, and AUC grids |
| `fit_details.csv` | Individual fit status, selected quantities, constraint count, objective, and solver time |
| `raw_metrics.csv` | Per-seed, method, gamma, shift C-index/iAUC and selected epsilon |
| `summary.csv` | Means, standard deviations and actual successful trial counts |
| `paired_advantage.csv` / `paired_summary.csv` | Paired DRL-minus-regular-Cox differences in percentage points |
| `degradation.csv` / `degradation_summary.csv` | Within-method score drop relative to the same seed's clean test set |
| `gamma_fit_summary.csv` | Mean solver path time, constraint count, and successful/attempted radii per gamma |
| `failures.csv` | All recorded solver and metric failures; inspect even if the script finishes |
| `robustness_curves.png` | C-index and iAUC curves by shift, with trial standard deviations |
| `gamma_runtime.png` | Per-gamma total epsilon-path fitting cost, including setup |
| `results.md` | Automatically generated report of measured numbers and their sample counts |

Gamma runtime is measured for a complete path fitted to the same cohort with
the same radius grid, not separately for each evaluation shift. A single-radius
run is especially easy to compare. The synthetic profile exits with an error if
any required metric row is missing. Any real-data failure remains visible, and
`--strict` also makes an incomplete real-data run exit nonzero.

The `advantage_change_*_pp` columns subtract the clean-condition DRL-minus-Cox
advantage from the shifted-condition advantage, on paired seeds. Positive
values indicate that the relative advantage grows under shift. The degradation
files also let you compare how much each penalized Cox baseline loses relative
to its own clean score, instead of looking only at absolute scores.

For the reproducibility submission, include **actual** measured results from the
completed run, along with the corresponding configuration, and discuss whether
DRL-Cox retains a relative advantage at large covariate shifts and whether
larger gamma improves robustness enough to justify its additional cost. Results
may fail to support either hypothesis; that is a valid reproduction outcome.
Do not add raw WHAS500 CSVs, local caches, virtual environments, or sample
patient records to the pull request. Synthetic results are software evidence,
not evidence of the paper's clinical performance.

## Measured results

See the [WHAS500 reproduction and gamma ablation results](whas500_survival_drlcox_RESULTS.md) for the measured figures, paired comparisons, solver audit, and experimental limitations.
