# Fixed-expert SurvivalMoE results on SUPPORT2

These experiments evaluate the fixed-expert implementation in
`pyhealth/models/survival_moe.py`. The ablations vary load balancing (A1),
the number of time bins (A2), and routing sparsity (A3). The baseline comparison
uses fixed MoE, the existing `PersonalizedSurvivalMoE(num_experts=1)`
(`personalized_single`), regularized Cox PH (Coxnet), and random survival forest
(RSF). There is no separate `expert_type="mtlr"` implementation.

Across five seeds, increasing the load-balance weight from 0.01 to 0.1 improved
mean C-index and calibration. Coarser time grids traded better discrimination
for higher calibration error, while top-1 routing reduced C-index in every seed.
The baseline comparison also shows that fixed experts do not outperform the
existing single-expert model under the recorded settings.

## Ablation performance

Values are mean ± sample standard deviation over the five split/model seeds.
Higher C-index and lower ECE/Brier scores are better. The default rows in A1,
A2, and A3 have identical per-seed metrics, verifying the shared configuration.

| Study | Setting | C-index (%) ↑ | ECE ↓ | Brier 25 ↓ | Brier 50 ↓ | Brier 75 ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | lambda_0 | 62.54 ± 10.84 | 0.0693 ± 0.0229 | 0.1654 ± 0.0172 | 0.2216 ± 0.0252 | 0.2117 ± 0.0125 |
| A1 | lambda_0.001 | 69.25 ± 2.86 | 0.0727 ± 0.0105 | 0.1561 ± 0.0050 | 0.2080 ± 0.0076 | 0.2034 ± 0.0068 |
| A1 | lambda_0.01 | 70.50 ± 1.10 | 0.0495 ± 0.0059 | 0.1444 ± 0.0108 | 0.1983 ± 0.0048 | 0.1931 ± 0.0064 |
| A1 | lambda_0.1 | 71.02 ± 0.96 | 0.0432 ± 0.0022 | 0.1379 ± 0.0083 | 0.1930 ± 0.0046 | 0.1886 ± 0.0059 |
| A2 | bins_25 | 71.56 ± 1.22 | 0.0581 ± 0.0074 | 0.1383 ± 0.0091 | 0.1948 ± 0.0049 | 0.1918 ± 0.0069 |
| A2 | bins_50 | 71.02 ± 1.44 | 0.0544 ± 0.0031 | 0.1419 ± 0.0119 | 0.1968 ± 0.0071 | 0.1915 ± 0.0086 |
| A2 | bins_100 | 70.50 ± 1.10 | 0.0495 ± 0.0059 | 0.1444 ± 0.0108 | 0.1983 ± 0.0048 | 0.1931 ± 0.0064 |
| A2 | bins_200 | 70.11 ± 1.03 | 0.0486 ± 0.0067 | 0.1483 ± 0.0079 | 0.2015 ± 0.0035 | 0.1931 ± 0.0050 |
| A3 | dense | 70.50 ± 1.10 | 0.0495 ± 0.0059 | 0.1444 ± 0.0108 | 0.1983 ± 0.0048 | 0.1931 ± 0.0064 |
| A3 | top1 | 69.41 ± 1.09 | 0.0447 ± 0.0079 | 0.1433 ± 0.0106 | 0.1996 ± 0.0061 | 0.1921 ± 0.0074 |
| A3 | top2 | 70.64 ± 1.20 | 0.0530 ± 0.0073 | 0.1430 ± 0.0086 | 0.1974 ± 0.0052 | 0.1912 ± 0.0074 |

## Ablation findings

**A1, load balancing:** Weight 0.1 improved mean C-index from 70.50% to 71.02%
and reduced ECE from 0.0495 to 0.0432 relative to weight 0.01. Its paired
C-index difference was +0.52 ± 0.84 percentage points, with improvement in
four of five seeds. Without load balancing, mean C-index fell to 62.54%
with a much larger standard deviation of 10.84 points, and only 2.2 of eight
experts received an argmax assignment on average. In particular, seeds 11 and
33 reached only 50.61% and 50.87% C-index, with two occupied experts each,
consistent with collapsed training/routing. These near-chance runs contribute
to the low mean and large seed variability. Weight 0.1 occupied all eight
experts, but its cross-seed assignment ARI was lower than at weight 0.01
(0.395 versus 0.553); balanced usage did not imply more stable clusters.

**A2, time bins:** Using 25 rather than 100 bins improved C-index in all five
seeds, with a paired difference of +1.05 ± 0.53 percentage points. Its mean
Brier score at the median horizon also fell (0.1948 versus 0.1983), but ECE
increased (0.0581 versus 0.0495). Increasing to 200 bins slightly lowered mean
ECE to 0.0486 while reducing C-index in every seed and increasing median-horizon
Brier to 0.2015. No tested bin count improved every metric.

**A3, routing:** Top-1 reduced C-index in all five seeds, by 1.09 ± 0.19
percentage points relative to dense routing, while mean ECE improved from
0.0495 to 0.0447. Top-2 had a small mean C-index gain of 0.14 ± 0.49 points
(three of five seeds) and slightly lower Brier scores, but higher ECE of
0.0530. These results show prediction/calibration tradeoffs rather than a
consistent advantage for sparse routing; throughput was not measured.

The A1 routing diagnostics help explain the load-balancing comparison:

| Study | Setting | Routing entropy | Occupied experts | Cross-seed ARI |
| --- | --- | --- | --- | --- |
| A1 | lambda_0 | 0.681 ± 0.177 | 2.20 ± 0.45 | 0.297 ± 0.310 |
| A1 | lambda_0.001 | 0.892 ± 0.193 | 2.60 ± 0.55 | 0.476 ± 0.149 |
| A1 | lambda_0.01 | 1.683 ± 0.090 | 7.20 ± 0.45 | 0.553 ± 0.062 |
| A1 | lambda_0.1 | 2.063 ± 0.004 | 8.00 ± 0.00 | 0.395 ± 0.027 |

Routing entropy is the entropy of the cohort-mean routing weights in natural
units, not mean per-patient entropy. Occupied experts counts unique argmax
assignments across all patients; it does not count every expert with nonzero
dense routing weight. Entropy/occupancy statistics use the five seeds. ARI
statistics use the ten seed pairs, which share seeds and are not independent
replicates; their standard deviation is not a confidence interval.

## Baseline comparison

These models use the separate width-176, two-layer protocol described below.
Values are mean ± sample standard deviation across the same five seeds.

| Model | C-index (%) ↑ | ECE ↓ | Brier 25 ↓ | Brier 50 ↓ | Brier 75 ↓ |
| --- | --- | --- | --- | --- | --- |
| fixed | 70.48 ± 1.98 | 0.0541 ± 0.0066 | 0.1426 ± 0.0108 | 0.1992 ± 0.0102 | 0.1950 ± 0.0100 |
| personalized_single | 71.69 ± 0.86 | 0.0444 ± 0.0053 | 0.1320 ± 0.0102 | 0.1900 ± 0.0042 | 0.1838 ± 0.0042 |
| Regularized Cox PH (Coxnet) | 72.94 ± 1.05 | 0.0449 ± 0.0067 | 0.1392 ± 0.0076 | 0.1877 ± 0.0046 | 0.1823 ± 0.0045 |
| RSF | 71.14 ± 0.80 | 0.0553 ± 0.0062 | 0.1369 ± 0.0079 | 0.1929 ± 0.0027 | 0.1830 ± 0.0034 |

Coxnet had the highest mean C-index (72.94%). The existing single-expert
`PersonalizedSurvivalMoE` had higher mean C-index (71.69% versus 70.48%), lower
ECE (0.0444 versus 0.0541), and lower Brier scores than fixed MoE. Its mean
median-horizon Brier score was 0.1900 versus 0.1992 for fixed MoE. Fixed experts
were not the strongest baseline under this protocol.

These are descriptive results on one cohort with five seeds that vary both
the split and model initialization. The neural baselines match encoder width
and depth, but not total parameter count. The ablations vary one factor at a
time; they do not evaluate a combined configuration selected from the best
individual settings. No statistical-significance or external-validation claim
is made.

## Recorded artifacts

Ablations: [55 per-seed runs](survival_moe_results/ablation_by_seed.csv),
[summary](survival_moe_results/ablation_summary.csv),
[paired differences against the default](survival_moe_results/ablation_differences_vs_default.csv),
and [110 routing-stability comparisons](survival_moe_results/ablation_routing_stability.csv).

Baselines: [20 model evaluations](survival_moe_results/metrics_by_seed.csv),
[summary](survival_moe_results/metrics_summary.csv), and
[paired differences against personalized_single](survival_moe_results/paired_differences_vs_personalized_single.csv).

The [run manifest](survival_moe_results/run_manifest.json) records the input
CSV hash, environment, hyperparameters, and training code commit
`54dfaa6c8c10bb279a37560c68c66a2c69ad7cbb`.

### Artifact generation

`run_ablation` produces the ablation metrics, summary, and routing-stability
CSVs. `run_experiment` produces the baseline metrics, summary, and
`paired_differences_vs_personalized_single.csv`: it joins each model's metrics
to the `personalized_single` row for the same seed and subtracts those values.

The recorded `run_manifest.json` was written by the local execution harness,
rather than by either entry point. At run start it captured
`hashlib.sha256(csv.read_bytes()).hexdigest()`, the source row count,
`git rev-parse HEAD`, Python/platform information, package `__version__` values,
and the explicit experiment settings. After the runs finished, it recorded
the validated event count, split sizes and encoded feature width, completion
flags, and comparison wall time measured with `time.perf_counter()`.
The committed manifest describes the recorded run; rerunning the example
commands does not overwrite or regenerate that historical metadata.

`ablation_differences_vs_default.csv` was calculated after training. The
reference is the dense A3 row for each seed, which has identical metrics to
the default rows in A1 and A2. After the reproduction commands below, this
snippet regenerates the paired ablation differences without retraining:

```python
import pandas as pd

path = "outputs/support2_ablations/"
ablation = pd.read_csv(path + "ablation_by_seed.csv")
reference = ablation.query("study == 'A3' and setting == 'dense'").set_index("seed")
differences = ablation[["study", "setting", "seed"]].copy()
for metric in ("c_index", "ece", "brier_25", "brier_50", "brier_75"):
    differences[f"{metric}_difference_vs_default"] = (
        ablation[metric] - ablation["seed"].map(reference[metric])
    )
differences.to_csv(path + "ablation_differences_vs_default.csv", index=False)
```

## Data and evaluation

The input is the UCI SUPPORT2 CSV with `id` renamed to `sno`: 9,105 patients,
48 source columns, and 6,201 observed deaths. The source CSV SHA-256 and package
versions are recorded in the run manifest. Source rows and patient-level routing
assignments are excluded from the checked-in results.

Each seed (11, 22, 33, 44, 55) defines a stratified 80/10/10
train/validation/test split (7,284/910/911 patients, with 52 encoded features
in each recorded split). Outcome and post-entry covariates, including
`hospdead`, `dnr`, and `dnrday`, are excluded. Numeric median imputation and
scaling, categorical imputation and one-hot encoding, and the quantile time grid
are fitted on training patients only. The best validation-NLL checkpoint is
selected with patience 10 and an epoch cap of 200. Neural models use Adam with
learning rate 0.0005 and batch size 64. These runs use CPU and one PyTorch thread.

The grid contains bin upper-edge values. For the inclusive-tail model outputs,
`y_prob[:, 0]` is 1 and represents `S(t) = P(T > t)` before `grid[0]`.
For `1 <= j < num_time_bins`, column `j` applies to
`t in [grid[j-1], grid[j])`, rather than to `t = grid[j]`.
The shared `_survival_from_pmf` evaluator returns zero at and beyond `grid[-1]`.

All configurations for a seed use the same patients and evaluation horizons.
In A2 the number of bins changes while the quartile Brier horizons and ECE
horizons remain fixed. C-index is reported as a percentage (higher is better);
IPCW Brier scores at the training-duration quartiles and IPCW equal-mass ECE
are reported without percentage scaling (lower is better). ECE averages over
ten prediction groups and the distinct time points from 100 training-duration
quantiles between the 5th and 95th percentiles. Censoring weights are fitted on
training patients.

`_score_predictions` delegates C-index and Brier calculations to scikit-survival.
Its Brier API accepts training outcomes separately from test outcomes so the
censoring distribution is fitted on training patients. In contrast,
`pyhealth.metrics.survival.ipcw_brier_score` estimates it from the evaluated
cohort. The examples retain scikit-survival to preserve the recorded protocol.
The two hand-calculated scoring tests require this optional dependency and skip
in the standard CI environment, where it is not declared. The other helper
tests and the neural smoke test run without it; that smoke test mocks scoring
and classical models.

The ablations hold encoder width 128, depth one, and eight fixed experts
constant. The default is 100 bins, load-balance weight 0.01, and dense routing.
A1 uses weights 0, 0.001, 0.01, and 0.1; A2 uses 25, 50, 100, and 200 bins;
A3 uses dense, top-1, and top-2 routing. This is 55 training runs, including
the repeated default in each study.

The separate baseline comparison uses width 176 and depth two for both neural
models, eight experts for fixed MoE and one expert for `personalized_single`,
100 bins, and no categorical embeddings or dropout. Its single-expert
load-balancing penalty is constant, so `personalized_single` trains on NLL.
Both neural PMFs pass through the same survival evaluator; their native
survival arrays have different conventions. Coxnet uses alpha 0.01 and
L1 ratio 0.01; RSF uses 200 trees, square-root feature subsampling, and
minimum split size 200. Baseline scores must be compared within that experiment;
its larger encoder is not an additional setting in A1–A3.

## Reproduce

Install PyHealth and the additional example dependencies:

```console
python -m pip install "scikit-survival==0.25.0" "osqp>=0.6.3,<1.0.0"
```

Prepare the [UCI SUPPORT2 CSV](https://archive.ics.uci.edu/static/public/880/data.csv)
from the repository root:

```python
from pathlib import Path
import pandas as pd
from examples.support2_experiment import load_support2

csv = Path("data/support2/support2.csv")
csv.parent.mkdir(parents=True, exist_ok=True)
source = "https://archive.ics.uci.edu/static/public/880/data.csv"
pd.read_csv(source).rename(columns={"id": "sno"}).to_csv(csv, index=False)
data = load_support2(csv)
```

The loader requires unique nonmissing `sno` IDs, finite positive `d.time` values
in days, and binary `death` flags (1 observed, 0 censored). Keep covariates
unprocessed until splitting. Its raw DataFrame interface supports common
scikit-learn preprocessing for neural and classical models, as well as synthetic
tables with arbitrary covariates. With the CSV saved, run:

```python
from pathlib import Path
import torch
from examples.support2_survival_moe import run_ablation
from examples.support2_experiment import run_experiment

torch.set_num_threads(1)
csv = Path("data/support2/support2.csv")
seeds = (11, 22, 33, 44, 55)
run_ablation(csv, Path("outputs/support2_ablations"), seeds,
             max_epochs=200, batch_size=64, device_name="cpu")
run_experiment(csv, output_dir="outputs/support2_survival_moe", seeds=seeds,
               max_epochs=200, batch_size=64, device_name="cpu")
```

The two entry points intentionally share `load_support2`, `prepare_split`,
`_train_neural_model`, `_evaluation_times`, `_survival_from_pmf`,
`_score_predictions`, and `_cluster_stability` from `support2_experiment`.
This keeps preprocessing, split seeds, neural training, evaluation horizons,
metrics, and routing analysis consistent. These private helpers are internal
example code, not a public PyHealth API.

The historical files in the original course project trained personalized
experts. They do not validate this fixed-expert implementation and are not used
in these comparisons. This protocol also differs from the existing personalized
example's feature set and time grid, so the results are not a numerical
reproduction of that example or of the paper.

## Validation

The focused model, wrapper, example, and existing personalized/adjustable-model
suite passed 69 tests (plus 25 subtests), including hand-computed event,
inclusive-tail censoring, and mixed-batch NLL cases. With scikit-survival
discovery mocked as absent, eleven example tests passed and the two optional scoring
tests skipped. Ruff and whitespace checks passed for the changed code.
The `run_ablation` unit smoke test trains one setting for one epoch on synthetic
data with one seed and a mocked scorer, checking metrics, the summary, patient
assignments, and the empty single-seed routing-stability output.
The recorded outputs were checked for all 55 ablations, 20 baseline evaluations,
five seeds per setting, finite metrics, actual/requested bin counts, recomputed
means/standard deviations, default-row agreement, and paired differences.
