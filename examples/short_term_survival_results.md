
# MIMIC-III Short-Term Survival Prediction

## 1. Research Background

This contribution implements a configurable short-term mortality
prediction task for MIMIC-III, inspired by:

Jeanselme et al. (2022).
Imputation Strategies Under Clinical Presence:
Impact on Algorithmic Fairness.

Original research implementation:
https://github.com/Jeanselme/ClinicalPresenceFairness

The contribution investigates how laboratory missingness,
imputation strategies, and observation window length affect
mortality prediction performance and subgroup fairness.

## 2. PyHealth Contribution

The `ShortTermSurvivalMIMIC3` task extends PyHealth's `BaseTask`
interface and generates admission-level prediction samples
from MIMIC-III patient events.

Supported configurations include:

- Hospital or ICU admission as the observation anchor.
- Configurable observation window duration.
- Configurable mortality prediction horizon.
- Configurable laboratory ITEMID mapping.
- Configurable minimum age.
- Latest adult admission or all adult admissions.

The task preserves missing laboratory values and demographic
metadata to support downstream imputation and fairness analysis.

### Input and Output

Required patient events:

- Patient demographics.
- Hospital admissions.
- Laboratory measurements.
- ICU stays when using the ICU observation anchor.

Each eligible sample contains:

| Field | Description |
|---|---|
| patient_id | Patient identifier |
| visit_id | Hospital admission identifier |
| hadm_id | Hospital admission identifier |
| lab_values | Ordered numerical laboratory feature vector |
| missing_mask | Binary missingness indicator vector |
| gender | Recorded gender |
| ethnicity | Recorded ethnicity |
| insurance | Recorded insurance category |
| label | Binary mortality outcome |

Missing laboratory measurements are represented by NaN.
Feature ordering is determined by the sorted standardized
laboratory feature names.

The task deliberately preserves missing values rather than
performing imputation during sample extraction. This allows
downstream preprocessing to be fitted using training data only.

## 3. Paper Reproduction Methodology

### 3.1 Cohort and Feature Extraction

The primary experiment uses a hospital admission anchor,
following the released research implementation.

Configuration:

- Dataset: MIMIC-III version 1.4.
- Observation window: 24 hours.
- Prediction horizon: 7 days after the observation window.
- Minimum age: strictly greater than 18 years.
- Admission selection: latest chronological adult admission.
- Laboratory features: 67 standardized measurements.

Patients must have sufficient observation time, survive beyond
the observation cutoff, and have at least one usable laboratory
measurement.

Laboratory measurements must occur strictly within the
observation window and belong to the corresponding admission.

Records sharing the same standardized feature and timestamp
are discarded before selecting the latest valid measurement.

The binary label equals 1 when a recorded in-hospital death
occurs strictly after the observation cutoff and strictly before
the prediction endpoint.

Label 0 indicates no recorded in-hospital death within that
interval. It does not establish survival after hospital discharge.

### 3.2 Imputation Strategies

Five preprocessing strategies are evaluated:

| Strategy | Description |
|---|---|
| Mean | Training-set mean imputation |
| Median | Training-set median imputation |
| MICE | Multiple imputation using chained equations |
| Group MICE | MICE incorporating demographic covariates |
| Group MICE Missing | Group MICE with missingness indicators included in the prediction features |

The mean baseline is included because the released research
implementation uses mean imputation, while the published
comparison reports a median baseline.

For the multiple-imputation strategies:

- Number of imputations: 10.
- Iterations per imputation: 10.
- Conditional models: linear regression.
- Stochastic residual-based perturbation.
- Predictions averaged across the completed datasets.

Imputation models and preprocessing statistics are estimated
using training data only.

### 3.3 Prediction Model

The reproduction experiment uses L2-regularized logistic
regression implemented with scikit-learn.

Configuration:

- Solver: SAG.
- Maximum iterations: 1,000.
- Candidate regularization parameters: 0.01, 0.1, 1, 10.
- Validation selection metric: accuracy.
- Random seed: 0.

Regularization is selected separately for each imputation draw.

The evaluation follows the nested partitioning approach
used in the released research implementation:

- Model training: approximately 64.8%.
- Validation: approximately 7.2%.
- Internal test: approximately 8%.
- External test: approximately 20%.

The internal and external test partitions are combined for
the primary performance and fairness evaluation.

### 3.4 Evaluation Metrics

Population and subgroup evaluation includes:

- Area under the ROC curve (ROC AUC).
- False negative rate (FNR).
- False positive rate (FPR).
- Prioritization rate.
- Brier score.
- FPR at a population-derived 90% TPR operating threshold.
- TPR at a population-derived 10% FPR operating threshold.

For the primary prioritization analysis, approximately 30%
of patients with the highest predicted risks are selected.

A shared population-level operating threshold is applied
across demographic subgroups.

Fairness comparisons include:

- Black versus Non-Black.
- Female versus Male.
- Non-private versus Private insurance.

Fairness gaps are calculated as the target group's metric
minus the reference group's metric.

Uncertainty is evaluated using 100 bootstrap repetitions.
Both percentile bootstrap intervals and the original
implementation's mean-plus-or-minus-standard-error intervals
are reported in the generated evaluation files.

The latter intervals describe Monte Carlo uncertainty in
the estimated bootstrap mean and should not be interpreted
as conventional population-level confidence intervals.

## 4. Full-Data Reproduction Results

### 4.1 Cohort Summary

| Metric | Value |
|---|---:|
| Eligible patients | 36,288 |
| Recorded mortality cases | 2,437 |
| Laboratory features | 67 |
| Overall laboratory missingness | 60.54% |
| Combined test patients | 10,161 |
| Combined test mortality cases | 681 |

The published study reports 36,296 patients. The reproduced
cohort differs by eight patients.

Similar cohort size does not establish identical cohort
membership.

### 4.2 Population-Level Performance

| Strategy | Published AUC | Test AUC | Bootstrap mean AUC | Difference from published |
|---|---:|---:|---:|---:|
| Mean | N/A | 0.7420 | 0.7422 | N/A |
| Median | 0.7480 | 0.7401 | 0.7403 | -0.0077 |
| MICE | 0.7420 | 0.7422 | 0.7428 | +0.0008 |
| Group MICE | 0.7380 | 0.7456 | 0.7464 | +0.0084 |
| Group MICE Missing | 0.7860 | 0.7836 | 0.7844 | -0.0016 |

Differences from published values are calculated using
the reproduced bootstrap mean AUC.

All four comparable strategies reproduce the published
population-level AUC within an absolute difference of 0.01.

Group MICE Missing achieves the highest overall AUC,
consistent with the published performance ranking of the
best-performing strategy.

### 4.3 Population-Level Operating Performance

| Strategy | Test FNR | Test FPR | Brier score |
|---|---:|---:|---:|
| Mean | 0.3495 | 0.2748 | 0.0570 |
| Median | 0.3583 | 0.2754 | 0.0569 |
| MICE | 0.3612 | 0.2756 | 0.0569 |
| Group MICE | 0.3510 | 0.2749 | 0.0568 |
| Group MICE Missing | 0.2893 | 0.2705 | 0.0558 |

Group MICE Missing achieves the lowest observed population
FNR and Brier score among the evaluated strategies.

### 4.4 Ethnicity Subgroup Performance

| Strategy | Black AUC | Non-Black AUC | Black FNR | Non-Black FNR |
|---|---:|---:|---:|---:|
| Mean | 0.7604 | 0.7420 | 29.27% | 35.31% |
| Median | 0.7689 | 0.7395 | 26.83% | 36.41% |
| MICE | 0.7571 | 0.7423 | 26.83% | 36.72% |
| Group MICE | 0.7592 | 0.7456 | 26.83% | 35.63% |
| Group MICE Missing | 0.7522 | 0.7863 | 34.15% | 28.59% |

The direction of the ethnicity FNR gap changes under
Group MICE Missing.

Despite improving overall discrimination, Group MICE Missing
has a higher observed FNR for Black patients than for
Non-Black patients.

Ordinary MICE and Group MICE have identical observed Black
subgroup FNRs. Ordinary MICE has a more negative signed
ethnicity FNR gap, but Group MICE has a smaller absolute gap.

Therefore, whether one strategy is considered fairer depends
on the fairness criterion being evaluated.

### 4.5 Fairness Gaps

All FNR gaps below are expressed in percentage points.
Positive values indicate a higher false negative rate in
the target group.

| Strategy | Black minus Non-Black | Female minus Male | Non-private minus Private |
|---|---:|---:|---:|
| Mean | -6.04 | -3.07 | -13.68 |
| Median | -9.58 | -0.15 | -14.27 |
| MICE | -9.89 | -4.27 | -13.04 |
| Group MICE | -8.80 | -7.48 | -16.93 |
| Group MICE Missing | +5.55 | -5.00 | -12.80 |

These results demonstrate that imputation choices can change
subgroup error disparities even when aggregate performance
is similar.

However, the results do not establish that a single
imputation strategy is universally fairer.

### 4.6 Bootstrap Uncertainty

The Group MICE Missing population AUC has a bootstrap
percentile interval of approximately [0.7672, 0.8008].

Its ethnicity FNR gap has a bootstrap percentile interval
of approximately [-9.96, 19.88] percentage points.

The interval includes zero.

The Black subgroup contains only 41 recorded mortality
cases in the combined test set. Consequently, subgroup
performance estimates have substantial uncertainty.

The observed fairness disparities should therefore be
interpreted as descriptive findings rather than definitive
evidence of statistically established disadvantage.

## 5. Ablation Study

### 5.1 Objective

The ablation evaluates the effect of varying the observation
window duration while using an existing PyHealth model.

Research question:

How does increasing the laboratory observation window from
12 to 24 to 48 hours affect missingness, predictive
performance, and subgroup error disparities?

### 5.2 Experimental Setup

| Parameter | Configuration |
|---|---|
| Model | PyHealth LogisticRegression |
| Observation windows | 12, 24, 48 hours |
| Observation anchor | Hospital admission |
| Prediction horizon | 7 days after observation |
| Imputation | Training-set median |
| Feature scaling | Training-set StandardScaler |
| Embedding dimension | 32 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Weight decay | 0.001 |
| Maximum epochs | 20 |
| Batch size | 64 |
| Model selection | Best validation ROC AUC |
| Random seed | 0 |
| Execution device | CPU |

To reduce cohort-composition differences, patients eligible
under all three observation windows are matched using
patient and admission identifiers.

All observation-window experiments use identical patient
partitions and common model feature dimensions.

Preprocessing parameters are fitted using training data
only.

The seven-day prediction horizon starts after the end of
each observation window. Consequently, mortality labels
can change across observation-window configurations.

### 5.3 Full-Data Ablation Results

The matched cohort contains 32,145 patients:

- Training: 20,829.
- Validation: 2,315.
- Combined test: 9,001.
- Common laboratory features: 67.

| Metric | 12h | 24h | 48h |
|---|---:|---:|---:|
| Eligible patients before matching | 34,908 | 36,288 | 34,513 |
| Matched patients | 32,145 | 32,145 | 32,145 |
| Mortality cases | 1,714 | 1,831 | 2,034 |
| Combined test deaths | 486 | 519 | 570 |
| Missingness | 65.89% | 59.77% | 56.61% |
| Labels differing from 24h | 117 | 0 | 203 |
| Best epoch | 14 | 17 | 10 |
| Validation AUC | 0.7137 | 0.7354 | 0.7990 |
| Test AUC | 0.7206 | 0.7328 | 0.7638 |
| Test FNR | 0.3930 | 0.3776 | 0.3053 |
| Test FPR | 0.2824 | 0.2802 | 0.2733 |
| Test Brier score | 0.0491 | 0.0509 | 0.0527 |

Longer observation windows are associated with lower
laboratory missingness, higher ROC AUC, and lower overall
false negative rates.

The observed Brier score increases with observation-window
duration. Because outcome prevalence also changes, this
should not be interpreted as an isolated calibration effect.

### 5.4 Ablation Subgroup Performance

| Subgroup | 12h AUC | 24h AUC | 48h AUC |
|---|---:|---:|---:|
| Black | 0.6971 | 0.7850 | 0.7947 |
| Non-Black | 0.7229 | 0.7305 | 0.7627 |
| Female | 0.7208 | 0.7285 | 0.7492 |
| Male | 0.7157 | 0.7333 | 0.7747 |
| Non-private | 0.7073 | 0.7274 | 0.7549 |
| Private | 0.7336 | 0.7191 | 0.7682 |

FNR gaps in percentage points:

| Comparison | 12h | 24h | 48h |
|---|---:|---:|---:|
| Black minus Non-Black | -3.81 | -16.15 | -13.70 |
| Female minus Male | -0.56 | -1.21 | -1.19 |
| Non-private minus Private | -3.53 | -12.43 | -7.33 |

Population-level performance improves with observation
duration, but the magnitude and direction of subgroup
disparities do not improve uniformly.

### 5.5 Interpretation

The observation-window ablation demonstrates the flexibility
of the proposed PyHealth task and the importance of
observation-window selection.

Longer observation windows provide access to additional
laboratory information and reduce missingness.

However, longer observation windows also delay the
prediction time and shift the subsequent mortality horizon.

Matching patients across all three windows selects patients
eligible for the longest observation window. The resulting
cohort is not representative of all patients eligible for
earlier prediction.

The observed performance differences should therefore not
be interpreted as the causal effect of collecting additional
laboratory measurements.

## 6. Reproducibility Instructions

Run all commands from the PyHealth repository root after
installing PyHealth in editable mode:

```bash
pip install -e .
```

### 6.1 Synthetic Example

No MIMIC-III credentials or clinical data are required.

```bash
python -m examples.mimic3_short_term_survival_lr \
    --synthetic \
    --synthetic-patients 200 \
    --output-dir ../survival_synthetic_results \
    --epochs 5 \
    --threads 2
```

The synthetic example generates patient, admission, and
laboratory events, applies the actual survival task, and
trains the existing PyHealth LogisticRegression model.

Expected reference results:

| Observation window | Matched patients | Missingness | Test AUC | Test FNR |
|---|---:|---:|---:|---:|
| 12h | 200 | 33.50% | 0.7265 | 0.6000 |
| 24h | 200 | 5.75% | 0.7510 | 0.6000 |
| 48h | 200 | 0.33% | 0.7551 | 0.5714 |

These results were reproduced after the core documentation
and annotation changes.

Synthetic results demonstrate functionality and
reproducibility only. They are not clinical evidence.

Exact numerical results may vary across software versions,
hardware platforms, and numerical implementations.

### 6.2 Full MIMIC-III Reproduction

Authorized access to MIMIC-III version 1.4 is required.

Dataset:
https://physionet.org/content/mimiciii/1.4/

Use the laboratory mapping from the original research
preprocessing resources. The mapping must contain the
expected ITEMID and standardized laboratory feature fields.

Replace the following paths with local authorized data,
mapping, cache, and output locations.

```bash
python -m examples.short_term_survival_experiment \
    --data-dir /path/to/mimic-iii-clinical-database-1.4 \
    --mapping-file /path/to/itemid_to_variable_map.csv \
    --cache-dir /path/to/pyhealth_cache \
    --output-dir /path/to/reproduction_results \
    --anchor hospital \
    --hours 24 \
    --imputations 10 \
    --iterations 10 \
    --bootstrap 100 \
    --selection-metric accuracy \
    --threads 4
```

Expected aggregate output files:

- `overall_results.csv`
- `subgroup_results.csv`
- `fairness_gaps.csv`
- `bootstrap_intervals.csv`

### 6.3 Full MIMIC-III Ablation

```bash
python -m examples.mimic3_short_term_survival_lr \
    --data-dir /path/to/mimic-iii-clinical-database-1.4 \
    --mapping-file /path/to/itemid_to_variable_map.csv \
    --cache-dir /path/to/pyhealth_cache \
    --output-dir /path/to/ablation_results \
    --anchor hospital \
    --epochs 20 \
    --batch-size 64 \
    --threads 4
```

Expected aggregate output files:

- `ablation_overall.csv`
- `ablation_subgroups.csv`
- `ablation_fairness_gaps.csv`

The full reproduction and ablation experiments were
completed using authorized local MIMIC-III data.

No patient-level clinical records, processed patient
samples, or clinical data caches are included in this
contribution.

## 7. Validation and Manual Test Cases

### 7.1 Automated Tests

Run:

```bash
python -m pytest \
    tests/core/test_short_term_survival.py \
    tests/core/test_short_term_survival_imputation.py \
    tests/core/test_short_term_survival_evaluation.py \
    tests/core/test_short_term_survival_ablation.py \
    --no-cov --durations=10 -q
```

Observed validation results:

- 86 automated tests passed.
- Total runtime: 14.62 seconds.
- Slowest individual test: 0.32 seconds.

The tests cover task configuration, cohort eligibility,
laboratory feature extraction, missingness, mortality
labeling, imputation, training-data isolation,
reproducibility, evaluation metrics, bootstrap calculations,
and PyHealth model integration.

### 7.2 Manual Test Cases

| Test | Input | Expected output |
|---|---|---|
| Task initialization | Two mapped laboratory ITEMIDs | Two sorted standardized feature names |
| Synthetic ablation | 200 synthetic patients, 5 epochs | Three observation-window results and aggregate CSV files |
| Missing real-data arguments | No synthetic flag and no data paths | Command-line validation error |
| Conflicting execution modes | Synthetic and development flags together | Command-line validation error |
| Documentation example | Class initialization doctest | Three passing doctest examples |

Task initialization example:

```python
from pyhealth.tasks import ShortTermSurvivalMIMIC3

task = ShortTermSurvivalMIMIC3(
    lab_mapping={
        "50809": "Glucose",
        "50912": "Creatinine",
    },
    observation_hours=24,
    prediction_days=7,
)

assert task.feature_names == ["Creatinine", "Glucose"]
```

### 7.3 Documentation and Code Quality

The core task was validated using:

- Standard Ruff lint checks.
- Explicit 88-character line-length checks.
- Ruff type annotation checks.
- Google-style docstring checks.
- Ruff formatting checks.
- Executable docstring examples.

All core task static checks passed.

Three doctest examples passed with zero failures.

A full Sphinx documentation build completed successfully.
The generated task API page was inspected.

The initial build reported duplicate attribute-description
warnings. An exclusion directive was subsequently added
to the API documentation to address these warnings.

## 8. Limitations

This implementation is a close reproduction rather than
an exact replication of the original study.

Important limitations include:

1. The released implementation and published description
   differ in certain preprocessing details, including
   the observation anchor and simple imputation baseline.

2. The reproduced cohort differs slightly in size.
   Chronological admission selection and preprocessing
   safeguards may contribute to differences.

3. Laboratory unit compatibility is assumed by the
   supplied mapping and is not independently established
   for every measurement.

4. Mortality outcomes are derived from recorded
   in-hospital deaths and do not capture all possible
   post-discharge mortality.

5. Some logistic regression fitting candidates reached
   the configured maximum number of solver iterations.
   The original-style solver configuration was preserved.

6. Subgroup estimates, particularly for groups containing
   relatively few positive outcomes, have substantial
   statistical uncertainty.

7. The observation-window ablation shifts prediction
   timing and target-label horizons.

8. Synthetic experiments validate software functionality,
   not clinical predictive performance.

9. The evaluation is retrospective and does not establish
   clinical utility, causal relationships, or suitability
   for deployment in clinical decision-making.

## 9. Conclusion

This contribution introduces a reusable and configurable
MIMIC-III short-term survival prediction task into PyHealth.

The reproduction experiment closely matches the published
population-level predictive performance across four
imputation strategies.

The fairness evaluation illustrates that higher aggregate
predictive performance can coexist with different subgroup
error disparities.

The observation-window ablation demonstrates how the
proposed task can support controlled comparisons using
an existing PyHealth model.

The contribution includes synthetic execution support,
automated tests, API documentation, reproducibility
instructions, and aggregate experimental findings.
