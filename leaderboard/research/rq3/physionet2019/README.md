# RQ3 on PhysioNet 2019: run plan for results across model families (BTY-91)

This folder will hold the results of BTY-91, the second of the three main bounties of
[RQ3](https://pyhealth.readthedocs.io/en/latest/research/rq3_shift_transfer.html), for early
sepsis prediction on PhysioNet 2019 under a change of hospital. This file sets out the
protocol before any result is committed, so that the choices below are fixed before the
numbers are seen. The exact commands and commit will be added with the first results.

## Question for this dataset

How much discrimination and calibration does each model family lose when it is trained on
one hospital and tested on the other?

## Shift protocol

The main shift trains on hospital A and tests on hospital B, as the RQ3 card specifies. The
reverse direction, B to A, is also run, to check that the loss does not depend on which
hospital is the source.

Source patients are split at random, by patient, into training, validation and
in-distribution test parts in the ratio 0.8, 0.1 and 0.1. Every patient of the target
hospital forms the shifted test part. Processors, including normalisation and imputation
statistics, are fit on the source training part only.

Each model runs with seeds 42, 1337 and 2024, the seeds of the existing leaderboard task
files. Each seed draws a new source split and a new training run. The shifted test part is
the same for every seed.

The split will use the shift protocol from BTY-90 (#1877) once it is available. Until then,
`hospital_patient_split` in `examples/joint_seq_image_physionet2019_sepsis.py` is the
reference implementation of the same split.

## Cohort

The task is `PhysioNet2019Sepsis` with `clean_clinical_units=True` and `missing_mode="raw"`.

The main runs use `max_stay_hours=None`. With the default `max_stay_hours=60`, septic stays
have fewer hours before onset than non-septic stays, so stay length alone predicts sepsis.
The cohort notes in the example above report a length-only AUROC of 0.689 on hospital B,
which falls to 0.438 with `max_stay_hours=None`. On the default cohort, a shift result would
partly measure how this shortcut transfers between hospitals rather than how the models do.
The default cohort is run once with the main model of each family, as a check against
published P19 results.

The two hospitals also differ in prevalence. In the default cohort, 5.12 percent of hospital
A stays and 2.92 percent of hospital B stays are septic, according to the same notes. The
prevalence of every test part is recorded with its results, because it changes how two of
the metrics below should be read.

## Model grid

This grid is a proposal and will be confirmed with the RQ3 owner before the full runs.

| Family | Model | Note |
| --- | --- | --- |
| Reference | Stay length only | Measures the length shortcut described above. |
| Feature-engineered | Logistic regression on per-stay summaries | Trained without class weights, which would distort its predicted probabilities. |
| Feature-engineered | AutoImprover arm (BTY-80) | The selected configuration is recorded for each seed. |
| Specialized | `RNN_V2` with a GRU cell | Settings as in `leaderboard/model/yaib_mimic4_sepsis.yaml`. |
| Specialized | `Transformer`, `StageNet` | Included if they accept the task's hourly tensor input. |
| Foundation | None so far | The EHR foundation models of RQ1 read code sequences, not hourly measurements. |

## Metrics

For each model, seed and test part, the results give AUROC, AUPRC, expected calibration
error and Brier score (`roc_auc`, `pr_auc`, `ECE` and `brier` in `pyhealth.metrics.binary`),
together with the prevalence of the part.

Two of these metrics move with prevalence alone, so they need care when the in-distribution
and shifted parts are compared.

AUPRC depends on prevalence. Since hospital B has the lower prevalence, AUPRC falls from A
to B even for a model whose ranking of patients does not change. The results therefore also
give AUPRC divided by prevalence, which can be compared across the two parts.

A change in prevalence also moves calibration. Expected calibration error on the shifted
part mixes a change in the intercept, which resetting the base rate would remove, with a
change in the slope, which it would not. The results therefore add the calibration
intercept and slope, estimated by a logistic regression of the outcome on the predicted log
odds. This separates the two sources and links to BTY-94 (recalibration on a new site).

## Uncertainty

The results carry two sources of uncertainty. Variation across the three training seeds is
reported as the mean and standard deviation that `ModelBenchmark` already writes. Variation
from the finite test sets is estimated with a bootstrap that resamples patients within each
test part, 1,000 times per seed, and is saved as interval endpoints only. If #1883 (BTY-96)
merges first, its bootstrap is used instead, so that RQ3 and RQ4 report intervals the same
way. How the main table combines the two sources is settled with the RQ3 owner and BTY-92
(#2027).

## Outputs

Results go under `leaderboard/research/rq3/physionet2019/<task>/<model>/result.json`, with
the task names `sepsis_a_to_b`, `sepsis_b_to_a` and `sepsis_a_to_b_max60` for the default
cohort check. Only aggregate results are committed. Per-patient predictions, patient
splits, checkpoints and training logs stay on the machine that ran them.

## Data and compute

PhysioNet 2019 is open access and needs no credentials; `download_physionet2019` in
`pyhealth.datasets` fetches it. The runs use the author's own GPU allocation on the Harvard
FASRC cluster.

## Later in this pull request

After PhysioNet 2019, the same grid runs on eICU split by `hospitalid` and on MIMIC-IV
split by `anchor_year_group`, with the BTY-90 protocols for those datasets. These runs use
the same compute under the author's PhysioNet credentialed data use agreement. No
credentialed data is sent to any third-party service.

## Open questions for the RQ3 owner

1. Which model families should run on PhysioNet 2019, given that the foundation models
   expect code sequences?
2. Should `max_stay_hours=None` be the main cohort, with the default of 60 kept only as a
   check against published results?
3. Should the confidence intervals resample patients within each test part, with variation
   across seeds reported separately?
