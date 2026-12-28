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

## How the runs were carried out

This section was added with the first results. It records where the runs differ from, or
add detail to, the plan above, which is otherwise left as it was written before any result
was seen.

**Split.** BTY-90 (#1877) has not yet merged a protocol for PhysioNet 2019, and
`hospital_patient_split` in the example has no in-distribution test part. The runner,
`run_shift.py`, therefore defines `HospitalShiftSplit`, which uses the patient assignment of
the CPBench `ShiftSplit` already on master. Source patients go to training, validation and
in-distribution test in the ratio 0.8, 0.1 and 0.1, and every target patient goes to the
shifted test part. It will be replaced by the BTY-90 protocol once that merges.

**Preprocessing.** The task's raw hourly values, without z-scoring, are passed to PyHealth's
jagged series processor, which forward fills, fills the remaining gaps with the training
mean, z-scores each variable and adds missing-value indicators, as the YAIB tasks do.
`set_task` fits this processor on the training part only. Stays longer than 60 hours keep
their last 60 hours, the task's default `max_length`. Values are not clipped at five
standard deviations, unlike the example script, because the plan did not specify it.

**Stay length only.** This is a logistic regression on the number of hours in the series,
fitted on the training part. Fitting it, rather than ranking stays by length, gives
probabilities to which the calibration metrics apply.

**Logistic regression on summaries.** For each of the 34 variables, the features are the
mean, minimum, maximum and last value of the processed series and the share of hours
observed, 170 features in all. They are standardised, and the inverse regularisation
strength is chosen from 0.01, 0.1 and 1 by validation log loss.

**GRU.** `RNN_V2` uses the settings of the `rnn_gru` entry in
`leaderboard/model/yaib_mimic4_sepsis.yaml`: AdamW at a learning rate of 0.001, batch size
64 and 10 epochs. The epoch with the lowest validation loss is kept.

**Models not yet run.** `Transformer` and `StageNet` take tensor or code inputs, not the
jagged series that carries the imputation above, so running them needs a second input
pipeline. The AutoImprover arm is also not yet run: its search proposers can call a
language model, and a proposer has to be chosen first. Both points are put to the RQ3
owner below.

**Metric names.** Each `result.json` keeps the layout that `ModelBenchmark` writes. Metric
names carry the test part as a prefix: `in_dist/` for held-out source patients, `shifted/`
for the target hospital, and `change/` for the shifted value minus the in-distribution
value. `pr_auc_lift` is AUPRC divided by prevalence. The calibration intercept is
calibration-in-the-large, with the predicted log odds as an offset, and the slope comes
from regressing the outcome on the predicted log odds; both are computed by
`pyhealth.metrics.binary`. Bootstrap intervals are percentile intervals, and a resample
whose classes separate perfectly is left out of the calibration slope's interval.

**Data.** When these runs were made, `download_physionet2019` downloaded nothing. It
listed files from PhysioNet's top-level `SHA256SUMS.txt`, which no longer names the
training records. The 40,336 files were therefore fetched from the directory listing at
`https://physionet.org/files/challenge-2019/1.0.0/training/`. Pull request 1939 has since
fixed the downloader on `master`. It now reads each set's directory listing and fetches
the records.

**Compute.** The runs used CPU nodes of the Harvard Business School research grid rather
than the GPU allocation named above, with eight cores per job, Python 3.12 and PyTorch
2.13 from conda-forge. Each task, with all three models and three seeds, took between 64 and
74 minutes.

**Commands.** Each task was run once with all three models and the three seeds:

```bash
python leaderboard/research/rq3/physionet2019/run_shift.py --root <data> \
    --cache-dir <cache> --work-dir <work> \
    --output-dir leaderboard/research/rq3/physionet2019 \
    --source A --max-stay-hours 0 --num-workers 4 --threads 8
```

`--source B` gives `sepsis_b_to_a`, and `--source A --max-stay-hours 60` gives
`sepsis_a_to_b_max60`. The tests are in `tests/core/test_rq3_physionet2019_shift.py`.

## Results

All nine runs finished: three tasks, each with three models and three seeds. Every model
ranks patients less well on the other hospital than on held-out patients from its own
hospital. On the other hospital, both learned models also become miscalibrated in a way
that a new base rate alone would not repair. One caveat matters for how the results are
read. In the main cohort, the number of hours a model reads still predicts sepsis, and the
GRU can use it. This is described under "The number of hours as a shortcut" below.

Each cell gives the mean over seeds 42, 1337 and 2024, with the standard deviation in
parentheses. The source test part is the held-out tenth of the training hospital, and the
target test part is every stay of the other hospital. AUPRC lift is AUPRC divided by the
prevalence of the part. The bootstrap intervals for each seed are in the `result.json`
files.

### Hospital A to hospital B (`sepsis_a_to_b`)

With seed 42, the parts hold 16076 training, 2010 validation and 2009 source test stays, and the target test part holds 19748 stays. Mean prevalence is 0.071 in the source test part and 0.045 in the target.

| Model | AUROC, source | AUROC, target | AUPRC lift, source | AUPRC lift, target | ECE, source | ECE, target | Calibration intercept, target | Calibration slope, target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stay length only | 0.501 (0.014) | 0.438 (0.000) | 4.271 (0.381) | 4.231 (0.000) | 0.009 (0.004) | 0.035 (0.001) | -0.591 (0.014) | -1.540 (0.252) |
| Logistic regression on summaries | 0.843 (0.003) | 0.654 (0.013) | 5.482 (0.164) | 3.486 (0.184) | 0.021 (0.002) | 0.019 (0.002) | -0.230 (0.050) | 0.518 (0.069) |
| GRU | 0.936 (0.015) | 0.833 (0.012) | 10.574 (0.923) | 6.324 (2.350) | 0.015 (0.003) | 0.070 (0.038) | -2.534 (1.780) | 0.499 (0.162) |

### Hospital B to hospital A (`sepsis_b_to_a`)

With seed 42, the parts hold 15798 training, 1975 validation and 1975 source test stays, and the target test part holds 20095 stays. Mean prevalence is 0.045 in the source test part and 0.077 in the target.

| Model | AUROC, source | AUROC, target | AUPRC lift, source | AUPRC lift, target | ECE, source | ECE, target | Calibration intercept, target | Calibration slope, target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stay length only | 0.590 (0.039) | 0.512 (0.000) | 7.082 (1.277) | 5.327 (0.000) | 0.018 (0.004) | 0.031 (0.001) | 0.560 (0.022) | -0.594 (0.044) |
| Logistic regression on summaries | 0.810 (0.019) | 0.712 (0.006) | 6.597 (0.696) | 2.110 (0.088) | 0.015 (0.003) | 0.067 (0.006) | -0.815 (0.069) | 0.402 (0.024) |
| GRU | 0.878 (0.008) | 0.817 (0.006) | 12.516 (1.988) | 5.196 (0.348) | 0.012 (0.004) | 0.026 (0.007) | 0.165 (0.234) | 0.720 (0.062) |

### Hospital A to hospital B, default cohort (`sepsis_a_to_b_max60`)

With seed 42, the parts hold 15632 training, 1954 validation and 1954 source test stays, and the target test part holds 19199 stays. Mean prevalence is 0.052 in the source test part and 0.029 in the target.

| Model | AUROC, source | AUROC, target | AUPRC lift, source | AUPRC lift, target | ECE, source | ECE, target | Calibration intercept, target | Calibration slope, target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stay length only | 0.743 (0.016) | 0.689 (0.000) | 8.394 (0.526) | 9.480 (0.000) | 0.032 (0.003) | 0.033 (0.000) | -0.680 (0.011) | 0.675 (0.006) |
| Logistic regression on summaries | 0.845 (0.006) | 0.679 (0.003) | 8.922 (0.710) | 5.816 (0.071) | 0.012 (0.002) | 0.011 (0.001) | -0.173 (0.003) | 0.569 (0.015) |
| GRU | 0.904 (0.003) | 0.791 (0.013) | 12.104 (0.833) | 8.249 (3.912) | 0.013 (0.003) | 0.070 (0.038) | -2.496 (1.581) | 0.536 (0.199) |

### What the tables show

**Check against the cohort notes.** On the default cohort, stay length alone reaches an
AUROC of 0.689 on hospital B, the value the cohort notes report. The prevalences of the two
test parts, 5.2 and 2.9 percent, are close to the notes' figures of 5.12 and 2.92 percent.

**Ranking.** From A to B, the AUROC of the summary model falls from 0.843 to 0.654, and
that of the GRU falls from 0.936 to 0.833. From B to A, they fall from 0.810 to 0.712 and
from 0.878 to 0.817.

**Calibration.** On held-out patients from the source hospital, the calibration slopes of
both learned models lie between 0.96 and 1.09. On the target hospital they lie between
0.40 and 0.72, in all six cases. A slope below one means the predictions are too extreme.
Moving the intercept to match the new prevalence would not correct this, so this part of
the change is not an effect of the base rate.

**Seeds.** For the GRU trained on hospital A, seed 2024 is well calibrated on held-out
hospital A patients, with an AUROC of 0.916 against 0.951 and 0.940 for the other two
seeds. On hospital B, however, its calibration
intercept is about minus 5 and its expected calibration error is 0.123, against 0.034 and
0.054 for the other two seeds. The same seed behaves the same way in the default cohort.
Validation on the source hospital therefore did not reveal which trained model would fail
on the target. This seed accounts for most of the large standard deviations of the GRU in
the two A to B tables.

### The number of hours as a shortcut

The cohort section above expected `max_stay_hours=None` to remove the length shortcut,
because the stay-length logistic regression falls to an AUROC of 0.438 on hospital B. That
model can only rank shorter stays above longer ones, or the reverse. In this cohort the
shortcut works at both ends of the range, as these counts from the raw files show:

| Hours a model reads | Hospital A stays | Of which septic | Hospital B stays | Of which septic |
| --- | --- | --- | --- | --- |
| 1 to 5 | 203 | 203 | 104 | 104 |
| 6 to 59 | 19,375 | 835 | 19,113 | 478 |
| 60, the cap | 555 | 549 | 560 | 337 |

Every stay that a model reads for five hours or less is septic. In hospital A almost no
non-septic stay lasts longer than 59 hours, so reaching the 60-hour cap nearly always means
sepsis there. In hospital B it means sepsis in 60 percent of cases. Suppose each stay is
scored by the sepsis rate, in hospital A, of stays with the same number of hours. This
score reaches an AUROC of 0.865 on hospital A and 0.821 on hospital B. The hospital A
figure is computed on all of its stays rather than on the test part. In the default cohort,
the same score reaches 0.794 and 0.719.

The GRU reads the hours one at a time and can learn to count them, while the summary model
has no direct measure of length. Part of the lead of the GRU, and part of its smaller loss
on the target hospital, may therefore come from the number of hours rather than from the
measurements. These runs do not show how large that part is. For the same reason, the note
in `PhysioNet2019Sepsis` that `max_stay_hours=None` removes the truncation-length bias is
incomplete. Question 6 below asks how the RQ3 owner would like this handled.

## Open questions for the RQ3 owner

1. Which model families should run on PhysioNet 2019, given that the foundation models
   expect code sequences?
2. Should `max_stay_hours=None` be the main cohort, with the default of 60 kept only as a
   check against published results?
3. Should the confidence intervals resample patients within each test part, with variation
   across seeds reported separately?
4. Should `Transformer` and `StageNet` be run through a second input pipeline, given that
   they do not read the jagged series used above?
5. Which proposer should the AutoImprover arm use on this task, given that some proposers
   call a language model?
6. How should the shortcut described under "The number of hours as a shortcut" be
   handled? One option is a baseline that uses only the number of hours. Another is to give
   every model the same fixed window of hours. A third is to report it as part of the shift.
