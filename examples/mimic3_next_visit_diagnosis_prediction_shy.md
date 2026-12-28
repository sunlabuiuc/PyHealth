# SHy on MIMIC-III next-visit diagnosis prediction: results

Results of `examples/mimic3_next_visit_diagnosis_prediction_shy.py` for SHy
([Yu et al., "Self-Explaining Hypergraph Neural Networks for Diagnosis
Prediction", CHIL 2025](https://arxiv.org/abs/2502.10689)) and PyHealth's
RETAIN baseline.

## Setup

The setup is described in the script's docstring; these runs used real
MIMIC-III v1.4 (`--root`), default settings (300 epochs, patience 25) and one
T4 GPU. 7,499 patients have at least two admissions (the paper reports
7,493), giving 3,622 label codes. Scores are on the test split, with the
checkpoint chosen on validation Recall@20.

## Reproduction

The 3-seed rows are the mean and standard deviation over seeds 0-2; the
authors' protocol rows are seed 0.

| Configuration | Recall@10 | Recall@20 | nDCG@10 | nDCG@20 |
|---|---|---|---|---|
| Paper RETAIN (Table 1) | 0.2024 | 0.2958 | 0.3136 | 0.3167 |
| Paper SHy (Table 1) | 0.2775 | 0.3831 | 0.4135 | 0.4088 |
| RETAIN (3 seeds) | 0.2598 ± 0.0069 | 0.3506 ± 0.0086 | 0.4196 ± 0.0077 | 0.4008 ± 0.0075 |
| SHy (3 seeds) | 0.2615 ± 0.0035 | 0.3600 ± 0.0043 | 0.4067 ± 0.0061 | 0.3956 ± 0.0048 |
| RETAIN, authors' protocol | 0.2753 | 0.3690 | 0.4277 | 0.4103 |
| SHy, authors' protocol | 0.2688 | 0.3731 | 0.4074 | 0.4000 |

The authors' protocol rows (`--experiments protocol`) follow the authors'
released code, which has no validation set: the checkpoint is picked on the
test split, so those rows are optimistic by construction.

- Under the authors' protocol SHy reaches 0.3731 Recall@20, 0.01 below the
  paper's 0.3831.
- With validation-based selection SHy beats RETAIN on Recall@20 on every
  seed, while RETAIN has the higher nDCG@10.
- PyHealth's RETAIN scores 0.3506 Recall@20 against 0.2958 in the paper, so
  the paper's 9-point margin over RETAIN shrinks to about 1 point.

## Ablations and extensions

None of these rows is in the paper. Seed 0, same setup as above.

| Experiment | Configuration | Recall@10 | Recall@20 | nDCG@10 | nDCG@20 |
|---|---|---|---|---|---|
| `recovery` | SHy add_ratio=0.0 | 0.2685 | 0.3713 | 0.4090 | 0.3993 |
| `recovery` | SHy add_ratio=0.1 | 0.2672 | 0.3658 | 0.4090 | 0.3976 |
| `recovery` | SHy add_ratio=0.2 | 0.2669 | 0.3672 | 0.4072 | 0.3970 |
| `recovery` | SHy add_ratio=0.4 | 0.2690 | 0.3665 | 0.4103 | 0.3988 |
| `recovery` | SHy random links 0.2 | 0.2609 | 0.3686 | 0.4021 | 0.3957 |
| `hierarchy` | SHy hierarchical emb. | 0.2682 | 0.3687 | 0.4077 | 0.3973 |
| `hierarchy` | SHy flat emb. | 0.2648 | 0.3604 | 0.4019 | 0.3906 |
| `omega` | SHy omega=0.04 | 0.2657 | 0.3723 | 0.4068 | 0.3989 |
| `time_gaps` | SHy no time gaps | 0.2621 | 0.3701 | 0.4003 | 0.3946 |
| `time_gaps` | SHy + time gaps | 0.2695 | 0.3726 | 0.4122 | 0.4021 |
| `task` | RETAIN all visits | 0.2652 | 0.3567 | 0.4162 | 0.3971 |
| `task` | RETAIN max_visits=3 | 0.2697 | 0.3592 | 0.4218 | 0.4037 |
| `task` | RETAIN max_visits=1 | 0.2531 | 0.3460 | 0.4033 | 0.3876 |
| `task` | RETAIN 3-digit codes | 0.4042 | 0.5453 | 0.5725 | 0.5706 |

Four seed-0 runs of the same SHy configuration (the baseline run at 0.3630
and the control rows `add_ratio=0.2`, `hierarchical emb.` and `no time
gaps`) scored 0.3630-0.3701 Recall@20, so differences below about 0.007 are
run-to-run noise.

- False-negative recovery has no measurable effect: `add_ratio` from 0 to
  0.4 and random links all fall within noise.
- Hierarchical ICD-9 embeddings beat a flat embedding table by a small
  margin, at the edge of noise (0.3687 vs 0.3604 Recall@20).
- Visit time gaps (extension) give a small nDCG gain.
- `omega` 0.04 (the authors' README value) scores 0.3723 Recall@20, just
  above the 0.3630-0.3701 range of the `omega` 0 runs, so it is at least as
  accurate. The paper compares the two settings on explanation quality only
  (its Table 3, see below).
- RETAIN needs only the last three visits; with the last visit alone it
  loses about 0.011 Recall@20. 3-digit codes are a much easier label space,
  so that row is not comparable with the full-code rows.

Deterministic evaluation masks (`stochastic_eval=False`) keep about 0.1% of
the (visit, code) pairs and score 0.23 Recall@20 against 0.37 with sampled
masks, so sampling stays the default.

### Runnable synthetic baseline comparison

The planned SHy-versus-RETAIN baseline was also executed on PyHealth's public synthetic MIMIC-III data using 20 training epochs, patience 5,
batch size 128, and seed 0.

| Model | Recall@10 | Recall@20 | nDCG@10 | nDCG@20 |
|---|---:|---:|---:|---:|
| RETAIN | 0.000 | 0.200 | 0.000 | 0.084 |
| SHy (paper settings) | 0.051 | 0.462 | 0.065 | 0.178 |

On this small synthetic evaluation set, SHy achieved higher unmasked Recall@20 and nDCG@20 than RETAIN. These scores are included to verify the planned baseline comparison and runnable evaluation pipeline, not as a reproduction of the paper's real MIMIC-III performance.

## Tuned RETAIN

This comparison is not in the paper. It uses the same setup as above, on one
RTX 4070 laptop GPU. A fresh seed-0 `baseline` run on that machine scored
0.3555 (RETAIN) and 0.3659 (SHy) Recall@20, in line with the rows above.

The untuned RETAIN (the `baseline` row) uses PyHealth's defaults (embedding
size 128, dropout 0.5) and the script's learning rate 1e-4 and batch size 128.
Tuning changes the learning rate, batch size and dropout.

`retain_hparams` tunes RETAIN's learning rate and batch size on a 5 x 7
grid, with every setting run on seeds 0, 1 and 2. The setting is chosen on
the three-seed mean of validation Recall@20; only the two chosen settings'
test scores were looked at. Runs may train for up to 500 epochs (patience
25). Two runs reached that cap, both at learning rate 1e-4 (batch 23 seed 1
and batch 32 seed 2), so those two cells may be slightly low.

The search began with batch sizes 4 to 16. At learning rate 5e-4, the
validation score was still rising at batch 16, the edge of the grid, so
batches 23 and 32 were added. The scores fall again at batch 32, which
suggests that the grid now covers the best region.

| Learning rate | Batch 4 | Batch 6 | Batch 8 | Batch 12 | Batch 16 | Batch 23 | Batch 32 |
|---|---|---|---|---|---|---|---|
| 1e-4 | 0.3894 | 0.3921 | 0.3820 | 0.3881 | 0.3846 | 0.3849 | 0.3814 |
| 2e-4 | 0.3917 | 0.3922 | 0.3920 | **0.3956** | 0.3920 | 0.3887 | 0.3852 |
| 3e-4 | 0.3910 | 0.3922 | 0.3947 | 0.3918 | 0.3929 | 0.3921 | 0.3879 |
| 5e-4 | 0.3860 | 0.3906 | 0.3914 | 0.3915 | 0.3925 | **0.3940** | 0.3890 |
| 1e-3 | 0.3810 | 0.3847 | 0.3874 | 0.3892 | 0.3888 | 0.3910 | 0.3867 |

- The whole grid spans 0.015, and single seeds of one setting differ by up
  to 0.025, so the top cells are close to a tie. The best batch size tends
  to grow with the learning rate. Learning rate 1e-3 is worst at batch 4 and
  6, and 1e-4 is worst from batch 8 up.
- The grid uses dropout 0.6 and embedding size 128. Dropout was chosen in an
  earlier pass at learning rate 3e-4 and batch 8 (seed 0, 300 epochs):
  validation Recall@20 was 0.3489, 0.3771, 0.3893, 0.3941, 0.4018 and 0.3878
  with dropout 0.1, 0.3, 0.4, 0.5, 0.6 and 0.7.
- At the best cell the embedding size was varied over three seeds: 0.3865
  with 90, 0.3956 with 128 and 0.3949 with 180, so RETAIN's default of 128
  stays.
- The top settings are within seed noise of each other, so `retain_tuned`
  uses the fastest one found within 0.003 of the best cell: learning rate
  5e-4 with batch 23 (validation 0.3940). All eight neighbouring cells
  score lower. It also runs the best cell (learning rate 2e-4, batch 12) for
  reference.

Every setting within 0.003 of the best cell was timed with nothing else on
the GPU:

| Setting | Validation Recall@20 | Minutes, seeds 0, 1 and 2 | Mean minutes |
|---|---|---|---|
| lr 2e-4, batch 12 (best cell) | 0.3956 | 104, 108, 113 | 108 |
| lr 3e-4, batch 8 | 0.3947 | 82, 75, 68 | 75 |
| lr 5e-4, batch 23 (recommended) | 0.3940 | 56, 39, 49 | 48 |
| lr 3e-4, batch 16 | 0.3929 | 56, 64, 59 | 60 |

Times are approximate, because the laptop's speed varied between runs.

| Configuration | Recall@10 | Recall@20 | nDCG@10 | nDCG@20 | Minutes |
|---|---|---|---|---|---|
| RETAIN, default (3 seeds, from above) | 0.2598 ± 0.0069 | 0.3506 ± 0.0086 | 0.4196 ± 0.0077 | 0.4008 ± 0.0075 | 99 |
| SHy (3 seeds, from above) | 0.2615 ± 0.0035 | 0.3600 ± 0.0043 | 0.4067 ± 0.0061 | 0.3956 ± 0.0048 | 69 |
| RETAIN tuned (3 seeds) | 0.2891 ± 0.0050 | 0.3853 ± 0.0073 | 0.4521 ± 0.0058 | 0.4325 ± 0.0073 | 48 |
| RETAIN tuned, best score (3 seeds) | 0.2910 ± 0.0052 | 0.3900 ± 0.0079 | 0.4550 ± 0.0063 | 0.4363 ± 0.0071 | 108 |

Standard deviations for the tuned rows divide by the number of seeds (3).
Minutes are per run with nothing else on the GPU (mean of seeds 0, 1 and 2).
SHy was timed in separate runs on the same laptop (66, 74 and 68 minutes).
Default RETAIN reached its 300-epoch limit in all three timing runs (102, 96
and 101 minutes) and was still improving slightly, so its score might rise a
little with longer training. The recommended tuned runs stopped on their own
after 188 to 232 epochs.

- Tuning lifts RETAIN from 0.3506 to 0.3853 Recall@20, above SHy (0.3600)
  on all four metrics. Every tuned seed (0.3907, 0.3901 and 0.3750) is above
  SHy's three-seed mean.
- Tuned RETAIN is above the paper's SHy on Recall@20 (0.3853 against 0.3831)
  and on the other three metrics, so the paper's margin over RETAIN does not
  hold against a tuned RETAIN.
- Averaged over three seeds, tuned RETAIN trained nearly 1.5 times
  faster than SHy and about twice as fast as the default RETAIN.
- The best-scoring setting adds 0.0047 Recall@20 but takes more than twice
  as long.
- SHy was not tuned here; it uses the paper's settings.

## Robustness and explanations

The paper's masking test (Section 4.3, Table 2) and explanation metrics (Table 3) are summarized below. The original MIMIC-III results were measured from seed-0 checkpoints. The example script now includes a runnable robustness experiment that independently masks 25% and 75% of historical diagnoses at test time, without retraining, and reports Recall@10/20, nDCG@10/20, Complexity, and Distinctness across add_ratio values of 0.0, 0.1, 0.2, and 0.4.

The script does not currently reproduce the paper's Faithfulness metric or the percentage of hidden diagnosis links recovered by the false-negative recovery step.

### Masking test

Each (visit, code) pair in a test patient's history is hidden independently
with probability 25% or 75%; the models are not retrained. The table gives
Recall@20 and its relative drop from the unmasked score, as in the paper's
Table 2 (which has no RETAIN row), and the share of hidden pairs that SHy's
recovery step adds back, counted before the phenotype masks are applied.

| Model | No masking | 25% masked | 75% masked | Hidden codes recovered (25% / 75%) |
|---|---|---|---|---|
| Paper SHy | 0.3831 | 0.3604 (-5.9%) | 0.3020 (-21.2%) | 4.8% / 0.7% |
| RETAIN | 0.3567 | 0.3371 (-5.5%) | 0.2467 (-30.8%) | - |
| SHy add_ratio=0.2 | 0.3681 | 0.3471 (-5.7%) | 0.2759 (-25.0%) | 6.4% / 0.7% |
| SHy add_ratio=0.0 | 0.3659 | 0.3509 (-4.1%) | 0.2770 (-24.3%) | 0 / 0 |
| SHy random links 0.2 | 0.3677 | 0.3439 (-6.5%) | 0.2705 (-26.4%) | 0.3% / 0.1% |

The RETAIN row is the `task` control checkpoint. `SHy add_ratio=0.2` is the
paper setting, evaluated on the `hierarchy` control checkpoint; the other two
SHy rows are `recovery` checkpoints. Their unmasked scores differ from the
ablation table by up to about 0.005 because SHy samples its masks at
evaluation.

- At 25% masking SHy and RETAIN lose about the same (5.7% and 5.5%), in
  line with the paper's 5.9% for SHy. At 75% SHy loses 25% against RETAIN's
  31% (paper SHy: 21%).
- The recovery step does add back hidden codes: 6.4% / 0.7% of them (the
  paper reports 4.8% / 0.7% for its phenotypes), about 19 times more than
  random links at 25% masking (6.44% against 0.34% before rounding).
- Recovery is not what makes SHy more robust: without it, or with random
  links, Recall@20 stays within 0.007 of the paper setting at every masking
  level.

### Explanation metrics

| Model | Faithfulness | Complexity | Distinctness |
|---|---|---|---|
| Paper RETAIN (Table 3) | 0.1867 | 17.66 | - |
| Paper SHy (Table 3) | 0.5915 | 10.18 | 0.7749 |
| Paper SHy w/o L_alpha (Table 3) | 0.7381 | 5.09 | 1.0000 |
| SHy omega=0 | 0.1629 | 8.27 | 0.8208 |
| SHy omega=0.04 | 0.2834 | 9.84 | 0.7908 |

Complexity is the number of (visit, code) pairs kept, summed over the K = 5
phenotypes of a patient, and distinctness is the paper's formula (1 means no
overlap between phenotypes). Faithfulness is the per-patient Pearson
correlation between the phenotype weights and the drop in predicted
probability on the true next-visit codes when a phenotype is removed from
the mixture and the remaining weights are renormalised. The paper removes
explanation units "from the input" and gives no further detail, so the
faithfulness values are not directly comparable.

- Explanations are concise and distinct, as in the paper: 8.3 kept pairs
  against the 20.6 history codes of an average test patient, with little
  overlap between phenotypes.
- Faithfulness is 0.16, far below the paper's 0.59, so that claim is not
  reproduced under our reading of the metric.
- `omega` 0 is the paper's "w/o L_alpha" setting. The paper reports that for
  most patients it collapses to one non-empty phenotype (distinctness 1.0,
  complexity 5.1); our `omega` 0 model does not (distinctness 0.82,
  complexity 8.3).
- With `omega` 0.04 all three metrics move toward the paper's values for the
  full model.

### Runnable synthetic robustness experiment

To verify that the robustness evaluation is reproducible without access to protected MIMIC-III data, the experiment was also executed using PyHealth's public synthetic MIMIC-III data with the standard SHy configuration, 20 training epochs, patience 5, batch size 128 and seed 0.

| add_ratio | Complexity | Distinctness | Recall@20 | 25% masked Recall@20 | 75% masked Recall@20 |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 25.67 | 0.435 | 0.195 | 0.554 | 0.169 |
| 0.1 | 26.33 | 0.426 | 0.128 | 0.195 | 0.169 |
| 0.2 | 29.67 | 0.481 | 0.462 | 0.221 | 0.503 |
| 0.4 | 35.00 | 0.430 | 0.128 | 0.246 | 0.103 |

Increasing `add_ratio` generally increased explanation Complexity, from 25.67 retained visit-diagnosis pairs at `add_ratio=0.0` to 35.00 at `add_ratio=0.4`. Distinctness remained in a relatively narrow range of approximately 0.43-0.48.

Prediction performance under masking was not monotonic on the small synthetic evaluation set. In several configurations a masked score exceeded its corresponding unmasked score. Therefore, these synthetic results are used to demonstrate deterministic execution of the masking and explanation-evaluation pipeline rather than to claim improved robustness from heavier masking. The MIMIC-III results above remain the more meaningful comparison with the paper.

## RobustSHy incomplete-history extension

As an additional robustness extension, `RobustSHy` applies 25% diagnosis-history
dropout during training and is evaluated using the same controlled 25% and 75%
test-history masking as SHy.

A two-epoch quick run on PyHealth's public synthetic MIMIC-III data produced:

| Model | Recall@20 | Masked 25% Recall@20 | Masked 75% Recall@20 | Masked 25% nDCG@20 | Masked 75% nDCG@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SHy (`add_ratio=0.2`) | 0.5179 | 0.0923 | 0.1846 | 0.0537 | 0.0889 |
| RobustSHy (`history_dropout=0.25`) | 0.5179 | 0.0923 | 0.1846 | 0.0523 | 0.0889 |

In this small synthetic smoke test, training-time history dropout did not improve
masked-history performance over the comparable SHy configuration. Because this
run uses synthetic data and only two training epochs, these results validate
the implementation and reproducibility of the extension rather than clinical
performance.
