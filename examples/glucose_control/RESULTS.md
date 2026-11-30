# Reproduction and expert replay ablations

## Scope and protocol

We reproduced the patient-specific RL-Scratch controller of [Fox et al.
(2020)](https://proceedings.mlr.press/v126/fox20a.html), integrating the
virtual patient dataset, expert trajectory task and SAC-GRU model into PyHealth.
We used adult#001 and child#001, two patients from the authors' hyperparameter
tuning subset (Appendix A.4). We retained the original online training budget
but used one training seed (1) per configuration rather than three restarts
across all 30 patients, due to time and compute constraints.

| Parameter | Full experiments |
|---|---|
| Observation | Four hours of CGM and insulin history (48 samples each) |
| GRU | 2 layers × 128 hidden units |
| Optimizer / learning rate | Adam / 3e-4 |
| Discount / target update | 0.99 / 0.005 |
| Replay capacity / batch size | 1,000,000 / 256 |
| Epochs / online steps per epoch | 300 / 5,760 (20 simulated days) |
| Total online steps / updates | 1,728,000 / 1,722,241 |
| Online warmup | 5,760 steps |
| Validation | 2,880 steps per epoch; simulator seed initialized to 1000001 |
| Test | 100 independent 2,880-step rollouts; seeds 2000001–2000100 |
| Expert data seed | 3000001 (incremented for full-buffer chunks) |

We select the checkpoint with minimum mean validation Magni risk among
complete rollouts with BG within 30–1000 mg/dL. Testing uses deterministic
policy actions and held-out seeds, with `stop_on_done=False` as in our recorded
independent evaluation. The `safe` flag denotes simulation eligibility only.
Risk and range metrics use true simulated BG; the policy observes CGM and
insulin history, not meals. We follow the released simulator reward code
rather than the paper's CGM-based description. BB receives actual previous-step
meal information and uses constrained basal-scaled actions; it is our expert
controller baseline, not necessarily an exact match for the paper's BB protocol.

## Reproduction against the original paper

Patient-specific median Magni risk is the comparable metric in Figures 2 and 3.
Paper values below are approximate visual estimates, not released numeric
measurements. Our medians are computed from 100 test rollouts per policy.
We do not compare patient-specific means against the paper's 30-patient medians.

| Patient / method | Paper (approx.) | Our median |
|---|---:|---:|
| Adult BB | 12.0 | 8.60 |
| Adult RL-Scratch | 7.8 | 9.32 |
| Child BB | 24.4 | 21.44 |
| Child RL-Scratch | 11.7 | 10.56 |

We reproduce the core training/evaluation workflow and the much poorer BB
performance for this child patient. The adult scratch model underperforms its
approximate published result; child scratch is broadly comparable. Differences
may reflect the limited training restarts, numerical implementation, software
versions and BB protocol. This is a partial reproduction, not exact numerical
replication.

## Ablation design and results

Our extension varies initial expert replay occupancy while retaining the same
online training and gradient-update budgets. Scratch has no expert transitions;
Expert uses 5,760 BB transitions (20 days); Full Buffer uses 1,000,000 BB
transitions generated in 35 bounded trajectories (adult only). This is replay
prefill, not imitation learning or network weight pretraining. We selected this
experiment to investigate whether expert experience improves learning and
whether increasing its quantity helps further.

The following table uses arithmetic means across the 100 held-out rollouts per
configuration, except for the explicitly labeled median and eligibility rate.
TIR is BG 70–180 mg/dL, TBR is BG below 70, TAR is BG above 180. Risk is lower
better. All seven configurations completed 100 rollouts and recorded no
catastrophic failures (minimum BG below 5 mg/dL).

| Patient | Policy | Mean risk | Median risk | Risk SD | TIR % | TBR % | TAR % | Eligible % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| adult#001 | BB | 8.70 | 8.60 | 0.88 | 67.82 | 3.34 | 28.83 | 100 |
| adult#001 | Scratch | 9.79 | 9.32 | 2.40 | 64.27 | 5.50 | 30.23 | 79 |
| adult#001 | Expert | 6.46 | 6.43 | 0.50 | 68.29 | 0.36 | 31.35 | 100 |
| adult#001 | Full Buffer | 7.73 | 7.72 | 0.63 | 63.45 | 0.65 | 35.90 | 100 |
| child#001 | BB | 21.45 | 21.44 | 2.81 | 52.41 | 17.83 | 29.75 | 4 |
| child#001 | Scratch | 10.60 | 10.56 | 0.99 | 70.62 | 3.26 | 26.12 | 99 |
| child#001 | Expert | 11.54 | 11.46 | 0.91 | 64.20 | 2.03 | 33.77 | 99 |

### Training stability

| Patient | Policy | Best epoch | Best validation risk | Training terminations | Eligible validations / 300 |
|---|---|---:|---:|---:|---:|
| adult#001 | Scratch | 120 | 6.6478 | 1,687 | 123 |
| adult#001 | Expert | 164 | 6.1026 | 900 | 194 |
| adult#001 | Full Buffer | 95 | 6.2047 | 1,481 | 175 |
| child#001 | Scratch | 190 | 9.8051 | 5,728 | 127 |
| child#001 | Expert | 208 | 9.8170 | 7,922 | 153 |

### Findings

- Adult: Expert reduced mean test risk by 34.0% and TBR by 93.5% versus
  Scratch; training terminations decreased by 46.7%. Expert achieved lower
  risk than Scratch on all 100 matched test seeds.
- Child: Expert increased mean test risk by 8.9% and reduced TIR by 6.42
  percentage points versus Scratch, although TBR decreased by 37.7%.
  The results suggest a patient-specific trade-off; poorer BB expert
  performance for child#001 motivates a hypothesis about expert quality,
  but does not establish its causal effect.
- Adult quantity ablation: Full Buffer first achieved eligible validation risk
  <= 6.5 at epoch 69 (397,440 online steps), versus epoch 164 (944,640 steps)
  for Expert; Scratch never reached this threshold. Full Buffer required
  1,000,000 additional expert transitions, so early online efficiency does
  not imply better total sample efficiency. Full Buffer test risk was 19.6%
  higher than Expert. More initial expert data did not guarantee better
  held-out performance.

## Runnable example versus full experiments

The lightweight Python example varies initial expert replay size (0, 288,
2,880) with capacity 2,880, a single-layer GRU of width 32, 32-sample batches,
288 online steps and 257 gradient updates per configuration. It evaluates the
final policy for one simulated day on the same held-out seed. These deliberately
small settings are different from the full experiments and are a functional
ablation demonstration, not evidence of convergence. The script reports its
actual computed metrics; the table above is from the completed full runs.
See [README.md](README.md) for commands.

## Limitations

Only two virtual patients and one independently trained model per configuration
were evaluated. Repeated test rollouts characterize those policies, not
training-seed variability. Earlier runs may differ in random seed initialization
order; the full-buffer experiment is not a perfectly controlled single-variable
causal comparison. Paper figure values are approximate, and the constrained BB
baseline differs from the paper's meal-announcement protocol. Neither the
absence of catastrophic failures nor checkpoint eligibility establishes clinical
safety. No clinical validation was performed.
