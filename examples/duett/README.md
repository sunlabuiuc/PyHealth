# DuETT on PhysioNet 2012

Contributor: Orlando Xie (UIUC NetID **ox2**).

This independently implemented PyHealth pipeline predicts in-hospital mortality
from the first 48 hours of ICU measurements. It includes strict source checks,
a mortality task, dual event/time attention, four masked reconstruction heads,
fine-tuning, checkpoint recovery and matched tree/missingness experiments.

Paper: [Labach et al., ML4H 2023](https://proceedings.mlr.press/v219/labach23a.html).
Reference code audited at
[`a99282ce`](https://github.com/layer6ai-labs/DuETT/tree/a99282ce1bd6bae289905d6dfad3c40b1a9256a5).

The primary evidence is now a **full-budget PhysioNet experiment**, using all
8,390 eligible training-pool patients, 300 SSL epochs and 50 fine-tuning epochs
for each of three seeds. The reference architecture is full sized for 32 bins:
D=24, two dual layers, two heads, head dimension 12 and FFN=512.
This is an independent reproduction with documented preprocessing and training
corrections. It does not reproduce every task or experiment in the paper.

## Installation and executable workflows

Run from an editable PyHealth checkout with Python 3.12/3.13:

```bash
pip install -e ".[xgboost,lint]"
pip install matplotlib  # optional figures

# Offline, tiny single-run integration check:
python examples/my_replication.py --synthetic --tiny --device cpu \
    --output-dir .artifacts/duett/smoke

# Offline matrix integration check; smoke preset uses one epoch per stage:
python examples/duett_full_budget.py --smoke --device cpu --configs A D \
    --seeds 2020 --output-dir .artifacts/duett/matrix-smoke

# Full real-data matrix: A/B/C/D, three fine-tuning seeds, trees and missingness:
python examples/duett_full_budget.py --root ../data/physionet2012 --device cuda \
    --output-dir .artifacts/duett/full-budget --cache-dir .artifacts/dc

# Add --download if the open-access source files are not already present.
# Resume the same source/data/settings after interruption:
python examples/duett_full_budget.py --root ../data/physionet2012 --device cuda \
    --output-dir .artifacts/duett/full-budget --cache-dir .artifacts/dc --resume

python examples/duett_full_budget_report.py \
    --results-dir .artifacts/duett/full-budget
```

`--configs`, `--seeds`, `--skip-baselines` and `--skip-missingness` can select
parts of the workflow. The default real matrix has **no training-patient cap**.
An optional `--splits` imports prior partitions and restores all unused training
IDs. The original 20/10-epoch matrix scripts remain available for pilot work;
they do not generate the primary results below.

The measured environment was Windows, Python 3.13, torch 2.10.0+cu128 and an
RTX 5070 Ti. CPU operation is supported. Use a short cache path on Windows.
Source/data/configuration hashes guard resume, including byte-level source
changes such as formatting. Preserve historical checkpoints rather than
rewriting their fingerprints after packaging changes.

## Cohort and protocol

Under the documented cleanup, 11,988 of 12,000 stays are eligible; 12 have no
valid dynamic observations. The full experiment uses **8,390 train / 1,799
validation / 1,799 test**, with no unused training patients. Validation/test
membership is identical to the earlier pilot, rather than a fresh external
validation set. The expanded training pool supplies the fitted statistics.

There are 36 dynamic variables, including MechVent, and eight static features,
with Weight treated as static. Fixed 48-hour bins hold the last observed value;
each duplicate raw row contributes to counts. Normalization uses only observed
training-bin values (population SD), with standardized clipping at +/-5. Held-out
statistics are never fitted. Training-fitted processors are reused at inference.

A=32 bins/counts; B=16 bins/counts; C=32 bins/binary presence; D=32 bins/no
explicit indicator. Each has one 300-epoch SSL run (seed 2020) and shares its
selected encoder across fine-tuning seeds 2020/2021/2022, each trained 50 epochs.
Batch size is 512. AdamW LR/weight decay are 3e-4/0.1 for SSL and 1e-4/1e-5 for
fine-tuning, with gradient clipping at norm 1. Warmup is 2,000/1,000 optimizer
calls, followed by inverse-square-root decay. There are 17 calls per epoch:
5,100 SSL and 850 fine-tuning calls per seed. Fine-tuning therefore remains in
the released 1,000-call warmup throughout its planned 50 epochs.

SSL selects minimum validation four-head loss. Fine-tuning initializes a fresh
classifier, transfers the encoder, then averages the five highest-validation-AP
checkpoints. Test scores do not choose checkpoints or search candidates. SSL
selected epoch 299 for A/C/D and 300 for B; best individual fine-tuning epochs
range from 44 to 50. These boundary-adjacent selections do not establish full
convergence. The [training curves](results/training_curves.png) show the actual
trajectories rather than the earlier blanket claim that every run is rising.

## Clean held-out results

AP means `sklearn.average_precision_score` over the full test cohort, not
trapezoidal PR integration. Values are **mean +/- sample SD over three supervised
training seeds**, which share one SSL encoder per configuration.

| Model | Test AP | Test ROC-AUC |
|---|---:|---:|
| **A: 32 bins, counts (primary)** | **0.5763 +/- 0.0146** | **0.8778 +/- 0.0013** |
| B: 16 bins, counts | 0.5812 +/- 0.0063 | 0.8767 +/- 0.0009 |
| C: 32 bins, presence | 0.5711 +/- 0.0138 | 0.8765 +/- 0.0019 |
| D: 32 bins, no explicit indicator | 0.5645 +/- 0.0029 | 0.8727 +/- 0.0009 |
| XGBoost counts, fixed | 0.5265 +/- 0.0012 | 0.8598 +/- 0.0016 |
| XGBoost counts, validation-selected | 0.5343 +/- 0.0206 | 0.8622 +/- 0.0024 |
| XGBoost presence, fixed | 0.5268 +/- 0.0052 | 0.8614 +/- 0.0009 |
| XGBoost presence, validation-selected | 0.5309 +/- 0.0136 | 0.8596 +/- 0.0064 |

Primary A has higher observed mean AP by **0.0420** and ROC-AUC by **0.0156**
than the validation-selected counts baseline. All four neural configurations
have higher mean scores than the reported tree baselines. These are descriptive
results; no confidence interval or statistical-significance claim is made.
B has the highest observed mean AP while A has higher ROC-AUC. B also changes
flattened widths and model capacity, so the experiment does not isolate temporal
resolution. A remains the predefined primary configuration.

The paper reports DuETT AP/AUROC 0.564/0.872 and XGBoost 0.531/0.865. Our different
cohort, splits, preprocessing and training corrections prevent a claim of
outperforming the published method or reproducing its numbers exactly.

![Full-budget clean comparison](results/clean_comparison.png)
![Primary PR/ROC curves, individual seeds](results/clean_curves.png)

## Baseline search and extensions

Both tree variants use the existing PyHealth `XGBoostModel`, normalized
flattened values, counts or presence, and statics (2,312 columns). Missing
standardized values remain zero. The fixed control uses 200 depth-3 histogram
trees, LR 0.05, row/column subsampling 0.8, balanced training-label positive
weight and four CPU threads.

For each mode and training seed, 100 additional random candidates vary rounds
50-250, depth 2-16, LR/L1/L2 log-uniform 0.001-1, row subsampling 0.2-1, and
minimum child weight log-uniform 0.01-100. Column subsampling stays 0.8.
Validation AP chooses among the fixed control and 100 candidates: **606 fits**
total across the two modes and three seeds. Each selected model is reloaded
for evaluation. Tuning can improve validation while worsening test performance
for an individual seed; both the fixed and selected results are reported.
The paper's tree baseline instead uses forward-fill, so this is not its exact
baseline feature protocol.

D replaces the count embedding input to each value MLP with constant zero.
It preserves parameter shapes, initialization, raw-count cleanup, augmentation,
and all four SSL heads. It removes the explicit input indicator, not presence
supervision or all implicit missingness cues. Counts/presence parity against
the pre-ablation model remains separately verified in the pilot audit.

**The full-budget interpretation differs from the pilot:** removing the
indicator lowers clean AP (A 0.5763 versus D 0.5645). Count frequency versus
binary presence has a smaller observed clean difference (A versus C 0.0052 AP).
Neither difference establishes a general or significant advantage.

## Paired raw-observation removal

A/C/D receive identical retained raw observations after independent 10/30/50%
removal before binning, with corruption seeds 0/1/2 and no retraining. A removed
last measurement may reveal an earlier value. Statics, labels, bin times,
patient membership and clean training normalization stay fixed, including
patients emptied by corruption. Clean reaggregation must match exported inputs.

The 81 corrupted evaluations cover three model variants x three training seeds
x three removal rates x three corruption seeds. **Average the three corruptions
within each training seed first**, then report the mean and sample SD over the
three training seeds. Those nine combinations are not nine independent fitted
models. Within-model corruption SD is exported separately.

| Removal | A counts AP (delta) | C presence AP (delta) | D no-indicator AP (delta) |
|---|---:|---:|---:|
| 0% | 0.5763 | 0.5711 | 0.5645 |
| 10% | 0.5731 (-0.0032) | 0.5715 (+0.0004) | 0.5633 (-0.0013) |
| 30% | 0.5642 (-0.0121) | 0.5623 (-0.0088) | 0.5568 (-0.0077) |
| 50% | 0.5364 (-0.0399) | 0.5380 (-0.0331) | 0.5443 (-0.0203) |

D has lower clean AP but a smaller observed AP decrease at heavy removal,
and higher AP at 50% removal than A/C. This is an exploratory robustness
tradeoff, not a universal robustness ranking: at 50%, D's ROC-AUC remains below
A/C. AP is not strictly monotonic for every input mode.

![Missingness, training-seed variation](results/indicator_missingness.png)
![Paired changes from clean](results/missingness_deltas.png)

These input and robustness experiments differ from removing the paper's SSL
presence loss. Existing Table 2 ablations are not claimed as new. Focal loss,
structured outages and additional datasets remain unimplemented future work.

## Compatibility, provenance and historical pilot

Important departures remain: fixed-window binning, train-only binned statistics,
clipping at +/-5, independently seeded stratified membership, and duplicate-row
counting. The authors' PhysioNet loader uses final-time scaling, partition-wise
raw-row/sample-SD statistics, no clipping and timestamp-pivot averaging. The
reference model uses duplicated optimizer parameters and three-head SSL
validation; this implementation uses unique parameters and all four heads.
Compatible reference fine-tuning loads the SSL classification head and averages
integer buffers too; this implementation deliberately creates a fresh head and
retains latest-selected integer counters. Reference splits were recovered in
separate research; they are not substituted into these PR measurements.

The historical [pilot artifacts](results/pilot/README.md) retain the original
2,000-patient, 20/10-epoch, batch-32, one-seed results and fingerprints. Those
runs had trees ahead of DuETT and D ahead of A/C on clean AP. They are no longer
the headline evidence, and their hashes/checkpoints are not rewritten. Changes
in training data, normalization statistics, schedule and seed count mean the
improvement cannot be attributed to epoch count alone.

Primary training used PR commit `7e37a86054b7e85a75903e9319a0239020b765f8`.
The public runner packages its historical external orchestration portably;
[experiment_manifest.json](results/experiment_manifest.json) preserves the
actual training source/data hashes, including the historical coordinator.
No retraining is implied by documentation/packaging changes. Exact-run peak
GPU memory was not recorded; do not substitute the pilot's memory numbers.
[training_times.csv](results/training_times.csv) records stage timings with
shared SSL counted once per configuration.

## Files and verification

- `pyhealth/models/duett.py`: model and encoder; mathematics unchanged by packaging.
- `pyhealth/tasks/physionet2012_duett.py`: task, preprocessing and stratified splits.
- `pyhealth/datasets/physionet2012.py`: opt-in strict source/cache validation.
- `examples/duett_full_budget.py`: portable full experiment and recovery.
- `examples/duett_full_budget_report.py`: aggregate tables and figures.
- `examples/physionet2012_mortality_duett.py`, `my_replication.py`: single workflow.
- Training/evaluation helpers, API pages and package exports integrate the pipeline.

```bash
python -m pytest tests/core/test_duett.py tests/core/test_duett_training.py \
    tests/core/test_duett_evaluation.py tests/core/test_physionet2012_duett.py \
    tests/core/test_physionet2012_inhospital_mortality.py \
    tests/core/test_duett_full_budget.py -q
```

Committed CSV/JSON tables and PNG figures are aggregate evidence only. The
report command also generates SVG copies locally for optional vector export;
those duplicates are ignored by Git. Patient IDs, probabilities, preprocessing
arrays and checkpoints stay in local run folders.
All metrics and patient alignment were checked against saved predictions; full
histories have 5,100 SSL / 850 fine-tuning optimizer calls per run.
