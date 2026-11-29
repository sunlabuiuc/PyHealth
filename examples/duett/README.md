# DuETT on PhysioNet 2012

Contributor: Orlando Xie (UIUC NetID: **ox2**).

This independently written reproduction adds the dual event/time Transformer,
masked value/presence pretraining and mortality fine-tuning to PyHealth. It
extends the existing PhysioNet 2012 loader and adds a dedicated task rather
than introducing a second loader.

Paper: [Labach et al., DuETT, ML4H 2023](https://proceedings.mlr.press/v219/labach23a.html).
Reference code audited at
[`a99282ce`](https://github.com/layer6ai-labs/DuETT/tree/a99282ce1bd6bae289905d6dfad3c40b1a9256a5).

**Scope:** a reduced-budget PhysioNet reproduction and new input/robustness
experiments. These results do not establish convergence or reproduce the
paper's numerical results. The full-sized reference architecture is used for
the 32-bin runs: D=24, two dual layers, two heads, head dimension 12 and FFN=512.
Data loading, task processing, training and evaluation run on synthetic data
without downloading patient records.

## Installation and offline smoke run

Run commands from the PyHealth checkout root. Python 3.12/3.13 and the project's
supported PyTorch environment are required. The tested GPU environment was
Windows, Python 3.13, torch 2.10.0+cu128 and an RTX 5070 Ti. CPU operation is
supported; use a CUDA build compatible with your GPU for real-data training.

```bash
pip install -e ".[xgboost,lint]"
# Optional plotting dependency:
pip install matplotlib

python examples/my_replication.py --synthetic --tiny --device cpu \
    --output-dir .artifacts/duett/pr-smoke

# Also exercises both tree baselines and all nine corruption conditions:
python examples/duett_evaluate.py --synthetic --device cpu \
    --output-dir .artifacts/duett/pr-eval-smoke
```

Choose fresh output directories for repeated workflows. Training can resume
complete epochs with `--resume` when the originally planned configuration,
data, source hashes, architecture and Torch version still match. Existing
experiment files retain their original provenance; edits to source files,
including formatting, can make strict resume checks reject an old run.

## Prepare the real data

The [PhysioNet 2012 challenge data](https://physionet.org/content/challenge-2012/1.0.0/)
are open access. The following commands use the existing loader, validate all
three source sets, export fixed patient partitions and fit normalization on
the selected training patients only. A shared cache avoids repeated ingestion.

```bash
python examples/physionet2012_duett_preprocessing.py \
    --root ../data/physionet2012 --download --bins 32 \
    --output-dir .artifacts/duett/real32
python examples/physionet2012_duett_preprocessing.py \
    --root ../data/physionet2012 --bins 16 \
    --splits .artifacts/duett/real32/splits.json \
    --output-dir .artifacts/duett/real16
```

Under the documented cleanup policy, 11,988 of 12,000 records are eligible;
12 have no valid dynamic observations. The exported experiment uses 2,000
training patients and the full 1,799-patient validation and test partitions.
The remaining 6,390 training-pool patients are recorded as unused. The schema
has 36 dynamic variables, including MechVent, and eight static features, with
Weight treated as static. Counts retain duplicate raw measurement rows.

## Train and evaluate

```bash
# A: 32 bins/counts; B: 16 bins/counts; C: 32 bins/presence
python examples/duett_reproduction.py --device cuda

# D: 32 bins with no explicit count/presence input
python examples/physionet2012_mortality_duett.py \
    --preprocessed-dir .artifacts/duett/real32 --count-mode none \
    --ssl-epochs 20 --finetune-epochs 10 --batch-size 32 \
    --seed 2020 --top-k 5 --device cuda \
    --output-dir .artifacts/duett/indicator-ablation/D

# Clean A/B/C, two XGBoost baselines, and paired A/C missingness
python examples/duett_evaluate.py --device cuda

# D on the same saved raw-corruption exports, with cached A/C references
python examples/duett_indicator_ablation.py --device cuda --plot \
    --evaluation-dir .artifacts/duett/evaluation \
    --output-dir .artifacts/duett/indicator-ablation/report

python examples/duett_reproduction_plot.py
python examples/duett_evaluation_plot.py
```

For a fresh A/B/C/D matrix, `duett_reproduction.py --include-none` also trains
D; pass its D directory through `--none-run-dir` to the comparison script.
The general evaluator checks model-source hashes against training. After
editing model code, use matching source for old runs or train a fresh matrix;
the indicator report deliberately reuses saved historical A/C predictions.

All neural runs use seed 2020, batch 32, 20 SSL and 10 fine-tuning epochs.
AdamW LR/weight decay are 3e-4/0.1 for SSL and 1e-4/1e-5 for fine-tuning,
with gradient norm clipping at 1. Linear warmup uses 126/63 updates, followed
by inverse-square-root decay. SSL transfers the lowest-validation-loss encoder;
fine-tuning averages the five highest-validation-AP checkpoints. Test outcomes
do not select checkpoints. The released reference uses batch 512, 300/50
epochs, fixed 2,000/1,000 warmups and three supervised seeds.

XGBoost uses normalized flattened values, counts or presence, then statics
(2,312 columns), with standardized zero imputation. Both variants use 200
depth-3 histogram trees, LR 0.05, row/column subsampling 0.8, seed 2020,
four CPU threads and balanced training-label weights. There is no search or
early stopping. The paper instead forward-fills values and selects among 100
random hyperparameter trials by validation PR-AUC.

## Measured results

AP means `sklearn.average_precision_score`, computed over the full cohort;
it is not trapezoidal PR integration. Curves and tables below are actual
held-out measurements, not expected or synthetic results.

| Model | Bins | Observation input | Test AP | Test ROC-AUC |
|---|---:|---|---:|---:|
| DuETT A | 32 | Counts | 0.3745 | 0.7669 |
| DuETT B | 16 | Counts | 0.4143 | 0.7954 |
| DuETT C | 32 | Presence | 0.3710 | 0.7688 |
| DuETT D | 32 | No explicit indicator | 0.4065 | 0.7860 |
| XGBoost | 32 | Counts | 0.4998 | 0.8512 |
| XGBoost | 32 | Presence | 0.4876 | 0.8483 |

In this reduced-budget run, both tree baselines have higher AP/AUROC than all
neural configurations. B has higher observed neural scores, but changing bin
count also changes flattened token widths and model capacity. All runs selected
the last SSL epoch, and fine-tuning validation AP was still increasing, so
these results do not establish convergence or a general ordering of methods.

The paper reports PhysioNet DuETT AP/AUROC 0.564/0.872 and XGBoost 0.531/0.865.
Those are published means across three training seeds; our one-seed results,
different preprocessing/splits and reduced budgets are not directly comparable.

![Clean held-out curves](results/clean_curves.png)

## Extensions and missingness

A/C compare frequency counts with binary presence. D completes the comparison
by feeding constant zero instead of a count embedding into each value MLP.
Raw counts still handle missing-value cleanup, all four SSL targets and the
existing augmentation. Shapes and parameter initialization remain shared.
Counts/presence forward outputs were checked against the pre-ablation model
and matched exactly in eight train/eval and SSL/fine-tuning combinations.
D removes the explicit indicator from the input, not presence supervision
or all implicit missingness information in zero-filled values.

At each nonzero removal rate, valid raw dynamic observations are dropped
independently before aggregation, using corruption seeds 0/1/2. The exact same
retained inputs are passed to A/C/D. A removed last measurement can reveal an
earlier value in the bin. Normalization is not refitted; statics, labels, bin
times and patient membership remain unchanged, including emptied patients.
There is no retraining for corruption conditions.

Test AP, with the change from the uncorrupted (0%) condition in parentheses:

| Raw removal | A counts AP | C presence AP | D no-indicator AP |
|---|---:|---:|---:|
| 0% | 0.3745 | 0.3710 | 0.4065 |
| 10% | 0.3761 (+0.0016) | 0.3762 (+0.0053) | 0.4066 (+0.0001) |
| 30% | 0.3876 (+0.0131) | 0.3797 (+0.0087) | 0.4067 (+0.0002) |
| 50% | 0.3767 (+0.0022) | 0.3725 (+0.0015) | 0.3943 (-0.0122) |

Test ROC-AUC, with the change from the uncorrupted (0%) condition in
parentheses:

| Raw removal | A counts ROC-AUC | C presence ROC-AUC | D no-indicator ROC-AUC |
|---|---:|---:|---:|
| 0% | 0.7669 | 0.7688 | 0.7860 |
| 10% | 0.7664 (-0.0005) | 0.7687 (-0.0002) | 0.7842 (-0.0018) |
| 30% | 0.7657 (-0.0012) | 0.7682 (-0.0007) | 0.7818 (-0.0042) |
| 50% | 0.7650 (-0.0019) | 0.7673 (-0.0015) | 0.7798 (-0.0062) |

ROC-AUC declines slightly and monotonically with removal for all three inputs;
D shows the largest decrease. AP changes are within about one corruption-seed
SD except A and C at 30% (increases) and D at 50% (decrease). With three
corruption seeds and one training seed, these are descriptive, not tests of
significance.

Nonzero entries are means across the three **corruption seeds**; changes are
computed from unrounded means in
[missingness_summary.json](results/missingness_summary.json). Clean results
are evaluated once. Error bars in the figure are sample SD across corruptions,
not training variability or confidence intervals. D's higher scores are
exploratory single-training-seed observations. AP need not decline monotonically
under these perturbations; no settings were retuned using the test results.

![Observation indicator and missingness](results/indicator_missingness.png)

These are project extensions/sensitivity experiments. The paper's Table 2
already includes attention-direction, SSL-loss/masking, aggregation,
embedding-injection and static-fusion ablations; those are not claimed as new.
Focal loss, structured outages and additional datasets are not implemented.

## Preprocessing departures and compatibility

- Fixed 48-hour bins replace the released loader's per-patient final-time scaling.
- Training-only population statistics over observed last-value bins replace
  partition-specific statistics in the released loader.
- Values/statics are clipped to normalized +/-5; paper text describes three
  median absolute deviations, while the released loader has no clipping.
- Explicit stratified split membership replaces unrecovered torchtime IDs.
- Duplicate source rows each contribute to counts; the released representation
  counts a variable at most once per timestamp.
- The native PyTorch implementation follows the released hidden-layer embedding
  and pinned x-transformers 1.5.3 ScaleNorm behavior. Paper prose differs on
  embedding depth. Validation consistently includes all four SSL loss heads.

The existing dataset's default loading API remains available. Strict validation
is opt-in. No base class, Trainer, or shared metric implementation is changed.

## Files and verification

- `pyhealth/datasets/physionet2012.py`: strict source validation/cache manifests.
- `pyhealth/tasks/physionet2012_duett.py`: task, preprocessing and splits.
- `pyhealth/models/duett.py`: encoder, dual attention and SSL/classification heads.
- `examples/physionet2012_duett_preprocessing.py`: source-to-array preparation.
- `examples/physionet2012_mortality_duett.py`, `my_replication.py`: full pipeline.
- `examples/duett_training.py`, `duett_reproduction.py`: recovery and matrix runs.
- `examples/duett_evaluation.py`, `duett_evaluate.py`: metrics, trees, corruption.
- `examples/duett_indicator_ablation.py`: A/C/D matched comparison.
- `tests/core/test_duett*.py`, `test_physionet2012_duett.py`: offline fixtures.
- Model/task/dataset RST pages and package exports integrate the contribution.

```bash
python -m pytest tests/core/test_duett.py tests/core/test_duett_training.py \
    tests/core/test_duett_evaluation.py tests/core/test_physionet2012_duett.py \
    tests/core/test_physionet2012_inhospital_mortality.py -q
```

The implementation audit passed 98 tests. New test calls took less than one
second; the existing upstream mortality fixture has a slower class setup.
Unit tests use tiny synthetic data and never download patient records.
The numerical audit checked epoch/update counts, LR schedules, validation-only
ranking, exact averaged weights, global metrics and every D corruption replay.

The committed [clean metrics](results/clean_metrics.csv),
[condition metrics](results/condition_metrics.csv),
[summaries](results/missingness_summary.json) and
[experiment manifest](results/experiment_manifest.json) contain aggregate
results only. Raw records, patient IDs/predictions, fitted patient-specific
exports, caches and checkpoints remain local under ignored `.artifacts/`.
Original runs were on an uncommitted tree based on `5213360`; source hashes
in the manifest retain that historical provenance.
