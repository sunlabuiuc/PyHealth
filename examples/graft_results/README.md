# GRAFT on GBSG

Implementation and evaluation of [GRAFT: Decoupling Ranking and Calibration
for Survival Analysis](https://proceedings.mlr.press/v340/ashhad26a.html).

Contributors — UIUC CS598 Deep Learning for Healthcare:

- Shiyuan Wang (shiyuan8); GitHub: [Saran-Wang](https://github.com/Saran-Wang).
- Kyle Cruz (kcruz27); GitHub: [kcruz27](https://github.com/kcruz27).
- Dangelo Feliciano (dfeli3); GitHub: [dangelofeli](https://github.com/dangelofeli).

The experiments use the GBSG loader and survival task contributed by Aritra
Saha and Ugochukwu Njoku in [PyHealth PR #1443](https://github.com/sunlabuiuc/PyHealth/pull/1443).
The [API documentation](../../docs/api/models/pyhealth.models.graft.rst)
describes the model interface; installation is explained below.
The [ablation study](ABLATION.md) compares gate penalties and a linear-only model.
Full-precision results for all 45 fits are available in [results.json](results.json).
[Summary calculation instructions](ABLATION.md#recomputing-the-summary-statistics)
rebuild the means, sample standard deviations and paired comparisons from those rows.

## Installation

Install `lifelines>=0.30,<0.31` and `torchsort==0.1.10` separately when fitting
GRAFT. Importing the model or using feature-only scores does not require either
package. The training loss needs torchsort; KM preparation and Cox calibration
need lifelines. Missing packages raise an `ImportError` when first needed.

Torchsort has a compiled extension tied to the installed PyTorch version.
For Linux/WSL CPU development, use an isolated Python 3.12 environment and
install PyTorch and build tools first. With uv available, from the repository root:

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --torch-backend cpu torch torchvision
uv pip install hatchling editables setuptools wheel ninja
uv pip install -e . "lifelines>=0.30,<0.31"
MAX_JOBS=1 uv pip install --no-build-isolation --torch-backend cpu torchsort==0.1.10
```

A system C++ compiler is needed when no compatible wheel exists. Do not use a
wheel built for a different PyTorch version; see [torchsort's build guidance](https://github.com/teddykoker/torchsort).
The verified combination is Python 3.12.16, PyTorch 2.15.0+cpu, torchsort 0.1.10
and lifelines 0.30.3 on Ubuntu 22.04/WSL. GPU and native Windows builds have not
been verified; this tested combination is narrower than PyHealth's Python support.

## Experimental setup

The pooled Rotterdam/GBSG benchmark contains 2,232 records and seven numerical
features. An observed event is encoded as 1 and right censoring as 0; durations
remain in months.

Each seed (42, 43, 44) defines a shuffled three-fold split. The outer test fold
contains 744 records. Of the remaining 1,488 records, 1,264 are used for training
and 224 for validation. Feature normalization is fitted on training records only.

| Setting | Value |
| --- | --- |
| Residual hidden width | 32 |
| Dropout | 0.2 |
| Gaussian gate noise standard deviation | 0.5 |
| Gate penalty | 0.01 |
| Soft-rank regularization | 0.1 |
| Conditional time draws | 5 |
| Neighborhood settings | Minimum 30 neighbors, 10 observed events, 200 candidates |
| Optimizer | Adam, learning rate 0.001, weight decay 0.0001 |
| Batch size | 64 |
| Training limit | 1,000 epochs; validation-loss patience 8 |
| Calibration | Univariate Cox fit on training scores and outcomes |

The best validation-loss weights are restored before calibration. All nine
baseline fits stopped before the epoch limit. Runs used Python 3.12.16 and
PyTorch 2.15.0+cpu, with four CPU threads per fit.

## Imputation convention

For compatibility with the authors' executable, imputation linearly
interpolates survival at each censoring time. This follows
[sample_from_conditional_km, lines 178-204; S(c) at line 184](https://github.com/anonymous-785-u/GRAFT/blob/49d9d747869fd9410bf329baa57289a6497f9d60/Experiment_1.py#L178-L204).
It differs from standard right-continuous step-function Kaplan-Meier evaluation
between knots and changes the conditional masses used for imputed targets.
For example, the API documentation and hand-calculated tests distinguish the
release's S(1.5)=0.7 from step KM's 0.8 on a fixed illustrative curve.
All recorded baseline and ablation fits use the released interpolation.
A step-KM alternative would require retraining and a separately reported study.

## Evaluation

The primary metric is Harrell's C-index from lifelines, using raw GRAFT scores
where larger values mean longer survival. The example also reports PyHealth's
C-index with negative scores. The implementations differ slightly in how they
handle equal-duration observed/censored pairs.

IBS uses a censoring Kaplan-Meier estimate fitted on training records, 50 evenly
spaced times spanning test follow-up, and the original evaluator's 0.01 censoring
floor. Retained Brier values are integrated against their corresponding times.
This differs from the Antolini concordance and evaluation-set censoring estimate
used in the SurvivalMDN example.

## Results

| Implementation | C-index ↑ | IBS ↓ |
| --- | ---: | ---: |
| Published GRAFT | 0.6730 | 0.1760 |
| Original implementation, reproduced | 0.6666 | 0.1795 |
| PyHealth GRAFT, nine-fit mean | 0.6676 | 0.1795 |

The sample standard deviation across nine fits is 0.01387 for C-index and 0.00386
for IBS. The standard deviation of the three seed-level means is 0.001335 and
0.001125, respectively. These describe different sources of variation; repeated
cross-validation reuses patients, so the nine fits are not independent samples.

| Seed | Fold | C-index | IBS | Epochs run | Selected epoch |
| --- | --- | ---: | ---: | ---: | ---: |
| 42 | 1 | 0.6576 | 0.1853 | 29 | 21 |
| 42 | 2 | 0.6781 | 0.1745 | 52 | 44 |
| 42 | 3 | 0.6671 | 0.1755 | 42 | 34 |
| 43 | 1 | 0.6503 | 0.1774 | 33 | 25 |
| 43 | 2 | 0.6653 | 0.1840 | 25 | 17 |
| 43 | 3 | 0.6911 | 0.1806 | 21 | 13 |
| 44 | 1 | 0.6831 | 0.1765 | 37 | 29 |
| 44 | 2 | 0.6534 | 0.1824 | 30 | 22 |
| 44 | 3 | 0.6622 | 0.1790 | 31 | 23 |

Results are close to the original-code reproduction, but the protocols differ.
The original code scales the whole cohort before cross-validation, trains on
all 1,488 outer-training records, and stops on training loss without restoring
the best weights. The PyHealth experiment uses training-only scaling, inner
validation, seeded model/imputation randomness and a zero-hazard calibration
boundary before the first observed event. The reference reproduction also used
an older CUDA environment. This comparison does not establish exact equivalence.

Row-based outer folds can separate records with identical features and outcomes.
They match the original splitting protocol; the example's default `grouped`
protocol keeps identical records together. Source-row IDs are surrogates rather
than confirmed patient identities.

## Reproducing the experiment

Run from the repository root with lifelines and torchsort installed separately.
Convert an existing local DeepSurv HDF5 into `gbsg.csv` and
`gbsg-source.json` using `pyhealth.datasets.prepare_gbsg_csv(source, output_dir)`.
The conversion requires the optional h5py package. Pass its output directory
as `--gbsg-root`; the example does not create or download the source HDF5.
The default `grouped` protocol keeps identical full source-value records
together in approximately 80/10/10 partitions; `graft-cv` uses the three-fold
row protocol described above. Both fit normalization on training records only.

```sh
# Download-free example.
python examples/gbsg_survival_graft.py --epochs 3 --output-dir runs/graft-demo

# Nine-fit baseline. Each output directory must be new.
for seed in 42 43 44; do
  for fold in 1 2 3; do
    python examples/gbsg_survival_graft.py \
      --gbsg-root /path/to/gbsg_csv --protocol graft-cv \
      --seed "$seed" --fold "$fold" --epochs 1000 --patience 8 \
      --output-dir "runs/graft-${seed}-${fold}"
  done
done
```

Each run writes configuration, split IDs and fitted preprocessing to `run.json`,
metrics to `results.json`, and a calibrated model to `graft.pt`. Keep run outputs
outside the contribution: model checkpoints include training reference data.

The epoch counts and selected epochs in the recorded tables were extracted
from each fit's captured Trainer log, not from the example's JSON files.
See [collecting new experiment rows](ABLATION.md#collecting-new-experiment-rows)
for the exact field sources and a runnable log-extraction command.
