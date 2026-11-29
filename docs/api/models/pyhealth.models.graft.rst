pyhealth.models.GRAFT
========================================

Overview
--------

GRAFT implements `GRAFT: Decoupling Ranking and Calibration for Survival
Analysis <https://proceedings.mlr.press/v340/ashhad26a.html>`_ (Ashhad,
Hoehndorf and Henao, MLHC 2026). Gaussian stochastic gates select numerical
features; a linear AFT component and a nonlinear residual produce a ranking
score. Local Kaplan-Meier conditional imputation handles right-censored
training labels. A separate univariate Cox fit calibrates survival curves
after neural training.

Larger raw ``score`` means longer survival. ``risk_score`` is its negative,
so larger means an earlier event. Neither raw output is an absolute event
time or a calibrated event probability.

Contributors and reused components
----------------------------------------

UIUC CS598 Deep Learning for Healthcare:

* Shiyuan Wang (NetID: shiyuan8; GitHub: `Saran-Wang <https://github.com/Saran-Wang>`_).
* Kyle Cruz (NetID: kcruz27; GitHub: `kcruz27 <https://github.com/kcruz27>`_).
* Dangelo Feliciano (NetID: dfeli3; GitHub: `dangelofeli <https://github.com/dangelofeli>`_).

The example reuses the existing GBSG dataset/task from `PyHealth PR #1443
<https://github.com/sunlabuiuc/PyHealth/pull/1443>`_, contributed by Aritra
Saha and Ugochukwu Njoku.
The adapted original GRAFT code retains its MIT copyright/permission notice.

Optional installation
---------------------

Install ``lifelines>=0.30,<0.31`` and ``torchsort==0.1.10`` separately
when fitting GRAFT. Importing GRAFT or using feature-only scores does not
require either optional dependency. Training loss needs torchsort; KM
preparation and Cox calibration need lifelines.

Torchsort has a compiled extension tied to the installed PyTorch version.
For Linux/WSL CPU development, use an isolated Python 3.12 environment and
install PyTorch/build tools before building torchsort. With ``uv`` available,
from the cloned repository root:

.. code-block:: bash

   uv venv --python 3.12 .venv
   source .venv/bin/activate
   uv pip install --torch-backend cpu torch torchvision
   uv pip install hatchling editables setuptools wheel ninja
   uv pip install -e . "lifelines>=0.30,<0.31"
   MAX_JOBS=1 uv pip install --no-build-isolation --torch-backend cpu torchsort==0.1.10

A system C++ compiler (for example g++) is required when no compatible wheel
exists. Do not install a wheel built for a different PyTorch version. See
`torchsort's build guidance <https://github.com/teddykoker/torchsort>`_. The
verified development combination is Python 3.12.16, PyTorch 2.15.0+cpu,
torchsort 0.1.10 and lifelines 0.30.3 on Ubuntu 22.04/WSL. GPU and native
Windows compilation have not been verified. The project's general Python
requirement is broader than this tested GRAFT combination.

Input/output contract
---------------------

Create or reuse a :class:`~pyhealth.datasets.SampleDataset` containing:

* ``features``: dense finite numerical vector, producing tensors [B,D].
* ``duration``: positive event/follow-up time, [B,1] or [B].
* ``event``: 1 for an observed event, 0 for right censoring, [B,1] or [B].
* ``patient_id``: a stable, unique record identifier.

Only one event type per record is supported. Feature preprocessing must be
fitted on training patients only. GBSG uses source-row surrogate IDs; these
are not confirmed real patient identifiers. The keys can be renamed with
constructor options.

.. code-block:: python

   input_schema = {"features": "tensor"}
   output_schema = {"duration": "tensor", "event": "tensor"}

``forward`` always returns ``score``, ``risk_score`` and ``logit`` shaped
[B,1]. With duration/event/IDs it also returns scalar ``loss``,
``ranking_loss`` and ``sparsity_loss``, plus ``duration`` and ``event``.
Labeled ranking batches need at least two records; feature-only inference
supports one. Constant imputed-target arrays contribute zero ranking loss.
Other ties use the reference double-argsort convention.

Training and prediction
-----------------------

Once train/validation/test subsets and their preprocessing are fixed:

.. code-block:: python

   import torch
   from pyhealth.datasets import get_dataloader
   from pyhealth.models import GRAFT
   from pyhealth.trainer import Trainer

   torch.manual_seed(42)
   model = GRAFT(train_dataset, reg_weight=0.01, seed=42)
   model.prepare_training_data(train_dataset)
   # Use a size that avoids a final singleton ranking batch.
   train_loader = get_dataloader(train_dataset, batch_size=64, shuffle=True)
   valid_loader = get_dataloader(
       valid_dataset, batch_size=len(valid_dataset), shuffle=False
   )
   trainer = Trainer(model, device="cpu", enable_logging=False)
   trainer.train(
       train_loader, valid_loader, epochs=1000, patience=8,
       monitor="loss", monitor_criterion="min",
   )
   # Best neural weights have now been restored.
   model.fit_calibration(train_dataset)
   scores = model.predict_score(features)
   curves = model.predict_survival(features, torch.tensor([0., 12., 24.]))

``prepare_training_data`` sees only the supplied training subset and excludes
each query's own record from its local neighborhood. Validation queries use
training neighbors/outcomes only, with deterministic per-ID imputation draws.
Training draws advance a model-local RNG saved in checkpoints. If conditional
KM mass is unavailable, the released fallback is 1.1 times censoring time;
the example reports its frequency. At least one observed training event is
required.

Imputation retains the released sampler's linear interpolation of survival
at the censoring time, S(c). This is a compatibility convention, not standard
right-continuous step-function KM evaluation. See
`sample_from_conditional_km, lines 178-204 (S(c) at line 184)
<https://github.com/anonymous-785-u/GRAFT/blob/49d9d747869fd9410bf329baa57289a6497f9d60/Experiment_1.py#L178-L204>`_.
For knots (1, 2, 4, 8) with survival (.8, .6, .3, 0), censoring at 1.5
uses S(c)=.7 and conditional masses (1/7, 3/7, 3/7) at (2, 4, 8).
Step-KM evaluation would use S(c)=.8 and masses (.25, .375, .375).
The difference affects imputed training targets. The recorded experiments use
the release convention; changing it requires retraining and new result tables.

``mode=None`` intentionally disables classification metrics. The standard
``Trainer.train`` and ``Trainer.evaluate`` paths support this model's loss.
Generic ``Trainer.inference`` expects classification-style ``y_prob`` and
``y_true`` and is not supported; collect the named survival outputs instead,
as the runnable example does. Validation ranking loss depends on batch
composition, so use one fixed validation batch for consistent selection.

Calibration must use the prepared training records and be repeated whenever
weights change. New preparation or a labeled training forward invalidates
prior calibration. Prediction helpers restore the caller's train/eval mode.
Survival output is [B,T], bounded and nonincreasing. Baseline hazard is
linearly interpolated, held constant after its last knot, and zero before
the first observed event so S(0)=1. The last boundary is an explicit change
from the released extrapolation convention.

State and feature inspection
----------------------------

``get_feature_importance`` returns deterministic gate values and Gaussian
activation probabilities [D]. Gate value zero means fully off; counting
values above 0.5 is a descriptive threshold, not a hard-zero count.

The state dictionary preserves weights, reference features/outcomes/IDs,
calibration and imputation RNG state. Reconstruct with the same architecture
and hyperparameters before loading. Variable-size fitted buffers are restored
by the model's loading hook; ``torch.load(..., weights_only=True)`` is tested.
Training reference records are part of the checkpoint: keep checkpoints
local and exclude them from published source files.

Example, results and ablation
----------------------------------------

From the repository root, use a fresh output directory:

.. code-block:: bash

   # Offline example: no data download.
   python examples/gbsg_survival_graft.py --epochs 3 --output-dir /tmp/graft-demo

   # Offline paired ablation: five arms for one seed/split.
   python examples/gbsg_survival_graft.py --ablation --epochs 3 \
       --output-dir /tmp/graft-ablation-demo

   # Real data: existing GBSGDataset and SurvivalTimeToEventGBSG task.
   python examples/gbsg_survival_graft.py --gbsg-root /data/gbsg_csv \
       --protocol graft-cv --seed 42 --fold 1 --epochs 1000 --patience 8 \
       --output-dir /tmp/graft-real

Convert an existing local DeepSurv HDF5 file into ``gbsg.csv`` and
``gbsg-source.json`` using :func:`~pyhealth.datasets.prepare_gbsg_csv`.
Pass the output directory as ``--gbsg-root``. The conversion requires
the optional ``h5py`` package; it does not create or download the source HDF5.
The example does not download or redistribute source patient data.

Default grouped partitions keep identical full source-value records together
in approximately 80/10/10 parts. ``graft-cv`` matches the original outer
three-fold row partitions, then reserves 15% of each outer training pool for
validation. All normalization is fitted on the actual inner training subset.

Run metadata, metrics and a calibrated checkpoint are saved per setting.
The primary C-index uses lifelines with the longer-survival score direction;
a separately named PyHealth C-index uses strict-duration pairs. IBS fits the
censoring KM on training records, uses 50 evaluation-range times and the
released 0.01 censoring floor. This differs from Antolini concordance and the
evaluation-KM IBS protocol used in the SurvivalMDN example.

The recorded nine-fit baseline averages C-index 0.6676 and IBS 0.1795.
The 45-fit study varies gate penalties 0, 0.001, 0.01 and 0.1 and compares
linear-only versus full GRAFT. Strong penalty 0.1 zeroes six gates but lowers
mean C-index to 0.6486; linear-only gives 0.6596. Full setup, paired differences
and limitations are in ``examples/graft_results/README.md`` and
``examples/graft_results/ABLATION.md``. Overlapping CV patients do not provide
independent replications, and test scores must not select hyperparameters.
Linear-only uses the same numeric seeds but different initialization RNG
consumption. These are documented comparisons, not exact paper reproduction.

Tests
-----

The core tests use synthetic records. Dependency-free tests substitute only
the optional KM/Cox fitters and differentiable-rank function; they exercise
GRAFT's own imputation, loss, gradients, calibration, prediction and checkpoint
code. These substitutes do not validate third-party numerical algorithms.
Separate integration tests check real lifelines and torchsort when installed,
and skip explicitly otherwise.

With pytest and pytest-cov installed, coverage can be checked without either
optional fitting package, from the repository root:

.. code-block:: bash

   python -m pytest tests/core/test_graft.py --cov=pyhealth --cov-report=
   python -m coverage report --include='*/models/graft.py' --fail-under=80

API
---

.. autoclass:: pyhealth.models.GRAFT
   :members: prepare_training_data, forward, forward_from_embedding,
             ranking_loss, fit_calibration, predict_score, predict_risk,
             predict_survival, get_feature_importance
   :show-inheritance:
