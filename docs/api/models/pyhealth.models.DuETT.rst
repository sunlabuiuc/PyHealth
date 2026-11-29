pyhealth.models.DuETT
=====================

DuETT: Dual Event Time Transformer for Electronic Health Records
(`Labach et al., ML4H 2023
<https://proceedings.mlr.press/v219/labach23a.html>`_).
Author: Orlando Xie (UIUC NetID ``ox2``).

This independently written PyTorch implementation was checked against the paper
and reference revision ``a99282ce1bd6bae289905d6dfad3c40b1a9256a5``. It provides
the event/time encoder, masked value/presence pretraining, and binary mortality
fine-tuning using the existing PyHealth BaseModel, label processors and Trainer.

Input contract
--------------

Use :class:`~pyhealth.tasks.PhysioNet2012DuETTMortality` and fit
:class:`~pyhealth.tasks.DuETTPreprocessor` on the selected training patients.
Each batch contains normalized finite ``values`` of shape ``(B,T,E)``, raw
nonnegative integer-valued ``counts`` of the same shape, ``bin_times`` in days
of shape ``(B,T)``, ``static`` of shape ``(B,S)``, and binary ``mortality`` of
shape ``(B,1)``. Values/counts/time/static field names are fixed; patient IDs and
other extra batch fields are ignored as predictors.

The encoder supports ``count_mode='counts'`` (default), ``'presence'`` (binary
observation indicator), and ``'none'`` (no explicit observation indicator).
All three modes preserve the caller's raw counts. Missing cells are zeroed
internally using counts, so
an arbitrary fill value in a missing cell cannot affect the representation.
Measured zero values remain observed. Shape, count, finite-value and mask
validation rejects incompatible inputs.

Architecture
------------

The default configuration uses two DuETT layers, two attention heads, cell
embedding width 24, and feed-forward width 512. Value/count pairs use separate
2-to-64-to-24 MLPs for each event. Appendix A describes a single linear input
embedding, while the released code defaults to one hidden layer with ReLU and
batch normalization; this implementation follows the released code. Counts 0
through 14 have separate learned
scalar embeddings; counts at least 15 share bucket 15. Static features use an
S-to-128-to-24 MLP and are concatenated as an extra event in each time bin.
A learned representation token adds an extra time row for every event,
including the static column. The resulting tensor is ``(B,T+1,E+1,D)``.

Each layer performs these operations:

1. Flatten the time/embedding axes into event tokens
   ``(B,E+1,(T+1)*D)``. Add learned event embeddings and apply event attention
   followed by a feed-forward network.
2. Restore the axes, then flatten event/embedding axes into time tokens
   ``(B,T+1,(E+1)*D)``. Add continuous time embeddings and apply time attention
   and a feed-forward network. Restore the four-axis tensor.

Event/time embeddings are reinjected in every layer. Time embeddings use a
1-to-floor(sqrt((E+1)*D))-to-(E+1)*D MLP with tanh and batch normalization; the
representation row has its own learned position vector. Transformer sublayers
use scalar ScaleNorm before attention/feed-forward residual blocks, with GELU
feed-forward activations. The authors pin ``x-transformers==1.5.3``: its bare
``Encoder`` has no final output norm. Our sublayers therefore return the
residual stream directly after the feed-forward residual addition. ScaleNorm
computes ``x / max(L2_norm(x), 1e-5) * gain``, with a learned scalar gain
initialized to ``token_width**-0.5``, matching that pinned version.

Attention projection widths are independent of the flattened token widths:
each head defaults to ``D / num_heads`` dimensions (12 with reference defaults).
At T=32, E=36, D=24, event/time token widths are 792/888, while combined Q, K
or V width remains 24. Native PyTorch scaled-dot-product attention is used.

Masked pretraining
------------------

Instantiate ``DuETT(training_dataset, pretrain=True)``. Mortality labels are
ignored by SSL; the training dataset supplies schema/label metadata only.
Each patient gets one random masked time bin and one random masked event type
by default. Multiple distinct masked times can be requested with
``mask_time_bins``. Time masks include the static cell; event masks include that
event's representation-token cell. All selected cells use the learned MASK
embedding. Values/counts are cleared before their embedding MLPs so masked
targets cannot influence the rest of a batch through batch-normalization
statistics. MASK cells differ from ordinary missing inputs.

The reference's additional feature dropout is enabled with probability 0.5
by default. It removes a feature across time only if that feature was observed
in a selected target time bin. This corruption does not alter the targets.

Four linear heads reconstruct time-slice values, time-slice presence,
event-type values, and event-type presence. Time heads receive flattened time
representations of width ``(E+1)*D``. Event heads receive flattened event
representations of width ``(T+1)*D``, including the representation row.

Each value loss zeroes residuals at unobserved targets and divides by the
number of all cells in its selected slices, including absent cells. This
matches the audited reference reduction; it is different from dividing by the
observed count. Presence BCE includes both observed and absent selected cells.
Time/event losses are added, so their intersection contributes to both tasks:

.. math::

   L = L_{time,value} + L_{event,value}
       + 0.2(L_{time,presence} + L_{event,presence}).

The same four terms are used for training and validation. This fixes the
reference code's omission of event-presence loss in validation. Empty observed
targets have zero value loss and finite presence losses. Caller-owned tensors
are never modified. Targets are detached from the encoder computation.

Forward returns ``loss``, all four component losses, reconstructed arrays
and presence logits of shape ``(B,T,E)``, and the selected boolean time/event
masks. The PyHealth Trainer evaluates this mode by loss only. An explicit
same-device ``torch.Generator`` controls masks/feature dropout without changing
global RNG state. The example resets the validation generator each epoch to
compare checkpoints with the same corruption task.

Fine-tuning
-----------

Create a new supervised model and transfer the selected SSL encoder:

.. code-block:: python

   ssl = DuETT(training_dataset, pretrain=True)  # train and select by val loss
   model = DuETT(training_dataset, dropout=0.5, supervised_time_dropout=0.5)
   model.encoder.load_state_dict(ssl.encoder.state_dict(), strict=True)

Use matching bin counts, feature order, count mode, and encoder sizes. The
classifier is newly initialized. It flattens the representation row and applies
an MLP of width 64 to predict one mortality logit. ``forward`` returns ``logit``,
``y_prob`` and ``representation``, plus ``loss`` and ``y_true`` when labels are
given. Label-free supervised inference and batch size one are supported.

By default BCE/activation comes from the dataset's binary label processor.
Passing a training-only ``positive_fraction=p`` instead uses the reference's
per-example weights ``1/(2*p)`` for positives and ``1/(2*(1-p))`` for negatives.
These weights must not be combined with label-processor positive weighting.
Supervised time masking runs only in training, and evaluation disables
Transformer dropout. Batch normalization uses its running statistics for a
singleton training batch; this is an explicit compatibility adjustment to the
reference so small batches do not fail.

Executable workflow and limits
------------------------------

.. code-block:: bash

   python examples/physionet2012_mortality_duett.py --synthetic --tiny \
       --device cpu --output-dir .artifacts/duett/model-smoke

   python examples/physionet2012_mortality_duett.py \
       --preprocessed-dir .artifacts/duett/real32 --device cuda \
       --ssl-epochs 20 --finetune-epochs 10 --batch-size 32 \
       --ssl-warmup-steps 126 --finetune-warmup-steps 63 \
       --output-dir .artifacts/duett/runA

``examples/my_replication.py`` is a thin entry point to the same workflow.
``examples/duett_reproduction.py --device cuda`` runs the agreed A/B/C matrix:
32 bins/counts, 16 bins/counts, and 32 bins/presence. It requires real32/real16
exports with identical split manifests and labels, checks source archive
hashes, and uses 2,000 training patients, 20 SSL and 10 fine-tuning epochs,
batch size 32, seed 2020 and top-five averaging. Per-run logs, metadata,
checkpoints and predictions are saved below ``.artifacts/duett/reproduction``;
``metrics.json``/``metrics.csv`` collect completed runs. The matrix does not
run XGBoost or the additional raw-observation-missingness experiment.
Afterward, ``python examples/duett_reproduction_plot.py`` exports PNG/SVG
training and validation curves from saved histories (requires matplotlib).
``--root`` and optional ``--download`` run source loading/task/preprocessing
first. ``--preprocessed-dir`` reuses saved clean artifacts. The example checks
patient separation and reuses training-fitted processors for held-out data.

AdamW uses learning rate/weight decay 3e-4/0.1 for SSL and 1e-4/1e-5 for
fine-tuning, with gradient norm clipping at 1. One epoch per stage is the default
smoke budget. The default batch size is 32, a deliberate departure from the
reference's 512. This changes both batch-normalization statistics and optimizer
updates per epoch, and is recorded in results and checkpoints. With 2,000
training patients, batch size 32 gives 63 updates per epoch: the 20/10-epoch
budget gives 1,260 SSL and 630 fine-tuning updates.

The optimizer receives each parameter once (``model.parameters()``), as in
standard AdamW and the paper's description. The released reference instead
passes ``[p for l in self.modules() for p in l.parameters()]``. Because
``parameters()`` is recursive, every parameter appears once for each module
that contains it; PyTorch only warns about the duplicates, and AdamW then
applies the update and decoupled weight decay once per occurrence. Each
reference parameter therefore receives a multiple of the stated learning rate
and weight decay equal to its module nesting depth (roughly 2x to 8x,
depending on the x-transformers internals). This implementation does not
reproduce that behavior, so the reference's effective learning rates were
likely higher and nonuniform across modules.

Each stage uses linear warmup followed by inverse-square-root decay. At
zero-based optimizer update k, the LR multiplier is ``k / W`` before warmup W,
then ``sqrt(W / k)`` starting at k=W. The first update uses LR zero, and update
W uses the base LR, matching the reference's batch-start callback. The default
warmup is ceil(10% of each stage's planned updates), capped at one less than
the total; a one-update smoke stage uses constant LR. This is an explicit
budget-scaled choice rather than the reference's fixed 2,000 SSL / 1,000
fine-tuning warmup steps. The command above passes 126/63 explicitly.

``--ssl-warmup-steps`` and ``--finetune-warmup-steps`` set separate stage
budgets. ``--warmup-steps`` remains a common override; stage overrides take
precedence. An explicit 0 disables scheduling for that stage (or both stages
with the common flag). Epoch histories record actual first/last applied LRs.

SSL selects minimum validation four-head loss and transfers that encoder.
Fine-tuning retains the five checkpoints with highest validation average
precision (``--top-k`` changes this number) and uniformly averages their
weights and floating batch-normalization statistics before evaluation. Integer
batch counters come from the latest selected epoch. This follows the released
reference's weight averaging rather than ensembling predictions; fewer than
five completed epochs use all available checkpoints. Ties prefer earlier
epochs. The averaged model's validation metrics are diagnostic and do not
select a different model. Test results are computed only after selection;
PR-AUC explicitly means ``sklearn.average_precision_score``. Results record
epochs, selected checkpoints, dataset sizes and peak PyTorch-allocated GPU
memory. ``training_seconds`` measures training batches only, while
``validation_seconds`` sums per-epoch validation. ``workflow_seconds`` also
includes model initialization, checkpoint writes and final weight averaging,
excluding source loading and final test evaluation. Stage times accumulate
across resumed invocations; workflow time measures the current invocation.
These loop-version-2 timing fields differ from the earlier pilot's single
workflow timing. Batch size,
warmup policy/steps, steps per epoch and planned/completed optimizer updates
are recorded per stage, along with updates at the selected checkpoint.
Synthetic/tiny
results are smoke measurements.

Checkpoints save model/configuration, preprocessing, epoch, optimizer/scheduler,
Python/NumPy/Torch/CUDA RNG, masking-generator state and loader epoch/generator
state. ``--resume`` restores the last complete epoch; an interrupted partial
epoch repeats from that boundary. Each fresh stage starts its seeded training
shuffle at epoch one. The resume contract requires unchanged data/source hashes,
configuration, architecture, device and Torch version, including the originally
planned total epochs. Recovery checkpoints are atomically replaced and retained
validation checkpoints are removed only after the updated recovery checkpoint
is published. ``ssl_last.pt``/``finetune_last.pt`` are recovery files;
``ssl_best.pt`` is the transferred encoder, and ``finetune_averaged.pt`` is an
inference-only checkpoint without optimizer state. Existing stage checkpoints
require ``--resume`` or a fresh output directory. Bitwise recovery is tested on
CPU; CUDA backend nondeterminism can still affect repeated executions.

``examples/duett_training.py`` implements the shared loop using native PyTorch
attention and normalization components rather than the historical
x-transformers environment.
The task API page lists the fixed-window, train-only normalization, explicit
split, clipping and duplicate-count preprocessing departures. Full-budget
experiments, ablations and any paper-level performance claims require separate
real-data runs.

The corrected architecture is identified as ``duett-reference-1.5.3-v1`` in
results/checkpoints. Earlier unversioned pilots used a different ScaleNorm
initialization and extra output norms. Their metrics are preserved as historical
engineering runs; retrain with the corrected model rather than reuse those
checkpoints. The pinned source inspected for normalization is the official
`x-transformers 1.5.3 source distribution
<https://files.pythonhosted.org/packages/52/79/3088080df921f7d8e456a2f45ada30a6b64739f9541b5b24b010c31043f1/x-transformers-1.5.3.tar.gz>`_
(SHA256 ``2da860b5d46e4a0abeadfd4d32022a6a1bb843fc382b7ecf72d284d524c86cfc``).

On Windows, use a short shared ``--cache-dir`` such as ``.artifacts/duett/cache``.
Dask shuffle scratch paths below a deeply nested cache can exceed Windows path
limits. Output and cache directories are independent; a long output path does
not by itself deepen Dask's shared cache paths. This example does not change
machine-wide long-path settings.

Metrics and held-out evaluation
-------------------------------

After the A/B/C training matrix completes, run:

.. code-block:: bash

   python examples/duett_evaluate.py --device cuda
   python examples/duett_evaluation_plot.py

The evaluation command requires the optional ``xgboost`` package. It reads
``.artifacts/duett/reproduction/{A,B,C}/finetune_averaged.pt`` and the existing
``real32``/``real16`` preprocessing exports. ``--runs-dir``, ``--real32``,
``--real16``, ``--root`` and ``--cache-dir`` override those locations. Choose a
fresh ``--output-dir`` when repeating evaluation; existing artifacts are
preserved. The default output is ``.artifacts/duett/evaluation``.

``examples/duett_evaluation.py`` computes average precision and ROC-AUC over
all held-out predictions, rather than averaging batch metrics. Its PR-AUC is
explicitly ``sklearn.average_precision_score``, not trapezoidal PR integration.
Evaluation disables dropout, validates labels/probabilities and exports patient
IDs, labels, probabilities and PR/ROC curve coordinates. Both binary classes
must be present for the reported ROC-AUC. Clean re-evaluation must reproduce
the previously saved checkpoint metrics (within 1e-6), and data/model source
hashes, checkpoint configuration and preprocessing must match the training
artifacts. The same patient membership/labels and ordered feature schema are
required across A/B/C.

Two existing PyHealth ``XGBoostModel`` baselines use 32-bin flattened values,
then raw counts or binary presence, then static descriptors (2,312 features).
Missing normalized values and static descriptors remain zero, their
standardized training mean; the count/presence block distinguishes dynamic
missingness. Constant bin times are omitted. There is no additional imputation
fit. The fixed recipe is 200 boosting rounds, depth 3, LR 0.05, row/column
subsampling 0.8, histogram trees, training-label-derived balanced class weights,
CPU with four threads and seed 2020. There is no parameter search or early
stopping. Validation AP/AUROC are diagnostic; validation logloss is logged by
XGBoost during fitting. Baseline checkpoints include the fitted trees, feature
ordering, preprocessing, recipe and validation scores, and are reloaded before
held-out prediction. They are a manageable comparison, not the paper's tuned
XGBoost experiment.

Specifically, paper Appendix B forward-fills missing dynamic values with the
last previously observed value when available, whereas this project leaves
them at standardized zero. The paper also selects the best validation PR-AUC
from 100 random hyperparameter trials; this project uses the fixed recipe
above. These deliberate scope choices prevent direct comparison of our
DuETT-versus-XGBoost gap with paper Table 1. They do not establish which
imputation strategy would perform better on our cohort.

A and C are additionally evaluated at 10%, 30% and 50% Bernoulli removal of
valid raw dynamic observations, with corruption seeds 0/1/2. Raw test records
are loaded once and their clean reaggregation must exactly reproduce the
saved clean test export before corruption. Removal precedes last-value
aggregation, so removing the latest observation can reveal an earlier value.
The clean training-fitted preprocessing is reused. Each condition is generated
once and passed unchanged to both models. Raw counts remain in the export even
for C. Static features, bin times, outcomes and patient membership are checked
unchanged; patients emptied by removal remain in the cohort. DuETT is not
retrained. Clean evaluation occurs once per model, with no corruption seed.

``metrics.json``/``metrics.csv`` contain every actual condition and its data/
checkpoint hashes. Copied split, preprocessing and cohort metadata, source
audit, environment versions, raw observation retention counts, and individual
prediction/curve NPZ files are saved alongside the results. A final
``complete.json`` distinguishes a complete workflow from partial results after
interruption. ``missingness_summary.json`` reports mean, sample SD (ddof=1),
minimum and maximum across corruption seeds; clean SD is undefined (null).
``paired_count_minus_presence.json`` reports A-minus-C differences on the
same inputs. This spread measures corruption sensitivity with one training
seed, not uncertainty across independent model training runs or a significance
interval. ``evaluation_seconds`` measures prediction only; training time and
peak GPU memory on DuETT rows refer to the original training run. CPU tree
models have null peak GPU memory.

Clean model comparisons are descriptive scores from one training seed, with
no confidence intervals. Small observed differences do not establish a
reliable ordering of methods. An optional paired bootstrap would resample the
same test patients for every model and report intervals for score differences;
those intervals would quantify test-sample uncertainty conditional on the
fitted models, not variation across training seeds. No interval width or
statistical significance is inferred from the corruption-seed SD.

``examples/duett_evaluation_plot.py`` requires matplotlib and exports PNG/SVG
clean PR/ROC curves, missingness mean/SD curves and paired difference plots
from completed artifacts. For an offline integration check:

.. code-block:: bash

   python examples/duett_evaluate.py --synthetic --device cpu \
       --output-dir .artifacts/duett/eval-synthetic
   python examples/duett_evaluation_plot.py \
       --results-dir .artifacts/duett/eval-synthetic

This deliberately trains tiny one-epoch synthetic A/B/C models and ten-tree
baselines before exercising the same evaluation workflow. Its results are
software smoke evidence only.

Observation indicator ablation
------------------------------

``count_mode='none'`` feeds a constant zero as the second input of each value
embedding MLP, bypassing the learned count table. It retains the two-input MLP
shapes and count-table allocation so parameter initialization/RNG consumption
match the counts/presence modes. The unused table receives no gradients.
Observed values remain intact. Raw counts still validate/zero-fill missing
cells, determine SSL targets, and control the existing SSL augmentation.
Both value losses and both presence losses remain enabled. This removes an
explicit input indicator; it does not remove missingness supervision or all
implicit missingness clues in zero-filled values.

Train the matched 32-bin D variant using the canonical example:

.. code-block:: bash

   python examples/physionet2012_mortality_duett.py \
       --preprocessed-dir .artifacts/duett/real32 --count-mode none \
       --ssl-epochs 20 --finetune-epochs 10 --batch-size 32 \
       --seed 2020 --top-k 5 --device cuda \
       --output-dir .artifacts/duett/indicator-ablation/D

For a fresh full matrix, ``examples/duett_reproduction.py --include-none``
adds D to A/B/C. The default matrix remains A/B/C.

``examples/duett_indicator_ablation.py`` compares D against saved A/C reference
predictions. It verifies identical data hashes, training budgets, optimizer
settings, architecture/configuration and seed, allowing count mode and source
provenance to differ. D is reloaded for inference; A/C source fingerprints and
historical artifacts are preserved. The counts/presence forward paths were
also checked for exact parity against the pre-ablation implementation. The
general evaluator's strict source guards are retained; historical baseline
predictions are deliberately reused for this comparison.

.. code-block:: bash

   python examples/duett_indicator_ablation.py --device cuda --plot \
       --evaluation-dir .artifacts/duett/evaluation \
       --output-dir .artifacts/duett/indicator-ablation/report-new

Use an empty output directory. Omitting ``--evaluation-dir`` compares clean
predictions only; including it adds D on the same nine raw-corruption exports
previously evaluated for A/C. ``--plot`` needs matplotlib. The report contains
patient predictions/curves, metrics CSV/JSON, corruption-seed summaries,
paired D-minus-A/C differences, provenance, figures and a completion marker.

The completed local report is
``.artifacts/duett/indicator-ablation/review-rerun``: 30 rows, comprising three
clean models and nine shared corrupted conditions per model. The earlier
``comparison`` directory was interrupted and has no completion marker; use
the completed report. Verification is saved separately in
``.artifacts/duett/indicator-ablation/verification.json``.

With 2,000 training patients and the 20/10-epoch budget, clean AP/AUROC were
A counts 0.3745/0.7669, C presence 0.3710/0.7688, and D no indicator
0.4065/0.7860. D's higher point estimates are exploratory single-seed findings,
not evidence that observation indicators generally harm DuETT. All runs
selected their last SSL epoch and fine-tuning validation was still improving;
convergence is not established. B changes flattened token widths/model
capacity along with time resolution and is a separate sensitivity comparison.

API reference
-------------

.. autoclass:: pyhealth.models.DuETT
    :members:
    :show-inheritance:

.. autoclass:: pyhealth.models.DuETTEncoder
    :members:

.. autoclass:: pyhealth.models.DuETTLayer
    :members:
