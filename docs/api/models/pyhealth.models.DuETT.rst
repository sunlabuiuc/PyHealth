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

Full-budget workflow and results
--------------------------------

The primary experiment uses all 8,390 eligible training-pool patients and the
same 1,799 validation / 1,799 test patients as the historical pilot. Training-only
normalization is refitted on that expanded training pool. The full matrix is
portable and uses the unmodified model/loss/optimizer implementation:

.. code-block:: bash

   python examples/duett_full_budget.py --root ../data/physionet2012 \
       --device cuda --output-dir .artifacts/duett/full-budget
   python examples/duett_full_budget.py --root ../data/physionet2012 \
       --device cuda --output-dir .artifacts/duett/full-budget --resume
   python examples/duett_full_budget_report.py \
       --results-dir .artifacts/duett/full-budget

``--download`` enables open-access source download. Use a short ``--cache-dir``
on Windows. A separate ``--smoke --device cpu`` preset exercises the matrix
without source downloads or long unit tests. ``examples/my_replication.py``
remains the thin single-workflow entry point; its raw-source preparation now
uses all training patients unless an explicit ``--train-limit`` is supplied.

A/B/C/D are 32-bin counts, 16-bin counts, 32-bin presence and 32-bin no indicator.
Each has one 300-epoch SSL run (seed 2020), whose selected encoder is shared
across three 50-epoch fine-tunes (seeds 2020/2021/2022). Batch size is 512.
AdamW LR/weight decay are 3e-4/0.1 for SSL and 1e-4/1e-5 for fine-tuning;
gradient clipping is norm 1. Warmup is 2,000/1,000 zero-based optimizer calls,
followed by inverse-square-root decay. There are 17 calls per epoch, 5,100 SSL
calls and 850 fine-tuning calls per seed. Fine-tuning remains in warmup through
its planned 50 epochs. These explicit budgets replace the pilot's 126/63 warmups.

SSL selection uses all four validation losses. Fine-tuning starts a fresh
classifier and averages the five highest-validation-AP checkpoints. Floating
weights/BN statistics are averaged; integer counters come from the latest
selected epoch. The optimizer receives each parameter once. The released
reference instead duplicates optimizer/clipping entries, omits event-presence
validation loss, transfers compatible classifier tensors and averages integer
buffers too. Those corrections and the task's preprocessing departures remain
deliberate, even at full budget.

Checkpoint recovery
-------------------

The existing loop saves model/configuration, preprocessing, optimizer/scheduler,
Python/NumPy/Torch/CUDA RNG, mask-generator and loader states atomically after
each completed epoch. ``--resume`` repeats any unfinished partial epoch and
rejects source/data/configuration/version mismatches. Formatting/docstring edits
can change source hashes; preserve historical checkpoints and fingerprints.
Each fine-tuning stage starts its own seeded loader. CPU recovery is tested;
CUDA backend nondeterminism can affect repeated executions.

``ssl_last.pt`` and ``finetune_last.pt`` are recovery states;
``ssl_best.pt`` is the selected encoder and ``finetune_averaged.pt`` is an
inference checkpoint. Stage timing records distinguish training batches,
validation and processing/checkpoint overhead. Shared SSL is counted once per
configuration. The full matrix did not record an exact peak GPU memory value;
the older batch-32 pilot's measurement must not be substituted for it.

Measured full-budget evidence
-----------------------------

Test AP/AUROC (mean over three supervised seeds): A 0.5763/0.8778,
B 0.5812/0.8767, C 0.5711/0.8765, D 0.5645/0.8727. The validation-selected
PyHealth XGBoost counts/presence baselines reach 0.5343/0.8622 and 0.5309/0.8596.
The example README includes sample SD and fixed-baseline controls. Primary A's
observed mean AP advantage over selected counts is 0.0420. No statistical
significance or exact paper-metric reproduction is claimed. B changes capacity
as well as time resolution and is not selected as the primary model by test AP.

SSL selected epoch 299 for A/C/D and 300 for B; best individual fine-tuning
epochs range from 44 to 50. Boundary-adjacent selections do not establish
convergence. The paper reports AP/AUROC 0.564/0.872, but cohort/split and
preprocessing differences prevent a direct claim of beating its result.

Baselines and paired missingness
--------------------------------

Counts/presence XGBoostModel inputs concatenate normalized values, indicators
and static features (2,312 columns), with standardized zero imputation. The
fixed recipe has 200 depth-3 trees, LR 0.05, row/column subsampling 0.8 and
training-label balanced positive weights. Each mode/seed receives 100 further
random candidates over the paper's search distributions, retaining column
subsampling 0.8. Validation AP selects among the fixed and random candidates:
606 fits total. Test is never a selection criterion, and tuning can hurt a
particular seed's test score. The reference tree uses forward-fill instead.

A/C/D share 10/30/50% raw-observation removal before binning, corruption seeds
0/1/2 and three supervised training seeds: 81 corrupted evaluations. Statics,
labels, patient membership, bin times and training normalization remain fixed.
Removing a last measurement can expose an earlier value. Clean reaggregation
must exactly reproduce the saved export before generating corruption conditions.

Average the three corruptions within each training seed first, then compute
mean/sample SD across the three training seeds. Corruption SD is separate;
nine combinations are not nine independent fitted models. The report exports
both variance sources and paired deltas from each fitted model's clean score.

Observation indicator ablation
------------------------------

``count_mode='none'`` supplies constant zero in place of the count embedding
input to each value MLP, retaining shape/initialization, raw-count cleanup,
augmentation and all four SSL heads. Presence supervision and implicit
missingness cues in zero-filled values remain. Counts/presence parity against
the pre-ablation implementation was verified separately.

Full-budget A has higher clean mean AP than D (0.5763 versus 0.5645). At 50%
removal, A/C/D AP is 0.5364/0.5380/0.5443, respectively: decreases of
0.0399/0.0331/0.0203. D shows an exploratory AP robustness tradeoff, rather than
a general advantage: its ROC-AUC at that removal rate remains below A/C.
The historical short-budget ordering was different and is not the headline
conclusion. Focal loss, structured outages and new datasets remain future work.

Provenance and historical pilot
-------------------------------

Training used PR commit ``7e37a86054b7e85a75903e9319a0239020b765f8``. The public
runner packages the historical external coordinator portably without changing
model mathematics. Aggregate source/data hashes retain the actual training
provenance. Primary tables/figures are under ``examples/duett/results``; the
preserved one-seed 2,000-patient 20/10-epoch pilot is under ``results/pilot``.
Its original hashes are unchanged. The separate legacy reference-code research
experiment is not pooled with these corrected-PR results.

The example README documents exact commands and remaining differences: fixed
48-hour bins, train-only population statistics over last-value bins, normalized
clipping at 5, independent stratified membership and raw-duplicate counting.
Reference splits were later recovered in separate research. No full-paper
claim is made for the unreproduced MIMIC tasks and other paper experiments.

API reference
-------------

.. autoclass:: pyhealth.models.DuETT
    :members:
    :show-inheritance:

.. autoclass:: pyhealth.models.DuETTEncoder
    :members:

.. autoclass:: pyhealth.models.DuETTLayer
    :members:
