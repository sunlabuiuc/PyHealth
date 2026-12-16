pyhealth.models.tpc
===================

Temporal Pointwise Convolution (TPC) network for ICU length-of-stay prediction
(Rocheteau et al., ACM CHIL 2021).

`Original paper <https://arxiv.org/abs/2007.09483>`_.

The model combines per-feature causal grouped temporal convolutions and
pointwise feature mixing, with growing skip connections, optional static and
diagnosis inputs, and bounded positive remaining-LoS predictions.
``forward`` predicts the final hour; ``forward_sequence`` predicts all hours.
Fixed-length, unnormalized day-valued regression labels are required.

Extensions
----------

``dilation_schedule`` supports ``official`` (released-code default), ``paper``,
``constant``, ``linear`` and ``exponential``. Linear is identical to paper
(``d=n``); constant uses 1 and exponential uses ``2**(n-1)``.

``loss`` supports ``msle``, ``mse``, ``asymmetric_msle`` and ``huber_log``.
Asymmetric MSLE weights negative log errors by ``underprediction_weight``;
Huber uses ``huber_delta`` in log units. All log losses use log(days), not
log1p(days), to match the paper.

Supply ``observed_key`` and ``decay_key=None`` for internal missingness
preparation, or call ``prepare_time_series`` before creating a dataset.
``decay_base`` controls decay from the original observation mask;
``forward_fill_labs=False`` zeros missing lab entries selected by ``lab_indices``
while still forward-filling vitals. Never compute decay from filled values.

``examples/synthetic_icu_los_tpc.py`` contains a reproducible, matched three-seed
one-factor sweep and its measured results. MSE vs. MSLE is a **Sanity Check**;
dataset sizes are a **Compute-Constraint Demonstration**, not novel ablations.
Synthetic results do not reproduce the paper's clinical benchmark performance.
``examples/eicu_los_tpc.py`` prepares a clinical experiment plan using
:class:`~pyhealth.tasks.tpc_day_one.TPCDayOne` and existing supported datasets.
The MIMIC-IV Clinical Database Demo 2.2 sweep is measured and documented in
``examples/tpc/README.md``. Full-dataset eICU/MIMIC-IV experiments and results
remain **pending**; small-demo results do not reproduce the paper's benchmarks.
Standard BatchNorm (``batchnorm="default"``) uses running statistics at
inference, unlike the released code's batch-statistics normalization. With
``batchnorm="default"`` or ``batchnorm="none"``, evaluation-mode predictions are
strictly causal (training BatchNorm still pools statistics over the time axis).
Setting ``batchnorm="mybatchnorm"`` uses
:class:`~pyhealth.models.tpc.MyBatchNorm1d` from the official implementation,
which pools statistics across batch and time in ``eval()`` mode as well;
predictions at hour ``t`` then depend on later hours and batch composition, so
strict evaluation-mode causality does not hold.

``loss_reduction="per_stay"`` (with optional ``mask_key`` and ``min_time``)
enables Equation (6) two-stage per-stay loss averaging via
:func:`~pyhealth.models.tpc.per_stay_loss`. It accepts a ``"tensor"`` LoS
output schema (``(time,)`` per sample) so per-hour targets flow directly from
``SampleDataset`` and ``DataLoader`` into ``TPC.forward()``, or falls back to
the final time step for scalar ``"regression"`` labels (in the scalar
fallback, ``mask_key`` and ``min_time`` have no effect). Hours with index
``< min_time`` are always masked per stay: stays with no valid steps at or
after ``min_time`` are excluded from the batch mean (returning ``0.0`` when no
stay in the batch has post-warmup steps), so a stay's loss contribution never
depends on batch composition. Setting ``mortality_key`` (with
``mortality_loss_weight``) adds the parallel binary mortality multitask head
from Appendix C. ``share_weights=True`` and ``use_skip=False`` implement the
temporal weight-sharing and no-skip ablations.

API
---

.. autoclass:: pyhealth.models.tpc.MyBatchNorm1d
    :members:
    :undoc-members:
    :show-inheritance:
    :no-inherited-members:

.. autoclass:: pyhealth.models.tpc.TPCLayer
    :members:
    :undoc-members:
    :show-inheritance:
    :no-inherited-members:

.. autoclass:: pyhealth.models.tpc.TPC
    :members:
    :undoc-members:
    :show-inheritance:
    :no-inherited-members:

.. autofunction:: pyhealth.models.tpc.compute_decay_indicators

.. autofunction:: pyhealth.models.tpc.msle_loss

.. autofunction:: pyhealth.models.tpc.asymmetric_msle_loss

.. autofunction:: pyhealth.models.tpc.huber_log_loss

.. autofunction:: pyhealth.models.tpc.per_stay_loss

.. autofunction:: pyhealth.models.tpc.prepare_time_series
