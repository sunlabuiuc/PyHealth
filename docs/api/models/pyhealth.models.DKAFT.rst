pyhealth.models.DKAFT
=====================

Overview
--------

The Deep Kernel Accelerated Failure Time (DKAFT) model (Wu et al.,
`Uncertainty-Aware Time-to-Event Prediction using Deep Kernel Accelerated
Failure Time Models <https://proceedings.mlr.press/v149/wu21a.html>`_,
MLHC 2021) combines an RNN feature extractor with a sparse variational
Gaussian process (SVGP or PPGP objective) for uncertainty-aware
time-to-event prediction, with support for right-censored data. A linear
head (the RNN+AFT baseline) and MC Dropout are included as baselines.

The feature extractor is built from PyHealth's RNN layer. The Gaussian
process, the deep metric learning pre-training and the survival function are
implemented in plain PyTorch, so neither GPyTorch nor pytorch-metric-learning
is required. This is a reimplementation of the authors' code
(https://github.com/ZhiliangWu/DKAFT, MIT License).

Inputs and outputs
------------------

Inputs are numeric series (a dense ``[T, F]`` tensor field, or a
single-level ``sequence_v2`` field such as the ``dynamic`` field of
PyHealth's YAIB MIMIC tasks) and static feature vectors. Labels follow
:class:`~pyhealth.models.SurvivalMDN`: ``duration`` and ``event`` tensor
outputs. The model returns ``mean`` and ``variance`` of the log time to
event, ``y_prob`` (predicted median time), and with labels ``loss`` and
``y_true`` (duration, event). Call ``initialize_inducing_points`` before
training a GP head, and optionally ``pretrain_encoder`` before that.

Example and ablation
--------------------

For an example and an explanation of the ablations (output heads, deep
metric learning, censoring), see ``examples/mimic3_length_of_stay_dkaft.py``
and its results in ``examples/mimic3_length_of_stay_dkaft.md``.

API
---

.. autoclass:: pyhealth.models.DKAFT
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.dkaft.SparseGPLayer
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.models.dkaft.dkaft_loss

.. autofunction:: pyhealth.models.dkaft.snr_distance

.. autofunction:: pyhealth.models.dkaft.semihard_triplets

.. autofunction:: pyhealth.models.dkaft.mean_average_precision_at_r
