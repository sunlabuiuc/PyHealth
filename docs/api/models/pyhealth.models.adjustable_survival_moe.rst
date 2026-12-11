pyhealth.models.AdjustableSurvivalMoE
=====================================

Overview
--------

`Morrill et al. (ML4H 2025) <https://proceedings.mlr.press/v297/morrill26a.html>`_
compare three discrete-time mixture-of-experts (MoE) survival heads that
differ only in how expressive their experts are: Fixed (one shared
distribution per expert), Adjustable and Personalized
(:class:`~pyhealth.models.PersonalizedSurvivalMoE`).

:class:`~pyhealth.models.AdjustableSurvivalMoE` is the middle head. Every
expert keeps a prototype event-time distribution, but its time axis is
warped per patient by a monotone two-logistic map, so the shape is kept
while its timing shifts and stretches. The warp is inverted by bisection
with an exact implicit-function-theorem gradient
(:func:`~pyhealth.models.adjustable_survival_moe.invert_warp`).

Here "mixture of experts" means a per-patient gate that blends survival
curves, not the token-level expert routing used in large language models.

Inputs and outputs
------------------

The model shares the interface of
:class:`~pyhealth.models.PersonalizedSurvivalMoE`: dense preprocessed
``features`` (plus optional integer ``categories`` for embeddings) and,
for training, zero-based ``time_bin`` labels with ``event`` flags. The
:class:`~pyhealth.tasks.DiscreteTimeSurvivalSupport2` task produces exactly
these fields. Outputs are ``pmf`` ``[batch, num_time_bins]``, ``survival``
and ``y_prob`` ``[batch, num_time_bins - 1]``, ``expert_pmf``,
``mixture_weights`` and ``router_logits``; with labels, ``nll``,
``load_balance`` and ``loss = nll + load_balance_weight * load_balance``.
``mode`` is ``None``: train with a custom loop and censoring-aware metrics.

Reproduction notes
------------------

* Defaults follow the paper's SUPPORT2 setting: 186 units, 2 layers, 10
  experts.
* Slopes default to [0.01, 40], as in the reference code; the paper text
  reports [0.1, 35].
* The warp inverse solves the endpoint-normalized equation in the paper. The
  reference code's forward pass inverts the unnormalized warp, while its
  custom backward pass differentiates the normalized one. This
  implementation is consistent in both directions.

Example and ablations
---------------------

::

    python examples/support2_discrete_time_survival_adjustable_moe.py --synthetic
    python examples/support2_discrete_time_survival_adjustable_moe.py \
        --root data/support2 --experiment all

The script compares the Adjustable head with a single-head MTLR baseline and
the Personalized head, then runs ablations not in the paper: feature set,
time-bin spacing and load-balancing weight. Setup and results are
documented in the script.

API
---

.. autoclass:: pyhealth.models.AdjustableSurvivalMoE
    :members:
    :show-inheritance:

.. autofunction:: pyhealth.models.adjustable_survival_moe.invert_warp
