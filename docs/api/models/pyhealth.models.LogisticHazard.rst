pyhealth.models.LogisticHazard
==============================

Two discrete-time survival networks with right censoring. ``LogisticHazard`` predicts the hazard of each time
interval; ``DeepHitSingleRisk`` predicts a distribution over the intervals and survival beyond the last one, with
DeepHit's likelihood and ranking loss. The interval ends are quantiles of the training event times, and both return the
survival curve on ``time_grid`` as ``y_prob``.

.. autoclass:: pyhealth.models.LogisticHazard
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.DeepHitSingleRisk
    :members:
    :undoc-members:
    :show-inheritance:
