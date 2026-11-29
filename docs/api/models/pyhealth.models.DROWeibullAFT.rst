pyhealth.models.DROWeibullAFT
=============================

A Weibull accelerated failure time model with an average or distributionally
robust (DRO) loss. It extends `Hu and Chen (2022)`_ to a likelihood in which
each patient's loss depends only on that patient, so DRO applies without the
sample splitting that Cox models need.

Pass :func:`~pyhealth.models.weibull_time_scale` of the training patients as
``time_scale`` and train with :func:`~pyhealth.models.fit_dro_cox`. The risk
score ranks patients; it is not a Cox log hazard ratio.

API reference
-------------

.. autoclass:: pyhealth.models.DROWeibullAFT
    :members: forward, weibull_parameters, survival
    :show-inheritance:

.. autofunction:: pyhealth.models.weibull_individual_losses
.. autofunction:: pyhealth.models.weibull_time_scale

.. _Hu and Chen (2022): https://arxiv.org/abs/2211.10508
