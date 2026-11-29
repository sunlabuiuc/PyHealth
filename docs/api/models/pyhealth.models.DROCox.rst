pyhealth.models.DROCox
======================

DRO-COX and DRO-COX (SPLIT) from `Hu and Chen (2022)`_: Cox models trained on a
distributionally robust loss that favors fairness without using demographic
attributes. With ``alpha=None`` the same class fits an ordinary linear Cox or
DeepSurv-style baseline.

Train on the whole training set in one batch, with
:func:`~pyhealth.models.fit_dro_cox` (the paper's loop, with a loss and
validation c-index history) or with ``Trainer`` and
``batch_size=len(train)``. ``Trainer`` reports only the loss for this model; score its risks with
``pyhealth.metrics.survival``.

Feature preprocessing for FLC and SUPPORT2 is described in
:doc:`../tasks/pyhealth.tasks.survival_fairness`.

API reference
-------------

.. autoclass:: pyhealth.models.DROCox
    :members: forward
    :show-inheritance:

.. autofunction:: pyhealth.models.cox_individual_losses
.. autofunction:: pyhealth.models.chi_square_dro_loss
.. autofunction:: pyhealth.models.dro_cox_split_ids
.. autofunction:: pyhealth.models.fit_dro_cox

.. _Hu and Chen (2022): https://arxiv.org/abs/2211.10508
