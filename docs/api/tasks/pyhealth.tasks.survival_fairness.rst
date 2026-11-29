Survival tasks with fairness groups
===================================

Preprocessing for `Hu and Chen (2022)`_ on FLC and SUPPORT2. Samples hold a
dense feature vector, ``duration``, ``event`` and binary group fields for
fairness evaluation, which the training loss never reads. Fit group-median
imputation and scaling on the training split with
``fit_survival_preprocessing``.

Features and encodings follow the authors' `public code`_. For a SUPPORT2
file without an ``sno`` column, use
:func:`~pyhealth.datasets.prepare_support2_csv` first.

Both tasks accept ``exclude_features`` to leave inputs out of the model while
keeping the group fields, and ``SurvivalFairnessSupport2`` accepts
``binarize_age=False`` to use age in years. The ``features`` command of
``examples/flc_survival_drocox.py`` compares these configurations.

.. autoclass:: pyhealth.tasks.SurvivalFairnessFLC
    :members: __call__
    :show-inheritance:

.. autoclass:: pyhealth.tasks.SurvivalFairnessSupport2
    :members: __call__
    :show-inheritance:

.. autofunction:: pyhealth.tasks.survival_split_ids
.. autofunction:: pyhealth.tasks.fit_survival_preprocessing

.. autofunction:: pyhealth.tasks.apply_survival_preprocessing

.. _Hu and Chen (2022): https://arxiv.org/abs/2211.10508
.. _public code: https://github.com/discovershu/DRO_COX
