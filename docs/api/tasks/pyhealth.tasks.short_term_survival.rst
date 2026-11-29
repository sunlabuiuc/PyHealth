pyhealth.tasks.short_term_survival
==================================

Overview
--------

Configurable short-term mortality prediction for MIMIC-III using
laboratory measurements collected during an observation window.

The task preserves missing laboratory values and demographic
metadata for downstream imputation and subgroup fairness analysis.

It supports hospital and ICU observation anchors, configurable
observation windows, and configurable mortality prediction horizons.

Related components:

- :doc:`pyhealth.tasks.BaseTask`
- :class:`~pyhealth.datasets.MIMIC3Dataset`
- :class:`~pyhealth.models.LogisticRegression`

A runnable example comparing 12-, 24-, and 48-hour observation
windows is available in
``examples/mimic3_short_term_survival_lr.py``.
The example supports synthetic data and does not require access
to protected clinical records.

API Reference
-------------

.. autoclass:: pyhealth.tasks.short_term_survival.ShortTermSurvivalMIMIC3
    :members:
    :undoc-members:
    :show-inheritance:
    :exclude-members: task_name, input_schema, output_schema