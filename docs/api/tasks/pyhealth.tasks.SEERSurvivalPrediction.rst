pyhealth.tasks.SEERSurvivalPrediction
=====================================

Fixed-horizon cancer survival prediction on
:class:`~pyhealth.datasets.SEERDataset`, the benchmark of Hegselmann et al.,
*Reproducible Survival Prediction with SEER Cancer Data* (MLHC 2018). Each
tumor record is labeled with whether the patient survived ``horizon_months``
after diagnosis.

- ``horizon_months``: 12 or 60 in the paper.
- ``encoding``: ``"numeric"`` (the paper's default) or ``"onehot"`` (the
  paper's 1-N-ENC).
- ``competing_risk``: ``"drop"`` leaves out deaths from other causes before
  the horizon, as the paper does; ``"negative"`` counts them as not surviving
  (an all-cause label).
- ``site``, ``diagnosis_years`` and ``feature_columns`` select the cohort and
  the predictors.

Follow-up and cause-of-death columns cannot be features. Treatment and
multiple-primary columns are not default features.

.. code-block:: python

    from pyhealth.datasets import SEERDataset
    from pyhealth.models import MLP
    from pyhealth.tasks import SEERSurvivalPrediction

    dataset = SEERDataset(root="/data/seer/lung", cache_dir="/data/seer/cache")
    task = SEERSurvivalPrediction(
        horizon_months=60, site="Lung and Bronchus", diagnosis_years=(2004, 2009)
    )
    train, valid, test = dataset.set_task(task, split=dataset.temporal_split())
    model = MLP(dataset=train)

.. autoclass:: pyhealth.tasks.SEERSurvivalPrediction
    :members:
    :undoc-members:
    :show-inheritance:
