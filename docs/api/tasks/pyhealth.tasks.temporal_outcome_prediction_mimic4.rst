pyhealth.tasks.temporal_outcome_prediction_mimic4
================================================

Overview
--------

TemporalClinicalOutcomePredictionMIMIC4 is a configurable
binary clinical outcome prediction task for MIMIC-IV.

The task predicts whether a specified ICD-10-CM outcome
occurs within a future prediction window following hospital
discharge, using historical clinical information.

Supported feature modalities include diagnoses, procedures,
laboratory measurements, and prescriptions.

The task supports configurable historical lookback windows,
prediction horizons, prior outcome exclusion, follow-up
requirements, and mortality exclusion.

The task is inspired by the temporal shift study of Ji et al.

Reference:
https://arxiv.org/abs/2305.05087

Example Usage
-------------

.. code-block:: python

    from pyhealth.tasks import (
        TemporalClinicalOutcomePredictionMIMIC4,
    )

    task = TemporalClinicalOutcomePredictionMIMIC4(
        outcome_code="N179",
        lookback_days=30,
        prediction_days=90,
        feature_set="cond_proc",
    )

    # dataset is an initialized MIMIC4Dataset.
    samples = dataset.set_task(task)

API Reference
-------------

.. autoclass:: pyhealth.tasks.TemporalClinicalOutcomePredictionMIMIC4
    :members:
    :show-inheritance:
