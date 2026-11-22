pyhealth.models.MotionAgeRiskModel
==================================

A GRU that predicts the probability of death within 60 months of the NHANES interview
from one accelerometer window. It processes the full window but averages only the hidden
states marked as valid by the wear mask.

Use with :doc:`../tasks/pyhealth.tasks.NHANES60MonthMortality`.

.. autoclass:: pyhealth.models.MotionAgeRiskModel
    :members:
    :show-inheritance:
