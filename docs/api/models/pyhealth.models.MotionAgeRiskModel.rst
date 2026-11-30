pyhealth.models.MotionAgeRiskModel
==================================

A GRU that predicts the probability of death within 60 months of the NHANES interview
from one accelerometer window. It processes the full window but averages only the hidden
states marked as valid by the wear mask.

Set ``features`` on :doc:`../tasks/pyhealth.tasks.NHANES60MonthMortality` to
``"wearable"`` (the default), ``"age"``, or ``"routine"``. When set to age or routine,
a separate multilayer perception encodes these features, and the encoding is combined
with the GRU output. Prepare the dataset with ``include_exams=True`` to
include body measurements and blood pressure.

.. autoclass:: pyhealth.models.MotionAgeRiskModel
    :members:
    :show-inheritance:
