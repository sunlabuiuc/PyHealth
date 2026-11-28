pyhealth.tasks.DSAActivityClassification
========================================

Classifies the activity (19 classes) of a 5-second segment of the
:class:`~pyhealth.datasets.DSADataset` from a single *target* sensor, as in a
home setting where a person wears only one device. ``modalities`` chooses the
channels (accelerometer, gyroscope, magnetometer). With ``source_sensors``,
each sample also carries the other sensors' signals at the same moment as
paired source domains for :class:`~pyhealth.models.IPDTransfer`.

Paper: Zhang et al., `Daily Physical Activity Monitoring: Adaptive Learning
from Multi-source Motion Sensor Data <https://proceedings.mlr.press/v248/zhang24a.html>`_,
CHIL 2024.

.. autoclass:: pyhealth.tasks.DSAActivityClassification
    :members:
    :undoc-members:
    :show-inheritance:

Helpers
-------

.. autofunction:: pyhealth.tasks.dsa_activity_classification.activity_name

.. autofunction:: pyhealth.tasks.dsa_activity_classification.channel_indices

.. autofunction:: pyhealth.tasks.dsa_activity_classification.load_segment
