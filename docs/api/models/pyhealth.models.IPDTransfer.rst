pyhealth.models.IPDTransfer
===========================

Adaptive transfer learning from paired multi-source sensor data, reproducing
Zhang et al., `Daily Physical Activity Monitoring: Adaptive Learning from
Multi-source Motion Sensor Data <https://proceedings.mlr.press/v248/zhang24a.html>`_,
CHIL 2024.

The model is a time-series classifier (ResNet or LSTM backbone) for one
target sensor. :meth:`~pyhealth.models.IPDTransfer.pretrain_on_sources`
measures how similar each source sensor is to the target with the
Inter-domain Pairwise Distance (IPD: per-channel DTW or Euclidean distances
of paired segments, smoothed by a Gaussian KDE bootstrap), then pre-trains on
the sources from least to most similar, decaying each source's learning rate
by ``1 - lambda_q``. Fine-tune afterwards on the target with
:class:`~pyhealth.trainer.Trainer`. See
``examples/dsa_activity_classification_ipd_transfer.py`` for the full
pipeline and ablations.

.. autoclass:: pyhealth.models.IPDTransfer
    :members:
    :undoc-members:
    :show-inheritance:

IPD helpers
-----------

.. autofunction:: pyhealth.models.ipd_transfer.estimate_ipd

.. autofunction:: pyhealth.models.ipd_transfer.pairwise_series_distance
