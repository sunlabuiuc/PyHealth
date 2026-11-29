pyhealth.metrics.anomaly_detection
===================================

Point-wise evaluation of reconstruction-based time-series anomaly detection,
following MedTsLLM (`Chan et al., MLHC 2024 <https://arxiv.org/abs/2408.07773>`_):
per-step scores from reconstruction errors, a quantile threshold, optional
point adjustment, and the resulting classification metrics. The threshold-free
AUROC of the raw scores is reported as well.

The threshold flags the top ``contamination`` fraction of scores. The authors'
"auto" contamination is the number of anomalous test steps divided by the
number of test plus training steps. It uses the test labels, so it is
optimistic; a contamination from the training labels is the stricter choice.

.. currentmodule:: pyhealth.metrics.anomaly_detection

.. autofunction:: reconstruction_anomaly_scores

.. autofunction:: point_adjust

.. autofunction:: anomaly_detection_metrics
