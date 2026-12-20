pyhealth.models.UtilizationLSTM
==================================

LSTM with a convolutional intra-visit embedding and multi-head attention
for next-year healthcare utilization. Reimplements Kumar et al., PMLR
116:93-111, 2020 (https://proceedings.mlr.press/v116/kumar20a.html).

Overview
--------

Visit codes are embedded and mixed by a stack of 1x1 convolutions, then
read by an LSTM. Multi-head attention pools the full history and combines
it with the last LSTM state. The label is a single regression or
classification target. The original Finnish register is not public; the
example script trains on synthetic visits.

API Reference
-------------

.. autoclass:: pyhealth.models.UtilizationLSTM
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.EmbeddingConvolution
    :members:
    :undoc-members:
    :show-inheritance:
