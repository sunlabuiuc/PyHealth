pyhealth.models.TimeConcatAttention
===================================

Time-concatenation attention architecture, an independent implementation of
the attention-only arm in Barbieri et al., "Benchmarking Deep Learning
Architectures for Predicting Readmission to the ICU and Describing
Patients-at-Risk", Scientific Reports 10, 1111 (2020).

https://doi.org/10.1038/s41598-020-58053-z

The model consumes the existing ICUReadmissionMIMIC3 task. Each stream
has separate embeddings and context attention, followed by a one-dimensional
score; these scores and static features feed a binary classification head.
Time is elapsed before discharge (days for dp, hours for cp), not an
inter-event delta. Padded events have zero weight, including fully empty
sequences. With return_attention=True, the model returns per-stream
attention weights for inspection; these are not causal explanations.

The existing PyHealth task differs from the paper in cohort rules,
static encoding and chart preprocessing. The model is not a claim of
reproduced clinical benchmark performance.

.. autoclass:: pyhealth.models.time_concat_attention.TimeConcatAttention
    :members:
    :show-inheritance:

.. autoclass:: pyhealth.models.time_concat_attention.TimeConcatAttentionLayer
    :members:
    :show-inheritance:
