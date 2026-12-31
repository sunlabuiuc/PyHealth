pyhealth.models.BiteNet
===================================

The AttentionPooling, BiteNetTemporalEncoding, BiteNetEncoder, and BiteNet model for electronic health records.

Paper: Peng, Xueping, et al. "BiteNet: Bidirectional Temporal Encoder Network to Predict Medical Outcomes."
IEEE International Conference on Data Mining (ICDM 2020): 412-421.
Paper link: https://doi.org/10.1109/ICDM50108.2020.00050
Official implementation: https://github.com/Xueping/BiteNet

Temporal interval features
--------------------------

By default, BiteNet uses ``interval``, then ``time``, then sequence positions.
These legacy inputs accept ``[batch_size, seq_len]`` or ``[batch_size]``.

To supply visit IDs from a task, declare ``"day_ids": "tensor"`` in the input
schema and construct ``BiteNet(dataset, interval_key="day_ids")``. Both forward
paths then require that field, with one nonnegative integer per visit in
a ``[batch_size, seq_len]`` tensor. A sequence processor would replace day
values with vocabulary indices.

For the authors' convention, count days from the first retained admission
and add one in the task. Visits on days 0, 7 and 40 become ``[1, 8, 41]``.
Use 0 for padding. The model applies no additional shift. With a named field,
learned embeddings require ``max_interval`` greater than the largest ID.
Sinusoidal encoding has no such limit.

Feature-wise attention
----------------------

Set ``feature_wise_pooling=True`` on ``BiteNet`` to learn a separate distribution
over codes for each embedding feature within a visit. With ``pooling="attention"``,
the forward and backward pools also learn feature-specific weights over visits.
With ``"mean"`` or ``"cls"``, only code pooling changes. The default shares one
weight per token across features and preserves scalar checkpoint shapes.

Sequence Pooling
----------------

- ``"attention"`` (default): Uses attention pooling over the forward and backward directional hidden representations.
- ``"mean"``: Computes the average representation across all valid (unpadded) tokens according to the token mask.
- ``"cls"``: Uses the last valid token representation for forward (which sees all preceding visits) and index 0 for backward (which sees all succeeding visits).

.. autoclass:: pyhealth.models.AttentionPooling
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.BiteNetTemporalEncoding
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.BiteNetEncoder
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.BiteNet
    :members:
    :undoc-members:
    :show-inheritance:
