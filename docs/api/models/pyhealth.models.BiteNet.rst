pyhealth.models.BiteNet
===================================

The AttentionPooling, BiteNetTemporalEncoding, BiteNetEncoder, and BiteNet model for electronic health records.

Paper: Peng, Xueping, et al. "BiteNet: Bidirectional Temporal Encoder Network to Predict Medical Outcomes."
IEEE International Conference on Data Mining (ICDM 2020): 412-421.
Paper link: https://doi.org/10.1109/ICDM50108.2020.00050
Official implementation: https://github.com/Xueping/BiteNet

Temporal Interval Features:
- ``interval`` or ``time``: Inter-visit time intervals in days or integer timestamps (tensor of shape ``[batch_size, seq_len]`` or ``[batch_size]``).
  When supplied in the input batch, it maps each visit to a temporal interval encoding.
- When omitted from inputs, BiteNet operates as a position-aware bidirectional Transformer encoder using sequence positional encodings.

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
