pyhealth.models.BiteNet
===================================

The AttentionPooling, BiteNetTemporalEncoding, BiteNetEncoder, and BiteNet model for electronic health records.

Paper: Peng, Xueping, et al. "BiteNet: Bidirectional Temporal Encoder Network to Predict Medical Outcomes."
IEEE International Conference on Data Mining (ICDM 2020): 412-421.
Paper link: https://doi.org/10.1109/ICDM50108.2020.00050
Official implementation: https://github.com/Xueping/BiteNet

Temporal interval features
--------------------------

By default, BiteNet learns a lookup table for elapsed days (Section IV-B).
Declare ``"interval": "tensor"`` in the task schema. Both forward paths
require an aligned ``interval`` tensor. Set ``max_interval`` to at least one
more than the largest ID in the dataset. The default table has 365 rows.

To restore the previous PyHealth defaults for an existing checkpoint, use
``BiteNet(dataset, interval_key=None, pos_encoding="sinusoidal")``.
With ``interval_key=None``, the model tries ``interval``, then ``time``, then
sequence positions. Legacy inputs accept ``[batch_size, seq_len]`` or
``[batch_size]``.

To use another field name, declare ``"day_ids": "tensor"`` in the input
schema and construct ``BiteNet(dataset, interval_key="day_ids")``. Both forward
paths then require that field, with one nonnegative integer per visit in
a ``[batch_size, seq_len]`` tensor. A sequence processor would replace day
values with vocabulary indices.

For the authors' convention, count days from the first retained admission
and add one in the task. Visits on days 0, 7 and 40 become ``[1, 8, 41]``.
Use 0 for padding. The model applies no additional shift. With a named field,
learned embeddings require ``max_interval`` greater than the largest ID.
Sinusoidal encoding has no such limit.

Reference embeddings in the authors' TensorFlow implementation
--------------------------------------------------------------

The paper (Sections III-B and IV-B) specifies trainable code and interval
lookups but leaves weight initialization and output scaling unspecified.
By default, PyHealth returns the learned vectors directly.

``reference_embeddings=True`` follows the authors'
`TensorFlow EmbeddingSharedWeights layer <https://github.com/Xueping/BiteNet/blob/f9760e58adc3b5c36e934f482a3759533c4c80e9/model_utils/embedding_layer.py>`_.
For dimension D, weights start from a zero-mean
normal distribution with standard deviation 1/√D. Each lookup masks ID 0
and multiplies the remaining vectors by √D. Supply one-based day IDs for
learned intervals. Only ``interval_key=None`` enables fallback to positions
when intervals are missing. Those learned positions start at 1 in reference
mode. Sinusoidal encoding is unchanged.

Pass the output of ``model.embedding_model`` directly to
``forward_from_embedding``. Reference scaling happens once at lookup.
When reloading a checkpoint, retain the same ``reference_embeddings``
setting because the weight shapes are identical in both modes.

Feature-wise attention
----------------------

Equations 6–10 use a scalar attention score per token. This is the default.
The authors' released code uses feature-wise attention instead. Set
``feature_wise_pooling=True`` to learn a separate distribution
over codes for each embedding feature within a visit. With ``pooling="attention"``,
the forward and backward pools also learn feature-specific weights over visits.
With ``"mean"`` or ``"cls"``, only code pooling changes.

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
