pyhealth.models.BiteNet
===================================

The AttentionPooling, BiteNetTemporalEncoding, BiteNetEncoder, and BiteNet model for electronic health records.

Paper: Peng, Xueping, et al. "BiteNet: Bidirectional Temporal Encoder Network to Predict Medical Outcomes."
IEEE International Conference on Data Mining (ICDM 2020): 412-421.
Paper link: https://doi.org/10.1109/ICDM50108.2020.00050
Official implementation: https://github.com/Xueping/BiteNet

Breaking changes and migration
------------------------------

By default, BiteNet learns a lookup table for elapsed days (Section IV-B).
Declare ``"interval": "tensor"`` in the task schema. Both forward paths
require an aligned ``interval`` tensor. Set ``max_interval`` to at least one
more than the largest ID in the dataset. The default table has 365 rows. You can also pass IDs directly as a
batch keyword without declaring a schema field. The model checks for
missing IDs when you supply the batch.

To restore the previous temporal input and encoding defaults, use
``BiteNet(dataset, interval_key=None, pos_encoding="sinusoidal")``.
With ``interval_key=None``, the model tries ``interval``, then ``time``, then
sequence positions. Legacy inputs accept ``[batch_size, seq_len]`` or
``[batch_size]``.

These settings restore the previous temporal behavior. The directional
masks now exclude self-attention, so predictions can change. Old checkpoints
may contain unused code projections for ``interval`` or ``time``. Those keys
are no longer registered and can cause strict checkpoint loading to fail.

Temporal interval features
--------------------------

Set ``pos_encoding="none"`` to disable temporal encoding. Both forward
paths then ignore interval inputs and can run without them.

To use another field name, declare ``"day_ids": "tensor"`` in the input
schema and construct ``BiteNet(dataset, interval_key="day_ids")``. Both forward
paths then require that field, with one nonnegative integer per visit in
a ``[batch_size, seq_len]`` tensor. A sequence processor would replace day
values with vocabulary indices.

For the authors' convention, count days from the first retained admission
and add one in the task. Visits on days 0, 7 and 40 become ``[1, 8, 41]``.
Use 0 for padding. The model applies no additional shift. Both named and
legacy inputs accept integer-valued numeric tensors, including integral
floats. Boolean masks, complex numbers and nonfinite values are invalid.
Learned lookups reject IDs and generated positions outside the table
instead of clipping them. Sinusoidal encoding has no upper table bound.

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

Directional visit attention
---------------------------

Supply only the observed history. Exclude the prediction target and its time.
Number visits chronologically. In the attention matrix, row ``i`` is the
query and column ``j`` is the key. PyHealth follows the direction names in
the authors' `TensorFlow masks <https://github.com/Xueping/BiteNet/blob/f9760e58adc3b5c36e934f482a3759533c4c80e9/model_utils/mh_layer.py#L56-L77>`_.
Forward attention carries information from earlier visits to later visits
(``j < i``). Backward attention carries it in reverse (``j > i``).
Reading the first index in Equations 18–19 as the query gives the opposite
names. Both stacks exclude the query itself and all padded keys.

For three observed visits, the eligible keys are as follows.

=====  ============  =============
Query  Forward keys  Backward keys
=====  ============  =============
V1     None          V2, V3
V2     V1            V3
V3     V1, V2        None
=====  ============  =============

An all-masked row has no defined softmax distribution. The TensorFlow code
uses a finite penalty, which can leave attention mass on excluded keys.
PyHealth lets softmax run on a temporary unmasked row, then discards the
entire projected contribution, including its bias, before adding the residual.
The visit's own representation still reaches layer normalization. This applies
to both stacks for a single visit. Padded visits produce zero output.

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
