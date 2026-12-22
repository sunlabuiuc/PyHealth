pyhealth.models.SPESCNNTransformer
==================================

CNN Transformer for localising the seizure onset zone (SOZ) from single-pulse electrical stimulation (SPES) responses.
A 1D multi-scale ResNet embeds each recording channel independently, and an encoder-only Transformer with cross-channel attention and a learnable [CLS] token aggregates them to classify each electrode as SOZ or non-SOZ. A channel mask handles variable electrode counts across patients. Based on Norris et al., 2024 (`Machine Learning for Healthcare <https://proceedings.mlr.press/v252/norris24a.html>`_).

Model parameters:
 
- embedding_dim: int, default=16
- num_layers: int, default=2
- num_heads: int or None, default=None (embedding_dim // 8)
- dim_feedforward: int or None, default=None (4 * embedding_dim)
- dropout: float, default=0.46
- kernel_sizes: odd integers, default=(7, 15, 31)
- base_channels: int, default=8
- noise_std: float, default=0.1
- max_channel_dropout: float, default=0.5
- pos_weight: float or None, default=None

.. autoclass:: pyhealth.models.SPESCNNTransformer
    :members:
    :undoc-members:
    :show-inheritance:
 
.. autoclass:: pyhealth.models.SPESTokenEncoder
    :members:
    :undoc-members:
    :show-inheritance:
 
.. autoclass:: pyhealth.models.ResBlock1D
    :members:
    :undoc-members:
    :show-inheritance: