pyhealth.models.WatchSleepNet
=============================

Implementation of WatchSleepNet sleep staging model from Wang et al., "WatchSleepNet: A Novel Model and Pretraining Approach for
Advancing Sleep Staging with Smartwatches" CHIL 2025 (PMLR 287). 

.. autoclass:: pyhealth.models.WatchSleepNet
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.CausalTemporalBlock
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.ResidualBlock1d
    :members:
    :undoc-members:
    :show-inheritance:

Residual attention ablation
---------------------------

The optional ``residual_attention=True`` setting adds the recurrent
features to the multi-head attention output before classification.
The default is ``False``, preserving the original attention behavior.
This extension requires ``use_attention=True`` and introduces no
additional trainable parameters.

To compare standard and residual attention, keep the dataset, model
dimensions, patient splits, training settings and random seeds fixed,
and change only ``residual_attention``.

Batching limitation
-------------------

Use equal-length epoch sequences within each batch, as produced by
``SleepStagingDREAMT``. Variable-length padded batches are not supported.
Padding can affect CNN BatchNorm statistics during training and temporal
features produced by the bidirectional LSTM or attention.

The ``ignore_index`` setting excludes labels from the loss; it is not
a sequence padding mask. Real epochs with ignored labels remain part
of the temporal input.
