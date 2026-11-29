SHHS multimodal sleep staging
=============================

A missing-modality-aware sleep-staging task that builds on ``NSRRSleepDataset`` and supports
SHHS EDF recordings with NSRR scored-event or Profusion XML annotations. The task provides 
fixed-shape physiological signals, four-class sleep-stage labels, and explicit modality availability 
masks. For modality masking experiments, use the default task configuration and apply the masking 
utilities to the resulting batches. The reference is Carter and Tarassenko (2024),
`wav2sleep <https://arxiv.org/abs/2411.04644>`_.

Metadata preparation
--------------------

For a dedicated SHHS1 data directory containing NSRR scored-event
annotations, prepare the metadata before initializing the dataset.
Metadata preparation is only needed when creating or refreshing
the metadata CSV. Use ``overwrite=True`` to explicitly replace
existing metadata.

.. autofunction:: pyhealth.tasks.shhs_multimodal_sleep_staging.prepare_shhs_metadata

Sleep staging task
------------------

.. autoclass:: pyhealth.tasks.shhs_multimodal_sleep_staging.SHHSMultimodalSleepStaging
   :members:
   :undoc-members:
   :show-inheritance:

Masking utilities
-----------------

.. automodule:: pyhealth.tasks.shhs_multimodal_masking
   :members: sample_input_mask, collate_shhs_epochs, apply_modality_mask
   :undoc-members:
   :show-inheritance:
