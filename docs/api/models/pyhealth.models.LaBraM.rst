pyhealth.models.LaBraM
======================

Overview
--------

LaBraM (Large Brain Model) is an EEG foundation model pre-trained on about
2,500 hours of recordings. Each channel is cut into one-second patches; a
patch is encoded by a small temporal convolution, receives the embedding of
its electrode and of its position in time, and all patches go through a
transformer. Because electrodes are identified by name, the same weights
accept any montage made of the electrodes in
``pyhealth.models.labram.LABRAM_CHANNELS``: pass their names as ``ch_names``.

This class is the fine-tuning encoder with a linear classification head. It
loads the weights released by the authors (``labram-base.pth``, LaBraM-Base)
with :meth:`~pyhealth.models.LaBraM.load_pretrained_weights`. The neural
tokenizer and the masked pre-training are not included.

Inputs are 200 Hz signals in microvolts, of at most 16 seconds. The authors
fine-tune on TUAB and TUEV with 23 referential channels, which
:class:`~pyhealth.tasks.tuh_referential_tasks.EEGAbnormalTUABReferential` and
:class:`~pyhealth.tasks.tuh_referential_tasks.EEGEventsTUEVReferential` provide.

``examples/eeg/eeg_models/labram_tuh_finetuning.py`` fine-tunes the released
weights on TUAB or TUEV, and
``examples/eeg/eeg_models/labram_parity_check.py`` compares this
implementation with the official one on those weights.

Paper: W.-B. Jiang, L.-M. Zhao, B.-L. Lu, `Large Brain Model for Learning
Generic Representations with Tremendous EEG Data in BCI
<https://openreview.net/forum?id=QzTpTRVtrP>`_, ICLR 2024. Official code:
https://github.com/935963004/LaBraM (MIT License).

API Reference
-------------

.. autoclass:: pyhealth.models.LaBraM
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.labram.LaBraMEncoder
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.models.labram.channel_indices

.. autofunction:: pyhealth.models.labram.load_labram_state_dict

.. autodata:: pyhealth.models.labram.LABRAM_CHANNELS
    :no-value:
