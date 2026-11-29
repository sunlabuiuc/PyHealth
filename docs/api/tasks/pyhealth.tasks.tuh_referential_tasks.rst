pyhealth.tasks.tuh_referential_tasks
====================================

Variants of the Temple University EEG tasks that keep the 23 referential
channels of each recording instead of deriving 16 bipolar channels. Filtering,
resampling, windowing and labels are those of
:class:`~pyhealth.tasks.temple_university_EEG_tasks.EEGAbnormalTUAB` and
:class:`~pyhealth.tasks.temple_university_EEG_tasks.EEGEventsTUEV`.

The 23 channels are, in order: FP1, FP2, F3, F4, C3, C4, P3, P4, O1, O2, F7,
F8, T3, T4, T5, T6, A1, A2, FZ, CZ, PZ, T1, T2
(``TUH_REFERENTIAL_CHANNELS``). This is the montage of the LaBraM
fine-tuning: pass ``TUH_REFERENTIAL_CHANNELS`` as the ``ch_names`` of
:class:`~pyhealth.models.LaBraM`.

.. autoclass:: pyhealth.tasks.tuh_referential_tasks.EEGAbnormalTUABReferential
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.tasks.tuh_referential_tasks.EEGEventsTUEVReferential
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.tuh_referential_tasks.select_referential_channels

.. autofunction:: pyhealth.tasks.tuh_referential_tasks.missing_referential_channels

.. autodata:: pyhealth.tasks.tuh_referential_tasks.TUH_REFERENTIAL_CHANNELS
    :no-value:
