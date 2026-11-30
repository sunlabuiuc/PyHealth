pyhealth.tasks.sleep_apnea_ablations
====================================

Corrupt :class:`~pyhealth.tasks.SleepApneaDetection` windows one modality at
a time: drop a modality, blank random segments of it (as when a wearable
loses contact), add Gaussian noise at a chosen signal-to-noise ratio, or
shuffle its segments in time. The ablations work on batches, between the data
loader and the model, so the dataset is not processed again for each
experiment. Pass a seeded :class:`torch.Generator` and iterate an unshuffled
loader to reproduce a corrupted test set exactly.

.. code-block:: python

    import torch
    from pyhealth.tasks import SleepApneaDetection
    from pyhealth.tasks.sleep_apnea_ablations import AddNoise, MaskSegments

    task = SleepApneaDetection(modalities=["spo2", "ecg"])
    wearable = MaskSegments(task, ["spo2", "ecg"], missing_ratio=0.2)
    generator = torch.Generator().manual_seed(0)
    for batch in test_loader:
        batch["signal"] = wearable(batch["signal"], generator)
        output = model(**batch)

Both ECG channels (R-R interval and R-peak amplitude) come from one sensor,
so they are always corrupted together.

:class:`~pyhealth.tasks.sleep_apnea_ablations.DropModalities` and
:class:`~pyhealth.tasks.sleep_apnea_ablations.MaskSegments` take a
``fill_value``: one number (default 0), or one value per channel of
``task.channel_names``. The task keeps channels in their own units, so 0 is
far outside the range of some channels (SpO2 is near 97). Pass each channel's
training mean to make a removed channel look average to the model, for
example the statistics :class:`~pyhealth.models.ApneaTransformer` stores:

.. code-block:: python

    fill = model.normalization.mean.reshape(-1)  # one value per channel
    drop_spo2 = DropModalities(task, ["spo2"], fill_value=fill)

References
----------

Fayyaz, H., Strang, A. and Beheshti, R. `Bringing At-home Pediatric Sleep
Apnea Testing Closer to Reality: A Multi-modal Transformer Approach
<https://proceedings.mlr.press/v219/fayyaz23a.html>`_. Proceedings of the
Machine Learning for Healthcare Conference, PMLR 219:167-185, 2023.

.. autoclass:: pyhealth.tasks.sleep_apnea_ablations.SignalAblation
    :members: __call__

.. autoclass:: pyhealth.tasks.sleep_apnea_ablations.DropModalities
    :show-inheritance:

.. autoclass:: pyhealth.tasks.sleep_apnea_ablations.MaskSegments
    :show-inheritance:

.. autoclass:: pyhealth.tasks.sleep_apnea_ablations.AddNoise
    :show-inheritance:

.. autoclass:: pyhealth.tasks.sleep_apnea_ablations.PermuteTime
    :show-inheritance:

.. autoclass:: pyhealth.tasks.sleep_apnea_ablations.ComposeAblations
    :members: __call__
