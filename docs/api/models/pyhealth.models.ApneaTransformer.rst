pyhealth.models.ApneaTransformer
================================

Overview
--------

ApneaTransformer detects apnea or hypopnea in a 30 second window of a
pediatric sleep study. It takes the ``signal`` of
:class:`~pyhealth.tasks.SleepApneaDetection`: one channel per modality (EOG,
EEG, airflow, SpO2, CO2) plus the R-R interval and R-peak amplitude derived
from the ECG, or any subset of them. It works with
:class:`~pyhealth.datasets.NCHSleepDataset` and
:class:`~pyhealth.datasets.CHATDataset`.

The window is standardized per channel, cut into equal patches in time (30
patches of one second by default), and each patch, all channels together, is
projected to an embedding. A transformer encoder runs over the sequence of
patches, and a small head maps the flattened result to one logit.

Inputs and outputs
------------------

- ``signal``: ``(batch, num_channels, signal_length)``. ``num_channels`` and
  ``signal_length`` are read from the first window of the dataset unless they
  are given, so any modality subset of the task works.
- ``label``: binary; ``forward`` returns ``logit`` and ``y_prob`` of shape
  ``(batch, 1)``, plus ``loss`` and ``y_true`` when the label is present.

Normalization
-------------

The task keeps each channel in its own unit (EEG in microvolts, SpO2 near
97%, R-R intervals near 0.6 s). The model computes each channel's mean and
standard deviation once, from the dataset it is built from, and stores them
as buffers, so they are saved and loaded with the weights. Build the model
from the training split so that no test window shapes them.
``max_normalization_windows`` (default 10,000) caps how many evenly spaced
windows are read, and ``normalize_input=False`` turns the step off.

Missing modalities
------------------

The channels are mixed in the first projection, so the model has no
mechanism of its own for a missing modality: a missing channel has to be
filled in. :mod:`pyhealth.tasks.sleep_apnea_ablations` drops, masks, adds
noise to or shuffles chosen modalities at training or test time, filling
dropped channels with the training mean so they look average to the model.

Usage
-----

.. code-block:: python

    from pyhealth.datasets import CHATDataset, get_dataloader, split_by_patient
    from pyhealth.models import ApneaTransformer
    from pyhealth.tasks import SleepApneaDetection
    from pyhealth.trainer import Trainer

    dataset = CHATDataset(root="/path/to/chat", cache_dir="/path/to/cache")
    samples = dataset.set_task(SleepApneaDetection(modalities=["spo2", "ecg"]))
    train, val, test = split_by_patient(samples, [0.6, 0.2, 0.2], seed=598)

    model = ApneaTransformer(train)  # 3 channels, statistics from train
    trainer = Trainer(model=model, metrics=["roc_auc", "pr_auc", "f1"])
    trainer.train(
        train_dataloader=get_dataloader(train, batch_size=64, shuffle=True),
        val_dataloader=get_dataloader(val, batch_size=64),
        epochs=10,
        monitor="roc_auc",
    )

``examples/sleep_apnea/nsrr_nch_sleep_apnea_detection_apnea_transformer.py`` and
``examples/sleep_apnea/nsrr_chat_sleep_apnea_detection_apnea_transformer.py`` train the
model on different modality sets and test it with each modality missing.
``examples/sleep_apnea/train_eval.py`` trains and evaluates one
configuration, and ``examples/sleep_apnea/run_ablations.py`` scores it on
corrupted test windows. All of them run on synthetic studies without data
access (see ``examples/sleep_apnea/README.md``).

References
----------

Fayyaz, H., Strang, A. and Beheshti, R. `Bringing At-home Pediatric Sleep
Apnea Testing Closer to Reality: A Multi-modal Transformer Approach
<https://proceedings.mlr.press/v219/fayyaz23a.html>`_. Proceedings of the
Machine Learning for Healthcare Conference, PMLR 219:167-185, 2023.

API reference
-------------

.. autoclass:: pyhealth.models.ApneaTransformer
    :members:
    :show-inheritance:

.. autoclass:: pyhealth.models.apnea_transformer.ChannelNormalization
    :members:
    :show-inheritance:

.. autoclass:: pyhealth.models.apnea_transformer.PatchEmbedding
    :members:
    :show-inheritance:

.. autoclass:: pyhealth.models.apnea_transformer.ApneaTransformerEncoder
    :members:
    :show-inheritance:

.. autoclass:: pyhealth.models.apnea_transformer.ApneaClassificationHead
    :members:
    :show-inheritance:
