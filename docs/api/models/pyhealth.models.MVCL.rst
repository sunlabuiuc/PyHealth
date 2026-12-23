pyhealth.models.MultiViewContrastive
====================================

Multi-view contrastive learning (MVCL) for domain adaptation of medical time
series, after `Oh and Bui (2025) <https://arxiv.org/abs/2506.22393>`_. An
encoder is pretrained on a source domain without labels, then fine-tuned on a
smaller labeled target domain.

- :class:`~pyhealth.models.MultiViewContrastiveTimeSeriesModel` is the paper's
  model: Transformer encoders for the time (``xt``), derivative (``xd``) and
  frequency (``xf``) views of a signal.
  :class:`~pyhealth.tasks.MVCLTrainingSleepEEG` and
  :func:`~pyhealth.tasks.pt_file_to_sample_dataset` produce these views.
- :class:`~pyhealth.models.MultiViewContrastiveModel` takes any number of
  views with your own encoders, projections and augmentations.

The two models differ in one layer. The time-series model follows the authors'
code, whose shared attention layer attends over the time steps of each view.
The generic model follows the paper's text (Section 3.4) and attends across the
views at each time step.

Both have two stages (see :doc:`../trainer`): ``"pretrain"`` optimizes the
NT-Xent loss between each sample and its augmented copy, and ``"finetune"`` adds
the label loss and a prediction head.

Pretrain on one domain, finetune another
----------------------------------------

The two domains usually have different classes, so build one model per dataset
and copy the encoder across with ``load_pretrained_encoder``; everything except
the prediction head is copied.

.. code-block:: python

    from pyhealth.datasets import SleepEDFDataset, get_dataloader
    from pyhealth.models import MultiViewContrastiveTimeSeriesModel
    from pyhealth.tasks import MVCLTrainingSleepEEG, pt_file_to_sample_dataset
    from pyhealth.trainer import Trainer

    # source domain: sleep EEG, labels unused
    sleep = SleepEDFDataset(root="/path/to/sleep-edf")
    source = sleep.set_task(MVCLTrainingSleepEEG())
    source_model = MultiViewContrastiveTimeSeriesModel(source)
    Trainer(model=source_model).train(
        get_dataloader(source, batch_size=128, shuffle=True),
        epochs=2,
        stage="pretrain",
    )

    # target domain: seizure detection, TF-C ``.pt`` files
    train = pt_file_to_sample_dataset("/path/to/Epilepsy/train.pt")
    test = pt_file_to_sample_dataset(
        "/path/to/Epilepsy/test.pt",
        normalize_like="/path/to/Epilepsy/train.pt",  # use training statistics
    )
    model = MultiViewContrastiveTimeSeriesModel(train)
    model.load_pretrained_encoder(source_model)
    trainer = Trainer(model=model, metrics=["accuracy", "f1_macro"])
    trainer.train(
        get_dataloader(train, batch_size=16, shuffle=True),
        epochs=100,
        optimizer_params={"lr": 1e-3},
        weight_decay=1e-5,
        stage="finetune",
    )
    print(trainer.evaluate(get_dataloader(test, batch_size=128)))

API Reference
-------------

.. autoclass:: pyhealth.models.MultiViewContrastiveTimeSeriesModel
    :members:
    :undoc-members:
    :show-inheritance:
    :inherited-members: Module

.. autoclass:: pyhealth.models.MultiViewContrastiveModel
    :members:
    :undoc-members:
    :show-inheritance:
    :inherited-members: Module
