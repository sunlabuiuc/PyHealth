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

Use the time-series model for the time, derivative and frequency views of one
signal. Use the generic model for signals recorded together, such as ECG and PPG,
where a position is the same moment in every view. In ``xt`` and ``xf`` it is not:
one is indexed by time, the other by frequency.

Both have two stages, chosen with ``set_stage``: ``"pretrain"`` optimizes the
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
    source = sleep.set_task(MVCLTrainingSleepEEG(subjects=range(20)))
    source_model = MultiViewContrastiveTimeSeriesModel(source)
    source_model.set_stage("pretrain")
    Trainer(model=source_model, exp_name="pretrain").train(
        get_dataloader(source, batch_size=128, shuffle=True),
        epochs=2,
    )

    # target domain: seizure detection, TF-C ``.pt`` files
    train = pt_file_to_sample_dataset("/path/to/Epilepsy/train.pt")
    test = pt_file_to_sample_dataset(
        "/path/to/Epilepsy/test.pt",
        normalize_like="/path/to/Epilepsy/train.pt",  # use training statistics
    )
    model = MultiViewContrastiveTimeSeriesModel(train)
    model.load_pretrained_encoder(source_model)
    model.set_stage("finetune")
    trainer = Trainer(
        model=model, metrics=["accuracy", "f1_macro"], exp_name="finetune"
    )
    trainer.train(
        get_dataloader(train, batch_size=16, shuffle=True),
        epochs=100,
        optimizer_params={"lr": 1e-3},
        weight_decay=1e-5,
    )
    print(trainer.evaluate(get_dataloader(test, batch_size=128)))

Results on Epilepsy
-------------------

The time-series model fine-tuned on Epilepsy, on PyTorch 2.13 (mean ± standard
deviation over 10 fine-tuning seeds, one pretraining run per row). Both
pretraining runs used 371,055 windows for 10 epochs:

=========================================  ============  ============  ============
Pretraining data                           Accuracy      Macro-F1      AUROC
=========================================  ============  ============  ============
Raw Sleep-EDF, ``MVCLTrainingSleepEEG``    93.7 ± 0.8    90.3 ± 1.0    97.5 ± 0.3
TF-C ``.pt`` file                          93.3 ± 0.9    89.9 ± 1.2    97.4 ± 0.6
None (random initialization)               92.2 ± 1.5    88.8 ± 1.7    97.9 ± 0.1
Paper, pretrained (up to 200 epochs)       95.6 ± 0.2    93.1 ± 0.3
Paper, random initialization               94.8 ± 0.4    92.0 ± 0.4
=========================================  ============  ============  ============

The fine-tuning settings were searched separately for each row, over the same 24
candidates (learning rate, weight decay, schedule, batch size, contrastive weight
and encoder learning rate), by cross-validation on the 80 training and validation
samples. The test split was not used for the search.

Pretraining gave 1.1 to 1.5 points more accuracy than random initialization, but
a slightly lower AUROC and no better cross-validation loss, so this is not clear
evidence that 10 epochs of pretraining help. Epilepsy leaves little room for it: in
the paper pretraining adds 0.8 points of accuracy. Compare against a randomly
initialized model before relying on a short pretraining run.

The raw windows are a random subset of subjects 0 to 19, without the wake before
and after sleep (see :class:`~pyhealth.tasks.MVCLTrainingSleepEEG`).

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
