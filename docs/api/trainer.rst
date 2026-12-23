Trainer
=======

:class:`~pyhealth.trainer.Trainer` handles the PyTorch training loop for you.
Rather than writing your own epoch loop, loss backward pass, optimizer step,
and metric evaluation, you hand the Trainer your model and data loaders and
let it manage the details — including early stopping when validation
performance plateaus and automatic reloading of the best checkpoint at the end.

A Typical Training Run
-----------------------

Here is what a full training setup looks like. The data loaders come from
``get_dataloader()`` in :mod:`pyhealth.datasets`, which knows how to work with
PyHealth's LitData caching format:

.. code-block:: python

    from pyhealth.trainer import Trainer
    from pyhealth.datasets import get_dataloader

    train_loader = get_dataloader(train_ds, batch_size=32, shuffle=True)
    val_loader   = get_dataloader(val_ds,   batch_size=32, shuffle=False)
    test_loader  = get_dataloader(test_ds,  batch_size=32, shuffle=False)

    trainer = Trainer(
        model=model,
        metrics=["roc_auc_macro", "pr_auc_macro", "f1_macro"],
        device="cuda",
    )

    trainer.train(
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        test_dataloader=test_loader,
        epochs=50,
        monitor="roc_auc_macro",
        monitor_criterion="max",
        patience=10,
    )

    scores = trainer.evaluate(test_loader)
    # {'roc_auc_macro': 0.85, 'pr_auc_macro': 0.79, 'f1_macro': 0.72, 'loss': 0.31}

Setting Up the Trainer
-----------------------

``Trainer(model, metrics=None, device=None, enable_logging=True, output_path=None, exp_name=None)``

- **model** — your instantiated PyHealth model.
- **metrics** — the metric names you want computed at validation and test time
  (e.g. ``["roc_auc_macro", "f1_macro"]``). See :doc:`metrics` for the full
  list of supported strings.
- **device** — ``"cuda"`` or ``"cpu"``; defaults to auto-detecting a GPU.
- **enable_logging** — when enabled, the Trainer creates a timestamped folder
  under ``output_path`` with a ``log.txt`` and model checkpoints.
- **output_path** / **exp_name** — where and how to name the output folder.

Controlling the Training Loop
------------------------------

``trainer.train()`` accepts these key arguments beyond the data loaders:

- **epochs** — the maximum number of training epochs.
- **optimizer_class** / **optimizer_params** — which optimizer to use and how
  to configure it. Defaults to ``Adam`` with a learning rate of ``1e-3``.
- **weight_decay** — L2 regularisation strength. Default ``0.0``.
- **max_grad_norm** — if set, clips gradients to this norm before each update,
  which can help stabilise training on noisy medical data.
- **monitor** / **monitor_criterion** — the metric to watch on the validation
  set (e.g. ``"roc_auc_macro"``) and whether higher is better (``"max"``) or
  lower is better (``"min"``). The Trainer saves a checkpoint whenever this
  metric improves.
- **patience** — how many epochs without improvement to wait before stopping
  early.
- **load_best_model_at_last** — when ``True`` (the default), the Trainer
  restores the best checkpoint at the end of training rather than keeping the
  weights from the final epoch.

Getting the Test Scores
------------------------

``trainer.train()`` prints test scores to the console when a
``test_dataloader`` is provided, but it does not return them as a Python
object. To capture results for downstream use, call ``evaluate()`` separately:

.. code-block:: python

    scores = trainer.evaluate(test_loader)
    # scores is a plain dict, e.g. {'roc_auc_macro': 0.85, 'loss': 0.31}

    import json
    with open("results.json", "w") as f:
        json.dump(scores, f, indent=2)

Training in Stages
------------------

Some models are trained in more than one stage, e.g. contrastive pretraining
and then fine-tuning on labels. Name the stage in ``train()``, which passes it
to the model's ``set_stage``:

.. code-block:: python

    trainer = Trainer(model=model)  # e.g. MultiViewContrastiveTimeSeriesModel
    trainer.train(train_loader, epochs=2, stage="pretrain")
    trainer.train(train_loader, val_loader, epochs=20, stage="finetune",
                  monitor="accuracy")

- The model defines the valid stage names (see its documentation). A model
  without ``set_stage`` raises a ``TypeError``.
- While pretraining, a model has no label to predict: ``evaluate()`` returns
  only the loss, so monitor ``"loss"`` with ``monitor_criterion="min"``, and
  ``inference()`` returns ``None`` for the labels and predictions.
- Checkpoints are named after the stage (``pretrain_last.ckpt``,
  ``finetune_best.ckpt``), so one stage never restores another stage's weights.
- Without ``stage``, the model's stage is left as it is.

Reproducible Runs
-----------------

On CPU, one seed makes a training run bit-for-bit reproducible, in the same
process or a new one:

.. code-block:: python

    import torch
    from pyhealth.datasets import get_dataloader

    torch.manual_seed(42)        # or pyhealth.utils.set_seed(42)
    train_loader = get_dataloader(train_ds, batch_size=64, shuffle=True)
    model = RNN(dataset=train_ds)
    Trainer(model=model).train(train_loader, val_loader, epochs=10, monitor="pr_auc")

How the pieces fit:

- **Shuffle order** belongs to each loader. ``get_dataloader(..., shuffle=True)``
  draws its seed from torch's generator when it is created (or takes
  ``seed=...``), and each epoch gets a new order derived from that seed and
  the epoch number. Shuffling never touches Python's, NumPy's or torch's
  global random state, and works the same for in-memory and disk-backed
  datasets.
- **Model initialization** uses torch's generator, as usual.
- **Cache writes** (``set_task``, ``create_sample_dataset(in_memory=False)``)
  leave the global random state as it was, so a run behaves the same whether
  or not the cache already existed. PyHealth never seeds the global
  generators itself; ``pyhealth.utils.set_seed`` is the only place, and only
  when you call it.
- **The best epoch** is restored at the end of ``train`` when ``monitor`` is
  set, with or without logging. Without an output directory
  (``enable_logging=False``) the best weights are kept as a CPU copy in
  memory; pass ``keep_best_in_memory=False`` to skip that copy for very large
  models (the last epoch's weights are then kept, with a warning).

On GPU, some kernels are non-deterministic. For bit-identical GPU runs also
call ``torch.use_deterministic_algorithms(True)``, set
``torch.backends.cudnn.benchmark = False`` and the environment variable
``CUBLAS_WORKSPACE_CONFIG=:4096:8``. These are process-wide settings that can
slow training, so PyHealth leaves them to you.

API Reference
-------------

.. autoclass:: pyhealth.trainer.Trainer
    :members:
    :undoc-members:
    :show-inheritance:
