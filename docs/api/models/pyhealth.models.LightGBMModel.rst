pyhealth.models.LightGBMModel
=============================

Gradient-boosted trees (LightGBM) on fixed-width tensor features, built on
:class:`~pyhealth.models.GradientBoostedTreeModel` like
:class:`~pyhealth.models.XGBoostModel`. It is the third classifier of the RASC
value set completion paper (`Mukherjee et al., 2026
<https://arxiv.org/abs/2604.14616>`_), next to
:class:`~pyhealth.models.RASCMLP` and :class:`~pyhealth.models.RASCCrossEncoder`,
but works with any task whose inputs have a fixed width.

Install LightGBM first:

.. code-block:: bash

    pip install lightgbm

.. code-block:: python

    from pyhealth.datasets import VSACDataset, get_dataloader
    from pyhealth.models import LightGBMModel
    from pyhealth.tasks import ValueSetCompletion
    from pyhealth.trainer import Trainer

    vsac = VSACDataset(root="vsac_data")
    # "vsac_index" is the folder written by pyhealth.tasks.build_retrieval_index.
    train, val, test = vsac.set_task(
        ValueSetCompletion("vsac_index", k=10), split=vsac.manifest_split()
    )
    model = LightGBMModel(
        train,
        n_estimators=500,
        learning_rate=0.05,
        scale_pos_weight="balanced",   # negatives / positives, like the paper's weighted loss
        early_stopping_rounds=20,
        eval_metric="average_precision",
    )
    model.fit(get_dataloader(train, 2048), get_dataloader(val, 2048))
    Trainer(model=model).evaluate(get_dataloader(test, 2048))

Things to know:

- ``Trainer.train`` raises a ``TypeError`` for this model: fit it with
  ``model.fit``.
- **Memory.** The training matrix is held in memory as dense float32. The full
  RASC benchmark (about 4.0M training pairs by 1,545 columns) needs about
  25 GB; train on a subset of value sets on smaller machines.
- **Checkpoints.** The fitted trees are saved in LightGBM's text format inside
  ``state_dict``, so ``Trainer.save_ckpt`` and ``load_ckpt`` work, and an
  early-stopped model saves only its best iteration.

Example: ``examples/vsac_value_set_completion_extended_lightgbm.py``.

.. autoclass:: pyhealth.models.LightGBMModel
    :members: fit, forward, explain, mean_abs_shap, build_feature_matrix, predict_numpy
    :show-inheritance:
