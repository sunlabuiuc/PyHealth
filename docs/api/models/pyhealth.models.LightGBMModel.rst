pyhealth.models.LightGBMModel
=============================

LightGBM trees using the existing :class:`~pyhealth.models.GradientBoostedTreeModel`
feature builder, output interface, Trainer evaluation, and checkpoint protocol.
Install from a checkout containing this integration:

.. code-block:: bash

    pip install -e ".[lightgbm]"

The extra is optional: importing PyHealth does not import LightGBM. Constructing
``LightGBMModel`` without it gives an installation hint.

.. code-block:: python

    from pyhealth.datasets import create_sample_dataset, get_dataloader
    from pyhealth.models import LightGBMModel
    from pyhealth.trainer import Trainer

    train = create_sample_dataset(
        [{"x": [float(i), i % 3], "los": float(30 + i)} for i in range(80)],
        {"x": "tensor"}, {"los": "regression"},
    )
    model = LightGBMModel(
        train, n_estimators=100, num_leaves=7,
        categorical_feature=[1], min_data_in_leaf=5,
    ).fit(train)
    trainer = Trainer(model=model, device="cpu", metrics=["mae", "mse"])
    trainer.save_ckpt("lightgbm.ckpt")
    # Given a separately prepared held-out dataset with the same processors:
    # scores = trainer.evaluate(get_dataloader(test, 64, shuffle=False))
    # rmse_hours = scores["mse"] ** 0.5

Protocol and supported behavior
-------------------------------

* Use ``model.fit(train_data, val_data=None)``, not ``Trainer.train``. The
  latter explicitly rejects tree models. Patient splitting and training-only
  processor fitting remain the caller's responsibility.
* Inherits fixed-width numeric features, multi-hot inputs and optional bag-of-codes
  features. The dense matrix is float32; identifiers should remain outside
  ``input_schema``. Input field order defines column order.
* Supports squared-error regression, binary and multiclass classification, and
  independent binary boosters for multilabel classification. Native objectives
  and links are fixed to keep raw margins compatible with PyHealth losses.
  ``forward`` returns ``logit`` and ``y_prob`` (regression predictions despite the
  name), plus ``loss`` and ``y_true`` for labeled batches.
* Numeric NaNs remain missing. Categorical columns must be explicitly listed as
  zero-based indices and already encoded using training-only vocabularies.
  NaN or negative integer codes mean missing; use -1 for unseen categories.
  No category vocabularies, scaling or imputation are learned by this model.
  Integer codes must fit exactly in the shared float32 matrix (absolute values below
  2**24). Feature-name dictionaries are for display, not categorical encoding.
* ``linear_tree=True`` is rejected because native TreeSHAP does not support it.
  DART with early stopping is rejected, including boosting aliases.
* Optional early stopping requires validation data and uses the first validation
  metric. Native prediction and checkpoint export use the best iteration.
  Default training uses a fixed number of rounds; no early stopping is implicit.
* ``Trainer.save_ckpt`` / ``load_ckpt`` use native LightGBM model text stored as
  uint8 tensors, retaining feature layout, custom feature names and categorical
  indices. They support ``torch.load(weights_only=True)``. Keep the fitted dataset
  processors separately: the model checkpoint does not include processor
  vocabularies/statistics. Constructor training hyperparameters are not restored
  for subsequent refitting; persist the experiment configuration separately.
* Exact native TreeSHAP implements the shared ``explain`` and ``mean_abs_shap``
  interfaces. Multiclass contributions are reshaped to the shared base layout.
* CPU threads default to one, suitable for the demo and for macOS installations
  loading both PyTorch and LightGBM OpenMP runtimes. Training matrices are held
  in memory. This integration does not add GPU orchestration or conformal methods.

ICU LOS example
---------------

See :doc:`../../examples/mimic4_icu_los_lightgbm` for the runnable
``examples/mimic4_icu_los_lightgbm.py`` entry point, three-configuration
comparison, matched 6/12/24-hour study, aggregate demo results and limitations.
The example is self-contained in this checkout and does not depend on the
separate CS598 project. No clinical data is distributed with it.

.. autoclass:: pyhealth.models.LightGBMModel
    :members: fit, forward, explain, build_feature_matrix, predict_numpy
    :show-inheritance:

Global feature importance is also inherited: ``model.mean_abs_shap(data)``
returns a dictionary mapping feature names to mean absolute native TreeSHAP
contributions, sorted largest first. It averages over outputs for multiclass
and multilabel tasks.
