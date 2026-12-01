pyhealth.models.apex_gp
=======================

Overview
--------

APEx-GP forecasts how a binary classifier's AUROC would change with more
training data, using only a small pilot dataset. ``APExGP`` trains logistic
regression on nested pilot subsets (by default 60 to 360 samples), records the
test AUROC at each size and fits a Gaussian process to those points. The
forecast comes with a highest-density interval (95% by default).

``APExGP`` expects a ``SampleDataset`` with:

- exactly one input feature, a fixed-length numeric vector such as the output
  of :class:`~pyhealth.processors.BandPowerProcessor` or
  :class:`~pyhealth.processors.ViTEmbeddingProcessor`;
- exactly one binary label;
- a subject or patient ID on every sample (``group_key``, default
  ``"patient_id"``), so that train, validation and test never share a subject.

The training split must hold at least as many samples as the largest pilot
size, and every test split must contain both classes.

Call ``fit()`` instead of using ``Trainer.train()``, then
``predict_interval()``. Calling the model on a batch scores it with the
logistic regression trained on the largest pilot subset of the first seed. The
fitted GP is not saved in ``state_dict()``.

.. code-block:: python

    from pyhealth.models.apex_gp import APExGP

    model = APExGP(samples).fit()
    mean, lower, upper = model.predict_interval([720, 1440, 5000])

If you already have AUROCs measured at several training-set sizes,
``APExGPRegressor`` fits the Gaussian process to them directly:

.. code-block:: python

    from pyhealth.models.apex_gp import APExGPRegressor

    gp = APExGPRegressor().fit(
        [60, 94, 147, 230, 360], [0.62, 0.66, 0.69, 0.71, 0.73]
    )
    mean, lower, upper = gp.predict_interval([1000, 5000])

Full examples: ``examples/cxr/chestxray14_vit_apex_gp.py`` and
``examples/eeg/eegbci/eegbci_band_power_apex_gp.py``.

Paper: E. Harvey, W. Chen, D. M. Kent and M. C. Hughes,
`A Probabilistic Method to Predict Classifier Accuracy on Larger Datasets given
Small Pilot Data <https://arxiv.org/abs/2311.18025>`_, Machine Learning for
Health (ML4H), PMLR 225, 2023.

API Reference
-------------

.. autoclass:: pyhealth.models.apex_gp.APExGP
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.apex_gp.APExGPRegressor
    :members:
    :no-undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.apex_gp.APExGPPriors
    :members:
    :no-undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.apex_gp.APExGPHyperparameters
    :members:
    :no-undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.apex_gp.PilotResults
    :members:
    :no-undoc-members:
    :show-inheritance:
