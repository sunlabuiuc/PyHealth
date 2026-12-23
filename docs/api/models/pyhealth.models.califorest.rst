pyhealth.models.califorest
==========================

Overview
--------

CaliForest is a calibrated random forest model designed to
improve probabilistic predictions for healthcare applications.

The model uses out-of-bag (OOB) predictions to train a
calibration model without requiring a separate calibration
dataset.

This extension improves the existing PyHealth implementation
by incorporating Bayesian OOB variance weighting and providing
additional calibration configurations for ablation studies.

Reference
---------

Park, Y., and Ho, J. C. (2020).
CaliForest: Calibrated Random Forest for Health Data.
ACM Conference on Health, Inference, and Learning.

Paper:
https://joyceho.github.io/assets/pdf/paper/park-chil20.pdf

Original implementation:
https://github.com/yubin-park/califorest

Bayesian OOB Weighting
----------------------

For each training sample, the model calculates the mean and
variance of predictions from trees for which the sample was
out of bag.

The posterior parameters are calculated as:

.. math::

   \alpha_i = \alpha_0 + \frac{n_i}{2}

.. math::

   \beta_i = \beta_0 + \frac{n_i s_i^2}{2}

The calibration weight is:

.. math::

   w_i = \frac{\alpha_i}{\beta_i}

where:

* ``n_i`` is the number of OOB predictions.
* ``s_i^2`` is the variance of OOB predictions.
* ``alpha0`` is the prior shape parameter.
* ``beta0`` is set to 0.25 times ``alpha0``.

Samples with fewer than two OOB predictions are excluded
from calibration.

Samples with lower OOB prediction variance receive higher
weights when the OOB prediction count is held constant.

Calibration Options
-------------------

The following configurations are supported:

* ``calibration="none"``: Uncalibrated random forest.
* ``calibration="isotonic"``: Isotonic regression calibration.
* ``calibration="logistic"``: Logistic regression calibration.
* ``use_weights=True``: Bayesian-weighted OOB calibration.
* ``use_weights=False``: Unweighted OOB calibration.

Usage Example
-------------

.. code-block:: python

   from pyhealth.models import CaliForest

   model = CaliForest(
       dataset=train_dataset,
       n_estimators=300,
       max_depth=10,
       min_samples_split=3,
       min_samples_leaf=1,
       calibration="logistic",
       use_weights=True,
       alpha0=100.0,
       random_state=42,
   )

   model.fit(train_loader)

   batch = next(iter(test_loader))
   output = model(**batch)

   probabilities = output["y_prob"]

The example assumes that the training dataset and data loaders
have already been created.

Ablation Study
--------------

Five configurations were evaluated on the Wisconsin Breast
Cancer dataset and the synthetic Hastie dataset.

Experimental settings:

* Number of trees: 300
* Maximum depth: 10
* Minimum samples split: 3
* Minimum samples leaf: 1
* Alpha0: 100
* Beta0: 25
* Stratified training/test split: 70/30
* Random seeds: 0 through 9
* Polynomial feature expansion: degree 2
* Evaluation metrics: AUROC and Brier score

Breast Cancer Results
~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Model
     - AUROC (mean +/- SD)
     - Brier (mean +/- SD)
   * - RF-NoCal
     - 0.99268 +/- 0.00540
     - 0.02695 +/- 0.00609
   * - OOB-Iso
     - 0.98782 +/- 0.00771
     - 0.02807 +/- 0.00639
   * - CF-Iso
     - 0.98782 +/- 0.00771
     - 0.02804 +/- 0.00636
   * - OOB-Logit
     - 0.99268 +/- 0.00540
     - 0.02667 +/- 0.00637
   * - CF-Logit
     - 0.99268 +/- 0.00540
     - 0.02613 +/- 0.00629

Hastie Results
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Model
     - AUROC (mean +/- SD)
     - Brier (mean +/- SD)
   * - RF-NoCal
     - 0.98291 +/- 0.00247
     - 0.11089 +/- 0.00164
   * - OOB-Iso
     - 0.98268 +/- 0.00251
     - 0.05263 +/- 0.00375
   * - CF-Iso
     - 0.98268 +/- 0.00252
     - 0.05263 +/- 0.00374
   * - OOB-Logit
     - 0.98291 +/- 0.00247
     - 0.05338 +/- 0.00347
   * - CF-Logit
     - 0.98291 +/- 0.00247
     - 0.05240 +/- 0.00366

Discussion
~~~~~~~~~~

CF-Logit achieved the lowest mean Brier score on both
benchmark datasets while maintaining the same mean AUROC
as the uncalibrated random forest.

Compared with RF-NoCal, CF-Logit reduced the mean Brier
score by approximately 3.04% on Breast Cancer and
52.75% on Hastie.

Compared with unweighted logistic calibration, Bayesian
weighting reduced the mean Brier score by approximately
2.02% on Breast Cancer and 1.84% on Hastie.

The effect of Bayesian weighting on isotonic calibration
was minimal in these experiments.

These results suggest that the benefit of Bayesian weighting
may depend on the calibration method and dataset.
Statistical significance was not established.

Reproducing the Experiments
---------------------------

Run the following commands from the PyHealth repository:

.. code-block:: bash

   python examples/benchmark_classification_califorest.py --dataset breast_cancer --seeds 10 --trees 300

   python examples/benchmark_classification_califorest.py --dataset hastie --seeds 10 --trees 300

The experiment saves individual results and summary
statistics as CSV files in the ``califorest_results``
directory.

MIMIC-IV Integration
--------------------

The existing MIMIC-IV in-hospital mortality example was
successfully executed using the bundled demo dataset.

The processed dataset contained 13 samples with 27 features.
The pipeline successfully completed data loading, task
processing, model training, prediction, and evaluation.

Because the test set contained only three samples, the
demo results should not be interpreted as reliable evidence
of clinical prediction performance.

Limitations
-----------

This contribution provides a partial reproduction of
CaliForest's Bayesian OOB weighting approach.

The implementation uses scikit-learn's random forest
rather than the original custom tree ensemble.

The benchmark experiments use stratified data splitting.
The original MIMIC-III clinical experiments have not been
reproduced.

CaliForest is fitted using ``model.fit(train_loader)`` rather than
gradient-based ``Trainer.train()``.

The fitted random forest and calibrator are not saved in the
default PyTorch "state_dict". Standard Trainer checkpoints
cannot fully restore the fitted model.

Our logistic calibration uses L2 regularization by default,
while the original implementation does not use regularization.
Sample weights may also change the strength of regularization
and affect the results.

The default behavior has changed. When ``use_weights=True``,
CaliForest now uses Bayesian OOB weights instead of the
previous inverse-variance weights.


API Reference
-------------

.. autoclass:: pyhealth.models.califorest.CaliForest
   :members:
   :show-inheritance:
