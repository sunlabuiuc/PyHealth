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


MIMIC-III Clinical Benchmark
----------------------------

We extended the CaliForest evaluation to the MIMIC-III
in-hospital mortality prediction task using a simplified
clinical preprocessing pipeline.

Patient Cohort and Feature Extraction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The cohort was selected using the following criteria:

* First ICU stay per patient
* Age greater than 15 years
* ICU length of stay of at least 30 hours
* Laboratory measurements from the first 24 hours
* Hospital mortality as the binary prediction target
* Hospital discharge must occur at least 24 hours after ICU admission.

The processed cohort contained 27,853 samples, with
19,497 training samples and 8,356 test samples per split.

The preprocessing pipeline extracts 12 laboratory
measurements:

* Creatinine
* Potassium
* Sodium
* Hemoglobin
* White blood cell count
* Platelet count
* Lactate
* Bicarbonate
* Blood urea nitrogen
* Glucose
* Hematocrit
* Bilirubin

For each laboratory measurement, the mean, minimum,
maximum, and measurement count are calculated.

Age and gender are included as demographic features.
The pipeline produces up to 50 input features.
The maximum of 50 input features consists of 48 laboratory features
(12 laboratory measurements multiplied by 4 summary statistics)
and 2 demographic features (age and gender).

Missing laboratory measurement counts are set to zero when no measurements are recorded.
Missing mean, minimum, and maximum values are handled using median imputation.
The imputer is fitted on the training data only and
then applied to the test data to prevent data leakage.

Experimental Settings
~~~~~~~~~~~~~~~~~~~~~

* Number of trees: 100, 200, and 300
* Maximum depth: 10
* Minimum samples split: 3
* Minimum samples leaf: 1
* Alpha0: 100
* Beta0: 25
* Stratified training/test split: 70/30
* Random seeds: 0 through 9
* Evaluation metrics: AUROC and Brier score

Five model configurations were evaluated for each
tree setting.

.. note::

The reported MIMIC-III results were obtained before missing
laboratory measurement counts were changed from median
imputation to zero filling. The updated preprocessing
pipeline has been validated using synthetic unit tests,
but the full clinical experiments have not yet been repeated with this change.

MIMIC-III Results (300 Trees)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Model
     - AUROC (mean +/- SD)
     - Brier (mean +/- SD)
   * - RF-NoCal
     - 0.785112 +/- 0.005235
     - 0.088621 +/- 0.000511
   * - OOB-Iso
     - 0.784113 +/- 0.005568
     - 0.088324 +/- 0.000523
   * - CF-Iso
     - 0.784088 +/- 0.005562
     - 0.088322 +/- 0.000524
   * - OOB-Logit
     - 0.785112 +/- 0.005235
     - 0.089642 +/- 0.000660
   * - CF-Logit
     - 0.785112 +/- 0.005235
     - 0.089820 +/- 0.000698

Tree Sensitivity Analysis
~~~~~~~~~~~~~~~~~~~~~~~~~

Mean AUROC across 10 random seeds:

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Model
     - 100 Trees
     - 200 Trees
     - 300 Trees
   * - RF-NoCal
     - 0.782410
     - 0.784699
     - 0.785112
   * - OOB-Iso
     - 0.781545
     - 0.783781
     - 0.784113
   * - CF-Iso
     - 0.781569
     - 0.783815
     - 0.784088
   * - OOB-Logit
     - 0.782410
     - 0.784699
     - 0.785112
   * - CF-Logit
     - 0.782410
     - 0.784699
     - 0.785112

Mean Brier score across 10 random seeds:

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Model
     - 100 Trees
     - 200 Trees
     - 300 Trees
   * - RF-NoCal
     - 0.08885417
     - 0.08867168
     - 0.08862149
   * - OOB-Iso
     - 0.08862504
     - 0.08833564
     - 0.08832435
   * - CF-Iso
     - 0.08862588
     - 0.08833400
     - 0.08832172
   * - OOB-Logit
     - 0.08989531
     - 0.08969205
     - 0.08964158
   * - CF-Logit
     - 0.08995777
     - 0.08981415
     - 0.08982045

Clinical Results Discussion
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Isotonic calibration reduced the mean Brier score
compared with the uncalibrated random forest across
all three tree settings.

With 300 trees, CF-Iso achieved the lowest mean Brier
score of 0.088322, representing an improvement of
approximately 0.34% compared with RF-NoCal.

CF-Iso maintained similar discrimination performance,
with a mean AUROC of 0.784088 compared with 0.785112
for RF-NoCal.

Increasing the number of trees improved the mean AUROC
across all five model configurations.

However, the difference between weighted and unweighted
isotonic calibration was very small. Most of the observed
Brier score improvement appears to come from isotonic
calibration rather than Bayesian weighting.

Logistic calibration did not improve the Brier score
compared with the uncalibrated random forest in this
clinical experiment.

Statistical significance was not established.

Reproducing the MIMIC-III Experiments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Access to MIMIC-III requires authorization through
PhysioNet.

Run the preprocessing script and benchmark from the
PyHealth repository:

.. code-block:: bash

   python examples/preprocess_mimic3_califorest.py

   python examples/mimic3_califorest.py --trees 100 --seeds 10

   python examples/mimic3_califorest.py --trees 200 --seeds 10

   python examples/mimic3_califorest.py --trees 300 --seeds 10

The benchmark saves per-seed metrics, summary statistics,
and calibration plots in separate result directories
for each tree setting.

Raw MIMIC-III data and patient-level processed datasets
are not distributed with this contribution.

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
The MIMIC-III clinical benchmark uses a simplified
preprocessing pipeline with selected laboratory and
demographic features rather than the original
MIMIC-Extract pipeline.

Therefore, the clinical results are not directly
comparable to the numerical results reported in the
original paper.

The clinical evaluation is limited to in-hospital
mortality prediction. Other clinical prediction tasks
from the original paper were not evaluated.

The additional benefit of Bayesian weighting was small
in the MIMIC-III experiments. Statistical significance
and external clinical validation were not established.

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
