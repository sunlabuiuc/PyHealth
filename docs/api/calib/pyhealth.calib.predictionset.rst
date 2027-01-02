pyhealth.calib.predictionset
===================================

Prediction set constructors that provide set-valued predictions with statistical
coverage guarantees. These methods are based on conformal prediction and related
techniques for uncertainty quantification.

These methods support binary and multiclass classification, except ``FavMac``,
which supports multilabel classification. Binary models retain ``y_prob`` with
shape ``(N, 1)`` and return ``y_predset`` with shape ``(N, 2)`` for labels 0 and 1.
A predictor built on a binary model wraps it, so its ``state_dict`` keys carry an
extra ``model.`` prefix compared with the raw model's. A custom ``SetPredictor``
needs to implement ``_predict()`` rather than override ``forward()`` to support
binary models.
Score these sets with :func:`pyhealth.metrics.binary_metrics_fn`; see
``examples/conformal_label_binary.py`` for a complete example.

``BaseConformal``, ``LABEL``, ``ClusterLabel``, ``CovariateLabel``,
``LabelShift``, ``RC3P``, ``NeighborhoodLabel``, and
``GroupConditionalConformal`` all accept a ``score_type`` argument selecting the
nonconformity/conformity score used for calibration and set construction:
``"threshold"`` (the default, unchanged from prior releases),
``"aps"`` (Adaptive Prediction Sets, Romano, Sesia, and Candes 2020), which
adapts the prediction set size to the model's per-input confidence,
``"raps"`` (Regularized Adaptive Prediction Sets, Angelopoulos et al. 2021),
which adds a penalty for low-ranked classes and takes hyperparameters
``raps_lambda`` (default 0.1) and ``raps_kreg`` (default 1),
``"saps"`` (Sorted Adaptive Prediction Sets, Huang et al. 2024), which only
uses each row's maximum probability and takes a ranking-weight
hyperparameter ``saps_lambda`` (default 0.1), ``"topk"`` (the top-k sets of
Angelopoulos et al. 2021), which only uses the rank of each class, or
``"margin"`` (Papadopoulos, Vovk, and Gammerman 2007's nonconformity measure for
neural-network classifiers: how far the strongest competing class is ahead of
class ``k``). Every class here that takes a ``score_type`` accepts all of them.
See
:mod:`pyhealth.calib.predictionset.scores` for the exact score formulas.
``SCRIB`` and ``FavMac`` are not included since their calibration
procedures aren't a score-then-quantile pattern.

Available Methods
-----------------

.. autosummary::
   :nosignatures:

   pyhealth.calib.predictionset.BaseConformal
   pyhealth.calib.predictionset.OrdinalAPS
   pyhealth.calib.predictionset.AdaptiveConformalInference
   pyhealth.calib.predictionset.NexCP
   pyhealth.calib.predictionset.SPCI
   pyhealth.calib.predictionset.CauseSetConformal
   pyhealth.calib.predictionset.ConditionalCalibration
   pyhealth.calib.predictionset.LABEL
   pyhealth.calib.predictionset.AgACI
   pyhealth.calib.predictionset.ConformalPID
   pyhealth.calib.predictionset.DynamicallyTunedACI
   pyhealth.calib.predictionset.PACConformal
   pyhealth.calib.predictionset.MCDropout
   pyhealth.calib.predictionset.DeepEnsemble
   pyhealth.calib.predictionset.ConformalMaskDilation
   pyhealth.calib.predictionset.SCRIB
   pyhealth.calib.predictionset.CalibratedMassSet
   pyhealth.calib.predictionset.CALIBRATORS
   pyhealth.calib.predictionset.venn_abers_pair
   pyhealth.calib.predictionset.FavMac
   pyhealth.calib.predictionset.ConformalRiskControl
   pyhealth.calib.predictionset.CovariateLabel
   pyhealth.calib.predictionset.LearnThenTest
   pyhealth.calib.predictionset.LearnThenTestDDI
   pyhealth.calib.predictionset.CoDrug
   pyhealth.calib.predictionset.KMMCP
   pyhealth.calib.predictionset.LabelShift
   pyhealth.calib.predictionset.SelectiveLTT
   pyhealth.calib.predictionset.RC3P
   pyhealth.calib.predictionset.ClusterLabel
   pyhealth.calib.predictionset.FixedThreshold
   pyhealth.calib.predictionset.FixedTopK
   pyhealth.calib.predictionset.FullSet
   pyhealth.calib.predictionset.TrivialRandomized
   pyhealth.calib.predictionset.NeighborhoodLabel
   pyhealth.calib.predictionset.GroupConditionalConformal
   pyhealth.calib.predictionset.RLCP

BaseConformal (Standard "Naive" Split Conformal Prediction)
--------------------------------------------------------------

.. note::

   ``BaseConformal`` and ``LABEL`` share the same split-conformal calibration
   (Vovk, Gammerman, and Shafer 2005) and the same default score,
   ``"threshold"`` (``1 - p(true class)``, Sadinle, Lei, and Wasserman 2019).
   ``score_type="margin"`` (``max_{j!=k} p(j) - p(k)``, Papadopoulos, Vovk, and
   Gammerman 2007) is also accepted by every class that takes a ``score_type``.
   Coverage does not depend on the score; only the set sizes change.

.. autoclass:: pyhealth.calib.predictionset.BaseConformal
   :members:
   :undoc-members:
   :show-inheritance:

OrdinalAPS
----------

.. autoclass:: pyhealth.calib.predictionset.OrdinalAPS
   :members:
   :show-inheritance:

LABEL (Least Ambiguous Set-valued Classifier)
----------------------------------------------

.. autoclass:: pyhealth.calib.predictionset.LABEL
   :members:
   :undoc-members:
   :show-inheritance:

DeepEnsemble
------------

.. autoclass:: pyhealth.calib.predictionset.DeepEnsemble
   :members:
   :show-inheritance:

ConformalMaskDilation
---------------------

.. autoclass:: pyhealth.calib.predictionset.ConformalMaskDilation
   :members:
   :show-inheritance:

MCDropout
---------

.. autoclass:: pyhealth.calib.predictionset.MCDropout
   :members:
   :show-inheritance:

PACConformal
------------

.. autoclass:: pyhealth.calib.predictionset.PACConformal
   :members:
   :show-inheritance:

SCRIB (Set-classifier with Class-specific Risk Bounds)
-------------------------------------------------------

SCRIB's threshold search assumes the calibration set's empty-prediction
handling (``fill_max``) matches what is applied at inference time; both
``calibrate()`` and ``forward()`` resolve and use the same ``fill_max``
value, so calibration is never optimized against behavior that inference
doesn't actually apply.

.. autoclass:: pyhealth.calib.predictionset.SCRIB
   :members:
   :undoc-members:
   :show-inheritance:

CalibratedMassSet
-----------------

.. autoclass:: pyhealth.calib.predictionset.CalibratedMassSet
   :members:
   :show-inheritance:

venn_abers_pair
---------------

.. autofunction:: pyhealth.calib.predictionset.venn_abers_pair

CALIBRATORS
-----------

.. autoclass:: pyhealth.calib.predictionset.CALIBRATORS
   :members:
   :show-inheritance:

FavMac (Fast Value-Maximizing Prediction Sets)
-----------------------------------------------

.. note::

   FavMac's threshold formulas are verified directly against the paper's
   Eq. 18 (expected cost control) and Eq. 21 (violation control,
   Appendix B.3 Algorithm 5 / Theorem 4.6). Like standard split-conformal
   prediction, both guarantees assume exchangeability between the
   calibration data and the point being predicted -- FavMac does not
   correct for covariate shift; see
   :class:`~pyhealth.calib.predictionset.CovariateLabel` for a method
   that does.

.. autoclass:: pyhealth.calib.predictionset.FavMac
   :members:
   :undoc-members:
   :show-inheritance:

For evaluation, pass the original ``cost_weights``, ``value_weights`` and
``target_cost`` used to construct FavMac, without normalizing them. Both weights
default to 1.0. With ``delta=None``, compare ``fp_cost`` with ``target_cost``.
With delta specified, compare ``fp_cost_violation_rate`` with delta instead.
delta is not an input to either metric.

For example, given these test labels and prediction sets::

    import numpy as np
    from pyhealth.metrics import multilabel_metrics_fn

    y_true = np.array([[1, 0], [0, 1]])
    y_predset = np.array([[1, 1], [0, 1]])
    scores = multilabel_metrics_fn(
        y_true,
        np.zeros_like(y_true, dtype=float),  # Probabilities are unused here.
        metrics=["fp_cost", "tp_value", "fp_cost_violation_rate"],
        y_predset=y_predset,
        cost_weights=np.array([2.0, 3.0]),
        value_weights=np.array([1.0, 4.0]),
        target_cost=2.0,
    )
    assert scores == {"fp_cost": 1.5, "tp_value": 2.5, "fp_cost_violation_rate": 0.5}

ConformalRiskControl (Conformal Risk Control)
---------------------------------------------

.. autoclass:: pyhealth.calib.predictionset.ConformalRiskControl
   :members:
   :undoc-members:
   :show-inheritance:

CovariateLabel (Covariate Shift Adaptive)
------------------------------------------

.. autoclass:: pyhealth.calib.predictionset.CovariateLabel
   :members:
   :undoc-members:
   :show-inheritance:

CoDrug (Covariate Shift, kernel density weights)
------------------------------------------------

.. autoclass:: pyhealth.calib.predictionset.CoDrug
   :members:
   :undoc-members:
   :show-inheritance:

KMMCP (Covariate Shift, kernel mean matching)
---------------------------------------------

.. autoclass:: pyhealth.calib.predictionset.KMMCP
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: pyhealth.calib.predictionset.covariate.kmm_weights
.. autofunction:: pyhealth.calib.predictionset.covariate.skmm_weights
.. autofunction:: pyhealth.calib.predictionset.covariate.skmm_cp_weights
.. autofunction:: pyhealth.calib.predictionset.covariate.kmm_cp_weights

LabelShift (Label Shift Adaptive)
---------------------------------

.. autoclass:: pyhealth.calib.predictionset.LabelShift
   :members:
   :undoc-members:
   :show-inheritance:

LearnThenTest (Learn then Test)
-------------------------------

.. autoclass:: pyhealth.calib.predictionset.LearnThenTest
   :members:
   :undoc-members:
   :show-inheritance:

LearnThenTestDDI (Learn then Test with a drug-interaction constraint)
---------------------------------------------------------------------

.. autoclass:: pyhealth.calib.predictionset.LearnThenTestDDI
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: pyhealth.calib.predictionset.ddi_risk.interaction_rate

RC3P (Rank Calibrated Class-conditional Conformal Prediction)
-------------------------------------------------------------

.. autoclass:: pyhealth.calib.predictionset.RC3P
   :members:
   :undoc-members:
   :show-inheritance:

SelectiveLTT
------------

.. autoclass:: pyhealth.calib.predictionset.SelectiveLTT
   :members:
   :show-inheritance:

FixedThreshold
--------------

.. autoclass:: pyhealth.calib.predictionset.FixedThreshold
   :members:
   :show-inheritance:

FixedTopK
---------

.. autoclass:: pyhealth.calib.predictionset.FixedTopK
   :members:
   :show-inheritance:

FullSet
-------

.. autoclass:: pyhealth.calib.predictionset.FullSet
   :members:
   :show-inheritance:

TrivialRandomized
-----------------

.. autoclass:: pyhealth.calib.predictionset.TrivialRandomized
   :members:
   :show-inheritance:

ClusterLabel (K-means Cluster-based Conformal)
----------------------------------------------

.. note::

   ClusterLabel is Mondrian conformal prediction with K-means clusters as the
   categories, so coverage holds within each cluster. K-means is fitted on
   training embeddings only. See the class docstring for the details.

.. autoclass:: pyhealth.calib.predictionset.ClusterLabel
   :members:
   :undoc-members:
   :show-inheritance:

NeighborhoodLabel (Neighborhood Conformal Prediction)
-----------------------------------------------------

.. note::

   ``NeighborhoodLabel.calibrate()`` excludes each calibration point from
   its own k-nearest-neighbor set during the alpha_tilde search
   (leave-one-out), matching test time, where a test point is never its
   own neighbor. Including it lets a point's own score lower its own
   threshold and causes under-coverage at test time. With leave-one-out
   the lowest-scoring calibration point is never covered, so calibration
   coverage is at most (N-1)/N for N calibration points, whatever
   ``k_neighbors`` is. If the target is unreachable, ``calibrate()`` emits
   a ``UserWarning``: above (N-1)/N it needs more calibration data or a
   larger alpha; below it, a larger ``k_neighbors`` can also help.

.. autoclass:: pyhealth.calib.predictionset.NeighborhoodLabel
   :members:
   :undoc-members:
   :show-inheritance:

GroupConditionalConformal (Fair / Group-Conditional Conformal Prediction)
--------------------------------------------------------------------------

``examples/derm/fair_conformal_ham10000.py`` compares it with marginal conformal
prediction on HAM10000, with coverage and set size per sex and age group.

.. autoclass:: pyhealth.calib.predictionset.GroupConditionalConformal
   :members:
   :undoc-members:
   :show-inheritance:

RLCP
----

.. autoclass:: pyhealth.calib.predictionset.RLCP
   :members:
   :show-inheritance:

AdaptiveConformalInference (online, under shift)
------------------------------------------------

.. autoclass:: pyhealth.calib.predictionset.AdaptiveConformalInference
   :members:
   :show-inheritance:

NexCP
-----

.. autoclass:: pyhealth.calib.predictionset.NexCP
   :members:
   :show-inheritance:

SPCI
----

.. autoclass:: pyhealth.calib.predictionset.SPCI
   :members:
   :show-inheritance:

CauseSetConformal
-----------------

.. autoclass:: pyhealth.calib.predictionset.CauseSetConformal
   :members:
   :show-inheritance:

ConditionalCalibration
----------------------

.. autoclass:: pyhealth.calib.predictionset.ConditionalCalibration
   :members:
   :show-inheritance:

AgACI
-----

.. autoclass:: pyhealth.calib.predictionset.AgACI
   :members:
   :show-inheritance:

ConformalPID
------------

.. autoclass:: pyhealth.calib.predictionset.ConformalPID
   :members:
   :show-inheritance:

DynamicallyTunedACI
-------------------

.. autoclass:: pyhealth.calib.predictionset.DynamicallyTunedACI
   :members:
   :show-inheritance:

Helper Functions
----------------

.. autofunction:: pyhealth.calib.predictionset.covariate.fit_kde
.. autofunction:: pyhealth.calib.predictionset.covariate.fit_classifier_weights
.. autofunction:: pyhealth.calib.predictionset.covariate.fit_classifier
.. autofunction:: pyhealth.calib.predictionset.covariate.weights_from_classifier
.. autofunction:: pyhealth.calib.predictionset.bbse
.. autofunction:: pyhealth.calib.predictionset.em

Score Functions
---------------

Shared, pluggable nonconformity/conformity score implementations backing
the ``score_type`` argument described above.

.. autofunction:: pyhealth.calib.predictionset.scores.all_class_nc_scores
.. autofunction:: pyhealth.calib.predictionset.scores.all_class_conformity_scores
.. autofunction:: pyhealth.calib.predictionset.scores.true_class_nc_scores
.. autofunction:: pyhealth.calib.predictionset.scores.true_class_conformity_scores
