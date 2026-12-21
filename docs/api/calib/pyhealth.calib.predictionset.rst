pyhealth.calib.predictionset
===================================

Prediction set constructors that provide set-valued predictions with statistical
coverage guarantees. These methods are based on conformal prediction and related
techniques for uncertainty quantification.

``BaseConformal``, ``LABEL``, ``ClusterLabel``, ``CovariateLabel``,
``LabelShift``, ``RC3P``, ``NeighborhoodLabel``, and
``GroupConditionalConformal`` all accept a ``score_type`` argument selecting the
nonconformity/conformity score used for calibration and set construction:
``"threshold"`` (the default, unchanged from prior releases),
``"aps"`` (Adaptive Prediction Sets, Romano, Sesia, and Candes 2020), which
adapts the prediction set size to the model's per-input confidence,
``"raps"`` (Regularized Adaptive Prediction Sets, Angelopoulos et al. 2021),
which adds a penalty for low-ranked classes and takes hyperparameters
``raps_lambda`` (default 0.1) and ``raps_kreg`` (default 1), or
``"saps"`` (Sorted Adaptive Prediction Sets, Huang et al. 2024), which only
uses each row's maximum probability and takes a ranking-weight
hyperparameter ``saps_lambda`` (default 0.1). See
:mod:`pyhealth.calib.predictionset.scores` for the exact score formulas.
``SCRIB`` and ``FavMac`` are not included since their calibration
procedures aren't a score-then-quantile pattern.

Available Methods
-----------------

.. autosummary::
   :nosignatures:

   pyhealth.calib.predictionset.BaseConformal
   pyhealth.calib.predictionset.LABEL
   pyhealth.calib.predictionset.SCRIB
   pyhealth.calib.predictionset.FavMac
   pyhealth.calib.predictionset.CovariateLabel
   pyhealth.calib.predictionset.LabelShift
   pyhealth.calib.predictionset.RC3P
   pyhealth.calib.predictionset.ClusterLabel
   pyhealth.calib.predictionset.NeighborhoodLabel
   pyhealth.calib.predictionset.GroupConditionalConformal

BaseConformal (Standard Split Conformal Prediction)
----------------------------------------------------

.. autoclass:: pyhealth.calib.predictionset.BaseConformal
   :members:
   :undoc-members:
   :show-inheritance:

LABEL (Least Ambiguous Set-valued Classifier)
----------------------------------------------

.. autoclass:: pyhealth.calib.predictionset.LABEL
   :members:
   :undoc-members:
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

CovariateLabel (Covariate Shift Adaptive)
------------------------------------------

.. autoclass:: pyhealth.calib.predictionset.CovariateLabel
   :members:
   :undoc-members:
   :show-inheritance:

LabelShift (Label Shift Adaptive)
---------------------------------

.. autoclass:: pyhealth.calib.predictionset.LabelShift
   :members:
   :undoc-members:
   :show-inheritance:

RC3P (Rank Calibrated Class-conditional Conformal Prediction)
-------------------------------------------------------------

.. autoclass:: pyhealth.calib.predictionset.RC3P
   :members:
   :undoc-members:
   :show-inheritance:

ClusterLabel (K-means Cluster-based Conformal)
----------------------------------------------

.. note::

   ClusterLabel is an instance of Mondrian conformal prediction (Vovk,
   Lindsay, Nouretdinov, and Gammerman, "Mondrian confidence machine,"
   Technical report, Royal Holloway University of London, 2003) using
   K-means clusters as the category function -- not itself a specific
   published method, but a pyhealth-original combination of a standard
   technique with the Mondrian framework. Coverage holds independently
   *within each cluster* (a strictly stronger guarantee than plain
   marginal coverage). K-means is fit on training embeddings only, and
   calibration/test points are assigned to clusters out-of-sample via
   ``.predict()`` -- the category function must be independent of the
   calibration data for the Mondrian guarantee to hold; see the class
   docstring's ``Note`` for details.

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

.. autoclass:: pyhealth.calib.predictionset.GroupConditionalConformal
   :members:
   :undoc-members:
   :show-inheritance:

Helper Functions
----------------

.. autofunction:: pyhealth.calib.predictionset.covariate.fit_kde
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
