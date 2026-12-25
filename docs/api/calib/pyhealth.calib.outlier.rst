pyhealth.calib.outlier
======================

Conformal outlier detection with false discovery rate control. Fit a score on the training outputs, calibrate on
inliers only, then detect:

.. code-block:: python

    detector = ConformalOutlierDetector(alpha=0.1, score="mahalanobis", procedure="bh")
    detector.fit({"embed": train_embed, "y_true": train_labels})
    detector.calibrate({"embed": inlier_embed})
    result = detector.detect({"embed": test_embed})   # "score", "p_value", "rejected"

``"energy"`` needs one logit per class, so it does not apply to a binary model with a single logit.

ConformalOutlierDetector
------------------------

.. autoclass:: pyhealth.calib.outlier.ConformalOutlierDetector
   :members:
   :show-inheritance:

OutlierScorer
-------------

.. autoclass:: pyhealth.calib.outlier.OutlierScorer
   :members:
   :show-inheritance:

Scores, p-values and procedures
-------------------------------

.. autofunction:: pyhealth.calib.outlier.make_scorer

.. autofunction:: pyhealth.calib.outlier.conformal_pvalues

.. autofunction:: pyhealth.calib.outlier.benjamini_hochberg

.. autofunction:: pyhealth.calib.outlier.bonferroni

.. autofunction:: pyhealth.calib.outlier.pointwise

.. autofunction:: pyhealth.calib.outlier.reject
