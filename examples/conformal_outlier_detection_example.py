"""Conformal outlier detection with false discovery rate control, on simulated embeddings.

Fit the Mahalanobis score on training embeddings, calibrate on held-out inliers, then flag the
outliers of a test batch. The share of flagged points that are really inliers stays near alpha.
"""

import numpy as np

from pyhealth.calib.outlier import ConformalOutlierDetector


def main():
    rng = np.random.default_rng(0)
    train = {"embed": rng.normal(size=(2000, 8)), "y_true": rng.integers(0, 2, 2000)}
    inliers = {"embed": rng.normal(size=(500, 8))}
    is_outlier = rng.random(1000) < 0.2
    test = {"embed": rng.normal(size=(1000, 8)) + 1.6 * is_outlier[:, None]}

    detector = ConformalOutlierDetector(alpha=0.1, score="mahalanobis", procedure="bh")
    rejected = detector.fit(train).calibrate(inliers).detect(test)["rejected"]

    print(f"flagged {rejected.sum()} of {len(rejected)} test points")
    print(f"share of flagged points that are inliers: {(rejected & ~is_outlier).sum() / max(rejected.sum(), 1):.3f}")
    print(f"share of outliers found: {(rejected & is_outlier).sum() / max(is_outlier.sum(), 1):.3f}")


if __name__ == "__main__":
    main()
