"""Conformal outlier detection (Bates et al. 2023): p-values, multiple-testing rules, outlier scores, detector."""

import numpy as np
import pytest

from pyhealth.calib.outlier import (
    ConformalOutlierDetector,
    benjamini_hochberg,
    bonferroni,
    conformal_pvalues,
    make_scorer,
    pointwise,
    reject,
)


def test_pvalues_by_hand_with_ties_counted():
    assert conformal_pvalues([0.1, 0.5, 0.9], [0.0, 0.5, 1.0]).tolist() == [1.0, 0.75, 0.25]
    assert conformal_pvalues([0.2, 0.2, 0.2], [0.2]).tolist() == [1.0]          # all three are >= the test score


def test_pvalues_are_in_the_valid_range_and_reject_empty_calibration():
    p = conformal_pvalues(np.random.default_rng(0).normal(size=50), np.random.default_rng(1).normal(size=500))
    assert p.min() >= 1 / 51 and p.max() <= 1.0
    assert np.allclose(p * 51, np.round(p * 51))
    with pytest.raises(ValueError, match="empty"):
        conformal_pvalues([], [0.1])


def test_inlier_pvalues_are_marginally_valid():
    rng = np.random.default_rng(2)
    n, reps = 50, 6000
    p = np.array([conformal_pvalues(rng.normal(size=n), rng.normal(size=1))[0] for _ in range(reps)])
    for t in (0.02, 0.05, 0.1, 0.3, 0.5):
        assert (p <= t).mean() <= t + 0.012                  # super-uniform up to Monte Carlo error


def test_benjamini_hochberg_by_hand():
    assert benjamini_hochberg([0.001, 0.2, 0.012, 0.9], 0.05).tolist() == [True, False, True, False]
    # the step-up rule rejects a p-value above its own threshold when a later one passes
    assert benjamini_hochberg([0.03, 0.02, 0.021, 0.6], 0.05).tolist() == [True, True, True, False]
    assert benjamini_hochberg([], 0.1).size == 0
    assert not benjamini_hochberg([0.5, 0.6], 0.1).any()


def test_bonferroni_and_pointwise_by_hand():
    p = [0.001, 0.02, 0.9]
    assert bonferroni(p, 0.05).tolist() == [True, False, False]
    assert pointwise(p, 0.05).tolist() == [True, True, False]


def test_reject_dispatch_and_validation():
    assert reject([0.001, 0.02], 0.05, "pointwise").tolist() == [True, True]
    with pytest.raises(ValueError, match="procedure"):
        reject([0.1], 0.05, "holm")
    with pytest.raises(ValueError, match="alpha"):
        reject([0.1], 1.5)


def test_bh_controls_the_false_discovery_rate_and_beats_the_alternatives():
    """Outliers are shifted up, so the score is the value itself (large = strange)."""
    rng = np.random.default_rng(3)
    alpha, share = 0.1, 0.2
    fdp = {"bh": [], "bonferroni": [], "pointwise": []}
    power = {"bh": [], "bonferroni": []}
    for _ in range(400):
        cal = rng.normal(size=400)
        is_outlier = rng.random(200) < share
        test = rng.normal(size=200) + 2.5 * is_outlier
        p = conformal_pvalues(cal, test)
        for name in fdp:
            rej = reject(p, alpha, name)
            fdp[name].append((rej & ~is_outlier).sum() / max(rej.sum(), 1))
            if name in power and is_outlier.any():
                power[name].append((rej & is_outlier).sum() / is_outlier.sum())
    assert np.mean(fdp["bh"]) <= alpha * (1 - share) + 0.015      # E[FDP] <= pi_0 * alpha
    assert np.mean(fdp["pointwise"]) > alpha                      # no correction: more false discoveries than allowed
    assert np.mean(power["bh"]) > np.mean(power["bonferroni"])


def test_bonferroni_keeps_the_chance_of_any_false_discovery_below_alpha():
    rng = np.random.default_rng(4)
    alpha, hits = 0.1, 0
    trials = 600
    for _ in range(trials):
        p = conformal_pvalues(rng.normal(size=300), rng.normal(size=100))      # every test point is an inlier
        hits += bonferroni(p, alpha).any()
    assert hits / trials <= alpha + 0.03


def test_msp_entropy_and_energy_by_hand():
    probs = np.array([[0.9, 0.1], [0.5, 0.5]])
    assert make_scorer("msp").score({"y_prob": probs}).round(3).tolist() == [0.1, 0.5]
    h = make_scorer("entropy").score({"y_prob": probs})
    assert h[1] == pytest.approx(np.log(2)) and h[0] < h[1]
    logits = np.array([[0.0, 0.0], [10.0, 0.0]])
    e = make_scorer("energy").score({"logit": logits})
    assert e[0] == pytest.approx(-np.log(2)) and e[1] == pytest.approx(-np.log(np.exp(10) + 1))
    assert e[1] < e[0]                                              # a confident point has lower energy
    with pytest.raises(ValueError, match="logit"):
        make_scorer("energy").score({"y_prob": probs})


def test_mahalanobis_matches_the_closed_form_for_two_gaussians():
    rng = np.random.default_rng(5)
    z = np.vstack([rng.normal([0, 0], 1.0, size=(4000, 2)), rng.normal([6, 0], 1.0, size=(4000, 2))])
    y = np.array([0] * 4000 + [1] * 4000)
    scorer = make_scorer("mahalanobis", ridge=0.0).fit({"embed": z, "y_true": y})
    at_mean, far = scorer.score({"embed": np.array([[0.0, 0.0], [3.0, 8.0]])})
    assert at_mean < 0.05 and far == pytest.approx(9.0 + 64.0, rel=0.12)       # d^2 to the nearer mean (0,0): 3^2 + 8^2
    assert scorer.score({"embed": np.array([[6.0, 0.0]])})[0] < 0.05           # the second class mean counts too


def test_mahalanobis_needs_training_outputs():
    with pytest.raises(ValueError, match="embed"):
        make_scorer("mahalanobis").fit({"y_true": [0, 1]})
    assert make_scorer("mahalanobis").needs_train == ("embed", "y_true")


def test_knn_distance_to_the_kth_neighbour():
    angles = np.array([0.0, 0.5, 1.0, 1.5])
    bank = np.stack([np.cos(angles), np.sin(angles)], axis=1) * 3.0           # lengths are normalised away
    point = np.array([[np.cos(0.4), np.sin(0.4)]])
    chord = lambda a, b: 2 * np.sin(abs(a - b) / 2)
    nearest = sorted(chord(0.4, a) for a in angles)
    for k in (1, 2, 3):
        got = make_scorer("knn", k=k).fit({"embed": bank}).score({"embed": point})[0]
        assert got == pytest.approx(nearest[k - 1], abs=1e-6)
    # k larger than the bank uses the farthest neighbour
    assert make_scorer("knn", k=99).fit({"embed": bank}).score({"embed": point})[0] == pytest.approx(nearest[-1], abs=1e-6)


def test_knn_bank_is_subsampled_reproducibly():
    z = np.random.default_rng(6).normal(size=(500, 4))
    a = make_scorer("knn", k=3, max_bank=100, seed=1).fit({"embed": z})
    b = make_scorer("knn", k=3, max_bank=100, seed=1).fit({"embed": z})
    assert len(a.bank) == 100 and np.array_equal(a.bank, b.bank)


def test_unknown_score_and_bad_arguments():
    with pytest.raises(ValueError, match="score"):
        make_scorer("lof")
    with pytest.raises(ValueError):
        make_scorer("knn", k=0)
    with pytest.raises(ValueError):
        make_scorer("mahalanobis", ridge=-1)


def test_detector_flags_the_strange_points():
    det = ConformalOutlierDetector(alpha=0.1, score="msp")
    det.fit({}).calibrate({"y_prob": np.tile([[0.9, 0.05, 0.05]], (99, 1))})
    out = det.detect({"y_prob": np.array([[0.98, 0.01, 0.01], [0.4, 0.3, 0.3]])})
    assert out["p_value"].tolist() == [1.0, 0.01] and out["rejected"].tolist() == [False, True]


def test_detector_end_to_end_with_embeddings_controls_fdr():
    rng = np.random.default_rng(7)
    train = {"embed": rng.normal(size=(3000, 8)), "y_true": rng.integers(0, 2, 3000)}
    fdp = []
    for _ in range(60):
        det = ConformalOutlierDetector(alpha=0.1, score="mahalanobis").fit(train)
        det.calibrate({"embed": rng.normal(size=(500, 8))})
        is_outlier = rng.random(150) < 0.2
        test = rng.normal(size=(150, 8)) + 1.6 * is_outlier[:, None]
        rej = det.detect({"embed": test})["rejected"]
        fdp.append((rej & ~is_outlier).sum() / max(rej.sum(), 1))
    assert np.mean(fdp) <= 0.1 * 0.8 + 0.03


def test_detector_validation_and_requirements():
    with pytest.raises(RuntimeError, match="calibrated"):
        ConformalOutlierDetector().detect({"y_prob": [[0.5, 0.5]]})
    for bad in ({"alpha": 0.0}, {"alpha": 1.0}, {"procedure": "holm"}, {"score": "lof"}):
        with pytest.raises(ValueError):
            ConformalOutlierDetector(**bad)
    with pytest.raises(TypeError):
        ConformalOutlierDetector(alpha="0.1")
    assert ConformalOutlierDetector(score="knn").needs == ("embed",)
    assert ConformalOutlierDetector(score="msp").needs_train == ()
    with pytest.raises(ValueError, match="empty"):
        ConformalOutlierDetector().calibrate({"y_prob": np.zeros((0, 3))})


@pytest.mark.parametrize("name", ["msp", "entropy"])
@pytest.mark.parametrize("shape", [(-1, 1), (-1,)])
def test_binary_probabilities_score_like_two_class_columns(name, shape):
    positive = np.array([0.02, 0.4, 0.5, 0.9, 0.99])
    two = np.stack([1.0 - positive, positive], axis=1)
    one = make_scorer(name).score({"y_prob": positive.reshape(shape)})
    np.testing.assert_allclose(one, make_scorer(name).score({"y_prob": two}))
    assert one[2] == one.max() and one[0] < one[1]


@pytest.mark.parametrize("shape", [(3, 1), (3,)])
def test_energy_rejects_a_single_binary_logit(shape):
    with pytest.raises(ValueError, match="one logit per class"):
        make_scorer("energy").score({"logit": np.zeros(shape)})


def test_nan_scores_are_rejected_not_flagged():
    for calibration, test in (([0.1, 0.2], [np.nan]), ([0.1, np.nan], [0.3])):
        with pytest.raises(ValueError, match="NaN"):
            conformal_pvalues(calibration, test)


@pytest.mark.parametrize("name", ["mahalanobis", "knn"])
def test_a_fitted_score_says_when_it_was_not_fitted(name):
    with pytest.raises(RuntimeError, match="fitted"):
        make_scorer(name).score({"embed": np.zeros((2, 3))})


def test_knn_on_no_samples_reaches_the_empty_calibration_error():
    detector = ConformalOutlierDetector(score="knn").fit({"embed": np.eye(3)})
    with pytest.raises(ValueError, match="empty"):
        detector.calibrate({"embed": np.zeros((0, 3))})


def test_a_refit_needs_a_new_calibration():
    rng = np.random.default_rng(0)
    train = {"embed": rng.normal(size=(50, 3)), "y_true": rng.integers(0, 2, 50)}
    detector = ConformalOutlierDetector(score="mahalanobis").fit(train).calibrate({"embed": rng.normal(size=(20, 3))})
    detector.fit(train)
    with pytest.raises(RuntimeError, match="calibrated"):
        detector.detect({"embed": np.zeros((1, 3))})


def test_bad_outputs_fail_where_they_are_given():
    with pytest.raises(ValueError, match="NaN"):
        ConformalOutlierDetector().calibrate({"y_prob": [[0.5, 0.5], [np.nan, np.nan]]})
    with pytest.raises(ValueError, match="y_true"):
        ConformalOutlierDetector(score="mahalanobis").fit({"embed": np.eye(3)})
