"""Covariate shift adaptive prediction set methods"""

from pyhealth.calib.predictionset.covariate.codrug import CoDrug
from pyhealth.calib.predictionset.covariate.covariate_label import (
    CovariateLabel,
    fit_classifier,
    fit_classifier_weights,
    fit_kde,
    weights_from_classifier,
)
from pyhealth.calib.predictionset.covariate.kmm import kmm_weights, skmm_weights
from pyhealth.calib.predictionset.covariate.kmm_cp import (
    KMMCP,
    kmm_cp_weights,
    skmm_cp_weights,
)

__all__ = [
    "KMMCP",
    "CoDrug",
    "CovariateLabel",
    "fit_classifier",
    "fit_classifier_weights",
    "fit_kde",
    "kmm_cp_weights",
    "kmm_weights",
    "skmm_cp_weights",
    "skmm_weights",
    "weights_from_classifier",
]
