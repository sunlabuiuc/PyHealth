"""Select the evaluation procedure for each explicitly supported method."""

from functools import partial
from pathlib import Path

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.subgroups import run_with_subgroups
from pyhealth.benchmarks.cpbench.shared.worst_slab import run_with_worst_slab
from pyhealth.calib.predictionset import (
    LABEL,
    RC3P,
    RLCP,
    SCRIB,
    BaseConformal,
    CalibratedMassSet,
    ClusterLabel,
    ConditionalCalibration,
    CovariateLabel,
    FavMac,
    FixedTopK,
    FullSet,
    GroupConditionalConformal,
    LabelShift,
    NeighborhoodLabel,
    OrdinalAPS,
    PACConformal,
    SelectiveLTT,
    TrivialRandomized,
)

from . import (
    cluster_label,
    covariate_label,
    favmac,
    fixed_calibration,
    group_conditional,
)

ADAPTERS = {
    BaseConformal: fixed_calibration,
    SelectiveLTT: fixed_calibration,
    PACConformal: fixed_calibration,
    RLCP: fixed_calibration,
    ConditionalCalibration: fixed_calibration,
    LABEL: fixed_calibration,
    RC3P: fixed_calibration,
    SCRIB: fixed_calibration,
    NeighborhoodLabel: fixed_calibration,
    LabelShift: fixed_calibration,
    FullSet: fixed_calibration,
    CalibratedMassSet: fixed_calibration,
    FixedTopK: fixed_calibration,
    OrdinalAPS: fixed_calibration,
    TrivialRandomized: fixed_calibration,
    FavMac: favmac,
    ClusterLabel: cluster_label,
    CovariateLabel: covariate_label,
    GroupConditionalConformal: group_conditional,
}


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Dispatch by exact method identity, without guessing from its base classes.

    Examples:
        >>> run(Evaluation({"method": {"class": dict}}), cache_dir=None)
        Traceback (most recent call last):
            ...
        ValueError: No CPBench adapter for <class 'dict'>
    """
    method = evaluation.params["method"]["class"]

    try:
        adapter = ADAPTERS[method]

    except KeyError:
        raise ValueError(f"No CPBench adapter for {method!r}") from None

    return run_with_subgroups(
        evaluation, cache_dir, partial(run_with_worst_slab, run=adapter.run)
    )


def required_model_outputs(evaluation):
    """Return an adapter's split-to-field requirements for base-model inference.

    Requirements can be combined to collect outputs for several methods once.

    Examples:
        >>> ev = Evaluation({"method": {"class": FavMac}})
        >>> required_model_outputs(ev)
        {'calibration': ('logit',), 'test': ('logit', 'y_prob')}
    """
    method = evaluation.params["method"]["class"]

    requirement = getattr(ADAPTERS[method], "required_model_outputs", None)
    if requirement is None:
        raise NotImplementedError("adapter does not expose base-output requirements")

    return requirement(evaluation)
