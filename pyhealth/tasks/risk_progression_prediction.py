"""Risk-progression prediction on visit-level patient trajectories.

Contributors:
    Xuejun Zhang (NetID: xuejunz2)
    Shujin Wu (NetID: shujinwu)

Paper being reproduced:
    Noroozizadeh, Weiss and Chen (2023), "Temporal Supervised Contrastive
    Learning for Modeling Patient Risk Progression". ML4H 2023, PMLR 225.
    Link: https://proceedings.mlr.press/v225/noroozizadeh23a.html

Description:
    The paper asks how the predicted risk of an outcome changes as more of a
    patient's visits are observed. This task turns each patient of
    :class:`~pyhealth.datasets.RiskProgressionSimDataset` into samples for
    that question. A sample holds the feature vectors of the observed visits,
    their times, and the label. Missing values are filled in the order the
    paper uses for its clinical data (Appendix A.4.4): carry the last recorded
    value forward, otherwise use a fallback value, and optionally add
    indicators of which values were recorded. The fallback is 0 by default.
    The paper's fallback is a population median: pass
    ``fill_values=dataset.feature_medians(train_patient_ids)`` for that.
"""

from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np

from .base_task import BaseTask

SAMPLE_LEVELS = ("trajectory", "snapshot")
LABELS = ("outcome", "state")
SECONDS_PER_DAY = 86400.0


def impute_trajectory(
    values: np.ndarray, fill_values: Sequence[float] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Fills the missing values of one patient's visits.

    A missing value takes the patient's last recorded value of that feature.
    If the feature was never recorded before, it takes the feature's entry in
    ``fill_values`` (for example the population median), or 0 if that is None.

    PyHealth's ``JaggedFeatureProcessor`` can also carry values forward. This
    function exists because the task needs two more things when it builds a
    sample: the mask of recorded values, for ``missing_indicators``, and a
    fallback value chosen by the caller, such as training-set medians.

    Args:
        values: Array of shape (visits, features), NaN where missing.
        fill_values: One fallback value per feature, or None for zeros.

    Returns:
        The filled array, and an array of the same shape that is 1.0 where the
        value was recorded and 0.0 where it was filled in.

    Raises:
        ValueError: If ``fill_values`` does not have one entry per feature.

    Examples:
        >>> import numpy as np
        >>> values = np.array([[1.0, np.nan], [np.nan, np.nan], [3.0, 4.0]])
        >>> filled, recorded = impute_trajectory(values, fill_values=[0.0, 9.0])
        >>> filled.tolist()
        [[1.0, 9.0], [1.0, 9.0], [3.0, 4.0]]
        >>> recorded.tolist()
        [[1.0, 0.0], [0.0, 0.0], [1.0, 1.0]]
    """
    values = np.asarray(values, dtype=np.float64)
    n_features = values.shape[1]
    if fill_values is None:
        fallback = np.zeros(n_features)
    else:
        fallback = np.asarray(fill_values, dtype=np.float64)
        if fallback.shape != (n_features,):
            raise ValueError(
                f"fill_values must have {n_features} entries, one per feature, "
                f"got {fallback.size}"
            )
    recorded = ~np.isnan(values)
    filled = values.copy()
    last = fallback.copy()
    for step in range(values.shape[0]):
        last = np.where(recorded[step], values[step], last)
        filled[step] = last
    return filled, recorded.astype(np.float64)


class RiskProgressionPrediction(BaseTask):
    """Predict a patient's outcome, or latent state, from observed visits.

    Works with :class:`~pyhealth.datasets.RiskProgressionSimDataset`. Each
    sample holds a ``trajectory`` (visits x features), the visit ``times`` in
    days since the first visit, and the number of visits in ``length``. These
    are the inputs of :class:`~pyhealth.models.TemporalSCL` when it is built
    with ``time_key="times"`` and ``length_key="length"``. Models that
    read every input field as a feature, such as
    :class:`~pyhealth.models.RNN`, :class:`~pyhealth.models.Transformer` and
    :class:`~pyhealth.models.LogisticRegression`, need
    ``time_inputs=False``, which leaves ``trajectory`` as the only input.

    The outcome is static: it belongs to the whole trajectory, and every
    sample of a patient carries it, as in the paper's static-outcome case.

    Args:
        sample_level: ``"trajectory"`` gives one sample per patient that holds
            all observed visits. ``"snapshot"`` gives one sample per observed
            visit that holds only that visit; this is how the paper evaluates
            (it predicts from a single time step).
        label: ``"outcome"`` predicts the patient's binary outcome.
            ``"state"`` predicts the true latent state (ten classes) of the
            last visit in the sample; this is the paper's cluster-prediction
            downstream task.
        observed_steps: Use only the first ``observed_steps`` visits of each
            patient (the prediction window). None uses all visits.
        missing_indicators: Append, for every feature, 1.0 where the value was
            recorded and 0.0 where it was filled in. This doubles the feature
            width.
        fill_values: One value per feature, used when a feature is missing and
            was never recorded before, e.g. training-set medians from
            :meth:`~pyhealth.datasets.RiskProgressionSimDataset.feature_medians`.
            None uses 0.
        time_inputs: Whether ``times`` and ``length`` are model inputs. Set to
            False for models that treat every input field as a feature; the
            two fields then stay in the sample but are not processed.

    Attributes:
        task_name (str): Name of the task.
        input_schema (dict[str, str]): ``trajectory``, ``times`` and
            ``length``, all tensors; only ``trajectory`` with
            ``time_inputs=False``.
        output_schema (dict[str, str]): ``outcome`` (binary) or ``state``
            (multiclass), depending on ``label``.

    Raises:
        ValueError: If ``sample_level`` or ``label`` is not one of the names
            above, or ``observed_steps`` is less than 1.

    Note:
        Every sample also carries ``step`` (index of its last visit),
        ``state`` and ``outcome``, whichever of them is not the label. They
        are not model inputs; use them to report results per visit or to score
        an embedding against the true states.

    Examples:
        >>> from pyhealth.datasets import RiskProgressionSimDataset
        >>> from pyhealth.tasks import RiskProgressionPrediction
        >>> dataset = RiskProgressionSimDataset(
        ...     root="/path/to/empty_folder"
        ... )  # doctest: +SKIP
        >>> task = RiskProgressionPrediction(sample_level="snapshot")
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
        >>> samples[0]["trajectory"].shape  # doctest: +SKIP
        torch.Size([1, 2])
    """

    task_name: str = "RiskProgressionPrediction"
    input_schema: ClassVar[dict[str, str]] = {
        "trajectory": "tensor",
        "times": "tensor",
        "length": "tensor",
    }
    output_schema: ClassVar[dict[str, str]] = {"outcome": "binary"}

    def __init__(
        self,
        sample_level: str = "trajectory",
        label: str = "outcome",
        observed_steps: int | None = None,
        missing_indicators: bool = False,
        fill_values: Sequence[float] | None = None,
        time_inputs: bool = True,
    ) -> None:
        super().__init__()
        if sample_level not in SAMPLE_LEVELS:
            raise ValueError(
                f"sample_level must be one of {SAMPLE_LEVELS}, got '{sample_level}'"
            )
        if label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}, got '{label}'")
        if observed_steps is not None and observed_steps < 1:
            raise ValueError("observed_steps must be at least 1")
        self.sample_level = sample_level
        self.label = label
        self.observed_steps = observed_steps
        self.missing_indicators = missing_indicators
        self.fill_values = None if fill_values is None else list(fill_values)
        self.time_inputs = time_inputs
        if not time_inputs:
            self.input_schema = {"trajectory": "tensor"}
        if label == "state":
            self.output_schema = {"state": "multiclass"}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Turns one patient into samples.

        Args:
            patient: A patient with ``visits`` events (attributes ``features``
                and ``state``) and one ``patients`` event (attribute
                ``outcome``).

        Returns:
            One sample per patient (``sample_level="trajectory"``) or one per
            observed visit (``"snapshot"``). The list is empty if the patient
            has no visits or no outcome.

        Raises:
            ValueError: If ``fill_values`` does not match the feature width.
        """
        infos = patient.get_events(event_type="patients")
        visits = patient.get_events(event_type="visits")
        if not infos or not visits:
            return []
        try:
            outcome = int(float(infos[0].outcome))
        except (TypeError, ValueError):
            return []  # outcome unknown

        if self.observed_steps is not None:
            visits = visits[: self.observed_steps]
        values = np.array(
            [[float(v) for v in str(visit.features).split(";")] for visit in visits]
        )
        filled, recorded = impute_trajectory(values, self.fill_values)
        if self.missing_indicators:
            filled = np.concatenate((filled, recorded), axis=1)
        first_time = visits[0].timestamp
        days = [
            (visit.timestamp - first_time).total_seconds() / SECONDS_PER_DAY
            for visit in visits
        ]
        states = [int(float(visit.state)) for visit in visits]

        if self.sample_level == "trajectory":
            # One sample: every observed visit, labelled at the last of them.
            spans = [(0, len(visits))]
        else:
            # One sample per observed visit, holding that visit alone.
            spans = [(step, step + 1) for step in range(len(visits))]

        samples = []
        for start, stop in spans:
            last = stop - 1
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "visit_id": f"{patient.patient_id}_{last}",
                    "trajectory": filled[start:stop].tolist(),
                    "times": days[start:stop],
                    "length": float(stop - start),
                    "step": last,
                    "state": states[last],
                    "outcome": outcome,
                }
            )
        return samples
