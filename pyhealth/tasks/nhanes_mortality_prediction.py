"""5-year all-cause mortality prediction from NHANES wearable activity.

Paper: Song, Yin, et al., "MotionAge: A Deep Learning Framework for Biological
Age Prediction from Wearable Activity." https://openreview.net/pdf?id=xGw1o9acWa

Cuts each :class:`~pyhealth.datasets.NHANESDataset` participant's wear-aware
5-minute epochs into fixed-length windows, each labeled with whether the
participant died within the follow-up horizon. The defaults follow the paper:
3.5-day windows, no overlap, at least 30% of epochs worn, and a 60-month
horizon measured from the NHANES interview. Optionally, the label counts only
deaths from one NCHS leading cause (``cause``).
"""

import math
from typing import Any

import numpy as np
import pandas as pd
import torch

from .base_task import BaseTask

# Covariates per ``covariate_set``, in the order they appear in the tensors.
# "clinical" is the paper's routine clinical set (MotionAge-FRC), "age_sex"
# its age-adjusted variant (MotionAge-FA); ``None`` is wearable only (-F).
NUMERIC_COVARIATES = {
    "clinical": ["age", "bmi", "waist", "dbp", "sbp"],
    "age_sex": ["age"],
}
CATEGORICAL_COVARIATES = {
    "clinical": ["sex", "income"],
    "age_sex": ["sex"],
}
# Number of codes per categorical covariate, including code 0 for missing:
# sex 1 = male, 2 = female; income = NHANES INDHHINC codes 1-13.
CATEGORY_SIZES = {"sex": 3, "income": 14}
# Underlying cause of death groups (UCOD_LEADING) in the NCHS public-use
# linked mortality files, by the names ``cause`` accepts.
LEADING_CAUSES = {
    "heart": 1,  # Diseases of heart (I00-I09, I11, I13, I20-I51)
    "cancer": 2,  # Malignant neoplasms (C00-C97)
    "chronic_lower_respiratory": 3,  # J40-J47
    "accidents": 4,  # Unintentional injuries (V01-X59, Y85-Y86)
    "cerebrovascular": 5,  # I60-I69
    "alzheimers": 6,  # Alzheimer's disease (G30)
    "diabetes": 7,  # Diabetes mellitus (E10-E14)
    "influenza_pneumonia": 8,  # J09-J18
    "kidney": 9,  # Nephritis etc. (N00-N07, N17-N19, N25-N27)
    "other": 10,  # All other causes (residual)
}


class NHANESMortalityPrediction(BaseTask):
    """Predicts death within ``followup_months`` from a window of activity.

    Each participant contributes one sample per window of ``seq_len`` epochs
    (starting every ``stride`` epochs) in which at least ``min_coverage`` of
    the epochs were worn. All windows of a participant share their label, so
    split by patient (e.g. ``PatientSplit``) and average a participant's
    window probabilities to get one prediction per participant.

    Label: 1 if ``mortstat == 1`` and ``permth_int <= followup_months``,
    else 0. Survivors followed for less than ``followup_months`` have an
    unknown label and are skipped, as are participants without follow-up.

    With ``cause`` set, the label is 1 only for a death within the horizon
    whose underlying cause (``ucod_leading``) is that cause. Deaths from
    other causes within the horizon are labeled 0, the same as survivors.
    Deaths within the horizon with no cause code are skipped. The valid
    names are the keys of ``LEADING_CAUSES`` in this module.

    The cumulative incidence function is the quantity Austin, Lee and Fine
    recommend for estimating incidence when other causes of death compete
    (Circulation 2016, https://doi.org/10.1161/CIRCULATIONAHA.115.017719).
    When no participant is censored before the horizon, its nonparametric
    estimate at the horizon is the share of participants labeled 1. In the
    2003-2004 and 2005-2006 linked mortality files every eligible survivor
    is followed for at least 155 months, so no survivor is skipped and the
    share is that estimate for any ``followup_months`` up to 155. With a
    longer horizon, survivors followed for less are skipped, and the share
    overstates the cumulative incidence.

    Sample fields:

    * ``intensity``: float ``[seq_len, 1]``, mean counts per worn minute,
      z-scored with statistics fitted on the worn epochs of the training
      split (with ``set_task(..., split=...)``; otherwise on all samples).
      Epochs that were not worn become 0 (the training mean), so models must
      use ``wear_mask`` to ignore them.
    * ``hour``: long ``[seq_len]``, hour of day 0-23.
    * ``day``: long ``[seq_len]``, day of week 0-6 (0 = Sunday).
    * ``wear_mask``: float ``[seq_len]``, 1 where the epoch was worn.
    * ``covariates`` (unless ``covariate_set`` is ``None``): float, the
      numeric covariates in ``numeric_covariates`` order, z-scored on the
      training split (with ``set_task(..., split=...)``; otherwise on all
      samples), missing values set to 0, followed by one missing-value
      indicator per covariate.
    * ``covariate_codes`` (unless ``covariate_set`` is ``None``): long, one
      code per entry of ``categorical_covariates``, 0 when missing. Sizes for
      embedding tables are in ``category_sizes``.
    * ``mortality``: binary label.
    * ``age``, ``sex`` and ``window_start``: raw values passed through
      unprocessed, for mapping risk to MotionAge and for bookkeeping.
      ``window_start`` is the index of the window's first 5-minute epoch.
      Windows start every ``stride`` epochs; a partial last window is
      dropped.

    Args:
        seq_len: Window length in 5-minute epochs. 1008 is 3.5 days; 288 is
            one day.
        stride: Epochs between window starts. Defaults to ``seq_len``
            (no overlap).
        min_coverage: Minimum fraction of worn epochs for a window to be kept.
        followup_months: Mortality horizon in months.
        covariate_set: ``"clinical"``, ``"age_sex"`` or ``None`` (wearable
            only, no covariate fields).
        wear_aware: If False, non-wear epochs are treated as real zero
            activity: ``intensity`` keeps their 0 counts and ``wear_mask`` is
            all ones. The same windows are kept either way, so the two
            settings can be compared directly.
        cause: ``None`` (the default) for all-cause mortality, or one of the
            keys of ``LEADING_CAUSES`` (for example ``"heart"`` or
            ``"cancer"``) to label only deaths from that NCHS leading cause.
            The events then need the ``ucod_leading`` attribute that
            :class:`~pyhealth.datasets.NHANESDataset` provides.

    Raises:
        ValueError: If an argument is out of range or ``cause`` is unknown.

    Examples:
        With :class:`~pyhealth.datasets.NHANESDataset`, use
        ``dataset.set_task(NHANESMortalityPrediction())``. Below, the task
        runs on one fake participant with two hours of epochs, the last 30
        minutes not worn, who died 30 months after the interview:

        >>> import tempfile
        >>> from types import SimpleNamespace
        >>> import numpy as np
        >>> import pandas as pd
        >>> from pyhealth.tasks import NHANESMortalityPrediction
        >>> epochs = pd.DataFrame({
        ...     "intensity": np.full(24, 120.0),
        ...     "wear_mask": [1] * 18 + [0] * 6,
        ...     "hour": np.arange(24) // 12,
        ...     "day": 0,
        ... })
        >>> path = f"{tempfile.mkdtemp()}/epochs.parquet"
        >>> epochs.to_parquet(path)
        >>> event = SimpleNamespace(
        ...     epoch_file=path, mortstat=1, permth_int=30, age=70, sex=1
        ... )
        >>> patient = SimpleNamespace(
        ...     patient_id="1", get_events=lambda event_type: [event]
        ... )
        >>> task = NHANESMortalityPrediction(seq_len=12, covariate_set=None)
        >>> samples = task(patient)
        >>> len(samples), samples[0]["mortality"], samples[0]["intensity"].shape
        (2, 1, (12, 1))
        >>> int(np.isnan(samples[1]["intensity"]).sum())  # epochs not worn
        6

        With ``cause="heart"``, the same death counts only if its underlying
        cause is heart disease (code 1), so a cancer death (code 2) is 0:

        >>> heart = NHANESMortalityPrediction(
        ...     seq_len=12, covariate_set=None, cause="heart"
        ... )
        >>> event.ucod_leading = 1
        >>> heart(patient)[0]["mortality"]
        1
        >>> event.ucod_leading = 2
        >>> heart(patient)[0]["mortality"]
        0
    """

    task_name: str = "NHANESMortalityPrediction"

    def __init__(
        self,
        seq_len: int = 1008,
        stride: int | None = None,
        min_coverage: float = 0.3,
        followup_months: int = 60,
        covariate_set: str | None = "clinical",
        wear_aware: bool = True,
        cause: str | None = None,
    ) -> None:
        if seq_len < 1:
            raise ValueError(f"seq_len must be at least 1, got {seq_len}")
        if stride is not None and stride < 1:
            raise ValueError(f"stride must be at least 1, got {stride}")
        if not 0.0 <= min_coverage <= 1.0:
            raise ValueError(f"min_coverage must be in [0, 1], got {min_coverage}")
        if followup_months < 1:
            raise ValueError(
                f"followup_months must be at least 1, got {followup_months}"
            )
        if covariate_set is not None and covariate_set not in NUMERIC_COVARIATES:
            raise ValueError(
                "covariate_set must be None or one of "
                f"{sorted(NUMERIC_COVARIATES)}, got {covariate_set!r}"
            )
        if cause is not None and cause not in LEADING_CAUSES:
            raise ValueError(
                f"cause must be None or one of {list(LEADING_CAUSES)}, got {cause!r}"
            )
        super().__init__()
        self.seq_len = seq_len
        self.stride = seq_len if stride is None else stride
        self.min_coverage = min_coverage
        self.followup_months = followup_months
        self.covariate_set = covariate_set
        self.wear_aware = wear_aware
        self.cause = cause
        self.numeric_covariates = list(NUMERIC_COVARIATES.get(covariate_set, []))
        self.categorical_covariates = list(
            CATEGORICAL_COVARIATES.get(covariate_set, [])
        )
        self.category_sizes = [CATEGORY_SIZES[c] for c in self.categorical_covariates]

        schema: dict[str, Any] = {
            # One feature channel, so z-scoring learns a single mean and std;
            # non-wear epochs are NaN here, so the fit uses worn epochs only.
            "intensity": (
                "tensor",
                {"normalization": "zscore", "impute_strategy": "zero"},
            ),
            "hour": ("tensor", {"dtype": torch.long}),
            "day": ("tensor", {"dtype": torch.long}),
            "wear_mask": "tensor",
        }
        if covariate_set is not None:
            schema["covariates"] = (
                "tensor",
                {
                    "normalization": "zscore",
                    "missing_indicators": True,
                    "impute_strategy": "zero",
                },
            )
            schema["covariate_codes"] = ("tensor", {"dtype": torch.long})
        self.input_schema = schema
        self.output_schema = {"mortality": "binary"}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Builds the labeled windows for one participant.

        Args:
            patient: A patient from :class:`~pyhealth.datasets.NHANESDataset`.

        Returns:
            One sample per kept window; empty if the label is unknown or no
            window has enough wear.
        """
        events = patient.get_events(event_type="nhanes")
        if not events:
            return []
        event = events[0]
        label = self._label(event)
        if label is None:
            return []
        epochs = pd.read_parquet(event.epoch_file)
        fixed = {
            "patient_id": patient.patient_id,
            "mortality": label,
            "age": _number(event.age),
            "sex": _code(event.sex, CATEGORY_SIZES["sex"]),
        }
        if self.covariate_set is not None:
            fixed["covariates"] = np.array(
                [_number(getattr(event, name)) for name in self.numeric_covariates],
                dtype=np.float32,
            )
            fixed["covariate_codes"] = np.array(
                [
                    _code(getattr(event, name), CATEGORY_SIZES[name])
                    for name in self.categorical_covariates
                ],
                dtype=np.int64,
            )
        return [{**fixed, **window} for window in self._windows(epochs)]

    def _label(self, event: Any) -> int | None:
        """Returns the horizon label, or None when it cannot be known."""
        mortstat = _number(event.mortstat)
        months = _number(event.permth_int)
        if math.isnan(months) or mortstat not in (0.0, 1.0):
            return None
        if mortstat == 1.0:
            if months > self.followup_months:
                return 0
            if self.cause is None:
                return 1
            ucod = _number(event.ucod_leading)
            if math.isnan(ucod):
                return None  # Died within the horizon, cause not recorded.
            return int(ucod == LEADING_CAUSES[self.cause])
        if months < self.followup_months:
            return None  # Alive when follow-up ended, before the horizon.
        return 0

    def _windows(self, epochs: pd.DataFrame) -> list[dict[str, Any]]:
        """Cuts one participant's epochs into windows with enough wear."""
        wear = epochs["wear_mask"].to_numpy(dtype=np.float32)
        intensity = epochs["intensity"].to_numpy(dtype=np.float32)
        if self.wear_aware:
            intensity = np.where(wear > 0, intensity, np.nan).astype(np.float32)
            mask = wear
        else:
            mask = np.ones_like(wear)
        hour = epochs["hour"].to_numpy(dtype=np.int64)
        day = epochs["day"].to_numpy(dtype=np.int64)

        windows = []
        for start in range(0, len(epochs) - self.seq_len + 1, self.stride):
            end = start + self.seq_len
            if wear[start:end].mean() < self.min_coverage:
                continue
            windows.append(
                {
                    "window_start": start,
                    "intensity": intensity[start:end, None],
                    "hour": hour[start:end],
                    "day": day[start:end],
                    "wear_mask": mask[start:end],
                }
            )
        return windows


def _number(value: Any) -> float:
    """Converts an attribute to float, with NaN for missing values."""
    if value is None:
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _code(value: Any, size: int) -> int:
    """Converts a categorical code to an int in ``1..size-1``, or 0 if missing."""
    number = _number(value)
    if math.isnan(number) or number != int(number) or not 1 <= number < size:
        return 0
    return int(number)
