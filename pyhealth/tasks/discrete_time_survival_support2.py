"""Author: Trustan Price (NetID: tpric5).

Discrete-time survival task for SUPPORT2, for MTLR-style models such as the
mixture-of-experts survival heads of Morrill et al.

Paper: Let the Experts Speak: Improving Survival Prediction & Calibration via
Mixture-of-Experts Heads, Morrill et al., ML4H 2025.
https://proceedings.mlr.press/v297/morrill26a.html
"""

import math
from collections.abc import Sequence
from typing import ClassVar, Literal

import numpy as np

from pyhealth.data import Patient

from .survival_time_to_event import SUPPORT2_FEATURES, SurvivalTimeToEventSupport2

BinSpacing = Literal["uniform", "quantile"]


def _is_blank(value: object) -> bool:
    """True for a missing SUPPORT2 value: None or an empty string."""
    return value is None or (isinstance(value, str) and not value.strip())


FeatureSet = Literal["deepsurv", "extended", "day3", "reference"]

# Extra covariates for feature_set="extended", recorded on study day 3: coma
# score, SUPPORT physiology score, APACHE III score, hospital day of study
# entry, and imputed activities-of-daily-living score. They are observed for
# all but one SUPPORT2 patient; a patient missing any of them is outside the
# cohort for the non-"deepsurv" feature sets.
SUPPORT2_EXTENDED_OBSERVED = ("scoma", "sps", "aps", "hday", "adlsc")
# Labs with Harrell's recommended "normal" fill values, as used by the
# reference implementation; each also gets a missing indicator.
SUPPORT2_EXTENDED_LABS = {
    "pafi": 333.3,
    "alb": 3.5,
    "bili": 1.01,
    "bun": 6.51,
    "urine": 2502.0,
}
# Disease group, drop-first one-hot coded (first level is the reference).
SUPPORT2_DZGROUPS = (
    "ARF/MOSF w/Sepsis",
    "CHF",
    "COPD",
    "Cirrhosis",
    "Colon Cancer",
    "Coma",
    "Lung Cancer",
    "MOSF w/Malig",
)
SUPPORT2_EXTENDED_FEATURES = (
    SUPPORT2_FEATURES
    + SUPPORT2_EXTENDED_OBSERVED
    + tuple(SUPPORT2_EXTENDED_LABS)
    + tuple(f"{lab}_missing" for lab in SUPPORT2_EXTENDED_LABS)
    + tuple(f"dzgroup={level}" for level in SUPPORT2_DZGROUPS[1:])
)
# feature_set="day3" adds other study-day-3 covariates: TISS score, pH,
# glucose, years of education, ADL scores, and the physician's 2- and
# 6-month survival estimates (each with a missing indicator, missing -> 0),
# plus income (missing is its own level).
SUPPORT2_DAY3_NUMERIC = (
    "avtisst",
    "ph",
    "glucose",
    "edu",
    "adls",
    "adlp",
    "prg2m",
    "prg6m",
)
SUPPORT2_INCOME = ("under $11k", "$11-$25k", "$25-$50k", ">$50k", "missing")
# feature_set="reference" also adds covariates the reference code uses that
# are not baseline predictors: whole-stay hospital charges and costs (they
# accumulate until discharge or death), the SUPPORT prognostic model's own
# survival estimates (fitted on this cohort's outcomes), and the
# do-not-resuscitate status and the study day it was written.
SUPPORT2_OUTCOME_ADJACENT_NUMERIC = (
    "charges",
    "totcst",
    "totmcst",
    "surv2m",
    "surv6m",
    "dnrday",
)
SUPPORT2_DNR = ("no dnr", "dnr after sadm", "dnr before sadm", "missing")


def _numeric_with_indicators(names: tuple[str, ...]) -> tuple[str, ...]:
    """Feature names for values followed by one missing indicator each."""
    return names + tuple(f"{name}_missing" for name in names)


SUPPORT2_DAY3_FEATURES = (
    SUPPORT2_EXTENDED_FEATURES
    + _numeric_with_indicators(SUPPORT2_DAY3_NUMERIC)
    + tuple(f"income={level}" for level in SUPPORT2_INCOME[1:])
)
SUPPORT2_REFERENCE_FEATURES = (
    SUPPORT2_DAY3_FEATURES
    + _numeric_with_indicators(SUPPORT2_OUTCOME_ADJACENT_NUMERIC)
    + tuple(f"dnr={level}" for level in SUPPORT2_DNR[1:])
)
SUPPORT2_FEATURE_SETS = {
    "deepsurv": SUPPORT2_FEATURES,
    "extended": SUPPORT2_EXTENDED_FEATURES,
    "day3": SUPPORT2_DAY3_FEATURES,
    "reference": SUPPORT2_REFERENCE_FEATURES,
}


def fit_time_bin_edges(
    durations: Sequence[float],
    num_bins: int,
    spacing: BinSpacing = "uniform",
    merge_ties: bool = False,
) -> list[float]:
    """Fit the upper edges of discrete survival time bins on training times.

    Bin ``k`` covers ``(edges[k - 1], edges[k]]`` (bin 0 starts at 0), and any
    time above ``edges[-1]`` falls in an extra overflow bin, so a model sees
    ``num_bins + 1`` categories. Call this on training patients only, then
    pass the edges to :class:`DiscreteTimeSurvivalSupport2` for every split,
    so validation and test times never influence the discretization.

    Args:
        durations: Positive observed times (events and censoring) of the
            training patients, in the same units the task emits.
        num_bins: Number of finite bins, at least 1.
        spacing: ``"uniform"`` splits ``(0, max]`` into equal widths, as the
            reference implementation does. ``"quantile"`` puts equal numbers
            of training times in each bin, which suits skewed times.
        merge_ties: For quantile spacing, merge edges that coincide because
            many training times are tied (SUPPORT2 records whole days), and
            return fewer than ``num_bins`` edges instead of raising.

    Returns:
        Strictly increasing edges whose last value is the largest training
        time: ``num_bins`` of them, or fewer when ``merge_ties`` merges
        tied quantile edges.

    Raises:
        ValueError: For an invalid ``num_bins`` or ``spacing``, non-positive or
            non-finite durations, or quantile edges that collapse because too
            many training times are tied.

    Examples:
        >>> fit_time_bin_edges([1.0, 2.0, 3.0, 4.0], num_bins=2)
        [2.0, 4.0]
        >>> fit_time_bin_edges([1.0, 2.0, 3.0, 4.0], 2, spacing="quantile")
        [2.5, 4.0]
        >>> fit_time_bin_edges([1.0, 1.0, 1.0, 1.0, 9.0], 4, spacing="quantile")
        Traceback (most recent call last):
        ...
        ValueError: quantile edges collapse: only 2 distinct edges for 4 bins
        >>> fit_time_bin_edges([1.0, 1.0, 1.0, 1.0, 9.0], 4, "quantile", True)
        [1.0, 9.0]
    """
    if isinstance(num_bins, bool) or not isinstance(num_bins, int) or num_bins < 1:
        raise ValueError("num_bins must be a positive integer")
    if spacing not in ("uniform", "quantile"):
        raise ValueError("spacing must be 'uniform' or 'quantile'")
    times = np.asarray(durations, dtype=float).reshape(-1)
    if times.size == 0:
        raise ValueError("durations must be nonempty")
    if not np.isfinite(times).all() or (times <= 0).any():
        raise ValueError("durations must be finite and positive")
    if spacing == "uniform":
        edges = np.linspace(0.0, times.max(), num_bins + 1)[1:]
    else:
        edges = np.quantile(times, np.arange(1, num_bins + 1) / num_bins)
        edges[-1] = times.max()
        if merge_ties:
            edges = np.unique(edges)
        elif np.unique(edges).size < num_bins:
            raise ValueError(
                f"quantile edges collapse: only {np.unique(edges).size} "
                f"distinct edges for {num_bins} bins"
            )
    return [float(e) for e in edges]


class DiscreteTimeSurvivalSupport2(SurvivalTimeToEventSupport2):
    """Discrete-time death prediction for SUPPORT2 with configurable time bins.

    Use with :class:`~pyhealth.datasets.Support2Dataset`. This task
    subclasses :class:`~pyhealth.tasks.SurvivalTimeToEventSupport2` on
    purpose: it reuses that task's tested SUPPORT2 parsing, validation and
    27-feature encoding (and its public ``SUPPORT2_FEATURES`` names) instead
    of duplicating them, and only adds binning, a horizon and extra feature
    sets on top. The cohort is that of the parent task (the 8,873
    patients with all eight numeric covariates observed); the non-"deepsurv"
    feature sets also drop patients missing a day-3 score (one patient in
    SUPPORT2, leaving 8,872), so build splits from patients present in every
    feature set you compare. The task adds a
    zero-based ``time_bin`` label from bin edges fitted on training patients
    with :func:`fit_time_bin_edges`, an optional prediction horizon, and a
    choice of feature set:

    * ``"deepsurv"`` (default): the parent task's 27 features, the DeepSurv
      benchmark representation.
    * ``"extended"``: those 27 plus the day-3 coma score, SUPPORT
      physiology score, APACHE III score, study-entry hospital day and ADL
      score; five labs (PaO2/FiO2, albumin, bilirubin, BUN, urine output)
      filled with Harrell's normal values plus missing indicators; and the
      one-hot disease group, for 49 features
      (``SUPPORT2_EXTENDED_FEATURES``). These carry most of the prognostic
      signal. The physiology scores are measured on study day 3, so this
      setting predicts from day 3, not from admission.
    * ``"day3"``: ``"extended"`` plus the other day-3 covariates (TISS,
      pH, glucose, education, ADL scores, the physician's 2- and 6-month
      survival estimates, income), each with a missing indicator: 69
      features.
    * ``"reference"``: ``"day3"`` plus inputs the reference implementation
      of Morrill et al. uses that are not baseline predictors: whole-stay
      charges and costs, the SUPPORT model's own survival estimates, and
      do-not-resuscitate status and day: 84 features. Use it only to
      reproduce the paper's setting; ``"day3"`` versus ``"reference"``
      measures how much these inputs inflate the scores.

    Time origin: SUPPORT2 measures physiology on study day 3, while
    ``d.time`` counts from study entry, and patients who died before day 3
    are kept (138 of 9,105). So every feature set, ``"deepsurv"`` included,
    is a day-3 model scored from study entry, not a strict landmark analysis.
    "Excluding outcome-adjacent inputs" here means leaving out whole-stay
    costs, model-derived survival estimates and DNR fields, not removing all
    possible look-ahead.

    Label convention, matching
    :class:`~pyhealth.models.PersonalizedSurvivalMoE` and
    :class:`~pyhealth.models.AdjustableSurvivalMoE`: an observed death is in
    the bin containing its time; a censored patient is in the bin containing
    its censoring time and is treated as surviving at least to that bin;
    times above the last edge are in the overflow bin ``len(bin_edges)``.

    Args:
        bin_edges: Strictly increasing positive upper edges from
            :func:`fit_time_bin_edges`, in the units emitted after
            ``time_divisor`` and ``time_offset`` are applied.
        horizon: Optional administrative censoring time in the same units.
            Deaths after it become censored at ``horizon``, which turns the
            task into "survival within the horizon". ``None`` keeps all
            follow-up.
        feature_set: ``"deepsurv"`` (27 features), ``"extended"`` (49),
            ``"day3"`` (69) or ``"reference"`` (84).
        feature_mean: Optional training means, one per feature of the chosen
            set (see :attr:`feature_names`).
        feature_scale: Matching positive training standard deviations.
        time_divisor: Positive divisor for ``d.time`` (days). Default 1.0.
        time_offset: Non-negative value added after dividing. Default 0.0.

    Examples:
        >>> from pyhealth.tasks import DiscreteTimeSurvivalSupport2
        >>> from pyhealth.tasks import fit_time_bin_edges
        >>> edges = fit_time_bin_edges([10.0, 50.0, 400.0, 900.0], num_bins=4)
        >>> task = DiscreteTimeSurvivalSupport2(bin_edges=edges, horizon=365.0)
        >>> task.output_schema
        {'time_bin': 'tensor', 'event': 'tensor', 'duration': 'tensor'}
        >>> task.time_to_bin(10.0), task.time_to_bin(1000.0)
        (0, 4)
    """

    task_name = "DiscreteTimeSurvivalSupport2"
    input_schema: ClassVar[dict[str, str]] = {"features": "tensor"}
    output_schema: ClassVar[dict[str, str]] = {
        "time_bin": "tensor",
        "event": "tensor",
        "duration": "tensor",
    }

    def __init__(
        self,
        bin_edges: Sequence[float],
        horizon: float | None = None,
        feature_set: FeatureSet = "deepsurv",
        feature_mean: Sequence[float] | None = None,
        feature_scale: Sequence[float] | None = None,
        time_divisor: float = 1.0,
        time_offset: float = 0.0,
    ) -> None:
        # The parent parses raw features; scaling happens here, after any
        # extended features are appended.
        super().__init__(time_divisor=time_divisor, time_offset=time_offset)
        if feature_set not in SUPPORT2_FEATURE_SETS:
            raise ValueError(
                f"feature_set must be one of {sorted(SUPPORT2_FEATURE_SETS)}"
            )
        self.feature_set = feature_set
        self.feature_names: tuple[str, ...] = SUPPORT2_FEATURE_SETS[feature_set]
        if (feature_mean is None) != (feature_scale is None):
            raise ValueError("Supply both feature_mean and feature_scale, or neither")
        # Stored under new names: the parent's feature_mean/feature_scale
        # stay None so the first 27 features are not scaled twice.
        self.input_mean: list[float] | None = None
        self.input_scale: list[float] | None = None
        if feature_mean is not None:
            mean = np.asarray(feature_mean, dtype=float)
            scale = np.asarray(feature_scale, dtype=float)
            n = len(self.feature_names)
            if (
                mean.shape != (n,)
                or scale.shape != (n,)
                or not np.isfinite(mean).all()
                or not np.isfinite(scale).all()
                or (scale <= 0).any()
            ):
                raise ValueError(f"Expected {n} finite means and {n} positive scales")
            self.input_mean, self.input_scale = mean.tolist(), scale.tolist()
        edges = np.asarray(bin_edges, dtype=float).reshape(-1)
        if edges.size == 0:
            raise ValueError("bin_edges must be nonempty")
        if not np.isfinite(edges).all() or (edges <= 0).any():
            raise ValueError("bin_edges must be finite and positive")
        if (np.diff(edges) <= 0).any():
            raise ValueError("bin_edges must be strictly increasing")
        if horizon is not None:
            horizon = float(horizon)
            if not math.isfinite(horizon) or horizon <= 0:
                raise ValueError("horizon must be finite and positive")
        self.bin_edges: list[float] = edges.tolist()
        self.horizon = horizon

    @property
    def num_categories(self) -> int:
        """Number of model output categories: finite bins plus overflow."""
        return len(self.bin_edges) + 1

    def time_to_bin(self, time: float) -> int:
        """Map one time to its zero-based category.

        Args:
            time: Positive time in task units.

        Returns:
            Index ``k`` with ``edges[k - 1] < time <= edges[k]``, or
            ``len(bin_edges)`` for times above the last edge.
        """
        return int(np.searchsorted(self.bin_edges, time, side="left"))

    @staticmethod
    def _optional_numeric(attrs: dict, names: tuple[str, ...]) -> list[float]:
        """Values (missing -> 0) followed by one missing indicator per name."""
        blanks = [_is_blank(attrs.get(name)) for name in names]
        values = [0.0 if b else float(attrs[n]) for n, b in zip(names, blanks)]
        return values + [float(b) for b in blanks]

    @staticmethod
    def _onehot(attrs: dict, name: str, levels: tuple[str, ...]) -> list[float]:
        """Drop-first one-hot code; a blank value maps to the "missing" level."""
        value = attrs.get(name)
        value = "missing" if _is_blank(value) else str(value).strip()
        if value not in levels:
            raise ValueError(f"unknown SUPPORT2 {name} level {value!r}")
        return [float(value == level) for level in levels[1:]]

    def _extended_features(self, patient: Patient) -> list[float] | None:
        """Encode the extra covariates, or None if an observed one is blank."""
        attrs = patient.get_events("support2")[0].attr_dict
        values = []
        for name in SUPPORT2_EXTENDED_OBSERVED:
            if _is_blank(attrs.get(name)):
                return None
            values.append(float(attrs[name]))
        missing = []
        for name, fill in SUPPORT2_EXTENDED_LABS.items():
            blank = _is_blank(attrs.get(name))
            values.append(fill if blank else float(attrs[name]))
            missing.append(float(blank))
        group = str(attrs.get("dzgroup") or "").strip()
        if group not in SUPPORT2_DZGROUPS:
            raise ValueError(
                f"SUPPORT2 record {patient.patient_id}: unknown dzgroup {group!r}"
            )
        out = values + missing
        out += [float(group == level) for level in SUPPORT2_DZGROUPS[1:]]
        if self.feature_set in ("day3", "reference"):
            out += self._optional_numeric(attrs, SUPPORT2_DAY3_NUMERIC)
            out += self._onehot(attrs, "income", SUPPORT2_INCOME)
        if self.feature_set == "reference":
            out += self._optional_numeric(attrs, SUPPORT2_OUTCOME_ADJACENT_NUMERIC)
            out += self._onehot(attrs, "dnr", SUPPORT2_DNR)
        if not all(math.isfinite(v) for v in out):
            raise ValueError(
                f"SUPPORT2 record {patient.patient_id}: non-finite feature"
            )
        return out

    def __call__(self, patient: Patient) -> list[dict]:
        """Return one discrete-time sample, or none outside the cohort.

        Args:
            patient: Patient with exactly one ``support2`` event.

        Returns:
            ``[]`` if a numeric covariate is missing, else one sample with
            ``patient_id``, ``features``, ``time_bin: [k]``, ``event: [0|1]``
            and ``duration: [time]`` (after any horizon censoring), where
            ``duration`` is kept for censoring-aware evaluation metrics.

        Raises:
            ValueError: For invalid source values, as in the parent task.
        """
        samples = super().__call__(patient)
        if samples and self.feature_set != "deepsurv":
            extra = self._extended_features(patient)
            if extra is None:
                return []
            samples[0]["features"] = list(samples[0]["features"]) + extra
        for sample in samples:
            if self.input_mean is not None:
                sample["features"] = (
                    (np.asarray(sample["features"]) - self.input_mean)
                    / self.input_scale
                ).tolist()
                if not all(math.isfinite(v) for v in sample["features"]):
                    raise ValueError("Standardized SUPPORT2 features must be finite")
            time, event = sample["duration"][0], int(sample["event"][0])
            if self.horizon is not None and time > self.horizon:
                time, event = self.horizon, 0
            sample["duration"] = [time]
            sample["event"] = [event]
            sample["time_bin"] = [self.time_to_bin(time)]
        return samples
