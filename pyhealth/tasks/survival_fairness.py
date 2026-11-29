# Authors: Brian Paspuel (bpaspuel3) and Oladele Oluwaseun (ooladele8).
# Distributionally Robust Survival Analysis: A Novel Fairness Loss Without
# Demographics, Hu and Chen, ML4H 2022. https://arxiv.org/abs/2211.10508
"""Survival tasks with evaluation-only group labels, and their preprocessing.

The workflow keeps every fitted statistic inside the training split:

1. ``raw = dataset.set_task(Task())`` gives unscaled features (missing = NaN).
2. :func:`survival_split_ids` fixes the test set and draws a validation set.
3. :func:`fit_survival_preprocessing` fits group medians, means and scales on
   the training patients only.
4. ``dataset.set_task(Task(**stats))`` gives model-ready samples.

Each sample holds ``features`` (model input), ``duration`` and ``event``
(labels), and binary group fields for fairness evaluation. The group fields
also select the imputation median; the training loss must not read them.

Feature choices, encodings and group-median imputation follow the authors'
public code (https://github.com/discovershu/DRO_COX), reimplemented here.
Unlike that code, statistics are fitted on training patients by default.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike
from sklearn.model_selection import train_test_split

from pyhealth.data import Patient

from .base_task import BaseTask

FLC_FEATURES = ("age", "creatinine", "flc.grp", "kappa", "lambda", "sex")
SUPPORT2_FAIRNESS_FEATURES = (
    "age",
    "sex",
    "race",
    "num.co",
    "diabetes",
    "dementia",
    "ca",
    "meanbp",
    "hrt",
    "resp",
    "temp",
    "wblc",
    "sod",
    "crea",
)
AGE_THRESHOLD = 65.0
# Binary group fields, in the order that indexes imputation groups.
GROUP_FIELDS = ("age_group", "gender_group", "race_group")

_FLC_CODES = {"sex": {"f": 0.0, "m": 1.0}}
_SUPPORT2_CODES = {
    "sex": {"female": 0.0, "male": 1.0},
    "race": {"white": 1.0, "black": 0.0, "asian": 0.0, "hispanic": 0.0, "other": 0.0},
    "ca": {"no": 0.0, "yes": 1.0, "metastatic": 2.0},
}
_MISSING = ("", "na", "nan", "none", "?")


def _group_index(sample: Mapping) -> int:
    """Number the demographic combination of a sample, from 0 to 2**k - 1.

    Args:
        sample: Sample holding any of the group fields.

    Returns:
        Integer index of the combination.

    Example:
        >>> _group_index({"age_group": 1, "gender_group": 0})
        2
    """
    index = 0
    for field in GROUP_FIELDS:
        if field in sample:
            index = 2 * index + int(sample[field])
    return index


def _encode(record: Mapping, name: str, codes: Mapping, source_id: str) -> float:
    """Return one numeric feature, or NaN when the source value is missing.

    Args:
        record: One source row.
        name: Column to read.
        codes: ``{column: {text: number}}`` for categorical columns.
        source_id: Row identifier used in error messages.

    Returns:
        The value as a float.

    Example:
        >>> _encode({"age": "65"}, "age", {}, "p0")
        65.0
    """
    if name not in record:
        raise ValueError(f"Record {source_id}: missing column {name}")
    raw = record[name]
    text = "" if raw is None else str(raw).strip().lower()
    if text in _MISSING:
        return math.nan
    if name in codes:
        if text not in codes[name]:
            raise ValueError(f"Record {source_id}: unknown {name} {raw!r}")
        return codes[name][text]
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"Record {source_id}: non-numeric {name} {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Record {source_id}: {name} must be finite")
    return value


class _SurvivalFairnessTask(BaseTask):
    """Shared logic of the two tasks. Subclasses define the source table.

    Example:
        >>> task = SurvivalFairnessFLC(exclude_features=("age",))  # a subclass
    """

    table: ClassVar[str]
    features: ClassVar[tuple[str, ...]]
    codes: ClassVar[Mapping]
    time_column: ClassVar[str]
    n_groups: ClassVar[int]
    input_schema: ClassVar[dict[str, str]] = {"features": "tensor"}
    output_schema: ClassVar[dict[str, str]] = {"duration": "tensor", "event": "tensor"}

    def __init__(
        self,
        impute_values: Sequence[Sequence[float]] | None = None,
        feature_mean: Sequence[float] | None = None,
        feature_scale: Sequence[float] | None = None,
        exclude_features: Sequence[str] = (),
    ) -> None:
        """Store the feature selection and preprocessing statistics.

        Args:
            impute_values: Optional replacements for missing values.
            feature_mean: Optional per-feature means.
            feature_scale: Matching positive scales.
            exclude_features: Features to leave out of the model input.

        Raises:
            ValueError: For unknown or excessive exclusions, or statistics of
                the wrong shape.

        Example:
            >>> task = SurvivalFairnessFLC(exclude_features=("age", "sex"))
            >>> len(task.features)
            4
        """
        super().__init__()
        excluded = set(exclude_features)
        unknown = sorted(excluded - set(self.features))
        if unknown:
            raise ValueError(f"exclude_features: unknown {unknown}")
        # Every source feature is still read: the group fields need some of them.
        self.source_features = type(self).features
        self.features = tuple(f for f in self.source_features if f not in excluded)
        if not self.features:
            raise ValueError("exclude_features leaves no feature")
        if (feature_mean is None) != (feature_scale is None):
            raise ValueError("Supply both feature_mean and feature_scale, or neither")
        width = (len(self.features),)
        self.impute_values = self._check(
            "impute_values", impute_values, (self.n_groups, *width)
        )
        self.feature_mean = self._check("feature_mean", feature_mean, width)
        self.feature_scale = self._check("feature_scale", feature_scale, width)
        if self.feature_scale is not None and min(self.feature_scale) <= 0:
            raise ValueError("feature_scale values must be positive")

    @staticmethod
    def _check(
        name: str, values: ArrayLike | None, shape: tuple[int, ...]
    ) -> list | None:
        """Return finite statistics of the given shape as lists, or None.

        Args:
            name: Argument name used in error messages.
            values: Statistics, or None.
            shape: Required array shape.

        Returns:
            Nested lists of floats, or None.

        Example:
            >>> _SurvivalFairnessTask._check("feature_mean", [0, 1], (2,))
            [0.0, 1.0]
        """
        if values is None:
            return None
        array = np.asarray(values, dtype=float)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"{name} must be finite with shape {shape}")
        return array.tolist()

    def _groups(self, record: Mapping, values: dict, source_id: str) -> dict:
        """Group fields of one record. Subclasses must define them.

        Args:
            record: One source row.
            values: Numeric features of the row.
            source_id: Row identifier used in error messages.

        Returns:
            ``{group field: 0 or 1}``.

        Example:
            >>> task = SurvivalFairnessFLC()  # a subclass
            >>> task._groups({}, {"age": 70.0, "sex": 1.0}, "p0")
            {'age_group': 1, 'gender_group': 1}
        """
        raise NotImplementedError

    def _transform(self, values: dict, groups: dict) -> dict:
        """Replace source values by model inputs. Unchanged by default.

        Args:
            values: Numeric features of one row.
            groups: Group fields of the row.

        Returns:
            The features as they enter the model.

        Example:
            >>> SurvivalFairnessFLC()._transform({"age": 70.0}, {})
            {'age': 70.0}
        """
        return values

    def __call__(self, patient: Patient) -> list[dict]:
        """Convert one patient record into one survival sample.

        Args:
            patient: Patient with exactly one event in the source table.

        Returns:
            A one-element list with ``patient_id``, ``features``,
            ``duration``, ``event`` and the group fields.

        Raises:
            ValueError: For an invalid label, category or number, a missing
                group attribute, or other than one source record.

        Examples:
            >>> from datetime import datetime
            >>> import polars as pl
            >>> from pyhealth.data import Patient
            >>> from pyhealth.tasks import SurvivalFairnessFLC
            >>> row = {"patient_id": "p", "event_type": "flc",
            ...        "timestamp": datetime(2000, 1, 1)}
            >>> values = {"age": "70", "sex": "F", "kappa": "1.5", "lambda": "2",
            ...           "flc.grp": "7", "creatinine": "1.1", "futime": "100",
            ...           "death": "1"}
            >>> row.update({f"flc/{k}": v for k, v in values.items()})
            >>> sample = SurvivalFairnessFLC()(Patient("p", pl.DataFrame([row])))[0]
            >>> sample["duration"], sample["event"], sample["age_group"]
            ([100.0], [1.0], 1)
        """
        events = patient.get_events(self.table)
        if len(events) != 1:
            raise ValueError(
                f"Record {patient.patient_id}: expected exactly one {self.table} "
                f"event, got {len(events)}"
            )
        record, source_id = events[0].attr_dict, patient.patient_id
        values = {
            name: _encode(record, name, self.codes, source_id)
            for name in self.source_features
        }
        time = _encode(record, self.time_column, {}, source_id)
        event = _encode(record, "death", {}, source_id)
        # Zero follow-up is valid: three FLC participants have futime 0.
        if not time >= 0:
            raise ValueError(f"Record {source_id}: {self.time_column} must be >= 0")
        if event not in (0.0, 1.0):
            raise ValueError(f"Record {source_id}: death must be 0 or 1")
        groups = self._groups(record, values, source_id)
        values = self._transform(values, groups)

        x = np.array([values[name] for name in self.features], dtype=float)
        if self.impute_values is not None:
            x = np.where(np.isnan(x), self.impute_values[_group_index(groups)], x)
        if self.feature_mean is not None:
            if np.isnan(x).any():
                raise ValueError(
                    f"Record {source_id}: missing features need impute_values"
                )
            x = (x - self.feature_mean) / self.feature_scale
        return [
            {
                "patient_id": source_id,
                "features": x.tolist(),
                "duration": [time],
                "event": [event],
                **groups,
            }
        ]


def _binary_groups(values: dict, source_id: str) -> dict:
    """Age and gender groups, computed from unscaled source values.

    Args:
        values: Numeric features including ``age`` and ``sex``.
        source_id: Row identifier used in error messages.

    Returns:
        ``age_group`` and ``gender_group``.

    Example:
        >>> _binary_groups({"age": 70.0, "sex": 0.0}, "p0")
        {'age_group': 1, 'gender_group': 0}
    """
    if math.isnan(values["age"]) or math.isnan(values["sex"]):
        raise ValueError(f"Record {source_id}: age and sex are needed for groups")
    return {
        "age_group": int(values["age"] > AGE_THRESHOLD),
        "gender_group": int(values["sex"]),
    }


class SurvivalFairnessFLC(_SurvivalFairnessTask):
    """Time to death in FLC with age and gender groups.

    Use with :class:`~pyhealth.datasets.FLCDataset`. Features, in order, are
    ``age, creatinine, flc.grp, kappa, lambda, sex`` (female 0, male 1), the
    six used by the authors' code. Only ``creatinine`` has missing values.
    Durations are in days.

    Group fields: ``age_group`` (0 for age <= 65, 1 above) and
    ``gender_group`` (0 female, 1 male).

    Args:
        impute_values: Optional 4 x 6 replacements for missing values, one row
            per group ``2 * age_group + gender_group``.
        feature_mean: Optional per-feature means from the training split.
        feature_scale: Matching positive scales. Give both or neither.
        exclude_features: Names in ``FLC_FEATURES`` to leave out of
            ``features``, for example ``("age", "sex")``. Group fields are
            unaffected. Statistics must match the features that remain.

    Examples:
        >>> from pyhealth.tasks import SurvivalFairnessFLC
        >>> len(SurvivalFairnessFLC().features)
        6
        >>> SurvivalFairnessFLC(exclude_features=("age", "sex")).features
        ('creatinine', 'flc.grp', 'kappa', 'lambda')
    """

    task_name = "SurvivalFairnessFLC"
    table = "flc"
    features = FLC_FEATURES
    codes = _FLC_CODES
    time_column = "futime"
    n_groups = 4

    def _groups(self, record: Mapping, values: dict, source_id: str) -> dict:
        """Age and gender groups.

        Args:
            record: One source row.
            values: Numeric features of the row.
            source_id: Row identifier used in error messages.

        Returns:
            ``age_group`` and ``gender_group``.

        Example:
            >>> SurvivalFairnessFLC()._groups({}, {"age": 60.0, "sex": 0.0}, "p0")
            {'age_group': 0, 'gender_group': 0}
        """
        return _binary_groups(values, source_id)


class SurvivalFairnessSupport2(_SurvivalFairnessTask):
    """Time to death in SUPPORT2 with age, gender and race groups.

    Use with :class:`~pyhealth.datasets.Support2Dataset`. All 9,105 patients
    are kept. The 14 features are listed in ``SUPPORT2_FAIRNESS_FEATURES``.
    As in the authors' code, ``age`` enters as 0 (<= 65) or 1 (> 65), ``sex``
    as female 0 / male 1, ``race`` as white 1 / otherwise 0 (unrecorded
    included) and ``ca`` as no 0, yes 1, metastatic 2. Missing values stay NaN
    until ``impute_values`` is given. Durations are in days.

    Unlike :class:`~pyhealth.tasks.SurvivalTimeToEventSupport2`, which drops
    incomplete records and one-hot codes categories (8,873 patients, 27
    features), this task follows the fairness paper's cohort.

    Group fields: ``age_group`` (1 above 65), ``gender_group`` (1 male) and
    ``race_group`` (1 white, 0 otherwise).

    Args:
        impute_values: Optional 8 x 14 replacements for missing values, one row
            per group ``4 * age_group + 2 * gender_group + race_group``.
        feature_mean: Optional per-feature means from the training split.
        feature_scale: Matching positive scales. Give both or neither.
        exclude_features: Names in ``SUPPORT2_FAIRNESS_FEATURES`` to leave out
            of ``features``. Group fields are unaffected, and statistics must
            match the features that remain.
        binarize_age: If True (default, as in the authors' code) ``age`` enters
            as 0 or 1; otherwise in years.

    Examples:
        >>> from pyhealth.tasks import SurvivalFairnessSupport2
        >>> len(SurvivalFairnessSupport2.features)
        14
    """

    task_name = "SurvivalFairnessSupport2"
    table = "support2"
    features = SUPPORT2_FAIRNESS_FEATURES
    codes = _SUPPORT2_CODES
    time_column = "d.time"
    n_groups = 8

    def __init__(
        self,
        impute_values: Sequence[Sequence[float]] | None = None,
        feature_mean: Sequence[float] | None = None,
        feature_scale: Sequence[float] | None = None,
        exclude_features: Sequence[str] = (),
        binarize_age: bool = True,
    ) -> None:
        """Store the age encoding and the options shared by both tasks.

        Args:
            impute_values: Optional replacements for missing values.
            feature_mean: Optional per-feature means.
            feature_scale: Matching positive scales.
            exclude_features: Features to leave out of the model input.
            binarize_age: Whether ``age`` enters as an indicator of > 65.

        Example:
            >>> task = SurvivalFairnessSupport2(binarize_age=False)
        """
        super().__init__(impute_values, feature_mean, feature_scale, exclude_features)
        self.binarize_age = bool(binarize_age)

    def _groups(self, record: Mapping, values: dict, source_id: str) -> dict:
        """Age, gender and race groups; unrecorded race counts as not white.

        Args:
            record: One source row.
            values: Numeric features of the row.
            source_id: Row identifier used in error messages.

        Returns:
            ``age_group``, ``gender_group`` and ``race_group``.

        Example:
            >>> values = {"age": 70.0, "sex": 0.0, "race": 1.0}
            >>> SurvivalFairnessSupport2()._groups({}, values, "p0")["race_group"]
            1
        """
        groups = _binary_groups(values, source_id)
        race = values["race"]
        groups["race_group"] = 0 if math.isnan(race) else int(race)
        return groups

    def _transform(self, values: dict, groups: dict) -> dict:
        """Code race as 0/1 and, unless disabled, age as 0/1.

        Args:
            values: Numeric features of one row.
            groups: Group fields of the row.

        Returns:
            A copy with coded ``age`` and ``race``.

        Example:
            >>> groups = {"age_group": 1, "race_group": 0}
            >>> task = SurvivalFairnessSupport2()
            >>> task._transform({"age": 70.0, "race": 0.0}, groups)
            {'age': 1.0, 'race': 0.0}
        """
        age = float(groups["age_group"]) if self.binarize_age else values["age"]
        return {**values, "age": age, "race": float(groups["race_group"])}


def survival_split_ids(
    patient_ids: Sequence[str],
    events: Sequence[float],
    repeat: int,
    test_fraction: float = 0.2,
    val_fraction: float = 0.2,
    seed: int = 7,
) -> dict[str, list[str]]:
    """Make one fixed test set and a new validation set for each repeat.

    Both cuts are stratified on the event indicator, as in the authors' code.
    The test set depends only on ``seed`` and the data, so it is the same for
    every ``repeat``, as the paper describes. (The released code instead
    redraws the test set when its seed changes.) Validation uses random state
    ``seed + repeat``. Input order does not matter.

    Args:
        patient_ids: Unique patient identifiers.
        events: Matching event indicators (1 observed, 0 censored).
        repeat: Experimental repeat, 0 or larger.
        test_fraction: Share of all patients held out for testing.
        val_fraction: Share of the non-test patients used for validation.
        seed: Base random seed. The authors' examples use 7.

    Returns:
        ``{"train": [...], "val": [...], "test": [...]}``.

    Raises:
        ValueError: For duplicate IDs, mismatched lengths, invalid arguments,
            or classes too small to stratify.

    Examples:
        >>> from pyhealth.tasks import survival_split_ids
        >>> ids = [str(i) for i in range(100)]
        >>> events = [i % 2 for i in range(100)]
        >>> first = survival_split_ids(ids, events, repeat=0)
        >>> [len(first[k]) for k in ("train", "val", "test")]
        [64, 16, 20]
        >>> first["test"] == survival_split_ids(ids, events, repeat=1)["test"]
        True
    """
    ids = [str(i) for i in patient_ids]
    if len(set(ids)) != len(ids):
        raise ValueError("patient_ids must be unique")
    if len(events) != len(ids):
        raise ValueError("events must match patient_ids in length")
    if repeat < 0 or seed < 0:
        raise ValueError("repeat and seed must be non-negative")
    if not (0 < test_fraction < 1 and 0 < val_fraction < 1):
        raise ValueError("fractions must be between 0 and 1")
    pairs = sorted(zip(ids, (int(e) for e in events)))
    ids, labels = [p[0] for p in pairs], [p[1] for p in pairs]
    rest, test, rest_labels, _ = train_test_split(
        ids, labels, test_size=test_fraction, stratify=labels, random_state=seed
    )
    train, val = train_test_split(
        rest,
        test_size=val_fraction,
        stratify=rest_labels,
        random_state=seed + repeat,
    )
    return {"train": train, "val": val, "test": test}


def fit_survival_preprocessing(
    samples: Iterable[Mapping],
    train_ids: Iterable[str],
    impute_ids: Iterable[str] | None = None,
) -> dict[str, list]:
    """Fit group-median imputation and standardization.

    A missing value is replaced by the median of patients in the same
    demographic group (every combination of the sample's group fields). A group
    with no observed value uses the overall median. Means and standard
    deviations are computed on the imputed training patients (population form,
    as in scikit-learn's ``StandardScaler``); constant features get scale 1.

    Args:
        samples: Samples from a survival fairness task built with no
            arguments, so ``features`` are unscaled and missing values NaN.
        train_ids: Patients used to fit means and scales. For DRO-COX (SPLIT)
            the authors' code passes only the first half, D1.
        impute_ids: Patients used to fit medians; defaults to ``train_ids``.
            Passing every ID mimics the authors' code, which lets held-out
            patients influence imputation.

    Returns:
        ``impute_values`` (groups x features), ``feature_mean`` and
        ``feature_scale``, ready to pass to the task constructor.

    Raises:
        ValueError: If IDs are absent from the samples, or a feature is
            missing for every patient used for medians.

    Examples:
        >>> from pyhealth.tasks import fit_survival_preprocessing
        >>> samples = [
        ...     {"patient_id": "a", "features": [1.0], "age_group": 0},
        ...     {"patient_id": "b", "features": [3.0], "age_group": 1},
        ...     {"patient_id": "c", "features": [100.0], "age_group": 1},
        ... ]
        >>> fit_survival_preprocessing(samples, ["a", "b"])
        {'impute_values': [[1.0], [3.0]], 'feature_mean': [2.0], 'feature_scale': [1.0]}
    """
    train = {str(i) for i in train_ids}
    impute = train if impute_ids is None else {str(i) for i in impute_ids}
    rows, n_fields = {}, 0
    for sample in samples:
        patient_id = str(sample["patient_id"])
        if patient_id in train or patient_id in impute:
            x = np.asarray(sample["features"], dtype=float)
            rows[patient_id] = (x, _group_index(sample))
            n_fields = sum(field in sample for field in GROUP_FIELDS)
    if not train or not impute or not (train | impute) <= rows.keys():
        raise ValueError("train_ids and impute_ids must be non-empty and in samples")
    x = np.stack([rows[i][0] for i in sorted(impute)])
    group = np.array([rows[i][1] for i in sorted(impute)])
    if np.isnan(x).all(axis=0).any():
        raise ValueError("a feature is missing for every imputation patient")
    overall = np.nanmedian(x, axis=0)
    medians = np.tile(overall, (2**n_fields, 1))
    for g in range(len(medians)):
        members = x[group == g]
        observed = ~np.isnan(members).all(axis=0)
        if observed.any():
            medians[g, observed] = np.nanmedian(members[:, observed], axis=0)
    x = np.stack([rows[i][0] for i in sorted(train)])
    group = np.array([rows[i][1] for i in sorted(train)])
    x = np.where(np.isnan(x), medians[group], x)
    constant = np.ptp(x, axis=0) == 0
    scale = np.where(constant, 1.0, x.std(axis=0))
    return {
        "impute_values": medians.tolist(),
        "feature_mean": x.mean(axis=0).tolist(),
        "feature_scale": scale.tolist(),
    }


def apply_survival_preprocessing(
    samples: Iterable[Mapping], stats: Mapping
) -> list[dict]:
    """Impute and scale unscaled samples without rebuilding the dataset.

    Gives the same features as passing ``stats`` to the task constructor, which
    is convenient when many splits are tried.

    Args:
        samples: Samples from a survival fairness task built with no arguments.
        stats: Output of :func:`fit_survival_preprocessing`.

    Returns:
        New sample dicts with transformed ``features`` (a NumPy array); other
        fields are passed through.

    Examples:
        >>> from pyhealth.tasks import apply_survival_preprocessing
        >>> stats = {"impute_values": [[4.0], [8.0]], "feature_mean": [2.0],
        ...          "feature_scale": [2.0]}
        >>> sample = {"features": [float("nan")], "age_group": 1}
        >>> apply_survival_preprocessing([sample], stats)[0]["features"]
        array([3.])
    """
    medians = np.asarray(stats["impute_values"], dtype=float)
    mean = np.asarray(stats["feature_mean"], dtype=float)
    scale = np.asarray(stats["feature_scale"], dtype=float)
    out = []
    for sample in samples:
        x = np.asarray(sample["features"], dtype=float)
        x = np.where(np.isnan(x), medians[_group_index(sample)], x)
        out.append({**sample, "features": (x - mean) / scale})
    return out
