"""DuETT preprocessing for PhysioNet 2012 in-hospital mortality.

Author: Orlando Xie (UIUC NetID: ox2).
Paper: DuETT: Dual Event Time Transformer for Electronic Health Records.
https://proceedings.mlr.press/v219/labach23a.html

This independently written task uses last observations and raw counts rather
than the hourly means of the existing TransEHR task. See the API documentation
for the fixed-window and training-only normalization departures from DuETT.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import polars as pl

from .base_task import BaseTask
from .physionet2012_forecasting import TIME_SERIES_VARIABLES

DUETT_VARIABLES = TIME_SERIES_VARIABLES
DUETT_STATIC_FEATURES = (
    "weight",
    "age",
    "gender",
    "height",
    "icutype=1",
    "icutype=2",
    "icutype=3",
    "icutype=4",
)
DUETT_SCHEMA_VERSION = "physionet2012-duett-v1"


def _configuration(
    n_bins: int, observation_hours: float, variables: Sequence[str]
) -> tuple[str, ...]:
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    if not np.isfinite(observation_hours) or not 0 < observation_hours <= 48:
        raise ValueError("observation_hours must be in (0, 48]")
    variables = tuple(variables)
    if not variables or len(set(variables)) != len(variables):
        raise ValueError("variables must be nonempty and unique")
    if not set(variables).issubset(DUETT_VARIABLES):
        raise ValueError("variables must be drawn from DUETT_VARIABLES")
    return variables


def build_duett_sample(
    minutes: Sequence[float],
    parameters: Sequence[str],
    values: Sequence[float],
    n_bins: int = 32,
    observation_hours: float = 48.0,
    variables: Sequence[str] = DUETT_VARIABLES,
    missingness_rate: float = 0.0,
    corruption_seed: int = 0,
    patient_id: str = "",
    keep_empty: bool = False,
) -> dict[str, np.ndarray] | None:
    """Aggregate valid raw observations into last values and counts.

    Bins are left-closed/right-open, except the final bin includes the window
    endpoint. Negative/nonfinite values, nonfinite/out-of-window times, and
    unknown parameters are ignored. Zero is a valid observation. Observations
    are stably sorted by time; the last input row wins ties at the same time.
    Independent Bernoulli removal happens before aggregation using a local RNG
    keyed by patient ID and corruption seed, independent of bin count.

    Args:
        minutes: Elapsed minutes since admission, one per source row.
        parameters: Parameter name for each source row.
        values: Numeric measurement for each source row.
        n_bins: Number of equal bins in the fixed observation window.
        observation_hours: Window length, at most 48 hours.
        variables: Ordered subset of the 36 dynamic DuETT features.
        missingness_rate: Probability of dropping a valid raw observation.
        corruption_seed: Nonnegative integer seed for observation removal.
        patient_id: Stable record identifier for independent patient RNGs.
        keep_empty: Retain empty samples, needed to preserve a corrupted cohort.

    Returns:
        Float32 ``values`` and ``counts`` of shape (bins, variables), and bin
        end times ``bin_times`` in days; None for empty samples by default.

    Examples:
        >>> sample = build_duett_sample([5, 10], ["HR", "HR"], [70, 80])
        >>> sample["counts"].sum()
        np.float32(2.0)
    """
    variables = _configuration(n_bins, observation_hours, variables)
    if not np.isfinite(missingness_rate) or not 0 <= missingness_rate <= 1:
        raise ValueError("missingness_rate must be in [0, 1]")
    if isinstance(corruption_seed, bool) or not isinstance(corruption_seed, int):
        raise TypeError("corruption_seed must be a nonnegative integer")
    if corruption_seed < 0:
        raise ValueError("corruption_seed must be a nonnegative integer")
    times = np.asarray(minutes, dtype=np.float64)
    raw = np.asarray(values, dtype=np.float64)
    names = np.asarray(parameters, dtype=str)
    if times.ndim != 1 or raw.shape != times.shape or names.shape != times.shape:
        raise ValueError("minutes, parameters and values must be equal-length vectors")
    lookup = {name: i for i, name in enumerate(variables)}
    cols = np.array([lookup.get(name, -1) for name in names], dtype=np.int64)
    valid = (
        np.isfinite(times)
        & (times >= 0)
        & (times <= observation_hours * 60)
        & np.isfinite(raw)
        & (raw >= 0)
        & (cols >= 0)
    )
    order = np.flatnonzero(valid)
    order = order[np.argsort(times[order], kind="stable")]
    if missingness_rate:
        key = f"{corruption_seed}:{patient_id}".encode()
        seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
        keep = np.random.default_rng(seed).random(len(order)) >= missingness_rate
        order = order[keep]
    if not len(order) and not keep_empty:
        return None
    binned = np.zeros((n_bins, len(variables)), dtype=np.float32)
    counts = np.zeros_like(binned)
    rows = np.minimum(
        (times[order] / (observation_hours * 60) * n_bins).astype(np.int64),
        n_bins - 1,
    )
    # Explicit iteration defines last-row semantics for repeated bin/feature keys.
    for row, col, value in zip(rows, cols[order], raw[order]):
        binned[row, col] = value
        counts[row, col] += 1
    return {
        "values": binned,
        "counts": counts,
        "bin_times": (
            np.arange(1, n_bins + 1) * observation_hours / (24 * n_bins)
        ).astype(np.float32),
    }


class PhysioNet2012DuETTMortality(BaseTask):
    """Build DuETT inputs from the existing PhysioNet patient/event tables.

    Samples contain ``patient_id``, ``values``, raw ``counts``, ``bin_times``
    in days, eight ``static`` features, and binary ``mortality``. Missing raw
    static descriptors are NaN until training-fitted preprocessing; missing
    dynamic values are zero and distinguished by counts. All non-target outcome
    fields are excluded. Empty clean records and unknown/invalid labels are
    skipped. Use ``keep_empty=True`` only when rebuilding a fixed corrupted
    cohort. Binary-presence ablations must derive presence from counts without
    replacing the saved raw counts.

    Args:
        n_bins: Fixed-window time bins, typically 32 or 16.
        observation_hours: Window length in (0, 48].
        variables: Ordered dynamic feature subset.
        missingness_rate: Raw observation removal probability.
        corruption_seed: Nonnegative seed, independent of model/split seeds.
        keep_empty: Preserve records with no remaining observations.

    Examples:
        >>> task = PhysioNet2012DuETTMortality(n_bins=16)
        >>> task.input_schema["counts"]
        'tensor'
    """

    task_name = "PhysioNet2012DuETTMortality"
    input_schema: ClassVar[dict[str, str]] = {
        "values": "tensor",
        "counts": "tensor",
        "bin_times": "tensor",
        "static": "tensor",
    }
    output_schema: ClassVar[dict[str, str]] = {"mortality": "binary"}

    def __init__(
        self,
        n_bins: int = 32,
        observation_hours: float = 48.0,
        variables: Sequence[str] = DUETT_VARIABLES,
        missingness_rate: float = 0.0,
        corruption_seed: int = 0,
        keep_empty: bool = False,
    ) -> None:
        super().__init__()
        self.variables = _configuration(n_bins, observation_hours, variables)
        # Validate corruption settings even before the first patient is seen.
        build_duett_sample(
            [],
            [],
            [],
            n_bins,
            observation_hours,
            self.variables,
            missingness_rate,
            corruption_seed,
        )
        self.n_bins = n_bins
        self.observation_hours = observation_hours
        self.missingness_rate = missingness_rate
        self.corruption_seed = corruption_seed
        self.keep_empty = keep_empty

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Return one raw sample, or none for an ineligible patient.

        Args:
            patient: A :class:`~pyhealth.data.Patient` from
                :class:`~pyhealth.datasets.PhysioNet2012Dataset`, with
                ``patients`` and ``events`` tables.

        Returns:
            A list holding one sample with ``patient_id``, ``values``,
            ``counts``, ``bin_times``, ``static`` and ``mortality``. The list is
            empty if the patient has no descriptor row, no binary label, or
            (unless ``keep_empty``) no valid observation.
        """
        info = patient.get_events(event_type="patients")
        if not info:
            return []
        attrs = info[0].attr_dict

        def number(name: str) -> float:
            try:
                return float(attrs.get(name))
            except (TypeError, ValueError):
                return float("nan")

        label = number("in_hospital_death")
        if label not in (0.0, 1.0):
            return []
        events = patient.get_events(event_type="events", return_df=True)
        sample = (
            build_duett_sample(
                events["events/minutes"].cast(pl.Float64).to_numpy(),
                events["events/parameter"].to_list(),
                events["events/value"].cast(pl.Float64).to_numpy(),
                self.n_bins,
                self.observation_hours,
                self.variables,
                self.missingness_rate,
                self.corruption_seed,
                str(patient.patient_id),
                self.keep_empty,
            )
            if events.height
            else build_duett_sample(
                [],
                [],
                [],
                self.n_bins,
                self.observation_hours,
                self.variables,
                keep_empty=self.keep_empty,
            )
        )
        if sample is None:
            return []
        descriptors = [number(k) for k in ("weight", "age", "gender", "height")]
        descriptors = [v if np.isfinite(v) and v >= 0 else np.nan for v in descriptors]
        if descriptors[2] not in (0.0, 1.0):
            descriptors[2] = np.nan
        icu = number("icutype")
        one_hot = [float(icu == k) for k in range(1, 5)]
        if icu not in (1.0, 2.0, 3.0, 4.0):
            one_hot = [np.nan] * 4
        return [
            {
                "patient_id": str(patient.patient_id),
                **sample,
                "static": np.array(descriptors + one_hot, dtype=np.float32),
                "mortality": int(label),
            }
        ]


class DuETTPreprocessor:
    """Fit z-scores on observed training bins and transform any partition.

    Missing normalized values and static descriptors become zero. Unobserved
    training features use center 0/scale 1; constant features use scale 1.
    Statistics use float64 and population standard deviation, then outputs are
    float32 and optionally clipped. Counts and times are copied unchanged.
    Fit only on the selected training subset, never validation/test samples.

    Args:
        n_bins: Expected bin count.
        observation_hours: Fixed observation window in hours.
        variables: Ordered dynamic feature names.
        clip: Positive symmetric normalized-value bound, or None.

    Examples:
        >>> prep = DuETTPreprocessor(n_bins=16, clip=5.0)
        >>> prep.n_bins
        16
    """

    def __init__(
        self,
        n_bins: int = 32,
        observation_hours: float = 48.0,
        variables: Sequence[str] = DUETT_VARIABLES,
        clip: float | None = 5.0,
    ) -> None:
        self.variables = _configuration(n_bins, observation_hours, variables)
        if clip is not None and (not np.isfinite(clip) or clip <= 0):
            raise ValueError("clip must be positive and finite, or None")
        self.n_bins, self.observation_hours, self.clip = n_bins, observation_hours, clip
        self._state: dict[str, Any] | None = None

    def _arrays(self, sample: Mapping[str, Any]) -> tuple[np.ndarray, ...]:
        values = np.asarray(sample["values"], dtype=np.float64)
        counts = np.asarray(sample["counts"], dtype=np.float64)
        static = np.asarray(sample["static"], dtype=np.float64)
        times = np.asarray(sample["bin_times"], dtype=np.float64)
        if (
            values.shape != (self.n_bins, len(self.variables))
            or counts.shape != values.shape
        ):
            raise ValueError("values/counts shape does not match preprocessing schema")
        if static.shape != (len(DUETT_STATIC_FEATURES),):
            raise ValueError("static shape does not match preprocessing schema")
        expected = (
            np.arange(1, self.n_bins + 1) * self.observation_hours / (24 * self.n_bins)
        )
        if times.shape != expected.shape or not np.allclose(times, expected):
            raise ValueError("bin_times do not match the fixed-window schema")
        if (
            not np.isfinite(counts).all()
            or np.any(counts < 0)
            or np.any(counts != np.floor(counts))
        ):
            raise ValueError("counts must be finite nonnegative integers")
        if not np.isfinite(values[counts > 0]).all() or np.isinf(static).any():
            raise ValueError("observed values must be finite; static may contain NaN")
        return values, counts, static, times

    def fit(self, samples: Iterable[Mapping[str, Any]]) -> DuETTPreprocessor:
        """Fit from raw training samples, recording their sorted patient IDs.

        Args:
            samples: Raw task samples from the training partition only, each
                with ``patient_id``, ``values``, ``counts``, ``bin_times`` and
                ``static``.

        Returns:
            This preprocessor, now fitted.

        Raises:
            ValueError: If there are no samples, a patient ID repeats, or a
                sample does not match the preprocessing schema.
        """
        dynamic: list[list[np.ndarray]] = [[] for _ in self.variables]
        statics: list[np.ndarray] = []
        ids: set[str] = set()
        for sample in samples:
            pid = str(sample["patient_id"])
            if pid in ids:
                raise ValueError(f"Duplicate training patient {pid}")
            ids.add(pid)
            values, counts, static, _ = self._arrays(sample)
            for col in range(len(self.variables)):
                dynamic[col].append(values[counts[:, col] > 0, col])
            statics.append(static)
        if not statics:
            raise ValueError("Cannot fit preprocessing on an empty training set")

        def stats(columns: Iterable[np.ndarray]) -> tuple[list[float], list[float]]:
            centers, scales = [], []
            for column in columns:
                column = column[np.isfinite(column)]
                centers.append(float(column.mean()) if len(column) else 0.0)
                scale = float(column.std()) if len(column) else 1.0
                scales.append(scale if scale > 0 else 1.0)
            return centers, scales

        center, scale = stats(np.concatenate(col) for col in dynamic)
        static_center, static_scale = stats(np.stack(statics).T)
        self._state = {
            "center": center,
            "scale": scale,
            "static_center": static_center,
            "static_scale": static_scale,
            "training_patient_ids": sorted(ids),
        }
        return self

    def transform(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        """Normalize a sample without mutating its values, counts or descriptors.

        Args:
            sample: A raw task sample matching the fitted schema.

        Returns:
            A new sample with float32 normalized ``values`` and ``static``
            (missing entries zero, clipped when ``clip`` is set) and unchanged
            ``counts`` and ``bin_times``. Other keys are copied.

        Raises:
            RuntimeError: If the preprocessor has not been fitted or restored.
            ValueError: If the sample does not match the preprocessing schema.
        """
        if self._state is None:
            raise RuntimeError("Fit or restore preprocessing before transform")
        values, counts, static, times = self._arrays(sample)
        state = self._state
        normalized = np.zeros_like(values)
        observed = counts > 0
        scaled = (values - state["center"]) / state["scale"]
        normalized[observed] = scaled[observed]
        static = (static - state["static_center"]) / state["static_scale"]
        static = np.where(np.isfinite(static), static, 0.0)
        if self.clip is not None:
            normalized = np.clip(normalized, -self.clip, self.clip)
            static = np.clip(static, -self.clip, self.clip)
        return {
            **sample,
            "values": normalized.astype(np.float32),
            "counts": counts.astype(np.float32),
            "static": static.astype(np.float32),
            "bin_times": times.astype(np.float32),
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe schema, fitted statistics, and training record IDs.

        Returns:
            A dict accepted by :meth:`from_dict`, with the schema version,
            configuration, per-feature centers and scales, and the sorted
            training patient IDs.

        Raises:
            RuntimeError: If the preprocessor has not been fitted.
        """
        if self._state is None:
            raise RuntimeError("Cannot export unfitted preprocessing")
        return {
            "schema_version": DUETT_SCHEMA_VERSION,
            "n_bins": self.n_bins,
            "observation_hours": self.observation_hours,
            "variables": list(self.variables),
            "static_features": list(DUETT_STATIC_FEATURES),
            "clip": self.clip,
            "bin_time_units": "days",
            "aggregation": "last",
            **{key: list(value) for key, value in self._state.items()},
        }

    @classmethod
    def from_dict(cls, state: Mapping[str, Any]) -> DuETTPreprocessor:
        """Restore and validate a saved preprocessing schema and fitted state.

        Args:
            state: A dict produced by :meth:`to_dict`, for example loaded from
                JSON.

        Returns:
            A fitted preprocessor equivalent to the saved one.

        Raises:
            ValueError: If the schema version, feature order, statistics or
                training patient IDs are invalid.
        """
        if state.get("schema_version") != DUETT_SCHEMA_VERSION:
            raise ValueError("Unsupported DuETT preprocessing schema version")
        if state.get("static_features") != list(DUETT_STATIC_FEATURES):
            raise ValueError("Static feature order does not match DuETT schema")
        if state.get("bin_time_units") != "days" or state.get("aggregation") != "last":
            raise ValueError("Unsupported time units or aggregation")
        prep = cls(
            state["n_bins"],
            state["observation_hours"],
            state["variables"],
            state["clip"],
        )
        restored = {}
        for key, size in (
            ("center", len(prep.variables)),
            ("scale", len(prep.variables)),
            ("static_center", len(DUETT_STATIC_FEATURES)),
            ("static_scale", len(DUETT_STATIC_FEATURES)),
        ):
            values = np.asarray(state[key], dtype=np.float64)
            if values.shape != (size,) or not np.isfinite(values).all():
                raise ValueError(f"Invalid preprocessing statistics: {key}")
            if "scale" in key and np.any(values <= 0):
                raise ValueError(f"Preprocessing scales must be positive: {key}")
            restored[key] = values.tolist()
        ids = state["training_patient_ids"]
        if (
            not ids
            or not all(isinstance(pid, str) for pid in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Invalid training patient IDs")
        restored["training_patient_ids"] = sorted(ids)
        prep._state = restored
        return prep


def duett_patient_split(
    samples: Iterable[Mapping[str, Any]],
    seed: int = 0,
    train_limit: int | None = 2000,
) -> dict[str, list[str]]:
    """Make reproducible stratified 70/15/15 splits before fitting statistics.

    Input order has no effect: IDs are sorted before seeded splitting. The
    training cap selects a stratified subset without changing validation or
    test membership. Unselected training IDs are saved as ``unused_train``.
    Tiny cohorts with too few examples of either class raise ValueError from
    scikit-learn instead of silently producing single-class partitions.

    Args:
        samples: Clean eligible samples, one per patient, with mortality labels.
        seed: Nonnegative 32-bit integer split seed.
        train_limit: Maximum selected training records, or None for all.

    Returns:
        Sorted ID lists for train, val, test, and unused_train.

    Examples:
        >>> rows = [{"patient_id": str(i), "mortality": i % 2} for i in range(40)]
        >>> len(duett_patient_split(rows, train_limit=None)["test"])
        6
    """
    from sklearn.model_selection import train_test_split

    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be a nonnegative 32-bit integer")
    if train_limit is not None and (
        isinstance(train_limit, bool)
        or not isinstance(train_limit, int)
        or train_limit < 2
    ):
        raise ValueError("train_limit must be an integer >= 2, or None")
    labels = {}
    for sample in samples:
        pid, label = str(sample["patient_id"]), sample["mortality"]
        if pid in labels:
            raise ValueError(f"Duplicate cohort patient {pid}")
        if label not in (0, 1):
            raise ValueError(f"Nonbinary mortality label for {pid}")
        labels[pid] = int(label)
    ids = sorted(labels)
    if set(labels.values()) != {0, 1}:
        raise ValueError("Stratified mortality splitting requires both label classes")
    train_val, test = train_test_split(
        ids,
        test_size=0.15,
        stratify=[labels[p] for p in ids],
        random_state=seed,
    )
    train, val = train_test_split(
        train_val,
        test_size=0.15 / 0.85,
        stratify=[labels[p] for p in train_val],
        random_state=seed,
    )
    unused: list[str] = []
    if train_limit is not None and len(train) > train_limit:
        train, unused = train_test_split(
            sorted(train),
            train_size=train_limit,
            stratify=[labels[p] for p in sorted(train)],
            random_state=seed,
        )
    for part in (train, val, test):
        if {labels[pid] for pid in part} != {0, 1}:
            raise ValueError(
                "Each partition must contain both mortality classes; use more records"
            )
    return {
        key: sorted(part)
        for key, part in (
            ("train", train),
            ("val", val),
            ("test", test),
            ("unused_train", unused),
        )
    }
