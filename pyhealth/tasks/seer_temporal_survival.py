"""Fixed-horizon SEER survival prediction evaluated on later diagnosis years.

Contributors:
    Howard Liu (yl140).

Paper:
    Reproducible Survival Prediction with SEER Cancer Data.
    https://proceedings.mlr.press/v85/hegselmann18a.html
"""

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import polars as pl

from .seer_survival import SEERSurvivalPrediction

if TYPE_CHECKING:
    from pyhealth.data import Patient
    from pyhealth.datasets import SEERDataset, SubjectSplit


class SEERTemporalSurvivalPrediction(SEERSurvivalPrediction):
    """Predict fixed-horizon survival for patients diagnosed after training.

    The labels and features are those of
    :class:`~pyhealth.tasks.SEERSurvivalPrediction`. The cohort is limited to
    two periods of diagnosis years: an earlier one for training and
    validation and a later one for testing. A patient with tumors in both
    periods has no samples, so no patient is on both sides, and tumors
    diagnosed outside both periods are dropped.

    :meth:`temporal_split` gives the matching patient split for
    ``dataset.set_task``. A random ``PatientSplit`` of the same task gives
    the same cohort split at random, for comparing the two protocols.

    Args:
        horizon_months: Positive survival horizon in months.
        train_years: First and last diagnosis year, inclusive, of the
            training and validation patients.
        test_years: First and last diagnosis year, inclusive, of the test
            patients.
        encoding: Raw fields, one-hot encoding, or a numeric baseline.
        include_extent: Include stage, tumor size, extension, nodes, and
            metastases.

    Raises:
        ValueError: If a period is not a pair of ordered whole years, the
            periods overlap, or an argument of the parent task is invalid.

    Examples:
        >>> task = SEERTemporalSurvivalPrediction(
        ...     60, train_years=(2004, 2007), test_years=(2008, 2009)
        ... )
        >>> task.period(2006), task.period(2009), task.period(2010)
        ('train', 'test', None)
        >>> split = task.temporal_split(dataset)  # doctest: +SKIP
        >>> train, validation, test = dataset.set_task(  # doctest: +SKIP
        ...     task, split=split
        ... )
    """

    task_name = "SEERTemporalSurvivalPrediction"

    def __init__(
        self,
        horizon_months: int = 12,
        *,
        train_years: tuple[int, int] = (2004, 2007),
        test_years: tuple[int, int] = (2008, 2009),
        encoding: Literal["raw", "one_hot", "numeric"] = "raw",
        include_extent: bool = True,
    ) -> None:
        for years in (train_years, test_years):
            if len(years) != 2 or any(type(year) is not int for year in years):
                raise ValueError(f"Period {years} must be two whole years")
            if years[0] > years[1]:
                raise ValueError(f"Period {tuple(years)} is not ordered")
        if train_years[0] <= test_years[1] and test_years[0] <= train_years[1]:
            raise ValueError(
                f"Periods {tuple(train_years)} and {tuple(test_years)} overlap"
            )
        self.train_years = tuple(train_years)
        self.test_years = tuple(test_years)
        super().__init__(
            horizon_months, encoding=encoding, include_extent=include_extent
        )

    def period(self, diagnosis_year: int) -> Literal["train", "test"] | None:
        """Name the period that a diagnosis year belongs to.

        Args:
            diagnosis_year: Year of diagnosis of one tumor.

        Returns:
            ``"train"``, ``"test"``, or None for a year in neither period.
        """
        if self.train_years[0] <= diagnosis_year <= self.train_years[1]:
            return "train"
        if self.test_years[0] <= diagnosis_year <= self.test_years[1]:
            return "test"
        return None

    def __call__(self, patient: "Patient") -> list[dict[str, Any]]:
        """Build the samples of one patient diagnosed in a single period.

        Args:
            patient: A patient with one ``tumor`` event per primary tumor.

        Returns:
            The parent task's samples for the tumors diagnosed in
            ``train_years`` or ``test_years``. The list is empty when the
            patient has tumors in both periods.
        """
        years = {
            tumor.record_number: tumor.diagnosis_year
            for tumor in patient.get_events(event_type="tumor")
        }
        periods = {self.period(year) for year in years.values()}
        if {"train", "test"} <= periods:
            return []
        return [
            sample for sample in super().__call__(patient)
            if self.period(sample["features"]["diagnosis_year"]) is not None
        ]

    def temporal_split(
        self, dataset: "SEERDataset", val_ratio: float = 0.1, seed: int = 0
    ) -> "SubjectSplit":
        """Split the patients of a dataset by their period of diagnosis.

        Patients diagnosed in ``train_years`` are divided at random into
        training and validation patients, and patients diagnosed in
        ``test_years`` are the test patients. Patients with tumors in both
        periods, or in neither, are left out.

        Args:
            dataset: The SEER dataset the task will be set on.
            val_ratio: Fraction of the ``train_years`` patients used for
                validation. At least one patient is used.
            seed: Seed for choosing the validation patients.

        Returns:
            A :class:`~pyhealth.datasets.SubjectSplit` with the training,
            validation and test patients, for ``set_task(task, split=...)``.

        Raises:
            ValueError: If ``val_ratio`` is not in (0, 1), or the dataset
                has fewer than two patients diagnosed only in
                ``train_years`` or none diagnosed only in ``test_years``.
        """
        # Imported here because pyhealth.datasets imports pyhealth.tasks.
        from pyhealth.datasets import SubjectSplit

        if not 0 < val_ratio < 1:
            raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
        year = pl.col("tumor/diagnosis_year")
        patients = (
            dataset.global_event_df.filter(pl.col("event_type") == "tumor")
            .group_by("patient_id")
            .agg(
                year.is_between(*self.train_years).any().alias("early"),
                year.is_between(*self.test_years).any().alias("late"),
            )
            .collect()
        )
        early = patients.filter(pl.col("early") & ~pl.col("late"))
        late = patients.filter(pl.col("late") & ~pl.col("early"))
        pool = sorted(early["patient_id"].to_list())
        test = sorted(late["patient_id"].to_list())
        if len(pool) < 2 or not test:
            raise ValueError(
                "The temporal split needs at least two patients diagnosed only "
                f"in {self.train_years} and one only in {self.test_years}, got "
                f"{len(pool)} and {len(test)}"
            )
        order = np.random.default_rng(seed).permutation(len(pool))
        n_validation = min(max(1, round(len(pool) * val_ratio)), len(pool) - 1)
        validation = [pool[i] for i in order[:n_validation]]
        train = [pool[i] for i in order[n_validation:]]
        return SubjectSplit((train, validation, test))
