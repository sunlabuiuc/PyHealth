"""30-day readmission task on MIMIC-IV, shaped for CaliForest.

Author: Manivannan Palanichamy
NetID: mp94

Paper: CaliForest: Calibrated Random Forest for Health Data (Park and Ho,
CHIL 2020). https://dl.acm.org/doi/10.1145/3368555.3384461

This task predicts whether a patient is readmitted within a fixed number of
days after discharge. The labs recorded in the first part of each admission
are summarised into one flat feature vector per admission, which is exactly
the tabular input a random forest (and therefore CaliForest) expects. The
existing CaliForest example in PyHealth only covers in-hospital mortality, so
this adds a second clinical outcome for studying calibration.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, ClassVar

import polars as pl

from .base_task import BaseTask


class ReadmissionCaliForestMIMIC4(BaseTask):
    """Predict N-day hospital readmission from early-admission labs.

    Works with :class:`~pyhealth.datasets.MIMIC4EHRDataset`.

    Each admission becomes one sample. The lab values measured within the
    first ``input_window_hours`` of the admission are averaged per lab item
    and stacked into a fixed-length vector under the ``features`` key. The
    label is 1 when the next admission for the same patient starts within
    ``readmission_window`` days of the current discharge.

    The output schema matches
    :class:`~pyhealth.models.CaliForest`, so a sample can be fed straight into
    the model without any further flattening.

    Attributes:
        task_name: Name of the task.
        input_schema: ``{"features": "tensor"}``, a flat lab-summary vector.
        output_schema: ``{"label": "binary"}``, the readmission indicator.

    Examples:
        >>> from pyhealth.datasets import MIMIC4EHRDataset
        >>> from pyhealth.tasks import ReadmissionCaliForestMIMIC4
        >>> dataset = MIMIC4EHRDataset(
        ...     root="/path/to/mimic-iv/3.1",
        ...     tables=["labevents"],
        ... )  # doctest: +SKIP
        >>> task = ReadmissionCaliForestMIMIC4()  # doctest: +SKIP
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    task_name: str = "ReadmissionCaliForestMIMIC4"
    input_schema: ClassVar[dict[str, str]] = {"features": "tensor"}
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    # A compact panel of common chemistry and hematology labs (MIMIC-IV
    # labevents itemids). Order fixes the position of each value in the
    # feature vector.
    LAB_ITEMS: ClassVar[list[str]] = [
        "50912",  # Creatinine
        "50931",  # Glucose
        "50983",  # Sodium
        "50971",  # Potassium
        "51006",  # Urea Nitrogen (BUN)
        "51222",  # Hemoglobin
        "51301",  # White Blood Cells
        "51265",  # Platelet Count
        "50882",  # Bicarbonate
        "50902",  # Chloride
        "50868",  # Anion Gap
        "51221",  # Hematocrit
    ]

    def __init__(
        self,
        readmission_window: int = 30,
        input_window_hours: int = 48,
        exclude_minors: bool = True,
        **kwargs: Any,
    ) -> None:
        """Initialize the task.

        Args:
            readmission_window: Days after discharge within which a new
                admission counts as a readmission. Defaults to 30.
            input_window_hours: Hours from admission start used to collect
                labs for the feature vector. Defaults to 48.
            exclude_minors: Drop admissions where the patient is under 18.
                Defaults to True.
            **kwargs: Passed through to :class:`BaseTask`.
        """
        super().__init__(**kwargs)
        self.readmission_window = readmission_window
        self.input_window_hours = input_window_hours
        self.exclude_minors = exclude_minors

    def _summarise_labs(self, labevents_df: pl.DataFrame) -> list[float]:
        """Mean value per lab item, in ``LAB_ITEMS`` order, 0.0 if missing."""
        means = (
            labevents_df.group_by("labevents/itemid")
            .agg(pl.col("labevents/valuenum").cast(pl.Float64).mean().alias("mean"))
        )
        lookup = dict(zip(means["labevents/itemid"], means["mean"]))
        features = []
        for item in self.LAB_ITEMS:
            value = lookup.get(item)
            if value is None:
                value = 0.0
            features.append(float(value))
        return features

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Build one labelled feature vector per admission for this patient."""
        demographics = patient.get_events(event_type="patients")
        if len(demographics) != 1:
            return []
        if self.exclude_minors:
            try:
                if int(demographics[0].anchor_age) < 18:
                    return []
            except (TypeError, ValueError):
                # Age is missing or not a number; drop the patient to be safe.
                return []

        admissions = patient.get_events(event_type="admissions")
        # Order admissions in time so "next" is well defined.
        admissions = sorted(admissions, key=lambda a: a.timestamp)

        samples = []
        for index, admission in enumerate(admissions):
            predict_time = admission.timestamp + timedelta(
                hours=self.input_window_hours
            )

            labevents_df = patient.get_events(
                event_type="labevents",
                start=admission.timestamp,
                end=predict_time,
                return_df=True,
            )
            if labevents_df.height == 0:
                continue
            labevents_df = labevents_df.filter(
                pl.col("labevents/itemid").is_in(self.LAB_ITEMS)
            )
            if labevents_df.height == 0:
                continue

            features = self._summarise_labs(labevents_df)

            # Readmission label: does the next admission start within the
            # window after this discharge? Only the discharge of an admission
            # that has a follow-up matters, so parse it lazily and treat an
            # unparseable discharge as "cannot confirm", i.e. not a readmission.
            label = 0
            if index + 1 < len(admissions):
                try:
                    discharge = datetime.strptime(
                        admission.dischtime, "%Y-%m-%d %H:%M:%S"
                    )
                except (TypeError, ValueError):
                    discharge = None
                if discharge is not None:
                    gap = admissions[index + 1].timestamp - discharge
                    if timedelta(days=0) <= gap <= timedelta(
                        days=self.readmission_window
                    ):
                        label = 1

            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "admission_id": admission.hadm_id,
                    "features": features,
                    "label": label,
                }
            )

        return samples
