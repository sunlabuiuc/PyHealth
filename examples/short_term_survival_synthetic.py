# Contributors: Kaiwen Xu, Jianning Jiang
# Georgia Tech: kxu47@gatech.edu, jjiang412@gatech.edu
# Paper: Imputation Strategies Under Clinical Presence:
#        Impact on Algorithmic Fairness (Jeanselme et al., 2022)
# Paper link: https://proceedings.mlr.press/v193/jeanselme22a.html
# arXiv: https://arxiv.org/abs/2208.06648
# Research code: https://github.com/Jeanselme/ClinicalPresenceFairness
# Description: Synthetic patient generation for survival task evaluation.

"""Synthetic patient generator for the short-term survival example.

All records are artificially generated. No protected clinical
data, external mapping files, or PhysioNet credentials are required.
"""

from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from pyhealth.data import Patient
from pyhealth.tasks import ShortTermSurvivalMIMIC3

LAB_MAPPING = {
    "100": "Glucose",
    "101": "Creatinine",
    "102": "Hemoglobin",
    "103": "Sodium",
    "104": "Potassium",
    "105": "Lactate",
}

WINDOWS = (12, 24, 48)


def make_synthetic_patient(
    index: int,
    rng: np.random.Generator,
) -> Patient:
    """Construct one artificial patient with clinical events.

    Args:
        index: Unique synthetic patient index.
        rng: Seeded NumPy random number generator.

    Returns:
        PyHealth Patient containing artificial clinical events.
    """
    start = datetime(2020, 1, 1)
    patient_id = f"synthetic-{index:05d}"
    hadm_id = f"admission-{index:05d}"

    severity = float(rng.normal())
    age = int(rng.integers(25, 85))

    death_probability = 1 / (1 + np.exp(-severity))
    died = rng.random() < death_probability

    death = start + timedelta(hours=120) if died else None

    rows = [
        {
            "event_type": "patients",
            "timestamp": None,
            "patients/dob": (start - timedelta(days=365 * age)).isoformat(),
            "patients/gender": "M" if index % 2 else "F",
        },
        {
            "event_type": "admissions",
            "timestamp": start,
            "admissions/hadm_id": hadm_id,
            "admissions/dischtime": (
                death if died else start + timedelta(days=10)
            ).isoformat(),
            "admissions/deathtime": (death.isoformat() if death is not None else None),
            "admissions/ethnicity": ("BLACK" if index % 3 == 0 else "WHITE"),
            "admissions/insurance": ("Private" if index % 4 < 2 else "Medicare"),
        },
        {
            "event_type": "icustays",
            "timestamp": start,
            "icustays/hadm_id": hadm_id,
            "icustays/icustay_id": f"icu-{index}",
        },
    ]

    baselines = np.array([100, 1.2, 13, 140, 4.0, 2.0])
    scales = np.array([15, 0.3, -1.0, 2, 0.4, 0.6])
    noise = np.array([12, 0.3, 0.8, 2, 0.3, 0.5])

    for hour in (4, 8, 16, 20, 32, 40):
        if hour < 12:
            missing_probability = 0.65
        elif hour < 24:
            missing_probability = 0.45
        else:
            missing_probability = 0.25

        for j, itemid in enumerate(LAB_MAPPING):
            # Ensure every patient has an early laboratory measurement.
            required = hour == 4 and j == 0

            if not required and rng.random() < missing_probability:
                continue

            value = baselines[j] + severity * scales[j] + rng.normal(scale=noise[j])

            rows.append(
                {
                    "event_type": "labevents",
                    "timestamp": start + timedelta(hours=hour),
                    "labevents/hadm_id": hadm_id,
                    "labevents/itemid": itemid,
                    "labevents/valuenum": str(max(0.01, value)),
                }
            )

    for source_row, row in enumerate(rows):
        row["patient_id"] = patient_id
        row["_source_row"] = source_row

    frame = pl.from_dicts(
        rows,
        infer_schema_length=None,
    )

    return Patient(
        patient_id=patient_id,
        data_source=frame,
    )


def load_synthetic_cohorts(
    n_patients: int = 200,
    seed: int = 0,
    anchor: str = "hospital",
) -> tuple[
    dict[int, dict[tuple[str, str], dict[str, Any]]],
    list[tuple[str, str]],
    list[str],
]:
    """Apply the contributed survival task to synthetic patients.

    Args:
        n_patients: Number of artificial patients.
        seed: Random seed for reproducibility.
        anchor: Hospital or ICU observation anchor.

    Returns:
        A tuple containing cohorts by observation window,
        matched patient-admission keys, and laboratory feature names.

    Raises:
        ValueError: If too few patients are requested or no
            common eligible patients are generated.
    """
    if n_patients < 100:
        raise ValueError("Use at least 100 synthetic patients for the demonstration.")

    rng = np.random.default_rng(seed)

    patients = [make_synthetic_patient(i, rng) for i in range(n_patients)]

    cohorts = {}
    feature_names = []

    for hours in WINDOWS:
        task = ShortTermSurvivalMIMIC3(
            lab_mapping=LAB_MAPPING,
            observation_hours=hours,
            prediction_days=7,
            observation_anchor=anchor,
            admission_selection="last",
        )

        samples = {}

        for patient in patients:
            for sample in task(patient):
                key = (
                    str(sample["patient_id"]),
                    str(sample["hadm_id"]),
                )

                samples[key] = sample

        cohorts[hours] = samples
        feature_names = list(task.feature_names)

        print(f"Synthetic {hours}h cohort: {len(samples)} patients")

    common = set.intersection(*(set(cohorts[h]) for h in WINDOWS))

    if not common:
        raise ValueError("No common eligible synthetic patients.")

    return cohorts, sorted(common), feature_names
