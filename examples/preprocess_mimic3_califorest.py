"""MIMIC-III preprocessing for the CaliForest mortality benchmark.

Contributors:
    Johnathan Doan (jdoan39)
    Jaehee Min (jmin48)

Reference:
    Park, Y., and Ho, J. C. (2020).
    CaliForest: Calibrated Random Forest for Health Data.
    https://joyceho.github.io/assets/pdf/paper/park-chil20.pdf

Requires authorized access to MIMIC-III v1.4.
Do not commit raw or processed patient-level data.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    """Extract first-day laboratory features for mortality prediction.

    Examples:
        >>> main()  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mimic-root", type=Path, default=Path("data/mimic-iii-clinical-database-1.4")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    DATA = args.mimic_root
    OUTPUT = args.output_dir
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("Loading MIMIC-III tables...", flush=True)

    patients = pd.read_csv(
        DATA / "PATIENTS.csv.gz",
        usecols=["SUBJECT_ID", "GENDER", "DOB"],
        parse_dates=["DOB"],
    )

    admissions = pd.read_csv(
        DATA / "ADMISSIONS.csv.gz",
        usecols=["SUBJECT_ID", "HADM_ID", "HOSPITAL_EXPIRE_FLAG", "DISCHTIME"],
        parse_dates=["DISCHTIME"],
    )

    icu = pd.read_csv(
        DATA / "ICUSTAYS.csv.gz",
        usecols=["SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "INTIME", "OUTTIME"],
        parse_dates=["INTIME", "OUTTIME"],
    )

    # Select the first ICU stay per patient.
    icu = icu.sort_values("INTIME").drop_duplicates("SUBJECT_ID", keep="first")

    cohort = icu.merge(patients, on="SUBJECT_ID", validate="many_to_one")

    cohort = cohort.merge(
        admissions, on=["SUBJECT_ID", "HADM_ID"], validate="many_to_one"
    )

    # Calculate age, handling MIMIC-III's shifted elderly ages.
    cohort["age"] = (
        cohort["INTIME"].dt.year
        - cohort["DOB"].dt.year
        + (cohort["INTIME"].dt.dayofyear - cohort["DOB"].dt.dayofyear) / 365.25
    )

    cohort.loc[cohort["age"] > 89, "age"] = 90

    cohort["icu_hours"] = (
        cohort["OUTTIME"] - cohort["INTIME"]
    ).dt.total_seconds() / 3600

    # Cohort eligibility.
    cohort = cohort[(cohort["age"] > 15) & (cohort["icu_hours"] >= 30)].copy()

    cohort["WINDOW_END"] = cohort["INTIME"] + pd.Timedelta(hours=24)

    cohort = cohort[cohort["DISCHTIME"] >= cohort["WINDOW_END"]].copy()

    cohort["gender"] = cohort["GENDER"].map({"M": 1, "F": 0})

    cohort["mortality"] = cohort["HOSPITAL_EXPIRE_FLAG"]

    cohort = cohort[cohort["mortality"].isin([0, 1])].copy()

    print("Eligible patients:", len(cohort))
    print("Mortality rate:", cohort["mortality"].mean())

    # Selected laboratory measurements.
    LAB_ITEMS = {
        50912: "creatinine",
        50971: "potassium",
        50983: "sodium",
        51222: "hemoglobin",
        51301: "wbc",
        51265: "platelets",
        50813: "lactate",
        50882: "bicarbonate",
        51006: "bun",
        50931: "glucose",
        51221: "hematocrit",
        50885: "bilirubin",
    }

    windows = cohort[["SUBJECT_ID", "HADM_ID", "INTIME", "WINDOW_END"]]

    print("Processing LABEVENTS in chunks...", flush=True)

    aggregates = []

    reader = pd.read_csv(
        DATA / "LABEVENTS.csv.gz",
        usecols=["SUBJECT_ID", "HADM_ID", "ITEMID", "CHARTTIME", "VALUENUM"],
        chunksize=250_000,
    )

    for i, chunk in enumerate(reader, start=1):
        chunk = chunk[chunk["ITEMID"].isin(LAB_ITEMS)].copy()

        chunk = chunk.dropna(subset=["HADM_ID", "VALUENUM", "CHARTTIME"])

        chunk = chunk[np.isfinite(chunk["VALUENUM"]) & (chunk["VALUENUM"] > 0)]

        chunk = chunk.merge(windows, on=["SUBJECT_ID", "HADM_ID"], how="inner")

        chunk["CHARTTIME"] = pd.to_datetime(chunk["CHARTTIME"], errors="coerce")

        # Only measurements available in first 24 hours.
        chunk = chunk[
            (chunk["CHARTTIME"] >= chunk["INTIME"])
            & (chunk["CHARTTIME"] < chunk["WINDOW_END"])
        ]

        if not chunk.empty:
            summary = chunk.groupby(["HADM_ID", "ITEMID"])["VALUENUM"].agg(
                ["sum", "count", "min", "max"]
            )

            aggregates.append(summary)

        if i % 10 == 0:
            print(f"Processed {i * 250_000:,} lab rows", flush=True)

    if not aggregates:
        raise RuntimeError("No eligible lab measurements found.")

    print("Aggregating laboratory features...", flush=True)

    labs = (
        pd.concat(aggregates)
        .groupby(level=[0, 1])
        .agg({"sum": "sum", "count": "sum", "min": "min", "max": "max"})
    )

    labs["mean"] = labs["sum"] / labs["count"]

    features = labs[["mean", "min", "max", "count"]].unstack("ITEMID")

    features.columns = [f"{LAB_ITEMS[item]}_{stat}" for stat, item in features.columns]

    dataset = cohort[["HADM_ID", "age", "gender", "mortality"]].merge(
        features, left_on="HADM_ID", right_index=True, how="left"
    )

    dataset = dataset.drop(columns=["HADM_ID"])

    # Missing measurement counts indicate no recorded measurements.
    count_columns = [column for column in dataset.columns if column.endswith("_count")]
    dataset[count_columns] = dataset[count_columns].fillna(0)

    # Leave missing values for training-only imputation.
    output_path = OUTPUT / "mortality_features.csv"
    dataset.to_csv(output_path, index=False)

    print("\nPREPROCESSING COMPLETE")
    print("Patients:", len(dataset))
    print("Features:", dataset.shape[1] - 1)
    print("Mortality cases:", int(dataset["mortality"].sum()))
    print("Mortality rate:", dataset["mortality"].mean())
    print("Saved to:", output_path)


if __name__ == "__main__":
    main()
