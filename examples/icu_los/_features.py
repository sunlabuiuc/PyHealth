# Contributors: Yiming Sun (yiming54), Caleb Brinkman (cbrin5),
# Ansh Tomar (atoma6)
# Paper: Decision-Informed Online Conformal Prediction for ICU Resource Allocation
# https://proceedings.mlr.press/v340/dronavajjala26a.html
# Scope: private LOS example helper; no allocation-method reproduction.
"""Minimal first-24h MIMIC-IV features and patient-disjoint X/y, without training.

This is a documented approximation, not the paper's unreleased 114-feature ETL.
Only four documented CSV tables are required. chartevents is streamed once.
"""

import csv
import gzip
import math
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import numpy as np

from ._labels import _identifier, _timestamp, build_icu_labels

# Item identities and plausibility ranges: MIT-LCP vitalsign.sql (see docs).
VITALS = {
    220045: ("heart_rate", 300.0, False, "bpm"),
    220210: ("respiratory_rate", 70.0, False, "insp/min"),
    220277: ("spo2", 100.0, True, "%"),
}
STATS = ("mean", "min", "max", "last")
CATEGORICAL = ("gender", "first_careunit")
FEATURE_NAMES = ["age_at_icu", *CATEGORICAL] + [
    f"{name}_{stat}" for name, *_ in VITALS.values() for stat in STATS
]
SPLITS = ("train", "calibration", "test")
TABLE_COLUMNS = {
    "icu/icustays": (
        "subject_id",
        "hadm_id",
        "stay_id",
        "first_careunit",
        "intime",
        "outtime",
    ),
    "hosp/patients": ("subject_id", "gender", "anchor_age", "anchor_year"),
    "icu/d_items": ("itemid", "label", "linksto", "unitname"),
    "icu/chartevents": (
        "subject_id",
        "hadm_id",
        "stay_id",
        "itemid",
        "charttime",
        "storetime",
        "valuenum",
        "valueuom",
    ),
}


def table_path(root: Path, table: str) -> Path:
    """Resolve a required table; reject ambiguous plain/gzip duplicate inputs."""
    candidates = [root / f"{table}{suffix}" for suffix in (".csv", ".csv.gz")]
    found = [p for p in candidates if p.is_file()]
    if len(found) != 1:
        raise ValueError(f"Expected exactly one CSV or CSV.GZ for {table}: {found}")
    return found[0]


def csv_rows(path: Path, required: tuple[str, ...]):
    """Yield rows without materializing event files; validate header and shape."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        if len(set(columns)) != len(columns) or set(required) - set(columns):
            raise ValueError(f"Invalid/missing CSV columns in {path}: {columns}")
        for number, row in enumerate(reader, 1):
            if None in row or any(row[c] is None for c in required):
                raise ValueError(f"Malformed record {number} in {path}")
            yield row


def _category(value):
    text = str(value).strip() if value is not None else ""
    return text or None


def prepare_stays(stay_rows, patient_rows, window_hours=24.0):
    """Join label/stay/patient records without Cartesian expansion.

    All label-valid distinct stays are considered. Require approximate age >=18
    and an ongoing ICU stay at the fixed decision time. Identical patient records
    collapse; conflicting demographic records quarantine that patient's stays.
    """
    if not math.isfinite(window_hours) or window_hours <= 0:
        raise ValueError("window_hours must be finite and positive")
    label_result = build_icu_labels(stay_rows)
    audit = [{"stage": "labels", **asdict(issue)} for issue in label_result.issues]
    source = defaultdict(list)
    for row in stay_rows:
        try:
            source[_identifier(row["stay_id"])].append(row)
        except ValueError:
            continue
    wanted = {label.subject_id for label in label_result.labels}
    patients = {}
    conflicts = set()
    for row in patient_rows:
        try:
            sid = _identifier(row["subject_id"])
        except ValueError:
            continue
        if sid not in wanted:
            continue
        values = tuple(
            _category(row[c]) for c in ("gender", "anchor_age", "anchor_year")
        )
        if sid in patients and patients[sid] != values:
            conflicts.add(sid)
        patients[sid] = values
    cohort = {}
    for label in label_result.labels:
        sid = label.subject_id
        rows = source[label.stay_id]
        start = _timestamp(rows[0]["intime"], "intime")
        end = _timestamp(rows[0]["outtime"], "outtime")
        prediction = start + timedelta(hours=window_hours)
        reason = None
        age = math.nan
        gender = None
        units = {_category(row["first_careunit"]) for row in rows}
        if sid not in patients or sid in conflicts:
            reason = "missing_or_conflicting_patient"
        else:
            gender, anchor_age, anchor_year = patients[sid]
            try:
                # Year-based approximation; age >89 may be deidentification-coded.
                age = float(
                    _identifier(anchor_age) + start.year - _identifier(anchor_year)
                )
                if age < 18:
                    reason = "not_adult_by_approximate_age"
            except ValueError:
                reason = "invalid_age_metadata"
        if len(units) != 1:
            reason = "conflicting_first_careunit"
        if end <= prediction:
            reason = "not_in_icu_at_prediction_time"
        if reason:
            audit.append(
                {"stage": "cohort", "stay_id": label.stay_id, "reason": reason}
            )
            continue
        cohort[label.stay_id] = {
            "subject_id": sid,
            "hadm_id": label.hadm_id,
            "stay_id": label.stay_id,
            "icu_los_hours": label.icu_los_hours,
            "prediction_time": prediction,
            "intime": start,
            "age_at_icu": age,
            "gender": gender,
            "first_careunit": next(iter(units)),
        }
    return cohort, audit


def validate_items(item_rows):
    """Check the documented item identities against the supplied dictionary."""
    entries = {}
    for row in item_rows:
        try:
            item = _identifier(row["itemid"])
        except ValueError:
            continue
        if item not in VITALS:
            continue
        value = (row["label"].strip(), row["linksto"].strip(), row["unitname"].strip())
        if item in entries and entries[item] != value:
            raise ValueError(f"Conflicting d_items definition for {item}")
        entries[item] = value
    for item, (_, _, _, unit) in VITALS.items():
        if item not in entries:
            raise ValueError(f"Required vital item {item} missing from d_items")
        if entries[item][1] != "chartevents" or entries[item][2].lower() != unit:
            raise ValueError(f"Unexpected source/unit for {item}: {entries[item]}")
    return entries


def extract_features(cohort, event_rows):
    """Join on stay_id and verify subject/hadm; aggregate only available values.

    Retain latest stored version per (stay, item, charttime) known at decision.
    Identical copies collapse. Conflicting values at the latest equal storetime
    cause that observation to be omitted. File row order cannot determine `last`.
    Only selected first-window observations are held in memory, not the full CSV.
    """
    counters = Counter()
    observations = {}
    for row in event_rows:
        counters["event_rows_scanned"] += 1
        try:
            item = _identifier(row["itemid"])
        except ValueError:
            counters["invalid_itemid"] += 1
            continue
        if item not in VITALS:
            counters["unselected_item"] += 1
            continue
        try:
            stay_id = _identifier(row["stay_id"])
            stay = cohort.get(stay_id)
            if stay is None:
                counters["not_in_cohort"] += 1
                continue
            if (_identifier(row["subject_id"]), _identifier(row["hadm_id"])) != (
                stay["subject_id"],
                stay["hadm_id"],
            ):
                counters["identifier_mismatch"] += 1
                continue
            chart = _timestamp(row["charttime"], "charttime")
            stored = _timestamp(row["storetime"], "storetime")
        except ValueError:
            counters["invalid_identifier_or_timestamp"] += 1
            continue
        if not stay["intime"] <= chart <= stay["prediction_time"]:
            counters["outside_observation_window"] += 1
            continue
        if stored > stay["prediction_time"] or stored < chart:
            counters["late_or_inconsistent_storetime"] += 1
            continue
        name, maximum, inclusive, unit = VITALS[item]
        if row["valueuom"].strip().lower() != unit:
            counters["missing_or_wrong_unit"] += 1
            continue
        try:
            value = float(row["valuenum"])
        except (ValueError, TypeError):
            counters["invalid_numeric_value"] += 1
            continue
        if (
            not math.isfinite(value)
            or value <= 0
            or (value > maximum if inclusive else value >= maximum)
        ):
            counters["outside_fixed_plausibility_range"] += 1
            continue
        key = (stay_id, item, chart)
        previous = observations.get(key)
        if previous is None or stored > previous[0]:
            observations[key] = (stored, {value})
        elif stored == previous[0]:
            counters["same_timestamp_records"] += 1
            previous[1].add(value)
    by_stay = defaultdict(lambda: defaultdict(list))
    for (stay_id, item, chart), (_, values) in observations.items():
        if len(values) != 1:
            counters["conflicting_measurements_omitted"] += 1
            continue
        by_stay[stay_id][VITALS[item][0]].append((chart, next(iter(values))))
        counters["measurements_used"] += 1
    result = []
    for stay in sorted(cohort.values(), key=lambda r: (r["intime"], r["stay_id"])):
        row = dict(stay)
        for name, *_ in VITALS.values():
            values = sorted(by_stay[stay["stay_id"]][name])
            if values:
                numbers = [value for _, value in values]
                stats = (
                    math.fsum(numbers) / len(numbers),
                    min(numbers),
                    max(numbers),
                    values[-1][1],
                )
            else:
                stats = (math.nan,) * 4
            row.update({f"{name}_{stat}": value for stat, value in zip(STATS, stats)})
        result.append(row)
    return result, dict(counters)


class FeatureEncoder:
    """Train-only category vocabularies; numerical NaNs preserved for LightGBM."""

    def __init__(self, mappings=None):
        self.mappings = mappings

    def fit(self, training_rows):
        """Require explicitly training-only records; never fit on calibration/test."""
        if not training_rows or any(row["split"] != "train" for row in training_rows):
            raise ValueError("Fit requires nonempty training-only rows")
        self.mappings = {
            name: {
                value: i
                for i, value in enumerate(
                    sorted(
                        {row[name] for row in training_rows if row[name] is not None}
                    )
                )
            }
            for name in CATEGORICAL
        }
        return self

    def transform(self, rows):
        """Return X in fixed order. Missing/unseen categories use code -1."""
        if self.mappings is None:
            raise ValueError("Fit or load an encoder before transform")
        matrix = np.empty((len(rows), len(FEATURE_NAMES)), dtype=np.float64)
        for i, row in enumerate(rows):
            for j, name in enumerate(FEATURE_NAMES):
                matrix[i, j] = (
                    self.mappings[name].get(row[name], -1)
                    if name in CATEGORICAL
                    else row[name]
                )
        return matrix

    def metadata(self):
        return {
            "feature_names": FEATURE_NAMES,
            "categorical_feature_indices": [
                FEATURE_NAMES.index(c) for c in CATEGORICAL
            ],
            "category_mappings": self.mappings,
            "unknown_or_missing_category_code": -1,
            "numeric_missing_policy": "preserve NaN; no imputation or scaling",
            "fit_partition": "train",
        }
