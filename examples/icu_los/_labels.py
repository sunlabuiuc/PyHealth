# Contributors: Yiming Sun (yiming54), Caleb Brinkman (cbrin5),
# Ansh Tomar (atoma6)
# Paper: Decision-Informed Online Conformal Prediction for ICU Resource Allocation
# https://proceedings.mlr.press/v340/dronavajjala26a.html
# Scope: private LOS example helper; no allocation-method reproduction.
"""Build total ICU LOS labels from the documented MIMIC-IV icustays columns.

No model, feature extraction, imputation, cohort selection, or split is fitted.
Sources and explicit validation choices: docs/examples/mimic4_icu_los_lightgbm.rst.
"""

import csv
import gzip
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

REQUIRED_COLUMNS = ("subject_id", "hadm_id", "stay_id", "intime", "outtime")
LABEL_COLUMNS = ("subject_id", "hadm_id", "stay_id", "icu_los_hours")
# Nothing is approved as a predictor in this stage, including the identifiers.
PREDICTOR_COLUMNS: tuple[str, ...] = ()


@dataclass(frozen=True)
class ICULabel:
    """One ICU stay's tracking identifiers and continuous target in hours."""

    subject_id: int
    hadm_id: int
    stay_id: int
    icu_los_hours: float


@dataclass(frozen=True)
class AuditIssue:
    """A discarded input record; row numbers count data rows starting at one."""

    row_number: int
    stay_id: int | None
    reason: str


@dataclass(frozen=True)
class LabelResult:
    """Accepted stay labels and an explicit record of every discarded input row."""

    labels: list[ICULabel]
    issues: list[AuditIssue]
    input_rows: int

    def summary(self) -> dict[str, Any]:
        """Return counts and unresolved stage settings, without identifiers."""
        counts: dict[str, int] = defaultdict(int)
        for issue in self.issues:
            counts[issue.reason] += 1
        return {
            "input_rows": self.input_rows,
            "accepted_stays": len(self.labels),
            "discarded_rows": len(self.issues),
            "discard_reasons": dict(sorted(counts.items())),
            "target": "total_icu_los_hours",
            "predictor_columns": list(PREDICTOR_COLUMNS),
            "prediction_time": None,
            "observation_window": None,
            "study_cohort_criteria": None,
            "split_policy": None,
            "model_trained": False,
        }


def _identifier(value: Any) -> int:
    """Accept positive integer identifiers, not rounded floats or booleans."""
    if isinstance(value, bool):
        raise ValueError("invalid_identifier")  # noqa: TRY004
    text = str(value).strip()
    if not re.fullmatch(r"[0-9]+", text) or int(text) <= 0:
        raise ValueError("invalid_identifier")
    return int(text)


def _timestamp(value: Any, column: str) -> datetime:
    """Read a timezone-naive SQL timestamp without guessing a local timezone.

    Accepted text is YYYY-MM-DD HH:MM:SS, optionally with fractional seconds.
    datetime values are also accepted, but timezone-aware values are rejected.
    Missing endpoints are never inferred from another table or the los column.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"missing_{column}")
    if isinstance(value, datetime):
        result = value
    else:
        text = str(value).strip()
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d{1,6})?", text):
            raise ValueError(f"invalid_{column}")
        try:
            result = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"invalid_{column}") from exc
    if result.tzinfo is not None:
        raise ValueError(f"timezone_aware_{column}")
    return result


def calculate_icu_los_hours(intime: Any, outtime: Any) -> float:
    """Compute total ICU LOS, keeping fractional hours across calendar days.

    Args:
        intime: ICU admission timestamp in the documented timestamp format.
        outtime: ICU discharge timestamp on the same deidentified clock.

    Returns:
        Positive total ICU duration in hours, without clipping or rounding.

    Raises:
        ValueError: Either endpoint is missing/invalid, or duration is nonpositive.
    """
    start = _timestamp(intime, "intime")
    end = _timestamp(outtime, "outtime")
    duration = (end - start).total_seconds() / 3600.0
    if duration <= 0:
        raise ValueError("nonpositive_icu_los")
    return duration


def build_icu_labels(rows: Iterable[Mapping[str, Any]]) -> LabelResult:
    """Validate a single icustays table and return one label per unique stay.

    Missing required columns are schema errors and stop processing. Bad values
    are quarantined. Identical duplicates on the five label-source fields are
    collapsed; any conflicting or invalid member of a stay group quarantines
    that entire group. An admission associated with multiple subjects is also
    quarantined. Different stay IDs are retained, including repeated admissions
    or patients. No first-stay, age, death, duration-cap, or 24-hour filter is used.
    """
    groups: dict[int, list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    issues: list[AuditIssue] = []
    n_rows = 0
    for n_rows, row in enumerate(rows, start=1):
        missing = set(REQUIRED_COLUMNS) - row.keys()
        if missing:
            raise ValueError(f"Row {n_rows}: missing columns {sorted(missing)}")
        try:
            stay_id = _identifier(row["stay_id"])
        except ValueError:
            issues.append(AuditIssue(n_rows, None, "invalid_stay_id"))
            continue
        groups[stay_id].append((n_rows, row))

    # Detect inconsistent hospital admission ownership before accepting any stay.
    owners: dict[int, set[int]] = defaultdict(set)
    for entries in groups.values():
        for _, row in entries:
            try:
                owners[_identifier(row["hadm_id"])].add(_identifier(row["subject_id"]))
            except ValueError:
                continue
    conflicting_admissions = {key for key, value in owners.items() if len(value) > 1}
    labels: list[ICULabel] = []
    for stay_id, entries in groups.items():
        parsed = []
        errors: dict[int, str] = {}
        for number, row in entries:
            try:
                subject_id = _identifier(row["subject_id"])
                hadm_id = _identifier(row["hadm_id"])
                start = _timestamp(row["intime"], "intime")
                end = _timestamp(row["outtime"], "outtime")
                duration = calculate_icu_los_hours(start, end)
                if hadm_id in conflicting_admissions:
                    raise ValueError("conflicting_admission_subject")
                parsed.append((number, subject_id, hadm_id, start, end, duration))
            except ValueError as exc:
                errors[number] = str(exc)
        if errors:
            for number, _ in entries:
                issues.append(
                    AuditIssue(
                        number, stay_id, errors.get(number, "invalid_duplicate_group")
                    )
                )
            continue
        signatures = {item[1:5] for item in parsed}
        if len(signatures) > 1:
            issues.extend(
                AuditIssue(number, stay_id, "conflicting_stay_records")
                for number, _ in entries
            )
            continue
        _, subject_id, hadm_id, _, _, duration = parsed[0]
        labels.append(ICULabel(subject_id, hadm_id, stay_id, duration))
        issues.extend(
            AuditIssue(number, stay_id, "duplicate_label_source")
            for number, _ in entries[1:]
        )
    assert n_rows == len(labels) + len(issues)
    return LabelResult(
        sorted(labels, key=lambda row: row.stay_id),
        sorted(issues, key=lambda issue: issue.row_number),
        n_rows,
    )


def read_icustays(path: Path) -> list[dict[str, str]]:
    """Read a CSV or gzip CSV and validate headers before any row processing."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)):
            raise ValueError("Duplicate CSV column names")
        missing = set(REQUIRED_COLUMNS) - set(columns)
        if missing:
            raise ValueError(f"Missing required CSV columns: {sorted(missing)}")
        records = []
        for number, row in enumerate(reader, start=1):
            if None in row or any(row[key] is None for key in REQUIRED_COLUMNS):
                raise ValueError(f"Malformed CSV record at data row {number}")
            records.append(row)
        return records
