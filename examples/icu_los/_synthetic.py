# Contributors: Yiming Sun (yiming54), Caleb Brinkman (cbrin5),
# Ansh Tomar (atoma6)
# Paper: Decision-Informed Online Conformal Prediction for ICU Resource Allocation
# https://proceedings.mlr.press/v340/dronavajjala26a.html
# Scope: private LOS example helper; no allocation-method reproduction.
"""Generate tiny INVENTED fixtures matching documented MIMIC table schemas."""

import csv
from datetime import datetime, timedelta
from pathlib import Path


def fixture_tables():
    """Five fictional patients; repeat stays, short stays, and boundary crossings."""
    patients = [
        {
            "subject_id": subject,
            "gender": "F" if subject % 2 else "M",
            "anchor_age": 40 + subject,
            "anchor_year": 2150,
            "anchor_year_group": "2011 - 2013",
            "dod": "",
        }
        for subject in range(1, 6)
    ]
    stays = []

    def add(
        subject, stay_id, year, days=2, day=1, unit="Medical Intensive Care Unit (MICU)"
    ):
        start = datetime(year, 1, day, 8)
        row = {
            "subject_id": subject,
            "hadm_id": 100 + subject,
            "stay_id": stay_id,
            "first_careunit": unit,
            "last_careunit": unit,
            "intime": str(start),
            "outtime": str(start + timedelta(days=days)),
            "los": days,
        }
        stays.append(row)

    add(1, 1001, 2150)
    add(1, 1002, 2150, days=3, day=10)
    add(2, 2001, 2155, days=2.5)
    add(3, 3001, 2170, days=4, unit="Surgical Intensive Care Unit (SICU)")
    add(4, 4001, 2190, days=5, unit="Coronary Care Unit (CCU)")
    add(5, 5001, 2150)
    add(5, 5002, 2190)
    add(1, 1003, 2150, days=1, day=20)  # Discharged exactly at prediction time.
    stays.append(dict(stays[0]))  # Identical duplicate cannot multiply samples.
    items = [
        {
            "itemid": item,
            "label": label,
            "abbreviation": label,
            "linksto": "chartevents",
            "category": "Routine Vital Signs",
            "unitname": unit,
            "param_type": "Numeric",
            "lownormalvalue": "",
            "highnormalvalue": "",
        }
        for item, label, unit in (
            (220045, "Heart Rate", "bpm"),
            (220210, "Respiratory Rate", "insp/min"),
            (220277, "O2 saturation pulseoxymetry", "%"),
        )
    ]
    events = []

    def event(stay, item, hours, value, lag=0.1, **changes):
        chart = datetime.fromisoformat(stay["intime"]) + timedelta(hours=hours)
        unit = {220045: "bpm", 220210: "insp/min", 220277: "%"}[item]
        return {
            "subject_id": stay["subject_id"],
            "hadm_id": stay["hadm_id"],
            "stay_id": stay["stay_id"],
            "caregiver_id": 1,
            "charttime": str(chart),
            "storetime": str(chart + timedelta(hours=lag)),
            "itemid": item,
            "value": str(value),
            "valuenum": value,
            "valueuom": unit,
            "warning": 0,
            **changes,
        }

    for stay in stays[:-1]:
        for item, value in ((220045, 70), (220210, 16), (220277, 96)):
            if stay["stay_id"] == 2001 and item == 220277:
                continue  # Missing vital remains NaN, including in training.
            for hour, offset in ((1, 0), (2, 2)):
                events.append(event(stay, item, hour, value + offset))
    events.extend(
        [
            dict(events[0]),
            event(stays[0], 220045, -1, 250),
            event(stays[0], 220045, 25, 250),
            event(stays[0], 220045, 23, 250, lag=2),
            event(stays[0], 220045, 3, 250, hadm_id=999),
            event(stays[0], 220045, 3, 999),
        ]
    )
    return {
        "icu/icustays": stays,
        "hosp/patients": patients,
        "icu/d_items": items,
        "icu/chartevents": events,
    }


def write_fixtures(root: Path):
    """Write made-up CSVs and a provenance marker; never overwrite inputs."""
    if root.exists() and any(root.iterdir()):
        raise ValueError("Fixture directory must be new or empty")
    tables = fixture_tables()
    for name, rows in tables.items():
        path = root / f"{name}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (root / "SYNTHETIC_ONLY.txt").write_text("Invented records. Not MIMIC patients.\n")
