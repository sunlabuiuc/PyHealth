"""Invented HiRID-shaped records shared by the LabTOP and HiRID tests.

Every ID, timestamp and value here is made up. Column names, dtypes, file
layout and variable names follow HiRID 1.1.1 and the LabTOP paper (Table 6),
so the rows look like those the real ``HIRIDDataset`` produces.

One set of raw rows feeds two paths:

* :func:`write_hirid_root` writes them as the CSV/Parquet files that
  ``HIRIDDataset`` reads, for the dataset tests.
* :func:`make_patient` builds the same ``Patient`` directly with polars, for
  the fast task, model and evaluation tests that do not need Dask.

``test_hirid.py`` checks that both paths give the same events.
"""

from datetime import datetime
from pathlib import Path

import pandas as pd
import polars as pl
from transformers import BertTokenizerFast

from pyhealth.data import Patient

# Synthetic codes. Names and units follow HiRID's variable reference.
GLUCOSE, SODIUM, POTASSIUM = 101, 102, 103
HEPARIN = GLUCOSE  # HiRID reuses raw codes across the two source tables
UNKNOWN_CODE = 999
VARIABLE_REFERENCE = [
    ("Observation", GLUCOSE, "Glucose [Moles/volume] in Serum or Plasma", "mmol/l"),
    ("Observation", SODIUM, "Sodium [Moles/volume] in Blood", "mmol/l"),
    ("Observation", POTASSIUM, "Potassium [Moles/volume] in Blood", "mmol/l"),
    ("Pharma", HEPARIN, "Heparin", "IE"),
]

# Admission times. 2150-01-05 is a Monday.
ADMISSIONS = {
    # Normal two-day stay; crosses midnight and has a shared 10-minute bin.
    "1": datetime(2150, 1, 5, 8, 0),
    # Three-hour stay; shorter than LabTOP's six-hour minimum.
    "2": datetime(2150, 2, 1, 9, 0),
    # Edge cases: pre-admission, unknown code and non-numeric rows.
    "3": datetime(2150, 3, 1, 22, 0),
}
GENERAL = [
    # patientid, sex, age, discharge_status
    ("1", "F", 65, "alive"),
    ("2", "M", 70, "dead"),
    ("3", "F", 54, "alive"),
]
# patientid, datetime, variableid, value
OBSERVATIONS = [
    ("1", datetime(2150, 1, 5, 8, 13), GLUCOSE, 7.2),
    ("1", datetime(2150, 1, 5, 8, 13), SODIUM, 141.0),
    ("1", datetime(2150, 1, 5, 8, 15), POTASSIUM, 4.1),
    ("1", datetime(2150, 1, 5, 13, 40), GLUCOSE, 6.8),
    ("1", datetime(2150, 1, 6, 0, 20), GLUCOSE, 8.1),
    ("1", datetime(2150, 1, 6, 0, 20), SODIUM, 139.0),
    ("1", datetime(2150, 1, 6, 10, 5), POTASSIUM, 3.9),
    ("2", datetime(2150, 2, 1, 10, 0), GLUCOSE, 5.5),
    ("2", datetime(2150, 2, 1, 12, 0), SODIUM, 138.0),
    ("3", datetime(2150, 3, 1, 21, 30), GLUCOSE, 9.9),  # before admission
    ("3", datetime(2150, 3, 1, 22, 30), UNKNOWN_CODE, 1.0),  # not in reference
    ("3", datetime(2150, 3, 1, 23, 0), SODIUM, None),  # non-numeric result
    ("3", datetime(2150, 3, 2, 6, 0), GLUCOSE, 6.1),
    ("3", datetime(2150, 3, 2, 7, 0), GLUCOSE, 6.3),
]
# patientid, givenat, pharmaid, givendose, doseunit
PHARMA = [
    ("1", datetime(2150, 1, 5, 9, 2), HEPARIN, 5000.0, "IE"),
    ("3", datetime(2150, 3, 2, 6, 30), HEPARIN, 2500.0, "IE"),
]
# Rows that HIRIDDataset must drop: a same-time duplicate (the first row
# above wins) and an untimed observation.
RAW_ONLY_OBSERVATIONS = [
    ("1", datetime(2150, 1, 5, 8, 13), GLUCOSE, 99.0),
    ("1", None, GLUCOSE, 50.0),
]

VOCAB = (
    "[PAD] [UNK] [CLS] [SEP] [MASK] observation pharma _ tables records "
    "glucose sodium potassium heparin [ ] / moles volume in serum or plasma "
    "blood mmol l ie . " + " ".join(str(i) for i in range(10)) + " "
    + " ".join(f"##{i}" for i in range(10))
)


def build_tokenizer(directory: Path) -> BertTokenizerFast:
    """Return an offline WordPiece tokenizer covering the invented records."""
    (directory / "vocab.txt").write_text("\n".join(VOCAB.split()))
    return BertTokenizerFast.from_pretrained(directory, local_files_only=True)


def write_variable_reference(path: Path) -> Path:
    """Write ``hirid_variable_reference.csv`` with HiRID's column names."""
    pd.DataFrame(
        VARIABLE_REFERENCE, columns=["Source Table", "ID", "Variable Name", "Unit"]
    ).to_csv(path, index=False)
    return path


def write_hirid_root(root: Path) -> Path:
    """Write the raw-stage HiRID layout that ``HIRIDDataset`` reads."""
    write_variable_reference(root / "hirid_variable_reference.csv")
    pd.DataFrame(
        [
            (int(pid), ADMISSIONS[pid].strftime("%Y-%m-%d %H:%M:%S"), sex, age, st)
            for pid, sex, age, st in GENERAL
        ],
        columns=["patientid", "admissiontime", "sex", "age", "discharge_status"],
    ).to_csv(root / "general_table.csv", index=False)

    rows = OBSERVATIONS + RAW_ONLY_OBSERVATIONS
    observations = pd.DataFrame(
        {
            "patientid": [int(r[0]) for r in rows],
            "datetime": pd.to_datetime([r[1] for r in rows]),
            "entertime": pd.to_datetime([r[1] for r in rows]),
            "status": 8,
            "stringvalue": None,
            "type": None,
            "value": [r[3] for r in rows],
            "variableid": [r[2] for r in rows],
        }
    )
    pharma = pd.DataFrame(
        {
            "patientid": [int(r[0]) for r in PHARMA],
            "pharmaid": [r[2] for r in PHARMA],
            "givenat": pd.to_datetime([r[1] for r in PHARMA]),
            "enteredentryat": pd.to_datetime([r[1] for r in PHARMA]),
            "givendose": [r[3] for r in PHARMA],
            "cumulativedose": [r[3] for r in PHARMA],
            "fluidamount_calc": 0.0,
            "cumulfluidamount_calc": 0.0,
            "doseunit": [r[4] for r in PHARMA],
            "route": "iv",
            "infusionid": range(len(PHARMA)),
            "typeid": 1,
            "subtypeid": 8.0,
            "recordstatus": 8,
        }
    )
    for name, frame in (
        ("observation_tables", observations),
        ("pharma_records", pharma),
    ):
        directory = root / name / "parquet"
        directory.mkdir(parents=True)
        frame.to_parquet(directory / "part-0.parquet", index=False)
    return root


def make_patient(patient_id: str) -> Patient:
    """Build the ``Patient`` that ``HIRIDDataset`` yields, without Dask."""
    sex, age, status = next(g[1:] for g in GENERAL if g[0] == patient_id)
    rows = [
        {
            "event_type": "general_table",
            "timestamp": ADMISSIONS[patient_id],
            "general_table/sex": sex,
            "general_table/age": str(age),
            "general_table/discharge_status": status,
        }
    ]
    for pid, when, code, value in OBSERVATIONS:
        if pid == patient_id:
            rows.append(
                {
                    "event_type": "observation_tables",
                    "timestamp": when,
                    # HIRIDDataset yields codes as floats.
                    "observation_tables/variableid": float(code),
                    "observation_tables/value": value,
                }
            )
    for pid, when, code, dose, unit in PHARMA:
        if pid == patient_id:
            rows.append(
                {
                    "event_type": "pharma_records",
                    "timestamp": when,
                    "pharma_records/pharmaid": float(code),
                    "pharma_records/givendose": dose,
                    "pharma_records/doseunit": unit,
                }
            )
    frame = pl.from_dicts(rows, infer_schema_length=None).with_columns(
        patient_id=pl.lit(patient_id)
    )
    return Patient(patient_id, frame)


# Expected serialization of patient 1, one string per event, in time order.
# Lab events are supervised from the value onwards (value, unit, end marker);
# time, table and item tokens are context. Medications carry no dose.
_GLU = "glucose [ moles / volume ] in serum or plasma"
_NA = "sodium [ moles / volume ] in blood"
_K = "potassium [ moles / volume ] in blood"
_OBS = "observation _ tables"
END = "|endofevent|"
PATIENT_1_EVENTS = [
    # (context tokens, supervised tokens)
    (f"[DAY_1] [MON] [08h] [10m] {_OBS} {_GLU}", f"7 . 2 mmol / l {END}"),
    (f"[DAY_1] [MON] [08h] [10m] {_OBS} {_NA}", f"1 ##4 ##1 . 0 mmol / l {END}"),
    (f"[DAY_1] [MON] [08h] [10m] {_OBS} {_K}", f"4 . 1 mmol / l {END}"),
    (f"[DAY_1] [MON] [09h] [00m] pharma _ records heparin ie {END}", ""),
    (f"[DAY_1] [MON] [13h] [40m] {_OBS} {_GLU}", f"6 . 8 mmol / l {END}"),
    (f"[DAY_2] [TUE] [00h] [20m] {_OBS} {_GLU}", f"8 . 1 mmol / l {END}"),
    (f"[DAY_2] [TUE] [00h] [20m] {_OBS} {_NA}", f"1 ##3 ##9 . 0 mmol / l {END}"),
    (f"[DAY_2] [TUE] [10h] [00m] {_OBS} {_K}", f"3 . 9 mmol / l {END}"),
]
