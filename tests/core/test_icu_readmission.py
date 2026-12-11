"""Unit tests for ICUReadmissionMIMIC3 (BTY-73 stage 1)."""

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import torch

from pyhealth.data import Event
from pyhealth.datasets import (
    MIMIC3Dataset,
    PatientSplit,
    create_sample_dataset,
    get_dataloader,
)
from pyhealth.tasks import ICUReadmissionMIMIC3


class _FakePatient:
    """Lightweight patient double for fast synthetic task unit tests."""

    def __init__(self, patient_id: str, events_by_type: dict[str, list[Event]]):
        self.patient_id = patient_id
        self._events = events_by_type

    def get_events(self, event_type: str, **kwargs) -> list[Event]:
        return list(self._events.get(event_type, []))


def _parse_ts(val):
    if isinstance(val, str) and "-" in val:
        try:
            return datetime.strptime(val, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return val
    return val


def _make_patient(
    patient_id: str,
    dob: str = "1960-01-01 00:00:00",
    gender: str = "M",
    dod: str | None = None,
    admissions: list[dict] | None = None,
    icustays: list[dict] | None = None,
    diagnoses: list[dict] | None = None,
    procedures: list[dict] | None = None,
    prescriptions: list[dict] | None = None,
    chartevents: list[dict] | None = None,
) -> _FakePatient:
    """Build a minimal synthetic Patient with MIMIC-III-style events."""
    by_type: dict[str, list[Event]] = {
        "patients": [
            Event(
                event_type="patients",
                timestamp=None,
                gender=gender,
                dob=dob,
                dod=dod,
                dod_hosp=None,
                dod_ssn=None,
                expire_flag="1" if dod else "0",
            )
        ],
        "admissions": [],
        "icustays": [],
        "diagnoses_icd": [],
        "procedures_icd": [],
        "prescriptions": [],
        "chartevents": [],
    }
    for row in admissions or []:
        by_type["admissions"].append(
            Event(
                event_type="admissions",
                timestamp=_parse_ts(row["admittime"]),
                **{k: v for k, v in row.items() if k != "admittime"},
            )
        )
    for row in icustays or []:
        by_type["icustays"].append(
            Event(
                event_type="icustays",
                timestamp=_parse_ts(row["intime"]),
                **{k: v for k, v in row.items() if k != "intime"},
            )
        )
    for row in diagnoses or []:
        by_type["diagnoses_icd"].append(
            Event(
                event_type="diagnoses_icd",
                timestamp=_parse_ts(row.get("dischtime")),
                hadm_id=row.get("hadm_id"),
                icd9_code=row.get("icd9_code"),
            )
        )
    for row in procedures or []:
        by_type["procedures_icd"].append(
            Event(
                event_type="procedures_icd",
                timestamp=_parse_ts(row.get("dischtime")),
                hadm_id=row.get("hadm_id"),
                icd9_code=row.get("icd9_code"),
            )
        )
    for row in prescriptions or []:
        by_type["prescriptions"].append(
            Event(
                event_type="prescriptions",
                timestamp=_parse_ts(row.get("startdate")),
                hadm_id=row.get("hadm_id"),
                ndc=row.get("ndc"),
                drug=row.get("drug"),
            )
        )
    for row in chartevents or []:
        by_type["chartevents"].append(
            Event(
                event_type="chartevents",
                timestamp=_parse_ts(row.get("charttime")),
                hadm_id=row.get("hadm_id"),
                icustay_id=row.get("icustay_id"),
                itemid=row.get("itemid"),
            )
        )
    return _FakePatient(patient_id=patient_id, events_by_type=by_type)


class TestICUReadmissionMIMIC3(unittest.TestCase):
    """Unit tests for ICUReadmissionMIMIC3 task."""

    def setUp(self) -> None:
        self.task = ICUReadmissionMIMIC3()

    def test_positive_and_negative_readmission(self):
        """No mortality: verify positive, far-future, and single-stay labels."""
        patient = _make_patient(
            "p1",
            admissions=[
                {
                    "hadm_id": "h1",
                    "admittime": "2020-01-01 00:00:00",
                    "dischtime": "2020-01-05 00:00:00",
                    "admission_type": "EMERGENCY",
                },
                {
                    "hadm_id": "h2",
                    "admittime": "2020-01-15 00:00:00",
                    "dischtime": "2020-01-20 00:00:00",
                    "admission_type": "URGENT",
                },
                {
                    "hadm_id": "h3",
                    "admittime": "2020-04-01 00:00:00",
                    "dischtime": "2020-04-05 00:00:00",
                    "admission_type": "ELECTIVE",
                },
            ],
            icustays=[
                # Unsorted order to test chronological sorting
                {
                    "hadm_id": "h3",
                    "icustay_id": "icu3",
                    "intime": "2020-04-01 02:00:00",
                    "outtime": "2020-04-03 02:00:00",
                },
                {
                    "hadm_id": "h1",
                    "icustay_id": "icu1",
                    "intime": "2020-01-01 01:00:00",
                    "outtime": "2020-01-03 01:00:00",
                },
                {
                    "hadm_id": "h2",
                    "icustay_id": "icu2",
                    "intime": "2020-01-15 01:00:00",
                    "outtime": "2020-01-18 01:00:00",
                },
            ],
        )
        samples = self.task(patient)
        # Scenario control: no mortality information is present.
        patient_event = patient.get_events(event_type="patients")[0]
        self.assertIsNone(patient_event.dod)
        self.assertTrue(
            all(
                getattr(adm, "deathtime", None) is None
                for adm in patient.get_events(event_type="admissions")
            )
        )
        self.assertEqual(len(samples), 3)
        self.assertEqual([s["visit_id"] for s in samples], ["icu1", "icu2", "icu3"])
        self.assertEqual([s["readmission"] for s in samples], [1, 0, 0])
        # Prior ICU count within 1 year increases chronologically
        self.assertEqual(samples[0]["stat"][4], 0.0)
        self.assertEqual(samples[1]["stat"][4], 1.0)
        self.assertEqual(samples[2]["stat"][4], 2.0)

    def test_exact_30_day_boundary(self):
        """Exact 30-day gap is positive; 30 days + 1 second is negative."""
        p_exact = _make_patient(
            "p_exact",
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 00:00:00",
                    "outtime": "2020-01-02 00:00:00",
                },
                {
                    "hadm_id": "h2",
                    "icustay_id": "i2",
                    "intime": "2020-02-01 00:00:00",
                    "outtime": "2020-02-03 00:00:00",
                },
            ],
        )
        p_after = _make_patient(
            "p_after",
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 00:00:00",
                    "outtime": "2020-01-02 00:00:00",
                },
                {
                    "hadm_id": "h2",
                    "icustay_id": "i2",
                    "intime": "2020-02-01 00:00:01",
                    "outtime": "2020-02-03 00:00:00",
                },
            ],
        )
        self.assertEqual(self.task(p_exact)[0]["readmission"], 1)
        self.assertEqual(self.task(p_after)[0]["readmission"], 0)

    def test_pediatric_and_death_exclusions(self):
        """Test minor exclusion, in-ICU death exclusion, and 30d death."""
        minor = _make_patient(
            "minor",
            dob="2010-01-01 00:00:00",
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 00:00:00",
                    "outtime": "2020-01-02 00:00:00",
                }
            ],
        )
        self.assertEqual(self.task(minor), [])
        task_incl = ICUReadmissionMIMIC3(exclude_minors=False)
        self.assertEqual(len(task_incl(minor)), 1)

        icu_death = _make_patient(
            "icu_death",
            dod="2020-01-02 12:00:00",
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 00:00:00",
                    "outtime": "2020-01-03 00:00:00",
                }
            ],
        )
        self.assertEqual(self.task(icu_death), [])

        post_death_within_30d = _make_patient(
            "post_death_30d",
            dod="2020-01-20 00:00:00",
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 00:00:00",
                    "outtime": "2020-01-03 00:00:00",
                }
            ],
        )
        self.assertEqual(self.task(post_death_within_30d), [])

        post_death_after_30d = _make_patient(
            "post_death_after",
            dod="2020-03-01 00:00:00",
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 00:00:00",
                    "outtime": "2020-01-03 00:00:00",
                }
            ],
        )
        samples = self.task(post_death_after_30d)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["readmission"], 0)

    # --- Reviewer example same-day mortality tests (Defect 2) ---

    def test_reviewer_same_day_death_with_exact_deathtime(self):
        """Exact deathtime is preferred over a same-day date-only DOD.

        ICU admission: 2020-01-03 08:00
        ICU discharge: 2020-01-03 12:00
        Date-only DOD: 2020-01-03
        Exact admission deathtime: 2020-01-03 15:00 (hospital discharge)

        Both mortality fields are present.  The exact timestamp places death
        after ICU discharge, so the index stay is excluded as post-discharge
        mortality within the readmission window.
        """
        patient = _make_patient(
            "p_reviewer_exact",
            dod="2020-01-03",
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-03 08:00:00",
                    "outtime": "2020-01-03 12:00:00",
                }
            ],
            admissions=[
                {
                    "hadm_id": "h1",
                    "admittime": "2019-12-01 00:00:00",
                    "dischtime": "2020-01-03 15:00:00",
                    "deathtime": "2020-01-03 15:00:00",  # death after ICU discharge
                }
            ],
        )
        patient_event = patient.get_events(event_type="patients")[0]
        admission_event = patient.get_events(event_type="admissions")[0]
        self.assertEqual(patient_event.dod, "2020-01-03")
        self.assertEqual(admission_event.deathtime, "2020-01-03 15:00:00")

        samples = self.task(patient)
        self.assertEqual([s["visit_id"] for s in samples], [])
        self.assertEqual([s["readmission"] for s in samples], [])

    def test_reviewer_same_day_date_only_dod(self):
        """Date-only DOD on the ICU discharge day excludes the index stay.

        ICU admission: 2020-01-03 08:00
        ICU discharge: 2020-01-03 12:00
        Date-only DOD: 2020-01-03 (no exact deathtime)

        Date-only mortality uses calendar-date comparisons.  A discharge-day
        death is ambiguous within the day and is excluded conservatively.
        """
        patient = _make_patient(
            "p_reviewer_dod_only",
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-03 08:00:00",
                    "outtime": "2020-01-03 12:00:00",
                }
            ],
            dod="2020-01-03",  # date-only DOD (no exact time)
        )
        patient_event = patient.get_events(event_type="patients")[0]
        self.assertEqual(patient_event.dod, "2020-01-03")
        self.assertEqual(patient.get_events(event_type="admissions"), [])

        samples = self.task(patient)
        self.assertEqual([s["visit_id"] for s in samples], [])
        self.assertEqual([s["readmission"] for s in samples], [])

    def test_overlapping_stays_and_invalid_timestamps(self):
        """Overlapping stay does not trigger readmission; invalid stays skipped."""
        patient = _make_patient(
            "p_overlap",
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i_bad",
                    "intime": "not-a-date",
                    "outtime": "2020-01-02 00:00:00",
                },
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 00:00:00",
                    "outtime": "2020-01-05 00:00:00",
                },
                {
                    "hadm_id": "h1",
                    "icustay_id": "i_overlap",
                    "intime": "2020-01-03 00:00:00",
                    "outtime": "2020-01-06 00:00:00",
                },
            ],
        )
        samples = self.task(patient)
        self.assertEqual(len(samples), 2)
        # i1 skips i_overlap (next_in < outtime) -> label 0
        self.assertEqual(samples[0]["readmission"], 0)

    def test_future_event_exclusion_and_alignment(self):
        """Future ICD/med/chart events are excluded; times and codes align."""
        patient = _make_patient(
            "p_leak",
            admissions=[
                {
                    "hadm_id": "h1",
                    "admittime": "2020-01-01 00:00:00",
                    "dischtime": "2020-01-05 00:00:00",
                },
                {
                    "hadm_id": "h2",
                    "admittime": "2020-02-10 00:00:00",
                    "dischtime": "2020-02-15 00:00:00",
                },
            ],
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-02 00:00:00",
                    "outtime": "2020-01-05 00:00:00",
                }
            ],
            diagnoses=[
                {
                    "hadm_id": "h1",
                    "icd9_code": "4019",
                    "dischtime": "2020-01-05 00:00:00",
                },
                {
                    "hadm_id": "h2",
                    "icd9_code": "9999",
                    "dischtime": "2020-02-15 00:00:00",
                },
            ],
            procedures=[
                {
                    "hadm_id": "h1",
                    "icd9_code": "3893",
                    "dischtime": "2020-01-05 00:00:00",
                }
            ],
            prescriptions=[
                {
                    "hadm_id": "h1",
                    "startdate": "2020-01-03 00:00:00",
                    "ndc": "0001",
                },
                # Future prescription outside [intime, outtime]
                {
                    "hadm_id": "h1",
                    "startdate": "2020-01-06 00:00:00",
                    "ndc": "9999",
                },
            ],
            chartevents=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "charttime": "2020-01-02 12:00:00",
                    "itemid": "211",
                },
                # Consecutive duplicate itemid 211 -> keeps latest (01-04 00:00)
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "charttime": "2020-01-04 00:00:00",
                    "itemid": "211",
                },
            ],
        )
        samples = self.task(patient)
        self.assertEqual(len(samples), 1)
        dp_times, dp_codes = samples[0]["dp"]
        self.assertEqual(dp_codes, ["DIAG_4019", "PROC_3893"])
        self.assertEqual(dp_times, [0.0, 0.0])

        cp_times, cp_codes = samples[0]["cp"]
        self.assertEqual(cp_codes, ["MED_0001", "CHART_211"])
        # 2020-01-03 00:00 -> 48h before 01-05 00:00; 2020-01-04 00:00 -> 24h
        self.assertEqual(cp_times, [48.0, 24.0])
        self.assertEqual(len(samples[0]["stat"]), 29)

    def test_empty_streams_and_mixed_batch_collation(self):
        """Empty streams use ([0.0], []) so mixed batches retain timestamps."""
        p_empty = _make_patient(
            "p_empty",
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 00:00:00",
                    "outtime": "2020-01-02 00:00:00",
                }
            ],
        )
        p_full = _make_patient(
            "p_full",
            icustays=[
                {
                    "hadm_id": "h2",
                    "icustay_id": "i2",
                    "intime": "2020-01-01 00:00:00",
                    "outtime": "2020-01-02 00:00:00",
                },
                {
                    "hadm_id": "h3",
                    "icustay_id": "i3",
                    "intime": "2020-01-10 00:00:00",
                    "outtime": "2020-01-12 00:00:00",
                },
            ],
            diagnoses=[
                {
                    "hadm_id": "h2",
                    "icd9_code": "25000",
                    "dischtime": "2020-01-02 00:00:00",
                }
            ],
            prescriptions=[
                {
                    "hadm_id": "h2",
                    "startdate": "2020-01-01 12:00:00",
                    "ndc": "1234",
                }
            ],
        )
        s_empty = self.task(p_empty)[0]
        s_full = self.task(p_full)[0]
        self.assertEqual(s_empty["readmission"], 0)
        self.assertEqual(s_full["readmission"], 1)
        self.assertEqual(s_empty["dp"], ([0.0], []))
        self.assertEqual(s_empty["cp"], ([0.0], []))
        self.assertEqual(len(s_empty["stat"]), len(s_full["stat"]))

        ds = create_sample_dataset(
            samples=[s_empty, s_full],
            input_schema=self.task.input_schema,
            output_schema=self.task.output_schema,
            dataset_name="test_icu_readmission_mixed",
        )
        batch = next(iter(get_dataloader(ds, batch_size=2, shuffle=False)))
        dp_t, dp_c = batch["dp"]
        cp_t, cp_c = batch["cp"]
        self.assertIsNotNone(dp_t)
        self.assertIsNotNone(cp_t)
        self.assertEqual(dp_t.shape, dp_c.shape)
        self.assertEqual(cp_t.shape, cp_c.shape)
        self.assertEqual(batch["stat"].shape, (2, 29))
        self.assertEqual(batch["readmission"].shape, (2, 1))
        self.assertEqual(dp_c[0, 0].item(), 0)
        self.assertGreater(dp_c[1, 0].item(), 1)
        self.assertEqual(batch["readmission"].dtype, torch.float)

    def test_mimic3_dataset_end_to_end_synthetic(self):
        """Verify end-to-end MIMIC3Dataset.set_task(ICUReadmissionMIMIC3())."""
        import pandas as pd

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            pd.DataFrame(
                {
                    "SUBJECT_ID": [1, 2, 3],
                    "GENDER": ["M", "F", "M"],
                    "DOB": [
                        "1965-01-01 00:00:00",
                        "1970-01-01 00:00:00",
                        "2010-01-01 00:00:00",
                    ],
                    "DOD": ["", "", ""],
                    "DOD_HOSP": ["", "", ""],
                    "DOD_SSN": ["", "", ""],
                    "EXPIRE_FLAG": [0, 0, 0],
                }
            ).to_csv(root / "PATIENTS.csv.gz", index=False, compression="gzip")

            pd.DataFrame(
                {
                    "SUBJECT_ID": [1, 1, 2, 2, 3],
                    "HADM_ID": [101, 102, 201, 202, 301],
                    "ADMITTIME": [
                        "2020-01-01 00:00:00",
                        "2020-01-10 00:00:00",
                        "2020-01-01 00:00:00",
                        "2020-01-12 00:00:00",
                        "2020-01-01 00:00:00",
                    ],
                    "DISCHTIME": [
                        "2020-01-04 00:00:00",
                        "2020-01-15 00:00:00",
                        "2020-01-03 00:00:00",
                        "2020-01-15 00:00:00",
                        "2020-01-03 00:00:00",
                    ],
                    "DEATHTIME": ["", "", "", "", ""],
                    "ADMISSION_TYPE": [
                        "EMERGENCY",
                        "EMERGENCY",
                        "ELECTIVE",
                        "EMERGENCY",
                        "ELECTIVE",
                    ],
                    "ADMISSION_LOCATION": [
                        "EMERGENCY ROOM ADMIT",
                        "EMERGENCY ROOM ADMIT",
                        "PHYS REFERRAL/NORMAL DELI",
                        "EMERGENCY ROOM ADMIT",
                        "PHYS REFERRAL/NORMAL DELI",
                    ],
                    "DISCHARGE_LOCATION": [
                        "HOME",
                        "HOME",
                        "HOME",
                        "HOME",
                        "HOME",
                    ],
                    "INSURANCE": [
                        "Medicare",
                        "Medicare",
                        "Private",
                        "Private",
                        "Private",
                    ],
                    "LANGUAGE": ["ENGL", "ENGL", "ENGL", "ENGL", "ENGL"],
                    "RELIGION": [
                        "UNOBTAINABLE",
                        "UNOBTAINABLE",
                        "UNOBTAINABLE",
                        "UNOBTAINABLE",
                        "UNOBTAINABLE",
                    ],
                    "MARITAL_STATUS": [
                        "MARRIED",
                        "MARRIED",
                        "SINGLE",
                        "SINGLE",
                        "SINGLE",
                    ],
                    "ETHNICITY": [
                        "WHITE",
                        "WHITE",
                        "ASIAN",
                        "ASIAN",
                        "WHITE",
                    ],
                    "EDREGTIME": ["", "", "", "", ""],
                    "EDOUTTIME": ["", "", "", "", ""],
                    "DIAGNOSIS": [
                        "SEPSIS",
                        "SEPSIS",
                        "OBS",
                        "SEPSIS",
                        "OBS",
                    ],
                    "HOSPITAL_EXPIRE_FLAG": [0, 0, 0, 0, 0],
                }
            ).to_csv(
                root / "ADMISSIONS.csv.gz", index=False, compression="gzip"
            )

            pd.DataFrame(
                {
                    "SUBJECT_ID": [1, 1, 2, 2, 3],
                    "HADM_ID": [101, 102, 201, 202, 301],
                    "ICUSTAY_ID": [1001, 1002, 2001, 2002, 3001],
                    "DBSOURCE": [
                        "carevue",
                        "carevue",
                        "carevue",
                        "carevue",
                        "carevue",
                    ],
                    "FIRST_CAREUNIT": [
                        "MICU",
                        "MICU",
                        "SICU",
                        "SICU",
                        "SICU",
                    ],
                    "LAST_CAREUNIT": [
                        "MICU",
                        "MICU",
                        "SICU",
                        "SICU",
                        "SICU",
                    ],
                    "INTIME": [
                        "2020-01-01 02:00:00",
                        "2020-01-10 02:00:00",
                        "2020-01-01 02:00:00",
                        "2020-01-12 02:00:00",
                        "2020-01-01 02:00:00",
                    ],
                    "OUTTIME": [
                        "2020-01-03 02:00:00",
                        "2020-01-13 02:00:00",
                        "2020-01-02 02:00:00",
                        "2020-01-14 02:00:00",
                        "2020-01-02 02:00:00",
                    ],
                }
            ).to_csv(root / "ICUSTAYS.csv.gz", index=False, compression="gzip")

            pd.DataFrame(
                {
                    "SUBJECT_ID": [1],
                    "HADM_ID": [101],
                    "SEQ_NUM": [1],
                    "ICD9_CODE": ["4019"],
                }
            ).to_csv(
                root / "DIAGNOSES_ICD.csv.gz", index=False, compression="gzip"
            )

            pd.DataFrame(
                {
                    "SUBJECT_ID": [1],
                    "HADM_ID": [101],
                    "SEQ_NUM": [1],
                    "ICD9_CODE": ["3893"],
                }
            ).to_csv(
                root / "PROCEDURES_ICD.csv.gz", index=False, compression="gzip"
            )

            pd.DataFrame(
                {
                    "SUBJECT_ID": [1],
                    "HADM_ID": [101],
                    "STARTDATE": ["2020-01-02 00:00:00"],
                    "ENDDATE": ["2020-01-03 00:00:00"],
                    "DRUG_TYPE": ["MAIN"],
                    "DRUG": ["Aspirin"],
                    "DRUG_NAME_POE": ["Aspirin"],
                    "DRUG_NAME_GENERIC": ["Aspirin"],
                    "FORMULARY_DRUG_CD": ["ASA81"],
                    "GSN": ["004380"],
                    "NDC": ["0001"],
                    "PROD_STRENGTH": ["81mg"],
                    "DOSE_VAL_RX": ["81"],
                    "DOSE_UNIT_RX": ["mg"],
                    "FORM_VAL_DISP": ["1"],
                    "FORM_UNIT_DISP": ["TAB"],
                    "ROUTE": ["PO"],
                }
            ).to_csv(
                root / "PRESCRIPTIONS.csv.gz", index=False, compression="gzip"
            )

            pd.DataFrame(
                {
                    "SUBJECT_ID": [1],
                    "HADM_ID": [101],
                    "ICUSTAY_ID": [1001],
                    "ITEMID": [211],
                    "CHARTTIME": ["2020-01-02 12:00:00"],
                    "VALUE": ["80"],
                    "VALUENUM": [80.0],
                    "VALUEUOM": ["bpm"],
                }
            ).to_csv(
                root / "CHARTEVENTS.csv.gz", index=False, compression="gzip"
            )

            dataset = MIMIC3Dataset(
                root=str(root),
                tables=[
                    "diagnoses_icd",
                    "procedures_icd",
                    "prescriptions",
                    "chartevents",
                ],
                cache_dir=str(root / "cache"),
            )
            sample_ds = dataset.set_task(self.task)
            try:
                # Patients 1 and 2 have 2 adult stays each; Patient 3 is a minor
                self.assertEqual(len(sample_ds), 4)
                self.assertEqual(sample_ds[0]["stat"].shape, (29,))
            finally:
                sample_ds.close()

            # Verify split-aware set_task with PatientSplit
            train_ds, val_ds = dataset.set_task(
                self.task,
                split=PatientSplit([0.5, 0.5], seed=42),
            )
            try:
                self.assertGreater(len(train_ds), 0)
                self.assertGreater(len(val_ds), 0)
            finally:
                train_ds.close()
                val_ds.close()

    def test_discharge_day_midnight_prescription_excluded(self):
        """Date-only 00:00:00 prescription on discharge day must be excluded."""
        patient = _make_patient(
            "p_mid",
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 08:00:00",
                    "outtime": "2020-01-05 14:00:00",
                }
            ],
            prescriptions=[
                {
                    "hadm_id": "h1",
                    "startdate": "2020-01-03 00:00:00",
                    "ndc": "SAFE",
                },
                {
                    "hadm_id": "h1",
                    "startdate": "2020-01-05 00:00:00",
                    "ndc": "AMBIGUOUS_DISCH_DAY",
                },
            ],
        )
        samples = self.task(patient)
        self.assertEqual(len(samples), 1)
        _, cp_codes = samples[0]["cp"]
        self.assertEqual(cp_codes, ["MED_SAFE"])

    def test_include_chartevents_false(self):
        """include_chartevents=False excludes in-stay chart events from ``cp``."""
        patient = _make_patient(
            "p_no_charts",
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 08:00:00",
                    "outtime": "2020-01-05 00:00:00",
                }
            ],
            chartevents=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "charttime": "2020-01-02 12:00:00",
                    "itemid": "211",
                }
            ],
        )
        task_no_charts = ICUReadmissionMIMIC3(include_chartevents=False)
        no_chart_samples = task_no_charts(patient)
        chart_samples = self.task(patient)

        self.assertEqual([s["visit_id"] for s in no_chart_samples], ["i1"])
        self.assertEqual([s["readmission"] for s in no_chart_samples], [0])
        self.assertEqual(no_chart_samples[0]["cp"], ([0.0], []))
        self.assertEqual(len(no_chart_samples[0]["stat"]), 29)

        self.assertEqual([s["visit_id"] for s in chart_samples], ["i1"])
        self.assertEqual([s["readmission"] for s in chart_samples], [0])
        self.assertEqual(chart_samples[0]["cp"][1], ["CHART_211"])
        self.assertEqual(len(chart_samples[0]["stat"]), 29)

    def test_min_gap_skips_administrative_transfer(self):
        """Stays within min_gap are treated as transfers, not readmissions."""
        patient = _make_patient(
            "p_xfer",
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 00:00:00",
                    "outtime": "2020-01-03 00:00:00",
                },
                # Immediate 30-min transfer to another ICU
                {
                    "hadm_id": "h1",
                    "icustay_id": "i_xfer",
                    "intime": "2020-01-03 00:30:00",
                    "outtime": "2020-01-05 00:00:00",
                },
            ],
        )
        task_with_gap = ICUReadmissionMIMIC3(min_gap=timedelta(hours=2))
        samples = task_with_gap(patient)
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0]["readmission"], 0)

    # --- Regression tests for death timestamp handling (PYH-07G-R1 / PR #1812 fix) ---

    def test_post_discharge_death_same_day_date_only_dod_excluded(self):
        """Same-day post-discharge death with date-only DOD should be excluded.

        Scenario: patient dies on the same calendar day as ICU discharge,
        but has only date-only DOD (no exact deathtime). The sample should
        be excluded because death occurred within the 30-day readmission window
        without a prior readmission.

        This test verifies that date-only DOD correctly triggers the
        post-discharge death exclusion.
        """
        patient = _make_patient(
            "p_post_dod",
            dod="2020-01-05",  # date-only DOD (same day as discharge)
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 08:00:00",
                    "outtime": "2020-01-05 00:00:00",
                }
            ],
        )
        patient_event = patient.get_events(event_type="patients")[0]
        self.assertEqual(patient_event.dod, "2020-01-05")
        self.assertEqual(patient.get_events(event_type="admissions"), [])

        samples = self.task(patient)
        self.assertEqual([s["visit_id"] for s in samples], [])
        self.assertEqual([s["readmission"] for s in samples], [])

    def test_post_discharge_death_same_day_with_exact_deathtime_excluded(self):
        """Same-day post-ICU-discharge death with exact deathtime is excluded.

        Scenario: the patient has an exact admission deathtime at 15:00 on the
        ICU discharge day and no date-only DOD.  ICU discharge is at 00:00 and
        hospital discharge/death at 15:00, so the stay is excluded as mortality
        within the readmission window.
        """
        patient = _make_patient(
            "p_post_exact",
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 08:00:00",
                    "outtime": "2020-01-05 00:00:00",
                }
            ],
            # Add admission with exact deathtime
            admissions=[
                {
                    "hadm_id": "h1",
                    "admittime": "2019-12-01 00:00:00",
                    "dischtime": "2020-01-05 15:00:00",
                    "deathtime": "2020-01-05 15:00:00",  # death at hospital discharge
                }
            ],
        )
        patient_event = patient.get_events(event_type="patients")[0]
        admission_event = patient.get_events(event_type="admissions")[0]
        self.assertIsNone(patient_event.dod)
        self.assertEqual(admission_event.deathtime, "2020-01-05 15:00:00")

        samples = self.task(patient)
        self.assertEqual([s["visit_id"] for s in samples], [])
        self.assertEqual([s["readmission"] for s in samples], [])

    def test_in_icu_death_exclusion(self):
        """Date-only death during the ICU stay excludes the sample."""
        icu_death = _make_patient(
            "icu_death",
            dod="2020-01-02",
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 00:00:00",
                    "outtime": "2020-01-03 00:00:00",
                }
            ],
        )
        self.assertEqual([s["visit_id"] for s in self.task(icu_death)], [])

    def test_valid_readmission_before_subsequent_death(self):
        """Readmission within 30 days should be labeled 1, even if patient later dies.

        Patient has two ICU stays; the second is within 30 days of the first
        (readmission).  A later hospital admission records death in April,
        after both readmission windows, so both ICU stays are kept.  The first
        stay gets label ``1`` and the second gets label ``0``.
        """
        patient = _make_patient(
            "p_readm_before_death",
            dod="2020-04-01 00:00:00",
            admissions=[
                {
                    "hadm_id": "h1",
                    "admittime": "2019-12-01 00:00:00",
                    "dischtime": "2020-01-05 00:00:00",
                },
                {
                    "hadm_id": "h2",
                    "admittime": "2020-02-01 00:00:00",
                    "dischtime": "2020-02-03 00:00:00",
                },
                {
                    "hadm_id": "h3",
                    "admittime": "2020-03-31 00:00:00",
                    "dischtime": "2020-04-01 12:00:00",
                    "deathtime": "2020-04-01 12:00:00",
                },
            ],
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 08:00:00",
                    "outtime": "2020-01-05 00:00:00",
                },
                {
                    "hadm_id": "h2",
                    "icustay_id": "i2",
                    "intime": "2020-02-01 08:00:00",
                    "outtime": "2020-02-03 00:00:00",
                },
            ],
        )
        admission_events = patient.get_events(event_type="admissions")
        self.assertIsNone(getattr(admission_events[0], "deathtime", None))
        self.assertIsNone(getattr(admission_events[1], "deathtime", None))
        self.assertEqual(admission_events[2].deathtime, "2020-04-01 12:00:00")

        samples = self.task(patient)
        # i1 has readmission to i2 within 30 days -> label 1
        # i2 has no subsequent stay -> label 0
        self.assertEqual([s["visit_id"] for s in samples], ["i1", "i2"])
        self.assertEqual([s["readmission"] for s in samples], [1, 0])

    def test_death_before_candidate_readmission(self):
        """Date-only death excludes index and impossible later ICU admission.

        Scenario:
        - Index ICU stay discharged January 5
        - Date-only DOD January 10 (within the 30-day readmission window)
        - Candidate readmission January 15 (after death, within window)

        The index stay is excluded because death occurred within its prediction
        window before a valid readmission.  The later ICU stay is inconsistent
        with the known death date and must not generate a sample.
        """
        patient = _make_patient(
            "p_death_before_readm",
            dod="2020-01-10",
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 08:00:00",
                    "outtime": "2020-01-05 00:00:00",
                },
                {
                    "hadm_id": "h2",
                    "icustay_id": "i2",
                    "intime": "2020-01-15 08:00:00",
                    "outtime": "2020-01-18 00:00:00",
                },
            ],
        )
        samples = self.task(patient)
        self.assertEqual([s["visit_id"] for s in samples], [])
        self.assertEqual([s["readmission"] for s in samples], [])

    def test_date_only_mortality_at_window_boundary_excluded(self):
        """Date-only death on the 30-day boundary calendar date is excluded.

        ``outtime`` is January 3, so ``(outtime + window).date()`` is
        February 2.  Calendar-date mortality on that boundary day is included
        conservatively by ``outtime.date() < death_date <= end_date``.
        """
        patient = _make_patient(
            "p_boundary",
            dod="2020-02-02",
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 00:00:00",
                    "outtime": "2020-01-03 00:00:00",
                },
            ],
        )
        patient_event = patient.get_events(event_type="patients")[0]
        self.assertEqual(patient_event.dod, "2020-02-02")
        self.assertEqual(patient.get_events(event_type="admissions"), [])

        samples = self.task(patient)
        self.assertEqual([s["visit_id"] for s in samples], [])
        self.assertEqual([s["readmission"] for s in samples], [])

    def test_date_only_death_allows_strictly_earlier_readmission(self):
        """A readmission strictly before a date-only death is labeled 1.

        Index stay discharges January 5; the patient has date-only DOD
        January 10, which is inside the 30-day prediction window.  The
        readmission on January 8 is on a strictly earlier calendar date than
        death, so the index stay is retained with label 1.  The readmission
        stay itself is excluded because the death date follows its discharge.
        """
        patient = _make_patient(
            "p_date_before_death",
            dod="2020-01-10",
            admissions=[
                {
                    "hadm_id": "h1",
                    "admittime": "2020-01-01 00:00:00",
                    "dischtime": "2020-01-05 00:00:00",
                },
                {
                    "hadm_id": "h2",
                    "admittime": "2020-01-08 00:00:00",
                    "dischtime": "2020-01-09 00:00:00",
                },
            ],
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 08:00:00",
                    "outtime": "2020-01-05 00:00:00",
                },
                {
                    "hadm_id": "h2",
                    "icustay_id": "i2",
                    "intime": "2020-01-08 08:00:00",
                    "outtime": "2020-01-09 00:00:00",
                },
            ],
        )
        samples = self.task(patient)
        self.assertEqual([s["visit_id"] for s in samples], ["i1"])
        self.assertEqual([s["readmission"] for s in samples], [1])

    def test_date_only_death_same_day_as_readmission_excluded(self):
        """Same-day date-only death and readmission is conservatively excluded.

        The index stay discharges January 5, the patient has date-only DOD
        January 10, and the candidate readmission also starts January 10.
        Calendar-date ordering cannot establish whether readmission preceded
        death, so the index stay and the later stay are both excluded.
        """
        patient = _make_patient(
            "p_same_day_ambiguous",
            dod="2020-01-10",
            admissions=[
                {
                    "hadm_id": "h1",
                    "admittime": "2020-01-01 00:00:00",
                    "dischtime": "2020-01-05 00:00:00",
                },
                {
                    "hadm_id": "h2",
                    "admittime": "2020-01-10 00:00:00",
                    "dischtime": "2020-01-11 00:00:00",
                },
            ],
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 08:00:00",
                    "outtime": "2020-01-05 00:00:00",
                },
                {
                    "hadm_id": "h2",
                    "icustay_id": "i2",
                    "intime": "2020-01-10 08:00:00",
                    "outtime": "2020-01-11 00:00:00",
                },
            ],
        )
        samples = self.task(patient)
        self.assertEqual([s["visit_id"] for s in samples], [])
        self.assertEqual([s["readmission"] for s in samples], [])

    def test_exact_mortality_at_window_boundary_excluded(self):
        """Exact deathtime exactly at the 30-day boundary is excluded.

        ``outtime`` is January 3 00:00 and a later hospital admission records
        ``deathtime`` February 2 00:00, exactly ``outtime + 30 days``.  The
        timestamp path excludes mortality at the inclusive upper boundary.
        """
        patient = _make_patient(
            "p_exact_boundary",
            admissions=[
                {
                    "hadm_id": "h1",
                    "admittime": "2020-01-01 00:00:00",
                    "dischtime": "2020-01-03 00:00:00",
                },
                {
                    "hadm_id": "h2",
                    "admittime": "2020-02-01 00:00:00",
                    "dischtime": "2020-02-02 00:00:00",
                    "deathtime": "2020-02-02 00:00:00",
                },
            ],
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 00:00:00",
                    "outtime": "2020-01-03 00:00:00",
                },
            ],
        )
        patient_event = patient.get_events(event_type="patients")[0]
        admission_events = patient.get_events(event_type="admissions")
        self.assertIsNone(patient_event.dod)
        self.assertIsNone(getattr(admission_events[0], "deathtime", None))
        self.assertEqual(admission_events[1].deathtime, "2020-02-02 00:00:00")

        samples = self.task(patient)
        self.assertEqual([s["visit_id"] for s in samples], [])
        self.assertEqual([s["readmission"] for s in samples], [])

    def test_exact_mortality_after_window_retains_negative_sample(self):
        """Exact deathtime strictly after the 30-day boundary yields label 0.

        ``outtime`` is January 3 00:00 and a later hospital admission records
        ``deathtime`` February 2 00:00:01, one second beyond the boundary.
        With no readmission, the index stay is retained with label 0.
        """
        patient = _make_patient(
            "p_exact_after_boundary",
            admissions=[
                {
                    "hadm_id": "h1",
                    "admittime": "2020-01-01 00:00:00",
                    "dischtime": "2020-01-03 00:00:00",
                },
                {
                    "hadm_id": "h2",
                    "admittime": "2020-02-01 00:00:00",
                    "dischtime": "2020-02-02 00:00:01",
                    "deathtime": "2020-02-02 00:00:01",
                },
            ],
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 00:00:00",
                    "outtime": "2020-01-03 00:00:00",
                },
            ],
        )
        patient_event = patient.get_events(event_type="patients")[0]
        admission_events = patient.get_events(event_type="admissions")
        self.assertIsNone(patient_event.dod)
        self.assertIsNone(getattr(admission_events[0], "deathtime", None))
        self.assertEqual(admission_events[1].deathtime, "2020-02-02 00:00:01")

        samples = self.task(patient)
        self.assertEqual([s["visit_id"] for s in samples], ["i1"])
        self.assertEqual([s["readmission"] for s in samples], [0])

    def test_exact_timestamp_priority_allows_same_day_earlier_readmission(self):
        """Exact deathtime permits a same-day readmission that precedes death.

        Both mortality fields are present: date-only DOD January 5 and an
        exact deathtime of January 5 15:00 from a later hospital admission.
        The index stay discharges January 5 00:00 and the readmission runs
        January 5 06:00-10:00, before the death timestamp.  Timestamp priority
        must retain the index stay with label 1; the date-only policy alone
        would have excluded it.
        """
        patient = _make_patient(
            "p_exact_priority",
            dod="2020-01-05",
            admissions=[
                {
                    "hadm_id": "h1",
                    "admittime": "2020-01-01 00:00:00",
                    "dischtime": "2020-01-05 00:00:00",
                },
                {
                    "hadm_id": "h2",
                    "admittime": "2020-01-05 06:00:00",
                    "dischtime": "2020-01-05 10:00:00",
                },
                {
                    "hadm_id": "h3",
                    "admittime": "2020-01-05 10:30:00",
                    "dischtime": "2020-01-05 15:00:00",
                    "deathtime": "2020-01-05 15:00:00",
                },
            ],
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-03 08:00:00",
                    "outtime": "2020-01-05 00:00:00",
                },
                {
                    "hadm_id": "h2",
                    "icustay_id": "i2",
                    "intime": "2020-01-05 06:00:00",
                    "outtime": "2020-01-05 10:00:00",
                },
            ],
        )
        patient_event = patient.get_events(event_type="patients")[0]
        admission_events = patient.get_events(event_type="admissions")
        self.assertEqual(patient_event.dod, "2020-01-05")
        self.assertIsNone(getattr(admission_events[0], "deathtime", None))
        self.assertIsNone(getattr(admission_events[1], "deathtime", None))
        self.assertEqual(admission_events[2].deathtime, "2020-01-05 15:00:00")

        samples = self.task(patient)
        self.assertEqual([s["visit_id"] for s in samples], ["i1"])
        self.assertEqual([s["readmission"] for s in samples], [1])

    def test_hospital_expire_flag_at_icu_discharge_excludes_stay(self):
        """Admission hospital_expire_flag at ICU discharge excludes the stay.

        The expired admission discharges at the same timestamp as the ICU
        stay, so the existing flag-based exclusion applies even without any
        DOD or deathtime.  A control admission without the flag retains the
        same stay with label 0.
        """
        expired = _make_patient(
            "p_expire_flag",
            admissions=[
                {
                    "hadm_id": "h1",
                    "admittime": "2020-01-01 00:00:00",
                    "dischtime": "2020-01-05 12:00:00",
                    "hospital_expire_flag": "1",
                }
            ],
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 08:00:00",
                    "outtime": "2020-01-05 12:00:00",
                }
            ],
        )
        survived = _make_patient(
            "p_no_expire_flag",
            admissions=[
                {
                    "hadm_id": "h1",
                    "admittime": "2020-01-01 00:00:00",
                    "dischtime": "2020-01-05 12:00:00",
                    "hospital_expire_flag": "0",
                }
            ],
            icustays=[
                {
                    "hadm_id": "h1",
                    "icustay_id": "i1",
                    "intime": "2020-01-01 08:00:00",
                    "outtime": "2020-01-05 12:00:00",
                }
            ],
        )

        expired_samples = self.task(expired)
        survived_samples = self.task(survived)

        self.assertEqual([s["visit_id"] for s in expired_samples], [])
        self.assertEqual([s["readmission"] for s in expired_samples], [])
        self.assertEqual([s["visit_id"] for s in survived_samples], ["i1"])
        self.assertEqual([s["readmission"] for s in survived_samples], [0])


if __name__ == "__main__":
    unittest.main()
