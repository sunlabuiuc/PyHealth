"""Tests for the OC-Distill MIMIC-III tasks, on synthetic patients.

Patients are built in memory (no MIMIC files), so every test runs in
milliseconds.

Paper: *OC-Distill: Ontology-aware Contrastive Learning with Cross-Modal
Distillation for ICU Risk Prediction* (Liang et al., MLHC 2026),
https://arxiv.org/abs/2604.16878

Contributor: Jinyang Jin (NetID: jj39)
"""

import unittest
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from pyhealth.data import Patient
from pyhealth.tasks import OCDistillLengthOfStayMIMIC3, OCDistillMortalityMIMIC3
from pyhealth.tasks.oc_distill_mimic3 import (
    VITALS,
    clean_note_text,
    los_to_bin,
)

T0 = datetime(2150, 1, 1, 8, 0, 0)
FMT = "%Y-%m-%d %H:%M:%S"
HR, TEMP, WEIGHT, FIO2, GLUCOSE, PH = 3, 9, 10, 1, 2, 11
N_VITALS = len(VITALS)


def _event(event_type, timestamp, **attrs):
    row = {"event_type": event_type, "timestamp": timestamp}
    for key, value in attrs.items():
        row[f"{event_type}/{key}"] = None if value is None else str(value)
    return row


def _chart(hours, itemid, value, hadm_id=1, stay_id=10, intime=T0, uom=None):
    return _event(
        "chartevents",
        intime + timedelta(hours=hours),
        hadm_id=hadm_id,
        icustay_id=stay_id,
        itemid=itemid,
        value=value,
        valuenum=value,
        valueuom=uom,
    )


def _lab(hours, itemid, value, hadm_id=1, label="Glucose", flag=None):
    return _event(
        "labevents",
        T0 + timedelta(hours=hours),
        hadm_id=hadm_id,
        itemid=itemid,
        label=label,
        fluid="Blood",
        category="Chemistry",
        value=value,
        valuenum=value,
        valueuom=None,
        flag=flag,
    )


def _note(hours, text, hadm_id=1):
    return _event(
        "noteevents",
        T0 + timedelta(hours=hours),
        row_id=1,
        hadm_id=hadm_id,
        text=text,
        category="Nursing",
        description="",
        storetime=None,
    )


def _patient(
    stays=((10, 1, T0, 60, "MICU", "MICU"),),
    admissions=((1, 0, "SEPSIS"),),
    age_years=60,
    extra=(),
    codes=(("1", "4280"), ("1", "5849")),
    vitals=True,
):
    """Builds a patient.

    ``stays`` are (stay_id, hadm_id, intime, hours, first_unit, last_unit);
    ``admissions`` are (hadm_id, hospital_expire_flag, admission diagnosis).
    Each stay gets one heart rate per hour unless ``vitals`` is False.
    """
    rows = [
        _event(
            "patients",
            None,
            gender="F",
            dob=(T0 - timedelta(days=365.25 * age_years)).strftime(FMT),
            dod=None,
            dod_hosp=None,
            dod_ssn=None,
            expire_flag=0,
        )
    ]
    for hadm_id, expire, diagnosis in admissions:
        rows.append(
            _event(
                "admissions",
                T0 - timedelta(hours=5),
                hadm_id=hadm_id,
                admission_type="EMERGENCY",
                admission_location="EMERGENCY ROOM",
                diagnosis=diagnosis,
                dischtime=(T0 + timedelta(days=30)).strftime(FMT),
                hospital_expire_flag=expire,
                deathtime=None,
            )
        )
    for stay_id, hadm_id, intime, hours, first_unit, last_unit in stays:
        rows.append(
            _event(
                "icustays",
                intime,
                hadm_id=hadm_id,
                icustay_id=stay_id,
                first_careunit=first_unit,
                last_careunit=last_unit,
                dbsource="carevue",
                outtime=(intime + timedelta(hours=hours)).strftime(FMT),
            )
        )
        if vitals:
            rows.extend(
                _chart(h + 0.5, 211, 80 + h, hadm_id, stay_id, intime)
                for h in range(min(int(hours), 48))
            )
    for hadm_id, code in codes:
        rows.append(
            _event(
                "diagnoses_icd",
                T0 + timedelta(days=30),
                hadm_id=hadm_id,
                icd9_code=code,
                seq_num=1,
            )
        )
    rows.extend(extra)
    df = pl.DataFrame(rows, infer_schema_length=None)
    for table in ("chartevents", "labevents", "noteevents", "prescriptions"):
        if not any(c.startswith(f"{table}/") for c in df.columns):
            df = df.with_columns(pl.lit(None, pl.String).alias(f"{table}/hadm_id"))
    return Patient(patient_id="p1", data_source=df)


class TestHelpers(unittest.TestCase):
    def test_los_bins_match_benchmark(self):
        self.assertEqual(
            [los_to_bin(d) for d in (0, 0.99, 1, 6.5, 7.99, 8, 13.9, 14, 100)],
            [0, 0, 1, 6, 7, 8, 8, 9, 9],
        )

    def test_clean_note_text(self):
        text = "Pt [**Known lastname 123**] is STABLE.\n--- Seen at 10:30 pm   ok"
        self.assertEqual(clean_note_text(text), "pt is stable. seen at ok")

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            OCDistillMortalityMIMIC3(observation_hours=0)
        with self.assertRaises(ValueError):
            OCDistillMortalityMIMIC3(note_source="llm")

    def test_schemas(self):
        task = OCDistillMortalityMIMIC3()
        self.assertEqual(
            task.input_schema,
            {"vitals": "tensor", "notes": "text", "icd_codes": "sequence"},
        )
        self.assertEqual(task.output_schema, {"mortality": "binary"})
        self.assertEqual(
            OCDistillLengthOfStayMIMIC3().output_schema, {"los": "multiclass"}
        )


class TestVitals(unittest.TestCase):
    def setUp(self):
        self.task = OCDistillMortalityMIMIC3()

    def _vitals(self, extra, **kwargs):
        samples = self.task(_patient(extra=extra, **kwargs))
        self.assertEqual(len(samples), 1)
        return np.asarray(samples[0]["vitals"])

    def test_shape_and_masks(self):
        vitals = self._vitals([])
        self.assertEqual(vitals.shape, (48, 2 * N_VITALS))
        np.testing.assert_array_equal(vitals[:, HR], 80 + np.arange(48))
        np.testing.assert_array_equal(vitals[:, N_VITALS + HR], np.ones(48))
        # Unmeasured variables hold their normal value and a zero mask.
        np.testing.assert_array_equal(vitals[:, TEMP], np.full(48, 36.6, np.float32))
        self.assertEqual(vitals[:, N_VITALS:].sum(), 48)

    def test_forward_fill_and_last_value_per_hour(self):
        extra = [
            _chart(5.1, 220045, 50.0, uom="bpm"),  # same hour as 85: last wins
            _chart(5.9, 676, 37.0),  # temperature at hour 5 only
        ]
        vitals = self._vitals(extra)
        self.assertEqual(vitals[5, HR], 85.0)
        np.testing.assert_allclose(vitals[:5, TEMP], 36.6, rtol=1e-6)
        np.testing.assert_allclose(vitals[5:, TEMP], 37.0, rtol=1e-6)
        np.testing.assert_array_equal(vitals[:, N_VITALS + TEMP], np.eye(48)[5])

    def test_unit_conversions(self):
        extra = [
            _chart(1, 678, 98.6),  # Fahrenheit item
            _chart(2, 3581, 200.0),  # weight in pounds
            _chart(3, 3420, 50.0),  # FiO2 in percent
        ]
        vitals = self._vitals(extra)
        self.assertAlmostEqual(vitals[1, TEMP], 37.0, places=4)
        self.assertAlmostEqual(vitals[2, WEIGHT], 200 * 0.453592, places=3)
        self.assertAlmostEqual(vitals[3, FIO2], 0.5, places=6)

    def test_outliers_dropped_and_values_clipped(self):
        extra = [
            _chart(1, 3420, 0.1),  # FiO2 below outlier_low 0.2: dropped
            _chart(2, 3420, 0.205),  # between outlier and valid low: clipped
            _chart(3, 676, 60.0),  # temperature above outlier_high: dropped
        ]
        vitals = self._vitals(extra)
        self.assertEqual(vitals[1, N_VITALS + FIO2], 0.0)
        self.assertAlmostEqual(vitals[2, FIO2], 0.21, places=6)
        self.assertEqual(vitals[:, N_VITALS + TEMP].sum(), 0.0)

    def test_lab_items_and_window(self):
        extra = [
            _lab(4, 50931, 140.0),  # glucose from labevents
            _lab(7, 50820, 7.3, label="pH"),
            _lab(-2, 50931, 300.0),  # before ICU admission: ignored
            _lab(49, 50931, 300.0),  # after the window: ignored
            _lab(6, 50931, 999.0, hadm_id=2),  # another admission: ignored
        ]
        vitals = self._vitals(extra)
        self.assertEqual(vitals[4, GLUCOSE], 140.0)
        self.assertAlmostEqual(vitals[7, PH], 7.3, places=5)
        np.testing.assert_array_equal(vitals[:, N_VITALS + GLUCOSE], np.eye(48)[4])


class TestCohort(unittest.TestCase):
    def test_short_stay_child_and_missing_vitals_excluded(self):
        task = OCDistillMortalityMIMIC3()
        self.assertEqual(task(_patient(stays=((10, 1, T0, 47, "MICU", "MICU"),))), [])
        self.assertEqual(task(_patient(age_years=16)), [])
        self.assertEqual(task(_patient(vitals=False)), [])

    def test_shifted_age_kept(self):
        samples = OCDistillMortalityMIMIC3()(_patient(age_years=300))
        self.assertEqual(len(samples), 1)

    def test_observation_hours(self):
        patient = _patient(stays=((10, 1, T0, 80, "MICU", "MICU"),))
        task = OCDistillMortalityMIMIC3(observation_hours=72)
        self.assertEqual(task(patient)[0]["vitals"].__len__(), 72)
        self.assertEqual(OCDistillMortalityMIMIC3(observation_hours=96)(patient), [])

    def test_single_stay_rules(self):
        two_stays = _patient(
            stays=(
                (10, 1, T0, 60, "MICU", "MICU"),
                (11, 1, T0 + timedelta(days=5), 60, "SICU", "SICU"),
            )
        )
        transfer = _patient(stays=((10, 1, T0, 60, "MICU", "SICU"),))
        strict = OCDistillMortalityMIMIC3()
        relaxed = OCDistillMortalityMIMIC3(single_stay_only=False)
        self.assertEqual(strict(two_stays), [])
        self.assertEqual(strict(transfer), [])
        self.assertEqual([s["stay_id"] for s in relaxed(two_stays)], ["10", "11"])
        self.assertEqual(len(relaxed(transfer)), 1)


class TestLabelsTextAndCodes(unittest.TestCase):
    def test_mortality_label(self):
        task = OCDistillMortalityMIMIC3()
        self.assertEqual(task(_patient())[0]["mortality"], 0)
        died = _patient(admissions=((1, 1, "SEPSIS"),))
        self.assertEqual(task(died)[0]["mortality"], 1)

    def test_length_of_stay_label(self):
        task = OCDistillLengthOfStayMIMIC3()
        for hours, label in ((48, 0), (60, 0), (80, 1), (48 + 24 * 10, 8)):
            patient = _patient(stays=((10, 1, T0, hours, "MICU", "MICU"),))
            self.assertEqual(task(patient)[0]["los"], label)

    def test_sample_keys_and_codes(self):
        sample = OCDistillMortalityMIMIC3()(_patient())[0]
        self.assertEqual(
            set(sample),
            {
                "patient_id",
                "visit_id",
                "stay_id",
                "vitals",
                "notes",
                "icd_codes",
                "mortality",
            },
        )
        self.assertEqual(sample["icd_codes"], ["4280", "5849"])
        self.assertEqual((sample["visit_id"], sample["stay_id"]), ("1", "10"))

    def test_real_notes_in_window(self):
        extra = [
            _note(2, "First NOTE [**Hospital 1**]."),
            _note(10, "Second note."),
            _note(60, "After the window."),
        ]
        sample = OCDistillMortalityMIMIC3()(_patient(extra=extra))[0]
        self.assertEqual(sample["notes"], "first note . second note.")

    def test_note_sources(self):
        notes_only = OCDistillMortalityMIMIC3(note_source="notes")
        self.assertEqual(notes_only(_patient()), [])
        with_note = _patient(extra=[_note(1, "Real note.")])
        self.assertEqual(notes_only(with_note)[0]["notes"], "real note.")
        pseudo = OCDistillMortalityMIMIC3(note_source="pseudo")(with_note)
        self.assertIn("admission diagnosis: sepsis", pseudo[0]["notes"])

    def test_pseudo_note_content(self):
        extra = [
            _event(
                "prescriptions", T0 + timedelta(hours=3), hadm_id=1, drug="Vancomycin"
            ),
            _event(
                "prescriptions", T0 + timedelta(hours=70), hadm_id=1, drug="Late Drug"
            ),
            _lab(5, 50813, 4.0, label="Lactate", flag="abnormal"),
            _lab(6, 50912, 1.0, label="Creatinine", flag=None),
        ]
        note = OCDistillMortalityMIMIC3()(_patient(extra=extra))[0]["notes"]
        self.assertTrue(note.startswith("60 year old female admitted as emergency"))
        self.assertIn("to the micu", note)
        self.assertIn("medications started: vancomycin.", note)
        self.assertIn("abnormal labs: lactate.", note)
        self.assertNotIn("late drug", note)
        self.assertNotIn("creatinine", note)
        self.assertNotIn("4280", note)  # no discharge diagnoses


class TestPreFilter(unittest.TestCase):
    def test_missing_tables_raise(self):
        df = pl.LazyFrame({"event_type": ["icustays"], "icustays/hadm_id": ["1"]})
        with self.assertRaises(ValueError):
            OCDistillMortalityMIMIC3().pre_filter(df)

    def test_irrelevant_chart_items_dropped(self):
        df = pl.LazyFrame(
            {
                "event_type": [
                    "chartevents",
                    "chartevents",
                    "labevents",
                    "diagnoses_icd",
                    "noteevents",
                ],
                "chartevents/itemid": ["211", "999999", None, None, None],
                "labevents/itemid": [None, None, "50000", None, None],
                "diagnoses_icd/icd9_code": [None, None, None, "4280", None],
                "noteevents/text": [None, None, None, None, "x"],
            }
        )
        kept = OCDistillMortalityMIMIC3().pre_filter(df).collect()
        self.assertEqual(kept.height, 4)
        self.assertNotIn("999999", kept["chartevents/itemid"].to_list())


if __name__ == "__main__":
    unittest.main()
