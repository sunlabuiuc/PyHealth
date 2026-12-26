import unittest
from datetime import datetime, timedelta
from typing import cast

import numpy as np
import polars as pl
import torch

from pyhealth.data import Patient
from pyhealth.data.records import Code, ColumnSpec, Numeric, SeriesNode, StructNode
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import RNN_V2, LevelEmbedding
from pyhealth.processors import (
    LabelProcessor,
    TensorProcessor,
    TimeseriesProcessor,
)
from pyhealth.tasks import (
    YAIBAKIMIMIC3,
    YAIBKidneyFunctionMIMIC3,
    YAIBLengthOfStayMIMIC3,
    YAIBMortalityMIMIC3,
    YAIBSepsisMIMIC3,
)
from pyhealth.views import JaggedView, TaskView

T0 = datetime(2150, 1, 1, 8, 0, 0)
FEATURES = YAIBMortalityMIMIC3.DYNAMIC_FEATURES
HR = FEATURES.index("hr")
TEMP = FEATURES.index("temp")
URINE = FEATURES.index("urine")
CREA = FEATURES.index("crea")
O2SAT = FEATURES.index("o2sat")


def _labels(records):
    """The label values of a ``timeseries_*`` label series."""
    return [value[0] for value in records["values"]]


def _dynamic_values(sample):
    """Lossless dynamic matrix of a YAIB sample: SeriesNode[Numeric] rows."""
    return np.stack([row.data for row in sample["dynamic"].data])


def _dynamic_time(sample):
    return sample["dynamic"].time.tolist()


AGE_SPEC = ColumnSpec(("age [years]",))
HEIGHT_SPEC = ColumnSpec(("height [cm]",))
WEIGHT_SPEC = ColumnSpec(("weight [kg]",))


def _static_numeric(sample, name):
    return float(sample["static"].data[name].data)



def _event(event_type, timestamp, **attrs):
    row = {"event_type": event_type, "timestamp": timestamp}
    for key, value in attrs.items():
        row[f"{event_type}/{key}"] = None if value is None else str(value)
    return row


def _fmt(time):
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _patient(*, dob=T0 - timedelta(days=60 * 365 + 10), gender="M", stays,
             admissions, extra=(), hr_itemid=211):
    """Builds a patient from (stay_id, hadm_id, intime, hours, hr_hours) stays.

    Each stay gets a heart rate measurement in each of ``hr_hours``, so it
    passes the YAIB base cohort unless a test removes measurements.
    ``admissions`` are (hadm_id, admittime, dischtime, expire, deathtime,
    last_unit) tuples; each gets an admit and a discharge transfer.
    """
    rows = [_event("patients", None, dob=_fmt(dob), gender=gender)]
    for hadm_id, admittime, dischtime, expire, deathtime, last_unit in admissions:
        rows.append(
            _event(
                "admissions",
                admittime,
                hadm_id=hadm_id,
                dischtime=_fmt(dischtime),
                deathtime=None if deathtime is None else _fmt(deathtime),
                hospital_expire_flag=expire,
            )
        )
        rows.append(
            _event("transfers", admittime, hadm_id=hadm_id, eventtype="admit",
                   curr_careunit=last_unit)
        )
        rows.append(
            _event("transfers", dischtime, hadm_id=hadm_id, eventtype="discharge",
                   curr_careunit=None)
        )
    for stay_id, hadm_id, intime, hours, hr_hours in stays:
        outtime = intime + timedelta(hours=hours)
        rows.append(
            _event("icustays", intime, icustay_id=stay_id, hadm_id=hadm_id,
                   first_careunit="MICU", outtime=_fmt(outtime))
        )
        for hour in hr_hours:
            rows.append(
                _event("chartevents", intime + timedelta(hours=hour, minutes=5),
                       icustay_id=stay_id, hadm_id=hadm_id, itemid=hr_itemid,
                       value=80 + hour, valuenum=80 + hour, valueuom="BPM")
            )
    rows.extend(extra)
    df = pl.from_dicts(rows, infer_schema_length=None)
    df = df.with_columns(
        pl.lit("p1").alias("patient_id"),
        pl.col("timestamp").cast(pl.Datetime("ms")),
        *(pl.col(c).cast(pl.String) for c in df.columns if "/" in c),
    )
    return Patient(patient_id="p1", data_source=df)


def _admission(hadm_id=1, hours=60, expire=0, deathtime=None, last_unit="MICU"):
    return (hadm_id, T0 - timedelta(hours=10), T0 + timedelta(hours=hours), expire,
            deathtime, last_unit)


def _chart(time, itemid, value, unit=None, stay_id=10, text=None):
    return _event("chartevents", time, icustay_id=stay_id, hadm_id=1, itemid=itemid,
                  value=text if text is not None else value, valuenum=value,
                  valueuom=unit)


def _crea(time, value, hadm_id=1):
    return _event("labevents", time, hadm_id=hadm_id, itemid=50912,
                  valuenum=value, valueuom="mg/dL")


class TestYAIBMortalityMIMIC3(unittest.TestCase):
    def setUp(self):
        self.task = YAIBMortalityMIMIC3()

    def test_carevue_and_metavision_features(self):
        intime = T0
        extra = [
            # Fahrenheit temperature (CareVue), converted to Celsius.
            _chart(intime + timedelta(hours=3, minutes=1), 678, 98.6, "Deg. F"),
            # Height in inches (CareVue), converted to cm.
            _chart(intime + timedelta(hours=1), 920, 70, "Inch"),
            _chart(intime + timedelta(hours=1), 762, 80, "kg"),
            # CareVue and MetaVision urine, summed within an hour.
            _event("outputevents", intime + timedelta(hours=4, minutes=10),
                   icustay_id=10, hadm_id=1, itemid=40055, value=100,
                   valueuom="ml"),
            _event("outputevents", intime + timedelta(hours=4, minutes=50),
                   icustay_id=10, hadm_id=1, itemid=226559, value=50,
                   valueuom="mL"),
            # Lab events carry only the admission ID; median within an hour.
            _crea(intime + timedelta(hours=5), 1.0),
            _crea(intime + timedelta(hours=5, minutes=20), 2.0),
        ]
        patient = _patient(
            stays=[(10, 1, intime, 48, range(48))],
            admissions=[_admission()],
            extra=extra,
        )
        samples = self.task(patient)
        self.assertEqual(len(samples), 1)
        sample = samples[0]
        self.assertEqual(sample["stay_id"], 10)
        self.assertEqual(sample["mortality"], 0)

        values = _dynamic_values(sample)
        self.assertEqual(values.shape, (25, len(FEATURES)))
        np.testing.assert_allclose(values[:, HR], 80 + np.arange(25))
        self.assertAlmostEqual(values[3, TEMP], 37.0)
        self.assertEqual(values[4, URINE], 150)
        self.assertEqual(values[5, CREA], 1.5)

        self.assertIsInstance(sample["dynamic"], SeriesNode)
        self.assertTrue(all(isinstance(r, Numeric) for r in sample["dynamic"].data))
        self.assertTrue(all(r.spec == self.task.DYNAMIC_SPEC for r in sample["dynamic"].data))
        self.assertEqual(sample["dynamic"].axis, "icu_admission [hours]")
        self.assertIsInstance(sample["static"], StructNode)
        self.assertAlmostEqual(_static_numeric(sample, "age"), (60 * 365 + 10) / 365)
        self.assertEqual(_static_numeric(sample, "weight"), 80.0)
        self.assertAlmostEqual(_static_numeric(sample, "height"), 177.8)
        sex = sample["static"].data["sex"]
        self.assertIsInstance(sex, Code)
        self.assertEqual((sex.code, sex.namespace), ("male", "yaib_sex"))

    def test_metavision_heart_rate(self):
        patient = _patient(
            stays=[(10, 1, T0, 48, range(48))],
            admissions=[_admission()],
            hr_itemid=220045,
        )
        values = _dynamic_values(self.task(patient)[0])
        np.testing.assert_allclose(values[:, HR], 80 + np.arange(25))

    def test_age_from_date_of_birth(self):
        # Shifted date of birth of a patient older than 89: capped at 90.
        old = _patient(
            dob=T0 - timedelta(days=300 * 365),
            stays=[(10, 1, T0, 48, range(48))],
            admissions=[_admission()],
        )
        self.assertEqual(_static_numeric(self.task(old)[0], "age"), 90.0)
        # Age is taken at each ICU admission.
        minor = _patient(
            dob=T0 - timedelta(days=17 * 365 + 360),
            stays=[(10, 1, T0, 48, range(48)),
                   (11, 1, T0 + timedelta(days=20), 48, range(48))],
            admissions=[_admission(hours=24 * 23)],
        )
        self.assertEqual([s["stay_id"] for s in self.task(minor)], [11])

    def test_icu_death_label(self):
        death = T0 + timedelta(hours=40)
        patient = _patient(
            stays=[(10, 1, T0, 48, range(48))],
            admissions=[_admission(expire=1, deathtime=death)],
        )
        self.assertEqual([s["mortality"] for s in self.task(patient)], [1])

    def test_hospital_death_on_a_general_ward_is_negative(self):
        # General wards have no care unit in MIMIC-III.
        death = T0 + timedelta(hours=58)
        patient = _patient(
            stays=[(10, 1, T0, 48, range(48))],
            admissions=[_admission(expire=1, deathtime=death, last_unit=None)],
        )
        self.assertEqual([s["mortality"] for s in self.task(patient)], [0])

    def test_hospital_death_without_discharge_transfer_is_positive(self):
        death = T0 + timedelta(hours=40)
        patient = _patient(
            stays=[(10, 1, T0, 48, range(48))],
            admissions=[_admission(expire=1, deathtime=death, last_unit=None)],
        )
        without_discharge = patient.data_source.filter(
            pl.col("transfers/eventtype").ne("discharge").fill_null(True)
        )
        patient = Patient(patient_id="p1", data_source=without_discharge)
        self.assertEqual([s["mortality"] for s in self.task(patient)], [1])

    def test_last_ward_is_found_per_icu_stay(self):
        # As YAIB: transfers are mapped onto ICU stays first. The death is
        # attributed to the second stay, whose last ward before discharge is
        # an ICU; the general ward between the stays does not count.
        second = T0 + timedelta(hours=60)
        death = second + timedelta(hours=40)
        extra = [
            _event("transfers", T0 + timedelta(hours=50), hadm_id=1,
                   eventtype="transfer", curr_careunit=None),
            _event("transfers", second, hadm_id=1, eventtype="transfer",
                   curr_careunit="MICU"),
        ]
        patient = _patient(
            stays=[(10, 1, T0, 48, range(48)), (11, 1, second, 48, range(48))],
            admissions=[_admission(hours=120, expire=1, deathtime=death)],
            extra=extra,
        )
        labels = {s["stay_id"]: s["mortality"] for s in self.task(patient)}
        self.assertEqual(labels, {10: 0, 11: 1})

    def test_death_within_30_hours_is_excluded(self):
        death = T0 + timedelta(hours=29)
        patient = _patient(
            stays=[(10, 1, T0, 48, range(48))],
            admissions=[_admission(expire=1, deathtime=death)],
        )
        self.assertEqual(self.task(patient), [])

    def test_measurement_gap_is_excluded(self):
        hours = [h for h in range(48) if not 10 <= h <= 22]  # 13 empty bins
        patient = _patient(
            stays=[(10, 1, T0, 48, hours)],
            admissions=[_admission()],
        )
        self.assertEqual(self.task(patient), [])

    def test_o2sat_includes_arterial_saturation(self):
        extra = [
            _chart(T0 + timedelta(hours=1, minutes=10), 834, 90, "%"),
            _chart(T0 + timedelta(hours=2, minutes=10), 220227, 92, "%"),
            _event("labevents", T0 + timedelta(hours=3, minutes=10),
                   hadm_id=1, itemid=50817, valuenum=94, valueuom="%"),
            _chart(T0 + timedelta(hours=4, minutes=10), 646, 96, "%"),
        ]
        patient = _patient(
            stays=[(10, 1, T0, 48, range(48))],
            admissions=[_admission()],
            extra=extra,
        )
        o2sat = _dynamic_values(self.task(patient)[0])[:, O2SAT]
        self.assertEqual(o2sat[1:5].tolist(), [90, 92, 94, 96])

    def test_pre_filter_requires_transfers(self):
        columns = {
            "patient_id": ["p1"],
            "event_type": ["icustays"],
            "timestamp": [T0],
            "labevents/itemid": ["50912"],
            "chartevents/itemid": ["211"],
            "outputevents/itemid": ["40055"],
        }
        with self.assertRaisesRegex(ValueError, "transfers"):
            self.task.pre_filter(pl.LazyFrame(columns))
        columns["transfers/curr_careunit"] = [None]
        self.task.pre_filter(pl.LazyFrame(columns)).collect()


class TestYAIBKidneyFunctionMIMIC3(unittest.TestCase):
    def test_label_is_median_creatinine_of_day_two(self):
        extra = [
            _crea(T0 + timedelta(hours=10), 9.0),  # observation window
            _crea(T0 + timedelta(hours=30), 1.0),
            _crea(T0 + timedelta(hours=30, minutes=30), 3.0),  # bin 30 -> 2.0
            _crea(T0 + timedelta(hours=40), 4.0),
            _crea(T0 + timedelta(hours=48, minutes=30), 5.0),
        ]
        patient = _patient(
            stays=[(10, 1, T0, 60, range(60))],
            admissions=[_admission(hours=70)],
            extra=extra,
        )
        samples = YAIBKidneyFunctionMIMIC3()(patient)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["creatinine"], 4.0)
        self.assertEqual(_dynamic_values(samples[0]).shape[0], 25)


class TestYAIBLengthOfStayMIMIC3(unittest.TestCase):
    def test_remaining_hours_at_every_hour(self):
        patient = _patient(
            stays=[(10, 1, T0, 20.5, range(20))], admissions=[_admission()]
        )
        sample = YAIBLengthOfStayMIMIC3()(patient)[0]
        self.assertEqual(sample["los"]["time"], _dynamic_time(sample))
        self.assertEqual(_labels(sample["los"]), [float(20 - h) for h in range(21)])


class TestYAIBAKIMIMIC3(unittest.TestCase):
    def _run(self, extra, hours=60):
        patient = _patient(
            stays=[(10, 1, T0, hours, range(int(hours)))],
            admissions=[_admission(hours=hours + 10)],
            extra=extra,
        )
        return YAIBAKIMIMIC3()(patient)

    def test_creatinine_rise_labels_six_hours_around_onset(self):
        samples = self._run([
            _crea(T0 + timedelta(hours=2), 1.0),
            _crea(T0 + timedelta(hours=20), 1.3),
        ])
        aki = samples[0]["aki"]
        self.assertEqual(len(aki["time"]), 27)
        self.assertEqual(_labels(aki), [0.0] * 14 + [1.0] * 13)

    def test_carevue_urine_and_weight(self):
        # 20 mL every hour, below 0.5 mL/kg/h only for a weight above 120 kg.
        urine = [
            _event("outputevents", T0 + timedelta(hours=h, minutes=30),
                   icustay_id=10, hadm_id=1, itemid=40055, value=20,
                   valueuom="ml")
            for h in range(40)
        ]
        heavy = _chart(T0 + timedelta(hours=1), 762, 130, "kg")
        light = _chart(T0 + timedelta(hours=1), 4183, 100, "kg")
        self.assertGreater(sum(_labels(self._run(urine + [heavy])[0]["aki"])), 0)
        self.assertEqual(sum(_labels(self._run(urine + [light])[0]["aki"])), 0)

    def test_stay_without_aki_is_negative_for_seven_days(self):
        samples = self._run([_crea(T0 + timedelta(hours=2), 1.0)], hours=200)
        aki = samples[0]["aki"]
        self.assertEqual(len(aki["time"]), 169)
        self.assertEqual(sum(_labels(aki)), 0)

    def test_onset_within_six_hours_is_excluded(self):
        # Onset at hour 3: a rise of 0.5 within 48 hours.
        within = [
            _crea(T0 - timedelta(hours=10), 1.0),
            _crea(T0 + timedelta(hours=3), 1.5),
        ]
        self.assertEqual(self._run(within), [])
        # Onset 5 hours before ICU admission.
        before = [
            _crea(T0 - timedelta(hours=20), 1.0),
            _crea(T0 - timedelta(hours=5), 1.5),
        ]
        self.assertEqual(self._run(before), [])
        # The same rise at hour 6 is kept.
        at_six = [
            _crea(T0 - timedelta(hours=10), 1.0),
            _crea(T0 + timedelta(hours=6), 1.5),
        ]
        self.assertEqual(len(self._run(at_six)), 1)

    def test_high_baseline_creatinine_is_excluded(self):
        # The baseline is the running minimum up to the first ICU creatinine.
        high = [
            _crea(T0 - timedelta(hours=5), 4.5),
            _crea(T0 + timedelta(hours=2), 4.6),
        ]
        self.assertEqual(self._run(high), [])
        at_limit = [
            _crea(T0 - timedelta(hours=5), 4.0),
            _crea(T0 + timedelta(hours=2), 4.1),
        ]
        self.assertEqual(len(self._run(at_limit)), 1)

    def test_kdigo_creatinine_stages(self):
        for hours, crea, expected in (
            ([0, 10], [1.0, 1.3], 1),  # a rise of 0.3 within 48 hours
            ([0, 100], [1.0, 1.5], 1),  # 1.5 times the 7-day minimum
            ([0, 100], [1.0, 1.4], 0),
            ([0, 100], [1.0, 2.0], 2),  # 2 times
            ([0, 100], [1.0, 3.0], 3),  # 3 times
            ([0, 10], [3.7, 4.1], 3),  # at least 4 with a rise of 0.3
            ([0, 100], [3.9, 4.0], 0),  # at least 4 without a rise
            ([0, 200], [1.0, 3.0], 0),  # minimum older than 7 days
        ):
            with self.subTest(hours=hours, crea=crea):
                stage = YAIBAKIMIMIC3._kdigo_crea(
                    np.array(hours, dtype=float), np.array(crea)
                )
                self.assertEqual(stage.tolist(), [0, expected])

    def test_kdigo_urine_stages(self):
        # One urine bin every hour: each rate is the bin divided by 2 (hours
        # since the previous bin plus one), the first bin by 1. Window sums
        # of rates, divided by the 10 kg weight, from hour 6 on: 6 hours give
        # 0.3 * u, 12 hours 0.6 * u and 24 hours 1.2 * u.
        hours = np.arange(31, dtype=float)
        for urine, stage_6, stage_12, stage_24 in (
            (1.7, 0, 0, 0),  # 6 hours: 0.51
            (1.5, 1, 1, 1),  # 6 hours: 0.45
            (0.8, 1, 2, 2),  # 12 hours: 0.48
            (0.2, 1, 2, 3),  # 24 hours: 0.24
            (0.0, 1, 3, 3),  # 12 hours: 0
        ):
            with self.subTest(urine=urine):
                kept, stage = YAIBAKIMIMIC3._kdigo_urine(
                    hours, np.full(len(hours), urine), 10.0
                )
                self.assertEqual(kept.tolist(), hours.tolist())
                # No stage before as many hours have passed.
                expected = [0] * 6 + [stage_6] * 6 + [stage_12] * 12 + [stage_24] * 7
                self.assertEqual(stage.tolist(), expected)
        # Without any weight, the sums are not divided.
        _, stage = YAIBAKIMIMIC3._kdigo_urine(hours, np.full(len(hours), 0.8), np.nan)
        self.assertEqual(stage.tolist(), [0] * len(hours))
        # Rates outside ricu's 0..2000 bounds are dropped.
        kept, _ = YAIBAKIMIMIC3._kdigo_urine(
            np.array([0.0, 1.0]), np.array([10.0, 5000.0]), 10.0
        )
        self.assertEqual(kept.tolist(), [0.0])


def _antibiotic(start, hours=1, stay_id=10):
    return _event("inputevents_mv", start, icustay_id=stay_id, hadm_id=1,
                  itemid=225798, endtime=_fmt(start + timedelta(hours=hours)),
                  rate=None, linkorderid=1)


def _culture(time):
    return _event("microbiologyevents", time.replace(hour=0, minute=0), hadm_id=1,
                  charttime=_fmt(time))


def _platelets(time, value):
    return _event("labevents", time, hadm_id=1, itemid=51265, valuenum=value,
                  valueuom="K/uL")


def _carevue_rate(time, rate, itemid=30120, link=1, stay_id=10):
    return _event("inputevents_cv", time, icustay_id=stay_id, hadm_id=1,
                  itemid=itemid, rate=rate, linkorderid=link)


def _metavision_infusion(start, minutes, rate, itemid=221906, link=1, stay_id=10):
    return _event("inputevents_mv", start, icustay_id=stay_id, hadm_id=1,
                  itemid=itemid, endtime=_fmt(start + timedelta(minutes=minutes)),
                  rate=rate, linkorderid=link)


def _extubation(time, stay_id=10):
    return _event("procedureevents_mv", time, icustay_id=stay_id, hadm_id=1,
                  itemid=227194, endtime=_fmt(time + timedelta(minutes=1)))


class TestYAIBSepsisMIMIC3(unittest.TestCase):
    def setUp(self):
        self.task = YAIBSepsisMIMIC3()

    def _sofa_patient(self, extra):
        patient = _patient(
            stays=[(10, 1, T0, 48, range(48))],
            admissions=[_admission()],
            extra=extra,
        )
        return patient, self.task._stays(patient)

    def test_sepsis_onset_labels_six_hours_around_onset(self):
        extra = [_platelets(T0 + timedelta(hours=h), 200) for h in range(0, 22, 3)]
        extra.append(_platelets(T0 + timedelta(hours=22, minutes=10), 15))
        extra += [_antibiotic(T0 + timedelta(hours=20 + 12 * k)) for k in range(7)]
        extra.append(_culture(T0 + timedelta(hours=21)))
        patient = _patient(
            stays=[(10, 1, T0, 120, range(120))],
            admissions=[_admission(hours=130)],
            extra=extra,
        )
        samples = self.task(patient)
        self.assertEqual(len(samples), 1)
        sepsis = samples[0]["sepsis"]
        self.assertEqual(len(sepsis["time"]), 29)
        self.assertEqual(_labels(sepsis), [0.0] * 16 + [1.0] * 13)

    def test_stay_without_metavision_antibiotics_is_negative(self):
        # The same course with no antibiotic infusions (as in CareVue).
        extra = [_platelets(T0 + timedelta(hours=h), 200) for h in range(0, 22, 3)]
        extra.append(_platelets(T0 + timedelta(hours=22, minutes=10), 15))
        extra.append(_culture(T0 + timedelta(hours=21)))
        patient = _patient(
            stays=[(10, 1, T0, 120, range(120))],
            admissions=[_admission(hours=130)],
            extra=extra,
        )
        self.assertEqual(sum(_labels(self.task(patient)[0]["sepsis"])), 0)

    def test_carevue_rates_last_until_the_next_rate_of_the_order(self):
        patient, stays = self._sofa_patient([
            # Order 1: rates at 5:00 and 6:30. The order runs from its first
            # to its last rate, so the last rate's hour past 6:30 is cut.
            _carevue_rate(T0 + timedelta(hours=5), 0.05, link=1),
            _carevue_rate(T0 + timedelta(hours=6, minutes=30), 0.2, link=1),
            # Order 2: a single rate, an order of no duration.
            _carevue_rate(T0 + timedelta(hours=20), 0.5, link=2),
        ])
        norepi = self.task._vasopressors(patient, stays)[10]["norepi"]
        self.assertEqual(sorted(norepi), [5, 6])
        self.assertAlmostEqual(norepi[5], 0.05)
        self.assertAlmostEqual(norepi[6], 0.2)
        hours, sofa = self.task._sofa({}, {"norepi": norepi}, set(), set())
        scores = dict(zip(hours.tolist(), sofa.tolist()))
        self.assertEqual(scores[5], 3.0)  # norepinephrine <= 0.1
        self.assertEqual(scores[6], 4.0)  # norepinephrine > 0.1

    def test_carevue_rates_last_at_most_six_hours(self):
        patient, stays = self._sofa_patient([
            _carevue_rate(T0 + timedelta(hours=2), 0.2, link=1),
            _carevue_rate(T0 + timedelta(hours=12), 0.2, link=1),
        ])
        norepi = self.task._vasopressors(patient, stays)[10]["norepi"]
        self.assertEqual(sorted(norepi), [2, 3, 4, 5, 6, 7, 12])

    def test_metavision_infusions(self):
        patient, stays = self._sofa_patient([
            _metavision_infusion(T0 + timedelta(hours=5), minutes=120, rate=0.2),
            _metavision_infusion(T0 + timedelta(hours=20), minutes=30, rate=0.5,
                                 link=2),
        ])
        norepi = self.task._vasopressors(patient, stays)[10]["norepi"]
        self.assertEqual(sorted(norepi), [5, 6, 7])

    def test_ventilation_is_inferred_from_charted_settings(self):
        patient, stays = self._sofa_patient([
            # Ventilator setting at 9:10, extubation at 11:40: hours 9 to 11.
            _chart(T0 + timedelta(hours=9, minutes=10), 223849, 1),
            _extubation(T0 + timedelta(hours=11, minutes=40)),
            # A setting without an extubation within 6 hours: 6 hours.
            _chart(T0 + timedelta(hours=20), 720, 1),
            _chart(T0 + timedelta(hours=30, minutes=5), 445, 1),
            # A setting 10 minutes before a charted extubation: dropped.
            _chart(T0 + timedelta(hours=40), 445, 1),
            _chart(T0 + timedelta(hours=40, minutes=10), 467, 1),
        ])
        ventilated = self.task._ventilated_hours(patient, stays)[10]
        self.assertEqual(ventilated, {9, 10, 11, *range(30, 37)})

    def test_ventilation_lifts_the_pafi_cap(self):
        inputs = {"po2": {10: 75.0}, "fio2": {10: 50.0}}  # PaO2/FiO2 = 150
        _, unventilated = self.task._sofa(inputs, {}, set(), set())
        _, ventilated = self.task._sofa(inputs, {}, {10}, set())
        self.assertEqual(unventilated[-1], 2.0)  # capped at 200
        self.assertEqual(ventilated[-1], 3.0)

    def test_carevue_intubation_counts_as_normal_gcs(self):
        hour = T0 + timedelta(hours=8, minutes=15)
        patient, stays = self._sofa_patient([
            _chart(hour, 184, 1.0),
            _chart(hour, 454, 1.0),
            _chart(hour, 723, 1.0, text="1.0 ET/Trach"),
        ])
        intubated = self.task._intubated_hours(patient, stays)[10]
        self.assertEqual(intubated, {8})
        inputs = self.task._sofa_inputs(patient, stays)[10]
        _, not_intubated = self.task._sofa(inputs, {}, set(), set())
        _, with_intubation = self.task._sofa(inputs, {}, set(), intubated)
        self.assertEqual(not_intubated[-1], 4.0)  # GCS 3
        self.assertEqual(with_intubation[-1], 0.0)  # GCS 15

    def test_charted_gcs_total_takes_precedence(self):
        inputs = {
            "egcs": {0: 1.0}, "vgcs": {0: 1.0}, "mgcs": {0: 1.0, 4: 1.0},
            "tgcs": {2: 12.0},
        }
        gcs = YAIBSepsisMIMIC3._gcs(inputs, intubated=set())
        self.assertEqual(gcs[0], 3.0)  # sum of the components
        self.assertEqual(gcs[2], 12.0)  # charted total
        self.assertEqual(gcs[4], 12.0)  # total carried forward over the sum


class TestYAIBProcessingMIMIC3(unittest.TestCase):
    """Lossless records -> JaggedView processors, and a model, on task samples."""

    def test_dynamic_spec_describes_the_records(self):
        self.assertEqual(
            YAIBMortalityMIMIC3.DYNAMIC_SPEC.names, tuple(YAIBMortalityMIMIC3.DYNAMIC_FEATURES)
        )
        self.assertEqual(len(YAIBMortalityMIMIC3.DYNAMIC_SPEC), len(YAIBMortalityMIMIC3.DYNAMIC_FEATURES))
        self.assertEqual(AGE_SPEC.columns, ("age [years]",))
        self.assertEqual(HEIGHT_SPEC.columns, ("height [cm]",))
        self.assertEqual(WEIGHT_SPEC.columns, ("weight [kg]",))

    def test_dynamic_matches_the_previous_timeseries_preprocessing(self):
        rng = np.random.default_rng(0)
        grids = []
        for steps in (5, 9, 3):
            values = rng.normal(loc=2.0, scale=3.0, size=(steps, 4))
            values[rng.random(values.shape) < 0.4] = np.nan
            grids.append(values)
        grids[0][:, 3] = np.nan
        spec4 = ColumnSpec(("a", "b", "c", "d"))
        def record(grid):
            return {"dynamic": SeriesNode(
                [Numeric(np.asarray(r, dtype=np.float64), spec=spec4) for r in grid],
                time=np.arange(len(grid), dtype=np.float64),
                axis="icu_admission [hours]",
            )}
        view = JaggedView()
        view.fit([record(g) for g in grids], ["dynamic"])
        def hourly(grid):
            return [T0 + timedelta(hours=h) for h in range(len(grid))], grid
        v1 = TimeseriesProcessor(normalization="zscore", missing_indicators=True)
        v1.fit([{"x": hourly(g)} for g in grids], "x")
        for grid in grids:
            values, mask, _time = view.transform(record(grid))["dynamic"]
            old = v1.process(hourly(grid))
            torch.testing.assert_close(values, old[:, :4])
            torch.testing.assert_close(mask.float(), old[:, 4:])

    def test_static_matches_the_previous_tensor_preprocessing(self):
        # Struct static: numeric slots age/height/weight standardized (sex
        # is a Code token), reproducing TensorProcessor on [age, height, weight].
        rows = [
            [60.0, 1.0, 170.0, np.nan],
            [70.0, 0.0, np.nan, 80.0],
            [50.0, 1.0, 160.0, 90.0],
            [80.0, 1.0, 180.0, np.nan],
        ]
        def record(row):
            slots = {
                "age": Numeric(np.asarray(row[0], dtype=np.float64), spec=AGE_SPEC),
                "sex": Code("male" if row[1] >= 0.5 else "female", "yaib_sex"),
                "height": Numeric(np.asarray(row[2], dtype=np.float64), spec=HEIGHT_SPEC),
            }
            if not np.isnan(row[3]):
                slots["weight"] = Numeric(np.asarray(row[3], dtype=np.float64), spec=WEIGHT_SPEC)
            else:
                # Keep the slot learnable from other rows by NaN only in fit;
                # transform still omits it here. For fit rows missing weight
                # is represented by omission plus presence in other rows.
                slots["weight"] = Numeric(np.asarray(np.nan, dtype=np.float64), spec=WEIGHT_SPEC)
            return {"static": StructNode(slots)}
        view = JaggedView()
        view.fit([record(r) for r in rows], ["static"])
        v1 = TensorProcessor(normalization="zscore", missing_indicators=True, impute_strategy="zero")
        numeric_rows = [[r[0], r[2], r[3]] for r in rows]
        v1.fit([{"x": r} for r in numeric_rows], "x")
        for row, numeric in zip(rows, numeric_rows):
            _tokens, values, mask = view.transform(record(row))["static"]
            old = v1.process(numeric)
            torch.testing.assert_close(values[0], old[:3])
            torch.testing.assert_close(mask[0].float(), old[3:])

    TASKS = (
        (YAIBMortalityMIMIC3(), "mortality"),
        (YAIBKidneyFunctionMIMIC3(), "creatinine"),
        (YAIBLengthOfStayMIMIC3(), "los"),
        (YAIBAKIMIMIC3(), "aki"),
        (YAIBSepsisMIMIC3(), "sepsis"),
    )

    @staticmethod
    def _patients():
        return [
            _patient(
                stays=[(10 + i, 1, T0, 50 + 5 * i, range(50 + 5 * i))],
                admissions=[_admission(hours=60 + 5 * i)],
                extra=[
                    _crea(T0 + timedelta(hours=30), 1.0 + i),
                    *(_chart(T0 + timedelta(hours=h, minutes=10), 676, 36.5 + i + 0.1 * h, "Deg. C") for h in range(5, 40, 3)),
                ],
            )
            for i in range(2)
        ]

    def _samples(self, task, label):
        samples = [s for patient in self._patients() for s in task(patient)]
        self.assertEqual(len(samples), 2)
        if label == "mortality":
            samples[0]["mortality"], samples[1]["mortality"] = 0, 1
        return samples

    def test_task_samples_are_processed_by_jagged_view(self):
        for task, label in self.TASKS:
            with self.subTest(task=task.task_name):
                samples = self._samples(task, label)
                dataset = create_sample_dataset(
                    samples, {}, task.output_schema, view=JaggedView(),
                    input_fields=tuple(task.input_fields),
                )
                for i, sample in enumerate(samples):
                    raw = _dynamic_values(sample)
                    values, mask, time = dataset[i]["dynamic"]
                    self.assertEqual(tuple(values.shape), raw.shape)
                    self.assertTrue(torch.isfinite(values).all())
                    self.assertEqual(mask.bool().tolist(), np.isnan(raw).tolist())
                    self.assertEqual(time.tolist(), _dynamic_time(sample))
                    self.assertTrue((values[:5, TEMP] == 0).all())
                    filled = values[5:8, TEMP]
                    self.assertTrue((filled == filled[0]).all())
                    _tokens, static, static_mask = dataset[i]["static"]
                    # Only age is present as a numeric slot; sex is a token.
                    self.assertEqual(tuple(static.shape), (1, 1))
                    self.assertTrue(torch.isfinite(static).all())
                    self.assertEqual(static_mask[0].bool().tolist(), [False])
                    self.assertNotIn("height", sample["static"].data)
                    self.assertNotIn("weight", sample["static"].data)

    def test_regression_labels_are_minmax_scaled_on_the_fitted_samples(self):
        def kidney(stay_id, creatinine):
            return _patient(
                stays=[(stay_id, 1, T0, 60, range(60))],
                admissions=[_admission(hours=70)],
                extra=[_crea(T0 + timedelta(hours=30), creatinine)],
            )
        def los(stay_id, hours):
            return _patient(
                stays=[(stay_id, 1, T0, hours, range(int(hours)))],
                admissions=[_admission(hours=hours + 10)],
            )
        for task, label, train, held_out, original in (
            (YAIBKidneyFunctionMIMIC3(), "creatinine", [kidney(10, 2.0), kidney(11, 4.0)], kidney(12, 5.0), 5.0),
            (YAIBLengthOfStayMIMIC3(), "los", [los(10, 10.5), los(11, 20.5)], los(12, 30.5), 30.0),
        ):
            with self.subTest(task=task.task_name):
                samples = [sample for patient in train for sample in task(patient)]
                dataset = create_sample_dataset(
                    samples, {}, task.output_schema,
                    view=TaskView.for_model(RNN_V2),
                    input_fields=tuple(task.input_fields),
                )
                processor = cast(LabelProcessor, dataset.output_processors[label])
                ys = torch.cat(
                    [dataset[i][label][0] if label == "los" else dataset[i][label] for i in range(len(dataset))]
                )
                self.assertEqual((float(ys.min()), float(ys.max())), (0.0, 1.0))
                y_true = processor.process(task(held_out)[0][label])
                if label == "los":
                    batch = (y_true[0], y_true[1], torch.tensor([0, len(y_true[0])]))
                    self.assertAlmostEqual(float(y_true[0][0]), 1.5)
                    (values,), _ = processor.to_numpy(batch, y_true[0])
                else:
                    self.assertAlmostEqual(float(y_true[0]), 1.5)
                    (values,), _ = processor.to_numpy(y_true, y_true)
                self.assertAlmostEqual(float(values.reshape(-1)[0]), original, 5)

    def test_tasks_train_with_rnn_v2(self):
        dims: dict[str, list[LevelEmbedding]] = {
            "dynamic": [{"values": 8}],
            "static": [{"values": 4, "tokens": [4]}],
        }
        for task, label in self.TASKS:
            with self.subTest(task=task.task_name):
                samples = self._samples(task, label)
                dataset = create_sample_dataset(
                    samples, {}, task.output_schema,
                    view=TaskView.for_model(RNN_V2),
                    input_fields=tuple(task.input_fields),
                )
                model = RNN_V2(dataset, embedding_dim=dims, hidden_dim=8, mask="concat")
                out = model(**next(iter(get_dataloader(dataset, batch_size=2))))
                self.assertTrue(torch.isfinite(out["loss"]))
                per_stay = label in ("mortality", "creatinine")
                expected = 2 if per_stay else sum(len(s[label]["time"]) for s in samples)
                self.assertEqual(out["logit"].shape[0], expected)

if __name__ == "__main__":
    unittest.main()
