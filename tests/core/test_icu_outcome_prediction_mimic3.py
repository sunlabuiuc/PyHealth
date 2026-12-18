"""Tests for ICUOutcomePredictionMIMIC3 on synthetic MIMIC-III patients.

Every patient is built in memory from a handful of made-up events (no MIMIC
data), with the column names of PyHealth's MIMIC-III event tables.
"""

import unittest
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from pyhealth.data import Patient
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MixLSTM
from pyhealth.tasks import (
    BENCHMARK_ITEMIDS,
    BENCHMARK_VARIABLES,
    ICUOutcomePredictionMIMIC3,
    sinusoidal_time_encoding,
)

T0 = datetime.fromisoformat("2150-01-01 08:00:00")
TASK = ICUOutcomePredictionMIMIC3()
CONTINUOUS = TASK.feature_names()["continuous"]
CATEGORICAL = TASK.feature_names()["categorical"]


def _fmt(time):
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _event(event_type, timestamp, **attrs):
    row = {"event_type": event_type, "timestamp": timestamp}
    for key, value in attrs.items():
        row[f"{event_type}/{key}"] = None if value is None else str(value)
    return row


def _chart(hours, itemid, value, unit=None, stay=10, error="0"):
    return _event(
        "chartevents",
        T0 + timedelta(hours=hours),
        hadm_id=1,
        icustay_id=stay,
        itemid=itemid,
        value=value,
        valuenum=None,
        valueuom=unit,
        error=error,
    )


def _lab(hours, itemid, value, unit=None):
    return _event(
        "labevents",
        T0 + timedelta(hours=hours),
        hadm_id=1,
        itemid=itemid,
        value=value,
        valuenum=None,
        valueuom=unit,
    )


def _stay(stay=10, hadm=1, start=0.0, hours=60.0, dbsource="metavision",
          first_unit="MICU", last_unit="MICU", first_ward=7, last_ward=7):
    return _event(
        "icustays",
        T0 + timedelta(hours=start),
        icustay_id=stay,
        hadm_id=hadm,
        dbsource=dbsource,
        first_careunit=first_unit,
        last_careunit=last_unit,
        first_wardid=first_ward,
        last_wardid=last_ward,
        outtime=_fmt(T0 + timedelta(hours=start + hours)),
        los=hours / 24,
    )


def _patient(events, stays=None, age=60, dod=None, deathtime=None,
             discharge_hours=96, hadm=1):
    rows = [
        _event("patients", None, gender="F", dob=_fmt(T0 - timedelta(days=365 * age)),
               dod=None if dod is None else _fmt(dod)),
        _event("admissions", T0 - timedelta(hours=6), hadm_id=hadm,
               dischtime=_fmt(T0 + timedelta(hours=discharge_hours)),
               deathtime=None if deathtime is None else _fmt(deathtime)),
        *(stays if stays is not None else [_stay(hadm=hadm)]),
        *events,
    ]
    df = pl.from_dicts(rows, infer_schema_length=None)
    df = df.with_columns(
        pl.lit("p1").alias("patient_id"),
        pl.col("timestamp").cast(pl.Datetime("ms")),
        *(pl.col(c).cast(pl.String) for c in df.columns if "/" in c),
    )
    return Patient(patient_id="p1", data_source=df)


HEART_RATE = [_chart(0.5, 220045, "80", "bpm")]


def _column(sample, name):
    if name in CONTINUOUS:
        return sample["continuous"][:, CONTINUOUS.index(name)]
    return sample["mask"][:, BENCHMARK_VARIABLES.index(name)]


def _category(sample, variable, row):
    columns = [i for i, n in enumerate(CATEGORICAL) if n.startswith(variable + "->")]
    block = sample["categorical"][row, columns]
    assert block.sum() == 1.0
    return CATEGORICAL[columns[int(np.argmax(block))]].split("->", 1)[1]


class TestSchema(unittest.TestCase):
    def test_default_schema(self):
        self.assertEqual(
            TASK.input_schema,
            {
                "continuous": ("tensor", {"normalization": "zscore"}),
                "categorical": "tensor",
                "mask": "tensor",
            },
        )
        self.assertEqual(TASK.output_schema, {"label": "binary"})
        # 12 continuous + 47 one-hot + 17 masks = the benchmark's 76 features.
        self.assertEqual(sum(TASK.feature_dims().values()), 76)
        self.assertEqual(len(CATEGORICAL), 47)
        self.assertFalse(TASK.metavision_only)
        self.assertTrue(ICUOutcomePredictionMIMIC3("arf").metavision_only)

    def test_time_features_and_variable_subsets(self):
        relative = ICUOutcomePredictionMIMIC3(time_feature="relative")
        self.assertEqual(relative.feature_dims()["time"], 1)
        encoded = ICUOutcomePredictionMIMIC3(time_feature="sinusoidal",
                                             time_encoding_dim=8)
        self.assertEqual(encoded.feature_dims()["time"], 8)
        vitals = ICUOutcomePredictionMIMIC3(variables=["Heart Rate", "Temperature"])
        self.assertEqual(sorted(vitals.input_schema), ["continuous", "mask"])
        self.assertEqual(vitals.feature_dims(), {"continuous": 2, "mask": 2})

    def test_invalid_arguments(self):
        for kwargs in (
            {"outcome": "sepsis"},
            {"window_hours": 0},
            {"window_hours": 1.5},
            {"variables": ["Lactate"]},
            {"variables": []},
            {"time_feature": "learned"},
            {"time_encoding_dim": 3},
            {"min_age": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ICUOutcomePredictionMIMIC3(**kwargs)

    def test_required_items_and_tables(self):
        ids = ICUOutcomePredictionMIMIC3.required_itemids()
        self.assertEqual(ids, dict(BENCHMARK_ITEMIDS))
        self.assertEqual(len(ids["chartevents"] | ids["labevents"]), 114 + 1)
        pressors = {221906, 221289, 221662, 222315, 221749}
        self.assertEqual(ids["inputevents_mv"], pressors)
        mortality = ICUOutcomePredictionMIMIC3.required_itemids("mortality")
        self.assertNotIn("inputevents_mv", mortality)
        self.assertNotIn(220339, mortality["chartevents"])
        arf_tables = ICUOutcomePredictionMIMIC3("arf").required_tables()
        self.assertIn("procedureevents_mv", arf_tables)


class TestCohort(unittest.TestCase):
    def test_eligible_stay_gives_one_sample(self):
        samples = TASK(_patient(HEART_RATE))
        self.assertEqual(len(samples), 1)
        sample = samples[0]
        self.assertEqual(sample["patient_id"], "p1")
        self.assertEqual(sample["visit_id"], "1")
        self.assertEqual(sample["icustay_id"], "10")
        self.assertEqual(sample["continuous"].shape, (48, 12))
        self.assertEqual(sample["categorical"].shape, (48, 47))
        self.assertEqual(sample["mask"].shape, (48, 17))
        self.assertEqual(sample["continuous"].dtype, np.float32)

    def test_exclusions(self):
        cases = {
            "short stay": _patient(HEART_RATE, stays=[_stay(hours=47.5)]),
            "minor": _patient(HEART_RATE, age=17),
            "care unit transfer": _patient(HEART_RATE, stays=[_stay(last_unit="SICU")]),
            "ward transfer": _patient(HEART_RATE, stays=[_stay(last_ward=8)]),
            "two stays in one admission": _patient(
                HEART_RATE, stays=[_stay(), _stay(stay=11, start=70)]
            ),
            "nothing measured in window": _patient([_chart(50, 220045, "80")]),
        }
        for name, patient in cases.items():
            with self.subTest(name):
                self.assertEqual(TASK(patient), [])

    def test_transfer_stays_do_not_count_toward_single_stay(self):
        """As in the benchmark, stays with transfers are removed first."""
        stays = [_stay(), _stay(stay=11, start=70, last_unit="CSRU")]
        self.assertEqual(len(TASK(_patient(HEART_RATE, stays=stays))), 1)

    def test_shifted_dates_of_birth_count_as_adults(self):
        self.assertEqual(len(TASK(_patient(HEART_RATE, age=300))), 1)

    def test_metavision_only_for_arf_and_shock(self):
        carevue = _patient(HEART_RATE, stays=[_stay(dbsource="carevue")])
        self.assertEqual(len(TASK(carevue)), 1)
        self.assertEqual(ICUOutcomePredictionMIMIC3("arf")(carevue), [])
        both = ICUOutcomePredictionMIMIC3("shock", metavision_only=False)
        self.assertEqual(len(both(carevue)), 1)


class TestLabels(unittest.TestCase):
    def test_mortality(self):
        cases = [
            ({}, 0),
            ({"deathtime": T0 + timedelta(hours=80)}, 1),
            ({"dod": T0 + timedelta(hours=72)}, 1),
            ({"dod": T0 + timedelta(days=30)}, 0),  # died after discharge
        ]
        for kwargs, label in cases:
            with self.subTest(kwargs=kwargs):
                (sample,) = TASK(_patient(HEART_RATE, **kwargs))
                self.assertEqual(sample["label"], label)

    def test_arf(self):
        arf = ICUOutcomePredictionMIMIC3("arf")

        def vent(hours, itemid=225792, stay=10):
            return _event("procedureevents_mv", T0 + timedelta(hours=hours),
                          hadm_id=1, icustay_id=stay, itemid=itemid, value="60")

        cases = [
            ([], 0),
            ([_chart(55, 220339, "5")], 1),  # PEEP after the window
            ([vent(52, 225794)], 1),  # non-invasive ventilation after the window
            ([_chart(55, 220339, "5", error="1")], 0),  # charted in error
            ([vent(55, stay=99)], 0),  # another ICU stay
        ]
        for events, label in cases:
            with self.subTest(events=events):
                (sample,) = arf(_patient(HEART_RATE + events))
                self.assertEqual(sample["label"], label)
        early = HEART_RATE + [vent(10), _chart(55, 220339, "5")]
        self.assertEqual(arf(_patient(early)), [])  # onset in the window: excluded
        before = HEART_RATE + [vent(-2)]
        self.assertEqual(arf(_patient(before)), [])  # onset before ICU admission
        keep = ICUOutcomePredictionMIMIC3("arf", exclude_early_onset=False)
        self.assertEqual(keep(_patient(early))[0]["label"], 1)

    def test_shock(self):
        shock = ICUOutcomePredictionMIMIC3("shock")

        def pressor(hours, status="FinishedRunning", amount="2.5", unit="mg"):
            return _event("inputevents_mv", T0 + timedelta(hours=hours), hadm_id=1,
                          icustay_id=10, itemid=221906, amount=amount,
                          amountuom=unit, statusdescription=status)

        cases = [
            ([pressor(50)], 1),
            ([pressor(50, status="Rewritten")], 0),
            ([pressor(50, amount="0")], 0),
            ([pressor(50, unit="/hour")], 0),
        ]
        for events, label in cases:
            with self.subTest(events=events):
                (sample,) = shock(_patient(HEART_RATE + events))
                self.assertEqual(sample["label"], label)
        self.assertEqual(shock(_patient(HEART_RATE + [pressor(30)])), [])


class TestFeatures(unittest.TestCase):
    def test_hourly_bins_keep_the_last_value(self):
        events = [
            _chart(0.0, 220045, "70"),  # bin 0
            _chart(1.0, 220045, "80"),  # bin 0: (0, 1] hours, later value wins
            _chart(1.5, 211, "90"),  # bin 1 (CareVue item, same variable)
            _chart(48.0, 220045, "100"),  # bin 47
            _chart(-1.0, 220045, "999"),  # before ICU admission
            _chart(49.0, 220045, "999"),  # after the window
        ]
        (sample,) = TASK(_patient(events))
        heart_rate = _column(sample, "Heart Rate")
        mask = sample["mask"][:, BENCHMARK_VARIABLES.index("Heart Rate")]
        self.assertEqual(heart_rate[:3].tolist(), [80.0, 90.0, 90.0])
        self.assertEqual(heart_rate[47], 100.0)
        self.assertEqual(np.flatnonzero(mask).tolist(), [0, 1, 47])

    def test_simultaneous_values_keep_the_largest(self):
        events = [_chart(2.0, 220045, "85"), _chart(2.0, 211, "95")]
        (sample,) = TASK(_patient(events))
        self.assertEqual(_column(sample, "Heart Rate")[1], 95.0)

    def test_carry_forward_and_normal_values(self):
        events = HEART_RATE + [_chart(10.2, 223762, "38.5", "?C")]
        (sample,) = TASK(_patient(events))
        temperature = _column(sample, "Temperature")
        np.testing.assert_allclose(temperature[:10], 36.6, rtol=1e-6)  # normal
        np.testing.assert_allclose(temperature[10:], 38.5, rtol=1e-6)  # carried
        np.testing.assert_allclose(_column(sample, "Glucose"), 128.0)
        self.assertEqual(_category(sample, "Glasgow coma scale total", 5), "15")

    def test_value_cleaning(self):
        events = [
            _chart(1, 678, "98.6", "Deg. F"),  # Fahrenheit
            _chart(2, 226531, "200"),  # "Admission Weight (lbs.)"
            _chart(3, 3582, "1600"),  # "Present Weight (oz)"
            _chart(2, 226707, "70", "Inch"),
            _chart(2, 223835, "40"),  # FiO2 in percent
            _chart(4, 189, ".5", "torr"),  # FiO2 already a fraction
            _chart(2, 646, "0.97", "%"),  # SpO2 as a fraction
            _chart(2, 455, "120/80", "mmHg"),  # "SBP/DBP" string
            _chart(2, 8441, "65", "mmHg"),
            _chart(3, 220045, "ERROR"),  # unparseable: dropped
            _lab(2, 50931, "150", "mg/dL"),
            _lab(2, 50820, "7.31"),
        ]
        (sample,) = TASK(_patient(events))
        row = 2  # values at 1 < t <= 2 h... and carried forward to bin 2
        self.assertAlmostEqual(_column(sample, "Temperature")[0], 37.0, places=4)
        self.assertAlmostEqual(_column(sample, "Weight")[1], 200 * 0.453592, places=3)
        self.assertAlmostEqual(
            _column(sample, "Weight")[row], 1600 / 16 * 0.453592, places=3
        )
        self.assertEqual(_column(sample, "Height")[1], 178.0)
        self.assertAlmostEqual(_column(sample, "Fraction inspired oxygen")[1], 0.4, 5)
        self.assertAlmostEqual(_column(sample, "Fraction inspired oxygen")[3], 0.5, 5)
        self.assertAlmostEqual(_column(sample, "Oxygen saturation")[1], 97.0, places=4)
        self.assertEqual(_column(sample, "Systolic blood pressure")[1], 120.0)
        self.assertEqual(_column(sample, "Diastolic blood pressure")[1], 65.0)
        self.assertEqual(_column(sample, "Glucose")[1], 150.0)
        self.assertAlmostEqual(_column(sample, "pH")[1], 7.31, places=5)
        hr_mask = sample["mask"][:, BENCHMARK_VARIABLES.index("Heart Rate")]
        self.assertEqual(hr_mask.sum(), 0.0)  # "ERROR" was not a measurement

    def test_categorical_variables(self):
        events = HEART_RATE + [
            _chart(1, 184, "3 To speech"),  # CareVue eye opening
            _chart(3, 220739, "To Pain"),  # MetaVision eye opening
            _chart(5, 220739, "Unknown text"),  # not a benchmark category
            _chart(2, 115, "Abnormal >3 secs"),  # capillary refill
            _chart(2, 198, "9", "points"),  # GCS total
        ]
        (sample,) = TASK(_patient(events))
        eye = "Glasgow coma scale eye opening"
        self.assertEqual(_category(sample, eye, 0), "3 To speech")
        self.assertEqual(_category(sample, eye, 2), "To Pain")
        self.assertEqual(_category(sample, eye, 47), "To Pain")  # unknown ignored
        self.assertEqual(_category(sample, "Capillary refill rate", 1), "1.0")
        self.assertEqual(_category(sample, "Capillary refill rate", 0), "0.0")
        self.assertEqual(_category(sample, "Glasgow coma scale total", 1), "9")
        eye_mask = sample["mask"][:, BENCHMARK_VARIABLES.index(eye)]
        self.assertEqual(np.flatnonzero(eye_mask).tolist(), [0, 2])
        self.assertTrue((sample["categorical"].sum(axis=1) == 5).all())

    def test_time_features(self):
        relative = ICUOutcomePredictionMIMIC3(time_feature="relative")
        (sample,) = relative(_patient(HEART_RATE))
        np.testing.assert_allclose(sample["time"][:, 0], np.arange(48) / 48)
        encoded = ICUOutcomePredictionMIMIC3(time_feature="sinusoidal")
        (sample,) = encoded(_patient(HEART_RATE))
        np.testing.assert_allclose(sample["time"], sinusoidal_time_encoding(48, 24))

    def test_window_hours(self):
        task = ICUOutcomePredictionMIMIC3(window_hours=24)
        (sample,) = task(_patient(HEART_RATE, stays=[_stay(hours=30)]))
        self.assertEqual(sample["continuous"].shape, (24, 12))
        self.assertEqual(TASK(_patient(HEART_RATE, stays=[_stay(hours=30)])), [])

    def test_variable_subset(self):
        task = ICUOutcomePredictionMIMIC3(variables=["Temperature", "Heart Rate"])
        (sample,) = task(_patient(HEART_RATE))
        self.assertEqual(sample["continuous"].shape, (48, 2))
        self.assertNotIn("categorical", sample)
        self.assertEqual(sample["mask"][0].tolist(), [1.0, 0.0])  # benchmark order


class TestPreFilter(unittest.TestCase):
    def setUp(self):
        rows = [
            _event("patients", None, gender="F"),
            _event("admissions", T0, hadm_id=1),
            _event("icustays", T0, icustay_id=10),
            _chart(1, 220045, "80"),
            _chart(1, 999999, "x"),
            _lab(1, 50931, "120"),
            _lab(1, 51006, "20"),  # BUN: not a benchmark variable
            _event("procedureevents_mv", T0, itemid=225792, icustay_id=10),
            _event("inputevents_mv", T0, itemid=221906, icustay_id=10),
        ]
        self.frame = pl.from_dicts(rows, infer_schema_length=None).lazy()

    def test_drops_unused_items(self):
        kept = ICUOutcomePredictionMIMIC3("mortality").pre_filter(self.frame).collect()
        self.assertEqual(kept.height, 5)
        self.assertEqual(
            sorted(kept["event_type"].to_list()),
            ["admissions", "chartevents", "icustays", "labevents", "patients"],
        )

    def test_missing_tables(self):
        frame = self.frame.filter(pl.col("event_type") != "labevents").drop(
            "labevents/hadm_id", "labevents/itemid", "labevents/value",
            "labevents/valuenum", "labevents/valueuom", "labevents/timestamp",
            strict=False,
        )
        with self.assertRaisesRegex(ValueError, "labevents"):
            ICUOutcomePredictionMIMIC3().pre_filter(frame)


class TestSinusoidalTimeEncoding(unittest.TestCase):
    def test_values(self):
        encoding = sinusoidal_time_encoding(4, dim=4)
        self.assertEqual(encoding.shape, (4, 4))
        np.testing.assert_allclose(encoding[:, 0], np.sin(np.arange(4)), rtol=1e-6)
        np.testing.assert_allclose(encoding[:, 1], np.cos(np.arange(4)), rtol=1e-6)
        slow = np.sin(np.arange(4) / 100)
        np.testing.assert_allclose(encoding[:, 2], slow, atol=1e-7)
        with self.assertRaises(ValueError):
            sinusoidal_time_encoding(4, dim=3)


class TestSamplesTrainMixLSTM(unittest.TestCase):
    def test_samples_feed_the_model(self):
        samples = []
        for i, death in enumerate([None, T0 + timedelta(hours=80), None]):
            events = [_chart(h, 220045, str(70 + 5 * i + h)) for h in range(0, 48, 6)]
            (sample,) = TASK(_patient(events, deathtime=death))
            samples.append({**sample, "patient_id": f"p{i}"})
        dataset = create_sample_dataset(
            samples=samples,
            input_schema=TASK.input_schema,
            output_schema=TASK.output_schema,
        )
        model = MixLSTM(dataset, hidden_dim=4, num_cells=2)
        self.assertEqual(model.input_size, 76)
        self.assertEqual(model.max_len, 48)
        batch = next(iter(get_dataloader(dataset, batch_size=3)))
        output = model(**batch)
        output["loss"].backward()
        self.assertEqual(output["y_prob"].shape, (3, 1))


if __name__ == "__main__":
    unittest.main()
