"""Tests for pyhealth.data.Event: missing timestamps and copy/pickle support."""

import copy
import pickle
import unittest
from datetime import date, datetime, timedelta

import pandas as pd
import polars as pl

from pyhealth.data import Event, Patient
from pyhealth.datasets import create_sample_dataset


def _patient() -> Patient:
    # A timeless demographics row (like MIMIC's `patients` table) and a timed row.
    df = pl.DataFrame(
        {
            "patient_id": ["p1", "p1"],
            "event_type": ["patients", "admissions"],
            "timestamp": [None, datetime(2164, 10, 23, 21, 9)],
            "patients/gender": ["F", None],
            "admissions/hadm_id": [None, "142345"],
        },
        schema_overrides={"timestamp": pl.Datetime("ms")},
    )
    return Patient(patient_id="p1", data_source=df)


class TestEventTimestamp(unittest.TestCase):
    def test_missing_timestamp_is_none(self):
        self.assertIsNone(Event("note").timestamp)
        self.assertIsNone(Event("note", timestamp=None).timestamp)

    def test_explicit_timestamp_is_kept(self):
        ts = datetime(2020, 1, 2, 3, 4)
        self.assertEqual(Event("note", timestamp=ts).timestamp, ts)

    def test_from_dict_keeps_null_timestamp(self):
        event = Event.from_dict(
            {"event_type": "patients", "timestamp": None, "patients/gender": "F"}
        )
        self.assertIsNone(event.timestamp)
        self.assertEqual(event.gender, "F")

    def test_get_events_matches_dataframe_and_is_stable(self):
        patient = _patient()
        df_ts = patient.get_events("patients", return_df=True)["timestamp"].to_list()
        first = patient.get_events("patients")[0].timestamp
        second = patient.get_events("patients")[0].timestamp
        self.assertEqual(df_ts, [None])
        self.assertIsNone(first)
        self.assertIsNone(second)
        admission = patient.get_events("admissions")[0]
        self.assertEqual(admission.timestamp, datetime(2164, 10, 23, 21, 9))


def _labs_patient(unit: str, points: list[tuple[float, int]]) -> Patient:
    """Patient whose lab values sit at ``base + microseconds``."""
    base = datetime(2024, 6, 1, 12, 0, 0)
    df = pl.DataFrame(
        {
            "patient_id": ["p1"] * len(points),
            "event_type": ["labs"] * len(points),
            "timestamp": [base + timedelta(microseconds=us) for _, us in points],
            "labs/value": [value for value, _ in points],
        },
        schema_overrides={"timestamp": pl.Datetime(unit)},
    )
    return Patient(patient_id="p1", data_source=df)


def _labs_patient_ns(points: list[tuple[float, int]]) -> Patient:
    """Patient whose lab values sit at ``base + nanoseconds``."""
    base = datetime(2024, 6, 1, 12, 0, 0)
    offsets = pl.Series([offset for _, offset in points]).cast(pl.Duration("ns"))
    stamps = pl.Series([base] * len(points)).cast(pl.Datetime("ns")) + offsets
    df = pl.DataFrame(
        {
            "patient_id": ["p1"] * len(points),
            "event_type": ["labs"] * len(points),
            "timestamp": stamps,
            "labs/value": [value for value, _ in points],
        }
    )
    return Patient(patient_id="p1", data_source=df)


def _fast_and_regular(
    patient: Patient,
    start: datetime | None = None,
    end: datetime | None = None,
) -> tuple[list[float], list[float]]:
    """Values from ``get_events`` and from the O(n) time filter."""
    fast = patient.get_events("labs", start=start, end=end, return_df=True)
    typed = patient._filter_by_event_type_fast(patient.data_source, "labs")
    regular = patient._filter_by_time_range_regular(typed, start, end)
    return fast["labs/value"].to_list(), regular["labs/value"].to_list()


class TestGetEventsSubMillisecondBounds(unittest.TestCase):
    """``get_events`` must keep sub-millisecond bounds on us and ns columns.

    The binary search casts each bound to the timestamp column's own unit.
    Casting to milliseconds drops an event at ``12:00:00.000500`` when that
    instant is the end, and pulls in an event at ``12:00:00.000000`` when
    the start is ``12:00:00.000999``. The scanned filter (``>= start``,
    ``<= end``) is the reference.

    A ``pandas.Timestamp`` bound on a nanosecond column keeps its
    nanoseconds. An all-null timestamp column is ``pl.Null``; a bounded
    read of it returns no rows. A bound outside the nanosecond span
    (about 1677 to 2262) is before every stored timestamp, or after
    every one.
    """

    def _at(self, microseconds: int) -> datetime:
        return datetime(2024, 6, 1, 12, 0, 0) + timedelta(microseconds=microseconds)

    def test_end_500us_keeps_event_on_the_bound(self):
        # end=500us: regular=[1.0], fast=[] when the bound is truncated to ms.
        # 9.0 is one microsecond later, so ignoring end would keep it.
        for unit in ("us", "ns"):
            with self.subTest(unit=unit):
                patient = _labs_patient(unit, [(1.0, 500), (9.0, 501)])
                fast, regular = _fast_and_regular(patient, end=self._at(500))
                self.assertEqual(regular, [1.0])
                self.assertEqual(fast, [1.0])

    def test_end_1500us_keeps_event_past_the_truncated_millisecond(self):
        # end=1500us: regular=[1.0, 2.0], fast=[1.0] when 1500us becomes 1ms.
        # 9.0 is one microsecond later, so ignoring end would keep it.
        for unit in ("us", "ns"):
            with self.subTest(unit=unit):
                patient = _labs_patient(
                    unit, [(1.0, 500), (2.0, 1500), (9.0, 1501)]
                )
                fast, regular = _fast_and_regular(patient, end=self._at(1500))
                self.assertEqual(regular, [1.0, 2.0])
                self.assertEqual(fast, [1.0, 2.0])

    def test_start_999us_does_not_include_event_at_zero(self):
        # start=999us: regular=[7.0], fast=[1.0, 7.0] when 999us becomes .000.
        for unit in ("us", "ns"):
            with self.subTest(unit=unit):
                patient = _labs_patient(unit, [(1.0, 0), (7.0, 999)])
                fast, regular = _fast_and_regular(patient, start=self._at(999))
                self.assertEqual(regular, [7.0])
                self.assertEqual(fast, [7.0])

    def test_millisecond_column_still_truncates_naive_bounds(self):
        # A millisecond column cannot store sub-millisecond instants. The
        # scanned filter casts the naive bound down to that unit, so a start
        # of .000999 still includes the event stored at .000.
        patient = _labs_patient("ms", [(1.0, 0), (2.0, 1000)])
        fast, regular = _fast_and_regular(patient, start=self._at(999))
        self.assertEqual(regular, [1.0, 2.0])
        self.assertEqual(fast, [1.0, 2.0])

    def test_all_null_timestamp_column_with_bounds_is_empty(self):
        # Polars infers pl.Null when every timestamp is None. After the nulls
        # are dropped the fast path used to call np.datetime_data and raise.
        df = pl.DataFrame(
            {
                "patient_id": ["p1"],
                "event_type": ["labs"],
                "timestamp": [None],
                "labs/value": [1.0],
            }
        )
        self.assertEqual(df.schema["timestamp"], pl.Null)
        patient = Patient(patient_id="p1", data_source=df)
        fast, regular = _fast_and_regular(
            patient, start=datetime(2024, 1, 1), end=datetime(2024, 6, 1)
        )
        self.assertEqual(regular, [])
        self.assertEqual(fast, [])

    def test_non_datetime_timestamp_column_with_bounds_raises(self):
        # A string timestamp column cannot be binary-searched against a
        # datetime bound. It must fail loudly, not skip the time filter.
        df = pl.DataFrame(
            {
                "patient_id": ["p1"],
                "event_type": ["labs"],
                "timestamp": ["2024-06-01 12:00:00"],
                "labs/value": [1.0],
            }
        )
        patient = Patient(patient_id="p1", data_source=df)
        with self.assertRaises(TypeError):
            patient.get_events("labs", start=datetime(2024, 1, 1), return_df=True)

    def test_pandas_timestamp_keeps_nanoseconds_on_ns_column(self):
        # Events at 0ns, 999ns, and 1000ns (one nanosecond after the end).
        # np.datetime64(Timestamp, "ns") drops the sub-microsecond digits, so
        # the end loses 2.0 and the start keeps 1.0. The regular filter
        # compares at microsecond precision here, so it differs by design and
        # the expected values are written out instead of compared with it.
        patient = _labs_patient_ns([(1.0, 0), (2.0, 999), (3.0, 1000)])
        bound = pd.Timestamp("2024-06-01 12:00:00.000000999")
        ended = patient.get_events("labs", end=bound, return_df=True)
        started = patient.get_events("labs", start=bound, return_df=True)
        self.assertEqual(ended["labs/value"].to_list(), [1.0, 2.0])
        self.assertEqual(started["labs/value"].to_list(), [2.0, 3.0])

    def test_date_column_start_with_time_of_day(self):
        # A pl.Date column is datetime64[D]. Casting a datetime bound to
        # days would drop its time of day and keep June 1 for a noon start.
        df = pl.DataFrame(
            {
                "patient_id": ["p1", "p1"],
                "event_type": ["labs", "labs"],
                "timestamp": [date(2024, 6, 1), date(2024, 6, 2)],
                "labs/value": [1.0, 2.0],
            },
            schema_overrides={"timestamp": pl.Date},
        )
        patient = Patient(patient_id="p1", data_source=df)
        fast, regular = _fast_and_regular(patient, start=datetime(2024, 6, 1, 12))
        self.assertEqual(regular, [2.0])
        self.assertEqual(fast, [2.0])

    def test_ns_bounds_outside_datetime64_range(self):
        # datetime64[ns] cannot represent 1500 or 2500, or the microsecond
        # just outside 1677-09-21 00:12:43.145225 .. 2262-04-11 23:47:16.854775.
        # The cast wraps, so those bounds used to keep the wrong rows, and a
        # window from 1500 to 2500 raised OverflowError. The scanned filter
        # is the reference: below the span there is no lower limit, and above
        # it there is no upper limit.
        early = datetime(1677, 9, 21, 0, 12, 43, 145225)
        middle = datetime(2024, 6, 1, 12, 0, 0)
        late = datetime(2262, 4, 11, 23, 47, 16, 854775)
        df = pl.DataFrame(
            {
                "patient_id": ["p1"] * 3,
                "event_type": ["labs"] * 3,
                "timestamp": [early, middle, late],
                "labs/value": [1.0, 2.0, 3.0],
            },
            schema_overrides={"timestamp": pl.Datetime("ns")},
        )
        patient = Patient(patient_id="p1", data_source=df)
        just_before = datetime(1677, 9, 21, 0, 12, 43, 145224)
        just_after = datetime(2262, 4, 11, 23, 47, 16, 854776)
        cases = [
            {"start": datetime(1500, 1, 1)},
            {"end": datetime(1500, 1, 1)},
            {"start": datetime(2500, 1, 1)},
            {"end": datetime(2500, 1, 1)},
            {"start": datetime(1500, 1, 1), "end": datetime(2500, 1, 1)},
            {"start": datetime(2500, 1, 1), "end": middle},
            {"start": middle, "end": datetime(1500, 1, 1)},
            {"start": just_before},
            {"end": just_before},
            {"start": just_after},
            {"end": just_after},
            {"start": early},
            {"end": early},
            {"start": late},
            {"end": late},
            {"start": early + timedelta(microseconds=1)},
            {"end": late - timedelta(microseconds=1)},
            {"start": pd.Timestamp("1500-01-01")},
            {"end": pd.Timestamp("2500-01-01")},
            {
                "start": pd.Timestamp("1500-01-01"),
                "end": pd.Timestamp("2500-01-01"),
            },
        ]
        for kw in cases:
            with self.subTest(**{key: str(value) for key, value in kw.items()}):
                fast, regular = _fast_and_regular(patient, **kw)
                self.assertEqual(fast, regular)

    def test_us_column_keeps_years_outside_the_ns_span(self):
        # A microsecond column can store 1500 and 2500. Those bounds stay
        # exact; they are not open ends the way an ns column treats them.
        df = pl.DataFrame(
            {
                "patient_id": ["p1", "p1"],
                "event_type": ["labs", "labs"],
                "timestamp": [datetime(1500, 6, 1), datetime(2500, 6, 1)],
                "labs/value": [1.0, 2.0],
            },
            schema_overrides={"timestamp": pl.Datetime("us")},
        )
        patient = Patient(patient_id="p1", data_source=df)
        cases = [
            {"start": datetime(1400, 1, 1), "end": datetime(2600, 1, 1)},
            {"start": datetime(2000, 1, 1)},
            {"end": datetime(2000, 1, 1)},
            {"start": datetime(1500, 6, 1), "end": datetime(1500, 6, 1)},
        ]
        for kw in cases:
            with self.subTest(**{key: str(value) for key, value in kw.items()}):
                fast, regular = _fast_and_regular(patient, **kw)
                self.assertEqual(fast, regular)


class TestEventCopyAndPickle(unittest.TestCase):
    def setUp(self):
        self.event = Event(
            "admissions", timestamp=datetime(2164, 10, 23), hadm_id="142345"
        )

    def _assert_same(self, other: Event):
        self.assertIsNot(other, self.event)
        self.assertEqual(other, self.event)
        self.assertEqual(other.hadm_id, "142345")
        self.assertEqual(other.timestamp, datetime(2164, 10, 23))

    def test_pickle_round_trip(self):
        self._assert_same(pickle.loads(pickle.dumps(self.event)))

    def test_copy_and_deepcopy(self):
        self._assert_same(copy.copy(self.event))
        clone = copy.deepcopy(self.event)
        self._assert_same(clone)
        self.assertIsNot(clone.attr_dict, self.event.attr_dict)

    def test_attribute_access(self):
        self.assertEqual(self.event["hadm_id"], "142345")
        self.assertIn("hadm_id", self.event)
        with self.assertRaises(AttributeError):
            _ = self.event.not_a_field
        self.assertFalse(hasattr(self.event, "not_a_field"))

    def test_event_inside_a_sample(self):
        samples = [
            {"patient_id": f"p{i}", "codes": ["a"], "admission": self.event, "label": i % 2}
            for i in range(4)
        ]
        dataset = create_sample_dataset(
            samples=samples,
            input_schema={"codes": "sequence", "admission": "raw"},
            output_schema={"label": "binary"},
            dataset_name="test_event",
        )
        self._assert_same(dataset[0]["admission"])


if __name__ == "__main__":
    unittest.main()
