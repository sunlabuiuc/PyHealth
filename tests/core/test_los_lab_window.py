# Zhaojie Chai (ZhaojieC)
"""Synthetic LOS lab boundary, split and denominator checks."""

from datetime import timedelta
from unittest import TestCase

from examples import los_lab_window as m


class TestWindow(TestCase):
    def test_boundary(self):
        zero = timedelta()
        end = m.HORIZON
        step = timedelta(microseconds=1)
        self.assertTrue(m.in_window("a", zero, zero, zero, "a"))
        self.assertTrue(m.in_window("a", zero, zero, end - step, "a"))
        for chart, stored in [
            (-step, zero),
            (zero, end),
            (end, end),
            (step, zero),
            (None, zero),
            (zero, None),
        ]:
            self.assertFalse(m.in_window("a", zero, chart, stored, "a"))

    def test_admission(self):
        zero = timedelta()
        self.assertFalse(m.in_window("a", zero, zero, zero, "b"))
        self.assertFalse(m.in_window("", zero, zero, zero, ""))

    def test_native_bounds(self):
        rule = {
            "lower": 1,
            "upper": 4,
            "unit_regex": "(?i)double",
            "scale": 2,
            "offset": 0,
        }
        self.assertTrue(m.accepted(2, "DOUBLE", rule))
        self.assertFalse(m.accepted(3, "double", rule))
        self.assertTrue(m.accepted(3, None, rule))
        for invalid in (None, "nan", "inf", "", 0):
            self.assertFalse(m.accepted(invalid, None, rule))

    def test_repeated_windows(self):
        rows = [
            {
                "pid": str(i),
                "events": [(0, "always", 1, None), (1, f"private{i}", 1, None)],
                "end": 2,
            }
            for i in range(120)
            for _ in range(2)
        ]
        panel = m.audit(rows)
        self.assertEqual(len(panel), 10)
        for row in panel:
            self.assertEqual(row["events"]["seed_mean"], 0.5)
            self.assertEqual(row["distinct_codes"]["seed_mean"], round(1 / 13, 5))
            self.assertEqual(row["patients_with_hit"]["seed_mean"], 1)
            self.assertEqual(row["events"]["pooled_opportunities"], 144)

    def test_no_denominator_leak(self):
        rows = [
            {"pid": str(i), "events": [(0, "toy", 1, None)], "end": 1}
            for i in range(20)
        ]
        for row in m.audit(rows):
            for k in m.base.METRICS:
                self.assertEqual(row[k], {"status": "suppressed"})

    def test_landmark(self):
        good = {0, 1, 14, 24}
        duration = timedelta(hours=25)
        self.assertTrue(m.landmark(18, duration, good))
        self.assertFalse(m.landmark(18, duration, {0, 1, 15, 24}))
        self.assertFalse(m.landmark(18, duration, {0, 12, 24}))
        self.assertFalse(m.landmark(18, m.HORIZON, good))
        self.assertFalse(m.landmark(17, duration, good))
