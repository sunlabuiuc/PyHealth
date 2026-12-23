# Zhaojie Chai (ZhaojieC)
"""Independent checks of the offline paired coverage example."""

import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from examples.task_coverage import demo, main, partition, report, select


def cli(data):
    output, errors = io.StringIO(), io.StringIO()
    with (
        patch.object(sys, "stdin", io.StringIO(json.dumps(data))),
        patch.object(sys, "argv", ["audit", "--seed", "1", "--fraction", "0.5"]),
        redirect_stdout(output),
        redirect_stderr(errors),
    ):
        try:
            main()
            code = 0
        except SystemExit as error:
            code = error.code
    return code, output.getvalue(), errors.getvalue()


class TestCoverageCommand(unittest.TestCase):
    def test_same_value_units(self):
        data = demo()
        pair = data["windows"][1]["events"]
        pair[0][2] = pair[1][2] = "1.24681357"
        clean = report(data, 1, 0.5)["partitions"]
        pair[1][3] = "foreign-unit"
        mixed = report(data, 1, 0.5)["partitions"]
        for name in ("CLMBR", "HFEHR"):
            a, b = clean["train"][name], mixed["train"][name]
            self.assertEqual(a["unit_audit"]["comparable_event_coverage"], 4 / 5)
            self.assertEqual(a["mapped_events"], 4)
            self.assertEqual(b["event_coverage"], 4 / 5)
            self.assertEqual(b["events"], 5)
            audit = b["unit_audit"]
            self.assertEqual(audit["mixed_unit_codes"], 1)
            self.assertEqual(audit["failed_events"]["mismatch"], 1)
            self.assertEqual(audit["blocked_raw_hits"], 1)
            self.assertEqual(audit["comparable_event_coverage"], 3 / 5)
            self.assertEqual(mixed["validation"][name]["unit_audit"]["status"], "empty")
        self.assertEqual(clean["test"], mixed["test"])
        status, out, err = cli(data)
        self.assertEqual((status, err), (0, ""))
        for private in ["foreign-unit", "1.24681357", "example/", "sentinel-"]:
            self.assertNotIn(private, out)

    def test_wrong_or_missing_without_mixture(self):
        for unit, reason in [("U", "mismatch"), (None, "missing"), (" ", "missing")]:
            data = demo()
            for event in data["windows"][1]["events"]:
                event[3] = unit
            row = report(data, 1, 0.5)["partitions"]["train"]
            for name, hits in [("CLMBR", 3), ("HFEHR", 4)]:
                audit = row[name]["unit_audit"]
                self.assertEqual(audit["mixed_unit_codes"], 0)
                self.assertEqual(audit["failed_events"][reason], 2)
                self.assertEqual(audit["blocked_raw_hits"], hits - 2)
                self.assertEqual(audit["comparable_event_coverage"], 2 / 5)

    def test_unresolved_units(self):
        for change, reason in [
            (lambda d: d.pop("units"), "no_contract"),
            (
                lambda d: d["hf"]["tokens"][1]["tokenization"].update(unit="v"),
                "conflicting_dictionary",
            ),
            (
                lambda d: d["clmbr"]["vocab"][1].update(unit="v"),
                "conflicting_dictionary",
            ),
        ]:
            data = demo()
            change(data)
            row = report(data, 1, 0.5)["partitions"]["train"]
            for name in ("CLMBR", "HFEHR"):
                audit = row[name]["unit_audit"]
                self.assertEqual(audit["status"], "unavailable")
                self.assertEqual(audit["failed_events"][reason], 2)
                self.assertEqual(audit["confirmed_hits"], 2)
                self.assertIsNone(audit["comparable_event_coverage"])
                self.assertEqual(row[name]["events"], 5)

    def test_split(self):
        data = demo()
        first = report(data, 1, 0.5)
        people = data["split"]["train"]
        rows = partition(data)["train"]
        half = select(rows, 0.5, 1)
        self.assertEqual(
            [w["patient"] for w in half], [people[0], people[0], people[1]]
        )
        self.assertEqual({w["patient"] for w in select(rows, 0.5, 2)}, set(people[2:]))
        self.assertEqual(select(rows, 1, 1), rows)
        people.reverse()
        data["windows"].reverse()
        self.assertEqual(first, report(data, 1, 0.5))
        for args in [(2, 0.5), (1, 1)]:
            other = report(data, *args)
            for part in ("validation", "test"):
                self.assertEqual(first["partitions"][part], other["partitions"][part])

    def test_counts(self):
        for seed, fraction, n, patients, windows, distinct, cl, hf, partial in [
            (1, 0.5, 5, 2, 3, 3, 3, 4, (1, 0)),
            (2, 0.5, 2, 2, 2, 2, 1, 1, (0, 0)),
            (1, 1, 7, 4, 5, 3, 4, 5, (1, 1)),
        ]:
            parts = report(demo(), seed, fraction)["partitions"]
            row = parts["train"]
            self.assertEqual(
                (row["patients"], row["windows"], row["assigned_patients"]),
                (patients, windows, 4),
            )
            for name, hits, p in zip(
                ("CLMBR", "HFEHR"), (cl, hf), partial, strict=True
            ):
                s = row[name]
                self.assertEqual(
                    (s["events"], s["mapped_events"], s["event_coverage"]),
                    (n, hits, hits / n),
                )
                self.assertEqual(s["partially_mapped_codes"], p)
                self.assertEqual(row["patients_with_events"], patients)
                self.assertEqual(s["patients_with_hit"], 1 if fraction == 0.5 else 2)
                self.assertEqual(s["patient_coverage"], 0.5)
                self.assertIsNone(parts["validation"][name]["patient_coverage"])
                self.assertEqual(s["distinct_codes"], distinct)
                self.assertEqual(s["mapped_distinct_codes"], 1 if seed == 2 else 2)
                self.assertIsNone(parts["validation"][name]["event_coverage"])
                self.assertIsNone(parts["validation"][name]["distinct_coverage"])
                self.assertEqual(
                    parts["test"][name]["mapped_events"], int(name == "HFEHR")
                )

    def test_unsupported(self):
        data = demo()
        data["clmbr"]["is_hierarchical"] = True
        row = report(data, 1, 1)["partitions"]["train"]
        for key in ("CLMBR", "text_only"):
            self.assertEqual(row[key]["status"], "unavailable")
            self.assertNotIn("event_coverage", row[key])
        self.assertEqual(row["HFEHR"]["mapped_events"], 5)

    def test_invalid(self):
        for change in [
            lambda d: d["split"]["test"].extend(d["split"]["train"][:1]),
            lambda d: d["split"]["train"].pop(),
            lambda d: d["windows"].pop(),
            lambda d: d["windows"].append(d["windows"][0]),
            lambda d: d["windows"][3].update(cutoff=0),
            lambda d: d["windows"][0]["events"][1].__setitem__(0, 0),
            lambda d: d["windows"][1].pop("cutoff"),
            lambda d: d["windows"][0].update(label="private"),
            lambda d: d["windows"][0].update(embedding=[123]),
        ]:
            data = demo()
            change(data)
            status, out, err = cli(data)
            self.assertEqual((status, out), (2, ""))
            self.assertEqual(
                err, "Invalid synthetic task or dictionary. No report emitted.\n"
            )
        for args in [(1, 0), (1, 1.2), (-1, 0.5), (True, 0.5)]:
            with self.assertRaises((ValueError, TypeError)):
                report(demo(), *args)

    def test_stdout(self):
        data = demo()
        status, out, err = cli(data)
        self.assertEqual((status, err), (0, ""))
        self.assertEqual(out, cli(data)[1])
        self.assertEqual(json.loads(out)["source"], "caller synthetic stdin")
        for item in [
            "sentinel-",
            "example/",
            "label",
            "embedding",
            "patient_id",
            "cutoff_value",
        ]:
            self.assertNotIn(item, out)


if __name__ == "__main__":
    unittest.main()
