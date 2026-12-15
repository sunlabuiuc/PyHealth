"""Tests for MGUS2Dataset and CompetingRisksMGUS2 on fabricated patients.

Contributor: Haozhe Zhao (haozhez6).
Paper: Neural Fine-Gray: Monotonic neural networks for competing risks.
https://proceedings.mlr.press/v209/jeanselme23a.html
"""

import csv
import math
import tempfile
import unittest
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from pyhealth.data import Patient
from pyhealth.datasets import BaseDataset, MGUS2Dataset
from pyhealth.tasks import BaseTask, CompetingRisksMGUS2, CompetingRisksPreprocessor
from pyhealth.tasks.competing_risks_mgus2 import (
    MGUS2_DEMOGRAPHIC,
    MGUS2_FEATURE_SETS,
    MGUS2_LABORATORY,
)

ATTRIBUTES = (*MGUS2_FEATURE_SETS["all"], "ptime", "pstat", "futime", "death")
CSV_HEADER = ("rownames", "id", *ATTRIBUTES)
MISSING_MARKERS = (None, "", " ", "NA", "na", "NaN", "nan", float("nan"))


def make_row(**changes: Any) -> dict[str, Any]:
    """Build one fabricated MGUS2 row.

    Args:
        **changes: Column values that replace the defaults.

    Returns:
        A row with string values, censored at 60 months unless changed.
    """
    row: dict[str, Any] = {
        "age": "70",
        "sex": "F",
        "dxyr": "1985",
        "hgb": "13.5",
        "creat": "1.1",
        "mspike": "1.4",
        "ptime": "60",
        "pstat": "0",
        "futime": "60",
        "death": "0",
    }
    row.update(changes)
    return row


FAKE_COHORT = (
    make_row(id="a1"),
    make_row(id="a2", sex="M", hgb="NA", ptime="20", pstat="1", futime="35", death="1"),
    make_row(
        id="a3", age="81", creat="NA", mspike="", ptime="15", futime="15", death="1"
    ),
    make_row(id="a4", ptime="130", pstat="1", futime="130"),
)
FAKE_LABELS = {"a1": (60.0, 0), "a2": (20.0, 1), "a3": (15.0, 2), "a4": (130.0, 1)}


def make_patient(*rows: Mapping[str, Any], patient_id: str = "p1") -> Patient:
    """Wrap fabricated rows in a Patient the way MGUS2Dataset stores them.

    Args:
        *rows: Rows from make_row.
        patient_id: Identifier of the patient.

    Returns:
        A Patient with one mgus2 event per row.
    """
    events = [
        {
            "timestamp": None,
            "event_type": "mgus2",
            **{f"mgus2/{name}": value for name, value in row.items()},
        }
        for row in rows
    ]
    return Patient(patient_id, pl.DataFrame(events))


def make_sample(
    task: CompetingRisksMGUS2 | None = None, **changes: Any
) -> dict[str, Any]:
    """Run a task on a single fabricated patient.

    Args:
        task: Task to run. Defaults to CompetingRisksMGUS2().
        **changes: Column values passed to make_row.

    Returns:
        The only sample of the patient.
    """
    task = task or CompetingRisksMGUS2()
    samples = task(make_patient(make_row(**changes)))
    assert len(samples) == 1
    return samples[0]


def write_csv(
    folder: Path,
    rows: Iterable[Mapping[str, Any]],
    header: Sequence[str] = CSV_HEADER,
    name: str = "mgus2.csv",
) -> Path:
    """Write fabricated rows to a CSV file.

    Args:
        folder: Folder that receives the file.
        rows: Rows from make_row with an ``id`` entry.
        header: Column names to write. A column absent from a row is left
            empty, except ``rownames``, which holds the row number.
        name: File name.

    Returns:
        The path of the written file.
    """
    path = folder / name
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for number, row in enumerate(rows, start=1):
            record = {"rownames": number, **row}
            writer.writerow([record.get(column, "") for column in header])
    return path


class TestMGUS2Dataset(unittest.TestCase):
    """Loading, parsing and validation of a four patient CSV."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        write_csv(self.root, FAKE_COHORT)

    def build(self, **options: Any) -> MGUS2Dataset:
        """Create a dataset on the temporary folder.

        Args:
            **options: Extra arguments of MGUS2Dataset.

        Returns:
            A dataset whose cache lives inside the temporary folder.
        """
        return MGUS2Dataset(str(self.root), cache_dir=self.root / "cache", **options)

    def test_inherits_base_dataset_and_uses_packaged_config(self) -> None:
        dataset = self.build()
        self.assertIsInstance(dataset, BaseDataset)
        self.assertEqual(dataset.tables, ["mgus2"])
        self.assertEqual(self.build(tables=["mgus2"]).tables, ["mgus2"])
        table = dataset.config.tables["mgus2"]
        self.assertEqual(table.file_path, "mgus2.csv")
        self.assertEqual(table.patient_id, "id")
        self.assertIsNone(table.timestamp)
        self.assertEqual(table.attributes, list(ATTRIBUTES))

    def test_load_table_reads_csv_through_yaml(self) -> None:
        frame = self.build().load_table("mgus2").collect()
        self.assertEqual(frame.height, 4)
        self.assertEqual(frame["patient_id"].to_list(), ["a1", "a2", "a3", "a4"])
        self.assertEqual(frame["event_type"].unique().to_list(), ["mgus2"])
        self.assertEqual(frame["timestamp"].null_count(), 4)
        attribute_columns = [name for name in frame.columns if "/" in name]
        self.assertEqual(attribute_columns, [f"mgus2/{name}" for name in ATTRIBUTES])
        second = frame.row(1, named=True)
        self.assertEqual(second["mgus2/sex"], "M")
        self.assertEqual(second["mgus2/hgb"], "NA")
        self.assertEqual(second["mgus2/ptime"], "20")
        self.assertEqual(second["mgus2/death"], "1")

    def test_patients_and_events_are_parsed(self) -> None:
        dataset = self.build()
        self.assertEqual(sorted(dataset.unique_patient_ids), ["a1", "a2", "a3", "a4"])
        patients = {patient.patient_id: patient for patient in dataset.iter_patients()}
        self.assertEqual(sorted(patients), ["a1", "a2", "a3", "a4"])
        for identifier, source in zip(sorted(patients), FAKE_COHORT):
            events = patients[identifier].get_events("mgus2")
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0].event_type, "mgus2")
            self.assertIsNone(events[0].timestamp)
            expected = {name: source[name] or None for name in ATTRIBUTES}
            self.assertEqual(dict(events[0].attr_dict), expected)
        third = dataset.get_patient("a3").get_events("mgus2")[0]
        self.assertEqual(third.creat, "NA")
        self.assertIsNone(third.mspike)

    def test_set_task_returns_one_sample_per_patient(self) -> None:
        samples = self.build().set_task(CompetingRisksMGUS2())
        self.addCleanup(samples.close)
        self.assertEqual(len(samples), 4)
        by_id = {sample["patient_id"]: sample for sample in samples}
        labels = {key: (value["time"], value["event"]) for key, value in by_id.items()}
        self.assertEqual(labels, FAKE_LABELS)
        self.assertEqual(by_id["a1"]["features"], [70.0, 0.0, 1985.0, 13.5, 1.1, 1.4])
        self.assertEqual(by_id["a1"]["missing_mask"], [0.0] * 6)
        self.assertTrue(math.isnan(by_id["a2"]["features"][3]))
        self.assertEqual(by_id["a2"]["missing_mask"], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        self.assertEqual(by_id["a3"]["missing_mask"], [0.0, 0.0, 0.0, 0.0, 1.0, 1.0])

    def test_set_task_keeps_task_options_apart(self) -> None:
        dataset = self.build()
        full = dataset.set_task(CompetingRisksMGUS2())
        self.addCleanup(full.close)
        task = CompetingRisksMGUS2(
            "laboratory", death_as_censoring=True, max_followup=24
        )
        limited = dataset.set_task(task)
        self.addCleanup(limited.close)
        self.assertEqual({len(sample["features"]) for sample in full}, {6})
        self.assertEqual({len(sample["features"]) for sample in limited}, {3})
        labels = {
            sample["patient_id"]: (sample["time"], sample["event"])
            for sample in limited
        }
        expected = {"a1": (24.0, 0), "a2": (20.0, 1), "a3": (15.0, 0), "a4": (24.0, 0)}
        self.assertEqual(labels, expected)

    def test_dataset_name_default_and_override(self) -> None:
        self.assertEqual(self.build().dataset_name, "mgus2")
        self.assertEqual(self.build(dataset_name=None).dataset_name, "mgus2")
        self.assertEqual(self.build(dataset_name="mayo").dataset_name, "mayo")

    def test_custom_config_and_upper_case_header(self) -> None:
        config = self.build().config.model_dump()
        config["tables"]["mgus2"]["file_path"] = "cohort.csv"
        config_path = self.root / "custom.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        header = [name.upper() for name in CSV_HEADER]
        rows = [
            {key.upper(): value for key, value in row.items()} for row in FAKE_COHORT
        ]
        write_csv(self.root, rows, header=header, name="cohort.csv")
        (self.root / "mgus2.csv").unlink()
        dataset = self.build(config_path=str(config_path))
        self.assertEqual(dataset.config.tables["mgus2"].file_path, "cohort.csv")
        frame = dataset.load_table("mgus2").collect()
        self.assertEqual(frame["patient_id"].to_list(), ["a1", "a2", "a3", "a4"])
        self.assertEqual(frame["mgus2/futime"].to_list(), ["60", "35", "15", "130"])

    def test_byte_order_mark_is_accepted(self) -> None:
        path = write_csv(self.root, FAKE_COHORT, header=CSV_HEADER[1:])
        path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
        frame = self.build().load_table("mgus2").collect()
        self.assertEqual(frame["patient_id"].to_list(), ["a1", "a2", "a3", "a4"])

    def test_missing_csv_raises(self) -> None:
        (self.root / "mgus2.csv").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Download mgus2.csv"):
            self.build()

    def test_missing_column_raises(self) -> None:
        for column in ("id", *ATTRIBUTES):
            header = [name for name in CSV_HEADER if name != column]
            write_csv(self.root, FAKE_COHORT, header=header)
            with (
                self.subTest(column=column),
                self.assertRaisesRegex(ValueError, f"lacks columns.*{column}"),
            ):
                self.build()

    def test_duplicate_column_raises(self) -> None:
        for extra in ("hgb", "HGB", "id"):
            write_csv(self.root, FAKE_COHORT, header=[*CSV_HEADER, extra])
            with (
                self.subTest(extra=extra),
                self.assertRaisesRegex(ValueError, "repeats columns"),
            ):
                self.build()

    def test_empty_patient_id_raises(self) -> None:
        for identifier in ("", "  ", None, "NA", "nan"):
            rows = [FAKE_COHORT[0], make_row(id=identifier), FAKE_COHORT[2]]
            write_csv(self.root, rows)
            with (
                self.subTest(identifier=identifier),
                self.assertRaisesRegex(ValueError, "line 3 has no patient id"),
            ):
                self.build()

    def test_blank_line_raises(self) -> None:
        path = write_csv(self.root, FAKE_COHORT[:2])
        with path.open("a", newline="", encoding="utf-8") as stream:
            stream.write("\r\n")
        with self.assertRaisesRegex(ValueError, "no patient id"):
            self.build()

    def test_duplicate_patient_id_raises(self) -> None:
        write_csv(self.root, [*FAKE_COHORT, make_row(id="a2")])
        with self.assertRaisesRegex(ValueError, "repeats patient id a2"):
            self.build()

    def test_other_tables_raise(self) -> None:
        for tables in (["other"], ["mgus2", "other"], []):
            with self.subTest(tables=tables), self.assertRaises(ValueError):
                self.build(tables=tables)

    def test_bad_config_raises(self) -> None:
        packaged = self.build().config.model_dump()
        join = {"file_path": "x.csv", "on": "id", "how": "left", "columns": ["age"]}
        fewer = [name for name in ATTRIBUTES if name != "pstat"]
        no_hgb = [name for name in ATTRIBUTES if name != "hgb"]
        cases: tuple[tuple[dict[str, Any], str], ...] = (
            ({"attributes": fewer}, "lacks attributes.*pstat"),
            ({"attributes": no_hgb}, "lacks attributes.*hgb"),
            ({"patient_id": "rownames"}, "must use id as patient_id"),
            ({"timestamp": "dxyr"}, "no timestamp"),
            ({"join": [join]}, "no join"),
            ({"file_path": "../mgus2.csv"}, "inside root"),
            ({"file_path": str(self.root / "mgus2.csv")}, "inside root"),
            ({"file_path": "/elsewhere/mgus2.csv"}, "inside root"),
        )
        config_path = self.root / "bad.yaml"
        for edit, message in cases:
            config = {
                "version": "1.0",
                "tables": {"mgus2": {**packaged["tables"]["mgus2"], **edit}},
            }
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            with (
                self.subTest(edit=edit),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.build(config_path=str(config_path))
        renamed = {"version": "1.0", "tables": {"cohort": packaged["tables"]["mgus2"]}}
        config_path.write_text(yaml.safe_dump(renamed), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no mgus2 table"):
            self.build(config_path=str(config_path))
        with self.assertRaises(FileNotFoundError):
            self.build(config_path=str(self.root / "absent.yaml"))


class TestCompetingRisksMGUS2(unittest.TestCase):
    """Labels, features and validation on single fabricated patients."""

    def test_task_definition(self) -> None:
        task = CompetingRisksMGUS2()
        self.assertIsInstance(task, BaseTask)
        self.assertEqual(task.task_name, "CompetingRisksMGUS2")
        self.assertEqual(task.input_schema, {"features": "raw", "missing_mask": "raw"})
        self.assertEqual(task.output_schema, {"time": "raw", "event": "raw"})
        self.assertEqual(task.feature_set, "all")
        self.assertFalse(task.death_as_censoring)
        self.assertIsNone(task.max_followup)
        self.assertEqual(task.feature_names, MGUS2_DEMOGRAPHIC + MGUS2_LABORATORY)
        self.assertEqual(task.num_risks, 2)

    def test_options_are_instance_attributes(self) -> None:
        task = CompetingRisksMGUS2(
            "laboratory", death_as_censoring=True, max_followup=60
        )
        stored = vars(task)
        self.assertEqual(stored["feature_set"], "laboratory")
        self.assertIs(stored["death_as_censoring"], True)
        self.assertEqual(stored["max_followup"], 60.0)
        self.assertEqual(stored["feature_names"], MGUS2_LABORATORY)
        self.assertEqual(stored["num_risks"], 1)

    def test_sample_layout(self) -> None:
        samples = CompetingRisksMGUS2()(make_patient(make_row(), patient_id="p7"))
        self.assertEqual(len(samples), 1)
        sample = samples[0]
        expected_keys = {"patient_id", "features", "missing_mask", "time", "event"}
        self.assertEqual(set(sample), expected_keys)
        self.assertEqual(sample["patient_id"], "p7")
        self.assertEqual(len(sample["features"]), 6)
        self.assertEqual(len(sample["missing_mask"]), 6)
        self.assertTrue(all(isinstance(value, float) for value in sample["features"]))
        mask = sample["missing_mask"]
        self.assertTrue(all(isinstance(value, float) for value in mask))
        self.assertIsInstance(sample["time"], float)
        self.assertIsInstance(sample["event"], int)

    def test_censored_label(self) -> None:
        sample = make_sample()
        self.assertEqual((sample["time"], sample["event"]), (60.0, 0))

    def test_progression_label(self) -> None:
        sample = make_sample(ptime="20", pstat="1", futime="20")
        self.assertEqual((sample["time"], sample["event"]), (20.0, 1))

    def test_death_without_progression_label(self) -> None:
        sample = make_sample(ptime="33", futime="33", death="1")
        self.assertEqual((sample["time"], sample["event"]), (33.0, 2))

    def test_labels_without_progression_use_futime(self) -> None:
        died = make_sample(ptime="20", futime="33", death="1")
        self.assertEqual((died["time"], died["event"]), (33.0, 2))
        censored = make_sample(ptime="20", futime="33")
        self.assertEqual((censored["time"], censored["event"]), (33.0, 0))

    def test_progression_followed_by_death_label(self) -> None:
        later = make_sample(ptime="20", pstat="1", futime="35", death="1")
        self.assertEqual((later["time"], later["event"]), (20.0, 1))
        same_month = make_sample(ptime="35", pstat="1", futime="35", death="1")
        self.assertEqual((same_month["time"], same_month["event"]), (35.0, 1))

    def test_feature_sets_select_and_order_columns(self) -> None:
        expected = {
            "all": [70.0, 0.0, 1985.0, 13.5, 1.1, 1.4],
            "demographic": [70.0, 0.0, 1985.0],
            "laboratory": [13.5, 1.1, 1.4],
        }
        self.assertEqual(set(MGUS2_FEATURE_SETS), set(expected))
        for name, values in expected.items():
            with self.subTest(feature_set=name):
                task = CompetingRisksMGUS2(feature_set=name)
                sample = make_sample(task)
                self.assertEqual(task.feature_names, MGUS2_FEATURE_SETS[name])
                self.assertEqual(sample["features"], values)
                self.assertEqual(sample["missing_mask"], [0.0] * len(values))

    def test_sex_encoding(self) -> None:
        position = MGUS2_FEATURE_SETS["all"].index("sex")
        for code, value in (("F", 0.0), ("M", 1.0), (" M ", 1.0)):
            with self.subTest(code=code):
                self.assertEqual(make_sample(sex=code)["features"][position], value)

    def test_missing_values_become_nan_with_mask(self) -> None:
        for column in MGUS2_FEATURE_SETS["all"]:
            position = MGUS2_FEATURE_SETS["all"].index(column)
            expected_mask = [float(index == position) for index in range(6)]
            for marker in MISSING_MARKERS:
                with self.subTest(column=column, marker=marker):
                    sample = make_sample(**{column: marker})
                    self.assertEqual(sample["missing_mask"], expected_mask)
                    flags = [math.isnan(value) for value in sample["features"]]
                    self.assertEqual(flags, [bool(flag) for flag in expected_mask])
        sample = make_sample(hgb="NA", creat=None, mspike="")
        self.assertEqual(sample["missing_mask"], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        self.assertEqual(sample["features"][:3], [70.0, 0.0, 1985.0])

    def test_numbers_and_strings_give_the_same_sample(self) -> None:
        typed = make_sample(
            age=70,
            dxyr=1985,
            hgb=13.5,
            creat=1.1,
            mspike=1.4,
            ptime=60,
            pstat=0,
            futime=60.0,
            death=0,
        )
        self.assertEqual(typed, make_sample())

    def test_death_as_censoring(self) -> None:
        task = CompetingRisksMGUS2(death_as_censoring=True)
        self.assertEqual(task.num_risks, 1)
        cases = (
            ({}, (60.0, 0)),
            ({"ptime": "33", "futime": "33", "death": "1"}, (33.0, 0)),
            ({"ptime": "20", "pstat": "1", "futime": "20"}, (20.0, 1)),
            ({"ptime": "20", "pstat": "1", "futime": "35", "death": "1"}, (20.0, 1)),
        )
        for changes, expected in cases:
            with self.subTest(changes=changes):
                sample = make_sample(task, **changes)
                self.assertEqual((sample["time"], sample["event"]), expected)

    def test_max_followup_censors_longer_times(self) -> None:
        task = CompetingRisksMGUS2(max_followup=24)
        self.assertEqual(task.num_risks, 2)
        cases = (
            ({}, (24.0, 0)),
            ({"ptime": "33", "futime": "33", "death": "1"}, (24.0, 0)),
            ({"ptime": "25", "pstat": "1", "futime": "40"}, (24.0, 0)),
            ({"ptime": "24", "pstat": "1", "futime": "40"}, (24.0, 1)),
            ({"ptime": "24", "futime": "24", "death": "1"}, (24.0, 2)),
            ({"ptime": "10", "futime": "10", "death": "1"}, (10.0, 2)),
            ({"ptime": "10", "futime": "10"}, (10.0, 0)),
        )
        for changes, expected in cases:
            with self.subTest(changes=changes):
                sample = make_sample(task, **changes)
                self.assertEqual((sample["time"], sample["event"]), expected)
                self.assertIsInstance(sample["time"], float)

    def test_max_followup_with_death_as_censoring(self) -> None:
        task = CompetingRisksMGUS2(death_as_censoring=True, max_followup=24.5)
        cases = (
            ({"ptime": "10", "futime": "10", "death": "1"}, (10.0, 0)),
            ({"ptime": "20", "pstat": "1", "futime": "35", "death": "1"}, (20.0, 1)),
            ({"ptime": "30", "pstat": "1", "futime": "35", "death": "1"}, (24.5, 0)),
        )
        for changes, expected in cases:
            with self.subTest(changes=changes):
                sample = make_sample(task, **changes)
                self.assertEqual((sample["time"], sample["event"]), expected)

    def test_invalid_options_raise(self) -> None:
        for feature_set in ("labs", "", "ALL"):
            with self.subTest(feature_set=feature_set), self.assertRaises(ValueError):
                CompetingRisksMGUS2(feature_set=feature_set)
        for limit in (0, -12, float("inf"), float("nan")):
            with self.subTest(max_followup=limit), self.assertRaises(ValueError):
                CompetingRisksMGUS2(max_followup=limit)

    def test_more_than_one_row_raises(self) -> None:
        patient = make_patient(make_row(), make_row(), patient_id="p7")
        with self.assertRaisesRegex(ValueError, "patient p7 has 2 rows"):
            CompetingRisksMGUS2()(patient)

    def test_invalid_sex_raises(self) -> None:
        for code in ("X", "f", "male", "1"):
            with (
                self.subTest(code=code),
                self.assertRaisesRegex(ValueError, "patient p1: sex must be F or M"),
            ):
                make_sample(sex=code)

    def test_invalid_indicators_raise(self) -> None:
        for column in ("pstat", "death"):
            for value in ("2", "-1", "0.5", "NA", None, "yes"):
                with (
                    self.subTest(column=column, value=value),
                    self.assertRaisesRegex(ValueError, f"{column} must be"),
                ):
                    make_sample(**{column: value})

    def test_invalid_times_raise(self) -> None:
        for column in ("ptime", "futime"):
            for value in ("0", "-3", "inf", "nan", "NA", None, "soon"):
                with (
                    self.subTest(column=column, value=value),
                    self.assertRaisesRegex(ValueError, f"{column} must be"),
                ):
                    make_sample(**{column: value})

    def test_progression_time_after_followup_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "ptime 61 is later than futime 60"):
            make_sample(ptime="61", pstat="1")

    def test_invalid_covariates_raise(self) -> None:
        for column in ("age", "dxyr", *MGUS2_LABORATORY):
            for value in ("inf", "-inf", float("inf"), "high"):
                with (
                    self.subTest(column=column, value=value),
                    self.assertRaisesRegex(ValueError, f"{column} must be"),
                ):
                    make_sample(**{column: value})

    def test_patient_without_mgus2_event_gives_no_sample(self) -> None:
        other = pl.DataFrame({"timestamp": [None], "event_type": ["other"]})
        self.assertEqual(CompetingRisksMGUS2()(Patient("empty", other)), [])

    def test_samples_fit_competing_risks_preprocessor(self) -> None:
        task = CompetingRisksMGUS2()
        samples = [
            task(make_patient(row, patient_id=row["id"]))[0] for row in FAKE_COHORT
        ]
        processed = CompetingRisksPreprocessor().fit(samples).transform(samples)
        for before, after in zip(samples, processed):
            self.assertEqual(after["missing_mask"], before["missing_mask"])
            self.assertTrue(all(math.isfinite(value) for value in after["features"]))
            self.assertEqual(after["event"], before["event"])
        self.assertEqual(max(sample["time"] for sample in processed), 1.0)


if __name__ == "__main__":
    unittest.main()
