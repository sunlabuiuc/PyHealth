"""Tests for FraminghamDataset and CompetingRisksFramingham on fabricated exams.

Contributor: Haozhe Zhao (haozhez6).
Paper: Neural Fine-Gray: Monotonic neural networks for competing risks.
https://proceedings.mlr.press/v209/jeanselme23a.html
"""

import csv
import itertools
import math
import tempfile
import unittest
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from pyhealth.data import Patient
from pyhealth.datasets import BaseDataset, FraminghamDataset
from pyhealth.tasks import (
    BaseTask,
    CompetingRisksFramingham,
    CompetingRisksPreprocessor,
)
from pyhealth.tasks.competing_risks_framingham import FRAMINGHAM_FEATURES

FOLLOWUP = ("time", "period", "death", "cvd", "timecvd", "timedth")
ATTRIBUTES = (*FRAMINGHAM_FEATURES, *FOLLOWUP)
CSV_HEADER = (
    "RANDID",
    "SEX",
    "TOTCHOL",
    "AGE",
    "SYSBP",
    "DIABP",
    "CURSMOKE",
    "CIGPDAY",
    "BMI",
    "DIABETES",
    "BPMEDS",
    "HEARTRTE",
    "GLUCOSE",
    "educ",
    "PREVCHD",
    "PREVAP",
    "PREVMI",
    "PREVSTRK",
    "PREVHYP",
    "TIME",
    "PERIOD",
    "HDLC",
    "DEATH",
    "CVD",
    "TIMECVD",
    "TIMEDTH",
)
MISSING_MARKERS = (None, "", " ", "NA", "na", "NaN", "nan", float("nan"))
DEFAULT_FEATURES = {
    "sex": 1.0,
    "cursmoke": 0.0,
    "diabetes": 0.0,
    "bpmeds": 0.0,
    "educ": 2.0,
    "prevchd": 0.0,
    "prevap": 0.0,
    "prevmi": 0.0,
    "prevstrk": 0.0,
    "prevhyp": 0.0,
    "totchol": 210.0,
    "age": 48.0,
    "sysbp": 126.5,
    "diabp": 80.0,
    "cigpday": 0.0,
    "bmi": 25.4,
    "heartrte": 72.0,
    "glucose": 81.0,
}


def make_exam(**changes: Any) -> dict[str, Any]:
    """Build one fabricated exam row.

    Args:
        **changes: Column values that replace the defaults.

    Returns:
        A first exam on day 0 with string values. Unless changed, the
        participant is censored on day 8766.
    """
    row: dict[str, Any] = {
        **{name: f"{value:g}" for name, value in DEFAULT_FEATURES.items()},
        "time": "0",
        "period": "1",
        "death": "0",
        "cvd": "0",
        "timecvd": "8766",
        "timedth": "8766",
    }
    row.update(changes)
    return row


def make_participant(
    randid: str, *exams: Mapping[str, Any], **outcomes: Any
) -> list[dict[str, Any]]:
    """Build the rows of one fabricated participant.

    Args:
        randid: Participant id.
        *exams: Column values of each exam, in row order.
        **outcomes: Outcome columns, repeated on every row.

    Returns:
        One row per exam.
    """
    return [make_exam(randid=randid, **outcomes, **exam) for exam in exams]


FAKE_COHORT = (
    *make_participant(
        "1001",
        {"glucose": ""},
        {"time": "2100", "period": "2", "age": "54", "glucose": "90"},
        {"time": "4300", "period": "3", "age": "60", "glucose": "95"},
    ),
    *make_participant(
        "1002",
        {"sex": "2", "cursmoke": "1", "cigpday": "20"},
        {"time": "2200", "period": "2", "sex": "2", "age": "54"},
        cvd="1",
        timecvd="3000",
        death="1",
        timedth="5000",
    ),
    *make_participant(
        "1003", {"bpmeds": "NA", "age": "66"}, death="1", timecvd="1500", timedth="1500"
    ),
    *make_participant(
        "1004",
        {"prevchd": "1", "bmi": ""},
        {"time": "2150", "period": "2", "prevchd": "1", "bmi": "31.2"},
        cvd="1",
        timecvd="0",
    ),
)
FAKE_IDS = ["1001", "1002", "1003", "1004"]
FAKE_LABELS = {
    "1001": (8767.0, 0),
    "1002": (3001.0, 1),
    "1003": (1501.0, 2),
    "1004": (1.0, 1),
}


def rows_of(randid: str) -> list[dict[str, Any]]:
    """Select the rows of one participant of the fabricated cohort.

    Args:
        randid: Participant id.

    Returns:
        The rows of FAKE_COHORT with this id, in file order.
    """
    return [row for row in FAKE_COHORT if row["randid"] == randid]


def expected_features(**changes: float) -> list[float]:
    """Build the feature vector that the default exam gives.

    Args:
        **changes: Values that replace the defaults, by covariate name.

    Returns:
        The 18 values in the order of FRAMINGHAM_FEATURES.
    """
    return [changes.get(name, value) for name, value in DEFAULT_FEATURES.items()]


def recorded(features: Iterable[float]) -> list[float | None]:
    """Replace NaN by None, so that feature lists compare by value.

    Args:
        features: Feature values of a sample.

    Returns:
        The values with None at the missing positions.
    """
    return [None if math.isnan(value) else value for value in features]


def mask_of(*names: str) -> list[float]:
    """Build a missing mask.

    Args:
        *names: Covariates that are missing.

    Returns:
        1.0 at the positions of the named covariates and 0.0 elsewhere.
    """
    return [float(name in names) for name in FRAMINGHAM_FEATURES]


def make_patient(*rows: Mapping[str, Any], patient_id: str = "p1") -> Patient:
    """Wrap fabricated rows in a Patient the way FraminghamDataset stores them.

    Args:
        *rows: Rows from make_exam, kept in the given order.
        patient_id: Identifier of the participant.

    Returns:
        A Patient with one framingham event per row.
    """
    events = [
        {
            "timestamp": None,
            "event_type": "framingham",
            **{f"framingham/{name}": value for name, value in row.items()},
        }
        for row in rows
    ]
    return Patient(patient_id, pl.DataFrame(events))


def run_task(
    rows: Iterable[Mapping[str, Any]], task: CompetingRisksFramingham | None = None
) -> dict[str, Any]:
    """Run a task on one fabricated participant.

    Args:
        rows: Exam rows of the participant.
        task: Task to run. Defaults to CompetingRisksFramingham().

    Returns:
        The only sample of the participant.
    """
    task = task or CompetingRisksFramingham()
    samples = task(make_patient(*rows))
    assert len(samples) == 1
    return samples[0]


def make_sample(
    task: CompetingRisksFramingham | None = None, **changes: Any
) -> dict[str, Any]:
    """Run a task on a participant with a single fabricated exam.

    Args:
        task: Task to run. Defaults to CompetingRisksFramingham().
        **changes: Column values passed to make_exam.

    Returns:
        The only sample of the participant.
    """
    return run_task([make_exam(**changes)], task)


def label_of(sample: Mapping[str, Any]) -> tuple[float, int]:
    """Read the label of a sample.

    Args:
        sample: Sample returned by the task.

    Returns:
        The time in days and the event code.
    """
    return sample["time"], sample["event"]


def write_csv(
    folder: Path,
    rows: Iterable[Mapping[str, Any]],
    header: Sequence[str] = CSV_HEADER,
    name: str = "framingham.csv",
) -> Path:
    """Write fabricated rows to a CSV file.

    Args:
        folder: Folder that receives the file.
        rows: Rows from make_exam with a ``randid`` entry.
        header: Column names to write. A row is looked up by the lower case
            name, and a column absent from a row is left empty.
        name: File name.

    Returns:
        The path of the written file.
    """
    path = folder / name
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for row in rows:
            writer.writerow([row.get(column.lower(), "") for column in header])
    return path


class TestFraminghamDataset(unittest.TestCase):
    """Loading, parsing and validation of a four participant CSV."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        write_csv(self.root, FAKE_COHORT)

    def build(self, **options: Any) -> FraminghamDataset:
        """Create a dataset on the temporary folder.

        Args:
            **options: Extra arguments of FraminghamDataset.

        Returns:
            A dataset whose cache lives inside the temporary folder.
        """
        return FraminghamDataset(
            str(self.root), cache_dir=self.root / "cache", **options
        )

    def test_inherits_base_dataset_and_uses_packaged_config(self) -> None:
        dataset = self.build()
        self.assertIsInstance(dataset, BaseDataset)
        self.assertEqual(dataset.tables, ["framingham"])
        self.assertEqual(self.build(tables=["framingham"]).tables, ["framingham"])
        table = dataset.config.tables["framingham"]
        self.assertEqual(table.file_path, "framingham.csv")
        self.assertEqual(table.patient_id, "randid")
        self.assertIsNone(table.timestamp)
        self.assertEqual(table.attributes, list(ATTRIBUTES))

    def test_load_table_reads_csv_through_yaml(self) -> None:
        frame = self.build().load_table("framingham").collect()
        self.assertEqual(frame.height, 8)
        owners = ["1001"] * 3 + ["1002"] * 2 + ["1003"] + ["1004"] * 2
        self.assertEqual(frame["patient_id"].to_list(), owners)
        self.assertEqual(frame["event_type"].unique().to_list(), ["framingham"])
        self.assertEqual(frame["timestamp"].null_count(), 8)
        attribute_columns = [name for name in frame.columns if "/" in name]
        expected_columns = [f"framingham/{name}" for name in ATTRIBUTES]
        self.assertEqual(attribute_columns, expected_columns)
        periods = ["1", "2", "3", "1", "2", "1", "1", "2"]
        self.assertEqual(frame["framingham/period"].to_list(), periods)
        first = frame.row(0, named=True)
        self.assertIsNone(first["framingham/glucose"])
        self.assertEqual(first["framingham/sysbp"], "126.5")
        second = frame.row(1, named=True)
        self.assertEqual(second["framingham/time"], "2100")
        self.assertEqual(second["framingham/glucose"], "90")
        self.assertEqual(frame.row(5, named=True)["framingham/bpmeds"], "NA")
        self.assertEqual(frame.row(4, named=True)["framingham/timecvd"], "3000")

    def test_participants_and_exams_are_parsed(self) -> None:
        dataset = self.build()
        self.assertEqual(sorted(dataset.unique_patient_ids), FAKE_IDS)
        patients = {patient.patient_id: patient for patient in dataset.iter_patients()}
        self.assertEqual(sorted(patients), FAKE_IDS)
        exam_counts = {}
        for identifier in FAKE_IDS:
            events = patients[identifier].get_events("framingham")
            exam_counts[identifier] = len(events)
            for event, source in zip(events, rows_of(identifier), strict=True):
                self.assertEqual(event.event_type, "framingham")
                self.assertIsNone(event.timestamp)
                expected = {name: source[name] or None for name in ATTRIBUTES}
                self.assertEqual(dict(event.attr_dict), expected)
        self.assertEqual(exam_counts, {"1001": 3, "1002": 2, "1003": 1, "1004": 2})
        last = dataset.get_patient("1001").get_events("framingham")[-1]
        self.assertEqual((last.period, last.time, last.glucose), ("3", "4300", "95"))
        only = dataset.get_patient("1003").get_events("framingham")[0]
        self.assertEqual(only.bpmeds, "NA")

    def test_set_task_returns_one_sample_per_participant(self) -> None:
        samples = self.build().set_task(CompetingRisksFramingham())
        self.addCleanup(samples.close)
        self.assertEqual(len(samples), 4)
        by_id = {sample["patient_id"]: sample for sample in samples}
        labels = {key: label_of(value) for key, value in by_id.items()}
        self.assertEqual(labels, FAKE_LABELS)
        smoker = expected_features(sex=2.0, cursmoke=1.0, cigpday=20.0)
        self.assertEqual(by_id["1002"]["features"], smoker)
        self.assertEqual(by_id["1002"]["missing_mask"], mask_of())
        no_glucose = recorded(expected_features(glucose=math.nan))
        self.assertEqual(recorded(by_id["1001"]["features"]), no_glucose)
        self.assertEqual(by_id["1001"]["missing_mask"], mask_of("glucose"))
        self.assertEqual(by_id["1003"]["missing_mask"], mask_of("bpmeds"))
        self.assertEqual(by_id["1004"]["missing_mask"], mask_of("bmi"))

    def test_set_task_keeps_task_options_apart(self) -> None:
        dataset = self.build()
        plain = dataset.set_task(CompetingRisksFramingham())
        self.addCleanup(plain.close)
        task = CompetingRisksFramingham(
            fill_from_later_exams=True,
            death_as_censoring=True,
            include_prevalent=False,
        )
        changed = dataset.set_task(task)
        self.addCleanup(changed.close)
        self.assertEqual(len(plain), 4)
        by_id = {sample["patient_id"]: sample for sample in changed}
        labels = {key: label_of(value) for key, value in by_id.items()}
        expected = {"1001": (8767.0, 0), "1002": (3001.0, 1), "1003": (1501.0, 0)}
        self.assertEqual(labels, expected)
        self.assertEqual(by_id["1001"]["features"], expected_features(glucose=90.0))
        self.assertEqual(by_id["1001"]["missing_mask"], mask_of())
        self.assertEqual(by_id["1003"]["missing_mask"], mask_of("bpmeds"))

    def test_dataset_name_default_and_override(self) -> None:
        self.assertEqual(self.build().dataset_name, "framingham")
        self.assertEqual(self.build(dataset_name=None).dataset_name, "framingham")
        self.assertEqual(self.build(dataset_name="fhs").dataset_name, "fhs")

    def test_custom_config_and_lower_case_header(self) -> None:
        config = self.build().config.model_dump()
        config["tables"]["framingham"]["file_path"] = "exams.csv"
        config_path = self.root / "custom.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        header = [name.lower() for name in CSV_HEADER]
        write_csv(self.root, FAKE_COHORT, header=header, name="exams.csv")
        (self.root / "framingham.csv").unlink()
        dataset = self.build(config_path=str(config_path))
        self.assertEqual(dataset.config.tables["framingham"].file_path, "exams.csv")
        frame = dataset.load_table("framingham").collect()
        self.assertEqual(sorted(frame["patient_id"].unique().to_list()), FAKE_IDS)
        days = ["0", "2100", "4300", "0", "2200", "0", "0", "2150"]
        self.assertEqual(frame["framingham/time"].to_list(), days)

    def test_byte_order_mark_is_accepted(self) -> None:
        path = write_csv(self.root, FAKE_COHORT)
        path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
        frame = self.build().load_table("framingham").collect()
        self.assertEqual(sorted(frame["patient_id"].unique().to_list()), FAKE_IDS)

    def test_missing_csv_raises(self) -> None:
        (self.root / "framingham.csv").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Download framingham.csv"):
            self.build()

    def test_missing_column_raises(self) -> None:
        for column in ("randid", *ATTRIBUTES):
            header = [name for name in CSV_HEADER if name.lower() != column]
            write_csv(self.root, FAKE_COHORT, header=header)
            with (
                self.subTest(column=column),
                self.assertRaisesRegex(ValueError, rf"lacks columns: \['{column}'\]"),
            ):
                self.build()

    def test_duplicate_column_raises(self) -> None:
        for extra in ("GLUCOSE", "glucose", "RANDID", "Period"):
            write_csv(self.root, FAKE_COHORT, header=[*CSV_HEADER, extra])
            with (
                self.subTest(extra=extra),
                self.assertRaisesRegex(ValueError, "repeats columns"),
            ):
                self.build()

    def test_empty_participant_id_raises(self) -> None:
        for identifier in ("", "  ", None, "NA", "nan"):
            rows = [FAKE_COHORT[0], make_exam(randid=identifier), FAKE_COHORT[5]]
            write_csv(self.root, rows)
            with (
                self.subTest(identifier=identifier),
                self.assertRaisesRegex(ValueError, "line 3 has no participant id"),
            ):
                self.build()

    def test_empty_exam_period_raises(self) -> None:
        for period in ("", " ", None, "NA", "NaN"):
            rows = [FAKE_COHORT[0], make_exam(randid="1005", period=period)]
            write_csv(self.root, rows)
            with (
                self.subTest(period=period),
                self.assertRaisesRegex(ValueError, "line 3 has no exam period"),
            ):
                self.build()

    def test_blank_line_raises(self) -> None:
        path = write_csv(self.root, FAKE_COHORT[:3])
        with path.open("a", newline="", encoding="utf-8") as stream:
            stream.write("\r\n")
        with self.assertRaisesRegex(ValueError, "line 5 has no participant id"):
            self.build()

    def test_row_that_ends_before_the_period_raises(self) -> None:
        path = write_csv(self.root, FAKE_COHORT[:3])
        with path.open("a", newline="", encoding="utf-8") as stream:
            stream.write("1005,1,210\r\n")
        with self.assertRaisesRegex(ValueError, "line 5 has no exam period"):
            self.build()

    def test_repeated_period_of_a_participant_raises(self) -> None:
        for period in ("2", " 2 "):
            extra = make_exam(randid="1002", period=period, time="2500")
            write_csv(self.root, [*FAKE_COHORT, extra])
            message = "line 10 repeats period 2 of participant 1002"
            with (
                self.subTest(period=period),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.build()

    def test_other_tables_raise(self) -> None:
        for tables in (["other"], ["framingham", "other"], []):
            with self.subTest(tables=tables), self.assertRaises(ValueError):
                self.build(tables=tables)

    def test_bad_config_raises(self) -> None:
        packaged = self.build().config.model_dump()["tables"]["framingham"]
        join = {"file_path": "x.csv", "on": "randid", "how": "left", "columns": []}
        cases: list[tuple[dict[str, Any], str]] = [
            ({"patient_id": "period"}, "must use randid as patient_id"),
            ({"timestamp": "time"}, "no timestamp"),
            ({"join": [join]}, "no join"),
            ({"file_path": "../framingham.csv"}, "inside root"),
            ({"file_path": str(self.root / "framingham.csv")}, "inside root"),
            ({"file_path": "/elsewhere/framingham.csv"}, "inside root"),
        ]
        for column in ("glucose", "sex", *FOLLOWUP):
            fewer = [name for name in ATTRIBUTES if name != column]
            message = rf"lacks attributes: \['{column}'\]"
            cases.append(({"attributes": fewer}, message))
        config_path = self.root / "bad.yaml"
        for edit, message in cases:
            config = {"version": "1.0", "tables": {"framingham": {**packaged, **edit}}}
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            with (
                self.subTest(edit=edit),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.build(config_path=str(config_path))
        renamed = {"version": "1.0", "tables": {"exams": packaged}}
        config_path.write_text(yaml.safe_dump(renamed), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no framingham table"):
            self.build(config_path=str(config_path))
        with self.assertRaises(FileNotFoundError):
            self.build(config_path=str(self.root / "absent.yaml"))


class TestCompetingRisksFramingham(unittest.TestCase):
    """Labels, features and validation on single fabricated participants."""

    def test_task_definition(self) -> None:
        task = CompetingRisksFramingham()
        self.assertIsInstance(task, BaseTask)
        self.assertEqual(task.task_name, "CompetingRisksFramingham")
        self.assertEqual(task.input_schema, {"features": "raw", "missing_mask": "raw"})
        self.assertEqual(task.output_schema, {"time": "raw", "event": "raw"})
        self.assertFalse(task.fill_from_later_exams)
        self.assertFalse(task.death_as_censoring)
        self.assertTrue(task.include_prevalent)
        self.assertEqual(task.feature_names, FRAMINGHAM_FEATURES)
        self.assertEqual(len(task.feature_names), 18)
        self.assertEqual(task.num_risks, 2)

    def test_options_are_instance_attributes(self) -> None:
        task = CompetingRisksFramingham(
            fill_from_later_exams=True,
            death_as_censoring=True,
            include_prevalent=False,
        )
        stored = vars(task)
        self.assertIs(stored["fill_from_later_exams"], True)
        self.assertIs(stored["death_as_censoring"], True)
        self.assertIs(stored["include_prevalent"], False)
        self.assertEqual(stored["feature_names"], FRAMINGHAM_FEATURES)
        self.assertEqual(stored["num_risks"], 1)

    def test_sample_layout(self) -> None:
        patient = make_patient(make_exam(), patient_id="p7")
        samples = CompetingRisksFramingham()(patient)
        self.assertEqual(len(samples), 1)
        sample = samples[0]
        expected_keys = {"patient_id", "features", "missing_mask", "time", "event"}
        self.assertEqual(set(sample), expected_keys)
        self.assertEqual(sample["patient_id"], "p7")
        self.assertEqual(len(sample["features"]), 18)
        self.assertEqual(len(sample["missing_mask"]), 18)
        self.assertTrue(all(isinstance(value, float) for value in sample["features"]))
        mask = sample["missing_mask"]
        self.assertTrue(all(isinstance(value, float) for value in mask))
        self.assertIsInstance(sample["time"], float)
        self.assertIsInstance(sample["event"], int)

    def test_censored_label(self) -> None:
        self.assertEqual(label_of(make_sample()), (8767.0, 0))

    def test_cvd_label(self) -> None:
        sample = make_sample(cvd="1", timecvd="3000")
        self.assertEqual(label_of(sample), (3001.0, 1))

    def test_death_without_cvd_label(self) -> None:
        sample = make_sample(death="1", timecvd="1500", timedth="1500")
        self.assertEqual(label_of(sample), (1501.0, 2))

    def test_labels_without_cvd_use_timedth(self) -> None:
        died = make_sample(death="1", timecvd="900", timedth="1500")
        self.assertEqual(label_of(died), (1501.0, 2))
        censored = make_sample(timecvd="900", timedth="1500")
        self.assertEqual(label_of(censored), (1501.0, 0))

    def test_cvd_followed_by_death_label(self) -> None:
        later = make_sample(cvd="1", timecvd="3000", death="1", timedth="5000")
        self.assertEqual(label_of(later), (3001.0, 1))
        same_day = make_sample(cvd="1", timecvd="5000", death="1", timedth="5000")
        self.assertEqual(label_of(same_day), (5001.0, 1))

    def test_event_on_the_exam_day_gets_one_day(self) -> None:
        cases = (
            ({"cvd": "1", "timecvd": "0"}, (1.0, 1)),
            ({"death": "1", "timecvd": "0", "timedth": "0"}, (1.0, 2)),
            ({"timecvd": "0", "timedth": "0"}, (1.0, 0)),
        )
        for changes, expected in cases:
            with self.subTest(changes=changes):
                self.assertEqual(label_of(make_sample(**changes)), expected)

    def test_time_counts_from_the_baseline_exam(self) -> None:
        cases = (
            ({"cvd": "1", "timecvd": "250"}, (151.0, 1)),
            ({"cvd": "1", "timecvd": "100"}, (1.0, 1)),
            ({"death": "1", "timedth": "400"}, (301.0, 2)),
            ({"timedth": "400"}, (301.0, 0)),
        )
        for outcomes, expected in cases:
            rows = make_participant(
                "1",
                {"time": "100", "period": "2"},
                {"time": "2300", "period": "3"},
                **outcomes,
            )
            with self.subTest(outcomes=outcomes):
                self.assertEqual(label_of(run_task(rows)), expected)

    def test_baseline_is_the_earliest_exam_in_any_row_order(self) -> None:
        rows = make_participant(
            "1",
            {"time": "0", "period": "1", "age": "48", "sysbp": "120"},
            {"time": "2100", "period": "2", "age": "54", "sysbp": "135"},
            {"time": "4300", "period": "3", "age": "60", "sysbp": "150"},
            cvd="1",
            timecvd="3000",
        )
        for order in itertools.permutations(rows):
            periods = [row["period"] for row in order]
            with self.subTest(periods=periods):
                sample = run_task(order)
                self.assertEqual(sample["features"], expected_features(sysbp=120.0))
                self.assertEqual(label_of(sample), (3001.0, 1))

    def test_baseline_follows_time_when_periods_disagree(self) -> None:
        rows = make_participant(
            "1",
            {"time": "2100", "period": "1", "sysbp": "135"},
            {"time": "0", "period": "2", "sysbp": "120"},
            cvd="1",
            timecvd="3000",
        )
        for order in (rows, rows[::-1]):
            with self.subTest(first=order[0]["period"]):
                sample = run_task(order)
                self.assertEqual(sample["features"], expected_features(sysbp=120.0))
                self.assertEqual(label_of(sample), (3001.0, 1))

    def test_period_breaks_a_tie_on_time(self) -> None:
        rows = make_participant(
            "1", {"period": "2", "age": "50"}, {"period": "1", "age": "49"}
        )
        self.assertEqual(run_task(rows)["features"], expected_features(age=49.0))
        rows.reverse()
        self.assertEqual(run_task(rows)["features"], expected_features(age=49.0))

    def test_features_are_the_recorded_baseline_values(self) -> None:
        sample = make_sample()
        self.assertEqual(sample["features"], expected_features())
        self.assertEqual(sample["missing_mask"], mask_of())
        changed = make_sample(sex="2", educ="4", bmi=" 31.25 ", cigpday="43")
        expected = expected_features(sex=2.0, educ=4.0, bmi=31.25, cigpday=43.0)
        self.assertEqual(changed["features"], expected)

    def test_missing_values_become_nan_with_mask(self) -> None:
        for column in FRAMINGHAM_FEATURES:
            expected_mask = mask_of(column)
            for marker in MISSING_MARKERS:
                with self.subTest(column=column, marker=marker):
                    sample = make_sample(**{column: marker})
                    self.assertEqual(sample["missing_mask"], expected_mask)
                    flags = [math.isnan(value) for value in sample["features"]]
                    self.assertEqual(flags, [bool(flag) for flag in expected_mask])
        sample = make_sample(glucose="NA", bpmeds=None, educ="")
        self.assertEqual(sample["missing_mask"], mask_of("glucose", "bpmeds", "educ"))
        nan = math.nan
        expected = expected_features(glucose=nan, bpmeds=nan, educ=nan)
        self.assertEqual(recorded(sample["features"]), recorded(expected))

    def test_default_keeps_to_the_baseline_exam(self) -> None:
        sample = run_task(rows_of("1001"))
        expected = expected_features(glucose=math.nan)
        self.assertEqual(recorded(sample["features"]), recorded(expected))
        self.assertEqual(sample["missing_mask"], mask_of("glucose"))

    def test_fill_takes_the_first_recorded_later_value(self) -> None:
        gaps = {"glucose": "", "bmi": "NA", "totchol": "", "educ": ""}
        second = {**gaps, "time": "2100", "period": "2", "age": "54", "bmi": "27.5"}
        third = {
            **gaps,
            "time": "4300",
            "period": "3",
            "age": "60",
            "glucose": "95",
            "bmi": "28",
            "educ": "3",
        }
        rows = make_participant("1", gaps, second, third)
        task = CompetingRisksFramingham(fill_from_later_exams=True)
        expected = expected_features(glucose=95.0, bmi=27.5, educ=3.0, totchol=math.nan)
        for order in itertools.permutations(rows):
            periods = [row["period"] for row in order]
            with self.subTest(periods=periods):
                sample = run_task(order, task)
                self.assertEqual(recorded(sample["features"]), recorded(expected))
                self.assertEqual(sample["missing_mask"], mask_of("totchol"))

    def test_fill_leaves_a_single_exam_unchanged(self) -> None:
        task = CompetingRisksFramingham(fill_from_later_exams=True)
        sample = make_sample(task, glucose="", educ="NA")
        self.assertEqual(sample["missing_mask"], mask_of("glucose", "educ"))
        self.assertEqual(make_sample(task), make_sample())

    def test_fill_leaves_labels_unchanged(self) -> None:
        task = CompetingRisksFramingham(fill_from_later_exams=True)
        for identifier, expected in FAKE_LABELS.items():
            with self.subTest(identifier=identifier):
                rows = rows_of(identifier)
                self.assertEqual(label_of(run_task(rows, task)), expected)
                self.assertEqual(label_of(run_task(rows)), expected)

    def test_death_as_censoring(self) -> None:
        task = CompetingRisksFramingham(death_as_censoring=True)
        self.assertEqual(task.num_risks, 1)
        both = {"cvd": "1", "timecvd": "3000", "death": "1", "timedth": "5000"}
        cases = (
            ({}, (8767.0, 0)),
            ({"death": "1", "timecvd": "1500", "timedth": "1500"}, (1501.0, 0)),
            ({"cvd": "1", "timecvd": "3000"}, (3001.0, 1)),
            (both, (3001.0, 1)),
        )
        for changes, expected in cases:
            with self.subTest(changes=changes):
                self.assertEqual(label_of(make_sample(task, **changes)), expected)

    def test_prevalent_cvd_can_be_left_out(self) -> None:
        task = CompetingRisksFramingham(include_prevalent=False)
        self.assertEqual(task.num_risks, 2)
        prevalent = make_patient(make_exam(cvd="1", timecvd="0"))
        self.assertEqual(task(prevalent), [])
        self.assertEqual(len(CompetingRisksFramingham()(prevalent)), 1)
        later_baseline = make_exam(time="100", period="2", cvd="1", timecvd="100")
        self.assertEqual(task(make_patient(later_baseline)), [])
        self.assertEqual(task(make_patient(*rows_of("1004"))), [])
        single = CompetingRisksFramingham(
            death_as_censoring=True, include_prevalent=False
        )
        self.assertEqual(single(prevalent), [])

    def test_incident_participants_stay_without_prevalent(self) -> None:
        task = CompetingRisksFramingham(include_prevalent=False)
        cases = (
            ({}, (8767.0, 0)),
            ({"cvd": "1", "timecvd": "1"}, (2.0, 1)),
            ({"timecvd": "0", "timedth": "0"}, (1.0, 0)),
            ({"death": "1", "timecvd": "0", "timedth": "0"}, (1.0, 2)),
            ({"prevchd": "1", "prevmi": "1"}, (8767.0, 0)),
        )
        for changes, expected in cases:
            with self.subTest(changes=changes):
                self.assertEqual(label_of(make_sample(task, **changes)), expected)

    def test_numbers_and_strings_give_the_same_sample(self) -> None:
        typed = make_sample(
            **DEFAULT_FEATURES,
            time=0,
            period=1,
            death=0,
            cvd=0,
            timecvd=8766,
            timedth=8766.0,
        )
        self.assertEqual(typed, make_sample())

    def test_invalid_indicators_raise(self) -> None:
        for column in ("cvd", "death"):
            for value in ("2", "-1", "0.5", "NA", None, "yes"):
                with (
                    self.subTest(column=column, value=value),
                    self.assertRaisesRegex(ValueError, f"{column} must be"),
                ):
                    make_sample(**{column: value})

    def test_invalid_event_times_raise(self) -> None:
        for column in ("timecvd", "timedth"):
            for value in ("inf", "-inf", "nan", "NA", "", None, "soon"):
                with (
                    self.subTest(column=column, value=value),
                    self.assertRaisesRegex(ValueError, f"{column} must be"),
                ):
                    make_sample(**{column: value})

    def test_event_time_before_the_baseline_exam_raises(self) -> None:
        for column in ("timecvd", "timedth"):
            message = f"{column} 99 lies before the baseline exam on day 100"
            with (
                self.subTest(column=column),
                self.assertRaisesRegex(ValueError, message),
            ):
                make_sample(time="100", **{column: "99"})
            with (
                self.subTest(column=column, value="-1"),
                self.assertRaisesRegex(ValueError, f"{column} -1 lies before"),
            ):
                make_sample(**{column: "-1"})

    def test_invalid_exam_day_or_period_raises(self) -> None:
        for column in ("time", "period"):
            for value in ("inf", "nan", "NA", "", None, "later"):
                with (
                    self.subTest(column=column, value=value),
                    self.assertRaisesRegex(ValueError, f"{column} must be"),
                ):
                    make_sample(**{column: value})
                rows = [make_exam(), make_exam(time="2100", period="2")]
                rows[1][column] = value
                with (
                    self.subTest(column=column, value=value, exam="later"),
                    self.assertRaisesRegex(ValueError, f"{column} must be"),
                ):
                    run_task(rows)

    def test_two_exams_with_the_same_period_raise(self) -> None:
        for period in ("2", "2.0", " 2"):
            rows = make_participant(
                "1",
                {},
                {"time": "2100", "period": "2"},
                {"time": "4300", "period": period},
            )
            message = "period 2 occurs in more than one exam"
            with (
                self.subTest(period=period),
                self.assertRaisesRegex(ValueError, message),
            ):
                run_task(rows)

    def test_invalid_covariates_raise(self) -> None:
        for column in FRAMINGHAM_FEATURES:
            for value in ("inf", "-inf", float("inf"), "high"):
                with (
                    self.subTest(column=column, value=value),
                    self.assertRaisesRegex(ValueError, f"{column} must be"),
                ):
                    make_sample(**{column: value})

    def test_invalid_later_covariate_raises_when_it_fills(self) -> None:
        task = CompetingRisksFramingham(fill_from_later_exams=True)
        for value in ("inf", "high"):
            rows = make_participant(
                "1", {"glucose": ""}, {"time": "2100", "period": "2", "glucose": value}
            )
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "glucose must be"),
            ):
                run_task(rows, task)

    def test_errors_name_the_participant(self) -> None:
        patient = make_patient(make_exam(cvd="3"), patient_id="p7")
        message = "Framingham participant p7: cvd must be 0 or 1, got '3'"
        with self.assertRaisesRegex(ValueError, message):
            CompetingRisksFramingham()(patient)

    def test_patient_without_framingham_event_gives_no_sample(self) -> None:
        other = pl.DataFrame({"timestamp": [None], "event_type": ["other"]})
        self.assertEqual(CompetingRisksFramingham()(Patient("empty", other)), [])

    def test_samples_fit_competing_risks_preprocessor(self) -> None:
        for fill in (False, True):
            task = CompetingRisksFramingham(fill_from_later_exams=fill)
            samples = [
                task(make_patient(*rows_of(identifier), patient_id=identifier))[0]
                for identifier in FAKE_IDS
            ]
            processed = CompetingRisksPreprocessor().fit(samples).transform(samples)
            with self.subTest(fill=fill):
                for before, after in zip(samples, processed, strict=True):
                    self.assertEqual(after["patient_id"], before["patient_id"])
                    self.assertEqual(after["missing_mask"], before["missing_mask"])
                    self.assertEqual(len(after["features"]), 18)
                    finite = [math.isfinite(value) for value in after["features"]]
                    self.assertTrue(all(finite))
                    self.assertEqual(after["event"], before["event"])
                self.assertEqual(max(sample["time"] for sample in processed), 1.0)


if __name__ == "__main__":
    unittest.main()
