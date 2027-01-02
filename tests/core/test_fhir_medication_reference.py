"""MedicationRequest.medicationReference -> the code of the referenced Medication."""

import functools
import itertools
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import orjson
import polars as pl
import yaml

from pyhealth.datasets import MIMIC4FHIR
from pyhealth.datasets.base_dataset import SOURCE_ROW
from pyhealth.datasets.fhir import utils
from pyhealth.datasets.fhir.utils import Col, ResourceSpec

LOGGER = "pyhealth.datasets.fhir.utils"
CONFIG = yaml.safe_load(Path(MIMIC4FHIR.DEFAULT_CONFIG_PATH).read_text("utf-8"))
REQUEST_SPEC = utils.load_resource_specs_from_yaml(CONFIG)["MedicationRequest"]


def _token(med_id: str) -> str:
    """The key of a reference that is not resolved."""
    return f"MedicationRequest/reference|{med_id}"


def _concept(system: str | None, code: str | None) -> dict[str, Any]:
    return {"coding": [{"system": system, "code": code}]}


def _medication(med_id: Any, code: Any = None) -> dict[str, Any]:
    return {"resourceType": "Medication", "id": med_id, "code": code}


def _request(request_id: str, reference: Any = None, **fields: Any) -> dict[str, Any]:
    return {
        "resourceType": "MedicationRequest",
        "id": request_id,
        "subject": {"reference": "Patient/p1"},
        "authoredOn": "2020-06-01T11:00:00Z",
        "medicationReference": reference and {"reference": reference},
        **fields,
    }


def _inline(concept: dict[str, Any]) -> dict[str, Any]:
    return _request("", medicationCodeableConcept=concept)


def _write(path: Path, resources: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in resources))


MEDICATIONS = [
    _medication("coded", _concept("ndc", "1")),
    _medication("two", {"coding": [{"system": "ndc", "code": "2"}, {"code": "x"}]}),
    _medication("wrapped", {"concept": _concept("ndc", "3")}),
    _medication("says-unknown", _concept("ndc", "unknown")),
    _medication("no-system", _concept(None, "4")),
    _medication("no-code", {"coding": [{"system": "n"}, {"system": "n", "code": "5"}]}),
    _medication("bad-coding", {"coding": ["text"]}),
    _medication("bad-codings", {"coding": {"system": "ndc", "code": "5"}}),
    _medication("bad-type", {"coding": 6}),
    _medication(None, _concept("ndc", "8")),
    _medication("bad_id", _concept("ndc", "9")),
    _medication("i" * 64, _concept("ndc", "10")),
    _medication("i" * 65, _concept("ndc", "11")),
    _medication("blank-system", _concept(" ", "12")),
    _medication("blank-code", _concept("ndc", "\t")),
    _medication("padded", _concept("ndc", " 13 ")),
]
MIX = {
    **_medication("mix"),
    "ingredient": [{"itemReference": {"reference": "Medication/coded"}}],
}
# (request, expected concept_key)
CASES = [
    (_inline(_concept("name", "Aspirin")), "name|Aspirin"),
    (_inline(_concept("name", " ")), "name| "),
    # An inline code wins, even one that reads like the key of a reference.
    (
        _inline(
            {
                **_concept("MedicationRequest/reference", "x"),
                "reference": "Medication/coded",
            }
        ),
        _token("x"),
    ),
    (_request("", "Medication/coded"), "ndc|1"),
    (_request("", "Medication/two"), "ndc|2"),
    (_request("", "Medication/wrapped"), "ndc|3"),
    (_request("", "Medication/says-unknown"), "ndc|unknown"),
    (_request("", "Medication/no-system"), _token("no-system")),
    (_request("", "Medication/no-code"), _token("no-code")),
    (_request("", "Medication/blank-system"), _token("blank-system")),
    (_request("", "Medication/blank-code"), _token("blank-code")),
    (_request("", "Medication/padded"), "ndc| 13 "),
    (_request("", "Medication/bad-coding"), _token("bad-coding")),
    (_request("", "Medication/bad-codings"), _token("bad-codings")),
    (_request("", "Medication/bad-type"), _token("bad-type")),
    (_request("", "Medication/mix"), _token("mix")),
    (_request("", "Medication/missing"), _token("missing")),
    (_request("", "http://host/fhir/Medication/coded"), _token("coded")),
    (_request("", "Medication/coded/_history/2"), _token("2")),
    (_request("", "Substance/coded"), _token("coded")),
    (_request("", "#coded"), _token("#coded")),
    (_request("", "urn:uuid:coded"), _token("urn:uuid:coded")),
    (_request("", "Medication/None"), _token("None")),
    (_request("", "Medication/bad_id"), _token("bad_id")),
    (_request("", "Medication/" + "i" * 64), "ndc|10"),
    (_request("", "Medication/" + "i" * 65), _token("i" * 65)),
    (_request("", {"reference": "Medication/coded"}), _token("coded")),
]


class TestMIMIC4FHIRMedicationReference(unittest.TestCase):
    """The real loader with its bundled config."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        requests = [{**r, "id": f"r{i}"} for i, (r, _) in enumerate(CASES)]
        files = {
            "Patient": [{"resourceType": "Patient", "id": "p1"}],
            "Medication": MEDICATIONS,
            "MedicationMix": [MIX],
            "MedicationRequest": requests,
        }
        for name, resources in files.items():
            _write(Path(cls.tmp) / "data" / f"Mimic{name}.ndjson", resources)

    def _events(self, globs: list[str]) -> pl.DataFrame:
        # The fixtures are not compressed; the patterns are otherwise the bundled ones.
        ds = MIMIC4FHIR(
            root=f"{self.tmp}/data",
            glob_patterns=[g.removesuffix(".gz") for g in globs],
            cache_dir=self.tmp,
        )
        # Input order within an event type.
        return ds.global_event_df.collect().sort("event_type", SOURCE_ROW)

    def test_resolution_changes_only_concept_keys(self) -> None:
        key = "medication_request/concept_key"
        globs = CONFIG["glob_patterns"]
        events = self._events(globs)
        keys = events.filter(event_type="medication_request")[key].to_list()
        self.assertEqual(len(keys), len(CASES))
        for (request, expected), actual in zip(CASES, keys):
            with self.subTest(request):
                self.assertEqual(actual, expected)

        # Without the Medication files: same events, order and other values.
        lookups = ("**/MimicMedication.ndjson.gz", "**/MimicMedicationMix.ndjson.gz")
        without = self._events([g for g in globs if g not in lookups])
        self.assertNotIn("ndc|1", without[key].to_list())
        self.assertTrue(events.drop(key).equals(without.drop(key)))

    def test_bundled_globs_open_only_the_medication_definitions(self) -> None:
        wanted = ["MimicMedication", "MimicMedicationMix", "MimicMedicationRequest"]
        others = ["MimicMedicationAdministration", "MimicMedicationDispenseED"]
        with tempfile.TemporaryDirectory() as tmp:
            for name in wanted + others:
                _write(Path(tmp) / f"{name}.ndjson.gz", [])
            found = utils.sorted_ndjson_files(Path(tmp), CONFIG["glob_patterns"])
        self.assertEqual(
            [p.name for p in found], [f"{name}.ndjson.gz" for name in wanted]
        )


class TestMedicationReferenceEngine(unittest.TestCase):
    """``stream_fhir_ndjson_to_flat_tables`` with small inputs."""

    def _stream(
        self,
        *files: list[dict[str, Any]],
        specs: dict[str, ResourceSpec] | None = None,
        output_format: str = "parquet",
    ) -> dict[str, pl.DataFrame]:
        """Stream *files* in order; return the content of every output file."""
        with tempfile.TemporaryDirectory() as tmp:
            for i, resources in enumerate(files):
                _write(Path(tmp) / "in" / f"{i}.ndjson", resources)
            utils.stream_fhir_ndjson_to_flat_tables(
                Path(tmp) / "in",
                "*.ndjson",
                Path(tmp) / "out",
                specs or {"MedicationRequest": REQUEST_SPEC},
                output_format,
            )
            return {
                p.name: utils._scan_flat_table(p, output_format).collect()
                for p in (Path(tmp) / "out").iterdir()
            }

    def test_duplicates_and_order(self) -> None:
        """Copies must agree, wherever they are relative to the request."""
        for codes in (["1", "1"], ["1", None], ["1", "2", "1"]):
            expected = "ndc|1" if codes == ["1", "1"] else _token("m")
            resources = [_medication("m", _concept("ndc", code)) for code in codes]
            resources.append(_request("r", "Medication/m"))
            for order in itertools.permutations(resources):
                with self.subTest(codes=codes, order=order):
                    (table,) = self._stream(*[[r] for r in order]).values()
                    self.assertEqual(table["concept_key"].to_list(), [expected])

    def test_reference_stays_on_the_server_of_its_request(self) -> None:
        """The server comes from ``fullUrl``; without one it is the export itself."""
        a, b = "http://a/fhir/", "https://b/"
        medications = [
            (a + "Medication/m", _medication("m", _concept("ndc", "a"))),
            (b + "Medication/m", _medication("m", _concept("ndc", "b"))),
            (None, _medication("m", _concept("ndc", "export"))),
            ("ftp://a/fhir/Medication/m", _medication("m", _concept("ndc", "ftp"))),
            (a + "Medication/only-a", _medication("only-a", _concept("ndc", "1"))),
            (a + "Medication/other", _medication("wrong-url", _concept("ndc", "2"))),
        ]
        cases = [
            (a + "MedicationRequest/r", "m", "ndc|a"),
            (b + "MedicationRequest/r", "m", "ndc|b"),
            (None, "m", "ndc|export"),
            (a + "MedicationRequest/r", "only-a", "ndc|1"),
            (b + "MedicationRequest/r", "only-a", _token("only-a")),
            (None, "only-a", _token("only-a")),
            (a + "MedicationRequest/r", "wrong-url", _token("wrong-url")),
            (a + "MedicationRequest/r", "other", _token("other")),
            # The server is not known.
            ("urn:uuid:r", "m", _token("m")),
            (a + "MedicationRequest/other", "m", _token("m")),
            (a + "Medication/r", "m", _token("m")),
            (a + "MedicationRequest/r/_history/1", "m", _token("m")),
            ("ftp://a/fhir/MedicationRequest/r", "m", _token("m")),
            ("MedicationRequest/r", "m", _token("m")),
            ("", "m", _token("m")),
            (5, "m", _token("m")),
        ]
        requests = [(url, _request("r", f"Medication/{m}")) for url, m, _ in cases]
        entries = [
            {"resource": resource} | ({} if url is None else {"fullUrl": url})
            for url, resource in requests + medications
        ]
        for name, lines in (("bundle", [{"entry": entries}]), ("wrappers", entries)):
            (table,) = self._stream(lines).values()
            keys = table["concept_key"].to_list()
            self.assertEqual(len(keys), len(cases))
            for case, actual in zip(cases, keys):
                with self.subTest(name, case=case):
                    self.assertEqual(actual, case[-1])

    def test_formats_keep_rows_order_and_schema(self) -> None:
        requests = [
            _request("r0", "Medication/m"),
            _request('r1 "quoted",\ttab\nline \u2028\U0001f600', authoredOn=None),
            _request("r2", "Medication/m"),
        ]
        expected = pl.DataFrame(
            {
                "patient_id": ["p1"] * 3,
                "resource_id": [r["id"] for r in requests],
                "encounter_id": pl.Series([None] * 3, dtype=pl.String),
                "event_time": [r["authoredOn"] for r in requests],
                "concept_key": ["ndc|1", None, "ndc|1"],
            }
        )
        # Two rows a batch, so that the rows cross batches.
        writer = functools.partial(utils._BufferedTableWriter, batch_size=2)
        with patch.object(utils, "_BufferedTableWriter", writer):
            for fmt in utils.SUPPORTED_OUTPUT_FORMATS:
                with self.subTest(fmt):
                    medication = _medication("m", _concept("ndc", "1"))
                    tables = self._stream(requests, [medication], output_format=fmt)
                    self.assertEqual(list(tables), [f"medication_request.{fmt}"])
                    self.assertTrue(tables.popitem()[1].equals(expected))

    def test_failed_spool_close_does_not_hide_a_read_error(self) -> None:
        def fail(path: Path):
            yield _request("r", "Medication/m")
            raise ValueError("read error")

        spool = Mock()
        spool.close.side_effect = OSError("disk full")
        with (
            patch.object(utils.tempfile, "TemporaryFile", lambda dir: spool),
            patch.object(utils, "iter_ndjson_objects", fail),
            self.assertRaisesRegex(ValueError, "read error"),
        ):
            self._stream([_request("r", "Medication/m")])

    def test_truncated_spool_raises(self) -> None:
        """Missing spool records are an error, not fewer rows."""
        with patch.object(utils.pickle, "dump"), self.assertRaises(EOFError):
            self._stream([_request("r", "Medication/m")])

    def test_custom_specs(self) -> None:
        """Two ``med_concept`` columns, a shared table and a Medication table."""
        row_id = Col(("id",))
        specs = {
            "MedicationDispense": ResourceSpec(
                "events",
                {
                    "id": row_id,
                    "key": Col(("given",), "med_concept", required=True),
                    "ordered": Col(("ordered",), "med_concept"),
                },
            ),
            "Condition": ResourceSpec(
                "events",
                {"id": row_id, "key": Col(("code",), "coding_key"), "ordered": row_id},
            ),
            "Medication": ResourceSpec("medication", {"id": row_id}),
        }
        coded, missing = {"reference": "Medication/m"}, {"reference": "Medication/x"}
        condition = {"resourceType": "Condition", "code": _concept("icd", "I10")}
        dispense = {"resourceType": "MedicationDispense"}
        tables = self._stream(
            [
                {**condition, "id": "0"},
                {**dispense, "id": "1", "given": coded, "ordered": missing},
                {**condition, "id": "2"},
                {**dispense, "id": "3", "given": missing, "ordered": coded},
                {**dispense, "id": "dropped", "ordered": coded},
                _medication("m", _concept("ndc", "1")),
            ],
            specs=specs,
        )
        self.assertEqual(
            tables["events.parquet"].rows(),
            [
                ("0", "icd|I10", "0"),
                ("1", "ndc|1", _token("x")),
                ("2", "icd|I10", "2"),
                ("3", _token("x"), "ndc|1"),
            ],
        )
        self.assertEqual(tables["medication.parquet"].rows(), [("m",)])

    def test_log_counts_each_outcome(self) -> None:
        requests = [
            _inline(_concept("name", "Aspirin")),
            _request("", medicationReference={"display": "Aspirin"}),
            *[_request("", "Medication/coded")] * 2,
            *[_request("", "Medication/mix")] * 3,
            *[_request("", "Medication/gone")] * 4,
            *[_request("", "Medication/twice")] * 5,
            *[_request("", "Medication/gone/_history/2")] * 4,
            _request("", "Substance/coded"),
            {"fullUrl": "urn:uuid:r", "resource": _request("", "Medication/coded")},
        ]
        twice = [_medication("twice", _concept("ndc", code)) for code in "12"]
        # The last spec of a table sets its columns, so "extra" is not in the output.
        columns = REQUEST_SPEC.columns
        extra = {**columns, "extra": columns["concept_key"]}
        specs = {
            "MedicationRequest": ResourceSpec(REQUEST_SPEC.table, extra),
            "Other": REQUEST_SPEC,
        }
        with self.assertLogs(LOGGER, level="INFO") as logs:
            self._stream([*requests, MEDICATIONS[0], MIX, *twice], specs=specs)
        _, summary, missing, conflicting = logs.output
        self.assertRegex(summary, r"^INFO.* 2 resolved.* 3 to .* 6 in an unsupported")
        self.assertRegex(missing, r"^WARNING.* 4 medication .* not in the input")
        self.assertRegex(conflicting, r"^WARNING.* 5 medication .* disagree")
        # No identifiers.
        self.assertNotRegex("".join(logs.output), "coded|mix|gone|twice")


if __name__ == "__main__":
    unittest.main()
