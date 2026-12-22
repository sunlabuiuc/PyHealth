"""Unit tests for the lossless Record IR (``pyhealth.data.records``)."""

import json
import pickle
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np

from pyhealth.data import (
    Audio,
    Axis,
    Code,
    CodeSet,
    ColumnMeta,
    EventSeries,
    FieldMetadata,
    GraphNode,
    Image,
    LeafNode,
    Numeric,
    Record,
    SeriesNode,
    SetNode,
    Signal,
    SpecializedLeafNode,
    StructNode,
    StructureNode,
    Text,
    Video,
    Volume,
    axes_alignable,
    axis_dimension,
    contains_records,
    convert_axis_values,
    describe_record_shape,
    is_record,
    register_unit,
    unit_to_seconds,
)


class TestAxis(unittest.TestCase):
    def test_defaults_and_to_dict(self):
        self.assertEqual(Axis("admission").unit, None)
        self.assertEqual(
            Axis("icu_admission", "hours").to_dict(),
            {"origin": "icu_admission", "unit": "hours"},
        )
        self.assertEqual(
            Axis("birth").to_dict(), {"origin": "birth", "unit": None}
        )

    def test_frozen(self):
        axis = Axis("admission", "days")
        with self.assertRaises(FrozenInstanceError):
            axis.unit = "hours"  # type: ignore[misc]

    def test_unit_to_seconds_time_units(self):
        self.assertEqual(unit_to_seconds("seconds"), 1.0)
        self.assertEqual(unit_to_seconds("s"), 1.0)
        self.assertEqual(unit_to_seconds("sec"), 1.0)
        self.assertEqual(unit_to_seconds("minutes"), 60.0)
        self.assertEqual(unit_to_seconds("min"), 60.0)
        self.assertEqual(unit_to_seconds("hours"), 3600.0)
        self.assertEqual(unit_to_seconds("h"), 3600.0)
        self.assertEqual(unit_to_seconds("hr"), 3600.0)
        self.assertEqual(unit_to_seconds("days"), 86400.0)
        self.assertEqual(unit_to_seconds("d"), 86400.0)
        self.assertEqual(unit_to_seconds("weeks"), 604800.0)
        self.assertEqual(unit_to_seconds("w"), 604800.0)
        self.assertAlmostEqual(unit_to_seconds("years"), 365.25 * 86400.0)
        self.assertAlmostEqual(unit_to_seconds("y"), 365.25 * 86400.0)
        self.assertAlmostEqual(unit_to_seconds("yr"), 365.25 * 86400.0)

    def test_unit_to_seconds_case_insensitive(self):
        self.assertEqual(unit_to_seconds("HOURS"), 3600.0)
        self.assertEqual(unit_to_seconds("Min"), 60.0)

    def test_unit_to_seconds_rejects_non_time(self):
        for bad in (None, "", "mm", "cm", "m", "hz", "khz", "furlong", "kg"):
            with self.assertRaises(ValueError, msg=f"unit={bad!r}"):
                unit_to_seconds(bad)

    def test_axis_dimension(self):
        self.assertEqual(axis_dimension("hours"), "time")
        self.assertEqual(axis_dimension("H"), "time")
        self.assertEqual(axis_dimension("mm"), "length")
        self.assertEqual(axis_dimension("um"), "length")
        self.assertEqual(axis_dimension("cm"), "length")
        self.assertEqual(axis_dimension("m"), "length")
        self.assertEqual(axis_dimension("hz"), "frequency")
        self.assertEqual(axis_dimension("kHz"), "frequency")
        self.assertIsNone(axis_dimension(None))
        self.assertIsNone(axis_dimension(""))
        self.assertIsNone(axis_dimension("parsecs"))

    def test_axes_alignable(self):
        self.assertTrue(
            axes_alignable(Axis("adm", "hours"), Axis("adm", "minutes"))
        )
        self.assertTrue(
            axes_alignable(Axis("adm", "mm"), Axis("adm", "cm"))
        )
        self.assertTrue(
            axes_alignable(Axis("adm", "hz"), Axis("adm", "khz"))
        )
        # Origin must match exactly, even within one dimension.
        self.assertFalse(
            axes_alignable(Axis("admission", "days"), Axis("birth", "days"))
        )
        # Different dimensions never align.
        self.assertFalse(axes_alignable(Axis("adm", "hours"), Axis("adm", "mm")))
        # Identical (even unregistered) units align.
        self.assertTrue(
            axes_alignable(Axis("adm", "furlong"), Axis("adm", "furlong"))
        )
        self.assertTrue(axes_alignable(Axis("adm"), Axis("adm")))
        self.assertFalse(
            axes_alignable(Axis("adm", "furlong"), Axis("adm", "hours"))
        )

    def test_convert_axis_values_time(self):
        out = convert_axis_values(
            np.array([60.0, 120.0]),
            Axis("adm", "minutes"),
            Axis("adm", "hours"),
        )
        self.assertEqual(out.dtype, np.float64)
        np.testing.assert_allclose(out, [1.0, 2.0])
        # Integer input is promoted to float64.
        out = convert_axis_values(
            np.array([1, 2]), Axis("adm", "days"), Axis("adm", "hours")
        )
        self.assertEqual(out.dtype, np.float64)
        np.testing.assert_allclose(out, [24.0, 48.0])

    def test_convert_axis_values_length_and_frequency(self):
        np.testing.assert_allclose(
            convert_axis_values(
                np.array([10.0]), Axis("x", "mm"), Axis("x", "cm")
            ),
            [1.0],
        )
        np.testing.assert_allclose(
            convert_axis_values(
                np.array([2.0]), Axis("x", "khz"), Axis("x", "hz")
            ),
            [2000.0],
        )

    def test_convert_axis_values_same_unregistered_unit(self):
        out = convert_axis_values(
            np.array([1.5]), Axis("adm", "furlongs"), Axis("adm", "furlongs")
        )
        np.testing.assert_allclose(out, [1.5])

    def test_convert_axis_values_not_alignable(self):
        with self.assertRaises(ValueError):
            convert_axis_values(
                np.array([1.0]), Axis("adm", "hours"), Axis("birth", "hours")
            )
        with self.assertRaises(ValueError):
            convert_axis_values(
                np.array([1.0]), Axis("adm", "hours"), Axis("adm", "mm")
            )

    def test_register_custom_unit(self):
        register_unit("time", "fortnight", 14 * 86400.0)
        self.assertEqual(axis_dimension("Fortnight"), "time")
        self.assertEqual(unit_to_seconds("fortnight"), 14 * 86400.0)
        np.testing.assert_allclose(
            convert_axis_values(
                np.array([1.0]), Axis("adm", "fortnight"), Axis("adm", "days")
            ),
            [14.0],
        )
        # A brand-new dimension works too.
        register_unit("Mass", "KG", 1000.0)
        register_unit("mass", "g", 1.0)
        self.assertEqual(axis_dimension("kg"), "mass")
        self.assertTrue(axes_alignable(Axis("w", "kg"), Axis("w", "G")))

    def test_register_unit_validates(self):
        for bad_factor in (0.0, -1.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                register_unit("time", "badunit", bad_factor)
        with self.assertRaises(ValueError):
            register_unit("", "s", 1.0)
        with self.assertRaises(ValueError):
            register_unit("time", "", 1.0)


class TestFieldMetadata(unittest.TestCase):
    def _metadata(self) -> FieldMetadata:
        return FieldMetadata(
            description="static covariates",
            columns=(
                ColumnMeta(
                    name="age", unit="years", role="age",
                    description="age at admission",
                ),
                ColumnMeta(
                    name="sex", categories={1.0: "male", 0.0: "female"}
                ),
                ColumnMeta(name="height", unit="cm"),
            ),
            axis=Axis("icu_admission", "hours"),
            namespace="MIMIC",
            unit="years",
            role="static",
            extra={"source": "patients", "version": 2},
        )

    def test_defaults(self):
        meta = FieldMetadata()
        self.assertEqual(meta.columns, ())
        self.assertEqual(meta.extra, {})
        self.assertEqual(
            meta.to_dict(),
            {
                "axis": None,
                "columns": [],
                "description": None,
                "extra": {},
                "namespace": None,
                "role": None,
                "unit": None,
            },
        )

    def test_column_meta_to_dict(self):
        col = ColumnMeta(
            name="sex", code="SEX", namespace="MIMIC",
            categories={0.0: "female", 1.0: "male"},
        )
        self.assertEqual(
            col.to_dict(),
            {
                "categories": {"0.0": "female", "1.0": "male"},
                "code": "SEX",
                "description": None,
                "name": "sex",
                "namespace": "MIMIC",
                "role": None,
                "unit": None,
            },
        )

    def test_field_metadata_to_dict_is_json_deterministic(self):
        meta = self._metadata()
        d = meta.to_dict()
        self.assertEqual(d["axis"], {"origin": "icu_admission", "unit": "hours"})
        self.assertEqual(d["columns"][1]["categories"],
                         {"0.0": "female", "1.0": "male"})
        # Full JSON round-trip with sorted keys must not raise and must be
        # stable across repeated calls.
        rendered = json.dumps(d, sort_keys=True)
        self.assertEqual(rendered, json.dumps(meta.to_dict(), sort_keys=True))
        self.assertEqual(json.loads(rendered)["columns"][0]["name"], "age")
        self.assertEqual(
            meta.to_json(),
            json.dumps(meta.to_dict(), sort_keys=True, ensure_ascii=False),
        )

    def test_frozen(self):
        meta = self._metadata()
        with self.assertRaises(FrozenInstanceError):
            meta.unit = "days"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            meta.columns[0].unit = "days"  # type: ignore[misc]


class TestRecordHierarchy(unittest.TestCase):
    def test_isinstance_relationships(self):
        self.assertIsInstance(Numeric(np.array(1.0)), (Record, LeafNode))
        self.assertIsInstance(SetNode([]), (Record, StructureNode))
        self.assertIsInstance(StructNode({}), StructureNode)
        self.assertIsInstance(SeriesNode([]), StructureNode)
        self.assertIsInstance(GraphNode([], []), StructureNode)
        self.assertIsInstance(CodeSet(["a"]), SpecializedLeafNode)
        self.assertIsInstance(
            EventSeries(np.array([1.0]), Axis("adm"), ["a"]),
            SpecializedLeafNode,
        )

    def test_leaf_defaults(self):
        self.assertEqual(Code("I50.9").namespace, None)
        self.assertEqual(Text().text, None)
        self.assertEqual(Text().path, None)
        self.assertIsNone(Image(path="x.png").data)
        self.assertIsNone(Volume(path="x.nii").spacing)
        self.assertIsNone(Video(path="x.mp4").fps)
        self.assertIsNone(Audio(path="x.wav").sampling_rate)
        sig = Signal(data=np.zeros((2, 3)))
        self.assertIsNone(sig.sampling_rate)
        self.assertIsNone(sig.channels)

    def test_series_node_validation(self):
        with self.assertRaises(ValueError):
            SeriesNode(
                [Numeric(np.array(1.0))],
                time=np.array([1.0, 2.0]),
                axis=Axis("adm", "days"),
            )
        # No time: plain ordered sequence, no validation needed.
        node = SeriesNode([Numeric(np.array(1.0))])
        self.assertIsNone(node.time)
        self.assertIsNone(node.axis)

    def test_event_series_validation(self):
        with self.assertRaises(ValueError):
            EventSeries(
                np.array([1.0, 2.0]), Axis("adm", "days"), ["only-one"]
            )
        with self.assertRaises(ValueError):
            EventSeries(
                np.array([1.0]), Axis("adm", "days"), ["a"],
                values=np.array([1.0, 2.0]),
            )

    def test_graph_node_defaults(self):
        graph = GraphNode([Code("C"), Code("O")], [(0, 1)])
        self.assertTrue(graph.directed)
        self.assertEqual(graph.edges, [(0, 1)])

    def test_specialized_leaf_is_abstract(self):
        with self.assertRaises(TypeError):
            SpecializedLeafNode()  # type: ignore[abstract]


class TestExpand(unittest.TestCase):
    def test_codeset_expand(self):
        expanded = CodeSet(codes=["I50.9", "E11.9"], namespace="ICD10CM").expand()
        self.assertIsInstance(expanded, SetNode)
        self.assertEqual(
            [(c.code, c.namespace) for c in expanded.data],
            [("I50.9", "ICD10CM"), ("E11.9", "ICD10CM")],
        )
        self.assertTrue(all(isinstance(c, Code) for c in expanded.data))

    def test_codeset_expand_empty_and_no_namespace(self):
        self.assertEqual(CodeSet([]).expand().data, [])
        expanded = CodeSet(["A"]).expand()
        self.assertIsNone(expanded.data[0].namespace)

    def test_event_series_expand_with_values(self):
        labs = EventSeries(
            time=np.array([1.0, 7.5]),
            axis=Axis("icu_admission", "hours"),
            codes=["50912", "50912"],
            namespace="d_labitems",
            values=np.array([1.2, 1.4]),
        )
        expanded = labs.expand()
        self.assertIsInstance(expanded, SeriesNode)
        self.assertEqual(expanded.axis, Axis("icu_admission", "hours"))
        np.testing.assert_array_equal(expanded.time, [1.0, 7.5])
        first, second = expanded.data
        self.assertIsInstance(first, StructNode)
        self.assertIsInstance(first.data["code"], Code)
        self.assertEqual(first.data["code"].code, "50912")
        self.assertEqual(first.data["code"].namespace, "d_labitems")
        self.assertAlmostEqual(float(second.data["value"].data), 1.4)

    def test_event_series_expand_nan_and_none_values(self):
        with_nan = EventSeries(
            time=np.array([1.0, 2.0]),
            axis=Axis("adm", "days"),
            codes=["A", "B"],
            values=np.array([np.nan, 3.0]),
        ).expand()
        self.assertNotIn("value", with_nan.data[0].data)
        self.assertIn("value", with_nan.data[1].data)
        without = EventSeries(
            time=np.array([1.0]), axis=Axis("adm", "days"), codes=["A"]
        ).expand()
        self.assertNotIn("value", without.data[0].data)


class TestTextLoad(unittest.TestCase):
    def test_load_reads_utf8_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_text("Admitted with chest pain — café.", encoding="utf-8")
            text = Text(path=path)
            self.assertIsNone(text.text)
            text.load()
            self.assertEqual(text.text, "Admitted with chest pain — café.")

    def test_load_accepts_str_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_text("hello", encoding="utf-8")
            text = Text(path=str(path))
            text.load()
            self.assertEqual(text.text, "hello")

    def test_load_noop_when_text_present_or_no_path(self):
        text = Text(path="does-not-exist.txt", text="already here")
        text.load()  # must not touch the file
        self.assertEqual(text.text, "already here")
        empty = Text()
        empty.load()
        self.assertIsNone(empty.text)

    def test_base_leaf_load_is_noop(self):
        image = Image(path="does-not-exist.png")
        image.load()
        self.assertIsNone(image.data)
        Numeric(np.array(1.0)).load()


class TestPickleRoundTrip(unittest.TestCase):
    def _sample_tree(self) -> StructNode:
        return StructNode(
            {
                "static": Numeric(np.array([65.0, 1.0])),
                "visit_codes": CodeSet(["I50.9"], namespace="ICD10CM"),
                "labs": EventSeries(
                    time=np.array([1.0, 2.0]),
                    axis=Axis("icu_admission", "hours"),
                    codes=["HR", "HR"],
                    values=np.array([80.0, np.nan]),
                ),
                "timeline": SeriesNode(
                    [
                        Text(text="note"),
                        Image(path="cxr.png"),
                        Signal(
                            data=np.zeros((2, 4)),
                            sampling_rate=250.0,
                            channels=["V1", "V2"],
                        ),
                    ],
                    time=np.array([0.0, 1.0, 2.0]),
                    axis=Axis("admission", "days"),
                ),
                "graph": GraphNode(
                    [Code("C", "element"), Code("O", "element")],
                    [(0, 1, Code("double", "bond"))],
                    directed=False,
                ),
                "bag": SetNode([Numeric(np.array(1.0)), Audio()]),
                "vol": Volume(path="scan.nii.gz", spacing=(1.0, 1.0, 5.0)),
                "video": Video(data=np.zeros((3, 4, 4))),
            }
        )

    def test_pickle_round_trip(self):
        original = self._sample_tree()
        restored = pickle.loads(pickle.dumps(original))
        self.assertIsInstance(restored, StructNode)
        np.testing.assert_array_equal(
            restored.data["static"].data, [65.0, 1.0]
        )
        self.assertEqual(restored.data["visit_codes"].codes, ["I50.9"])
        np.testing.assert_array_equal(
            restored.data["labs"].values[:1], [80.0]
        )
        self.assertTrue(np.isnan(restored.data["labs"].values[1]))
        self.assertEqual(
            restored.data["timeline"].axis, Axis("admission", "days")
        )
        self.assertEqual(restored.data["timeline"].data[0].text, "note")
        self.assertEqual(
            restored.data["timeline"].data[2].channels, ["V1", "V2"]
        )
        self.assertFalse(restored.data["graph"].directed)
        self.assertEqual(restored.data["vol"].spacing, (1.0, 1.0, 5.0))
        self.assertEqual(restored.data["video"].data.shape, (3, 4, 4))

    def test_pickle_preserves_text_path(self):
        restored = pickle.loads(pickle.dumps(Text(path=Path("a.txt"))))
        self.assertEqual(restored.path, Path("a.txt"))


class TestHelpers(unittest.TestCase):
    def test_is_record(self):
        self.assertTrue(is_record(Numeric(np.array(1.0))))
        self.assertTrue(is_record(StructNode({})))
        self.assertFalse(is_record(np.array(1.0)))
        self.assertFalse(is_record({"a": Numeric(np.array(1.0))}))
        self.assertFalse(is_record(None))

    def test_contains_records(self):
        sample = {
            "dynamic": SeriesNode([Numeric(np.array([1.0]))]),
            "label": 1,
            "name": "p1",
        }
        self.assertTrue(contains_records(sample))
        self.assertTrue(contains_records(sample, keys=["dynamic"]))
        self.assertFalse(contains_records(sample, keys=["label", "name"]))
        self.assertTrue(contains_records(sample, keys="dynamic"))
        self.assertFalse(contains_records({"label": 1}))
        self.assertFalse(contains_records({}, keys=["missing"]))

    def test_contains_records_nested(self):
        sample = {"payload": [1, {"inner": Numeric(np.array(1.0))}]}
        self.assertTrue(contains_records(sample))
        self.assertTrue(contains_records(sample, keys=["payload"]))
        self.assertFalse(contains_records(sample, keys=["other"]))

    def test_describe_record_shape(self):
        shape = describe_record_shape(
            StructNode(
                {
                    "code": Code("50912", "d_labitems"),
                    "value": Numeric(np.array(1.2)),
                }
            )
        )
        self.assertIn("StructNode", shape)
        self.assertIn("code", shape)
        self.assertIn("Code", shape)
        self.assertIn("Numeric", shape)

        series_shape = describe_record_shape(
            SeriesNode(
                [Numeric(np.array([1.0]))],
                time=np.array([2.0]),
                axis=Axis("icu_admission", "hours"),
            )
        )
        self.assertIn("SeriesNode[1]", series_shape)
        self.assertIn("icu_admission", series_shape)
        self.assertIn("hours", series_shape)

        self.assertIn("GraphNode", describe_record_shape(GraphNode([], [])))
        self.assertIn("SetNode[0]", describe_record_shape(SetNode([])))
        self.assertIn(
            "EventSeries",
            describe_record_shape(
                EventSeries(np.array([1.0]), Axis("adm"), ["A"])
            ),
        )
        self.assertIn(
            "CodeSet", describe_record_shape(CodeSet(["A", "B"]))
        )


if __name__ == "__main__":
    unittest.main()
