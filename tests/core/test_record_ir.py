"""Unit tests for the lossless Record IR (``pyhealth.data.records``)."""

import pickle
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np

import pyhealth.data as data_module
import pyhealth.data.records as records_module
from pyhealth.data import (
    Audio,
    Code,
    CodeSet,
    ColumnSpec,
    EventSeries,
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
    parse_label_unit,
    register_unit,
    unit_to_seconds,
)


class TestRemovedNames(unittest.TestCase):
    def test_removed_classes_are_not_exported(self):
        for name in ("Axis", "ColumnMeta", "FieldMetadata"):
            self.assertFalse(hasattr(data_module, name), name)


class TestParseLabelUnit(unittest.TestCase):
    def test_with_unit(self):
        self.assertEqual(
            parse_label_unit("heart_rate [bpm]"), ("heart_rate", "bpm")
        )
        self.assertEqual(
            parse_label_unit("icu_admission [hours]"),
            ("icu_admission", "hours"),
        )
        self.assertEqual(
            parse_label_unit("lung_apex [mm]"), ("lung_apex", "mm")
        )

    def test_colon_in_name_does_not_collide(self):
        # Only the trailing "[unit]" is a unit; ":" is ordinary name text.
        self.assertEqual(
            parse_label_unit("LOINC:8867-4 [bpm]"), ("LOINC:8867-4", "bpm")
        )
        self.assertEqual(parse_label_unit("LOINC:8867-4"), ("LOINC:8867-4", None))
        self.assertEqual(
            parse_label_unit("a:b:c [mm]"), ("a:b:c", "mm")
        )

    def test_without_unit(self):
        self.assertEqual(parse_label_unit("gcs_total"), ("gcs_total", None))
        self.assertEqual(parse_label_unit("slice_index"), ("slice_index", None))

    def test_whitespace_is_stripped(self):
        self.assertEqual(
            parse_label_unit("  heart_rate [ bpm ]  "), ("heart_rate", "bpm")
        )
        self.assertEqual(parse_label_unit("  gcs_total "), ("gcs_total", None))

    def test_empty_brackets_treated_as_no_unit(self):
        self.assertEqual(parse_label_unit("foo []"), ("foo []", None))
        self.assertEqual(parse_label_unit("foo [ ]"), ("foo [ ]", None))

    def test_non_trailing_brackets_are_not_units(self):
        self.assertEqual(
            parse_label_unit("foo [bpm] per minute"),
            ("foo [bpm] per minute", None),
        )
        self.assertEqual(parse_label_unit("[bpm]"), ("[bpm]", None))


class TestColumnSpec(unittest.TestCase):
    def test_names_units_and_len(self):
        spec = ColumnSpec(
            ("heart_rate [bpm]", "LOINC:8867-4 [bpm]", "gcs_total")
        )
        self.assertEqual(
            spec.columns,
            ("heart_rate [bpm]", "LOINC:8867-4 [bpm]", "gcs_total"),
        )
        self.assertEqual(
            spec.names, ("heart_rate", "LOINC:8867-4", "gcs_total")
        )
        self.assertEqual(spec.units, ("bpm", "bpm", None))
        self.assertEqual(len(spec), 3)

    def test_single_column(self):
        spec = ColumnSpec(("age [years]",))
        self.assertEqual(len(spec), 1)
        self.assertEqual(spec.names, ("age",))
        self.assertEqual(spec.units, ("years",))

    def test_list_is_coerced_to_tuple(self):
        spec = ColumnSpec(["a [m]", "b"])  # type: ignore[arg-type]
        self.assertEqual(spec.columns, ("a [m]", "b"))
        self.assertIsInstance(spec.columns, tuple)

    def test_validation(self):
        for bad in ((), ("",), ("   ",), ("ok", ""), (1,), (None,), None, "heart_rate"):
            with self.assertRaises(ValueError, msg=f"columns={bad!r}"):
                ColumnSpec(bad)  # type: ignore[arg-type]

    def test_frozen(self):
        spec = ColumnSpec(("age [years]",))
        with self.assertRaises(FrozenInstanceError):
            spec.columns = ("other",)  # type: ignore[misc]


class TestAxisStrings(unittest.TestCase):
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

    def test_axes_alignable_plain_strings(self):
        self.assertTrue(
            axes_alignable("icu_admission [hours]", "icu_admission [minutes]")
        )
        self.assertTrue(
            axes_alignable("lung_apex [mm]", "lung_apex [cm]")
        )
        self.assertTrue(axes_alignable("adm [hz]", "adm [khz]"))
        # Origin must match exactly, even within one dimension.
        self.assertFalse(
            axes_alignable("admission [days]", "birth [days]")
        )
        # Different dimensions never align.
        self.assertFalse(axes_alignable("adm [hours]", "adm [mm]"))
        # Identical (even unregistered) units align; no unit aligns too.
        self.assertTrue(axes_alignable("adm [furlong]", "adm [furlong]"))
        self.assertTrue(axes_alignable("adm", "adm"))
        self.assertFalse(axes_alignable("adm [furlong]", "adm [hours]"))
        self.assertFalse(axes_alignable("adm", "adm [hours]"))

    def test_convert_axis_values_time(self):
        out = convert_axis_values(
            np.array([60.0, 120.0]),
            "icu_admission [minutes]",
            "icu_admission [hours]",
        )
        self.assertEqual(out.dtype, np.float64)
        np.testing.assert_allclose(out, [1.0, 2.0])
        # Integer input is promoted to float64.
        out = convert_axis_values(
            np.array([1, 2]), "adm [days]", "adm [hours]"
        )
        self.assertEqual(out.dtype, np.float64)
        np.testing.assert_allclose(out, [24.0, 48.0])

    def test_convert_axis_values_length_and_frequency(self):
        np.testing.assert_allclose(
            convert_axis_values(
                np.array([10.0]), "lung_apex [mm]", "lung_apex [cm]"
            ),
            [1.0],
        )
        np.testing.assert_allclose(
            convert_axis_values(
                np.array([2.0]), "x [khz]", "x [hz]"
            ),
            [2000.0],
        )

    def test_convert_axis_values_same_unregistered_unit(self):
        out = convert_axis_values(
            np.array([1.5]), "adm [furlongs]", "adm [furlongs]"
        )
        np.testing.assert_allclose(out, [1.5])

    def test_convert_axis_values_not_alignable(self):
        with self.assertRaises(ValueError):
            convert_axis_values(
                np.array([1.0]), "adm [hours]", "birth [hours]"
            )
        with self.assertRaises(ValueError):
            convert_axis_values(
                np.array([1.0]), "adm [hours]", "adm [mm]"
            )

    def test_register_custom_unit(self):
        register_unit("time", "fortnight", 14 * 86400.0)
        self.assertEqual(axis_dimension("Fortnight"), "time")
        self.assertEqual(unit_to_seconds("fortnight"), 14 * 86400.0)
        np.testing.assert_allclose(
            convert_axis_values(
                np.array([1.0]), "adm [fortnight]", "adm [days]"
            ),
            [14.0],
        )
        # A brand-new dimension works too.
        register_unit("Mass", "KG", 1000.0)
        register_unit("mass", "g", 1.0)
        self.assertEqual(axis_dimension("kg"), "mass")
        self.assertTrue(axes_alignable("w [kg]", "w [G]"))

    def test_register_custom_genomic_dimension(self):
        register_unit("genomic", "bp", 1.0)
        register_unit("genomic", "kb", 1000.0)
        self.assertEqual(axis_dimension("kb"), "genomic")
        self.assertTrue(
            axes_alignable(
                "genomic_position [bp]", "genomic_position [kb]"
            )
        )
        np.testing.assert_allclose(
            convert_axis_values(
                np.array([2000.0]),
                "genomic_position [bp]",
                "genomic_position [kb]",
            ),
            [2.0],
        )
        # Identical custom unit strings align even without registration.
        self.assertTrue(
            axes_alignable("pos [genomic]", "pos [genomic]")
        )

    def test_register_unit_validates(self):
        for bad_factor in (0.0, -1.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                register_unit("time", "badunit", bad_factor)
        with self.assertRaises(ValueError):
            register_unit("", "s", 1.0)
        with self.assertRaises(ValueError):
            register_unit("time", "", 1.0)


class TestNumericSpec(unittest.TestCase):
    def test_default_spec_is_none(self):
        self.assertIsNone(Numeric(np.array(1.0)).spec)

    def test_scalar_requires_single_column(self):
        numeric = Numeric(
            np.array(72.0), spec=ColumnSpec(("LOINC:8867-4 [bpm]",))
        )
        self.assertEqual(numeric.spec.names, ("LOINC:8867-4",))
        self.assertEqual(numeric.spec.units, ("bpm",))
        with self.assertRaises(ValueError):
            Numeric(
                np.array(72.0),
                spec=ColumnSpec(("heart_rate [bpm]", "spo2 [%]")),
            )

    def test_vector_requires_matching_last_axis(self):
        spec = ColumnSpec(("heart_rate [bpm]", "respiratory_rate"))
        Numeric(np.array([70.0, 16.0]), spec=spec)
        # Only the last axis is checked: (rows, columns) also works.
        Numeric(np.zeros((4, 2)), spec=spec)
        with self.assertRaises(ValueError):
            Numeric(np.array([70.0]), spec=spec)
        with self.assertRaises(ValueError):
            Numeric(np.zeros((2, 3)), spec=spec)

    def test_no_spec_allows_any_shape(self):
        Numeric(np.array(1.0))
        Numeric(np.array([1.0, 2.0, 3.0]))
        Numeric(np.zeros((2, 3)))

    def test_wrong_spec_type(self):
        with self.assertRaises(TypeError):
            Numeric(np.array(1.0), spec=("age [years]",))  # type: ignore[arg-type]

    def test_heterogeneous_specs_in_same_series(self):
        series = SeriesNode(
            [
                Numeric(
                    np.array(72.0),
                    spec=ColumnSpec(("LOINC:8867-4 [bpm]",)),
                ),
                Numeric(
                    np.array([70.0, 16.0]),
                    spec=ColumnSpec(
                        ("heart_rate [bpm]", "respiratory_rate [/min]")
                    ),
                ),
                Numeric(np.array([1.0, 2.0, 3.0])),
                Numeric(np.array(9.0), spec=ColumnSpec(("gcs_total",))),
            ],
            time=np.array([0.0, 1.0, 2.0, 3.0]),
            axis="icu_admission [hours]",
        )
        self.assertEqual(series.axis, "icu_admission [hours]")
        self.assertEqual(series.data[0].spec.units, ("bpm",))
        self.assertEqual(
            series.data[1].spec.names, ("heart_rate", "respiratory_rate")
        )
        self.assertIsNone(series.data[2].spec)
        self.assertEqual(series.data[3].spec.units, (None,))


class TestRecordHierarchy(unittest.TestCase):
    def test_isinstance_relationships(self):
        self.assertIsInstance(Numeric(np.array(1.0)), (Record, LeafNode))
        self.assertIsInstance(SetNode([]), (Record, StructureNode))
        self.assertIsInstance(StructNode({}), StructureNode)
        self.assertIsInstance(SeriesNode([]), StructureNode)
        self.assertIsInstance(GraphNode([], []), StructureNode)
        self.assertIsInstance(CodeSet(["a"]), SpecializedLeafNode)
        self.assertIsInstance(
            EventSeries(np.array([1.0]), "adm", ["a"]),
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
                axis="adm [days]",
            )
        # No time: plain ordered sequence, no validation needed.
        node = SeriesNode([Numeric(np.array(1.0))])
        self.assertIsNone(node.time)
        self.assertIsNone(node.axis)

    def test_event_series_validation(self):
        with self.assertRaises(ValueError):
            EventSeries(np.array([1.0, 2.0]), "adm [days]", ["only-one"])
        with self.assertRaises(ValueError):
            EventSeries(
                np.array([1.0]), "adm [days]", ["a"],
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
            axis="icu_admission [hours]",
            codes=["50912", "50912"],
            namespace="d_labitems",
            values=np.array([1.2, 1.4]),
        )
        expanded = labs.expand()
        self.assertIsInstance(expanded, SeriesNode)
        self.assertEqual(expanded.axis, "icu_admission [hours]")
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
            axis="adm [days]",
            codes=["A", "B"],
            values=np.array([np.nan, 3.0]),
        ).expand()
        self.assertNotIn("value", with_nan.data[0].data)
        self.assertIn("value", with_nan.data[1].data)
        without = EventSeries(
            time=np.array([1.0]), axis="adm [days]", codes=["A"]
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
        # LeafNode's own load (inherited by e.g. Code/Numeric) is a no-op;
        # Image/Volume/Video/Audio/Signal override it (see TestMultimodalLoad).
        Code("I50.9").load()
        Numeric(np.array(1.0)).load()


class TestPickleRoundTrip(unittest.TestCase):
    def _sample_tree(self) -> StructNode:
        return StructNode(
            {
                "static": Numeric(
                    np.array([65.0, 1.0]),
                    spec=ColumnSpec(("age [years]", "sex")),
                ),
                "visit_codes": CodeSet(["I50.9"], namespace="ICD10CM"),
                "labs": EventSeries(
                    time=np.array([1.0, 2.0]),
                    axis="icu_admission [hours]",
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
                    axis="admission [days]",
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
        self.assertEqual(
            restored.data["static"].spec,
            ColumnSpec(("age [years]", "sex")),
        )
        self.assertEqual(restored.data["static"].spec.names, ("age", "sex"))
        self.assertEqual(restored.data["static"].spec.units, ("years", None))
        self.assertEqual(restored.data["visit_codes"].codes, ["I50.9"])
        np.testing.assert_array_equal(
            restored.data["labs"].values[:1], [80.0]
        )
        self.assertTrue(np.isnan(restored.data["labs"].values[1]))
        self.assertEqual(
            restored.data["timeline"].axis, "admission [days]"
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

    def test_pickle_memoizes_shared_spec_and_axis(self):
        # One shared spec/axis object referenced twice must stay one object
        # after a round trip (pickle memoization), not two copies.
        spec = ColumnSpec(("heart_rate [bpm]",))
        prefix = "icu_"
        axis = f"{prefix}admission [hours]"
        tree = StructNode(
            {
                "first": Numeric(np.array(70.0), spec=spec),
                "second": Numeric(np.array(80.0), spec=spec),
                "labs": EventSeries(
                    time=np.array([1.0]), axis=axis, codes=["HR"]
                ),
                "timeline": SeriesNode(
                    [Numeric(np.array(1.0))],
                    time=np.array([1.0]),
                    axis=axis,
                ),
            }
        )
        restored = pickle.loads(pickle.dumps(tree))
        self.assertIs(restored.data["first"].spec, restored.data["second"].spec)
        self.assertIs(restored.data["labs"].axis, restored.data["timeline"].axis)
        self.assertEqual(
            restored.data["first"].spec.columns, ("heart_rate [bpm]",)
        )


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
                axis="icu_admission [hours]",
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
                EventSeries(np.array([1.0]), "adm", ["A"])
            ),
        )
        self.assertIn(
            "CodeSet", describe_record_shape(CodeSet(["A", "B"]))
        )


class TestNumericCoercion(unittest.TestCase):
    def test_list_is_coerced_to_ndarray(self):
        numeric = Numeric([1.0, 2.0])
        self.assertIsInstance(numeric.data, np.ndarray)
        np.testing.assert_array_equal(numeric.data, [1.0, 2.0])
        self.assertEqual(
            describe_record_shape(numeric),
            "Numeric(shape=(2,), dtype=float64)",
        )

    def test_scalar_is_coerced_to_zero_dim_ndarray(self):
        numeric = Numeric(65.0)
        self.assertIsInstance(numeric.data, np.ndarray)
        self.assertEqual(numeric.data.shape, ())
        self.assertEqual(float(numeric.data), 65.0)
        self.assertEqual(
            describe_record_shape(numeric),
            "Numeric(shape=(), dtype=float64)",
        )
        self.assertEqual(Numeric(65).data.shape, ())

    def test_ndarray_is_not_copied(self):
        arr = np.array([1.0, 2.0])
        self.assertIs(Numeric(arr).data, arr)

    def test_spec_validation_uses_coerced_data(self):
        Numeric([70.0, 16.0], spec=ColumnSpec(("hr [bpm]", "rr")))
        Numeric(65.0, spec=ColumnSpec(("age [years]",)))
        with self.assertRaises(ValueError):
            Numeric([70.0], spec=ColumnSpec(("hr [bpm]", "rr")))
        with self.assertRaises(ValueError):
            Numeric(65.0, spec=ColumnSpec(("age [years]", "sex")))


class TestRegisterUnitConflict(unittest.TestCase):
    """Conflict protection for register_unit; always cleans the registry."""

    _UNIT = "zzcontract_tick_xyz"
    _DIM = "zzcontract_time_xyz"
    _OTHER_DIM = "zzcontract_length_xyz"

    def _cleanup(self):
        for dim in (self._DIM, self._OTHER_DIM):
            units = records_module._UNIT_REGISTRY.get(dim)
            if units is not None:
                units.pop(self._UNIT, None)
                if not units:
                    records_module._UNIT_REGISTRY.pop(dim, None)

    def test_idempotent_same_dimension_and_factor(self):
        self._cleanup()
        try:
            register_unit(self._DIM, self._UNIT, 2.0)
            register_unit(self._DIM, self._UNIT, 2.0)  # no-op, no error
            # Case-insensitive dimension/unit are the same registration.
            register_unit(self._DIM.upper(), self._UNIT.upper(), 2.0)
            register_unit(self._DIM, self._UNIT, 2.0, override=True)
            self.assertEqual(axis_dimension(self._UNIT), self._DIM)
            self.assertEqual(
                records_module._UNIT_REGISTRY[self._DIM][self._UNIT], 2.0
            )
        finally:
            self._cleanup()

    def test_different_factor_same_dimension_raises(self):
        self._cleanup()
        try:
            register_unit(self._DIM, self._UNIT, 2.0)
            with self.assertRaises(ValueError) as ctx:
                register_unit(self._DIM, self._UNIT, 3.0)
            message = str(ctx.exception)
            self.assertIn(self._DIM, message)
            self.assertIn("2.0", message)
            self.assertIn("override=True", message)
            # Registry is unchanged after the rejected registration.
            self.assertEqual(
                records_module._UNIT_REGISTRY[self._DIM][self._UNIT], 2.0
            )
        finally:
            self._cleanup()

    def test_different_dimension_same_factor_raises(self):
        self._cleanup()
        try:
            register_unit(self._DIM, self._UNIT, 2.0)
            with self.assertRaises(ValueError) as ctx:
                register_unit(self._OTHER_DIM, self._UNIT, 2.0)
            message = str(ctx.exception)
            self.assertIn(self._DIM, message)
            self.assertIn("override=True", message)
            self.assertNotIn(
                self._UNIT,
                records_module._UNIT_REGISTRY.get(self._OTHER_DIM, {}),
            )
        finally:
            self._cleanup()

    def test_different_dimension_and_factor_raises(self):
        self._cleanup()
        try:
            register_unit(self._DIM, self._UNIT, 2.0)
            with self.assertRaises(ValueError):
                register_unit(self._OTHER_DIM, self._UNIT, 9.0)
            self.assertEqual(axis_dimension(self._UNIT), self._DIM)
        finally:
            self._cleanup()

    def test_override_different_factor_same_dimension(self):
        self._cleanup()
        try:
            register_unit(self._DIM, self._UNIT, 2.0)
            register_unit(self._DIM, self._UNIT, 3.0, override=True)
            self.assertEqual(
                records_module._UNIT_REGISTRY[self._DIM][self._UNIT], 3.0
            )
            self.assertEqual(axis_dimension(self._UNIT), self._DIM)
        finally:
            self._cleanup()

    def test_override_moves_between_dimensions(self):
        self._cleanup()
        try:
            register_unit(self._DIM, self._UNIT, 2.0)
            register_unit(self._OTHER_DIM, self._UNIT, 5.0, override=True)
            self.assertEqual(axis_dimension(self._UNIT), self._OTHER_DIM)
            self.assertNotIn(
                self._UNIT, records_module._UNIT_REGISTRY.get(self._DIM, {})
            )
            self.assertEqual(
                records_module._UNIT_REGISTRY[self._OTHER_DIM][self._UNIT],
                5.0,
            )
        finally:
            self._cleanup()

    def test_override_for_new_unit_registers_normally(self):
        self._cleanup()
        try:
            register_unit(self._DIM, self._UNIT, 4.0, override=True)
            self.assertEqual(axis_dimension(self._UNIT), self._DIM)
        finally:
            self._cleanup()

    def test_builtin_unit_conflicts_without_polluting_registry(self):
        # 's' is time with factor 1.0: identical re-register is a no-op,
        # any conflicting registration raises and must not mutate it.
        register_unit("time", "s", 1.0)
        with self.assertRaises(ValueError) as ctx:
            register_unit("time", "s", 999.0)
        self.assertIn("'time'", str(ctx.exception))
        self.assertIn("1.0", str(ctx.exception))
        with self.assertRaises(ValueError):
            register_unit("length", "s", 1.0)
        self.assertEqual(unit_to_seconds("s"), 1.0)
        self.assertEqual(axis_dimension("s"), "time")


class TestLightweightValidation(unittest.TestCase):
    def test_codeset_bare_str_or_bytes_raises_type_error(self):
        for bad in ("I50.9", b"I50.9"):
            with self.assertRaises(TypeError) as ctx:
                CodeSet(bad)  # type: ignore[arg-type]
            self.assertEqual(
                str(ctx.exception),
                "CodeSet.codes must be a sequence of code strings, "
                "not a bare str/bytes",
            )
        # Genuine sequences are accepted.
        CodeSet(["I50.9"])
        CodeSet(("I50.9",))  # type: ignore[arg-type]
        CodeSet([])

    def test_event_series_bare_str_or_bytes_raises_type_error(self):
        for bad in ("50912", b"50912"):
            with self.assertRaises(TypeError) as ctx:
                EventSeries(np.array([1.0]), "adm [days]", bad)  # type: ignore[arg-type]
            self.assertIn("EventSeries.codes", str(ctx.exception))
            self.assertIn("not a bare str/bytes", str(ctx.exception))

    def test_event_series_non_1d_time_raises(self):
        for bad_time in (np.zeros((1, 1)), np.array(1.0), np.zeros((1, 1, 1))):
            with self.assertRaises(ValueError):
                EventSeries(bad_time, "adm [days]", ["a"])

    def test_event_series_non_1d_values_raises(self):
        for bad_values in (np.zeros((1, 1)), np.array(1.0)):
            with self.assertRaises(ValueError):
                EventSeries(
                    np.array([1.0]),
                    "adm [days]",
                    ["a"],
                    values=bad_values,
                )

    def test_event_series_length_mismatch_still_raises(self):
        with self.assertRaises(ValueError):
            EventSeries(np.array([1.0, 2.0]), "adm [days]", ["a"])
        with self.assertRaises(ValueError):
            EventSeries(
                np.array([1.0]), "adm [days]", ["a"], values=np.array([1.0, 2.0])
            )
        # Plain lists (1D once asarray-ed) keep working.
        EventSeries([1.0], "adm [days]", ["a"], values=[1.2])  # type: ignore[arg-type]

    def test_series_node_axis_without_time_raises(self):
        with self.assertRaises(ValueError) as ctx:
            SeriesNode([Code("A")], axis="adm [days]")
        self.assertEqual(
            str(ctx.exception), "SeriesNode axis must be None when time is None"
        )
        with self.assertRaises(ValueError):
            SeriesNode([Code("A")], time=None, axis="adm [days]")
        # No time and no axis, or time with an axis, are both fine.
        SeriesNode([Code("A")])
        SeriesNode(
            [Code("A")], time=np.array([1.0]), axis="adm [days]"
        )

    def test_series_node_non_1d_time_raises(self):
        for bad_time in (np.zeros((1, 1)), np.array(1.0)):
            with self.assertRaises(ValueError):
                SeriesNode([Code("A")], time=bad_time, axis="adm [days]")

    def test_series_node_time_length_mismatch_still_raises(self):
        with self.assertRaises(ValueError):
            SeriesNode(
                [Code("A")], time=np.array([1.0, 2.0]), axis="adm [days]"
            )

    def test_graph_node_valid_edges(self):
        nodes = [Code("A"), Code("B"), Code("C")]
        GraphNode(nodes, [])
        GraphNode(nodes, [(0, 1)])
        GraphNode(nodes, [(0, 1, Code("bond", "type")), (2, 0), (1, 1)])
        GraphNode([], [])

    def test_graph_node_edge_must_be_tuple_of_len_2_or_3(self):
        nodes = [Code("A"), Code("B")]
        bad_edges = [
            [(0,)],
            [(0, 1, Code("x"), 4)],
            [()],
            [[0, 1]],  # list, not tuple
            ["01"],
            [0],
            [None],
        ]
        for edges in bad_edges:
            with self.assertRaises(ValueError, msg=f"edges={edges!r}"):
                GraphNode(nodes, edges)  # type: ignore[arg-type]

    def test_graph_node_edge_indices_must_be_int_not_bool(self):
        nodes = [Code("A"), Code("B")]
        bad_edges = [
            [(0.0, 1)],
            [(0, 1.0)],
            [(True, 1)],
            [(0, False)],
            [("0", 1)],
            [(None, 1)],
        ]
        for edges in bad_edges:
            with self.assertRaises(ValueError, msg=f"edges={edges!r}"):
                GraphNode(nodes, edges)  # type: ignore[arg-type]

    def test_graph_node_edge_indices_must_be_in_range(self):
        nodes = [Code("A"), Code("B")]
        bad_edges = [
            [(-1, 0)],
            [(0, -1)],
            [(2, 0)],
            [(0, 2)],
            [(0, 100)],
            [(5, 6, Code("x"))],
        ]
        for edges in bad_edges:
            with self.assertRaises(ValueError, msg=f"edges={edges!r}"):
                GraphNode(nodes, edges)
        with self.assertRaises(ValueError):
            GraphNode([], [(0, 0)])


class TestMultimodalLoad(unittest.TestCase):
    _CLASSES = (Image, Volume, Video, Audio, Signal)

    def test_path_without_data_raises_not_implemented(self):
        for cls in self._CLASSES:
            with self.subTest(cls=cls.__name__):
                record = cls(path="some_file.dat")
                with self.assertRaises(NotImplementedError) as ctx:
                    record.load()
                self.assertEqual(
                    str(ctx.exception),
                    f"{cls.__name__}.load() is not yet implemented "
                    "for path 'some_file.dat'.",
                )
                self.assertIsNone(record.data)

    def test_path_repr_in_message_for_path_objects(self):
        path = Path("some_file.dat")
        with self.assertRaises(NotImplementedError) as ctx:
            Image(path=path).load()
        self.assertIn(repr(path), str(ctx.exception))
        self.assertIn("Image.load()", str(ctx.exception))

    def test_load_noop_when_data_present(self):
        for cls in self._CLASSES:
            with self.subTest(cls=cls.__name__):
                data = np.zeros((2, 2))
                cls(path="does-not-exist.dat", data=data).load()
                cls(data=data).load()

    def test_load_noop_when_no_path(self):
        for cls in self._CLASSES:
            with self.subTest(cls=cls.__name__):
                record = cls()
                record.load()  # safe no-op
                self.assertIsNone(record.data)

    def test_construction_with_path_alone_does_not_raise(self):
        # No __post_init__ decoding/checks: load() is where it surfaces.
        for cls in self._CLASSES:
            with self.subTest(cls=cls.__name__):
                self.assertEqual(cls(path="x.dat").path, "x.dat")


if __name__ == "__main__":
    unittest.main()
