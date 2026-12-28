"""Core Task -> TaskView contract tests across three archetypes.

1. YAIB-shaped numeric series + statics, through real
   ``dataset.set_task(task, view=..., split=...)``.
2. Discrete coded EHR with colliding codes across namespaces, zero views on task.
3. Heterogeneous multimodal records on one shared origin.
"""

import pickle
import tempfile
import tracemalloc
import unittest
import warnings
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch

from pyhealth import models
from pyhealth.data.records import (
    Code,
    CodeSet,
    ColumnSpec,
    EventSeries,
    GraphNode,
    Image,
    Numeric,
    SeriesNode,
    SetNode,
    Signal,
    StructNode,
    Text,
    Volume,
)
from pyhealth.datasets import (
    BaseDataset,
    PatientSplit,
    SubjectSplit,
    create_sample_dataset,
    get_dataloader,
)
from pyhealth.models import RNN, RNN_V2, Transformer
from pyhealth.tasks import YAIBAKIMIMIC4, BaseTask, YAIBMortalityMIMIC4
from pyhealth.views import (
    DenseView,
    EventView,
    JaggedView,
    LLMTextView,
    RuntimeVocab,
    TabularView,
    TaskView,
)
from pyhealth.views.vocab import format_code

CONFIG = """version: "1.0"
tables:
  events:
    file_path: "events.csv"
    patient_id: "patient_id"
    timestamp: "time"
    attributes:
      - "value"
"""

AGE_SPEC = ColumnSpec(("age [years]",))
HEIGHT_SPEC = ColumnSpec(("height [cm]",))
WEIGHT_SPEC = ColumnSpec(("weight [kg]",))
HR_SPEC = ColumnSpec(("hr [bpm]",))

CALLS = {"count": 0, "patients": []}
REDUCER_CALLS = []


def reduce_vitals(record):
    """Top-level (picklable) identity reducer used by archetype 3."""
    REDUCER_CALLS.append("vitals")
    return record


class CountingYAIBTask(BaseTask):
    """YAIB-shaped record task over the ``events`` table; counts __call__."""

    task_name = "counting_yaib_contract"
    input_fields = ("dynamic", "static")
    output_schema: ClassVar[dict[str, str]] = {"mortality": "binary"}

    def __call__(self, patient):
        CALLS["count"] += 1
        CALLS["patients"].append(patient.patient_id)
        index = int(patient.patient_id[1:])
        spec = YAIBMortalityMIMIC4.DYNAMIC_SPEC
        rows = []
        times = []
        for step, event in enumerate(patient.get_events("events")):
            row = np.full(len(YAIBMortalityMIMIC4.DYNAMIC_FEATURES), np.nan)
            row[0] = float(event.value)
            rows.append(Numeric(row, spec=spec))
            times.append(float(step))
        static = StructNode(
            {
                "age": Numeric(
                    np.asarray(50.0 + index, dtype=np.float64), spec=AGE_SPEC
                ),
                "sex": Code(
                    "male" if index % 2 else "female", "yaib_sex"
                ),
                "height": Numeric(np.asarray(170.0), spec=HEIGHT_SPEC),
                "weight": Numeric(np.asarray(80.0), spec=WEIGHT_SPEC),
            }
        )
        return [
            {
                "patient_id": patient.patient_id,
                "dynamic": SeriesNode(
                    rows,
                    time=np.asarray(times, dtype=np.float64),
                    axis="icu_admission [hours]",
                ),
                "static": static,
                "mortality": index % 2,
            }
        ]


def _make_base_dataset(tmp, n_patients=24, outlier_from=None):
    root = Path(tmp) / "data"
    root.mkdir(parents=True, exist_ok=True)
    rows = ["patient_id,time,value"]
    for k in range(n_patients):
        base = 1000.0 + k if (outlier_from is not None and k >= outlier_from) else float(k)
        for v in range(3):
            rows.append(f"p{k:03d},2020-01-0{1 + v} 00:00:00,{base + v}")
    (root / "events.csv").write_text("\n".join(rows) + "\n")
    (root / "config.yaml").write_text(CONFIG)
    return BaseDataset(
        root=str(root),
        tables=["events"],
        dataset_name="ContractDataset",
        config_path=str(root / "config.yaml"),
        cache_dir=str(Path(tmp) / "cache"),
        num_workers=1,
    )


def _split_for(n_train=12, n_val=6, n_test=6):
    ids = [f"p{k:03d}" for k in range(n_train + n_val + n_test)]
    return SubjectSplit(
        (ids[:n_train], ids[n_train : n_train + n_val], ids[n_train + n_val :])
    )


class TestArchetype1YAIB(unittest.TestCase):
    def setUp(self):
        CALLS["count"] = 0
        CALLS["patients"] = []
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dataset = _make_base_dataset(self.tmp.name, outlier_from=12)
        self.split = _split_for()

    def _set(self, view, split=None):
        return self.dataset.set_task(
            CountingYAIBTask(),
            view=view,
            split=self.split if split is None else split,
            num_workers=1,
        )

    def test_task_call_runs_once_across_all_five_views(self):
        for view in (JaggedView(), DenseView(), TabularView(), EventView(), LLMTextView()):
            parts = self._set(view)
            self.assertEqual(parts[0].view, view.name)
            for part in parts:
                self.assertEqual(part.view, view.name)
        # One shared task_df cache: the task ran once per patient, not per view.
        self.assertEqual(CALLS["count"], 24)

    def test_cache_isolation_across_view_configs_and_splits(self):
        normalized, _, _ = self._set(DenseView(normalize=True))
        plain, _, _ = self._set(DenseView(normalize=False))
        self.assertFalse(
            torch.allclose(normalized[0]["static"], plain[0]["static"], atol=1e-6)
        )
        # A different split is a different processed cache with different stats.
        other_split = _split_for(n_train=6, n_val=6, n_test=12)
        alt, _, _ = self._set(DenseView(normalize=True), split=other_split)
        self.assertFalse(
            torch.allclose(normalized[0]["static"], alt[0]["static"], atol=1e-6)
        )
        task_dirs = list(
            (Path(self.dataset.cache_dir) / "tasks").glob("counting_yaib_contract_*")
        )
        self.assertEqual(len(task_dirs), 1)
        built = list(task_dirs[0].glob("samples_*.ld/index.json"))
        self.assertGreaterEqual(len(built), 3)

    def test_dense_equals_jagged_numerically(self):
        dense, _, _ = self._set(DenseView())
        jagged, _, _ = self._set(JaggedView())
        f = len(YAIBMortalityMIMIC4.DYNAMIC_FEATURES)
        for i in range(min(len(dense), len(jagged))):
            value, _mask = dense[i]["dynamic"]
            jvalue, jmissing, _time = jagged[i]["dynamic"]
            self.assertTrue(torch.allclose(value[:, :f], jvalue.float(), atol=1e-5))
            self.assertTrue(torch.equal(value[:, f:].bool(), jmissing))
            _tokens, jvalues, _jmask = jagged[i]["static"]
            self.assertTrue(
                torch.allclose(
                    dense[i]["static"][: jvalues.numel()],
                    jvalues.float().reshape(-1),
                    atol=1e-5,
                )
            )

    def test_train_only_anti_leakage(self):
        train, val, _test = self._set(DenseView())
        # Expected: fit only on training patients' raw records.
        task = CountingYAIBTask()
        raw = []
        for pid in self.split.subjects[0]:
            raw.extend(task(self.dataset.get_patient(pid)))
        expected = create_sample_dataset(
            raw,
            {},
            CountingYAIBTask.output_schema,
            view=DenseView(),
            input_fields=("dynamic", "static"),
        )
        for i in range(len(train)):
            self.assertTrue(torch.allclose(train[i]["static"], expected[i]["static"]))
            self.assertTrue(
                torch.allclose(train[i]["dynamic"][0], expected[i]["dynamic"][0])
            )
        # Outliers in val/test are standardized with train stats: still huge.
        train_max = max(float(train[i]["dynamic"][0][:, 0].max()) for i in range(len(train)))
        val_max = max(float(val[i]["dynamic"][0][:, 0].max()) for i in range(len(val)))
        self.assertGreater(val_max, train_max + 5)

    def test_requires_fit_rejects_no_split_event_and_llm_ok(self):
        for view in (DenseView(), JaggedView(), TabularView()):
            with self.subTest(view=view.name), self.assertRaisesRegex(
                ValueError, "requires fit on the training split"
            ):
                self.dataset.set_task(CountingYAIBTask(), view=view, num_workers=1)
        for view in (EventView(), LLMTextView()):
            ds = self.dataset.set_task(CountingYAIBTask(), view=view, num_workers=1)
            self.assertEqual(ds.view, view.name)
            self.assertGreater(len(ds), 0)

    def test_record_task_without_view_raises(self):
        with self.assertRaisesRegex(ValueError, "view is required"):
            self.dataset.set_task(CountingYAIBTask(), split=self.split, num_workers=1)

    def test_for_model(self):
        self.assertIsInstance(TaskView.for_model(RNN_V2), JaggedView)
        self.assertIsInstance(TaskView.for_model(RNN), DenseView)
        self.assertIsInstance(TaskView.for_model(models.CaliForest), TabularView)
        self.assertIsInstance(TaskView.for_model(models.CLMBR), EventView)
        with self.assertRaisesRegex(ValueError, "accepted_views"):
            TaskView.for_model(models.BaseModel)

    def test_event_view_static_default_and_disabled(self):
        from pyhealth.processors.event_processor import ORIGIN

        _train, _val, _test = self._set(EventView())
        ds = _train
        self.assertEqual(ds.view_manifest.dropped_fields, {})
        self.assertIn("events", ds.view_manifest.consumed_fields)
        self.assertIn("birth_datetime", ds.view_manifest.consumed_fields)
        self.assertIsNotNone(ds[0]["birth_datetime"])

        # Static non-age attributes are admitted at ORIGIN by default.
        events = ds[0]["events"]
        origin_by_code = {code: (val, unit) for when, code, val, unit in events if when == ORIGIN}
        self.assertIn("height", origin_by_code)
        self.assertIn("weight", origin_by_code)
        self.assertTrue(any(code.startswith("yaib_sex::") for code in origin_by_code))

        # With include_static_events=False they go through on_unsupported.
        _train2, _, _ = self._set(
            EventView(include_static_events=False, on_unsupported="drop")
        )
        dropped = _train2.view_manifest.dropped_fields
        for col in ("sex", "height", "weight"):
            self.assertIn(f"static.{col}", dropped)
        self.assertIn("birth_datetime", _train2.view_manifest.consumed_fields)
        self.assertIsNotNone(_train2[0]["birth_datetime"])
        with self.assertRaises(ValueError):
            self._set(EventView(include_static_events=False))

    def test_llm_text_renders_names_units_and_categories(self):
        train, _val, _test = self._set(LLMTextView())
        prompt = train[0]["prompt"]
        self.assertIn("alb=", prompt)
        self.assertIn("age [years]=", prompt)
        self.assertIn("height [cm]=", prompt)
        self.assertIn("weight [kg]=", prompt)
        # Patient p000 has sex index 0 -> female; p001 -> male.
        self.assertIn("female", prompt)
        prompts = [train[i]["prompt"] for i in range(len(train))]
        self.assertTrue(any("male" in p for p in prompts))

    def test_per_step_labels_need_per_step_model(self):
        samples = []
        for i in range(4):
            dyn = np.random.default_rng(i).normal(size=(6, 48))
            samples.append(
                {
                    "patient_id": f"p{i}",
                    "dynamic": SeriesNode(
                        [
                            Numeric(r, spec=YAIBMortalityMIMIC4.DYNAMIC_SPEC)
                            for r in dyn
                        ],
                        time=np.arange(6, dtype=np.float64),
                        axis="icu_admission [hours]",
                    ),
                    "static": StructNode(
                        {
                            "age": Numeric(np.asarray(60.0), spec=AGE_SPEC),
                            "sex": Code("male", "yaib_sex"),
                            "height": Numeric(np.asarray(170.0), spec=HEIGHT_SPEC),
                            "weight": Numeric(np.asarray(80.0), spec=WEIGHT_SPEC),
                        }
                    ),
                    "aki": {
                        "time": [float(h) for h in range(6)],
                        "values": [[float(i % 2)] for _ in range(6)],
                    },
                }
            )
        dense_ds = create_sample_dataset(
            samples,
            {},
            YAIBAKIMIMIC4.output_schema,
            view=DenseView(),
            input_fields=("dynamic", "static"),
        )
        with self.assertRaisesRegex(ValueError, "labelled per time step"):
            Transformer(dense_ds)
        jagged_ds = create_sample_dataset(
            samples,
            {},
            YAIBAKIMIMIC4.output_schema,
            view=JaggedView(),
            input_fields=("dynamic", "static"),
        )
        torch.manual_seed(0)
        model = RNN_V2(
            jagged_ds,
            embedding_dim={"dynamic": [{"values": 8}], "static": [{"values": 4, "tokens": [4]}]},
        )
        out = model(**next(iter(get_dataloader(jagged_ds, batch_size=2))))
        self.assertTrue(bool(torch.isfinite(out["loss"])))


# ---------------------------------------------------------------------------
# Archetype 2: discrete codes
# ---------------------------------------------------------------------------

CODE_FIELDS = ("visits", "conditions", "demog")


class DiscreteCodeTask(BaseTask):
    task_name = "discrete_code_contract"
    input_fields = CODE_FIELDS
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __call__(self, patient):
        return []


def _code_sample(i, unseen=False):
    visits = SeriesNode(
        [
            CodeSet(
                ["E000", "UNSEEN10"] if unseen else ["E000", "A1"],
                namespace="ICD10CM",
            ),
            CodeSet(["E000"], namespace="ICD9CM"),
        ],
        time=np.array([0.0, 1.0]),
        axis="admission [days]",
    )
    conditions = (
        CodeSet(["UNSEEN9"], namespace="ICD9CM")
        if unseen
        else CodeSet(["E000", "B2"], namespace="ICD10CM")
    )
    demog = StructNode(
        {
            "age": Numeric(np.array(50.0 + i), spec=AGE_SPEC),
            "sex": Code("female" if i % 2 == 0 else "male", namespace="sex"),
        }
    )
    return {
        "patient_id": f"c{i}",
        "visits": visits,
        "conditions": conditions,
        "demog": demog,
        "label": i % 2,
    }


class TestArchetype2DiscreteCodes(unittest.TestCase):
    def setUp(self):
        self.train = [_code_sample(i) for i in range(8)]
        self.val = [_code_sample(8, unseen=True), _code_sample(9, unseen=True)]
        self.all_samples = self.train + self.val
        self.split = SubjectSplit(
            ([s["patient_id"] for s in self.train], [s["patient_id"] for s in self.val])
        )

    def _ds(self, view):
        return create_sample_dataset(
            self.all_samples,
            {},
            {"label": "binary"},
            view=view,
            input_fields=CODE_FIELDS,
            split=self.split,
        )

    def test_task_has_zero_view_definitions(self):
        self.assertFalse(hasattr(DiscreteCodeTask, "views"))
        self.assertFalse(hasattr(DiscreteCodeTask(), "views"))

    def test_runtime_vocab_namespace_safe_and_unseen_is_unk(self):
        vocab = RuntimeVocab().fit(
            ["ICD10CM::E000", "ICD9CM::E000", "ICD10CM::E000"]
        )
        self.assertNotEqual(
            vocab.encode(format_code("E000", "ICD10CM")),
            vocab.encode(format_code("E000", "ICD9CM")),
        )
        self.assertEqual(vocab.encode("ICD10CM::NOPE"), vocab.encode("<unk>"))
        self.assertEqual(format_code("E000", "ICD10CM"), "ICD10CM::E000")

    def test_all_views_run_and_vocab_is_train_only(self):
        for view in (DenseView(), TabularView(), JaggedView(), EventView(), LLMTextView()):
            with self.subTest(view=view.name):
                ds = self._ds(view)
                self.assertEqual(ds.view, view.name)
                self.assertGreater(len(ds), 0)
                manifest_text = repr(ds.view_manifest)
                self.assertNotIn("UNSEEN10", manifest_text)
                self.assertNotIn("UNSEEN9", manifest_text)
        dense = self._ds(DenseView())
        visits_plan = dense.view_manifest.consumed_fields["visits"]
        self.assertIn("ICD10CM::E000", visits_plan.vocab)
        self.assertIn("ICD9CM::E000", visits_plan.vocab)
        self.assertNotIn("ICD10CM::UNSEEN10", visits_plan.vocab)
        self.assertNotIn("ICD9CM::UNSEEN9", visits_plan.vocab)
        # Val sample (index 8) contains <unk> (id 1) for the unseen code.
        val_visits = dense[8]["visits"]
        self.assertIn(1, [int(x) for row in val_visits.tolist() for x in row])

    def test_event_view_static_codes_and_untimed_codeset(self):
        from pyhealth.processors.event_processor import ORIGIN

        ds = self._ds(EventView())
        self.assertEqual(ds.view_manifest.dropped_fields, {})
        codes = [code for _when, code, _v, _u in ds[0]["events"]]
        self.assertIn("ICD10CM::E000", codes)
        self.assertIn("ICD9CM::E000", codes)
        # Static standalone CodeSet and static struct Code emit at ORIGIN.
        origin_codes = {
            code for when, code, value, _u in ds[0]["events"]
            if when == ORIGIN and value is None
        }
        self.assertIn("ICD10CM::E000", origin_codes)
        self.assertTrue(any(code.startswith("sex::") for code in origin_codes))

        disabled = self._ds(
            EventView(include_static_events=False, on_unsupported="drop")
        )
        self.assertIn("conditions", disabled.view_manifest.dropped_fields)
        self.assertIn("demog.sex", disabled.view_manifest.dropped_fields)

    def test_real_models(self):
        dense = self._ds(DenseView())
        for name in ("RNN", "Transformer"):
            with self.subTest(model=name, view="dense"):
                torch.manual_seed(0)
                model = getattr(models, name)(dense)
                out = model(**next(iter(get_dataloader(dense, batch_size=4))))
                self.assertTrue(bool(torch.isfinite(out["loss"])))
                out["loss"].backward() if out["loss"].requires_grad else None
        tabular = self._ds(TabularView())
        for name in ("MLP", "CaliForest"):
            with self.subTest(model=name, view="tabular"):
                torch.manual_seed(0)
                model = getattr(models, name)(tabular)
                loader = get_dataloader(tabular, batch_size=4)
                if name == "CaliForest":
                    model.fit(loader)
                out = model(**next(iter(loader)))
                self.assertTrue(bool(torch.isfinite(out["loss"])))
        events = self._ds(EventView())
        from pyhealth.models import CLMBR, CLMBRConfig

        dictionary = {
            "vocab": [
                {"type": "code", "code_string": t}
                for t in ("ICD10CM::A1", "ICD10CM::E000", "ICD9CM::E000")
            ]
        }
        config = CLMBRConfig(
            vocab_size=len(dictionary["vocab"]) + 4,
            hidden_size=16,
            intermediate_size=24,
            n_heads=2,
            n_layers=1,
            attention_width=3,
        )
        torch.manual_seed(0)
        model = CLMBR(events, config=config, dictionary=dictionary, random_init=True)
        out = model(**next(iter(get_dataloader(events, batch_size=4))))
        self.assertTrue(bool(torch.isfinite(out["loss"])))
        self.assertEqual(tuple(out["y_prob"].shape), (4, 1))


# ---------------------------------------------------------------------------
# Archetype 3: heterogeneous multimodal
# ---------------------------------------------------------------------------

MULTI_FIELDS = ("demographics", "labs", "vitals", "notes", "cxr", "ecg", "kg")


def _multi_sample(i):
    return {
        "patient_id": f"m{i}",
        "demographics": StructNode(
            {
                "age": Numeric(np.array(60.0 + i), spec=AGE_SPEC),
                "sex": Code("female" if i % 2 == 0 else "male", namespace="sex"),
            }
        ),
        "labs": EventSeries(
            time=np.array([30.0, 90.0]),
            axis="admission [minutes]",
            codes=["K", "K"],
            namespace="LOINC",
            values=np.array([4.0, 5.0]),
        ),
        "vitals": SeriesNode(
            [
                Numeric(np.array([80.0]), spec=HR_SPEC),
                Numeric(np.array([82.0]), spec=HR_SPEC),
            ],
            time=np.array([0.0, 1.0]),
            axis="admission [hours]",
        ),
        "notes": SeriesNode(
            [Text(text="chest pain")],
            time=np.array([0.0]),
            axis="admission [hours]",
        ),
        "cxr": Image(path="cxr.png", data=np.zeros((2, 2))),
        "ecg": Signal(
            data=np.zeros((2, 10)), sampling_rate=250.0, channels=["V1", "V2"]
        ),
        "kg": GraphNode([Code("A"), Code("B")], [(0, 1)]),
        "label": i % 2,
    }


class TestArchetype3Multimodal(unittest.TestCase):
    def setUp(self):
        self.samples = [_multi_sample(i) for i in range(8)]
        REDUCER_CALLS.clear()

    def _ds(self, view):
        return create_sample_dataset(
            self.samples,
            {},
            {"label": "binary"},
            view=view,
            input_fields=MULTI_FIELDS,
        )

    def test_tabular_and_dense_drop_unsupported_explicitly(self):
        for view in (
            TabularView(on_unsupported="drop"),
            DenseView(on_unsupported="drop"),
        ):
            with self.subTest(view=view.name):
                ds = self._ds(view)
                dropped = set(ds.view_manifest.dropped_fields)
                self.assertEqual(dropped, {"notes", "cxr", "ecg", "kg"})
                for field in ("demographics", "labs", "vitals"):
                    plan_key = field
                    self.assertTrue(
                        plan_key in ds.view_manifest.consumed_fields
                        or any(
                            k.startswith(field)
                            for k in ds.view_manifest.consumed_fields
                        ),
                        ds.view_manifest.consumed_fields,
                    )
                self.assertIn("demographics", ds[0])
                self.assertIn("labs", ds[0])
                self.assertIn("vitals", ds[0])

    def test_event_view_merges_minutes_and_hours_chronologically(self):
        # Focus this timeline check on dynamic series (static events off).
        ds = self._ds(
            EventView(include_static_events=False, on_unsupported="drop")
        )
        events = ds[0]["events"]
        offsets = [
            (when - __import__("datetime").datetime(2000, 1, 1)).total_seconds()
            for when, _c, _v, _u in events
        ]
        self.assertEqual(offsets, [0.0, 1800.0, 3600.0, 5400.0])
        codes = [code for _w, code, _v, _u in events]
        self.assertEqual(codes[1], "LOINC::K")
        self.assertEqual(codes[3], "LOINC::K")
        dropped = set(ds.view_manifest.dropped_fields)
        self.assertTrue({"notes", "cxr", "ecg", "kg", "demographics.sex"} <= dropped)

        # Default EventView handles static demographics at ORIGIN too.
        static_ds = self._ds(EventView(on_unsupported="drop"))
        static_codes = [code for _w, code, _v, _u in static_ds[0]["events"]]
        self.assertTrue(any(code.startswith("sex::") for code in static_codes))
        self.assertNotIn("demographics.sex", static_ds.view_manifest.dropped_fields)

    def test_llm_text_view(self):
        ds = self._ds(LLMTextView(on_unsupported="drop"))
        prompt = ds[0]["prompt"]
        self.assertIn("chest pain", prompt)
        self.assertIn("LOINC::K", prompt)
        self.assertIn("hr [bpm]=80", prompt)
        self.assertIn("age [years]=", prompt)
        dropped = set(ds.view_manifest.dropped_fields)
        self.assertEqual(dropped, {"cxr", "ecg", "kg"})

    def test_on_unsupported_error(self):
        with self.assertRaisesRegex(ValueError, "unsupported field 'notes'"):
            self._ds(TabularView(on_unsupported="error"))

    def test_heterogeneous_column_specs_are_dropped_or_error(self):
        spec_a = ColumnSpec(("a [x]", "b [y]"))
        spec_b = ColumnSpec(("c [x]", "d [y]"))

        def hetero(i):
            return {
                "patient_id": f"h{i}",
                "age": Numeric(
                    np.array([50.0 + i]), spec=ColumnSpec(("age [years]",))
                ),
                "dyn": SeriesNode(
                    [
                        Numeric(np.array([1.0, 2.0]), spec=spec_a),
                        Numeric(np.array([3.0, 4.0]), spec=spec_b),
                    ],
                    time=np.array([0.0, 1.0]),
                    axis="admission [hours]",
                ),
                "label": i % 2,
            }

        samples = [hetero(i) for i in range(4)]
        for view in (
            DenseView(on_unsupported="drop"),
            TabularView(on_unsupported="drop"),
        ):
            with self.subTest(view=view.name):
                ds = create_sample_dataset(
                    samples,
                    {},
                    {"label": "binary"},
                    view=view,
                    input_fields=("age", "dyn"),
                )
                self.assertIn("age", ds[0])
                self.assertNotIn("dyn", ds[0])
                self.assertIn("dyn", ds.view_manifest.dropped_fields)
                self.assertIn(
                    "heterogeneous", ds.view_manifest.dropped_fields["dyn"].lower()
                )
                with self.assertRaisesRegex(ValueError, "could not consume any input fields"):
                    create_sample_dataset(
                        samples,
                        {},
                        {"label": "binary"},
                        view=type(view)(on_unsupported="drop"),
                        input_fields=("dyn",),
                    )
                with self.assertRaisesRegex(ValueError, "heterogeneous"):
                    create_sample_dataset(
                        samples,
                        {},
                        {"label": "binary"},
                        view=type(view)(on_unsupported="error"),
                        input_fields=("age", "dyn"),
                    )
                with self.assertRaisesRegex(ValueError, "heterogeneous"):
                    create_sample_dataset(
                        samples,
                        {},
                        {"label": "binary"},
                        view=type(view)(),
                        input_fields=("age", "dyn"),
                    )
        # Homogeneous control: consistently spec'd rows are consumed.
        def homo(i):
            return {
                "patient_id": f"h{i}",
                "dyn": SeriesNode(
                    [
                        Numeric(np.array([1.0, 2.0]), spec=spec_a),
                        Numeric(np.array([3.0, 4.0]), spec=spec_a),
                    ],
                    time=np.array([0.0, 1.0]),
                    axis="admission [hours]",
                ),
                "label": i % 2,
            }

        ds = create_sample_dataset(
            [homo(i) for i in range(4)],
            {},
            {"label": "binary"},
            view=DenseView(),
            input_fields=("dyn",),
        )
        self.assertIn("dyn", ds[0])
        self.assertNotIn("dyn", ds.view_manifest.dropped_fields)

    def test_picklable_top_level_field_reducers(self):
        view = TabularView(
            field_reducers={"vitals": reduce_vitals}, on_unsupported="drop"
        )
        # Cache config and the view itself pickle by qualified name.
        config = view.cache_config()
        self.assertIn("reduce_vitals", config["field_reducers"]["vitals"])
        pickle.loads(pickle.dumps(config))
        pickle.loads(pickle.dumps(view))
        ds = self._ds(view)
        self.assertIn("vitals", ds[0])
        self.assertTrue(REDUCER_CALLS)


class TestTaskViewImprovements(unittest.TestCase):
    def test_all_views_default_on_unsupported_error(self):
        for view_cls in (
            DenseView,
            TabularView,
            JaggedView,
            EventView,
            LLMTextView,
        ):
            with self.subTest(view=view_cls.__name__):
                view = view_cls()
                self.assertEqual(view.on_unsupported, "error")
                with self.assertRaises(ValueError):
                    view.fit([{"bad": Image(path="x.png")}], ["bad"])

    def test_top_level_drop_modalities_and_on_unsupported_drop(self):
        samples = [
            {
                "xray": Image(path="xray.png"),
                "age": Numeric(
                    np.array(50.0), ColumnSpec(("age [years]",))
                ),
            }
            for _ in range(2)
        ]
        with self.assertRaises(ValueError):
            TabularView().fit(samples, ["xray", "age"])
        for view in (
            TabularView(drop_modalities=(Image,)),
            TabularView(on_unsupported="drop"),
        ):
            manifest = view.fit(samples, ["xray", "age"])
            self.assertIn("xray", manifest.dropped_fields)
            self.assertIn("age", manifest.consumed_fields)
            out = view.transform(samples[0])
            self.assertIn("age", out)
            self.assertNotIn("xray", out)
        dropped_view = TabularView(drop_modalities=(Image,))
        manifest = dropped_view.fit(samples, ["xray", "age"])
        self.assertEqual(
            manifest.dropped_fields["xray"], "dropped modality (Image)"
        )

    def test_recursive_drop_modalities_series_and_set_node(self):
        def sample(i, times=(1.0, 2.0, 3.0)):
            return {
                "patient_id": f"p{i}",
                "notes": SeriesNode(
                    [
                        Text(text=f"note {i}"),
                        Image(path=f"img{i}.png"),
                        Volume(path=f"vol{i}.nii"),
                    ],
                    time=np.asarray(times, dtype=np.float64),
                    axis="admission [days]",
                ),
                "codes": SetNode(
                    [
                        Code(f"C{i}", "ICD10CM"),
                        Image(path=f"set_img{i}.png"),
                    ]
                ),
                "label": i % 2,
            }

        train_samples = [sample(i) for i in range(3)]
        with self.assertRaises(ValueError):
            LLMTextView().fit(train_samples, ["notes", "codes"])

        view = LLMTextView(drop_modalities=(Image, Volume, Image))
        self.assertEqual(view.drop_modalities, (Image, Volume))
        manifest = view.fit(train_samples, ["notes", "codes"])
        self.assertIn("notes[Image]", manifest.dropped_fields)
        self.assertIn("notes[Volume]", manifest.dropped_fields)
        self.assertIn("codes[Image]", manifest.dropped_fields)
        self.assertNotIn("notes", manifest.dropped_fields)
        self.assertNotIn("codes", manifest.dropped_fields)
        self.assertIn("notes", manifest.consumed_fields["prompt"].source_fields)
        self.assertIn("codes", manifest.consumed_fields["prompt"].source_fields)

        pruned = view._prune_value(train_samples[0]["notes"])
        self.assertEqual([el.text for el in pruned.data], ["note 0"])
        self.assertEqual(pruned.time.tolist(), [1.0])
        self.assertEqual(pruned.axis, "admission [days]")

        prompt = view.transform(train_samples[0])["prompt"]
        self.assertIn("note 0", prompt)
        self.assertIn("t=1", prompt)
        self.assertNotIn("t=2", prompt)
        self.assertNotIn("t=3", prompt)
        self.assertIn("ICD10CM::C0", prompt)

        # Held-out / test-split sample with a different modality order.
        held_out = {
            "patient_id": "held_out",
            "notes": SeriesNode(
                [
                    Image(path="held_out.png"),
                    Text(text="held out note"),
                    Volume(path="held_out.nii"),
                ],
                time=np.array([5.0, 6.0, 7.0]),
                axis="admission [days]",
            ),
            "codes": SetNode(
                [Image(path="held_out_set.png"), Code("B", "ICD10CM")]
            ),
            "label": 1,
        }
        held_prompt = view.transform(held_out)["prompt"]
        self.assertIn("held out note", held_prompt)
        self.assertIn("t=6", held_prompt)
        self.assertNotIn("t=5", held_prompt)
        self.assertNotIn("t=7", held_prompt)
        self.assertIn("ICD10CM::B", held_prompt)

        restored = pickle.loads(pickle.dumps(view))
        self.assertEqual(restored.transform(held_out), view.transform(held_out))

    def test_all_elements_pruned_field_skipped_cleanly(self):
        samples = [
            {
                "note": Text(text="stable"),
                "cxr": SeriesNode(
                    [Image(path="a.png")],
                    time=np.array([1.0]),
                    axis="admission [days]",
                ),
            }
            for _ in range(2)
        ]
        view = LLMTextView(drop_modalities=(Image,))
        manifest = view.fit(samples, ["note", "cxr"])
        self.assertIn("cxr", manifest.dropped_fields)
        self.assertIn("cxr[Image]", manifest.dropped_fields)
        self.assertEqual(manifest.consumed_fields["prompt"].source_fields, ("note",))
        self.assertIn("stable", view.transform(samples[0])["prompt"])
        # If every candidate field is pruned, fit refuses to build an empty dataset.
        with self.assertRaisesRegex(ValueError, "could not consume any input fields"):
            LLMTextView(drop_modalities=(Image,)).fit(samples, ["cxr"])

    def test_cache_config_includes_drop_modalities_and_static_events(self):
        for view_cls in (
            DenseView,
            TabularView,
            JaggedView,
            EventView,
            LLMTextView,
        ):
            with self.subTest(view=view_cls.__name__):
                base = view_cls().cache_config()
                dropped = view_cls(drop_modalities=(Image, Volume)).cache_config()
                self.assertNotEqual(base["drop_modalities"], dropped["drop_modalities"])
                self.assertEqual(
                    dropped["drop_modalities"],
                    sorted(
                        [
                            f"{Image.__module__}.{Image.__qualname__}",
                            f"{Volume.__module__}.{Volume.__qualname__}",
                        ]
                    ),
                )
                self.assertNotEqual(base, dropped)
        events_on = EventView().cache_config()
        events_off = EventView(include_static_events=False).cache_config()
        self.assertNotEqual(events_on, events_off)
        self.assertTrue(events_on["params"]["include_static_events"])
        self.assertFalse(events_off["params"]["include_static_events"])

    def test_drop_modalities_validation(self):
        with self.assertRaises(TypeError):
            TabularView(drop_modalities=("Image",))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TabularView(drop_modalities=(Image(path="x.png"),))  # type: ignore[arg-type]

    def test_fitted_view_without_split_warns_about_leakage(self):
        def samples():
            return [
                {
                    "patient_id": f"p{i}",
                    "dynamic": SeriesNode(
                        [Numeric(np.asarray([float(i + 1)]), spec=HR_SPEC)],
                        time=np.asarray([0.0]),
                        axis="admission [hours]",
                    ),
                    "label": i % 2,
                }
                for i in range(4)
            ]

        def leakage_warnings(caught):
            return [
                w for w in caught if "fitted on all samples" in str(w.message)
            ]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            create_sample_dataset(
                samples(),
                {},
                {"label": "binary"},
                view=DenseView(),
                input_fields=("dynamic",),
            )
        self.assertTrue(leakage_warnings(caught), [str(w.message) for w in caught])

        for view in (EventView(), LLMTextView()):
            with self.subTest(view=view.name):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    create_sample_dataset(
                        samples(),
                        {},
                        {"label": "binary"},
                        view=view,
                        input_fields=("dynamic",),
                    )
                self.assertFalse(
                    leakage_warnings(caught), [str(w.message) for w in caught]
                )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            create_sample_dataset(
                samples(),
                {},
                {"label": "binary"},
                view=DenseView(),
                input_fields=("dynamic",),
                split=SubjectSplit((["p0", "p1"], ["p2", "p3"])),
            )
        self.assertFalse(leakage_warnings(caught), [str(w.message) for w in caught])

    def test_event_view_unsorted_times_preserve_value_alignment(self):
        from pyhealth.processors.event_processor import ORIGIN

        spec = ColumnSpec(("hr [bpm]",))
        samples = [
            {
                "vitals": SeriesNode(
                    [
                        Numeric(np.array([200.0]), spec=spec),
                        Numeric(np.array([100.0]), spec=spec),
                        Numeric(np.array([150.0]), spec=spec),
                    ],
                    time=np.array([2.0, 0.0, 1.0]),
                    axis="icu_admission [hours]",
                ),
                "dx": SeriesNode(
                    [
                        Code("C_AT_2", "ICD10"),
                        Code("C_AT_0", "ICD10"),
                        Code("C_AT_1", "ICD10"),
                    ],
                    time=np.array([2.0, 0.0, 1.0]),
                    axis="icu_admission [hours]",
                ),
                "labs": EventSeries(
                    time=np.array([2.0, 0.0, 1.0]),
                    axis="icu_admission [hours]",
                    codes=["L2", "L0", "L1"],
                    namespace="LOINC",
                    values=np.array([20.0, 10.0, 15.0]),
                ),
            }
        ]
        view = EventView()
        view.fit(samples, ["vitals", "dx", "labs"])
        events = view.transform(samples[0])["events"]

        hr_by_hour = {
            int((when - ORIGIN) / timedelta(hours=1)): val
            for when, code, val, _unit in events
            if code == "hr"
        }
        self.assertEqual(hr_by_hour, {0: 100.0, 1: 150.0, 2: 200.0})

        dx_by_hour = {
            int((when - ORIGIN) / timedelta(hours=1)): code
            for when, code, _val, _unit in events
            if code.startswith("ICD10::")
        }
        self.assertEqual(
            dx_by_hour,
            {0: "ICD10::C_AT_0", 1: "ICD10::C_AT_1", 2: "ICD10::C_AT_2"},
        )

        lab_by_hour = {
            int((when - ORIGIN) / timedelta(hours=1)): (code, val)
            for when, code, val, _unit in events
            if code.startswith("LOINC::")
        }
        self.assertEqual(
            lab_by_hour,
            {
                0: ("LOINC::L0", 10.0),
                1: ("LOINC::L1", 15.0),
                2: ("LOINC::L2", 20.0),
            },
        )

    def test_field_reducers_reject_unpickleable_and_distinguish_state(self):
        with self.assertRaisesRegex(TypeError, "lambda"):
            DenseView(field_reducers={"x": lambda rec: rec})

        factor = 2.0

        def local_closure(rec):
            return Numeric(np.asarray(rec.data) * factor)

        with self.assertRaisesRegex(TypeError, "pickleable"):
            DenseView(field_reducers={"x": local_closure})

        v1 = DenseView(field_reducers={"x": _ScaleNumericReducer(2.0)})
        v2 = DenseView(field_reducers={"x": _ScaleNumericReducer(5.0)})
        self.assertNotEqual(
            v1.cache_config()["field_reducers"]["x"],
            v2.cache_config()["field_reducers"]["x"],
        )
        restored = pickle.loads(pickle.dumps(v1))
        self.assertEqual(restored.cache_config(), v1.cache_config())

    def test_sample_builder_rejects_view_with_input_processors(self):
        from pyhealth.datasets.sample_dataset import SampleBuilder
        from pyhealth.processors import SequenceProcessor

        with self.assertRaisesRegex(ValueError, "input_processors"):
            SampleBuilder(
                input_schema={},
                output_schema={"label": "binary"},
                input_processors={"x": SequenceProcessor()},
                view=DenseView(),
            )

    def test_dense_view_feature_names_include_missing_indicators(self):
        spec = ColumnSpec(("hr [bpm]", "sbp [mmHg]"))
        samples = [
            {
                "dyn": SeriesNode(
                    [
                        Numeric(np.array([80.0, 120.0]), spec=spec),
                        Numeric(np.array([float("nan"), 118.0]), spec=spec),
                    ],
                    time=np.array([0.0, 1.0]),
                    axis="icu_admission [hours]",
                ),
                "stat": Numeric(np.array([65.0, 175.0]), spec=ColumnSpec(("age [years]", "height [cm]"))),
                "ev": EventSeries(
                    time=np.array([0.0, 1.0]),
                    axis="icu_admission [hours]",
                    codes=["A", "B"],
                    namespace="LAB",
                    values=np.array([1.0, 2.0]),
                ),
            }
            for _ in range(3)
        ]
        view = DenseView(missing_indicator=True)
        manifest = view.fit(samples, ["dyn", "stat", "ev"])
        procs = view.output_processors()

        self.assertEqual(
            manifest.consumed_fields["dyn"].feature_names,
            ("hr [bpm]", "sbp [mmHg]", "hr [bpm]_missing", "sbp [mmHg]_missing"),
        )
        self.assertEqual(
            len(manifest.consumed_fields["dyn"].feature_names), procs["dyn"].size()
        )
        self.assertEqual(
            manifest.consumed_fields["stat"].feature_names,
            ("age [years]", "height [cm]", "age [years]_missing", "height [cm]_missing"),
        )
        self.assertEqual(
            len(manifest.consumed_fields["stat"].feature_names), procs["stat"].size()
        )
        self.assertEqual(
            manifest.consumed_fields["ev"].feature_names,
            ("LAB::A", "LAB::B", "LAB::A_missing", "LAB::B_missing"),
        )
        self.assertEqual(
            len(manifest.consumed_fields["ev"].feature_names), procs["ev"].size()
        )

        view_no_mi = DenseView(missing_indicator=False)
        manifest_no_mi = view_no_mi.fit(samples, ["dyn", "stat", "ev"])
        self.assertEqual(
            manifest_no_mi.consumed_fields["dyn"].feature_names,
            ("hr [bpm]", "sbp [mmHg]"),
        )
        self.assertEqual(
            len(manifest_no_mi.consumed_fields["dyn"].feature_names),
            view_no_mi.output_processors()["dyn"].size(),
        )

    def test_empty_consumed_fields_raises_even_with_drop(self):
        samples = [{"img": Image(path="cxr.png")} for _ in range(2)]
        for view_cls in (DenseView, TabularView, JaggedView, EventView, LLMTextView):
            with (
                self.subTest(view=view_cls.__name__, mode="on_unsupported=drop"),
                self.assertRaisesRegex(
                    ValueError, "could not consume any input fields"
                ),
            ):
                view_cls(on_unsupported="drop").fit(samples, ["img"])
            with (
                self.subTest(view=view_cls.__name__, mode="drop_modalities"),
                self.assertRaisesRegex(
                    ValueError, "could not consume any input fields"
                ),
            ):
                view_cls(drop_modalities=(Image,)).fit(samples, ["img"])

    def test_streaming_fit_stays_bounded_in_memory_and_supports_iterators(self):
        spec = ColumnSpec(tuple(f"f{i}" for i in range(16)))
        n_stays = 1200
        n_steps = 80

        class _SyntheticStream:
            def __iter__(self):
                for i in range(n_stays):
                    rows = [
                        Numeric(
                            np.full(16, float((i + t) % 7), dtype=np.float64),
                            spec=spec,
                        )
                        for t in range(n_steps)
                    ]
                    yield {
                        "dynamic": SeriesNode(
                            rows,
                            time=np.arange(n_steps, dtype=np.float64),
                            axis="icu_admission [hours]",
                        )
                    }

        stream = _SyntheticStream()
        tracemalloc.start()
        try:
            view = DenseView()
            manifest = view.fit(stream, ["dynamic"])
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        self.assertIn("dynamic", manifest.consumed_fields)
        # Materializing 1,200 stays x 80 steps x 16 floats would exceed 50+ MB;
        # streaming keeps peak Python allocation well under 15 MB.
        self.assertLess(peak_bytes, 15 * 1024 * 1024)

        # Single-pass iterator callers continue to work safely.
        one_shot = iter(
            [
                {
                    "dynamic": SeriesNode(
                        [Numeric(np.array([1.0, 2.0]), spec=ColumnSpec(("a", "b")))],
                        time=np.array([0.0]),
                        axis="icu_admission [hours]",
                    )
                }
                for _ in range(3)
            ]
        )
        m2 = DenseView().fit(one_shot, ["dynamic"])
        self.assertIn("dynamic", m2.consumed_fields)

    def test_heterogeneous_axis_origins_and_empty_candidates_rejected(self):
        spec = ColumnSpec(("hr [bpm]",))
        mixed_origin_samples = [
            {
                "dyn": SeriesNode(
                    [Numeric(np.array([80.0]), spec=spec)],
                    time=np.array([1.0]),
                    axis="adm [days]",
                )
            },
            {
                "dyn": SeriesNode(
                    [Numeric(np.array([85.0]), spec=spec)],
                    time=np.array([1.0]),
                    axis="birth [days]",
                )
            },
        ]
        with self.assertRaisesRegex(ValueError, "heterogeneous axis origins"):
            EventView().fit(mixed_origin_samples, ["dyn"])

        # Alignable same-origin units (hours vs minutes) remain valid.
        alignable_samples = [
            {
                "dyn": SeriesNode(
                    [Numeric(np.array([80.0]), spec=spec)],
                    time=np.array([1.0]),
                    axis="adm [hours]",
                )
            },
            {
                "dyn": SeriesNode(
                    [Numeric(np.array([85.0]), spec=spec)],
                    time=np.array([120.0]),
                    axis="adm [minutes]",
                )
            },
        ]
        ev_view = EventView()
        ev_view.fit(alignable_samples, ["dyn"])
        self.assertIn("events", ev_view.manifest.consumed_fields)

        # Empty candidate selection (e.g. include_fields=[]) is rejected.
        with self.assertRaisesRegex(ValueError, "could not consume any input fields"):
            DenseView(include_fields=[]).fit(alignable_samples, ["dyn"])

        # TabularView(on_unsupported="drop") drops empty EventSeries cleanly.
        empty_es_samples = [
            {
                "e": EventSeries(
                    time=np.array([], dtype=np.float64),
                    axis="adm [hours]",
                    codes=[],
                ),
                "x": Numeric(np.array([1.0]), spec=ColumnSpec(("x",))),
            }
            for _ in range(2)
        ]
        t_view = TabularView(on_unsupported="drop")
        t_man = t_view.fit(empty_es_samples, ["e", "x"])
        self.assertIn("x", t_man.consumed_fields)
        self.assertIn("e", t_man.dropped_fields)


@dataclass(frozen=True)
class _ScaleNumericReducer:
    factor: float

    def __call__(self, rec):
        return Numeric(np.asarray(rec.data, dtype=np.float64) * self.factor, spec=rec.spec)


class _LegacyCountingTask(BaseTask):
    """Legacy input_schema task used to verify 0ms fast-fail with view=."""

    task_name = "legacy_fast_fail_task"
    input_schema: ClassVar[dict[str, str]] = {"value": "tensor"}
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __call__(self, patient):
        CALLS["count"] += 1
        return [
            {
                "patient_id": patient.patient_id,
                "value": [float(ev.value)],
                "label": 0,
            }
            for ev in patient.get_events("events")
        ]


class _MultimodalWorkerTask(BaseTask):
    """Top-level record task with Image + Numeric for num_workers=2 E2E test."""

    task_name = "multimodal_mp_task"
    input_fields = ("vitals", "cxr")
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __call__(self, patient):
        idx = int(patient.patient_id[1:])
        evs = list(patient.get_events("events"))
        val = float(evs[0].value) if evs else 0.0
        return [
            {
                "patient_id": patient.patient_id,
                "vitals": Numeric(np.asarray([val], dtype=np.float64), spec=HR_SPEC),
                "cxr": Image(path=f"p{idx}.png"),
                "label": idx % 2,
            }
        ]


class TestMVPRegressions(unittest.TestCase):
    """Regression suite for P0 correctness, safety, and multiprocessing."""

    def test_transform_time_axis_validation_and_unit_conversion(self):
        spec = ColumnSpec(("hr [bpm]",))
        train = [
            {
                "dyn": SeriesNode(
                    [
                        Numeric(np.array([80.0]), spec=spec),
                        Numeric(np.array([90.0]), spec=spec),
                    ],
                    time=np.array([1.0, 2.0]),
                    axis="icu_admission [hours]",
                ),
                "ev": EventSeries(
                    time=np.array([1.0, 3.0]),
                    axis="icu_admission [hours]",
                    codes=["HR", "HR"],
                    values=np.array([80.0, 90.0]),
                    namespace="LAB",
                ),
            }
            for _ in range(3)
        ]
        # Alignable axis (minutes -> hours) converts cleanly.
        held_out_minutes = {
            "dyn": SeriesNode(
                [Numeric(np.array([85.0]), spec=spec)],
                time=np.array([120.0]),
                axis="icu_admission [minutes]",
            ),
            "ev": EventSeries(
                time=np.array([180.0]),
                axis="icu_admission [minutes]",
                codes=["HR"],
                values=np.array([85.0]),
                namespace="LAB",
            ),
        }
        # Incompatible origin axis must raise ValueError at transform time.
        held_out_wrong_origin = {
            "dyn": SeriesNode(
                [Numeric(np.array([85.0]), spec=spec)],
                time=np.array([1.0]),
                axis="birth [hours]",
            ),
            "ev": EventSeries(
                time=np.array([1.0]),
                axis="birth [hours]",
                codes=["HR"],
                values=np.array([85.0]),
                namespace="LAB",
            ),
        }
        # Missing axis (None) must raise ValueError when fitted axis is set.
        held_out_none_axis = {
            "dyn": SeriesNode(
                [Numeric(np.array([85.0]), spec=spec)],
                time=np.array([1.0]),
                axis=None,
            ),
            "ev": EventSeries(
                time=np.array([1.0]),
                axis=None,
                codes=["HR"],
                values=np.array([85.0]),
                namespace="LAB",
            ),
        }
        # Untimed SeriesNode on a timed fitted view must raise ValueError.
        held_out_untimed = {
            "dyn": SeriesNode([Numeric(np.array([85.0]), spec=spec)]),
            "ev": held_out_minutes["ev"],
        }

        for view_cls in (DenseView, JaggedView, TabularView, EventView):
            view = view_cls()
            view.fit(train, ["dyn", "ev"])
            converted = view.transform(held_out_minutes)
            if view_cls is EventView:
                from pyhealth.views.events import ORIGIN

                # 120 minutes == 2.0 hours, 180 minutes == 3.0 hours from ORIGIN
                self.assertEqual(
                    converted["events"][0][0] - ORIGIN,
                    timedelta(hours=2.0),
                )
                self.assertEqual(
                    converted["events"][1][0] - ORIGIN,
                    timedelta(hours=3.0),
                )
            elif view_cls is JaggedView:
                # JaggedFeatureProcessor stores time tensor as part of the tuple.
                # Verify 120 min converted to 2.0 h and 180 min converted to 3.0 h.
                self.assertAlmostEqual(
                    float(view._adapters["dyn"](held_out_minutes["dyn"])["time"][0]),
                    2.0,
                    places=6,
                )
                self.assertAlmostEqual(
                    float(view._adapters["ev"](held_out_minutes["ev"])["time"][0]),
                    3.0,
                    places=6,
                )
            with self.assertRaises(ValueError):
                view.transform(held_out_wrong_origin)
            with self.assertRaises(ValueError):
                view.transform(held_out_none_axis)
            if view_cls is not EventView:
                with self.assertRaises(ValueError):
                    view.transform(held_out_untimed)

        # EventView overflow (e.g. 1e308 hours) raises clean ValueError.
        ev_view = EventView()
        ev_view.fit(train, ["dyn"])
        overflow_sample = {
            "dyn": SeriesNode(
                [Numeric(np.array([80.0]), spec=spec)],
                time=np.array([1e308]),
                axis="icu_admission [hours]",
            )
        }
        with self.assertRaisesRegex(ValueError, "overflow"):
            ev_view.transform(overflow_sample)

    def test_event_and_llm_views_require_fit_before_transform(self):
        sample = {
            "note": Text("chest pain"),
            "label": 1,
        }
        with self.assertRaises(RuntimeError):
            EventView().transform(sample)
        with self.assertRaises(RuntimeError):
            LLMTextView().transform(sample)

    def test_sample_builder_string_view_and_in_memory_parity(self):
        samples = [
            {
                "patient_id": f"p{i}",
                "vitals": Numeric(np.array([60.0 + i]), spec=HR_SPEC),
                "label": i % 2,
            }
            for i in range(6)
        ]
        split = PatientSplit(ratios=(0.5, 0.25, 0.25), seed=7)
        ds = create_sample_dataset(
            samples=samples,
            input_schema={},
            output_schema={"label": "binary"},
            view="dense",
            input_fields=("vitals",),
            split=split,
            in_memory=True,
        )
        self.assertEqual(ds.view, "dense")
        self.assertEqual(ds.fit_split, split.to_dict())
        self.assertIsInstance(ds.storage_format, int)

        with self.assertRaises(TypeError):
            create_sample_dataset(
                samples=samples,
                input_schema={},
                output_schema={"label": "binary"},
                view=123,
                input_fields=("vitals",),
                in_memory=True,
            )

    def test_dense_view_empty_series_held_out_runs_rnn_without_crash(self):
        spec = ColumnSpec(("hr [bpm]", "rr [bpm]"))
        samples = [
            {
                "patient_id": f"p{i}",
                "dynamic": SeriesNode(
                    [
                        Numeric(np.array([70.0 + i, 16.0]), spec=spec),
                        Numeric(np.array([72.0 + i, 18.0]), spec=spec),
                    ],
                    time=np.array([0.0, 1.0]),
                    axis="icu_admission [hours]",
                ),
                "label": i % 2,
            }
            for i in range(6)
        ]
        # Replace last patient's series with an empty SeriesNode([]) (held-out).
        samples[-1]["dynamic"] = SeriesNode(
            [],
            time=np.array([], dtype=np.float64),
            axis="icu_admission [hours]",
        )
        ds = create_sample_dataset(
            samples=samples,
            input_schema={},
            output_schema={"label": "binary"},
            view=DenseView(),
            input_fields=("dynamic",),
            split=PatientSplit(ratios=(0.67, 0.16, 0.17), seed=0),
            in_memory=True,
        )
        val, mask = ds[-1]["dynamic"]
        self.assertEqual(val.shape[0], 1)
        self.assertEqual(mask.tolist(), [0.0])

        # An all-empty batch (containing only the empty-series sample) runs RNN cleanly.
        model = RNN(dataset=ds, embedding_dim=8, hidden_dim=8)
        empty_only = ds.subset([len(ds) - 1])
        batch = next(iter(get_dataloader(empty_only, batch_size=1, shuffle=False)))
        out = model(**batch)
        self.assertEqual(tuple(out["logit"].shape), (1, 1))
        self.assertTrue(torch.isfinite(out["logit"]).all())

    def test_set_task_fast_fails_legacy_task_and_input_processors_with_view(self):
        from pyhealth.processors import TensorProcessor

        with tempfile.TemporaryDirectory() as tmp:
            base = _make_base_dataset(tmp, n_patients=4)
            CALLS["count"] = 0
            legacy = _LegacyCountingTask()
            with self.assertRaisesRegex(ValueError, "legacy input_schema"):
                base.set_task(legacy, view="dense")
            self.assertEqual(CALLS["count"], 0)
            self.assertFalse((base.cache_dir / "tasks").exists())

            rec_task = CountingYAIBTask()
            with self.assertRaisesRegex(ValueError, "Cannot pass both 'view' and 'input_processors'"):
                base.set_task(
                    rec_task,
                    view="dense",
                    input_processors={"dynamic": TensorProcessor()},
                )
            self.assertEqual(CALLS["count"], 0)
            self.assertFalse((base.cache_dir / "tasks").exists())

    def test_tabular_view_rejects_non_finite_event_time_and_inf_values(self):
        valid = [
            {
                "ev": EventSeries(
                    time=np.array([1.0, 2.0]),
                    axis="adm [hours]",
                    codes=["A", "A"],
                    values=np.array([10.0, np.nan]),
                    namespace="LAB",
                )
            }
            for _ in range(2)
        ]
        view = TabularView()
        view.fit(valid, ["ev"])
        # NaN measurement value is permitted (treated as missing).
        out = view.transform(valid[0])
        self.assertTrue(torch.isfinite(out["ev"]).all())

        # NaN timestamp must raise ValueError.
        bad_time = {
            "ev": EventSeries(
                time=np.array([np.nan, 2.0]),
                axis="adm [hours]",
                codes=["A", "A"],
                values=np.array([10.0, 12.0]),
                namespace="LAB",
            )
        }
        with self.assertRaisesRegex(ValueError, "finite"):
            view.transform(bad_time)

        # +/-Inf measurement value must raise ValueError.
        bad_val = {
            "ev": EventSeries(
                time=np.array([1.0, 2.0]),
                axis="adm [hours]",
                codes=["A", "A"],
                values=np.array([10.0, np.inf]),
                namespace="LAB",
            )
        }
        with self.assertRaisesRegex(ValueError, "inf"):
            view.transform(bad_val)

    def test_set_task_multiprocessing_workers_with_reducers_and_drop_modalities(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = _make_base_dataset(tmp, n_patients=12)
            task = _MultimodalWorkerTask()
            split = PatientSplit(ratios=(0.6, 0.2, 0.2), seed=11)
            view = DenseView(
                field_reducers={"vitals": _ScaleNumericReducer(2.0)},
                drop_modalities=(Image,),
                normalize=False,
                missing_indicator=False,
            )
            train, val, test = base.set_task(
                task, view=view, split=split, num_workers=2
            )
            try:
                self.assertEqual(len(train) + len(val) + len(test), 12)
                self.assertEqual(train.view, "dense")
                self.assertIn("cxr", train.view_manifest.dropped_fields)
                # Verify reducer was applied inside worker processes and DataLoader works.
                loader = get_dataloader(train, batch_size=4, shuffle=False)
                batches = list(loader)
                self.assertGreater(len(batches), 0)
                total = sum(b["vitals"].shape[0] for b in batches)
                self.assertEqual(total, len(train))
            finally:
                train.close()
                val.close()
                test.close()


if __name__ == "__main__":
    unittest.main()
