"""Task views (new contract): Record IR + FieldMetadata -> independent TaskView.

Migrated from PR #1590's ``BaseTask.views`` / ``YAIBMortalityMIMIC4(view=...)``
API. Tasks now emit lossless ``Record`` samples; views are chosen at
``dataset.set_task(task, view=..., split=...)`` time (or via
``create_sample_dataset(..., view=...)`` in these unit tests).
"""

import importlib.util
import inspect
import math
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch

from pyhealth import models
from pyhealth.data.records import Axis, Numeric, SeriesNode
from pyhealth.datasets import (
    BaseDataset,
    PatientSplit,
    SubjectSplit,
    create_sample_dataset,
    get_dataloader,
)
from pyhealth.models import RNN, RNN_V2, BaseModel, SequenceEmbeddingModel
from pyhealth.processors.base_processor import FeatureProcessor
from pyhealth.tasks import YAIBAKIMIMIC4, BaseTask, YAIBMortalityMIMIC4
from pyhealth.views import (
    DenseView,
    EventView,
    JaggedView,
    TabularView,
    TaskView,
)

N_PATIENTS = 30

CONFIG = """version: "1.0"
tables:
  events:
    file_path: "events.csv"
    patient_id: "patient_id"
    timestamp: "time"
    attributes:
      - "value"
"""

CALLS = {"count": 0}


class RecordValueTask(BaseTask):
    """Record-based task over the tiny ``events`` table used in TestSetTaskWithViews."""

    task_name = "record_view_task"
    input_fields = ("value",)
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __init__(self, keep_odd: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.keep_odd = keep_odd

    def __call__(self, patient):
        CALLS["count"] += 1
        index = int(patient.patient_id[1:])
        if not self.keep_odd and index % 2:
            return []
        return [
            {
                "patient_id": patient.patient_id,
                "value": Numeric(np.asarray([float(event.value)], dtype=np.float64)),
                "label": (index // 2) % 2,
            }
            for event in patient.get_events("events")
        ]


class UndeclaredModel(BaseModel):
    pass


def _yaib_samples(n=16):
    """Synthetic lossless YAIB-shaped stays: SeriesNode[Numeric] + Numeric."""
    rng = np.random.default_rng(0)
    n_dynamic = len(YAIBMortalityMIMIC4.DYNAMIC_FEATURES)
    n_static = len(YAIBMortalityMIMIC4.STATIC_FEATURES)
    samples = []
    for i in range(n):
        hours = int(rng.integers(5, 25))
        dynamic = rng.normal(size=(hours, n_dynamic))
        dynamic[rng.random((hours, n_dynamic)) < 0.6] = np.nan
        dynamic[:, 7] = np.nan  # a feature never measured
        static = rng.normal(size=n_static)
        if i % 3 == 0:
            static[i % n_static] = np.nan
        samples.append(
            {
                "patient_id": f"p{i}",
                "dynamic": SeriesNode(
                    [Numeric(np.asarray(row, dtype=np.float64)) for row in dynamic],
                    time=np.arange(hours, dtype=np.float64),
                    axis=Axis("icu_admission", "hours"),
                ),
                "static": Numeric(np.asarray(static, dtype=np.float64)),
                "mortality": i % 2,
            }
        )
    return samples


def _yaib_dataset(view, samples=None, task_cls=YAIBMortalityMIMIC4):
    return create_sample_dataset(
        _yaib_samples() if samples is None else samples,
        {},
        YAIBMortalityMIMIC4.output_schema,
        view=view,
        field_metadata=dict(task_cls.field_metadata),
        input_fields=tuple(task_cls.input_fields),
    )


def _declaring(view):
    """Names of exported concrete models declaring ``view`` (bases excluded)."""
    excluded = {"GradientBoostedTreeModel", "EHRFoundationModelBase"}
    return {
        name
        for name, obj in vars(models).items()
        if isinstance(obj, type)
        and issubclass(obj, BaseModel)
        and not inspect.isabstract(obj)
        and not getattr(obj, "building_block", False)
        and name not in excluded
        and view in (getattr(obj, "accepted_views", ()) or ())
    }


class TestYAIBFieldMetadata(unittest.TestCase):
    def test_no_views_attribute_on_base_task(self):
        self.assertFalse(hasattr(BaseTask, "views"))
        self.assertFalse(hasattr(YAIBMortalityMIMIC4(), "views"))
        # The old constructor kwargs are gone.
        with self.assertRaises(TypeError):
            YAIBMortalityMIMIC4(view="dense")  # type: ignore[call-arg]

    def test_three_datasets_define_identical_field_metadata(self):
        """Each task file is self-contained, so the copies must not drift."""
        from pyhealth.tasks import YAIBMortalityEICU, YAIBMortalityMIMIC3

        def shape(task_cls):
            return {
                key: {
                    "columns": [
                        (c.name, c.unit, c.code, c.namespace, c.role,
                         None if c.categories is None else dict(c.categories))
                        for c in meta.columns
                    ],
                    "axis": None if meta.axis is None else (meta.axis.origin, meta.axis.unit),
                    "description": meta.description,
                }
                for key, meta in task_cls.field_metadata.items()
            }

        ours = shape(YAIBMortalityMIMIC4)
        for other in (YAIBMortalityMIMIC3, YAIBMortalityEICU):
            self.assertEqual(shape(other), ours)
            # Feature counts may differ in principle; column names are the contract.
            self.assertEqual(
                [c.name for c in other.field_metadata["dynamic"].columns],
                list(other.DYNAMIC_FEATURES),
            )
        self.assertEqual(YAIBMortalityMIMIC4.input_schema, {})
        self.assertEqual(YAIBMortalityMIMIC4.input_fields, ("dynamic", "static"))
        dynamic = YAIBMortalityMIMIC4.field_metadata["dynamic"]
        self.assertEqual(dynamic.axis, Axis("icu_admission", "hours"))
        self.assertEqual([c.code for c in dynamic.columns[:2]], ["YAIB/alb", "YAIB/alp"])
        static_cols = {c.name: c for c in YAIBMortalityMIMIC4.field_metadata["static"].columns}
        self.assertEqual(static_cols["age"].role, "age")
        self.assertEqual(static_cols["age"].unit, "years")
        self.assertEqual(static_cols["sex"].categories, {0.0: "female", 1.0: "male"})
        self.assertEqual(static_cols["height"].unit, "cm")
        self.assertEqual(static_cols["weight"].unit, "kg")

    def test_for_model_selects_the_view(self):
        self.assertIsInstance(TaskView.for_model(RNN_V2), JaggedView)
        self.assertIsInstance(TaskView.for_model(RNN), DenseView)
        with self.assertRaisesRegex(ValueError, "accepted_views"):
            TaskView.for_model(UndeclaredModel)


class TestSetTaskWithViews(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name) / "data"
        root.mkdir()
        rows = ["patient_id,time,value"]
        for k in range(N_PATIENTS):
            for v in range(1 + k % 2):
                rows.append(f"p{k:03d},2020-01-{1 + v:02d} 00:00:00,{1.0 + k + v}")
        (root / "events.csv").write_text("\n".join(rows) + "\n")
        (root / "config.yaml").write_text(CONFIG)
        cls.dataset = BaseDataset(
            root=str(root),
            tables=["events"],
            dataset_name="ViewDataset",
            config_path=str(root / "config.yaml"),
            cache_dir=str(Path(cls.tmp.name) / "cache"),
            num_workers=1,
        )
        cls.plan = SubjectSplit.load_or_draw(
            cls.dataset, "seed0", PatientSplit((0.6, 0.2, 0.2), seed=0)
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _set(self, task, view):
        return self.dataset.set_task(task, view=view, split=self.plan, num_workers=1)

    def _task_dir(self):
        dirs = list((Path(self.dataset.cache_dir) / "tasks").glob("record_view_task_*"))
        self.assertEqual(len(dirs), 1)
        return dirs[0]

    def test_split_is_saved_and_reloaded(self):
        path = Path(self.dataset.cache_dir) / "splits" / "seed0.json"
        self.assertTrue(path.exists())
        again = SubjectSplit.load_or_draw(
            self.dataset, "seed0", PatientSplit((0.6, 0.2, 0.2), seed=0)
        )
        self.assertEqual(again, self.plan)
        with self.assertRaisesRegex(ValueError, "drawn with"):
            SubjectSplit.load_or_draw(self.dataset, "seed0", PatientSplit((0.5, 0.5), seed=9))

    def test_views_share_samples_labels_and_split(self):
        dense = self._set(RecordValueTask(), DenseView())
        tabular = self._set(RecordValueTask(), TabularView())
        for part_dense, part_tabular, patients in zip(dense, tabular, self.plan.subjects):
            rows_dense = [
                (part_dense[i]["patient_id"], int(part_dense[i]["label"]))
                for i in range(len(part_dense))
            ]
            rows_tabular = [
                (part_tabular[i]["patient_id"], int(part_tabular[i]["label"]))
                for i in range(len(part_tabular))
            ]
            self.assertEqual(rows_dense, rows_tabular)
            self.assertTrue({pid for pid, _ in rows_dense} <= set(patients))
        self.assertEqual(dense[0].view, "dense")
        self.assertEqual(tabular[0].view, "tabular")

    def test_views_share_one_task_cache(self):
        self._set(RecordValueTask(), DenseView())
        self._set(RecordValueTask(), TabularView())
        self._set(RecordValueTask(), DenseView(normalize=False))
        built = list(self._task_dir().glob("samples_*.ld/index.json"))
        self.assertGreaterEqual(len(built), 3)
        # A different cohort is another task cache.
        self._set(RecordValueTask(keep_odd=False), DenseView())
        dirs = list((Path(self.dataset.cache_dir) / "tasks").glob("record_view_task_*"))
        self.assertEqual(len(dirs), 2)

    def test_cache_isolation_across_view_configs(self):
        normalized, _, _ = self._set(RecordValueTask(), DenseView(normalize=True))
        plain, _, _ = self._set(RecordValueTask(), DenseView(normalize=False))
        self.assertFalse(
            torch.allclose(normalized[0]["value"], plain[0]["value"], atol=1e-6)
        )

    def test_statistics_come_from_the_training_part(self):
        train, _, _ = self._set(RecordValueTask(), DenseView())
        # Rebuild the expected values fitting only on training patients' records.
        task = RecordValueTask()
        raw = []
        for pid in self.plan.subjects[0]:
            raw.extend(task(self.dataset.get_patient(pid)))
        expected = create_sample_dataset(
            raw,
            {},
            RecordValueTask.output_schema,
            view=DenseView(),
            field_metadata={},
            input_fields=("value",),
        )
        for i in range(len(train)):
            self.assertTrue(torch.allclose(train[i]["value"], expected[i]["value"]))

    def test_fitted_view_needs_a_split_but_event_and_llm_do_not(self):
        for view in (DenseView(), JaggedView(), TabularView()):
            with self.subTest(view=view.name), self.assertRaisesRegex(
                ValueError, "requires fit on the training split"
            ):
                self.dataset.set_task(RecordValueTask(), view=view, num_workers=1)
        for view in (EventView(),):
            ds = self.dataset.set_task(RecordValueTask(), view=view, num_workers=1)
            self.assertEqual(ds.view, "events")
        from pyhealth.views import LLMTextView

        ds = self.dataset.set_task(RecordValueTask(), view=LLMTextView(), num_workers=1)
        self.assertEqual(ds.view, "llm_text")
        self.assertIn("prompt", ds[0])

    def test_record_task_without_view_raises(self):
        with self.assertRaisesRegex(ValueError, "view is required"):
            self.dataset.set_task(RecordValueTask(), split=self.plan, num_workers=1)

    def test_model_rejects_a_view_it_does_not_read(self):
        train, _, _ = self._set(RecordValueTask(), DenseView())
        with self.assertRaisesRegex(ValueError, "reads the views 'jagged'"):
            RNN_V2(train, embedding_dim={"value": [{"values": 4}]})
        # Transformer reads dense, so it builds fine on the dense part.
        models.Transformer(train)
        with self.assertLogs("pyhealth.models.base_model", "WARNING") as logs:
            UndeclaredModel(train)
        self.assertIn("declares no accepted_views", logs.output[0])


DENSE_MODELS = [
    "RNN", "MultimodalRNN", "TCN", "Transformer", "RETAIN", "MultimodalRETAIN",
    "AdaCare", "MultimodalAdaCare", "ConCare", "GRASP", "Agent", "JambaEHR",
    "StageNet", "StageAttentionNet", "MLP", "LogisticRegression", "KnowRare",
    "BEHRT", "BiteNet", "UDC", "CNN", "GCN", "GAT", "Deepr", "EHRMamba",
    "MAESTRO",
]
PADDING_DEPENDENT = {"GRASP", "Agent", "MAESTRO"}
TABULAR_MODELS = [
    "LogisticRegression", "MLP", "XGBoostModel", "LightGBMModel", "CaliForest",
    "SequenceTransformerNetwork",
]
TREE_PACKAGES = {"XGBoostModel": "xgboost", "LightGBMModel": "lightgbm"}


class TestDenseView(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = _yaib_samples()
        cls.n_dynamic = len(YAIBMortalityMIMIC4.DYNAMIC_FEATURES)
        cls.dense = _yaib_dataset(DenseView(), cls.samples)
        cls.jagged = _yaib_dataset(JaggedView(), cls.samples)

    def test_dense_values_equal_the_jagged_view(self):
        f = self.n_dynamic
        for i in range(len(self.samples)):
            value, mask = self.dense[i]["dynamic"]
            jagged_value, jagged_missing, _ = self.jagged[i]["dynamic"]
            self.assertEqual(value.shape, (jagged_value.shape[0], 2 * f))
            self.assertTrue(torch.allclose(value[:, :f], jagged_value.float(), atol=1e-5))
            self.assertTrue(torch.equal(value[:, f:].bool(), jagged_missing))
            self.assertTrue(torch.equal(mask, torch.ones(value.shape[0])))
            static = self.dense[i]["static"]
            jagged_static = self.jagged[i]["static"][0].float().reshape(-1)
            self.assertTrue(torch.allclose(static[: len(jagged_static)], jagged_static, atol=1e-5))

    def test_forward_fill_then_training_mean(self):
        nan = float("nan")
        from pyhealth.processors import DenseSeriesProcessor

        processor = DenseSeriesProcessor(missing_indicator=False)
        train = [{"x": {"time": [0, 1], "values": [[1.0, nan], [3.0, nan]]}}]
        processor.fit(train, "x")
        value, mask = processor.process(
            {"time": [0, 1, 2], "values": [[nan, 5.0], [3.0, nan], [nan, nan]]}
        )
        self.assertEqual(value[:, 0].tolist(), [0.0, 1.0, 1.0])
        self.assertEqual(value[:, 1].tolist(), [5.0, 5.0, 5.0])
        self.assertEqual(mask.tolist(), [1.0, 1.0, 1.0])

    def test_padding_does_not_change_a_prediction(self):
        alone = next(iter(get_dataloader(self.dense.subset([0]), batch_size=1)))
        batch = next(iter(get_dataloader(self.dense, batch_size=len(self.samples))))
        self.assertLess(alone["dynamic"][0].shape[1], batch["dynamic"][0].shape[1])
        for name in DENSE_MODELS:
            if name in PADDING_DEPENDENT:
                continue
            with self.subTest(model=name):
                torch.manual_seed(0)
                model = getattr(models, name)(self.dense).eval()
                with torch.no_grad():
                    difference = model(**alone)["logit"][0] - model(**batch)["logit"][0]
                self.assertLess(float(difference.abs().max()), 1e-4)

    def test_models_that_accept_dense_train_on_it(self):
        batch = next(iter(get_dataloader(self.dense, batch_size=8)))
        for name in DENSE_MODELS:
            with self.subTest(model=name):
                model_class = getattr(models, name)
                self.assertIsInstance(TaskView.for_model(model_class), DenseView)
                torch.manual_seed(0)
                output = model_class(self.dense)(**batch)
                output["loss"].backward()
                self.assertTrue(bool(torch.isfinite(output["loss"])))

    def test_declared_models_are_the_tested_ones(self):
        self.assertEqual(_declaring("dense"), set(DENSE_MODELS))

    def test_models_that_accept_jagged_run_on_it(self):
        self.assertEqual(_declaring("jagged"), {"RNN_V2", "SequenceTransformerNetwork"})
        widths = {"dynamic": [{"values": 8}], "static": [{"values": 8}]}
        builders = {
            "RNN_V2": lambda: RNN_V2(self.jagged, embedding_dim=widths),
            "SequenceTransformerNetwork": lambda: models.SequenceTransformerNetwork(self.jagged),
        }
        batch = next(iter(get_dataloader(self.jagged, batch_size=8)))
        for name, build in builders.items():
            with self.subTest(model=name):
                torch.manual_seed(0)
                output = build()(**batch)
                output["loss"].backward()
                self.assertTrue(bool(torch.isfinite(output["loss"])))
                self.assertEqual(tuple(output["y_prob"].shape), (8, 1))

    def test_knowrare_pretraining_leaves_padded_steps_out(self):
        torch.manual_seed(0)
        model = models.KnowRare(self.dense).eval()
        lengths = [len(self.samples[i]["dynamic"].data) for i in (0, 1)]
        self.assertNotEqual(lengths[0], lengths[1])
        with torch.no_grad():
            alone = [
                float(model.pretrain_loss(**next(iter(get_dataloader(
                    self.dense.subset([i]), batch_size=1)))))
                for i in (0, 1)
            ]
            padded = float(model.pretrain_loss(**next(iter(get_dataloader(
                self.dense.subset([0, 1]), batch_size=2)))))
        targets = [n - 1 for n in lengths]
        expected = sum(t * loss for t, loss in zip(targets, alone)) / sum(targets)
        self.assertTrue(math.isfinite(padded))
        self.assertAlmostEqual(padded, expected, places=5)

    def test_multimodal_models_run_the_series_through_their_sequence_layer(self):
        for name in ("MultimodalRNN", "MultimodalRETAIN", "MultimodalAdaCare"):
            with self.subTest(model=name):
                model = getattr(models, name)(self.dense)
                self.assertEqual(model.sequential_features, ["dynamic"])
                self.assertEqual(model.non_sequential_features, ["static"])

    def test_concare_takes_the_static_record_as_its_static_input(self):
        model = models.ConCare(self.dense)
        self.assertEqual(model.static_key, "static")
        self.assertEqual(model.dynamic_feature_keys, ["dynamic"])

    def test_a_wrong_view_error_names_the_models_that_read_it(self):
        with self.assertRaisesRegex(
            ValueError,
            r"reads the views 'dense'.*use a model that reads 'jagged': "
            r"RNN_V2, SequenceTransformerNetwork\.",
        ):
            models.Transformer(self.jagged)

    def test_per_step_labels_need_a_per_step_model(self):
        samples = []
        for sample in self.samples[:4]:
            hours = sample["dynamic"].time.tolist()
            samples.append(
                {
                    "patient_id": sample["patient_id"],
                    "dynamic": sample["dynamic"],
                    "static": sample["static"],
                    "aki": {"time": hours, "values": [[0.0] for _ in hours]},
                }
            )
        dataset = create_sample_dataset(
            samples,
            {},
            YAIBAKIMIMIC4.output_schema,
            view=DenseView(),
            field_metadata=dict(YAIBMortalityMIMIC4.field_metadata),
            input_fields=("dynamic", "static"),
        )
        for name in ("RNN", "Transformer"):
            with self.subTest(model=name), self.assertRaisesRegex(
                ValueError,
                r"one prediction per sample, but 'aki' is labelled per time "
                r"step.*RNN_V2 \(reads 'jagged'\)\.",
            ):
                getattr(models, name)(dataset)

    def test_building_a_dense_model_does_not_warn(self):
        with self.assertNoLogs("pyhealth.models.base_model", "WARNING"):
            models.RNN(self.dense)

    def test_building_rnn_v2_does_not_warn(self):
        self.assertTrue(SequenceEmbeddingModel.building_block)
        with self.assertNoLogs("pyhealth.models.base_model", "WARNING"):
            RNN_V2(
                self.jagged,
                embedding_dim={"dynamic": [{"values": 8}], "static": [{"values": 8}]},
            )

    def test_rnn_v2_gives_the_view_error(self):
        with self.assertRaisesRegex(ValueError, "reads the views 'jagged'"):
            RNN_V2(self.dense, embedding_dim={"dynamic": [{"values": 8}]})


class TestUnpackFeature(unittest.TestCase):
    def test_a_processor_without_schema_gives_time_and_value(self):
        from pyhealth.models.utils import schema_names, unpack_feature

        class Legacy(FeatureProcessor):
            def process(self, value):
                return value

        time, value = torch.arange(3), torch.ones(2, 3, 4)
        self.assertEqual(schema_names(Legacy()), ())
        got, mask = unpack_feature(Legacy(), (time, value))
        self.assertIs(got, value)
        self.assertIsNone(mask)


class TestTabularView(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = _yaib_samples()
        cls.n_dynamic = len(YAIBMortalityMIMIC4.DYNAMIC_FEATURES)
        cls.tabular = _yaib_dataset(TabularView(), cls.samples)
        cls.dense = _yaib_dataset(DenseView(), cls.samples)

    def test_summaries_of_the_dense_values(self):
        f = self.n_dynamic
        for i in range(len(self.samples)):
            vector = self.tabular[i]["dynamic"]
            self.assertEqual(vector.shape, (5 * f,))
            value, _ = self.dense[i]["dynamic"]
            series, missing = value[:, :f], value[:, f:]
            expected = torch.cat([
                series[-1], series.mean(0), series.min(0).values,
                series.max(0).values, 1 - missing.mean(0),
            ])
            self.assertTrue(torch.allclose(vector, expected, atol=1e-5))
            self.assertTrue(torch.equal(self.tabular[i]["static"], self.dense[i]["static"]))

    def test_width_does_not_depend_on_the_stay_length(self):
        widths = {self.tabular[i]["dynamic"].shape for i in range(len(self.samples))}
        self.assertEqual(len(widths), 1)

    def test_unknown_summary_is_rejected(self):
        from pyhealth.processors import TabularSeriesProcessor

        with self.assertRaisesRegex(ValueError, "summaries must be"):
            TabularSeriesProcessor(summaries=["median"])
        with self.assertRaisesRegex(ValueError, "summaries must be"):
            _yaib_dataset(TabularView(summaries=["median"]), self.samples[:2])

    def test_empty_series_is_rejected(self):
        processor = self.tabular.input_processors["dynamic"]
        with self.assertRaisesRegex(ValueError, "at least one time step"):
            processor.process({"time": [], "values": []})

    def test_models_that_accept_tabular_run_on_it(self):
        batch = next(iter(get_dataloader(self.tabular, batch_size=8)))
        for name in TABULAR_MODELS:
            with self.subTest(model=name):
                package = TREE_PACKAGES.get(name)
                if package and importlib.util.find_spec(package) is None:
                    self.skipTest(f"{package} is not installed")
                model_class = getattr(models, name)
                if package or name == "CaliForest":
                    self.assertIsInstance(TaskView.for_model(model_class), TabularView)
                torch.manual_seed(0)
                model = model_class(self.tabular)
                loader = get_dataloader(self.tabular, batch_size=8)
                if package:
                    model.fit(loader, loader)
                elif name == "CaliForest":
                    model.fit(loader)
                output = model(**batch)
                if output["loss"].requires_grad:
                    output["loss"].backward()
                self.assertTrue(bool(torch.isfinite(output["loss"])))
                self.assertEqual(tuple(output["y_prob"].shape), (8, 1))

    def test_declared_models_are_the_tested_ones(self):
        self.assertEqual(_declaring("tabular"), set(TABULAR_MODELS))


class TestEventsView(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = _yaib_samples(8)
        cls.dataset = _yaib_dataset(EventView(), cls.samples)

    def test_one_event_per_measured_value(self):
        from pyhealth.processors.event_processor import ORIGIN

        names = YAIBMortalityMIMIC4.DYNAMIC_FEATURES
        for i, sample in enumerate(self.samples):
            values = np.stack([row.data for row in sample["dynamic"].data])
            events = self.dataset[i]["events"]
            self.assertEqual(len(events), int((~np.isnan(values)).sum()))
            rebuilt = np.full(values.shape, np.nan)
            for when, code, value, _unit in events:
                hour = round((when - ORIGIN).total_seconds() / 3600)
                rebuilt[hour, names.index(code.split("/", 1)[1])] = value
            self.assertTrue(np.allclose(rebuilt, values, equal_nan=True))

    def test_static_non_age_columns_are_dropped_in_manifest(self):
        dropped = self.dataset.view_manifest.dropped_fields
        for col in ("sex", "height", "weight"):
            self.assertIn(f"static.{col}", dropped)
        self.assertIn("events", self.dataset.view_manifest.consumed_fields)
        self.assertIn("birth_datetime", self.dataset.view_manifest.consumed_fields)

    def test_missing_age_gives_no_birth_time(self):
        from pyhealth.processors import EventBirthProcessor

        self.assertIsNone(EventBirthProcessor().process({"values": [[float("nan"), 1.0]]}))

    def test_birth_time_comes_from_the_age(self):
        from pyhealth.processors.event_processor import ORIGIN

        age = float(self.samples[1]["static"].data[0])
        if np.isnan(age):
            self.skipTest("synthetic sample 1 has no age")
        birth = self.dataset[1]["birth_datetime"]
        self.assertIsNotNone(birth)
        self.assertAlmostEqual((ORIGIN - birth).days / 365.25, age, places=2)

    def test_codes_can_be_mapped_to_a_model_vocabulary(self):
        dataset = _yaib_dataset(
            EventView(code_overrides={"crea": "LOINC/2160-0"}), self.samples[:2]
        )
        codes = {code for _when, code, _val, _unit in dataset[0]["events"]}
        self.assertIn("LOINC/2160-0", codes)
        self.assertNotIn("YAIB/crea", codes)

    def test_foundation_model_trains_on_the_events_view(self):
        try:
            from transformers import GPT2Config, GPT2Model
        except ImportError:
            self.skipTest("transformers is not installed")
        from pyhealth.models import CLMBR, HFEHRFoundationModel
        from pyhealth.models.ehr_fm import HFEHRTokenizer

        self.assertIsInstance(TaskView.for_model(HFEHRFoundationModel), EventView)
        self.assertIsInstance(TaskView.for_model(CLMBR), EventView)
        tokens = []
        for name in YAIBMortalityMIMIC4.DYNAMIC_FEATURES:
            for low, high in ((-1e308, 0.0), (0.0, 1e308)):
                tokens.append({
                    "code": f"YAIB/{name}", "type": "numerical_range",
                    "tokenization": {"unit": "None", "range_start": low, "range_end": high},
                })
        tokenizer = HFEHRTokenizer({"tokens": tokens})
        backbone = GPT2Model(GPT2Config(
            vocab_size=len(tokenizer), n_positions=64, n_embd=8, n_layer=1, n_head=2,
        ))
        model = HFEHRFoundationModel(
            self.dataset, backbone=backbone, tokenizer=tokenizer, max_length=64
        )
        self.assertEqual((model.events_key, model.birth_key), ("events", "birth_datetime"))
        batch = next(iter(get_dataloader(self.dataset, batch_size=4)))
        output = model(**batch)
        self.assertTrue(bool(torch.isfinite(output["loss"])))
        self.assertEqual(model.coverage_report()["coverage"], 1.0)

    def test_clmbr_runs_on_the_events_view(self):
        from pyhealth.models import CLMBR, CLMBRConfig

        inf = float("inf")
        dictionary = {"vocab": [
            {"type": "numeric", "code_string": f"YAIB/{name}",
             "val_start": low, "val_end": high}
            for name in YAIBMortalityMIMIC4.DYNAMIC_FEATURES
            for low, high in ((-inf, 0.0), (0.0, inf))
        ]}
        config = CLMBRConfig(
            vocab_size=len(dictionary["vocab"]), hidden_size=16,
            intermediate_size=24, n_heads=2, n_layers=1, attention_width=3,
        )
        torch.manual_seed(0)
        model = CLMBR(
            self.dataset, config=config, dictionary=dictionary, random_init=True
        )
        batch = next(iter(get_dataloader(self.dataset, batch_size=4)))
        output = model(**batch)
        self.assertTrue(bool(torch.isfinite(output["loss"])))
        self.assertEqual(tuple(output["y_prob"].shape), (4, 1))

    def test_declared_models_are_the_tested_ones(self):
        self.assertEqual(_declaring("events"), {"HFEHRFoundationModel", "CLMBR"})


if __name__ == "__main__":
    unittest.main()
