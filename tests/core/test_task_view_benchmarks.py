"""Real-world multimodal / LLM / classic-EHR benchmarks for TaskViews.

Each benchmark task mirrors a real PyHealth task family (CLIMB 12-lead ECG,
SHHS sleep staging, MedMod MIMIC-IV mortality, DearLLM / EHR text
serialization, MedLingo-style jargon expansion, MIMIC drug recommendation and
flat readmission) but emits lossless ``Record`` trees.  Every test drives the
real ``BaseDataset.set_task(task, view=..., split=...)`` pipeline against a
tiny in-memory-events CSV dataset, checks the auditable
``view_manifest`` (consumed / dropped fields), train-only vocabularies, and
runs real models (MLP, LogisticRegression, RNN, Transformer, RNN_V2,
CaliForest, CLMBR) end-to-end where the view/model pairing supports it.
"""

import tempfile
import unittest
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch

from pyhealth.data.records import (
    Code,
    CodeSet,
    ColumnSpec,
    EventSeries,
    Image,
    Numeric,
    Record,
    SeriesNode,
    Signal,
    StructNode,
    Text,
    Volume,
    axes_alignable,
    convert_axis_values,
    register_unit,
)
from pyhealth.datasets import BaseDataset, SubjectSplit, get_dataloader
from pyhealth.models import (
    CLMBR,
    MLP,
    RNN,
    RNN_V2,
    CaliForest,
    LogisticRegression,
    Transformer,
)
from pyhealth.models.clmbr import CLMBRConfig
from pyhealth.tasks import BaseTask
from pyhealth.views import (
    DenseView,
    EventView,
    JaggedView,
    LLMTextView,
    TabularView,
)

N_PATIENTS = 24

_TASK_CALL_COUNTS: dict[str, int] = {}

_CONFIG = """version: "1.0"
tables:
  events:
    file_path: "events.csv"
    patient_id: "patient_id"
    timestamp: "time"
    attributes:
      - "value"
"""

def _count_call(task_name: str) -> None:
    _TASK_CALL_COUNTS[task_name] = _TASK_CALL_COUNTS.get(task_name, 0) + 1


def _patient_index(patient: Any) -> int:
    return int(str(patient.patient_id)[1:])


def _demographics(index: int) -> StructNode:
    return StructNode(
        {
            "age": Numeric(
                np.array(40.0 + (index % 7) * 5.0),
                spec=ColumnSpec(("age [years]",)),
            ),
            "sex": Code("F" if index % 2 == 0 else "M", "sex"),
        }
    )


def _make_dataset(tmp_root: Path, name: str) -> BaseDataset:
    root = tmp_root / name
    root.mkdir(parents=True, exist_ok=True)
    rows = ["patient_id,time,value"]
    for k in range(N_PATIENTS):
        rows.append(f"p{k:03d},2020-01-01 00:00:00,{1.0 + k}")
    (root / "events.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (root / "config.yaml").write_text(_CONFIG, encoding="utf-8")
    return BaseDataset(
        root=str(root),
        tables=["events"],
        dataset_name=name,
        config_path=str(root / "config.yaml"),
        cache_dir=str(tmp_root / f"cache_{name}"),
        num_workers=1,
    )


def _split() -> SubjectSplit:
    ids = [f"p{k:03d}" for k in range(N_PATIENTS)]
    return SubjectSplit((ids[:16], ids[16:20], ids[20:]))


def _set_task(dataset: BaseDataset, task: BaseTask, view: Any):
    return dataset.set_task(task, view=view, split=_split(), num_workers=1)


def _batch(dataset: Any, size: int = 8) -> dict[str, Any]:
    return next(iter(get_dataloader(dataset, batch_size=min(size, len(dataset)))))


def _run_grad_model(case: unittest.TestCase, model: Any, dataset: Any) -> Any:
    torch.manual_seed(0)
    output = model(**_batch(dataset))
    case.assertTrue(bool(torch.isfinite(output["loss"])))
    if output["loss"].requires_grad:
        output["loss"].backward()
    return output


def _run_rnn_v2(case: unittest.TestCase, dataset: Any) -> Any:
    embedding_dim: dict[str, Any] = {}
    for field, proc in dataset.input_processors.items():
        levels = []
        for level in getattr(proc, "levels", []):
            entry: dict[str, Any] = {}
            if level.get("tokens"):
                entry["tokens"] = (8,) * int(level["tokens"])
            if level.get("values"):
                entry["values"] = 8
            levels.append(entry)
        embedding_dim[field] = levels or [{}]
    torch.manual_seed(0)
    model = RNN_V2(dataset, embedding_dim=embedding_dim, hidden_dim=16, dropout=0.0)
    return _run_grad_model(case, model, dataset)


def _run_clmbr(
    case: unittest.TestCase,
    dataset: Any,
    numeric_codes: Any = (),
    code_codes: Any = (),
) -> Any:
    vocab: list[dict[str, Any]] = []
    inf = float("inf")
    for code in numeric_codes:
        for low, high in ((-inf, 0.0), (0.0, inf)):
            vocab.append(
                {
                    "type": "numeric",
                    "code_string": code,
                    "val_start": low,
                    "val_end": high,
                }
            )
    for code in code_codes:
        vocab.append({"type": "code", "code_string": code})
    config = CLMBRConfig(
        vocab_size=max(len(vocab), 2),
        hidden_size=16,
        intermediate_size=24,
        n_heads=2,
        n_layers=1,
        attention_width=8,
    )
    dictionary = {"vocab": vocab}
    torch.manual_seed(0)
    model = CLMBR(dataset, config=config, dictionary=dictionary, random_init=True)
    output = _run_grad_model(case, model, dataset)
    case.assertEqual(next(iter(output["y_prob"].shape)), min(8, len(dataset)))
    return output


def _run_cali_forest(case: unittest.TestCase, dataset: Any) -> Any:
    torch.manual_seed(0)
    model = CaliForest(dataset, n_estimators=8, calibration="none")
    loader = get_dataloader(dataset, batch_size=min(8, len(dataset)))
    model.fit(loader)
    output = model(**_batch(dataset))
    case.assertTrue(bool(torch.isfinite(output["loss"])))
    return output


# ---------------------------------------------------------------------------
# Top-level (picklable) field reducers
# ---------------------------------------------------------------------------


def _signal_stats(rec: Record) -> np.ndarray:
    data = np.asarray(rec.data, dtype=np.float64) if isinstance(rec, Signal) else None
    if data is None or data.size == 0:
        return np.zeros(6, dtype=np.float64)
    return np.array(
        [
            float(data.mean()),
            float(data.std()),
            float(data.min()),
            float(data.max()),
            float(np.sqrt(np.mean(data**2))),
            float(data.flat[len(data.flat) // 2]),
        ],
        dtype=np.float64,
    )


def _ecg_summary_to_numeric(rec: Record) -> Record:
    return Numeric(_signal_stats(rec))


def _ecg_summary_to_text(rec: Record) -> Record:
    stats = _signal_stats(rec)
    leads = getattr(rec, "channels", None) or []
    rate = getattr(rec, "sampling_rate", None)
    lead_text = ",".join(str(c) for c in leads) or "unknown leads"
    return Text(
        text=(
            f"12-lead ECG ({lead_text}) at {rate} Hz: "
            f"mean={stats[0]:.4g} std={stats[1]:.4g} "
            f"min={stats[2]:.4g} max={stats[3]:.4g} rms={stats[4]:.4g}"
        )
    )


def _cxr_series_to_text(rec: Record) -> Record:
    paths: list[str] = []
    if isinstance(rec, SeriesNode):
        for item in rec.data or []:
            paths.append(str(getattr(item, "path", None) or "inline image"))
    else:
        paths.append(str(getattr(rec, "path", None) or "inline image"))
    return Text(text="Chest X-ray: " + "; ".join(paths))


# ---------------------------------------------------------------------------
# Benchmark tasks
# ---------------------------------------------------------------------------

_ECG_LEADS = [
    "I",
    "II",
    "III",
    "aVR",
    "aVL",
    "aVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
]
_ECG_LABELS = ["normal", "cd", "mi", "sttc", "other"]


class _CLIMBECGBenchmarkTask(BaseTask):
    """CLIMB-style 12-lead ECG + demographics + prior diagnoses, 5-class."""

    task_name = "climb_ecg_benchmark"
    input_fields: ClassVar[tuple[str, ...]] = ("ecg", "demographics", "prior_dx")
    output_schema: ClassVar[dict[str, Any]] = {
        "label": ("multiclass", {"labels": list(_ECG_LABELS)})
    }

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        _count_call(self.task_name)
        i = _patient_index(patient)
        rng = np.random.default_rng(1000 + i)
        ecg = Signal(
            data=rng.normal(size=(12, 500)).astype(np.float32),
            sampling_rate=500.0,
            channels=list(_ECG_LEADS),
        )
        dx_pool = ["I50.9", "E11.9", "I10", "J18.9"]
        prior = CodeSet(codes=[dx_pool[i % 4], dx_pool[(i + 1) % 4]], namespace="ICD10CM")
        return [
            {
                "patient_id": patient.patient_id,
                "ecg": ecg,
                "demographics": _demographics(i),
                "prior_dx": prior,
                "label": _ECG_LABELS[i % 5],
            }
        ]


class _CLIMBECGBinaryBenchmarkTask(_CLIMBECGBenchmarkTask):
    task_name = "climb_ecg_binary_benchmark"
    output_schema: ClassVar[dict[str, Any]] = {"label": "binary"}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        _count_call(self.task_name)
        i = _patient_index(patient)
        rng = np.random.default_rng(2000 + i)
        ecg = Signal(
            data=rng.normal(size=(12, 500)).astype(np.float32),
            sampling_rate=500.0,
            channels=list(_ECG_LEADS),
        )
        dx_pool = ["I50.9", "E11.9", "I10", "J18.9"]
        prior = CodeSet(codes=[dx_pool[i % 4]], namespace="ICD10CM")
        return [
            {
                "patient_id": patient.patient_id,
                "ecg": ecg,
                "demographics": _demographics(i),
                "prior_dx": prior,
                "label": i % 2,
            }
        ]


class _SHHSSleepStagingBenchmarkTask(BaseTask):
    """SHHS-style multi-rate PSG epoch: EEG 125 Hz, EOG 50 Hz, EMG 125 Hz."""

    task_name = "shhs_sleep_benchmark"
    input_fields: ClassVar[tuple[str, ...]] = (
        "eeg",
        "eog",
        "emg",
        "demographics",
    )
    output_schema: ClassVar[dict[str, Any]] = {
        "label": ("multiclass", {"labels": ["wake", "n1", "n2", "rem"]})
    }

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        _count_call(self.task_name)
        i = _patient_index(patient)
        rng = np.random.default_rng(3000 + i)

        def _sig(channels: list[str], rate: float, n: int) -> Signal:
            return Signal(
                data=rng.normal(size=(len(channels), n)).astype(np.float32),
                sampling_rate=rate,
                channels=channels,
            )

        return [
            {
                "patient_id": patient.patient_id,
                "eeg": _sig(["F3-A2", "C3-A2"], 125.0, 125),
                "eog": _sig(["LOC-A2"], 50.0, 50),
                "emg": _sig(["chin"], 125.0, 125),
                "demographics": _demographics(i),
                "label": ["wake", "n1", "n2", "rem"][i % 4],
            }
        ]


class _MedModMultimodalICUBenchmarkTask(BaseTask):
    """MedMod-style ICU mortality: vitals (h), labs (min), CXR, notes, demo."""

    task_name = "medmod_icu_benchmark"
    input_fields: ClassVar[tuple[str, ...]] = (
        "ehr_vitals",
        "ehr_labs",
        "cxr",
        "notes",
        "demographics",
    )
    output_schema: ClassVar[dict[str, Any]] = {"mortality": "binary"}

    def __init__(self, notes_dir: str = "") -> None:
        super().__init__()
        self.notes_dir = notes_dir

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        _count_call(self.task_name)
        i = _patient_index(patient)
        vitals_spec = ColumnSpec(("heart_rate [bpm]", "sysbp [mmHg]"))
        vitals = SeriesNode(
            data=[
                Numeric(np.array([60.0 + i % 5, 110.0 + i % 3]), spec=vitals_spec),
                Numeric(np.array([72.0 + i % 4, 118.0 + i % 2]), spec=vitals_spec),
                Numeric(np.array([68.0 + i % 6, 112.0 + i % 4]), spec=vitals_spec),
            ],
            time=np.array([0.0, 1.0, 2.0]),
            axis="icu_admission [hours]",
        )
        labs = EventSeries(
            time=np.array([30.0, 90.0, 150.0]),
            axis="icu_admission [minutes]",
            codes=["2160-0", "2160-0", "2345-7"],
            namespace="LOINC",
            values=np.array([1.0 + (i % 3) * 0.2, 1.3, 90.0 + i % 5]),
        )
        cxr = SeriesNode(
            data=[Image(path=f"cxr/p{i:03d}.jpg")],
            time=np.array([1.5]),
            axis="icu_admission [hours]",
        )
        if i % 2 == 0 and self.notes_dir:
            note = Text(path=str(Path(self.notes_dir) / f"p{i:03d}.txt"), text=None)
        else:
            note = Text(text=f"ICU note for patient {i}: stable, improving.")
        notes = SeriesNode(
            data=[note],
            time=np.array([0.5]),
            axis="icu_admission [hours]",
        )
        return [
            {
                "patient_id": patient.patient_id,
                "ehr_vitals": vitals,
                "ehr_labs": labs,
                "cxr": cxr,
                "notes": notes,
                "demographics": _demographics(i),
                "mortality": i % 2,
            }
        ]


class _DearLLMMultiVisitTask(BaseTask):
    """DearLLM / EHRTextSerialization-style bundled multi-visit history."""

    task_name = "dearllm_multivisit_benchmark"
    input_fields: ClassVar[tuple[str, ...]] = (
        "visits",
        "demographics",
        "discharge_note",
    )
    output_schema: ClassVar[dict[str, Any]] = {"mortality": "binary"}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        _count_call(self.task_name)
        i = _patient_index(patient)
        cond_pool = ["I50.9", "E11.9", "I10"]
        proc_pool = ["0BH17EZ", "5A1935Z"]
        drug_pool = ["C03CA01", "J01CA04"]
        visits = []
        for v in range(3):
            visits.append(
                StructNode(
                    {
                        "conditions": CodeSet(
                            codes=[cond_pool[(i + v) % 3]], namespace="ICD10CM"
                        ),
                        "procedures": CodeSet(
                            codes=[proc_pool[(i + v) % 2]], namespace="ICD10PCS"
                        ),
                        "drugs": CodeSet(
                            codes=[drug_pool[(i + v) % 2]], namespace="ATC"
                        ),
                    }
                )
            )
        return [
            {
                "patient_id": patient.patient_id,
                "visits": SeriesNode(
                    data=visits,
                    time=np.array([0.0, 30.0, 60.0]),
                    axis="first_visit [days]",
                ),
                "demographics": _demographics(i),
                "discharge_note": Text(
                    text=f"Discharge note {i}: heart failure, stable."
                ),
                "mortality": i % 2,
            }
        ]


class _DearLLMMultiVisitWithCxrTask(_DearLLMMultiVisitTask):
    task_name = "dearllm_multivisit_cxr_benchmark"

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        _count_call(self.task_name)
        i = _patient_index(patient)
        # Rebuilt directly; calling the parent would double-count the task.
        cond_pool = ["I50.9", "E11.9", "I10"]
        visits = []
        for v in range(3):
            visits.append(
                StructNode(
                    {
                        "conditions": CodeSet(
                            codes=[cond_pool[(i + v) % 3]], namespace="ICD10CM"
                        ),
                        "procedures": CodeSet(
                            codes=["0BH17EZ"], namespace="ICD10PCS"
                        ),
                        "drugs": CodeSet(codes=["C03CA01"], namespace="ATC"),
                        "cxr": Image(path=f"cxr/visit{v}.jpg"),
                    }
                )
            )
        return [
            {
                "patient_id": patient.patient_id,
                "visits": SeriesNode(
                    data=visits,
                    time=np.array([0.0, 30.0, 60.0]),
                    axis="first_visit [days]",
                ),
                "demographics": _demographics(i),
                "discharge_note": Text(text=f"Discharge note {i}."),
                "mortality": i % 2,
            }
        ]


_JARGON_LABELS = ["myocardial_infarction", "heart_failure", "pneumonia"]


class _ClinicalJargonBenchmarkTask(BaseTask):
    """MedLingo-style jargon expansion: term + context + specialty -> label."""

    task_name = "clinical_jargon_benchmark"
    input_fields: ClassVar[tuple[str, ...]] = ("term", "context", "specialty")
    output_schema: ClassVar[dict[str, Any]] = {
        "label": ("multiclass", {"labels": list(_JARGON_LABELS)})
    }

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        _count_call(self.task_name)
        i = _patient_index(patient)
        terms = ["MI", "CHF", "CAP"]
        specialties = ["cardiology", "cardiology", "pulmonology"]
        contexts = [
            "Patient presented with chest pain and troponin rise.",
            "Patient with fluid overload and edema.",
            "Patient with fever, cough and infiltrate.",
        ]
        k = i % 3
        return [
            {
                "patient_id": patient.patient_id,
                "term": Text(text=terms[k]),
                "context": Text(text=contexts[k]),
                "specialty": Code(specialties[k], "specialty"),
                "label": _JARGON_LABELS[k],
            }
        ]


class _ClinicalJargonRawBenchmarkTask(_ClinicalJargonBenchmarkTask):
    task_name = "clinical_jargon_raw_benchmark"
    output_schema: ClassVar[dict[str, Any]] = {"label": "raw"}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        i = _patient_index(patient)
        expansions = [
            "myocardial infarction",
            "congestive heart failure",
            "community-acquired pneumonia",
        ]
        # The parent __call__ counts this (subclass) task name once.
        sample = _ClinicalJargonBenchmarkTask.__call__(self, patient)[0]
        sample["label"] = expansions[i % 3]
        return [sample]


_DRUG_LABELS = ["drug_a", "drug_b", "drug_c", "drug_d"]


class _DrugRecBenchmarkTask(BaseTask):
    """MIMIC-style drug recommendation: timed visit code history -> multilabel."""

    task_name = "drugrec_benchmark"
    input_fields: ClassVar[tuple[str, ...]] = (
        "conditions",
        "procedures",
        "drugs_hist",
        "demographics",
    )
    output_schema: ClassVar[dict[str, Any]] = {
        "drugs": ("multilabel", {"labels": list(_DRUG_LABELS)})
    }

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        _count_call(self.task_name)
        i = _patient_index(patient)
        cond_pool = ["I50.9", "E11.9", "I10"]
        proc_pool = ["0BH17EZ", "5A1935Z"]
        hist_pool = ["C03CA01", "J01CA04"]
        times = np.array([0.0, 30.0])
        conditions = SeriesNode(
            data=[
                CodeSet(codes=[cond_pool[i % 3]], namespace="ICD10CM"),
                CodeSet(codes=[cond_pool[(i + 1) % 3]], namespace="ICD10CM"),
            ],
            time=times.copy(),
            axis="admission [days]",
        )
        procedures = SeriesNode(
            data=[
                CodeSet(codes=[proc_pool[i % 2]], namespace="ICD10PCS"),
                CodeSet(codes=[proc_pool[(i + 1) % 2]], namespace="ICD10PCS"),
            ],
            time=times.copy(),
            axis="admission [days]",
        )
        drugs_hist = SeriesNode(
            data=[
                CodeSet(codes=[hist_pool[i % 2]], namespace="ATC"),
                CodeSet(codes=[hist_pool[(i + 1) % 2]], namespace="ATC"),
            ],
            time=times.copy(),
            axis="admission [days]",
        )
        target = [_DRUG_LABELS[i % 4], _DRUG_LABELS[(i + 1) % 4]]
        return [
            {
                "patient_id": patient.patient_id,
                "conditions": conditions,
                "procedures": procedures,
                "drugs_hist": drugs_hist,
                "demographics": _demographics(i),
                "drugs": target,
            }
        ]


class _ReadmissionFlatBenchmarkTask(BaseTask):
    """Flat readmission: one CodeSet + one Numeric labs vector."""

    task_name = "readmission_flat_benchmark"
    input_fields: ClassVar[tuple[str, ...]] = ("conditions", "labs")
    output_schema: ClassVar[dict[str, Any]] = {"readmitted": "binary"}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        _count_call(self.task_name)
        i = _patient_index(patient)
        pool = ["I50.9", "E11.9", "I10", "J18.9"]
        return [
            {
                "patient_id": patient.patient_id,
                "conditions": CodeSet(
                    codes=[pool[i % 4], pool[(i + 1) % 4]], namespace="ICD10CM"
                ),
                "labs": Numeric(
                    np.array([1.0 + (i % 3) * 0.3, 7.0 + i % 4]),
                    spec=ColumnSpec(("creatinine [mg/dL]", "wbc [10^3/uL]")),
                ),
                "readmitted": i % 2,
            }
        ]


class _SpatialAndGenomicAxisBenchmarkTask(BaseTask):
    """Non-time axes (mm/cm/kb) + anisotropic 3D volume, binary outcome."""

    task_name = "spatial_genomic_benchmark"
    input_fields: ClassVar[tuple[str, ...]] = (
        "lung_scan_mm",
        "lung_scan_cm",
        "genomic_profile",
        "ct_volume",
        "demographics",
    )
    output_schema: ClassVar[dict[str, Any]] = {"label": "binary"}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        _count_call(self.task_name)
        i = _patient_index(patient)
        rng = np.random.default_rng(4000 + i)
        density_spec = ColumnSpec(("density [HU]",))
        lung_mm = SeriesNode(
            data=[
                Numeric(np.array([float(v)]), spec=density_spec)
                for v in (10.0, 20.0, 30.0)
            ],
            time=np.array([0.0, 10.0, 20.0]),
            axis="lung_apex [mm]",
        )
        lung_cm = SeriesNode(
            data=[
                Numeric(np.array([float(v)]), spec=density_spec)
                for v in (11.0, 21.0, 31.0)
            ],
            time=np.array([0.0, 1.0, 2.0]),
            axis="lung_apex [cm]",
        )
        genomic = SeriesNode(
            data=[
                Numeric(
                    np.array([float(v)]), spec=ColumnSpec(("expression [counts]",))
                )
                for v in (1.0, 2.0, 3.0)
            ],
            time=np.array([100.0, 200.0, 300.0]),
            axis="genome [kb]",
        )
        volume = Volume(
            data=rng.normal(size=(3, 4, 4)).astype(np.float32),
            spacing=(0.8, 0.8, 5.0),
        )
        return [
            {
                "patient_id": patient.patient_id,
                "lung_scan_mm": lung_mm,
                "lung_scan_cm": lung_cm,
                "genomic_profile": genomic,
                "ct_volume": volume,
                "demographics": _demographics(i),
                "label": i % 2,
            }
        ]


# ---------------------------------------------------------------------------
# 1. CLIMB + physiological signals
# ---------------------------------------------------------------------------


class TestCLIMBAndPhysiologicalSignalBenchmarks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.dataset = _make_dataset(cls.root, "climb_bench")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_climb_tabular_and_dense_drop_ecg_and_run_models(self) -> None:
        task = _CLIMBECGBenchmarkTask()
        tabular_parts = _set_task(
            self.dataset, task, TabularView(on_unsupported="drop")
        )
        train_tab = tabular_parts[0]
        manifest = train_tab.view_manifest
        self.assertIsNotNone(manifest)
        assert manifest is not None
        self.assertIn("ecg", manifest.dropped_fields)
        self.assertIn("Signal", manifest.dropped_fields["ecg"])
        self.assertIn("demographics", manifest.consumed_fields)
        self.assertIn("prior_dx", manifest.consumed_fields)
        for model_cls in (MLP, LogisticRegression):
            with self.subTest(model=model_cls.__name__):
                _run_grad_model(self, model_cls(train_tab), train_tab)

        dense_parts = _set_task(
            self.dataset, task, DenseView(on_unsupported="drop")
        )
        train_dense = dense_parts[0]
        dmanifest = train_dense.view_manifest
        assert dmanifest is not None
        self.assertIn("ecg", dmanifest.dropped_fields)
        self.assertIn("Signal", dmanifest.dropped_fields["ecg"])
        self.assertIn("demographics", dmanifest.consumed_fields)
        self.assertIn("prior_dx", dmanifest.consumed_fields)
        for model_cls in (MLP, LogisticRegression, RNN, Transformer):
            with self.subTest(model=model_cls.__name__):
                _run_grad_model(self, model_cls(train_dense), train_dense)

    def test_climb_llm_text_renders_demographics_dx_and_drops_ecg(self) -> None:
        parts = _set_task(
            self.dataset,
            _CLIMBECGBenchmarkTask(),
            LLMTextView(on_unsupported="drop"),
        )
        train = parts[0]
        manifest = train.view_manifest
        assert manifest is not None
        self.assertIn("ecg", manifest.dropped_fields)
        self.assertIn("Signal", manifest.dropped_fields["ecg"])
        prompt = train[0]["prompt"]
        self.assertIn("age [years]=", prompt)
        self.assertIn("prior_dx", prompt)
        self.assertIn("ICD10CM::", prompt)

    def test_climb_on_unsupported_error_rejects_ecg(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            _set_task(
                self.dataset,
                _CLIMBECGBenchmarkTask(),
                TabularView(on_unsupported="error"),
            )
        message = str(ctx.exception)
        self.assertIn("ecg", message)
        self.assertIn("Signal", message)

    def test_climb_field_reducer_numeric_enables_end_to_end_models(self) -> None:
        task = _CLIMBECGBinaryBenchmarkTask()
        reducer = {"ecg": _ecg_summary_to_numeric}
        tabular_parts = _set_task(
            self.dataset, task, TabularView(field_reducers=reducer)
        )
        train_tab = tabular_parts[0]
        manifest = train_tab.view_manifest
        assert manifest is not None
        self.assertEqual(manifest.dropped_fields, {})
        self.assertIn("ecg", manifest.consumed_fields)
        _run_grad_model(self, MLP(train_tab), train_tab)
        _run_cali_forest(self, train_tab)

        dense_parts = _set_task(
            self.dataset, task, DenseView(field_reducers=reducer)
        )
        train_dense = dense_parts[0]
        dmanifest = train_dense.view_manifest
        assert dmanifest is not None
        self.assertEqual(dmanifest.dropped_fields, {})
        _run_grad_model(self, MLP(train_dense), train_dense)
        _run_grad_model(self, RNN(train_dense), train_dense)

    def test_climb_field_reducer_text_includes_lead_stats_in_llm_prompt(
        self,
    ) -> None:
        parts = _set_task(
            self.dataset,
            _CLIMBECGBenchmarkTask(),
            LLMTextView(field_reducers={"ecg": _ecg_summary_to_text}),
        )
        train = parts[0]
        manifest = train.view_manifest
        assert manifest is not None
        self.assertEqual(manifest.dropped_fields, {})
        prompt = train[0]["prompt"]
        self.assertIn("12-lead ECG", prompt)
        self.assertIn("500", prompt)
        self.assertIn("V1", prompt)

    def test_shhs_multirate_signals_lossless_audited_and_selectively_reduced(
        self,
    ) -> None:
        task = _SHHSSleepStagingBenchmarkTask()
        tabular_parts = _set_task(
            self.dataset, task, TabularView(on_unsupported="drop")
        )
        train = tabular_parts[0]
        manifest = train.view_manifest
        assert manifest is not None
        for field in ("eeg", "eog", "emg"):
            self.assertIn(field, manifest.dropped_fields)
            self.assertIn("Signal", manifest.dropped_fields[field])
        self.assertIn("demographics", manifest.consumed_fields)

        # Lossless preservation: the shared task_df.ld cache exists on disk.
        task_dirs = list(
            (Path(self.dataset.cache_dir) / "tasks").glob("shhs_sleep_benchmark_*")
        )
        self.assertEqual(len(task_dirs), 1)
        self.assertTrue((task_dirs[0] / "task_df.ld" / "index.json").exists())

        # Lossless task_df is shared: one llm view reuses the same samples.
        llm_parts = _set_task(
            self.dataset, task, LLMTextView(on_unsupported="drop")
        )
        lmanifest = llm_parts[0].view_manifest
        assert lmanifest is not None
        for field in ("eeg", "eog", "emg"):
            self.assertIn(field, lmanifest.dropped_fields)

        # Selective per-field reduction: only EEG is summarized to numbers.
        dense_parts = _set_task(
            self.dataset,
            task,
            DenseView(
                field_reducers={"eeg": _ecg_summary_to_numeric},
                on_unsupported="drop",
            ),
        )
        dtrain = dense_parts[0]
        dmanifest = dtrain.view_manifest
        assert dmanifest is not None
        self.assertIn("eeg", dmanifest.consumed_fields)
        self.assertNotIn("eeg", dmanifest.dropped_fields)
        self.assertIn("eog", dmanifest.dropped_fields)
        self.assertIn("emg", dmanifest.dropped_fields)
        _run_grad_model(self, MLP(dtrain), dtrain)


# ---------------------------------------------------------------------------
# 2. MedMod multimodal ICU
# ---------------------------------------------------------------------------


class TestMedModMultimodalICUBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.dataset = _make_dataset(cls.root, "medmod_bench")
        cls.notes_dir = cls.root / "notes"
        cls.notes_dir.mkdir(parents=True, exist_ok=True)
        for k in range(N_PATIENTS):
            (cls.notes_dir / f"p{k:03d}.txt").write_text(
                f"Lazy file-backed ICU note for patient {k}: febrile, "
                "lactate rising.",
                encoding="utf-8",
            )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _task(self) -> _MedModMultimodalICUBenchmarkTask:
        return _MedModMultimodalICUBenchmarkTask(notes_dir=str(self.notes_dir))

    def test_all_five_views_share_one_task_df_and_run_models(self) -> None:
        start = _TASK_CALL_COUNTS.get("medmod_icu_benchmark", 0)
        task = self._task()

        tabular_parts = _set_task(
            self.dataset, task, TabularView(on_unsupported="drop")
        )
        train_tab = tabular_parts[0]
        tmanifest = train_tab.view_manifest
        assert tmanifest is not None
        self.assertIn("cxr", tmanifest.dropped_fields)
        self.assertIn("notes", tmanifest.dropped_fields)
        for field in ("ehr_vitals", "ehr_labs", "demographics"):
            self.assertIn(field, tmanifest.consumed_fields)
        _run_cali_forest(self, train_tab)
        _run_grad_model(self, MLP(train_tab), train_tab)

        dense_parts = _set_task(
            self.dataset, task, DenseView(on_unsupported="drop")
        )
        train_dense = dense_parts[0]
        dmanifest = train_dense.view_manifest
        assert dmanifest is not None
        self.assertIn("cxr", dmanifest.dropped_fields)
        self.assertIn("notes", dmanifest.dropped_fields)
        _run_grad_model(self, RNN(train_dense), train_dense)
        _run_grad_model(self, Transformer(train_dense), train_dense)

        jagged_parts = _set_task(
            self.dataset, task, JaggedView(on_unsupported="drop")
        )
        train_jag = jagged_parts[0]
        jmanifest = train_jag.view_manifest
        assert jmanifest is not None
        self.assertIn("cxr", jmanifest.dropped_fields)
        _run_rnn_v2(self, train_jag)

        # Map the vitals ColumnSpec names onto their MIMIC itemids.
        event_parts = _set_task(
            self.dataset,
            task,
            EventView(
                code_overrides={"heart_rate": "220045", "sysbp": "220179"},
                on_unsupported="drop",
            ),
        )
        train_ev = event_parts[0]
        eman = train_ev.view_manifest
        assert eman is not None
        self.assertIn("events", eman.consumed_fields)
        self.assertIn("cxr", eman.dropped_fields)
        events = train_ev[0]["events"]
        codes = [str(e[1]) for e in events]
        self.assertTrue(any("LOINC" in c for c in codes))
        self.assertTrue(any("220045" in c or "heart_rate" in c for c in codes))
        times = [e[0] for e in events]
        self.assertEqual(times, sorted(times))
        # Chronological merge across units: the 30-minute lab (LOINC)
        # lands strictly between the hour-0 and hour-1 heart-rate events.
        hr_times = [e[0] for e in events if str(e[1]) == "220045"]
        lab_times = [e[0] for e in events if "2160-0" in str(e[1])]
        self.assertGreaterEqual(len(hr_times), 2)
        self.assertTrue(lab_times)
        self.assertLess(hr_times[0], lab_times[0])
        self.assertLess(lab_times[0], hr_times[1])
        _run_clmbr(
            self,
            train_ev,
            numeric_codes=(
                "220045",
                "220179",
                "LOINC::2160-0",
                "LOINC::2345-7",
            ),
        )

        llm_parts = _set_task(
            self.dataset, task, LLMTextView(on_unsupported="drop")
        )
        train_llm = llm_parts[0]
        lmanifest = train_llm.view_manifest
        assert lmanifest is not None
        # Whole-series unsupported fields are audited under the field's
        # own name ("cxr"), matching all other views -- not "cxr.item".
        self.assertIn("cxr", lmanifest.dropped_fields)
        self.assertNotIn("cxr.item", lmanifest.dropped_fields)
        self.assertIn("Image", lmanifest.dropped_fields["cxr"])
        prompts = " ".join(str(llm_parts[0][i]["prompt"]) for i in range(4))
        self.assertIn("heart_rate [bpm]=", prompts)
        self.assertIn("sysbp [mmHg]=", prompts)
        self.assertIn("LOINC::2160-0", prompts)
        self.assertIn("age [years]=", prompts)
        # Even-indexed train patients carry lazy file-backed notes.
        lazy_prompts = [
            str(train_llm[i]["prompt"])
            for i in range(len(train_llm))
            if "Lazy file-backed" in str(train_llm[i]["prompt"])
        ]
        self.assertTrue(lazy_prompts)

        # One shared task_df.ld: the task ran exactly once per patient.
        delta = _TASK_CALL_COUNTS.get("medmod_icu_benchmark", 0) - start
        self.assertEqual(delta, N_PATIENTS)

    def test_medmod_cxr_reducer_enables_zero_dropped_llm_prompt(self) -> None:
        parts = _set_task(
            self.dataset,
            self._task(),
            LLMTextView(field_reducers={"cxr": _cxr_series_to_text}),
        )
        train = parts[0]
        manifest = train.view_manifest
        assert manifest is not None
        self.assertEqual(manifest.dropped_fields, {})
        prompt = train[0]["prompt"]
        self.assertIn("Chest X-ray:", prompt)
        self.assertIn("cxr/p", prompt)


# ---------------------------------------------------------------------------
# 3. LLM benchmarks
# ---------------------------------------------------------------------------


class TestLLMBenchmarks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.dataset = _make_dataset(cls.root, "llm_bench")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_dearllm_llm_text_renders_multivisit_narrative(self) -> None:
        parts = _set_task(
            self.dataset, _DearLLMMultiVisitTask(), LLMTextView()
        )
        train = parts[0]
        manifest = train.view_manifest
        assert manifest is not None
        self.assertEqual(manifest.dropped_fields, {})
        prompt = train[0]["prompt"]
        self.assertIn("visits", prompt)
        self.assertIn("conditions:", prompt)
        self.assertIn("ICD10CM::", prompt)
        self.assertIn("procedures:", prompt)
        self.assertIn("ICD10PCS::", prompt)
        self.assertIn("drugs:", prompt)
        self.assertIn("ATC::", prompt)
        self.assertIn("discharge_note", prompt)
        self.assertIn("Discharge note", prompt)
        self.assertIn("first_visit", prompt)

    def test_dearllm_other_views_unpack_series_struct_and_run_models(
        self,
    ) -> None:
        task = _DearLLMMultiVisitTask()

        dense_parts = _set_task(
            self.dataset, task, DenseView(on_unsupported="drop")
        )
        train_dense = dense_parts[0]
        dmanifest = train_dense.view_manifest
        assert dmanifest is not None
        # ModuleDict-safe target names ("visits__conditions"), while the
        # audit trail keeps the dot-path in source_fields.
        for slot in ("conditions", "procedures", "drugs"):
            target = f"visits__{slot}"
            self.assertIn(target, dmanifest.consumed_fields)
            plan = dmanifest.consumed_fields[target]
            self.assertEqual(plan.target_field, target)
            self.assertEqual(plan.source_fields, (f"visits.{slot}",))
            self.assertIn(target, train_dense.input_processors)
        self.assertIn("discharge_note", dmanifest.dropped_fields)
        for model_cls in (RNN, Transformer):
            with self.subTest(model=model_cls.__name__):
                _run_grad_model(self, model_cls(train_dense), train_dense)

        tabular_parts = _set_task(
            self.dataset, task, TabularView(on_unsupported="drop")
        )
        train_tab = tabular_parts[0]
        tmanifest = train_tab.view_manifest
        assert tmanifest is not None
        for slot in ("conditions", "procedures", "drugs"):
            target = f"visits__{slot}"
            self.assertIn(target, tmanifest.consumed_fields)
            plan = tmanifest.consumed_fields[target]
            self.assertEqual(plan.target_field, target)
            self.assertEqual(plan.source_fields, (f"visits.{slot}",))
        _run_cali_forest(self, train_tab)
        _run_grad_model(self, MLP(train_tab), train_tab)

        jagged_parts = _set_task(
            self.dataset, task, JaggedView(on_unsupported="drop")
        )
        train_jag = jagged_parts[0]
        jmanifest = train_jag.view_manifest
        assert jmanifest is not None
        for slot in ("conditions", "procedures", "drugs"):
            target = f"visits__{slot}"
            self.assertIn(target, jmanifest.consumed_fields)
            plan = jmanifest.consumed_fields[target]
            self.assertEqual(plan.target_field, target)
            self.assertEqual(plan.source_fields, (f"visits.{slot}",))
        _run_rnn_v2(self, train_jag)

        event_parts = _set_task(
            self.dataset, task, EventView(on_unsupported="drop")
        )
        train_ev = event_parts[0]
        eman = train_ev.view_manifest
        assert eman is not None
        self.assertIn("events", eman.consumed_fields)
        codes = [str(e[1]) for e in train_ev[0]["events"]]
        self.assertTrue(any("ICD10CM::" in c for c in codes))
        self.assertTrue(any("ICD10PCS::" in c for c in codes))
        self.assertTrue(any("ATC::" in c for c in codes))
        _run_clmbr(
            self,
            train_ev,
            code_codes=(
                "ICD10CM::I50.9",
                "ICD10CM::E11.9",
                "ICD10CM::I10",
                "ICD10PCS::0BH17EZ",
                "ICD10PCS::5A1935Z",
                "ATC::C03CA01",
                "ATC::J01CA04",
            ),
        )

    def test_dearllm_mixed_visit_cxr_slot_is_dropped_slots_consumed(self) -> None:
        task = _DearLLMMultiVisitWithCxrTask()
        for view_cls in (DenseView, TabularView, JaggedView, LLMTextView):
            with self.subTest(view=view_cls.__name__):
                view = view_cls(on_unsupported="drop")
                parts = _set_task(self.dataset, task, view)
                manifest = parts[0].view_manifest
                assert manifest is not None
                dropped_names = " ".join(manifest.dropped_fields)
                self.assertIn("visits.cxr", manifest.dropped_fields)
                self.assertTrue("cxr" in dropped_names)
                if isinstance(view, LLMTextView):
                    prompt = parts[0][0]["prompt"]
                    self.assertIn("conditions:", prompt)
                else:
                    self.assertIn("visits__conditions", manifest.consumed_fields)
                    plan = manifest.consumed_fields["visits__conditions"]
                    self.assertEqual(plan.source_fields, ("visits.conditions",))

    def test_clinical_jargon_expansion_across_views(self) -> None:
        task = _ClinicalJargonBenchmarkTask()

        llm_parts = _set_task(self.dataset, task, LLMTextView())
        ltrain = llm_parts[0]
        lmanifest = ltrain.view_manifest
        assert lmanifest is not None
        self.assertEqual(lmanifest.dropped_fields, {})
        prompt = ltrain[0]["prompt"]
        self.assertIn("term:", prompt)
        self.assertIn("specialty::cardiology", prompt)

        tabular_parts = _set_task(
            self.dataset, task, TabularView(on_unsupported="drop")
        )
        ttrain = tabular_parts[0]
        tmanifest = ttrain.view_manifest
        assert tmanifest is not None
        self.assertIn("specialty", tmanifest.consumed_fields)
        self.assertIn("term", tmanifest.dropped_fields)
        self.assertIn("context", tmanifest.dropped_fields)
        plan = tmanifest.consumed_fields["specialty"]
        self.assertIsNotNone(plan.vocab)
        assert plan.vocab is not None
        self.assertTrue(any("specialty::" in tok for tok in plan.vocab))
        # Train-only RuntimeVocab: exactly the specialty tokens seen in
        # training (plus the two special tokens), nothing else.
        self.assertEqual(
            set(plan.vocab) - {"<pad>", "<unk>"},
            {"specialty::cardiology", "specialty::pulmonology"},
        )
        _run_grad_model(self, MLP(ttrain), ttrain)

        dense_parts = _set_task(
            self.dataset, task, DenseView(on_unsupported="drop")
        )
        dtrain = dense_parts[0]
        dmanifest = dtrain.view_manifest
        assert dmanifest is not None
        self.assertIn("specialty", dmanifest.consumed_fields)
        self.assertIn("term", dmanifest.dropped_fields)
        _run_grad_model(self, MLP(dtrain), dtrain)

        event_parts = _set_task(
            self.dataset, task, EventView(on_unsupported="drop")
        )
        eman = event_parts[0].view_manifest
        assert eman is not None
        for field in ("term", "context"):
            self.assertIn(field, eman.dropped_fields)
        self.assertNotIn("specialty", eman.dropped_fields)
        event_codes = [str(e[1]) for e in event_parts[0][0]["events"]]
        self.assertTrue(any(c.startswith("specialty::") for c in event_codes))
        # Disabling static events routes the static Code through on_unsupported.
        disabled = _set_task(
            self.dataset,
            task,
            EventView(include_static_events=False, on_unsupported="drop"),
        )
        for field in ("term", "context", "specialty"):
            self.assertIn(field, disabled[0].view_manifest.dropped_fields)

        # Raw-expansion variant: views still project, prompt is unchanged.
        raw_parts = _set_task(
            self.dataset, _ClinicalJargonRawBenchmarkTask(), LLMTextView()
        )
        rmanifest = raw_parts[0].view_manifest
        assert rmanifest is not None
        self.assertEqual(rmanifest.dropped_fields, {})
        self.assertIn("term:", raw_parts[0][0]["prompt"])


# ---------------------------------------------------------------------------
# 4. Classic PyHealth EHR task styles
# ---------------------------------------------------------------------------


class TestClassicPyHealthEHRTaskStyles(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.dataset = _make_dataset(cls.root, "classic_bench")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_drug_rec_all_five_views_share_task_df_no_vocab_leakage_and_run(
        self,
    ) -> None:
        start = _TASK_CALL_COUNTS.get("drugrec_benchmark", 0)
        task = _DrugRecBenchmarkTask()

        dense_parts = _set_task(self.dataset, task, DenseView())
        train_dense = dense_parts[0]
        dmanifest = train_dense.view_manifest
        assert dmanifest is not None
        for target in ("conditions", "procedures", "drugs_hist"):
            self.assertIn(target, dmanifest.consumed_fields)
        _run_grad_model(self, RNN(train_dense), train_dense)
        _run_grad_model(self, Transformer(train_dense), train_dense)
        _run_grad_model(self, MLP(train_dense), train_dense)

        tabular_parts = _set_task(self.dataset, task, TabularView())
        train_tab = tabular_parts[0]
        tmanifest = train_tab.view_manifest
        assert tmanifest is not None
        cond_plan = tmanifest.consumed_fields["conditions"]
        self.assertIsNotNone(cond_plan.vocab)
        assert cond_plan.vocab is not None
        # Namespace-safe, train-only vocabularies: no ATC tokens leak into
        # the conditions bag and vice versa.
        self.assertTrue(any(t.startswith("ICD10CM::") for t in cond_plan.vocab))
        self.assertFalse(any(t.startswith("ATC::") for t in cond_plan.vocab))
        hist_plan = tmanifest.consumed_fields["drugs_hist"]
        assert hist_plan.vocab is not None
        self.assertTrue(any(t.startswith("ATC::") for t in hist_plan.vocab))
        self.assertFalse(any(t.startswith("ICD10CM::") for t in hist_plan.vocab))
        _run_grad_model(self, MLP(train_tab), train_tab)

        jagged_parts = _set_task(self.dataset, task, JaggedView())
        _run_rnn_v2(self, jagged_parts[0])

        event_parts = _set_task(self.dataset, task, EventView())
        train_ev = event_parts[0]
        eman = train_ev.view_manifest
        assert eman is not None
        self.assertIn("events", eman.consumed_fields)
        codes = [str(e[1]) for e in train_ev[0]["events"]]
        self.assertTrue(any("ICD10CM::" in c for c in codes))
        self.assertTrue(any("ATC::" in c for c in codes))
        _run_clmbr(
            self,
            train_ev,
            code_codes=(
                "ICD10CM::I50.9",
                "ICD10CM::E11.9",
                "ICD10CM::I10",
                "ICD10PCS::0BH17EZ",
                "ICD10PCS::5A1935Z",
                "ATC::C03CA01",
                "ATC::J01CA04",
            ),
        )

        llm_parts = _set_task(self.dataset, task, LLMTextView())
        lmanifest = llm_parts[0].view_manifest
        assert lmanifest is not None
        prompt = llm_parts[0][0]["prompt"]
        self.assertIn("conditions", prompt)
        self.assertIn("ICD10CM::", prompt)

        delta = _TASK_CALL_COUNTS.get("drugrec_benchmark", 0) - start
        self.assertEqual(delta, N_PATIENTS)

    def test_flat_readmission_codeset_and_numeric_across_views(self) -> None:
        task = _ReadmissionFlatBenchmarkTask()

        dense_parts = _set_task(self.dataset, task, DenseView())
        _run_grad_model(self, MLP(dense_parts[0]), dense_parts[0])

        tabular_parts = _set_task(self.dataset, task, TabularView())
        train_tab = tabular_parts[0]
        _run_cali_forest(self, train_tab)
        _run_grad_model(self, MLP(train_tab), train_tab)

        jagged_parts = _set_task(self.dataset, task, JaggedView())
        _run_rnn_v2(self, jagged_parts[0])

        llm_parts = _set_task(self.dataset, task, LLMTextView())
        prompt = llm_parts[0][0]["prompt"]
        self.assertIn("conditions", prompt)
        self.assertIn("creatinine [mg/dL]=", prompt)
        self.assertIn("wbc [10^3/uL]=", prompt)


# ---------------------------------------------------------------------------
# 5. Non-time axes + imaging styles
# ---------------------------------------------------------------------------


class TestNonTimeAxisAndImagingStyles(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.dataset = _make_dataset(cls.root, "spatial_bench")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_length_and_genomic_axes_align_and_project_across_views(self) -> None:
        register_unit("genomic", "kb", 1000.0)
        mm = "lung_apex [mm]"
        cm = "lung_apex [cm]"
        self.assertTrue(axes_alignable(mm, cm))
        converted = convert_axis_values(np.array([10.0, 20.0]), mm, cm)
        self.assertTrue(np.allclose(converted, [1.0, 2.0]))
        self.assertFalse(axes_alignable(mm, "lung_base [mm]"))
        with self.assertRaises(ValueError):
            convert_axis_values(np.array([1.0]), mm, "genome [kb]")

        task = _SpatialAndGenomicAxisBenchmarkTask()
        # The lossless record itself carries the anisotropic geometry and
        # the mm/cm/kb axes before any view projects it.
        probe = task.__call__(type("P", (), {"patient_id": "p000"})())[0]
        self.assertEqual(probe["ct_volume"].spacing, (0.8, 0.8, 5.0))
        self.assertEqual(probe["lung_scan_mm"].axis, "lung_apex [mm]")
        self.assertEqual(probe["lung_scan_cm"].axis, "lung_apex [cm]")
        self.assertEqual(probe["genomic_profile"].axis, "genome [kb]")
        self.assertEqual(
            probe["lung_scan_mm"].data[0].spec.columns, ("density [HU]",)
        )

        dense_parts = _set_task(
            self.dataset, task, DenseView(on_unsupported="drop")
        )
        dtrain = dense_parts[0]
        dmanifest = dtrain.view_manifest
        assert dmanifest is not None
        self.assertIn("lung_scan_mm", dmanifest.consumed_fields)
        self.assertIn("lung_scan_cm", dmanifest.consumed_fields)
        self.assertIn("genomic_profile", dmanifest.consumed_fields)
        self.assertIn("ct_volume", dmanifest.dropped_fields)
        self.assertIn("Volume", dmanifest.dropped_fields["ct_volume"])
        _run_grad_model(self, MLP(dtrain), dtrain)

        tabular_parts = _set_task(
            self.dataset, task, TabularView(on_unsupported="drop")
        )
        ttrain = tabular_parts[0]
        _run_grad_model(self, MLP(ttrain), ttrain)
        _run_cali_forest(self, ttrain)

        jagged_parts = _set_task(
            self.dataset, task, JaggedView(on_unsupported="drop")
        )
        jmanifest = jagged_parts[0].view_manifest
        assert jmanifest is not None
        self.assertIn("ct_volume", jmanifest.dropped_fields)
        _run_rnn_v2(self, jagged_parts[0])

        llm_parts = _set_task(
            self.dataset, task, LLMTextView(on_unsupported="drop")
        )
        ltrain = llm_parts[0]
        lmanifest = ltrain.view_manifest
        assert lmanifest is not None
        self.assertIn("ct_volume", lmanifest.dropped_fields)
        self.assertIn("Volume", lmanifest.dropped_fields["ct_volume"])
        prompt = ltrain[0]["prompt"]
        self.assertIn("(lung_apex [mm])", prompt)
        self.assertIn("(lung_apex [cm])", prompt)
        self.assertIn("(genome [kb])", prompt)
        self.assertIn("density [HU]=", prompt)

    def test_event_view_rejects_non_time_axes_and_volume(self) -> None:
        register_unit("genomic", "kb", 1000.0)
        task = _SpatialAndGenomicAxisBenchmarkTask()
        parts = _set_task(
            self.dataset,
            task,
            EventView(include_static_events=False, on_unsupported="drop"),
        )
        manifest = parts[0].view_manifest
        assert manifest is not None
        for field in (
            "lung_scan_mm",
            "lung_scan_cm",
            "genomic_profile",
            "ct_volume",
        ):
            self.assertIn(field, manifest.dropped_fields)
        # Age still becomes birth_datetime; the timeline itself is empty.
        self.assertIn("birth_datetime", manifest.consumed_fields)
        self.assertEqual(parts[0][0]["events"], [])

        # Default static events admit the static non-age sex Code at ORIGIN.
        from pyhealth.processors.event_processor import ORIGIN

        default_parts = _set_task(
            self.dataset, task, EventView(on_unsupported="drop")
        )
        default_manifest = default_parts[0].view_manifest
        assert default_manifest is not None
        for field in (
            "lung_scan_mm",
            "lung_scan_cm",
            "genomic_profile",
            "ct_volume",
        ):
            self.assertIn(field, default_manifest.dropped_fields)
        self.assertTrue(
            all(
                when == ORIGIN and str(code).startswith("sex::")
                for when, code, _v, _u in default_parts[0][0]["events"]
            )
        )
        self.assertTrue(default_parts[0][0]["events"])


if __name__ == "__main__":
    unittest.main()
