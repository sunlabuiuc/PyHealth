"""Base abstractions for defining and executing PyHealth benchmarks."""

from .autoimprove import (
    AUTOIMPROVE_TARGET,
    autoimprove_model_entry,
    is_autoimprove_target,
    run_autoimprove_seed,
)
from .base import Benchmark, Evaluation, Result
from .label_efficiency import (
    LABEL_EFFICIENCY_FRACTIONS,
    LABEL_EFFICIENCY_SEEDS,
    LabelEfficiencyBenchmark,
    LabelEfficiencySplit,
    format_fraction_tag,
    subsample_patient_count,
    subsample_training_patients,
)
from .leakage import (
    YAIB_VALUE_COLUMNS,
    LeakageFinding,
    LeakageReport,
    Prediction,
    check_future_inputs,
    check_patient_overlap,
    check_processor_fit,
    check_task,
    yaib_mimic4_predictions,
)
from .model import ModelBenchmark
from .pediatric_appendicitis import (
    APPENDICITIS_BENCHMARK_SEEDS,
    DEFAULT_APPENDICITIS_MODELS,
    AlvaradoScoreModel,
    PediatricAppendicitisBenchmark,
    PediatricAppendicitisScoreModel,
    TabularHistGBM,
    TabularUltrasoundFusion,
    compute_alvarado_score,
    compute_pas_score,
)
from .robustness import masked_history_batches

__all__ = [
    "APPENDICITIS_BENCHMARK_SEEDS",
    "AUTOIMPROVE_TARGET",
    "DEFAULT_APPENDICITIS_MODELS",
    "LABEL_EFFICIENCY_FRACTIONS",
    "LABEL_EFFICIENCY_SEEDS",
    "YAIB_VALUE_COLUMNS",
    "AlvaradoScoreModel",
    "Benchmark",
    "Evaluation",
    "LabelEfficiencyBenchmark",
    "LabelEfficiencySplit",
    "LeakageFinding",
    "LeakageReport",
    "ModelBenchmark",
    "PediatricAppendicitisBenchmark",
    "PediatricAppendicitisScoreModel",
    "Prediction",
    "Result",
    "TabularHistGBM",
    "TabularUltrasoundFusion",
    "autoimprove_model_entry",
    "check_future_inputs",
    "check_patient_overlap",
    "check_processor_fit",
    "check_task",
    "compute_alvarado_score",
    "compute_pas_score",
    "format_fraction_tag",
    "is_autoimprove_target",
    "masked_history_batches",
    "run_autoimprove_seed",
    "subsample_patient_count",
    "subsample_training_patients",
    "yaib_mimic4_predictions",
]
