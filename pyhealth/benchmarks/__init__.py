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
from .planted_signal import (
    DEFAULT_INTERPRETER_SPECS,
    DEFAULT_MODEL_SPECS,
    PLANTED_SIGNAL_KS,
    PLANTED_SIGNAL_PERCENTAGES,
    PLANTED_SIGNAL_SEEDS,
    InputXGradient,
    PlantedSignalBenchmark,
    build_interpreter,
)
from .robustness import masked_history_batches

__all__ = [
    "AUTOIMPROVE_TARGET",
    "DEFAULT_INTERPRETER_SPECS",
    "DEFAULT_MODEL_SPECS",
    "LABEL_EFFICIENCY_FRACTIONS",
    "LABEL_EFFICIENCY_SEEDS",
    "PLANTED_SIGNAL_KS",
    "PLANTED_SIGNAL_PERCENTAGES",
    "PLANTED_SIGNAL_SEEDS",
    "YAIB_VALUE_COLUMNS",
    "Benchmark",
    "Evaluation",
    "InputXGradient",
    "LabelEfficiencyBenchmark",
    "LabelEfficiencySplit",
    "LeakageFinding",
    "LeakageReport",
    "ModelBenchmark",
    "PlantedSignalBenchmark",
    "Prediction",
    "Result",
    "autoimprove_model_entry",
    "build_interpreter",
    "check_future_inputs",
    "check_patient_overlap",
    "check_processor_fit",
    "check_task",
    "format_fraction_tag",
    "is_autoimprove_target",
    "masked_history_batches",
    "run_autoimprove_seed",
    "subsample_patient_count",
    "subsample_training_patients",
    "yaib_mimic4_predictions",
]
