"""Fixed calibration for multiclass and binary prediction-set methods."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.classification import (
    CLASSIFICATION_MODES,
    per_class_alpha,
    predict_classification_sets,
    require_classification_model,
    score_multiclass_predictions,
    validate_label_encodings,
    validate_multiclass_predictions,
)
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    prediction_cache_path,
    prepare_evaluation,
    require_protocol,
)
from pyhealth.benchmarks.cpbench.shared.label_shift import (
    SOURCES,
    target_label_distribution,
)
from pyhealth.benchmarks.cpbench.shared.model_outputs import (
    collect_model_predictions,
    save_predictions,
)
from pyhealth.calib.predictionset import RLCP, LabelShift, NeighborhoodLabel
from pyhealth.calib.utils import binary_to_two_columns

#: Task modes this adapter accepts; the command line checks choices against it.
TASK_MODES = CLASSIFICATION_MODES


def required_model_outputs(evaluation):
    """Declare the base outputs required by this adapter.

    Examples:
        >>> from types import SimpleNamespace
        >>> ev = SimpleNamespace(params={"method": {"class": dict}})
        >>> "calibration" in required_model_outputs(ev)
        True
    """
    fields = {"calibration": ("y_prob",), "test": ("y_prob",)}
    if evaluation.params["method"]["class"] in (NeighborhoodLabel, RLCP):
        fields["test"] += ("embed",)
        calibration = (
            evaluation.params["method"].get("options", {}).get("calibration_kwargs", {})
            or {}
        )
        if calibration.get("cal_embeddings") is None:
            fields["calibration"] += ("embed",)

    return fields


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Calibrate and score multiclass prediction sets using native method arguments.

    Requires a multiclass or binary model and consistent label encodings.
    A binary model is scored as two classes, columns for labels 0 and 1. ``method.options``
    accepts ``calibration_kwargs``, ``per_class_alpha``, which turns a scalar
    ``alpha`` into one level per class (class-conditional calibration in methods that
    support it, such as LABEL); LabelShift requires ``target_label_dist``
    in encoded class order, given in ``calibration_kwargs`` or estimated with
    ``target_label_dist: bbse`` (from unlabeled test predictions) or ``oracle`` (from
    test labels, a reference). Execution uses dataset order without test feedback.
    See :ref:`cpbench-fixed-calibration` for complete evaluation examples.

    Complete example (run from the repository root)::

        from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
        from pyhealth.benchmarks import Evaluation
        from pyhealth.benchmarks.cpbench import CPBench
        from pyhealth.calib.predictionset import BaseConformal
        from pyhealth.datasets import PatientSplit
        from pyhealth.models import MLP

        evaluation = Evaluation({
            # seed controls feature noise; mode generates one integer label per sample.
            "dataset": {
                "class": SyntheticDataset,
                "params": {"seed": 5, "mode": "multiclass"},
            },
            # The task chooses the label processor, without changing the raw labels.
            "task": {"class": SyntheticTask, "params": {"mode": "multiclass"}},
            "model": {
                "class": MLP,
                "params": {"embedding_dim": 8, "hidden_dim": 8},
                "training": {"epochs": 1},
            },
            "method": {
                "class": BaseConformal,
                "params": {"alpha": 0.1, "random_state": 17},
                "options": {"calibration_kwargs": {}},
            },
            "metrics": ["accuracy", "miscoverage_overall_ps", "set_size"],
            "protocol": {
                "split": {
                    "class": PatientSplit,
                    "params": {"ratios": [0.4, 0.4, 0.2], "seed": 5},
                },
                "seed": 17,
                "batch_size": 16,
                "device": "cpu",
                "order": "dataset",
                "feedback": "none",
            },
        })

        result = CPBench().evaluate([evaluation])[evaluation]
        assert result.status == "success", result.metadata

    Examples:
        >>> result = run(evaluation, cache_dir=None)  # doctest: +SKIP
    """
    options = deepcopy(evaluation.params["method"].get("options", {}))
    unknown = options.keys() - {
        "calibration_kwargs", "per_class_alpha", "target_label_dist"
    }
    if unknown:
        raise TypeError(f"unsupported method options: {sorted(unknown)}")

    calibration_kwargs = options.get("calibration_kwargs")
    source = options.get("target_label_dist")
    if source is not None:
        if evaluation.params["method"]["class"] is not LabelShift:
            raise ValueError("only LabelShift takes options.target_label_dist")
        if source not in SOURCES:
            raise ValueError(f"target_label_dist must be one of {SOURCES}, got {source!r}")
        if "target_label_dist" in (calibration_kwargs or {}):
            raise ValueError("give target_label_dist in calibration_kwargs or options, not both")

    require_protocol(evaluation.params["protocol"], order="dataset", feedback="none")

    params, splits, model = prepare_evaluation(
        evaluation,
        required=("calibration", "test"),
        outputs=required_model_outputs(evaluation),
        cache_dir=cache_dir,
    )

    require_classification_model(model)

    vocabulary = validate_label_encodings(model, splits)

    method_params = dict(params["method"].get("params", {}))
    if options.get("per_class_alpha"):
        method_params["alpha"] = per_class_alpha(
            method_params.get("alpha"), len(vocabulary)
        )
    predictor = params["method"]["class"](model, **method_params)
    estimated = {}
    if source is not None:
        parts = collect_model_predictions(
            model,
            splits,
            {"calibration": ("y_prob",), "test": ("y_prob",)},
            params["protocol"].get("batch_size", 32),
        )
        if model.mode == "binary":
            for part in parts.values():
                part["y_prob"] = binary_to_two_columns(part["y_prob"])
        target = target_label_distribution(
            source, parts["calibration"], parts["test"], len(vocabulary)
        )
        calibration_kwargs = {**(calibration_kwargs or {}), "target_label_dist": target}
        estimated = {"target_label_source": source, "target_label_dist": target.tolist()}
    predictor.calibrate(splits["calibration"], **(calibration_kwargs or {}))

    predictor.eval()
    predictions = predict_classification_sets(
        predictor,
        model,
        splits["test"],
        params["protocol"].get("batch_size", 32),
    )

    validate_multiclass_predictions(predictions, len(vocabulary))
    result = score_multiclass_predictions(
        predictions,
        params["metrics"],
        vocabulary,
        model_predictions=getattr(model, "predictions_path", None),
        n_calibration=len(splits["calibration"]),
    )
    if estimated:
        result = replace(result, metadata={**result.metadata, **estimated})
    if cache_dir is not None:
        path = prediction_cache_path(params, cache_dir)
        save_predictions(predictions, path)
        result = replace(result, artifact=path)

    return result
