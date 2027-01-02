"""Cluster-conditional prediction sets using model-derived reference embeddings."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.classification import (
    CLASSIFICATION_MODES,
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
from pyhealth.benchmarks.cpbench.shared.model_outputs import save_predictions
from pyhealth.calib.utils import extract_embeddings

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
    calibration = (
        evaluation.params["method"].get("options", {}).get("calibration_kwargs", {})
        or {}
    )
    fields = {
        "train": ("embed",),
        "calibration": ("y_prob",),
        "test": ("y_prob", "embed"),
    }
    if calibration.get("cal_embeddings") is None:
        fields["calibration"] += ("embed",)

    return fields


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Calibrate ClusterLabel using reference embeddings from the train partition.

    Requires a multiclass or binary model supporting ``embed=True``. Calibration arguments
    come from ``method.options.calibration_kwargs``; omit ``train_embeddings``
    because CPBench computes them. Execution uses dataset order without feedback.
    See :ref:`cpbench-cluster-label` for configuration and a complete example.

    Complete example (run from the repository root)::

        from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
        from pyhealth.benchmarks import Evaluation
        from pyhealth.benchmarks.cpbench import CPBench
        from pyhealth.calib.predictionset import ClusterLabel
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
                "class": ClusterLabel,
                "params": {"alpha": 0.1, "n_clusters": 2, "random_state": 17},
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
    unknown = options.keys() - {"calibration_kwargs"}
    if unknown:
        raise TypeError(f"unsupported method options: {sorted(unknown)}")

    calibration_kwargs = options.get("calibration_kwargs")

    require_protocol(evaluation.params["protocol"], order="dataset", feedback="none")

    arguments = dict(calibration_kwargs or {})
    if "train_embeddings" in arguments:
        raise ValueError("train_embeddings are computed from the declared train split")

    params, splits, model = prepare_evaluation(
        evaluation,
        required=("train", "calibration", "test"),
        outputs=required_model_outputs(evaluation),
        cache_dir=cache_dir,
    )

    require_classification_model(model)

    vocabulary = validate_label_encodings(model, splits)
    batch_size = params["protocol"].get("batch_size", 32)

    predictor = params["method"]["class"](model, **params["method"].get("params", {}))

    train_embeddings = extract_embeddings(
        model,
        splits["train"],
        batch_size=batch_size,
        device=params["protocol"].get("device", "cpu"),
    )

    arguments.setdefault("batch_size", batch_size)
    predictor.calibrate(
        splits["calibration"], train_embeddings=train_embeddings, **arguments
    )

    predictor.eval()
    predictions = predict_classification_sets(
        predictor, model, splits["test"], batch_size
    )

    validate_multiclass_predictions(predictions, len(vocabulary))
    result = score_multiclass_predictions(
        predictions,
        params["metrics"],
        vocabulary,
        model_predictions=getattr(model, "predictions_path", None),
        n_calibration=len(splits["calibration"]),
    )

    if cache_dir is not None:
        path = prediction_cache_path(params, cache_dir)
        save_predictions(predictions, path)
        result = replace(result, artifact=path)

    return result
