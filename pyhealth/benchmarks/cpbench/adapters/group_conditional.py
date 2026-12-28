"""Group-conditional prediction sets using a subgroup field of each sample."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.classification import (
    score_multiclass_predictions,
    validate_label_encodings,
    validate_multiclass_predictions,
)
from pyhealth.benchmarks.cpbench.shared.collection import collect_predictions
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    load_sample_field,
    prediction_cache_path,
    prepare_evaluation,
    require_protocol,
)
from pyhealth.benchmarks.cpbench.shared.model_outputs import save_predictions

#: Task modes this adapter accepts; the command line checks choices against it.
TASK_MODES = ("multiclass",)


def required_model_outputs(evaluation):
    """Declare the base outputs required by this adapter.

    Examples:
        >>> from types import SimpleNamespace
        >>> ev = SimpleNamespace(params={"method": {"class": dict}})
        >>> required_model_outputs(ev)
        {'calibration': ('y_prob',), 'test': ('y_prob',)}
    """
    return {"calibration": ("y_prob",), "test": ("y_prob",)}


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Calibrate GroupConditionalConformal on the subgroups of calibration samples.

    Requires a multiclass model and a raw sample field, named by the method's
    ``group_key`` (default ``"subgroup"``), in the calibration and test samples.
    CPBench supplies scores, labels and groups to ``calibrate`` and the test
    groups to ``forward``, so ``method.options`` takes no calibration arguments.
    Execution uses dataset order without feedback.
    See :ref:`cpbench-group-conditional` for configuration and a complete example.

    Complete example (run from the repository root)::

        from examples.cpbench.synthetic_data import (
            GroupedSyntheticDataset,
            SyntheticTask,
        )
        from pyhealth.benchmarks import Evaluation
        from pyhealth.benchmarks.cpbench import CPBench
        from pyhealth.calib.predictionset import GroupConditionalConformal
        from pyhealth.datasets import PatientSplit
        from pyhealth.models import MLP

        evaluation = Evaluation({
            # Each sample has a raw "subgroup" field ("a" or "b") outside the schemas.
            "dataset": {"class": GroupedSyntheticDataset, "params": {"seed": 5}},
            "task": {"class": SyntheticTask, "params": {"mode": "multiclass"}},
            "model": {
                "class": MLP,
                "params": {"embedding_dim": 8, "hidden_dim": 8},
                "training": {"epochs": 1},
            },
            "method": {
                "class": GroupConditionalConformal,
                "params": {"alpha": {"a": 0.1, "b": 0.2}, "random_state": 17},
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
    if options.get("calibration_kwargs"):
        raise ValueError(
            "CPBench supplies GroupConditionalConformal's calibration data"
        )

    require_protocol(evaluation.params["protocol"], order="dataset", feedback="none")

    params, splits, model = prepare_evaluation(
        evaluation,
        required=("calibration", "test"),
        outputs=required_model_outputs(evaluation),
        cache_dir=cache_dir,
    )

    if model.mode not in TASK_MODES:
        raise ValueError("multiclass prediction requires a multiclass model")

    vocabulary = validate_label_encodings(model, splits)
    batch_size = params["protocol"].get("batch_size", 32)

    predictor = params["method"]["class"](model, **params["method"].get("params", {}))
    groups = load_sample_field(
        params,
        splits,
        model,
        predictor.group_key,
        ("calibration", "test"),
        cache_dir=cache_dir,
    )

    label_key = model.label_keys[0]
    calibration = collect_predictions(
        splits["calibration"],
        batch_size,
        predict_batch=lambda batch: _model_scores(model, batch, label_key),
    )
    predictor.calibrate(
        scores=calibration["y_prob"],
        labels=calibration["y_true"],
        groups=groups["calibration"],
    )

    predictor.eval()
    test_groups = iter(groups["test"])

    def predict_batch(batch):
        features = {key: batch[key] for key in model.feature_keys}
        count = len(batch[label_key])
        batch_groups = [next(test_groups) for _ in range(count)]
        with torch.no_grad():
            output = predictor(**features, **{predictor.group_key: batch_groups})

        return {
            "y_true": torch.as_tensor(batch[label_key]).detach().cpu().numpy(),
            "y_prob": output["y_prob"].detach().cpu().numpy(),
            "y_predset": output["y_predset"].detach().cpu().numpy(),
        }

    predictions = collect_predictions(splits["test"], batch_size, predict_batch)

    validate_multiclass_predictions(predictions, len(vocabulary))
    result = score_multiclass_predictions(
        predictions,
        params["metrics"],
        vocabulary,
        model_predictions=getattr(model, "predictions_path", None),
    )

    if cache_dir is not None:
        path = prediction_cache_path(params, cache_dir)
        save_predictions(predictions, path)
        result = replace(result, artifact=path)

    return result


def _model_scores(model, batch, label_key):
    features = {key: batch[key] for key in model.feature_keys}
    with torch.no_grad():
        output = model(**features)

    return {
        "y_true": torch.as_tensor(batch[label_key]).detach().cpu().numpy(),
        "y_prob": output["y_prob"].detach().cpu().numpy(),
    }
