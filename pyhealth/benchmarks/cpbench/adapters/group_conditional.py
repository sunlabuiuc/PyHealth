"""Group-conditional prediction sets using a subgroup field of each sample."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.classification import (
    BATCH_PREFIX,
    encode_binary_labels,
    predict_classification_set_batch,
    require_classification_model,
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

DEFAULT_GROUP_KEY = "subgroup"


def group_key(evaluation) -> str:
    """Name of the sample field that holds each sample's group.

    Examples:
        >>> from types import SimpleNamespace
        >>> group_key(SimpleNamespace(params={"method": {"params": {"group_key": "site"}}}))
        'site'
        >>> group_key(SimpleNamespace(params={"method": {}}))
        'subgroup'
    """
    return evaluation.params["method"].get("params", {}).get(
        "group_key", DEFAULT_GROUP_KEY
    )


def _draws_cached_rows(protocol) -> bool:
    """Whether calibration and test rows are picked from one pool of cached outputs."""
    return bool(protocol.get("redraw") or protocol.get("tuning"))


def required_model_outputs(evaluation):
    """Declare the base outputs required by this adapter.

    Under re-draws or tuning, calibration and test rows are picked from one
    cached pool, so each row's group is cached with its outputs instead of
    being reloaded from the dataset.

    Examples:
        >>> from types import SimpleNamespace
        >>> ev = SimpleNamespace(params={"method": {"class": dict}})
        >>> required_model_outputs(ev)
        {'calibration': ('y_prob',), 'test': ('y_prob',)}
    """
    fields = ("y_prob",)
    if _draws_cached_rows(getattr(evaluation, "params", {}).get("protocol", {})):
        fields += (BATCH_PREFIX + group_key(evaluation),)
    return {"calibration": fields, "test": fields}


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Calibrate GroupConditionalConformal on the subgroups of calibration samples.

    Requires a multiclass or binary model and a raw sample field, named by the method's
    ``group_key`` (default ``"subgroup"``), in the calibration and test samples.
    CPBench supplies scores, labels and groups to ``calibrate`` and the test
    groups to ``forward``, so ``method.options`` takes no calibration arguments.
    Execution uses dataset order without feedback. The result's metadata reports
    the group key, the threshold of every group, the marginal fallback threshold
    and the number of test rows from a group not seen at calibration.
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

    binary = require_classification_model(model) == "binary"

    vocabulary = validate_label_encodings(model, splits)
    batch_size = params["protocol"].get("batch_size", 32)

    predictor = params["method"]["class"](model, **params["method"].get("params", {}))
    key, roles = predictor.group_key, ("calibration", "test")
    if _draws_cached_rows(params["protocol"]):
        groups = {role: _row_groups(splits[role], key) for role in roles}
    else:
        groups = load_sample_field(
            params, splits, model, key, roles, cache_dir=cache_dir
        )

    label_key = model.label_keys[0]
    calibration = collect_predictions(
        splits["calibration"],
        batch_size,
        predict_batch=lambda batch: _model_scores(model, batch, label_key),
    )
    labels = calibration["y_true"]
    predictor.calibrate(
        scores=calibration["y_prob"],
        labels=encode_binary_labels(labels) if binary else labels,
        groups=groups["calibration"],
    )

    predictor.eval()
    test_groups = iter(groups["test"])

    def predict_batch(batch):
        count = len(batch[label_key])
        batch_groups = [next(test_groups) for _ in range(count)]
        return predict_classification_set_batch(
            predictor,
            batch,
            model.feature_keys,
            label_key,
            binary=binary,
            extra_inputs=lambda _: {key: batch_groups},
        )

    predictions = collect_predictions(splits["test"], batch_size, predict_batch)

    validate_multiclass_predictions(predictions, len(vocabulary))
    result = score_multiclass_predictions(
        predictions,
        params["metrics"],
        vocabulary,
        model_predictions=getattr(model, "predictions_path", None),
        n_calibration=len(splits["calibration"]),
        alpha=evaluation.params["method"].get("params", {}).get("alpha"),
    )
    result = replace(
        result,
        metadata={
            **result.metadata,
            "group_key": key,
            "group_thresholds": {
                str(group): float(threshold)
                for group, threshold in predictor.q_hat.items()
            },
            "marginal_threshold": float(predictor.q_hat_marginal),
            "unseen_group_rows": int(
                sum(group not in predictor.q_hat for group in groups["test"])
            ),
        },
    )

    if cache_dir is not None:
        path = prediction_cache_path(params, cache_dir)
        saved = {**predictions, BATCH_PREFIX + key: np.asarray(groups["test"])}
        save_predictions(saved, path)
        result = replace(result, artifact=path)

    return result


def _row_groups(rows, key):
    """The group of every row, in order."""
    values = []
    for index in range(len(rows)):
        row = rows[index]
        if key not in row:
            raise ValueError(f"samples must provide the field {key!r}")
        value = row[key]
        values.append(value.item() if isinstance(value, torch.Tensor) else value)
    return np.asarray(values)


def _model_scores(model, batch, label_key):
    features = {key: batch[key] for key in model.feature_keys}
    with torch.no_grad():
        output = model(**features)

    return {
        "y_true": torch.as_tensor(batch[label_key]).detach().cpu().numpy(),
        "y_prob": output["y_prob"].detach().cpu().numpy(),
    }
