"""Label-shift calibration with known or estimated target label mixes."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.classification import (
    predict_classification_sets,
    score_multiclass_predictions,
    validate_label_encodings,
    validate_multiclass_predictions,
)
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    prediction_cache_path,
    prepare_evaluation,
    require_protocol,
)
from pyhealth.benchmarks.cpbench.shared.model_outputs import (
    collect_model_predictions,
    save_predictions,
)
from pyhealth.calib.predictionset import bbse, em

_OPTIONS = {"calibration_kwargs", "estimator", "estimator_params", "target_split"}
_CALIBRATION_KWARGS = {"target_label_dist", "source_label_dist"}
_ESTIMATOR_PARAMS = {"bbse": set(), "em": {"max_iter", "tol"}}
_TARGET_SPLITS = {"test", "validation"}


def required_model_outputs(evaluation):
    """Declare the base outputs required by this adapter.

    Examples:
        >>> from types import SimpleNamespace
        >>> options = {"calibration_kwargs": {"target_label_dist": [0.5, 0.5]}}
        >>> ev = SimpleNamespace(params={"method": {"options": options}})
        >>> required_model_outputs(ev)
        {'calibration': ('y_prob',), 'test': ('y_prob',)}
        >>> ev.params["method"]["options"] = {
        ...     "estimator": "em", "target_split": "validation"
        ... }
        >>> required_model_outputs(ev)["validation"]
        ('y_prob',)
    """
    options = _parse_options(evaluation.params["method"].get("options", {}))
    fields = {"calibration": ("y_prob",), "test": ("y_prob",)}
    fields.setdefault(options["target_split"], ("y_prob",))
    return fields


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Calibrate LabelShift with a known mix or a BBSE/EM estimate.

    ``method.options`` accepts ``calibration_kwargs`` plus, for estimation,
    ``estimator`` (``"bbse"`` or ``"em"``), ``estimator_params`` and
    ``target_split``. Without an estimator, ``target_label_dist`` is required
    in ``calibration_kwargs``. With an estimator, ``target_label_dist`` is
    rejected and the estimate is recorded in Result metadata. Estimating from
    the test split is transductive: target labels are not used, but the same
    test outputs are scored. See :ref:`cpbench-label-shift` for examples.

    Examples:
        >>> result = run(evaluation, cache_dir=None)  # doctest: +SKIP
    """
    options = _parse_options(evaluation.params["method"].get("options", {}))
    require_protocol(evaluation.params["protocol"], order="dataset", feedback="none")

    target_split = options["target_split"]
    params, splits, model = prepare_evaluation(
        evaluation,
        required=("calibration", "test", target_split),
        outputs=required_model_outputs(evaluation),
        cache_dir=cache_dir,
    )

    if model.mode != "multiclass":
        raise ValueError("multiclass prediction requires a multiclass model")

    vocabulary = validate_label_encodings(model, splits)
    calibration_kwargs = dict(options["calibration_kwargs"])
    metadata = {}

    if options["estimator"] is not None:
        estimate = _estimate_target_label_dist(
            model,
            splits,
            vocabulary,
            estimator=options["estimator"],
            estimator_params=options["estimator_params"],
            target_split=target_split,
            source_label_dist=calibration_kwargs.get("source_label_dist"),
            batch_size=params["protocol"].get("batch_size", 32),
        )
        calibration_kwargs["target_label_dist"] = estimate
        metadata["label_shift"] = {
            "estimator": options["estimator"],
            "target_split": target_split,
            "estimation_setting": (
                "transductive" if target_split == "test" else "held_out_target_split"
            ),
            "target_label_dist": estimate.tolist(),
            "source_prior": (
                "supplied"
                if calibration_kwargs.get("source_label_dist") is not None
                else "empirical"
            ),
        }

    predictor = params["method"]["class"](model, **params["method"].get("params", {}))
    predictor.calibrate(splits["calibration"], **calibration_kwargs)

    predictor.eval()
    predictions = predict_classification_sets(
        predictor, model, splits["test"], params["protocol"].get("batch_size", 32)
    )

    validate_multiclass_predictions(predictions, len(vocabulary))
    result = score_multiclass_predictions(
        predictions,
        params["metrics"],
        vocabulary,
        model_predictions=getattr(model, "predictions_path", None),
    )
    if metadata:
        result = replace(result, metadata={**result.metadata, **metadata})

    if cache_dir is not None:
        path = prediction_cache_path(params, cache_dir)
        save_predictions(predictions, path)
        result = replace(result, artifact=path)

    return result


def _parse_options(options):
    options = deepcopy(options or {})
    if not isinstance(options, Mapping):
        raise TypeError("method.options must be a mapping")

    unknown = options.keys() - _OPTIONS
    if unknown:
        raise TypeError(f"unsupported method options: {sorted(unknown)}")

    calibration_kwargs = options.get("calibration_kwargs") or {}
    if not isinstance(calibration_kwargs, Mapping):
        raise TypeError("calibration_kwargs must be a mapping")
    calibration_kwargs = dict(calibration_kwargs)
    unknown = calibration_kwargs.keys() - _CALIBRATION_KWARGS
    if unknown:
        raise TypeError(f"unsupported calibration_kwargs: {sorted(unknown)}")

    estimator = options.get("estimator")
    if estimator is not None and estimator not in _ESTIMATOR_PARAMS:
        raise ValueError(f"unsupported LabelShift estimator: {estimator!r}")

    estimator_params = options.get("estimator_params") or {}
    if not isinstance(estimator_params, Mapping):
        raise TypeError("estimator_params must be a mapping")
    estimator_params = dict(estimator_params)

    target_split = options.get("target_split", "test")
    if target_split not in _TARGET_SPLITS:
        raise ValueError(f"unsupported LabelShift target_split: {target_split!r}")

    if estimator is None:
        if estimator_params:
            raise TypeError("estimator_params requires an estimator")
        if "target_split" in options:
            raise TypeError("target_split requires an estimator")
        if "target_label_dist" not in calibration_kwargs:
            raise TypeError(
                "LabelShift requires target_label_dist when no estimator is named"
            )
    else:
        if "target_label_dist" in calibration_kwargs:
            raise ValueError(
                "target_label_dist cannot be supplied with a LabelShift estimator"
            )
        unknown = estimator_params.keys() - _ESTIMATOR_PARAMS[estimator]
        if unknown:
            raise TypeError(
                f"unsupported {estimator} estimator_params: {sorted(unknown)}"
            )

    return {
        "calibration_kwargs": calibration_kwargs,
        "estimator": estimator,
        "estimator_params": estimator_params,
        "target_split": target_split,
    }


def _estimate_target_label_dist(
    model,
    splits,
    vocabulary,
    *,
    estimator,
    estimator_params,
    target_split,
    source_label_dist,
    batch_size,
):
    outputs = _model_outputs(model, splits, ("calibration", target_split), batch_size)
    num_classes = len(vocabulary)
    calibration = _validate_outputs(outputs["calibration"], num_classes, "calibration")
    target = _validate_outputs(outputs[target_split], num_classes, target_split)

    if estimator == "bbse":
        return bbse(
            calibration["y_true"],
            calibration["y_prob"].argmax(axis=1),
            target["y_prob"].argmax(axis=1),
            num_classes=num_classes,
        )

    return em(
        calibration["y_true"],
        target["y_prob"],
        source_label_dist=source_label_dist,
        **estimator_params,
    )


def _model_outputs(model, splits, roles, batch_size):
    predictions = getattr(model, "predictions", None)
    if predictions is not None:
        return {
            role: {
                "y_true": np.asarray(predictions[role]["y_true"]),
                "y_prob": np.asarray(predictions[role]["y_prob"]),
            }
            for role in roles
        }

    collected = collect_model_predictions(
        model, splits, {role: ("y_prob",) for role in roles}, batch_size
    )
    return {
        role: {
            "y_true": np.asarray(collected[role]["y_true"]),
            "y_prob": np.asarray(collected[role]["y_prob"]),
        }
        for role in roles
    }


def _validate_outputs(outputs, num_classes, role):
    y_true = np.asarray(outputs["y_true"])
    y_prob = np.asarray(outputs["y_prob"], dtype=np.float64)
    if y_true.ndim != 1 or len(y_true) == 0:
        raise ValueError(f"{role} outputs must contain one label per row")
    if y_prob.shape != (len(y_true), num_classes):
        raise ValueError(f"{role} y_prob must match the class vocabulary")
    if not np.all(np.isfinite(y_prob)):
        raise ValueError(f"{role} y_prob must contain finite probabilities")
    if np.any((y_prob < 0) | (y_prob > 1)):
        raise ValueError(f"{role} y_prob must contain probabilities in [0, 1]")
    if not np.allclose(y_prob.sum(axis=1), 1, atol=1e-5):
        raise ValueError(f"{role} y_prob rows must sum to one")
    return {"y_true": y_true, "y_prob": y_prob}
