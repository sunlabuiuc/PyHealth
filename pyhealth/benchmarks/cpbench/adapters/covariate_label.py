"""Covariate-shift correction using native density estimation or supplied weights."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.classification import (
    predict_classification_sets,
    score_multiclass_predictions,
    validate_label_encodings,
    validate_multiclass_predictions,
)
from pyhealth.benchmarks.cpbench.shared.collection import collect_predictions
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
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
        >>> "calibration" in required_model_outputs(ev)
        True
    """
    method = evaluation.params["method"]
    calibration = method.get("options", {}).get("calibration_kwargs", {}) or {}
    fields = {"calibration": ("y_prob",), "test": ("y_prob",)}
    if calibration.get("cal_weights") is None:
        fields["calibration"] += ("embed",)
        fields["test"] += ("embed",)

    return fields


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Calibrate and score CovariateLabel using native density weighting.

    Requires a multiclass model. Default density fitting uses all test inputs
    before prediction, without their labels, and requires ``embed=True``. Each
    test point's embedding then sets its own threshold (Corollary 1 of
    Tibshirani et al. 2019). Supplied ``cal_weights`` bypass embedding
    extraction and give one threshold for all test points. Omit calibration/test
    embeddings from options; CPBench computes them. Execution uses dataset order
    without feedback. See :ref:`cpbench-covariate-label` for options and examples.

    Complete example (run from the repository root)::

        from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
        from pyhealth.benchmarks import Evaluation
        from pyhealth.benchmarks.cpbench import CPBench
        from pyhealth.calib.predictionset import CovariateLabel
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
                "class": CovariateLabel,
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
    unknown = options.keys() - {"calibration_kwargs"}
    if unknown:
        raise TypeError(f"unsupported method options: {sorted(unknown)}")

    calibration = dict(options.get("calibration_kwargs") or {})
    supplied_embeddings = calibration.keys() & {"cal_embeddings", "test_embeddings"}
    if supplied_embeddings:
        raise ValueError(
            "cal_embeddings/test_embeddings are computed from declared splits"
        )

    require_protocol(evaluation.params["protocol"], order="dataset", feedback="none")

    method_params = evaluation.params["method"].get("params", {})
    has_source_density = method_params.get("kde_cal") is not None
    has_target_density = method_params.get("kde_test") is not None
    if has_source_density != has_target_density:
        raise ValueError("kde_cal and kde_test must be supplied together")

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

    test_rows = None
    if calibration.get("cal_weights") is None:
        calibration["cal_embeddings"] = _extract_embeddings(
            model, splits["calibration"], batch_size
        )
        # Every test point's own embedding sets its own threshold (Corollary 1 of
        # Tibshirani et al. 2019). Without them at prediction time CovariateLabel
        # falls back to one threshold for all test points.
        test_embeddings = _extract_embeddings(model, splits["test"], batch_size)
        if not has_source_density:
            calibration["test_embeddings"] = test_embeddings
        test_rows = _RowEmbeddings(test_embeddings, model.label_keys[0])

    predictor.calibrate(splits["calibration"], **calibration)

    predictor.eval()
    predictions = predict_classification_sets(
        predictor, model, splits["test"], batch_size, extra_inputs=test_rows
    )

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


class _RowEmbeddings:
    """Hand out the next rows of the test embeddings, one batch at a time.

    Batches arrive in dataset order (the protocol requires ``order="dataset"``),
    so a batch's rows are the next ones.

    Examples:
        >>> rows = _RowEmbeddings([[1.0], [2.0], [3.0]], "label")
        >>> rows({"label": [0, 1]})
        {'test_embeddings': [[1.0], [2.0]]}
    """

    def __init__(self, embeddings, label_key):
        self.embeddings = embeddings
        self.label_key = label_key
        self.position = 0

    def __call__(self, batch):
        count = len(batch[self.label_key])
        rows = self.embeddings[self.position : self.position + count]
        if len(rows) != count:
            raise ValueError("fewer test embeddings than test samples")
        self.position += count

        return {"test_embeddings": rows}


def _extract_embeddings(model, dataset, batch_size):
    """Collect model embeddings using features only, preserving dataset order."""

    def predict_batch(batch):
        features = {key: batch[key] for key in model.feature_keys}
        output = model(**features, embed=True)
        if "embed" not in output:
            raise ValueError(
                "CovariateLabel density estimation requires embed=True output"
            )

        return {"embed": output["embed"].detach().cpu().numpy()}

    with torch.no_grad():
        predictions = collect_predictions(dataset, batch_size, predict_batch)

    return predictions["embed"]
