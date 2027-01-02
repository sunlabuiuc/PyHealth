"""Covariate-shift correction using native density estimation or supplied weights."""

import hashlib
import os
import tempfile
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.classification import (
    CLASSIFICATION_MODES,
    predict_classification_sets,
    require_classification_model,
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
from pyhealth.benchmarks.cpbench.shared.reuse import once
from pyhealth.calib.predictionset.covariate import (
    fit_classifier,
    kmm_weights,
    weights_from_classifier,
)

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
    method = evaluation.params["method"]
    options = method.get("options", {})
    calibration = options.get("calibration_kwargs", {}) or {}
    fields = {"calibration": ("y_prob",), "test": ("y_prob",)}
    if calibration.get("cal_weights") is None:
        fields["calibration"] += ("embed",)
        # each test point's embedding sets its own threshold (KMM matches on them too)
        fields["test"] += ("embed",)

    return fields


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Calibrate and score CovariateLabel using native density weighting.

    Requires a multiclass or binary model. Default density fitting uses all test inputs
    before prediction, without their labels, and requires ``embed=True``.
    Each test point's own embedding sets its threshold (Tibshirani et al. 2019,
    Corollary 1). Supplied ``cal_weights`` bypass embedding extraction and use one threshold. Omit calibration/test
    embeddings from options; CPBench computes them. Execution uses dataset order
    without feedback. ``method.options.weights: kmm`` replaces density estimation by
    kernel mean matching of the calibration and test embeddings
    (:func:`~pyhealth.calib.predictionset.covariate.kmm_weights`, parameters in
    ``method.options.weight_params``); KMM weights calibration points only, so one
    threshold is used for all test points. ``weights: logistic`` or ``forest`` instead
    fits a classifier that tells calibration from test embeddings (Tibshirani et al.
    2019, Section 2.3; ``weight_params`` may set ``clip`` and scikit-learn options),
    and each test point keeps its own threshold. See :ref:`cpbench-covariate-label` for options and examples.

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
    unknown = options.keys() - {"calibration_kwargs", "weights", "weight_params"}
    if unknown:
        raise TypeError(f"unsupported method options: {sorted(unknown)}")

    calibration = dict(options.get("calibration_kwargs") or {})
    supplied_embeddings = calibration.keys() & {"cal_embeddings", "test_embeddings"}
    if supplied_embeddings:
        raise ValueError(
            "cal_embeddings/test_embeddings are computed from declared splits"
        )

    require_protocol(evaluation.params["protocol"], order="dataset", feedback="none")

    weights = options.get("weights")
    if weights not in (None, "kmm", "logistic", "forest"):
        raise ValueError(
            f"method.options.weights must be 'kmm', 'logistic' or 'forest', got {weights!r}"
        )
    if weights is None and "weight_params" in options:
        raise ValueError("method.options.weight_params needs method.options.weights")

    method_params = evaluation.params["method"].get("params", {})
    has_source_density = method_params.get("kde_cal") is not None
    has_target_density = method_params.get("kde_test") is not None
    if has_source_density != has_target_density:
        raise ValueError("kde_cal and kde_test must be supplied together")
    if weights and (has_source_density or calibration.get("cal_weights") is not None):
        raise ValueError("choose one of kmm weights, cal_weights and densities")

    params, splits, model = prepare_evaluation(
        evaluation,
        required=("calibration", "test"),
        outputs=required_model_outputs(evaluation),
        cache_dir=cache_dir,
    )

    require_classification_model(model)

    vocabulary = validate_label_encodings(model, splits)
    batch_size = params["protocol"].get("batch_size", 32)

    method_kwargs = dict(params["method"].get("params", {}))
    embedded = {}

    def embeddings_of(role):  # one pass over each split, however many steps need it
        if role not in embedded:
            embedded[role] = _extract_embeddings(model, splits[role], batch_size)
        return embedded[role]

    if weights in ("logistic", "forest"):
        # Tibshirani et al. 2019, Section 2.3: weights from a classifier that tells the
        # calibration covariates from the test covariates; one fit serves every level
        settings = dict(options.get("weight_params") or {})
        clip = tuple(settings.pop("clip", (0.01, 0.99)))
        fitted = _fitted_classifier(
            embeddings_of("calibration"),
            embeddings_of("test"),
            weights,
            settings,
            cache_dir,
        )
        method_kwargs["kde_cal"], method_kwargs["kde_test"] = weights_from_classifier(
            fitted, clip
        )
        has_source_density = True

    predictor = params["method"]["class"](model, **method_kwargs)

    rows = None
    if weights == "kmm":
        calibration["cal_weights"] = _matched_weights(
            embeddings_of("calibration"),
            embeddings_of("test"),
            options.get("weight_params") or {},
            cache_dir,
            params["protocol"].get("device", "cpu"),
        )

    elif calibration.get("cal_weights") is None:
        calibration["cal_embeddings"] = embeddings_of("calibration")

        # Every test point's own embedding sets its own threshold (Corollary 1 of
        # Tibshirani et al. 2019); without them the method falls back to one threshold.
        test_embeddings = embeddings_of("test")
        if not has_source_density:
            calibration["test_embeddings"] = test_embeddings

        rows = _RowEmbeddings(test_embeddings, model.label_keys[0])

    predictor.calibrate(splits["calibration"], **calibration)

    predictor.eval()
    predictions = predict_classification_sets(
        predictor,
        model,
        splits["test"],
        batch_size,
        extra_inputs=rows,
    )
    if rows is not None:
        rows.finish()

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


def _matched_weights(calibration, test, settings, cache_dir, device="cpu"):
    """KMM weights, computed once for the runs that share these embeddings.

    They do not depend on the level and take minutes for large samples. A run on a
    GPU solves there, one solve at a time per GPU: a CPU takes tens of times as
    long, and several large kernels at once would not fit the GPU's memory.
    """
    path = None
    if cache_dir is not None:
        digest = hashlib.sha256(repr(sorted(settings.items())).encode())
        for array in (calibration, test):
            array = np.ascontiguousarray(array)
            digest.update(f"{array.shape}{array.dtype}".encode())
            digest.update(array.tobytes())
        path = Path(cache_dir) / "cpbench" / "weights" / f"kmm-{digest.hexdigest()[:40]}.pkl"
    on_gpu = torch.device(device).type == "cuda"

    def solve():
        if on_gpu:
            try:
                return kmm_weights(calibration, test, **{"device": str(device), **settings})
            except torch.cuda.OutOfMemoryError:
                pass  # others hold the GPU's memory: the CPU gives the same weights
        return kmm_weights(calibration, test, **settings)

    turn = nullcontext()
    if on_gpu and (path is None or not path.exists()):
        card = torch.cuda.get_device_properties(device)
        user = os.getuid() if hasattr(os, "getuid") else "user"  # no user ids on Windows
        name = f"pyhealth-kmm-{user}-{getattr(card, 'uuid', device)}.lock"
        turn = FileLock(os.path.join(tempfile.gettempdir(), name))
    with turn:  # waiting for the GPU is not part of the solve's time
        weights, _, _ = once(path, solve)
    return weights


def _fitted_classifier(calibration, test, kind, settings, cache_dir):
    """The calibration-versus-test classifier, fitted once for the runs that share these embeddings."""
    path = None
    if cache_dir is not None:
        digest = hashlib.sha256(repr((kind, sorted(settings.items()))).encode())
        for array in (calibration, test):
            array = np.ascontiguousarray(array)
            digest.update(f"{array.shape}{array.dtype}".encode())
            digest.update(array.tobytes())
        path = Path(cache_dir) / "cpbench" / "weights" / f"classifier-{digest.hexdigest()[:40]}.pkl"
    random_state = settings.get("random_state")
    kwargs = {k: v for k, v in settings.items() if k != "random_state"}
    fitted, _, _ = once(
        path, lambda: fit_classifier(calibration, test, kind, random_state, **kwargs)
    )
    return fitted


class _RowEmbeddings:
    """Hand out the next rows of the test embeddings, one batch at a time.

    Batches arrive in dataset order (the protocol's ``order`` is ``dataset``), so the
    rows of a batch are the next ones.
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

    def finish(self):
        if self.position != len(self.embeddings):
            raise ValueError(
                f"{len(self.embeddings)} test embeddings but {self.position} test samples"
            )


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
