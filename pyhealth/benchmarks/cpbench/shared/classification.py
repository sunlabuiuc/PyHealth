"""Classification prediction calls, label/output checks and multiclass scoring."""

import numpy as np
import torch

from pyhealth.benchmarks import Result
from pyhealth.calib.utils import binary_to_two_columns
from pyhealth.metrics import multiclass_metrics_fn

from .collection import collect_predictions
from .set_metrics import SET_METRICS, set_metrics

CLASSIFICATION_MODES = ("multiclass", "binary")

# A requested output named ``batch:<key>`` is copied from the data batch
# instead of the model. Group ids and other per-sample attributes use it,
# so cached runs, which never reload the dataset, can still serve them.
BATCH_PREFIX = "batch:"


def require_classification_model(model):
    """Return the model mode, requiring a multiclass or binary classifier.

    Prediction-set adapters score every task as a set over class columns. A binary
    model is presented to them as two classes, columns for labels 0 and 1.

    Examples:
        >>> from types import SimpleNamespace
        >>> require_classification_model(SimpleNamespace(mode="binary"))
        'binary'
        >>> require_classification_model(SimpleNamespace(mode="multilabel"))
        Traceback (most recent call last):
            ...
        ValueError: set prediction requires a multiclass or binary model, got mode='multilabel'
    """
    mode = getattr(model, "mode", None)
    if mode not in CLASSIFICATION_MODES:
        raise ValueError(
            "set prediction requires a multiclass or binary model, "
            f"got mode={mode!r}"
        )

    return mode


def encode_binary_labels(values):
    """Return binary labels as a one-dimensional integer array of 0 and 1.

    Binary label processors yield one float per sample, shaped (N,) or (N, 1).

    Examples:
        >>> encode_binary_labels(np.array([[0.0], [1.0]])).tolist()
        [0, 1]
        >>> encode_binary_labels(np.array([[0.5]]))
        Traceback (most recent call last):
            ...
        ValueError: binary labels must be one 0/1 value per sample
    """
    values = np.asarray(values)
    flat = values.reshape(len(values), -1)
    if flat.shape[1] != 1 or not np.isin(flat, [0, 1]).all():
        raise ValueError("binary labels must be one 0/1 value per sample")

    return flat[:, 0].astype(np.int64)


def per_class_alpha(alpha, class_count):
    """One miscoverage level per class, as a list.

    A scalar becomes ``class_count`` copies; a sequence must already have one level per
    class. Methods such as LABEL and BaseConformal treat a scalar ``alpha`` as a
    marginal level and an array as per-class levels, so this selects class-conditional
    calibration. Whether each level lies in (0, 1) is left to the method.

    Examples:
        >>> per_class_alpha(0.1, 3)
        [0.1, 0.1, 0.1]
        >>> per_class_alpha([0.1, 0.2], 2)
        [0.1, 0.2]
        >>> per_class_alpha([0.1, 0.2], 3)
        Traceback (most recent call last):
            ...
        ValueError: alpha has 2 levels but the task has 3 classes
    """
    if alpha is None or isinstance(alpha, (bool, str)):
        raise ValueError(f"per_class_alpha needs a numeric alpha, got {alpha!r}")
    levels = np.asarray(alpha, dtype=float)
    if levels.ndim == 0:
        return [float(levels)] * class_count
    if levels.ndim != 1 or len(levels) != class_count:
        raise ValueError(
            f"alpha has {levels.size} levels but the task has {class_count} classes"
        )
    return [float(level) for level in levels]


# --- Label and output validation ---


def validate_label_encodings(model, splits):
    """Check feature/label separation and shared class ordering across splits.

    Examples:
        >>> from types import SimpleNamespace
        >>> processor = SimpleNamespace(label_vocab={"a": 0, "b": 1})
        >>> dataset = SimpleNamespace(output_processors={"label": processor})
        >>> model = SimpleNamespace(
        ...     feature_keys=["x"], label_keys=["label"], dataset=dataset
        ... )
        >>> validate_label_encodings(model, {"calibration": dataset, "test": dataset})
        {'a': 0, 'b': 1}
    """
    if len(model.label_keys) != 1:
        raise ValueError("prediction-set collection requires one label key")

    label_key = model.label_keys[0]
    if label_key in model.feature_keys:
        raise ValueError("the label must not be a model feature")

    vocabulary = model.dataset.output_processors[label_key].label_vocab
    if getattr(model, "mode", None) == "multiclass" and len(vocabulary) < 2:
        # every method would "succeed" on such a problem and report nothing
        raise ValueError(
            f"the training split has only {len(vocabulary)} class; a multiclass "
            "evaluation needs at least two (a development subset can hold one class)"
        )

    for name, dataset in splits.items():
        processor = dataset.output_processors.get(label_key)
        if getattr(processor, "label_vocab", None) != vocabulary:
            raise ValueError(
                f"{name} label encoding differs from model; reuse fitted processors"
            )

    return vocabulary


def validate_multiclass_predictions(predictions, class_count) -> None:
    """Check alignment, class membership, probabilities and encoded labels.

    Examples:
        >>> predictions = {
        ...     "y_true": np.array([0, 1]),
        ...     "y_prob": np.array([[0.8, 0.2], [0.1, 0.9]]),
        ...     "y_predset": np.array([[1, 0], [0, 1]]),
        ... }
        >>> validate_multiclass_predictions(predictions, class_count=2)
    """
    truth, probabilities, sets = (
        predictions["y_true"],
        predictions["y_prob"],
        predictions["y_predset"],
    )
    if truth.ndim != 1 or probabilities.shape != (len(truth), class_count):
        raise ValueError("prediction/label shape does not match the class vocabulary")

    if sets.shape != probabilities.shape or not np.isin(sets, [0, 1]).all():
        raise ValueError("y_predset must be a class membership mask matching y_prob")

    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    ):
        raise ValueError("y_prob must contain finite, normalized class probabilities")

    if not np.issubdtype(truth.dtype, np.integer) or np.any(
        (truth < 0) | (truth >= class_count)
    ):
        raise ValueError("test labels are outside the encoded class vocabulary")


# --- Prediction ---


def predict_classification_sets(
    predictor, model, dataset, batch_size, extra_keys=(), extra_inputs=None
):
    """Collect classification sets through the format-independent collector.

    ``extra_inputs`` is a function of a batch returning more keyword arguments for
    the predictor, for inputs that do not come from the data (such as per-row
    embeddings held by the caller).

    Examples:
        >>> from types import SimpleNamespace
        >>> model = SimpleNamespace(feature_keys=["x"], label_keys=["label"])
        >>> samples = [{"x": torch.tensor([0.8, 0.2]), "label": torch.tensor(0)}]
        >>> predictor = lambda x: {"y_prob": x, "y_predset": x > 0.5}
        >>> predictions = predict_classification_sets(predictor, model, samples, 1)
        >>> predictions["y_predset"].tolist()
        [[True, False]]
    """
    return collect_predictions(
        dataset,
        batch_size,
        predict_batch=lambda batch: predict_classification_set_batch(
            predictor,
            batch,
            model.feature_keys,
            model.label_keys[0],
            binary=getattr(model, "mode", None) == "binary",
            extra_keys=extra_keys,
            extra_inputs=extra_inputs,
        ),
    )


def predict_classification_set_batch(
    predictor, batch, feature_keys, label_key, binary=False, extra_keys=(),
    extra_inputs=None,
):
    """Call a PyTorch set predictor with features only, returning NumPy views.

    The collector copies these views. An online adapter recording them before
    feedback must use copy_predictions before calling the method's update.

    A binary predictor reports its native probability of the positive label.
    With ``binary=True`` the result is expressed over the two class columns,
    [1 - p, p], and the labels become integer 0/1, matching the prediction sets.

    ``extra_keys`` names data fields, such as a demographic group, that the
    predictor needs besides the model's features. They are passed to the
    predictor and returned under ``batch:<key>`` so callers can keep them.

    ``extra_inputs`` is a function of the batch returning more keyword arguments for the
    predictor, for inputs that do not come from the data (for example per-row embeddings
    held by the caller). They are passed on and not returned.

    Examples:
        >>> predictor = lambda x: {"y_prob": x, "y_predset": x > 0.5}
        >>> batch = {"x": torch.tensor([[0.8, 0.2]]), "label": torch.tensor([0])}
        >>> predictions = predict_classification_set_batch(
        ...     predictor, batch, feature_keys=["x"], label_key="label"
        ... )
        >>> predictions["y_true"].tolist()
        [0]
    """
    features = {key: batch[key] for key in (*feature_keys, *extra_keys)}
    if extra_inputs is not None:
        features.update(extra_inputs(batch))

    with torch.no_grad():
        output = predictor(**features)

    if not {"y_prob", "y_predset"} <= output.keys():
        raise ValueError(
            "classification set predictor must return y_prob and y_predset"
        )

    y_true = torch.as_tensor(batch[label_key]).detach().cpu().numpy()
    y_prob = output["y_prob"].detach().cpu().numpy()
    if binary:
        y_true = encode_binary_labels(y_true)
        y_prob = binary_to_two_columns(y_prob)

    predictions = {
        "y_true": y_true,
        "y_prob": y_prob,
        "y_predset": output["y_predset"].detach().cpu().numpy(),
    }
    for key in extra_keys:
        values = batch[key]
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        predictions[BATCH_PREFIX + key] = np.asarray(values)

    return predictions


# --- Scoring ---


def score_multiclass_predictions(
    predictions, metric_names, vocabulary, *, model_predictions=None, n_calibration=None,
    alpha=None,
):
    """Score multiclass sets, preserving native metric arrays and NaNs.

    Examples:
        >>> predictions = {
        ...     "y_true": np.array([0, 1]),
        ...     "y_prob": np.array([[0.9, 0.1], [0.9, 0.1]]),
        ...     "y_predset": np.array([[1, 0], [1, 0]]),
        ... }
        >>> result = score_multiclass_predictions(
        ...     predictions, ["miscoverage_overall_ps"], {0: 0, 1: 1}
        ... )
        >>> float(result.metrics["miscoverage_overall_ps"])
        0.5
    """
    names = list(metric_names)
    extra = [name for name in names if name in SET_METRICS]
    native = [name for name in names if name not in SET_METRICS]
    # AUROC needs every class among the test labels; without one it is NaN, which the
    # report counts, and the run keeps its other metrics.
    classes = np.asarray(predictions["y_prob"]).shape[1] if native else 0
    undefined = [
        name for name in native
        if name.startswith("roc_auc") and len(np.unique(predictions["y_true"])) < classes
    ]
    native = [name for name in native if name not in undefined]
    metrics = dict(multiclass_metrics_fn(**predictions, metrics=native)) if native else {}
    metrics.update({name: float("nan") for name in undefined})
    if extra:
        metrics.update(
            set_metrics(predictions["y_true"], predictions["y_predset"], extra, alpha)
        )

    metadata = {"class_labels": sorted(vocabulary, key=vocabulary.get)}
    if model_predictions is not None:
        metadata["model_predictions"] = str(model_predictions)

    if n_calibration is not None:
        # Split sizes, needed to judge observed coverage against its reference.
        metadata["n_calibration"] = int(n_calibration)
        metadata["n_test"] = len(predictions["y_true"])

    return Result("success", metrics, metadata)
