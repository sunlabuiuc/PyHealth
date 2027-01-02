"""Score the same eval rows for both models and resample whole patients."""


import numpy as np
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, cohen_kappa_score,
    f1_score, roc_auc_score,
)


def metrics(y, prob, weights=None):
    if not np.isfinite(prob).all() or not np.allclose(prob.sum(1), 1):
        raise ValueError("Invalid probabilities")
    pred = prob.argmax(1)
    out = dict(balanced_accuracy=balanced_accuracy_score(y, pred, sample_weight=weights))
    if prob.shape[1] == 2:
        out["pr_auc"] = average_precision_score(y, prob[:, 1], sample_weight=weights)
        out["auroc"] = roc_auc_score(y, prob[:, 1], sample_weight=weights)
    else:
        out["cohen_kappa"] = cohen_kappa_score(y, pred, sample_weight=weights)
        out["f1_weighted"] = f1_score(y, pred, average="weighted", sample_weight=weights)
    return {k: float(v) for k, v in out.items()}


def summary(values):
    return dict(mean=float(np.mean(values)), std=float(np.std(values)), per_seed=values)


def compact(obj):
    if isinstance(obj, dict):
        return {k: compact(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [compact(v) for v in obj]
    return round(obj, 6) if isinstance(obj, float) else obj


def score(spec, work, runs, revision, draws=1000):
    meta = dict(np.load(work / "meta.npz"))
    seeds = spec["controls"]["seeds"]
    monitor = spec["training"]["monitor"]
    ids = np.flatnonzero(meta["split"] == "eval")
    people, code = np.unique(meta["patient_id"][ids], return_inverse=True)
    y = meta["label"][ids]
    models = ["labram_base", "gru"]
    samples, patients = {}, {}
    splits = [dict(np.load(work / f"split{k}.npz")) for k in seeds]
    for part, name in zip(("train", "val", "test"), ("train", "validation", "test")):
        for dest, values in (
            (samples, [len(s[part]) for s in splits]),
            (patients, [len(set(meta["patient_id"][s[part]])) for s in splits]),
        ):
            dest[name] = values[0] if len(set(values)) == 1 else values
    probs = []
    for model in models:
        for seed in seeds:
            data = dict(np.load(work / model / f"seed{seed}" / "test.npz"))
            for key in ("patient_id", "window_id", "label"):
                np.testing.assert_array_equal(meta[key][ids], data[key])
            np.testing.assert_array_equal(data["pred"], data["prob"].argmax(1))
            probs.append(data["prob"])
    refs = {m["name"]: m["reported_value"] for m in spec["paper"]["metrics"]}
    classes = probs[0].shape[1]

    def evaluate(weights):
        values = [metrics(y, p, weights) for p in probs]
        return np.array([[v[key] for key in refs] for v in values]).reshape(2, len(seeds), -1)

    raw = evaluate(None)
    rows = np.random.default_rng(0).integers(len(people), size=(draws, len(people)))
    dist = np.full((draws, 2, len(refs)), np.nan)
    for i, row in enumerate(rows):
        weights = np.bincount(row, minlength=len(people))[code]
        if len(np.unique(y[weights > 0])) == classes:
            dist[i] = evaluate(weights).mean(1)
    np.savez(work / "bootstrap.npz", patients=people, draws=rows, raw=raw, dist=dist)
    out = {key: spec[key] for key in ("paper", "controls", "training")}
    out.update(commit=revision, samples=samples, patients=patients,
               classes=classes, classes_scored=classes)
    all_metrics = {}
    for j, (key, reported) in enumerate(refs.items()):
        a, b = raw[:, :, j]
        v = dist[:, :, j]
        x, z = v[np.isfinite(v).all(1)].T
        ci = {"draws": len(x), "unit": "patient"}
        for label, values in (("reproduction", x), ("baseline", z),
                              ("reproduction_minus_reported", x - reported),
                              ("reproduction_minus_baseline", x - z)):
            ci[label] = np.percentile(values, [2.5, 97.5]).tolist()
        port, baseline = summary(a.tolist()), summary(b.tolist())
        for model, item in zip(models, (port, baseline)):
            records = runs[model]["seeds"]
            item["validation"] = dict(metric=monitor, **summary([r["best"] for r in records]))
            item["best_epochs"] = [r["epoch"] for r in records]
        baseline.update(model="pyhealth.models.RNN (GRU)", learning_rate=runs["gru"]["lr"],
                        learning_rate_validation=runs["gru"]["tuning"])
        all_metrics[key] = dict(metric=key, validation_metric=monitor, reported=reported,
                                reproduction=port, baseline=baseline, bootstrap_95=ci,
                                gap_to_reported=float(a.mean() - reported),
                                gap_to_baseline=float((a - b).mean()))
    out.update(all_metrics[monitor], all_metrics=all_metrics)
    return compact(out)
