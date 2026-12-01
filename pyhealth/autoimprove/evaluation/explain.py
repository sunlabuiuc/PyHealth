"""How a trained model decides: importance, effect shapes and directions, in clinical terms.

:func:`attributions` measures, for each sample, how much each input column
moved the model's prediction (on the log-odds scale):

- tree models (``XGBoostModel`` and other gradient-boosted trees): the exact
  TreeSHAP values of :meth:`GradientBoostedTreeModel.explain`, the same
  values :class:`~pyhealth.interpret.methods.TreeSHAP` returns, kept in the
  model's column form (one value per model column, absent codes included)
  next to the column values;
- torch models: integrated gradients from the mean input, for numeric
  fields (tensors and time series). For a logistic regression this is the
  exact contribution of each input, its coefficient times its deviation
  from the mean. Code fields (sequences and nested sequences of codes
  embedded by the model's ``embedding_model``) are integrated from a zero
  embedding at the same time; each occurrence of a code gets the
  contribution of its embedding, and those are summed per code, so every
  code seen in the explained samples is one column whose value is its
  count in the sample.

Only the first output column is explained, so for a multiclass or
multilabel task that is class or label 0.

:func:`summarize` turns the attributions into aggregates a clinician can
check: importance by clinical factor group, the top features with their
meaning, the shape of each one's effect in bins of at least ``min_cell``
patients, the learned direction compared with the expected one from the
task card, and how stable the top features are across fold models. Nothing
per patient leaves this module's return values.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr

from pyhealth.datasets import SampleDataset, get_dataloader
from pyhealth.metrics.clinical import MIN_CELL
from pyhealth.tasks.task_card import DIRECTIONS, FeatureInfo

from ..search.space import PipelineConfig
from .selection import FOLD_TIE, paired_gain
from .training import fold_parts, train_pipeline

DIRECTION_RHO = 0.1
"""Smallest rank correlation between a value and its contribution taken as a direction."""


def attributions(
    model: torch.nn.Module,
    dataset: SampleDataset,
    max_samples: int = 2000,
    steps: int = 20,
    batch_size: int = 256,
    min_cell: int = MIN_CELL,
) -> dict[str, Any]:
    """Per-sample contributions of each input column (numeric or code) to the logit.

    Args:
        model: A trained PyHealth model.
        dataset: Samples to explain, e.g. the training split.
        max_samples: Most samples used, evenly spaced through the dataset.
        steps: Integrated-gradient steps (torch models).
        batch_size: Samples per forward pass.
        min_cell: Codes seen in fewer distinct patients are merged into one
            ``"other codes"`` column, so no rare code is named.

    Returns:
        ``{"method", "fields": {field: {"values": (n, p), "contributions":
        (n, p)}}, "skipped": {field: reason}, "patient_ids": [...]}``. Time
        series of shape ``(time, features)`` are reduced to one column per
        feature: contributions summed over time, values averaged. Code
        fields have one column per code, named in ``"names"``: the code's
        count in the sample and its summed contribution. Codes are counted
        once per occurrence; the baseline of a code field is a zero embedding.

    Examples:
        >>> out = attributions(model, train_ds)  # doctest: +SKIP
        >>> out["fields"]["tabular"]["contributions"].shape  # doctest: +SKIP
        (2000, 88)
    """
    n = len(dataset)
    if n > max_samples:
        index = np.linspace(0, n - 1, max_samples).round().astype(int).tolist()
        dataset = dataset.subset(index)
    else:
        index = list(range(n))
    patient_of = {}
    for pid, idx in dataset.patient_to_index.items():
        for i in idx:
            patient_of[i] = pid
    patient_ids = [patient_of.get(i) for i in range(len(dataset))]
    loader = get_dataloader(dataset, batch_size)
    trees = hasattr(model, "estimators_") and hasattr(model, "explain")
    fields: dict[str, dict[str, list]] = {}
    skipped: dict[str, str] = {}
    model.eval()
    codes: dict[str, list[dict[int, list[float]]]] = {}
    if not trees:
        means = _numeric_means(loader, model.feature_keys)
        layers = _code_layers(model)
    for batch in loader:
        if trees:
            _tree_columns(model, batch, fields)
            continue
        code_keys = [k for k in model.feature_keys
                     if k in layers and _codes(batch[k]) is not None]
        contrib = _integrated_gradients(model, batch, means, steps, layers,
                                        code_keys)
        for key in model.feature_keys:
            if key in code_keys:
                code_ids = _codes(batch[key])
                if key in contrib and np.size(contrib[key]) == code_ids.size:
                    # e.g. a logistic regression flattens nested codes first
                    _add_codes(codes.setdefault(key, []), code_ids,
                               np.reshape(contrib[key], code_ids.shape))
                else:
                    skipped[key] = "codes: the embedding was not used per code"
                continue
            value = _numeric(batch[key])
            if value is None or key not in contrib:
                skipped[key] = "codes: not attributed per column"
                continue
            c = np.asarray(contrib[key], dtype=float)
            if c.ndim > 2 and c.shape[-1] != value.shape[-1]:
                c = c[..., 0]  # one output column (binary)
            v = value.numpy().astype(float)
            if v.ndim == 3 and c.size == v.size:  # (n, time, features)
                c = c.reshape(v.shape).sum(axis=1)
                v = v.mean(axis=1)
            elif v.ndim != 3 and c.size == v.size:
                c = c.reshape(len(v), -1)
                v = v.reshape(len(v), -1)
            else:
                skipped[key] = (
                    f"contributions of shape {tuple(c.shape)} do not match "
                    f"the input of shape {tuple(v.shape)}"
                )
                continue
            entry = fields.setdefault(key, {"values": [], "contributions": []})
            entry["values"].append(v)
            entry["contributions"].append(c)
    for key, rows in codes.items():
        if key not in skipped:
            fields[key] = _code_columns(rows, _code_names(model, dataset, key),
                                        patient_ids, min_cell)
    return {
        "method": "TreeSHAP (exact)" if trees else
                  f"integrated gradients from the mean input ({steps} steps)",
        "fields": {
            k: {"values": np.concatenate(v["values"]),
                "contributions": np.concatenate(v["contributions"]),
                **({"names": v["names"]} if "names" in v else {})}
            for k, v in fields.items() if k not in skipped
        },
        "skipped": skipped,
        "patient_ids": patient_ids,
        "sample_index": index,
    }


def summarize(
    attrib: dict[str, Any],
    card: Any = None,
    feature_names: dict[str, list[str]] | None = None,
    top_k: int = 10,
    min_cell: int = MIN_CELL,
    n_bins: int = 5,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregates attributions into a clinical explanation.

    Args:
        attrib: The output of :func:`attributions`.
        card: The task's :class:`~pyhealth.tasks.TaskCard`, for column names,
            meanings, groups and expected directions.
        feature_names: Column names by field when the card has none, e.g. a
            tree model's ``feature_names``.
        top_k: Features described in detail.
        min_cell: Smallest number of distinct patients in an effect bin.
        n_bins: Most bins per effect shape.
        extra: Feature name to :class:`~pyhealth.tasks.FeatureInfo` for
            columns the card doesn't describe, e.g. engineered features.

    Returns:
        ``{"method", "n_samples", "groups": [{"group", "share"}],
        "features": [{"name", "meaning", "group", "share", "learned",
        "expected", "check", "bins": [{"label", "n", "effect"}]}],
        "skipped"}``.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> x = rng.normal(size=(200, 2))
        >>> attrib = {"method": "linear", "patient_ids": list(range(200)),
        ...           "skipped": {}, "fields": {"lab": {
        ...               "values": x, "contributions": x * [0.8, -0.1]}}}
        >>> out = summarize(attrib, feature_names={"lab": ["lactate", "sbp"]})
        >>> [(f["name"], f["learned"]) for f in out["features"]]
        [('lactate', '+'), ('sbp', '-')]
    """
    names, values, contribs, fields = [], [], [], []
    coded: set[str] = set()  # code fields: a code's group is its field
    for key, entry in attrib["fields"].items():
        width = entry["values"].shape[1]
        cols = entry.get("names")
        if cols is not None:
            coded.add(key)
        elif card is not None and len(card.columns.get(key, [])) == width:
            cols = card.columns[key]
        elif feature_names and len(feature_names.get(key, [])) == width:
            cols = feature_names[key]
        cols = cols or [f"{key}[{j}]" for j in range(width)]
        names += cols
        fields += [key] * width
        values.append(entry["values"])
        contribs.append(entry["contributions"])
    if not names:
        return {"method": attrib["method"], "n_samples": 0, "groups": [],
                "features": [], "skipped": attrib["skipped"]}
    values = np.concatenate(values, axis=1)
    contribs = np.concatenate(contribs, axis=1)
    pids = np.asarray([str(p) for p in attrib["patient_ids"]])
    importance = np.abs(contribs).mean(axis=0)
    total = importance.sum() or 1.0

    def info(name):
        entry = card.feature(name) if card is not None else None
        return entry if entry is not None else (extra or {}).get(name)

    def group_of(name, field):
        entry = info(name)
        if entry is not None and entry.group:
            return entry.group
        return field if field in coded else "not in the task card"

    groups: dict[str, float] = {}
    for name, field, imp in zip(names, fields, importance):
        group = group_of(name, field)
        groups[group] = groups.get(group, 0.0) + float(imp / total)
    features = []
    for j in np.argsort(-importance)[:top_k]:
        name = names[j]
        entry = info(name)
        bins = _effect_bins(values[:, j], contribs[:, j], pids, min_cell, n_bins)
        learned = _learned_direction(values[:, j], contribs[:, j], bins)
        expected = entry.direction if entry is not None else None
        features.append({
            "name": name, "field": fields[j],
            "meaning": entry.meaning if entry is not None else "",
            "group": (entry.group if entry is not None
                      else fields[j] if fields[j] in coded else ""),
            "in_card": entry is not None,
            "engineered": name in (extra or {}),
            "rationale": entry.rationale if entry is not None else "",
            "share": float(importance[j] / total),
            "learned": learned, "expected": expected,
            "check": _check(expected, learned),
            "bins": bins,
        })
    return {
        "method": attrib["method"], "n_samples": len(pids),
        "groups": [{"group": g, "share": s}
                   for g, s in sorted(groups.items(), key=lambda kv: -kv[1])],
        "features": features, "skipped": attrib["skipped"],
    }


def top_overlap(reference: list[str], others: list[list[str]]) -> dict[str, Any]:
    """How many of the reference top features each other ranking shares.

    Examples:
        >>> top_overlap(["a", "b", "c"], [["a", "b", "d"], ["c", "a", "b"]])
        {'k': 3, 'mean_shared': 2.5, 'min_shared': 2, 'models': 2}
    """
    shared = [len(set(reference) & set(o)) for o in others]
    return {"k": len(reference),
            "mean_shared": float(np.mean(shared)) if shared else None,
            "min_shared": int(min(shared)) if shared else None,
            "models": len(others)}


# ------------------------------------------------------------------ helpers


def _numeric(value: Any) -> torch.Tensor | None:
    if isinstance(value, (tuple, list)):
        return None
    if isinstance(value, torch.Tensor) and value.is_floating_point():
        return value.detach().cpu()
    return None


def _tree_columns(model, batch, fields) -> None:
    """Adds a tree model's TreeSHAP values and the matching model columns.

    The values are the model's own feature matrix (e.g. the number of visits
    with each code for a nested multi-hot field), so they line up with the
    attributions column by column for every field kind.
    """
    out = model.explain(**batch)
    matrix = np.asarray(model.build_feature_matrix(**batch), dtype=float)
    for field in model.feature_layout:
        key = field["key"]
        c = np.asarray(out["attributions"][key].detach().cpu(), dtype=float)
        if c.ndim == 3:  # (n, columns, classes): the first output column
            c = c[..., 0]
        entry = fields.setdefault(key, {"values": [], "contributions": []})
        entry["values"].append(matrix[:, field["start"]:field["stop"]])
        entry["contributions"].append(c)


def _numeric_means(loader, keys) -> dict[str, torch.Tensor]:
    sums: dict[str, torch.Tensor] = {}
    count = 0
    for batch in loader:
        for key in keys:
            value = _numeric(batch[key])
            if value is not None:
                sums[key] = sums.get(key, 0) + value.sum(dim=0)
        count += len(batch[keys[0]]) if keys else 0
    return {k: v / max(count, 1) for k, v in sums.items()}


def _integrated_gradients(model, batch, means, steps, layers=None,
                          code_keys=()) -> dict[str, np.ndarray]:
    """Integrated gradients for numeric fields and, through their embedding
    layers, code fields (one value per code occurrence).

    Assumes the model calls each code field's embedding once per forward.
    """
    device = next(model.parameters()).device
    keys = [k for k in model.feature_keys if k in means and _numeric(batch[k]) is not None]
    code_keys = list(code_keys)
    if not keys and not code_keys:
        return {}
    x = {k: batch[k].float().to(device) for k in keys}
    base = {k: means[k].float().to(device).expand_as(x[k]) for k in keys}
    total = {k: torch.zeros_like(x[k]) for k in keys}
    code_total: dict[str, torch.Tensor] = {}
    embedded: dict[str, torch.Tensor] = {}
    scaled: dict[str, torch.Tensor] = {}
    state = {"alpha": 1.0}

    def scale(key):
        def hook(_module, _inputs, output):
            embedded[key] = output.detach()
            # A fresh leaf, so frozen embeddings (no grad) work too.
            scaled[key] = (output.detach() * state["alpha"]).requires_grad_()
            return scaled[key]
        return hook

    handles = [layers[k].register_forward_hook(scale(k)) for k in code_keys]
    try:
        for alpha in (np.arange(steps) + 0.5) / steps:
            state["alpha"] = float(alpha)
            inputs = dict(batch)
            for k in keys:
                inputs[k] = (base[k] + float(alpha) * (x[k] - base[k])).detach()
                inputs[k].requires_grad_(True)
            scaled.clear()
            with torch.enable_grad():
                logit = model(**inputs)["logit"]
                wrt = [inputs[k] for k in keys] + [scaled[k] for k in code_keys
                                                   if k in scaled]
                grads = torch.autograd.grad(logit[:, 0].sum(), wrt,
                                            allow_unused=True)
            for k, g in zip(keys, grads):
                if g is None:  # as before code fields: an unused input fails
                    raise RuntimeError(f"the model does not use the input {k!r}")
                total[k] += g.detach()
            for k, g in zip([k for k in code_keys if k in scaled], grads[len(keys):]):
                if g is not None:
                    code_total[k] = code_total.get(k, 0) + g.detach()
    finally:
        for handle in handles:
            handle.remove()
    out = {k: ((x[k] - base[k]) * total[k] / steps).cpu().numpy() for k in keys}
    for k, g in code_total.items():
        # Each occurrence: its embedding times the mean gradient, summed over
        # the embedding dimension (the baseline is a zero embedding).
        out[k] = (embedded[k] * g / steps).sum(dim=-1).cpu().numpy()
    return out


def _code_layers(model) -> dict[str, torch.nn.Embedding]:
    """The model's embedding lookup for each code field, if it has one."""
    layers = getattr(getattr(model, "embedding_model", None), "embedding_layers", {})
    return {k: layer for k, layer in dict(layers).items()
            if isinstance(layer, torch.nn.Embedding)}


def _codes(value: Any) -> np.ndarray | None:
    """Code indices of a code field (integer tensor), else None."""
    if isinstance(value, torch.Tensor) and not value.is_floating_point() \
            and value.dtype != torch.bool:
        return value.detach().cpu().numpy()
    return None


def _add_codes(rows, index, contrib) -> None:
    """Appends, per sample, ``{code index: [count, summed contribution]}``.

    Padding (index 0) is skipped.
    """
    contrib = np.asarray(contrib, dtype=float)
    for sample_index, sample_contrib in zip(index, contrib):
        row: dict[int, list[float]] = {}
        for code, c in zip(sample_index.ravel(), sample_contrib.ravel()):
            if code == 0:
                continue
            entry = row.setdefault(int(code), [0.0, 0.0])
            entry[0] += 1
            entry[1] += float(c)
        rows.append(row)


OTHER_CODES = "other codes"


def _code_columns(rows, vocab: dict[int, str], patient_ids=None,
                  min_cell: int = 1) -> dict[str, Any]:
    """One column per code seen in ``rows``: counts and contributions.

    Codes seen in fewer than ``min_cell`` distinct patients share one
    ``"other codes"`` column, so they are never named.

    Examples:
        >>> out = _code_columns([{2: [1, 0.5]}, {2: [2, 0.2], 3: [1, -0.1]}],
        ...                     {2: "I10", 3: "E11"})
        >>> out["names"], out["values"][0].tolist(), out["contributions"][0].tolist()
        (['I10', 'E11'], [[1.0, 0.0], [2.0, 1.0]], [[0.5, 0.0], [0.2, -0.1]])
        >>> _code_columns([{2: [1, 0.5]}, {2: [2, 0.2], 3: [1, -0.1]}],
        ...               {2: "I10", 3: "E11"}, ["p1", "p2"], 2)["names"]
        ['I10', 'other codes']
    """
    if patient_ids is None:
        patient_ids = range(len(rows))
    patients: dict[int, set] = {}
    for pid, row in zip(patient_ids, rows):
        for code in row:
            patients.setdefault(code, set()).add(pid)
    named = sorted(c for c, p in patients.items() if len(p) >= min_cell)
    rare = len(named) < len(patients)
    column = {code: j for j, code in enumerate(named)}
    width = len(named) + rare
    values = np.zeros((len(rows), width))
    contribs = np.zeros((len(rows), width))
    for i, row in enumerate(rows):
        for code, (count, c) in row.items():
            j = column.get(code, len(named))
            values[i, j] += count
            contribs[i, j] += c
    names = [vocab.get(code, f"code {code}") for code in named]
    return {"values": [values], "contributions": [contribs],
            "names": names + [OTHER_CODES] * rare}


def _code_names(model, dataset, key) -> dict[int, str]:
    """Index to code name, from the field's fitted processor."""
    for source in (getattr(model, "dataset", None), dataset):
        processor = getattr(source, "input_processors", {}).get(key)
        vocab = getattr(processor, "code_vocab", None)
        if vocab:
            return {int(i): str(code) for code, i in vocab.items()}
    return {}


def _effect_bins(value, contrib, pids, min_cell, n_bins) -> list[dict[str, Any]]:
    """Mean contribution by value bin; every bin has min_cell distinct patients."""
    unique = np.unique(value)
    if len(unique) <= n_bins:
        chunks = [np.where(value == u)[0] for u in unique]
    else:
        # A value shared by a bin's worth of samples (e.g. 0 for "unmeasured")
        # gets its own bin; the rest is cut at quantiles. Equal values always
        # fall in the same bin.
        vals, counts = np.unique(value, return_counts=True)
        heavy = vals[counts >= len(value) / n_bins]
        rest = value[~np.isin(value, heavy)]
        k = max(1, n_bins - len(heavy))
        cuts = list(np.quantile(rest, np.linspace(0, 1, k + 1)[1:-1])) if len(rest) else []
        for h in heavy:
            cuts += [h, np.nextafter(h, np.inf)]
        cuts = np.unique(cuts)
        labels = np.searchsorted(cuts, value, side="right")
        chunks = [np.where(labels == b)[0] for b in range(len(cuts) + 1)]
        chunks = [c for c in chunks if len(c)]

    def big(idx):
        return len(set(pids[idx].tolist())) >= min_cell

    merged: list[np.ndarray] = []
    for chunk in chunks:
        if merged and not big(merged[-1]):
            merged[-1] = np.concatenate([merged[-1], chunk])
        else:
            merged.append(chunk)
    while len(merged) > 1 and not big(merged[-1]):
        last = merged.pop()
        merged[-1] = np.concatenate([merged[-1], last])
    merged = [m for m in merged if big(m)]
    out = []
    for i, idx in enumerate(merged):
        lo = None if i == 0 else _edge(value, merged[i - 1], idx)
        hi = None if i == len(merged) - 1 else _edge(value, idx, merged[i + 1])
        if len(np.unique(value[idx])) == 1:
            label = f"= {_fmt(value[idx][0])}"
        elif lo is None and hi is None:  # one bin holds every value
            label = "all values"
        elif lo is None:
            label = f"< {_fmt(hi)}"
        elif hi is None:
            label = f"≥ {_fmt(lo)}"
        else:
            label = f"{_fmt(lo)} to < {_fmt(hi)}"
        out.append({"label": label, "n": len(set(pids[idx].tolist())),
                    "effect": float(contrib[idx].mean())})
    return out


def _edge(value, below, above) -> float:
    """A cut between two bins, at the midpoint, so no sample value is shown."""
    return float((value[below].max() + value[above].min()) / 2)


def _fmt(x: float) -> str:
    if x == 0 or not math.isfinite(x):
        return f"{x:g}"
    return f"{x:.2g}" if abs(x) < 10 else f"{x:.3g}"


def _learned_direction(value, contrib, bins) -> str:
    if np.std(value) == 0 or np.std(contrib) == 0:
        return "flat"
    rho = _spearman(value, contrib)
    effects = [b["effect"] for b in bins]
    if len(effects) >= 3:
        middle = min(effects[1:-1])
        spread = max(effects) - min(effects)
        if (effects[0] - middle > 0.25 * spread and effects[-1] - middle > 0.25 * spread
                and abs(rho) < 0.5):
            return "u"
    if rho > DIRECTION_RHO:
        return "+"
    if rho < -DIRECTION_RHO:
        return "-"
    return "flat"


def _spearman(a, b) -> float:
    rho = spearmanr(a, b).statistic
    return 0.0 if rho is None or not math.isfinite(rho) else float(rho)


def _check(expected: str | None, learned: str) -> str:
    if expected is None:
        return "not in the task card"
    if expected == "":
        return "no expectation"
    if learned == "flat":
        return "unclear"
    if expected == learned:
        return "as expected"
    if expected == "u":
        return "one-sided"
    if learned == "u":
        return "unclear"
    return "opposite"


def attribute(state, trial_id: int | None = None) -> dict[str, Any]:
    """Measures what each changed setting of a trial contributes.

    Backs :meth:`~pyhealth.autoimprove.AutoImprover.attribute`; see there.
    ``state`` is the run's :class:`RunState`.

    Examples:
        >>> attribute(improver.state)["rows"][0]["setting"]  # doctest: +SKIP
    """
    result = state.result()
    by_id = {t.trial_id: t for t in state.trials}
    target = result.best if trial_id is None else by_id.get(trial_id)
    if target is None or target.error is not None:
        raise ValueError("no successful trial to attribute")
    if target.config.code:
        out = {
            "trial_id": target.trial_id, "metric": state.metric,
            "reference": "none: generated code has no settings to revert",
            "score": target.score, "rows": [],
        }
        state.store.save_result("attribution.json", out, default=str)
        return out
    base = result.baseline
    if base is not None and base.error is None and base.config.model == (
        target.config.model
    ):
        reference = base.config
        label = f"the starting pipeline (#{base.trial_id})"
    elif target.config.model in state.space.models:
        reference, _ = state.space.validate(PipelineConfig(target.config.model))
        label = f"the default settings of {target.config.model}"
    else:
        reference = PipelineConfig(target.config.model)
        label = f"the default settings of {target.config.model}"
    out: dict[str, Any] = {
        "trial_id": target.trial_id, "reference": label, "metric": state.metric,
        "score": target.score, "rows": [],
    }
    for group in ("model_params", "train_params"):
        ref_params = getattr(reference, group)
        for name, value in sorted(getattr(target.config, group).items()):
            if name not in ref_params or ref_params[name] == value:
                continue
            reverted = PipelineConfig(
                target.config.model, dict(target.config.model_params),
                dict(target.config.train_params),
            )
            getattr(reverted, group)[name] = ref_params[name]
            scored = score_config(state, reverted, target.features)
            row = {"setting": name, "from": ref_params[name], "to": value,
                   "score_without": scored["score"],
                   "fold_scores_without": scored["fold_scores"]}
            if scored["fold_scores"] and target.fold_scores:
                gain, se = paired_gain(
                    target.fold_scores, scored["fold_scores"], state.maximize
                )
                sign = 1 if state.maximize else -1
                better = sum(
                    sign * (a - b) > FOLD_TIE
                    for a, b in zip(target.fold_scores, scored["fold_scores"])
                )
                row.update(contribution=gain, se=se, folds_better=better)
            else:
                sign = 1 if state.maximize else -1
                row.update(contribution=sign * (target.score - scored["score"]),
                           se=None, folds_better=None)
            out["rows"].append(row)
    state.store.save_result("attribution.json", out, default=str)
    return out


def score_config(state, config: PipelineConfig, features=()) -> dict[str, Any]:
    """Fold scores of one config on the run's folds (used when reverting a setting).

    Examples:
        >>> score_config(improver.state, best.config, best.features)  # doctest: +SKIP
    """
    config, _ = state.space.validate(config)
    out = state._run_config(config, (), features)
    return {"score": out["metrics"][state.metric],
            "fold_scores": out.get("fold_scores", [])}


def explain_selection(
    state,
    top_k: int = 10,
    stability: bool = True,
    max_samples: int = 2000,
) -> dict[str, Any]:
    """Explains how the selected model decides, in clinical terms.

    Backs :meth:`~pyhealth.autoimprove.AutoImprover.explain`; see there.
    ``state`` is the run's :class:`RunState`.

    Examples:
        >>> explain_selection(improver.state, top_k=5)["groups"]  # doctest: +SKIP
    """
    result = state.result()
    if result.best is None:
        raise ValueError("no successful trial to explain")
    if result.best.config.code:
        raise NotImplementedError(
            "explain() needs the trained model in this process; the selected "
            "trial is generated code, which is trained in its own process")
    config = result.best.config
    train, val = state._datasets(result.best.features)
    extra = {
        s["name"]: FeatureInfo(
            s.get("definition", s["name"]), "engineered",
            s.get("direction", "") if s.get("direction", "") in DIRECTIONS else "",
            rationale=s.get("rationale", ""))
        for s in result.best.features
    }

    def ranked(model, data):
        attrib = attributions(model, data, max_samples=max_samples)
        names = getattr(model, "feature_names", None)
        fields = getattr(model, "feature_layout", None)
        by_field = {"engineered": list(extra)} if extra else None
        if names and fields:
            by_field, start = {}, 0
            for entry in fields:
                width = entry.get("width") or 0
                by_field[entry["key"]] = list(names[start:start + width])
                start += width
            if "engineered" in by_field and extra:
                by_field["engineered"] = list(extra)
        return summarize(attrib, state.task_card, by_field, top_k=top_k,
                         extra=extra)

    model = train_pipeline(config, state.space, train, val, state.metric,
                           state.seed, state.device)
    out = ranked(model, train)
    out["trial_id"] = result.best.trial_id
    if stability and state.folds is not None and out["features"]:
        tops = []
        everything = np.arange(len(train))
        for held_out in state.folds:
            part, _, part_val = fold_parts(
                train, val, np.setdiff1d(everything, held_out).tolist(),
                held_out.tolist())
            fold_model = train_pipeline(config, state.space, part, part_val,
                                        state.metric, state.seed, state.device)
            tops.append([f["name"] for f in ranked(fold_model, part)["features"]])
        out["stability"] = top_overlap([f["name"] for f in out["features"]], tops)
    state.store.save_result("explain.json", out, default=float)
    return out
